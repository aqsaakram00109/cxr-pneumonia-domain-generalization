"""End-to-end training, evaluation, Grad-CAM, and few-shot adaptation pipeline."""

from __future__ import annotations

import argparse
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cxr_dg.config import load_config
from cxr_dg.data.dataset import cache_resized_images
from cxr_dg.data.kaggle_loader import download_kaggle_dataset, find_kermany_root
from cxr_dg.data.splits import (
    build_external_dataframe,
    build_kermany_dataframe,
    create_patient_aware_splits,
    summarize_splits,
)
from cxr_dg.evaluation.aggregation import (
    compute_generalization_gap,
    compute_mean_sd_table,
    compute_seed_ensembles,
)
from cxr_dg.evaluation.metrics import evaluate_run, youden_threshold
from cxr_dg.explainability.gradcam import compute_lung_focus
from cxr_dg.models.backbones import build_model, count_parameters, load_checkpoint
from cxr_dg.training.adaptation import run_few_shot_adaptation
from cxr_dg.training.trainer import predict_probabilities, train_model
from cxr_dg.utils.reproducibility import resolve_device
from cxr_dg.visualization.diagrams import generate_architecture_diagram, generate_pipeline_diagram
from cxr_dg.visualization.plots import (
    plot_calibration_and_confusion,
    plot_domain_samples,
    plot_generalization_gap,
    plot_gradcam_grid,
    plot_roc_curves,
    plot_training_curves,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run cross-dataset chest X-ray pneumonia external validation pipeline."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        choices=["full", "fast", "cpu", "quick"],
        help="Execution profile preset.",
    )
    parser.add_argument("--kermany-root", type=str, default=None, help="Local Kermany dataset path.")
    parser.add_argument("--external-root", type=str, default=None, help="Local COVID-19 dataset path.")
    parser.add_argument("--allow-cpu", action="store_true", help="Permit execution without CUDA.")
    parser.add_argument("--skip-adaptation", action="store_true", help="Skip few-shot adaptation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(config_path=args.config, profile=args.profile)
    allow_cpu = cfg.allow_cpu or args.allow_cpu
    device, use_amp = resolve_device(allow_cpu=allow_cpu)

    import torch
    from sklearn.metrics import roc_auc_score

    out_dir = Path(cfg.output_dir)
    ckpt_dir = out_dir / "ckpt"
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    for directory in (ckpt_dir, tables_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device} | Profile: {cfg.profile} | Output: {out_dir}")

    kermany_raw = args.kermany_root or download_kaggle_dataset(cfg.data.kermany_handle)
    external_raw = args.external_root or download_kaggle_dataset(cfg.data.external_handle)
    kermany_root = find_kermany_root(kermany_raw)

    kermany_df = build_kermany_dataframe(kermany_root)
    external_df = build_external_dataframe(external_raw)
    splits = create_patient_aware_splits(
        kermany_df=kermany_df,
        external_df=external_df,
        val_size=cfg.data.val_size,
        split_seed=cfg.data.split_seed,
        quick=cfg.quick,
    )
    print(summarize_splits(splits))
    print(
        f"Train patients: {splits.train_df.group.nunique()} | "
        f"Val patients: {splits.val_df.group.nunique()} | "
        f"Internal viral+normal: {int(splits.viral_only_mask.sum())}"
    )

    all_paths = pd.concat(
        [
            splits.train_df.path,
            splits.val_df.path,
            splits.internal_test_df.path,
            splits.external_df.path,
        ]
    ).tolist()
    cache = cache_resized_images(
        all_paths, image_size=cfg.data.image_size, max_workers=cfg.data.cache_threads
    )

    plot_domain_samples(
        splits.internal_test_df,
        splits.external_df,
        str(figures_dir / "fig_domains.png"),
    )

    for model_name in cfg.training.models:
        mm = build_model(model_name, pretrained=False, dropout=cfg.training.dropout)
        print(f"{model_name:16s} params: {count_parameters(mm) / 1e6:.1f} M")

    all_preds: dict[tuple[str, int], dict] = {}
    histories: dict[tuple[str, int], pd.DataFrame] = {}
    per_run_rows: list[dict] = []

    for model_name in cfg.training.models:
        for seed in cfg.training.seeds:
            pred_cache_path = out_dir / f"preds_{model_name}_s{seed}.pkl"
            ckpt_path = ckpt_dir / f"{model_name}_s{seed}.pt"

            if pred_cache_path.exists():
                with pred_cache_path.open("rb") as handle:
                    preds = pickle.load(handle)
                print(f"Loaded cached predictions: {model_name} seed {seed}")
            else:
                t0 = time.time()
                model, hist = train_model(
                    name=model_name,
                    seed=seed,
                    train_df=splits.train_df,
                    val_df=splits.val_df,
                    cache=cache,
                    cfg=cfg,
                    device=device,
                    use_amp=use_amp,
                    save_as=str(ckpt_path),
                )
                preds = {
                    "val": predict_probabilities(
                        model, splits.val_df, cache, cfg, device, use_amp
                    ),
                    "internal_test": predict_probabilities(
                        model, splits.internal_test_df, cache, cfg, device, use_amp
                    ),
                    "external": predict_probabilities(
                        model, splits.external_df, cache, cfg, device, use_amp
                    ),
                    "hist": hist,
                }
                with pred_cache_path.open("wb") as handle:
                    pickle.dump(preds, handle)
                print(f"Completed {model_name} seed {seed} in {(time.time() - t0) / 60:.1f} min")
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            thr = youden_threshold(splits.val_df.label.values, preds["val"])
            all_preds[(model_name, seed)] = preds
            histories[(model_name, seed)] = preds["hist"]
            per_run_rows.extend(
                evaluate_run(
                    model_name=model_name,
                    seed=seed,
                    preds=preds,
                    thr=thr,
                    internal_labels=splits.internal_test_df.label.values,
                    external_labels=splits.external_df.label.values,
                    viral_only_mask=splits.viral_only_mask,
                    ece_bins=cfg.evaluation.ece_bins,
                    bootstrap_samples=cfg.evaluation.bootstrap_samples,
                    bootstrap_seed=cfg.evaluation.bootstrap_seed,
                )
            )

    per_run_df = pd.DataFrame(per_run_rows)
    per_run_df.to_csv(tables_dir / "results_per_run.csv", index=False)

    mean_sd_df = compute_mean_sd_table(per_run_df)
    mean_sd_df.to_csv(tables_dir / "results_mean_sd.csv")

    ensembles, ensemble_df = compute_seed_ensembles(
        models=cfg.training.models,
        seeds=cfg.training.seeds,
        all_preds=all_preds,
        val_labels=splits.val_df.label.values,
        internal_labels=splits.internal_test_df.label.values,
        external_labels=splits.external_df.label.values,
        viral_only_mask=splits.viral_only_mask,
        ece_bins=cfg.evaluation.ece_bins,
        bootstrap_samples=cfg.evaluation.bootstrap_samples,
        bootstrap_seed=cfg.evaluation.bootstrap_seed,
    )
    ensemble_df.to_csv(tables_dir / "results_ensemble.csv", index=False)

    gap_df = compute_generalization_gap(cfg.training.models, ensemble_df)
    gap_df.to_csv(tables_dir / "generalization_gap.csv", index=False)

    best_model = max(
        cfg.training.models,
        key=lambda m: roc_auc_score(splits.val_df.label.values, ensembles[m]["val"]),
    )
    print(f"Best model by validation AUROC (ensemble): {best_model}")

    plot_roc_curves(
        models=cfg.training.models,
        ensembles=ensembles,
        internal_labels=splits.internal_test_df.label.values,
        external_labels=splits.external_df.label.values,
        viral_only_mask=splits.viral_only_mask,
        save_path=str(figures_dir / "fig_roc.png"),
    )
    plot_training_curves(
        models=cfg.training.models,
        histories=histories,
        seed=cfg.training.seeds[0],
        save_path=str(figures_dir / "fig_training.png"),
    )
    plot_generalization_gap(
        models=cfg.training.models,
        ensemble_df=ensemble_df,
        save_path=str(figures_dir / "fig_gap.png"),
    )
    plot_calibration_and_confusion(
        best_model_name=best_model,
        ensemble_preds=ensembles[best_model],
        internal_labels=splits.internal_test_df.label.values,
        external_labels=splits.external_df.label.values,
        viral_only_mask=splits.viral_only_mask,
        save_path=str(figures_dir / "fig_calibration_confusion.png"),
    )

    seed0 = cfg.training.seeds[0]
    ckpt0 = str(ckpt_dir / f"{best_model}_s{seed0}.pt")
    cam_model = load_checkpoint(best_model, ckpt0, device=device, dropout=cfg.training.dropout)
    plot_gradcam_grid(
        model=cam_model,
        model_name=best_model,
        df=splits.internal_test_df,
        cache=cache,
        image_size=cfg.data.image_size,
        device=device,
        title=f"Internal Grad-CAM ({best_model})",
        save_path=str(figures_dir / "fig_gradcam_internal.png"),
        n_per_class=cfg.explainability.gradcam_samples_per_class,
    )
    plot_gradcam_grid(
        model=cam_model,
        model_name=best_model,
        df=splits.external_df,
        cache=cache,
        image_size=cfg.data.image_size,
        device=device,
        title=f"External Grad-CAM ({best_model})",
        save_path=str(figures_dir / "fig_gradcam_external.png"),
        n_per_class=cfg.explainability.gradcam_samples_per_class,
    )

    lung_focus_df = compute_lung_focus(
        model=cam_model,
        model_name=best_model,
        external_df=splits.external_df,
        cache=cache,
        image_size=cfg.data.image_size,
        device=device,
        max_samples=cfg.explainability.lung_focus_samples,
        seed=cfg.explainability.lung_focus_seed,
    )
    if len(lung_focus_df):
        lung_focus_df.to_csv(tables_dir / "lung_focus.csv", index=False)
        print(
            lung_focus_df.groupby("label")[["lung_cam_share", "lung_area_share"]]
            .mean()
            .rename(index={0: "NORMAL", 1: "PNEUMONIA"})
            .round(3)
        )
    del cam_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not args.skip_adaptation:
        adapt_df = run_few_shot_adaptation(
            best_model_name=best_model,
            seed=seed0,
            checkpoint_path=ckpt0,
            external_df=splits.external_df,
            val_df=splits.val_df,
            val_preds=all_preds[(best_model, seed0)]["val"],
            cache=cache,
            cfg=cfg,
            device=device,
            use_amp=use_amp,
        )
        adapt_df.to_csv(tables_dir / "adaptation.csv", index=False)
        print("\nFew-shot external adaptation:\n", adapt_df)

    generate_pipeline_diagram(str(figures_dir / "fig_pipeline.png"))
    generate_architecture_diagram(str(figures_dir / "fig_architecture.png"))

    bundle_dir = out_dir / "results_bundle"
    bundle_dir.mkdir(exist_ok=True)
    for folder in (tables_dir, figures_dir):
        for item in folder.iterdir():
            if item.suffix in (".csv", ".png"):
                shutil.copy(item, bundle_dir / item.name)
    shutil.make_archive(str(out_dir / "results_bundle"), "zip", str(bundle_dir))
    print(f"Pipeline complete. Tables and figures saved under {out_dir}")


if __name__ == "__main__":
    main()
