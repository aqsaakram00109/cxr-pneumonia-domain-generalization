<a id="title"></a>
# Cross-Dataset External Validation of Deep Learning Models for Chest X-ray Pneumonia Detection

**Evaluating Out-of-Distribution Generalization, Probability Calibration, Anatomical Saliency, and Few-Shot Domain Adaptation Across Pediatric and Adult Thoracic Radiography Cohorts**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Domain](https://img.shields.io/badge/Medical%20Imaging-Chest%20X--Ray-008080)](#61-datasets--leakage-control)
[![Explainability](https://img.shields.io/badge/XAI-Grad--CAM%20%2B%20Lung%20Focus-6f42c1)](#8-explainability--anatomical-lung-focus)
[![Research Prototype](https://img.shields.io/badge/Research%20Use%20Only-Not%20a%20Medical%20Device-orange)](#12-limitations--future-work)

---

## Table of Contents

- [Title & Project Overview](#title)
- [1. Abstract](#1-abstract)
- [2. Problem Statement & Research Questions](#2-problem-statement--research-questions)
- [3. Executive Summary & Key Findings](#3-executive-summary--key-findings)
- [4. End-to-End Pipeline](#4-end-to-end-pipeline)
- [5. Model Architecture & Training Protocol](#5-model-architecture--training-protocol)
- [6. Experimental Methodology](#6-experimental-methodology)
  - [6.1 Datasets & Leakage Control](#61-datasets--leakage-control)
  - [6.2 Preprocessing & Anatomy-Preserving Augmentations](#62-preprocessing--anatomy-preserving-augmentations)
  - [6.3 Evaluation, Thresholding & Calibration Protocol](#63-evaluation-thresholding--calibration-protocol)
- [7. Quantitative Results & Figures](#7-quantitative-results--figures)
  - [7.1 Training Dynamics](#71-training-dynamics)
  - [7.2 Internal vs. External Discrimination & ROC Curves](#72-internal-vs-external-discrimination--roc-curves)
  - [7.3 Matched Generalization Gap & Multi-Seed Variance](#73-matched-generalization-gap--multi-seed-variance)
  - [7.4 Probability Calibration & Confusion Matrices](#74-probability-calibration--confusion-matrices)
- [8. Explainability & Anatomical Lung Focus](#8-explainability--anatomical-lung-focus)
- [9. Few-Shot Target Domain Adaptation](#9-few-shot-target-domain-adaptation)
- [10. Repository Structure](#10-repository-structure)
- [11. Quick Start & Reproduction](#11-quick-start--reproduction)
- [12. Limitations & Future Work](#12-limitations--future-work)
- [13. Author](#13-author)

---

<a id="1-abstract"></a>
## 1. Abstract

Deep learning models for chest X-ray (CXR) pneumonia screening routinely achieve >95% accuracy on single-institution internal benchmarks, yet degrade substantially when deployed across external clinical domains due to shifts in patient age, imaging hardware, acquisition protocols, and disease prevalence. Relying solely on internal accuracy masks threshold miscalibration, elevated false-alarm rates, and reliance on non-pulmonary shortcut cues.

This project presents a rigorous, leakage-free **cross-dataset external validation benchmark** transferring ImageNet-pretrained convolutional neural networks (**ResNet-50**, **DenseNet-121**, and **EfficientNet-B0**) trained on **pediatric CXRs** (Kermany et al., *n* = 5,856 across train/val/test) to an unseen **adult multi-source external cohort** (COVID-19 Radiography Database, *n* = 11,537, 11.7% prevalence). Across 3 independent random seeds per architecture, seed-averaged ensembles, and 300-sample bootstrap confidence intervals, the study quantifies:
1. **Matched Out-of-Distribution (OOD) Generalization Gaps** (comparing normal + viral pneumonia subsets fairly),
2. **Threshold & Probability Calibration Drift** using frozen internal validation Youden's *J* thresholds and Expected Calibration Error (ECE),
3. **Anatomical Grounding** via Grad-CAM heatmaps intersected with ground-truth lung segmentation masks (**Lung Focus Score**), and
4. **Few-Shot Domain Adaptation** using 5% and 10% stratified target-domain samples.

Results show that **ResNet-50** transfers most robustly (External AUROC **0.981**, matched viral gap **-0.0017**), whereas **DenseNet-121**—despite achieving the highest internal AUROC (**0.986**)—suffers a **+0.0263** matched AUROC drop and severe calibration degradation (External ECE **0.357** vs. **0.130** internal). Furthermore, quantitative Lung Focus auditing reveals that external pneumonia Grad-CAM attention is only marginally above chance (**0.274** vs. **0.230** lung area share), highlighting measurable shortcut risk that internal validation alone would overlook.

[Back to Top](#table-of-contents)

---

<a id="2-problem-statement--research-questions"></a>
## 2. Problem Statement & Research Questions

### Problem Statement
Clinical AI models evaluated only on held-out splits from the *same* hospital or dataset frequently produce **optimistic performance estimates** that fail under real-world domain shift. A model trained on pediatric CXRs with high pneumonia prevalence (62.5% test prevalence) faces three compounding failure modes when deployed in an adult multi-center screening setting (11.7% prevalence):
- **Covariate & Demographic Shift:** Anatomical proportions, rib-cage geometry, scanner contrast, and radiographic markers differ sharply between pediatric and adult cohorts.
- **Operating-Point & Calibration Breakdown:** A probability threshold tuned internally can trigger excessive false positives externally, inflating clinical alarm fatigue even when ranking AUROC appears high.
- **Shortcut Learning Risk:** CNNs may exploit borders, lateral markers (`R`/`L`), or acquisition artifacts instead of true pulmonary pathology.

### Research Questions
- **RQ1 (Cross-Domain Generalization):** How well do ImageNet-pretrained CNNs trained on pediatric CXRs generalize zero-shot to an adult, multi-source external cohort?
- **RQ2 (Threshold Stability):** Does an internally selected decision threshold (Youden's *J* on internal validation) preserve sensitivity and specificity under domain shift?
- **RQ3 (Calibration Under Shift):** Do predicted probabilities remain reliable (low ECE / Brier score) outside the training distribution?
- **RQ4 (Anatomical Grounding):** Do model saliency maps (Grad-CAM) actually concentrate inside segmented lung fields rather than background shortcuts?

[Back to Top](#table-of-contents)

---

<a id="3-executive-summary--key-findings"></a>
## 3. Executive Summary & Key Findings

| Evaluation Dimension | Key Empirical Result | Clinical / Engineering Implication |
| :--- | :--- | :--- |
| **Best OOD Generalizer** | **ResNet-50 Ensemble** achieved **0.981 AUROC** (95% CI: 0.978–0.983) and **0.900 Bal. Acc** externally with **-0.0017** matched AUROC gap. | Highest internal accuracy (DenseNet-121: 0.986) does not guarantee best OOD transfer; external validation changes model ranking. |
| **Specificity & False-Alarm Drop** | Sensitivity stayed at **0.981–0.988**, while Specificity dropped from **0.756–0.855** (internal) to **0.679–0.812** (external). | At 11.7% prevalence, lower specificity sharply reduces F1 (**0.447–0.579**) due to false alarms on adult normal scans. |
| **Calibration Degradation** | External ECE rose to **0.133** (ResNet-50), **0.277** (EfficientNet-B0), and **0.357** (DenseNet-121). | Predicted probabilities become systematically overconfident OOD and require site-specific recalibration. |
| **Multi-Seed Variance** | Single-seed external specificity varied by up to **±0.111** (ResNet-50: `0.755 ± 0.111`). | Single-seed reporting is unreliable; multi-seed evaluation and seed-averaged ensembling improve stability. |
| **Anatomical Grounding** | DenseNet-121 Lung Focus Share: **0.274** (vs. **0.230** lung area) on Pneumonia; **0.197** (vs. **0.256**) on Normal (*n* = 149). | Attention is only weakly concentrated inside lungs, indicating residual shortcut risk from non-pulmonary cues. |
| **Few-Shot Adaptation** | Fine-tuning DenseNet-121 on **5%** external data raised Bal. Acc from **0.862 → 0.984** and Specificity from **0.760 → 0.978**. | Minimal labeled target-site data rapidly recovers operating-point performance (noting no external patient IDs). |

[Back to Top](#table-of-contents)

---

<a id="4-end-to-end-pipeline"></a>
## 4. End-to-End Pipeline

The modular pipeline strictly separates **model development** (internal train/validation), **threshold freezing**, and **out-of-distribution auditing** so zero information leaks from test or external cohorts.

<p align="center">
  <img src="outputs/figures/fig_pipeline.png" alt="End-to-End Cross-Dataset Validation Pipeline" width="95%">
  <br>
  <em>Figure 1: End-to-end 8-stage cross-dataset validation, calibration, explainability, and few-shot adaptation pipeline.</em>
</p>

```mermaid
flowchart LR
    A["1. Data Ingestion<br/>Kermany (Internal)<br/>COVID-19 Radiography (External)"] --> B["2. Patient-Aware Split<br/>85/15 GroupShuffleSplit<br/>by personNNN / IM-NNNN"]
    B --> C["3. RAM Image Cache<br/>224x224 uint8 RGB<br/>No Horizontal Flip"]
    C --> D["4. Multi-Seed Training<br/>ResNet-50, DenseNet-121,<br/>EfficientNet-B0 (Seeds 42,43,44)"]
    D --> E["5. Threshold Freezing<br/>Youden's J on Internal<br/>Validation Only"]
    E --> F["6. Multi-Cohort Eval<br/>Internal Test (n=624)<br/>Matched Viral (n=382)<br/>External Adult (n=11,537)"]
    F --> G["7. Calibration & Gap<br/>ECE, Brier, 300x<br/>Bootstrap 95% CIs"]
    D --> H["8. XAI & Adaptation<br/>Grad-CAM + Lung Masks<br/>5% / 10% Few-Shot FT"]
```

### Pipeline Stages Mapped to Modular Code (`src/cxr_dg/`)
1. **Configuration & Reproducibility (`src/cxr_dg/config.py`, `src/cxr_dg/utils/reproducibility.py`):** Deterministic seeding across Python, NumPy, and PyTorch (`42, 43, 44`), plus YAML execution profiles (`default`, `fast`, `cpu`, `quick`).
2. **Data & Leakage Control (`src/cxr_dg/data/`):** Downloads datasets via `kagglehub`, extracts patient IDs from Kermany filenames, enforces disjoint patient sets via `GroupShuffleSplit`, builds a multi-threaded RAM image cache (`17,393` images, ~2.6 GB at `224×224`), and applies anatomy-preserving augmentations.
3. **Training & Ensembling (`src/cxr_dg/models/`, `src/cxr_dg/training/trainer.py`):** Trains each backbone with class-weighted `BCEWithLogitsLoss`, `AdamW`, `OneCycleLR`, and FP16 mixed precision (`torch.amp`), saving the checkpoint maximizing internal validation AUROC.
4. **Statistical Evaluation (`src/cxr_dg/evaluation/`):** Computes frozen Youden's *J* thresholds on internal validation predictions, evaluates seed ensembles and per-seed variance with 300-iteration bootstrap 95% CIs, and derives matched generalization gaps.
5. **Explainability & Adaptation (`src/cxr_dg/explainability/`, `src/cxr_dg/training/adaptation.py`):** Extracts Grad-CAM saliency maps from final convolutional blocks, intersects heatmaps with external lung segmentation masks (`lung_focus.csv`), and benchmarks 5%/10% few-shot target adaptation.
6. **Publication Visualization (`src/cxr_dg/visualization/`):** Exports all diagnostic plots, architecture/pipeline diagrams, and CSV tables into `outputs/`.

[Back to Top](#table-of-contents)

---

<a id="5-model-architecture--training-protocol"></a>
## 5. Model Architecture & Training Protocol

All three architectures share a unified transfer-learning blueprint: an **ImageNet-pretrained CNN feature extractor** paired with a **regularized binary logit head**, configured with `inplace=False` activations across all `ReLU` and `SiLU` layers to ensure clean backward gradient hooks for Grad-CAM.

<p align="center">
  <img src="outputs/figures/fig_architecture.png" alt="Transfer-Learned CNN Architecture and Grad-CAM Branch" width="95%">
  <br>
  <em>Figure 2: Unified multi-backbone transfer learning architecture with shared binary logit head, frozen Youden threshold, and Grad-CAM attribution branch.</em>
</p>

```mermaid
flowchart TB
    IN["Input Chest X-Ray<br/>(3 x 224 x 224, ImageNet Normalized)"] --> BB

    subgraph BB ["ImageNet-Pretrained Backbone (Selectable)"]
        direction LR
        R["ResNet-50<br/>IMAGENET1K_V2<br/>23.5M Params<br/>CAM: layer4[-1]"]
        D["DenseNet-121<br/>IMAGENET1K_V1<br/>7.0M Params<br/>CAM: features.denseblock4"]
        E["EfficientNet-B0<br/>IMAGENET1K_V1<br/>4.0M Params<br/>CAM: features[-1]"]
    end

    BB --> POOL["Global Average Pooling"]
    POOL --> DROP["Dropout (p = 0.3)"]
    DROP --> FC["Linear Layer -> Single Logit (z)"]
    FC --> LOSS["Training: Class-Weighted BCEWithLogitsLoss<br/>pos_weight = N_neg / N_pos"]
    FC --> PROB["Inference: Sigmoid(z) -> P(Pneumonia)"]
    PROB --> THR["Frozen Internal Val Threshold (Youden's J)"]
```

### Architecture & Hyperparameter Summary

| Component | Setting | Rationale |
| :--- | :--- | :--- |
| **Backbones** | `resnet50` (23.5M), `densenet121` (7.0M), `efficientnet_b0` (4.0M) | Spans residual, dense multi-scale reuse, and mobile compound-scaled inductive biases. |
| **Classification Head** | `Dropout(0.3)` + `Linear(in_features, 1)` | Single-logit binary head reduces overfitting to pediatric dataset-specific features. |
| **Loss Function** | `BCEWithLogitsLoss(pos_weight = N_neg / N_pos)` | Compensates for internal training class imbalance (1,172 Normal vs. 3,317 Pneumonia). |
| **Optimizer & Schedule** | `AdamW` (`lr=3e-4`, `wd=1e-4`) + `OneCycleLR` (`pct_start=0.15`) | Smooth warmup and cosine decay stabilize fine-tuning across 12 epochs. |
| **Precision & Stopping** | `FP16 AMP` (`torch.amp`), max `12` epochs, `patience=4` on val AUROC | Fast convergence while avoiding overfitting on internal training loss. |
| **Seeds & Ensembling** | Seeds `[42, 43, 44]` + arithmetic probability averaging | Quantifies seed sensitivity and reduces prediction variance. |

[Back to Top](#table-of-contents)

---

<a id="6-experimental-methodology"></a>
## 6. Experimental Methodology

<a id="61-datasets--leakage-control"></a>
### 6.1 Datasets & Leakage Control

| Cohort | Source Dataset | Population / Modality | Normal (0) | Pneumonia (1) | Total | Role in Study |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Train** | Kermany et al. (85% patient split) | Pediatric CXR (Guangzhou) | 1,172 | 3,317 | 4,489 | Model fine-tuning (2,252 patients) |
| **Validation** | Kermany et al. (15% patient split) | Pediatric CXR (Guangzhou) | 177 | 566 | 743 | Early stopping & threshold selection (398 patients) |
| **Internal Test** | Kermany et al. (Original Test) | Pediatric CXR (Bacterial + Viral) | 234 | 390 | 624 | In-distribution benchmark (62.5% positive) |
| **Matched Internal** | Kermany Test (`Normal + Viral`) | Pediatric CXR (Viral only) | 234 | 148 | 382 | Fair label-matched baseline (38.7% positive) |
| **External Test** | COVID-19 Radiography Database | Adult Multi-Source (`Normal + Viral`) | 10,192 | 1,345 | 11,537 | Zero-shot OOD benchmark (11.7% positive) |

- **Patient-Aware Splitting:** Because the original Kermany `val` folder contains only 16 images, `train + val` were merged and re-split 85/15 using `GroupShuffleSplit` keyed on patient identifiers (`personNNN` / `IM-NNNN`), verified by a disjoint-patient assertion (`assert set(train_df.group).isdisjoint(set(val_df.group))`).
- **Matched Viral-Only Subset:** Since the external dataset contains only *viral* pneumonia while Kermany contains both bacterial and viral cases, evaluating on `internal_test_viral_only` (*n* = 382) isolates pure **domain shift** from **label-mix shift**.

<p align="center">
  <img src="outputs/figures/fig_domains.png" alt="Internal vs External Domain Samples" width="90%">
  <br>
  <em>Figure 3: Representative samples illustrating visual, demographic, framing, and marker differences between the Internal (Kermany Pediatric) and External (COVID-19 Radiography Adult) cohorts.</em>
</p>

<a id="62-preprocessing--anatomy-preserving-augmentations"></a>
### 6.2 Preprocessing & Anatomy-Preserving Augmentations
- **Resolution & Normalization:** Images are resized to `224×224` RGB and normalized using ImageNet channel statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Training Augmentations:** `RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1))`, `RandomRotation(10°)`, and `ColorJitter(brightness=0.2, contrast=0.2)`.
- **No Horizontal Flip:** Horizontal flipping is intentionally omitted because thoracic anatomy has clinical laterality (cardiac silhouette, liver dome, gastric bubble, and side markers `R`/`L`).

<a id="63-evaluation-thresholding--calibration-protocol"></a>
### 6.3 Evaluation, Thresholding & Calibration Protocol
- **Frozen Operating Threshold:** Youden's *J* statistic (`argmax(TPR - FPR)`) is computed **once** on the internal validation set and applied identically to internal test, matched viral-only, and external cohorts.
- **Imbalance-Aware Metrics:** Because raw accuracy is inflated on the 11.7%-positive external cohort, evaluation prioritizes **AUROC**, **AUPRC**, **Balanced Accuracy**, **Sensitivity**, **Specificity**, **F1**, and **MCC**, paired with 300-sample percentile bootstrap 95% confidence intervals.
- **Matched Generalization Gap:**
  $$\Delta_{\text{AUROC}} = \text{AUROC}_{\text{Internal (Normal+Viral)}} - \text{AUROC}_{\text{External (Normal+Viral)}}$$
- **Calibration:** Assessed via Brier Score and 10-bin Expected Calibration Error (ECE).

[Back to Top](#table-of-contents)

---

<a id="7-quantitative-results--figures"></a>
## 7. Quantitative Results & Figures

<a id="71-training-dynamics"></a>
### 7.1 Training Dynamics

Validation AUROC rises rapidly within the first 3–6 epochs across all three backbones and saturates above `0.997`, triggering early stopping to prevent over-memorizing internal pediatric artifacts.

<p align="center">
  <img src="outputs/figures/fig_training.png" alt="Training Loss and Validation AUROC Curves" width="85%">
  <br>
  <em>Figure 4: Training BCE loss and internal validation AUROC trajectories across epochs (Seed 42).</em>
</p>

<a id="72-internal-vs-external-discrimination--roc-curves"></a>
### 7.2 Internal vs. External Discrimination & ROC Curves

#### Seed-Averaged Ensemble Performance (`outputs/tables/results_ensemble.csv`)

| Model Ensemble | Cohort (*n*) | AUROC (95% CI) | Bal. Acc (95% CI) | Sens | Spec | F1 | AUPRC | ECE ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50** (`thr=0.373`) | Internal Test (624) | 0.980 (0.968–0.990) | **0.922** (0.898–0.944) | 0.990 | **0.855** | **0.953** | 0.981 | **0.029** |
| **ResNet-50** (`thr=0.373`) | Matched Viral (382) | 0.979 (0.967–0.991) | **0.921** (0.897–0.943) | 0.986 | **0.855** | **0.890** | 0.950 | **0.069** |
| **ResNet-50** (`thr=0.373`) | **External Adult (11,537)** | **0.981** (0.978–0.983) | **0.900** (0.895–0.904) | **0.988** | **0.812** | **0.579** | **0.913** | **0.133** |
| **DenseNet-121** (`thr=0.701`) | Internal Test (624) | **0.986** (0.978–0.993) | 0.876 (0.849–0.901) | **0.995** | 0.756 | 0.929 | **0.990** | 0.130 |
| **DenseNet-121** (`thr=0.701`) | Matched Viral (382) | 0.980 (0.968–0.993) | 0.875 (0.849–0.906) | 0.993 | 0.756 | 0.835 | **0.961** | 0.217 |
| **DenseNet-121** (`thr=0.701`) | **External Adult (11,537)** | 0.954 (0.950–0.958) | 0.850 (0.845–0.856) | 0.981 | 0.720 | 0.478 | 0.768 | 0.357 |
| **EfficientNet-B0** (`thr=0.417`) | Internal Test (624) | 0.984 (0.972–0.993) | 0.897 (0.871–0.924) | **0.995** | 0.799 | 0.941 | 0.986 | 0.073 |
| **EfficientNet-B0** (`thr=0.417`) | Matched Viral (382) | **0.981** (0.966–0.992) | 0.900 (0.874–0.925) | **1.000** | 0.799 | 0.863 | 0.952 | 0.129 |
| **EfficientNet-B0** (`thr=0.417`) | **External Adult (11,537)** | 0.954 (0.950–0.958) | 0.833 (0.827–0.838) | 0.986 | 0.679 | 0.447 | 0.742 | 0.277 |

<p align="center">
  <img src="outputs/figures/fig_roc.png" alt="ROC Curves Across Internal, Matched Viral, and External Cohorts" width="95%">
  <br>
  <em>Figure 5: Ensemble ROC curves across Internal Test (left), Matched Viral-Only Internal (center), and External Adult (right) cohorts. ResNet-50 preserves its ROC curve externally while DenseNet-121 and EfficientNet-B0 lose ranking power.</em>
</p>

<a id="73-matched-generalization-gap--multi-seed-variance"></a>
### 7.3 Matched Generalization Gap & Multi-Seed Variance

#### Matched Generalization Gap (`outputs/tables/generalization_gap.csv`)

| Model | Internal AUROC | Matched Viral AUROC | External AUROC | Matched AUROC Gap (Δ) | Internal Bal. Acc | External Bal. Acc | Bal. Acc Gap (Δ) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50** | 0.9801 | 0.9792 | **0.9809** | **-0.0017** | 0.9222 | **0.8999** | **0.0224** |
| **DenseNet-121** | **0.9861** | 0.9805 | 0.9542 | +0.0263 | 0.8756 | 0.8504 | 0.0252 |
| **EfficientNet-B0** | 0.9843 | **0.9810** | 0.9544 | +0.0266 | 0.8970 | 0.8326 | 0.0644 |

#### External Multi-Seed Variability (`outputs/tables/results_mean_sd.csv`, Mean ± SD over Seeds 42, 43, 44)

| Model | External AUROC | External Bal. Acc | External Sensitivity | External Specificity | External F1 | External ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50** | **0.967 ± 0.011** | **0.864 ± 0.062** | 0.972 ± 0.013 | **0.755 ± 0.111** | **0.523 ± 0.108** | **0.133 ± 0.073** |
| **DenseNet-121** | 0.947 ± 0.006 | 0.851 ± 0.027 | 0.968 ± 0.002 | 0.733 ± 0.054 | 0.488 ± 0.047 | 0.357 ± 0.063 |
| **EfficientNet-B0** | 0.948 ± 0.012 | 0.816 ± 0.038 | **0.982 ± 0.008** | 0.650 ± 0.069 | 0.428 ± 0.049 | 0.277 ± 0.070 |

<p align="center">
  <img src="outputs/figures/fig_gap.png" alt="AUROC Generalization Gap Comparison" width="70%">
  <br>
  <em>Figure 6: Comparison of AUROC across Internal Test, Matched Viral-Only, and External Adult cohorts.</em>
</p>

<a id="74-probability-calibration--confusion-matrices"></a>
### 7.4 Probability Calibration & Confusion Matrices

All architectures exhibit substantial calibration drift when transferred externally (ECE increasing to `0.133–0.357`). For the internally top-ranked validation model (**DenseNet-121**), external specificity falls to `0.720`, producing **2,852 false positives** among 10,192 adult normal scans despite catching **1,319 / 1,345** viral pneumonia cases (Sensitivity `0.981`).

<p align="center">
  <img src="outputs/figures/fig_calibration_confusion.png" alt="Reliability Diagram and Confusion Matrices" width="95%">
  <br>
  <em>Figure 7: Reliability curve (left) and confusion matrices for DenseNet-121 on Internal Test (center) and External Adult (right) cohorts.</em>
</p>

[Back to Top](#table-of-contents)

---

<a id="8-explainability--anatomical-lung-focus"></a>
## 8. Explainability & Anatomical Lung Focus

To audit whether predictions stem from genuine pulmonary pathology rather than dataset artifacts (e.g., lateral markers or border cropping), we compute Grad-CAM from the final convolutional block and measure the **Lung Focus Score** over *n* = 149 external images equipped with ground-truth lung masks (`outputs/tables/lung_focus.csv`):

$$\text{Lung Focus Share} = \frac{\sum_{i,j} \text{CAM}(i,j) \cdot \mathbb{1}_{\text{Lung}}(i,j)}{\sum_{i,j} \text{CAM}(i,j) + \epsilon}$$

Comparing `Lung Focus Share` against `Lung Area Share` (the fraction of image pixels occupied by lungs, representing a uniform random attention baseline):

| External Class | Sample Count | Grad-CAM Lung Share (Mean ± SD) | Lung Area Baseline (Mean ± SD) | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Normal (0)** | 123 | `0.197 ± 0.172` | `0.256 ± 0.060` | **Below chance** — model frequently attends to borders/diaphragm on normal adult CXRs. |
| **Pneumonia (1)** | 26 | `0.274 ± 0.087` | `0.230 ± 0.051` | **Slightly above chance** (+0.044) — partial lung focus mixed with non-lung cues. |

<p align="center">
  <img src="outputs/figures/fig_gradcam_internal.png" alt="Internal Grad-CAM Heatmaps" width="92%">
  <br>
  <em>Figure 8: Internal Grad-CAM overlays (DenseNet-121) showing strong lung-field activation on pediatric pneumonia cases alongside diffuse activation on pediatric normal scans.</em>
</p>

<p align="center">
  <img src="outputs/figures/fig_gradcam_external.png" alt="External Grad-CAM Heatmaps" width="92%">
  <br>
  <em>Figure 9: External Grad-CAM overlays (DenseNet-121) revealing sub-diaphragmatic/border activations on external normal scans—visual evidence of shortcut vulnerability.</em>
</p>

<p align="center">
  <img src="outputs/figures/fig_lung_focus.png" alt="Quantitative Lung Focus Audit" width="68%">
  <br>
  <em>Figure 10: Quantitative Lung Focus audit across 149 masked external images comparing Grad-CAM lung energy against the anatomical area baseline.</em>
</p>

[Back to Top](#table-of-contents)

---

<a id="9-few-shot-target-domain-adaptation"></a>
## 9. Few-Shot Target Domain Adaptation

To test how much labeled target-site data is required to recover specificity and calibration, we fine-tuned the DenseNet-121 (Seed 42) checkpoint for 3 epochs (`lr=1e-4`) on **5%** and **10%** stratified subsets of the external cohort (80/20 train/val split for target threshold recalibration) and evaluated on the remaining held-out external images (`outputs/tables/adaptation.csv`):

| Adaptation Fraction | Setting | Held-Out *n* | Accuracy | Bal. Acc | Sensitivity | Specificity | F1-Score | AUROC | AUPRC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5%** | Zero-Shot | 10,960 | 0.7839 | 0.8620 | 0.9640 | 0.7601 | 0.5098 | 0.9515 | 0.7658 |
| **5%** | **Adapted** | 10,960 | **0.9797** | **0.9841** | **0.9898** | **0.9784** | **0.9193** | **0.9986** | **0.9929** |
| **10%** | Zero-Shot | 10,383 | 0.7844 | 0.8629 | 0.9653 | 0.7605 | 0.5106 | 0.9522 | 0.7691 |
| **10%** | **Adapted** | 10,383 | **0.9830** | **0.9875** | **0.9934** | **0.9817** | **0.9318** | **0.9992** | **0.9962** |

> **Methodological Caveat:** The COVID-19 Radiography Database does not include patient identifiers, so near-duplicate scans from the same patient could span the adaptation and held-out splits. Consequently, adapted metrics should be interpreted as an **optimistic upper bound**.

<p align="center">
  <img src="outputs/figures/fig_adaptation.png" alt="Few-Shot Domain Adaptation Comparison" width="90%">
  <br>
  <em>Figure 11: Few-shot domain adaptation recovery in Balanced Accuracy, Specificity, and AUROC at 5% and 10% external data.</em>
</p>

[Back to Top](#table-of-contents)

---

<a id="10-repository-structure"></a>
## 10. Repository Structure

```text
cxr-pneumonia-domain-generalization/
├── configs/
│   ├── default.yaml                     # Full GPU experiment configuration (3 models x 3 seeds)
│   ├── fast.yaml                        # Fast 1-seed GPU configuration
│   ├── cpu.yaml                         # Lightweight CPU configuration
│   └── quick.yaml                       # Smoke-test configuration
├── docs/
│   └── Pneumonia_External_Validation_Presentation.pptx
├── notebooks/
│   └── cxr_domain_generalization.ipynb  # Modular Colab/Jupyter notebook importing cxr_dg
├── outputs/
│   ├── figures/                         # All 11 saved PNG figures & diagrams
│   │   ├── fig_pipeline.png
│   │   ├── fig_architecture.png
│   │   ├── fig_domains.png
│   │   ├── fig_training.png
│   │   ├── fig_roc.png
│   │   ├── fig_gap.png
│   │   ├── fig_calibration_confusion.png
│   │   ├── fig_gradcam_internal.png
│   │   ├── fig_gradcam_external.png
│   │   ├── fig_lung_focus.png
│   │   └── fig_adaptation.png
│   └── tables/                          # Exported CSV benchmark tables
│       ├── results_per_run.csv
│       ├── results_mean_sd.csv
│       ├── results_ensemble.csv
│       ├── generalization_gap.csv
│       ├── lung_focus.csv
│       └── adaptation.csv
├── scripts/
│   ├── run_pipeline.py                  # Full end-to-end training & evaluation CLI
│   ├── evaluate_outputs.py              # Recompute & verify saved CSV summaries
│   ├── generate_diagrams.py             # Render pipeline & architecture diagrams
│   └── generate_figures.py              # Render CSV-based summary figures
├── src/
│   └── cxr_dg/
│       ├── __init__.py
│       ├── config.py                    # ExperimentConfig & YAML profile loader
│       ├── data/                        # kaggle_loader, splits, dataset
│       ├── models/                      # backbones (ResNet-50, DenseNet-121, EfficientNet-B0)
│       ├── training/                    # trainer, adaptation
│       ├── evaluation/                  # metrics, aggregation
│       ├── explainability/              # gradcam, lung focus
│       ├── visualization/               # plots, diagrams, summary_plots
│       └── utils/                       # reproducibility
├── tests/                               # Unit & integration tests (config, splits, metrics, tables)
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

[Back to Top](#table-of-contents)

---

<a id="11-quick-start--reproduction"></a>
## 11. Quick Start & Reproduction

### Environment Setup

```bash
git clone https://github.com/aqsaakram00109/cxr-pneumonia-domain-generalization.git
cd cxr-pneumonia-domain-generalization
python -m venv .venv
# Linux/macOS: source .venv/bin/activate | Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### Run End-to-End Pipeline

```bash
# Full benchmark (3 models x 3 seeds, GPU required)
python scripts/run_pipeline.py --config configs/default.yaml --profile full

# Fast GPU verification (2 models x 1 seed)
python scripts/run_pipeline.py --config configs/fast.yaml --profile fast

# Quick CPU smoke test
python scripts/run_pipeline.py --config configs/quick.yaml --allow-cpu
```

### Verify Outputs, Regenerate Figures & Run Tests

```bash
# Verify & summarize saved CSV benchmark tables (no GPU required)
python scripts/evaluate_outputs.py --tables-dir outputs/tables

# Regenerate pipeline/architecture diagrams and CSV-based summary figures
python scripts/generate_diagrams.py
python scripts/generate_figures.py

# Run unit & integration tests
python -m unittest discover -s tests -v
```

Alternatively, open [`notebooks/cxr_domain_generalization.ipynb`](notebooks/cxr_domain_generalization.ipynb) in Google Colab or Kaggle Notebooks with a GPU runtime.

[Back to Top](#table-of-contents)

---

<a id="12-limitations--future-work"></a>
## 12. Limitations & Future Work

### Limitations
- **Disease-Mix Difference:** The external cohort includes only *viral* pneumonia in adults, whereas the internal training set spans pediatric bacterial and viral pneumonia (mitigated via matched viral-only evaluation).
- **Curator Labels:** Ground-truth labels derive from original dataset curators rather than re-adjudication by an independent radiologist panel.
- **Missing External Patient IDs:** The external dataset lacks patient-level identifiers, preventing patient-grouped splitting in the few-shot adaptation experiment.
- **Shortcut Risk:** Quantitative Lung Focus analysis shows suboptimal pulmonary concentration, demonstrating that internal high AUROC does not guarantee causal feature reliance.
- **Clinical Disclaimer:** This repository is a **research prototype only** and is not cleared for clinical diagnosis or patient triage.

### Future Work
1. **Lung-Masked / Segmentation-Guided Training:** Suppress background tokens, borders, and lateral markers via lung-crop pre-processing or attention-regularized training.
2. **Post-Hoc Calibration & Threshold Adaptation:** Evaluate temperature scaling, Platt scaling, and prevalence-adjusted operating points across multi-hospital cohorts.
3. **Domain Generalization Methods:** Benchmark test-time augmentation, invariant risk minimization (IRM), and self-supervised CXR foundation backbones.

[Back to Top](#table-of-contents)

---

<a id="13-author"></a>
## 13. Author

**Aqsa Akram**  
5th Semester, Artificial Intelligence  
- **Email:** [aqsaakram00109@gmail.com](mailto:aqsaakram00109@gmail.com)  
- **LinkedIn:** [linkedin.com/in/aqsa-akram-779901364](https://www.linkedin.com/in/aqsa-akram-779901364)  
- **GitHub:** [github.com/aqsaakram00109](https://github.com/aqsaakram00109)

[Back to Top](#table-of-contents)
