# cxr-pneumonia-domain-generalization

**Domain Generalization, Calibration, and Explainability in Thoracic Radiography Classification**

**Abstract & Overview:**

Deep learning models trained on medical imaging frequently exhibit strong performance on internal validation sets while suffering significant degradation when deployed across external clinical domains due to distribution shifts (e.g., scanner hardware, acquisition protocols, and patient demographics). Furthermore, high predictive accuracy alone is insufficient for clinical deployment; models must produce well-calibrated probability estimates and rely on anatomically relevant pathological features rather than spurious background shortcuts.

This repository contains the training pipelines, evaluation benchmarks, statistical analyses, and explainability artifacts for a multi-domain thoracic radiography classification study. We systematically evaluate individual architectures and model ensembles across internal and out-of-distribution (OOD) external cohorts, quantifying the generalization gap, model calibration, and anatomical saliency alignment (Lung Focus).

Key Contributions

Multi-Run Statistical Rigor: Rather than reporting single-seed point estimates, all experiments are evaluated across multiple independent random seeds (results_per_run.csv), reporting aggregated Mean $\pm$ Standard Deviation (results_mean_sd.csv).

Ensemble Uncertainty & Performance: Evaluates probability-averaging/logit-ensembling (results_ensemble.csv) to mitigate single-model variance and improve OOD robustness.

Out-of-Distribution (OOD) Generalization Analysis: Explicitly quantifies the internal-to-external performance drop (generalization_gap.csv) across distinct clinical domains.

Anatomical Saliency Verification (Grad-CAM & Lung Focus): Combines qualitative Gradient-weighted Class Activation Mapping (fig_gradcam_internal.png, fig_gradcam_external.png) with quantitative anatomical attention metrics (lung_focus.csv) to verify that model predictions are driven by pulmonary regions rather than hospital tokens or collimation borders.

Reliability & Calibration Assessment: Evaluates predictive confidence alignment via reliability diagrams and confusion matrices (fig_calibration_confusion.png).


**Experimental Methodology**

1. Datasets & Domain Splits

Internal Cohort (In-Distribution): [Insert Dataset Name, e.g., NIH ChestX-ray14 / CheXpert / MIMIC-CXR] — Partitioned at the patient level into training, validation, and internal test splits to prevent data leakage.

External Cohort (Out-of-Distribution): [Insert External Dataset Name, e.g., PadChest / VinDr-CXR / Local Clinical Cohort] — Held out entirely during training and hyperparameter tuning to serve as a strict benchmark for cross-domain generalization.

Domain Shift Characterization: Visualized in fig_domains.png, highlighting differences in intensity histograms, aspect ratios, and demographic distributions.

2. Model Architectures & Training Protocol

Backbones Evaluated: [Insert Architectures, e.g., DenseNet-121, ResNet-50, ConvNeXt-Tiny, EfficientNet-B0]

Optimization: Trained using [Insert Optimizer, e.g., AdamW] with an initial learning rate of [Insert LR, e.g., 1e-4], cosine annealing scheduler, and [Insert Loss Function, e.g., Binary Cross-Entropy / Focal Loss].

Reproducibility: Each architecture was trained across $N = \text{[Insert Number, e.g., 5]}$ independent random seeds. Training dynamics are logged in fig_training.png.

3. Quantitative Evaluation & Calibration

Models are evaluated using threshold-independent and threshold-dependent metrics:

Discrimination: Area Under the ROC Curve ($\text{AUROC}$), Area Under the Precision-Recall Curve ($\text{AUPRC}$), Sensitivity, Specificity, and F1-Score.

Generalization Gap ($\Delta$): Defined as:


$$\Delta_{\text{Metric}} = \text{Metric}_{\text{Internal}} - \text{Metric}_{\text{External}}$$


Detailed in generalization_gap.csv and illustrated in fig_gap.png.

Calibration: Assessed via Expected Calibration Error ($\text{ECE}$) and Brier Score (fig_calibration_confusion.png) to ensure predicted probabilities reflect true empirical risk.

4. Explainability & Quantitative Lung Focus

To audit models for shortcut learning (e.g., relying on portable X-ray text markers or pacemakers), Grad-CAM heatmaps are generated from the final convolutional block (fig_gradcam_internal.png & fig_gradcam_external.png).

We compute the Lung Focus Score (lung_focus.csv) by intersecting thresholded Grad-CAM activation maps ($M_{\text{CAM}}$) with binary anatomical lung segmentation masks ($M_{\text{Lung}}$):

$$\text{Lung Focus} = \frac{\sum_{i,j} \left( M_{\text{CAM}}(i,j) \cdot M_{\text{Lung}}(i,j) \right)}{\sum_{i,j} M_{\text{CAM}}(i,j) + \epsilon}$$

**Summary of Results:**

(Populate the table below with your headline figures from results_mean_sd.csv, results_ensemble.csv, and generalization_gap.csv)

Model / Strategy

Internal AUROC (Mean ± SD)

External AUROC (Mean ± SD)

Generalization Gap ($\Delta$)

External ECE $\downarrow$

Lung Focus Score $\uparrow$

[Backbone 1, e.g., ResNet-50]

0.XXX ± 0.XXX

0.XXX ± 0.XXX

-0.XXX

0.XXX

0.XXX

[Backbone 2, e.g., DenseNet-121]

0.XXX ± 0.XXX

0.XXX ± 0.XXX

-0.XXX

0.XXX

0.XXX

[Backbone 3, e.g., ConvNeXt]

0.XXX ± 0.XXX

0.XXX ± 0.XXX

-0.XXX

0.XXX

0.XXX

Multi-Model Ensemble

0.XXX

0.XXX

-0.XXX

0.XXX

0.XXX

**Key Takeaways:**

Discrimination & Ensembling: [Summarize findings from fig_roc.png and results_ensemble.csv, e.g., Ensembling improves external AUROC by +X.X% over the best single architecture.]

Domain Shift Resilience: [Summarize findings from fig_gap.png and generalization_gap.csv.]

Anatomical Grounding: [Summarize findings from lung_focus.csv and Grad-CAM figures, noting whether higher lung focus correlates with smaller generalization gaps.]

Installation & Reproduction

**Environment Setup:**


conda create -n thoracic-ood python=3.10 -y
conda activate thoracic-ood
pip install -r requirements.txt


**Reproducing the Evaluation & Figures:**

# 1. Run multi-seed evaluation on internal and external cohorts
python src/evaluate.py --config configs/eval_protocol.yaml --output_dir results_bundle/

# 2. Generate Grad-CAM overlays and compute Lung Focus metrics
python src/gradcam_analysis.py --weights_dir checkpoints/ --masks_dir data/lung_masks/

# 3. Aggregate statistics and render publication figures
python src/generate_figures.py --results_dir results_bundle/
