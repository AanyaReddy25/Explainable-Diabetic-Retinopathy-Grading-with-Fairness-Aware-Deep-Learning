# Explainable Diabetic Retinopathy Grading with Fairness-Aware Deep Learning

Diabetic Retinopathy (DR) is a leading cause of preventable blindness worldwide, and early detection through manual fundus image grading is time-consuming and prone to inter-observer variability. This project implements an end-to-end deep learning pipeline that automates DR severity grading (Grades 0–4) from retinal fundus images using an EfficientNet-based architecture. Beyond classification, it integrates a triple explainability framework (Grad-CAM, Integrated Gradients, LIME) to make predictions interpretable for clinicians, and includes a fairness audit module that evaluates model performance across retinal pigmentation levels to detect potential demographic bias.

---

## Features

- **Age-Invariant Preprocessing** — Ben Graham's Gaussian Difference + CLAHE normalization across patient demographics
- **EfficientNet Backbone** — Transfer learning with Quadratic Weighted Kappa (QWK) optimization for ordinal DR grading
- **Triple XAI Framework** — Grad-CAM (regional), Integrated Gradients (pixel-level), and LIME (superpixel) explanations
- **Fairness Audit** — Pigmentation-stratified evaluation with Equalized Odds and Demographic Parity metrics
- **Test-Time Augmentation (TTA)** — Multi-augmentation ensemble for improved prediction stability
- **External Validation** — Generalizability assessment on the Messidor-2 dataset
- **Focal Loss & Class Balancing** — Handles severe class imbalance via Focal Loss and weighted random sampling

---

## Tech Stack

| Category | Tools |
|---|---|
| Deep Learning | PyTorch, timm (EfficientNet) |
| Image Processing | OpenCV, Pillow, Albumentations |
| Explainability (XAI) | Captum, LIME |
| ML & Metrics | scikit-learn, SciPy |
| Visualization | Matplotlib, Seaborn |
| Data Handling | Pandas, NumPy |
| Duplicate Detection | ImageHash (pHash) |

---

## Project Architecture

```
Input (Retinal Fundus Images)
        │
        ▼
┌─────────────────────┐
│  Data Preparation    │  ← Stratified splits, pHash deduplication
└────────┬────────────┘
         ▼
┌─────────────────────┐
│  Preprocessing       │  ← Ben Graham + CLAHE (age/ethnicity invariant)
└────────┬────────────┘
         ▼
┌─────────────────────┐
│  Model Training      │  ← EfficientNet, class-weighted loss, QWK metric
└────────┬────────────┘
         ▼
┌─────────────────────┐
│  Evaluation + TTA    │  ← Sealed test set, confusion matrix
└────────┬────────────┘
         ▼
┌────────┴─────────────────────────────────┐
│          Explainability (XAI)            │
│  Grad-CAM │ Integrated Gradients │ LIME  │
└────────┬─────────────────────────────────┘
         ▼
┌─────────────────────┐
│  Fairness Audit      │  ← Pigmentation-stratified bias analysis
└────────┬────────────┘
         ▼
┌─────────────────────┐
│  External Validation │  ← Messidor-2 generalizability check
└─────────────────────┘
```

---

## Repository Structure

| File | Description |
|------|-------------|
| `01_data_preparation.ipynb` | Dataset loading, class distribution analysis, stratified train/val/test splits, pHash duplicate detection |
| `02_preprocessing.ipynb` | Ben Graham's Gaussian Difference and CLAHE pipeline for age-invariant image normalization |
| `03_model_training.ipynb` | EfficientNet training with class-weighted cross-entropy, AdamW optimizer, cosine annealing |
| `03_model_training_fast.ipynb` | Optimized variant with cached preprocessing, Focal Loss, and WeightedRandomSampler |
| `04_evaluation_gradcam.ipynb` | Sealed test-set evaluation, confusion matrices, Grad-CAM visual explanations |
| `05_xai_advanced.ipynb` | Integrated Gradients and LIME with triple XAI comparison panels |
| `06_fairness_audit.ipynb` | Pigmentation proxy estimation, per-group metrics, fairness analysis |
| `07_external_validation.ipynb` | Model generalization assessment on the Messidor-2 external dataset |
| `requirements.txt` | Python package dependencies |

---

## Installation & Setup

### Prerequisites
- Python 3.8 or higher
- CUDA 11.0+ (optional, for GPU acceleration)

### Steps

```bash
# Clone the repository
git clone https://github.com/AanyaReddy25/Explainable-Diabetic-Retinopathy-Grading-with-Fairness-Aware-Deep-Learning.git
cd Explainable-Diabetic-Retinopathy-Grading-with-Fairness-Aware-Deep-Learning

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dataset
This project uses the [APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection) dataset. Download and place the data under a `data/` directory as referenced in the notebooks. For external validation, the [Messidor-2](https://www.adcis.net/en/third-party/messidor2/) dataset is used.

> **Note:** Update the `PROJECT_ROOT` path in each notebook to match your local directory structure before running.

---

## How to Run

Execute the notebooks sequentially:

1. **`01_data_preparation.ipynb`** — Prepare dataset, verify integrity, create stratified splits
2. **`02_preprocessing.ipynb`** — Apply Ben Graham + CLAHE preprocessing pipeline
3. **`03_model_training.ipynb`** — Train EfficientNet model (or use `03_model_training_fast.ipynb` for the cached variant)
4. **`04_evaluation_gradcam.ipynb`** — Evaluate on test set and generate Grad-CAM heatmaps
5. **`05_xai_advanced.ipynb`** — Generate Integrated Gradients and LIME explanations
6. **`06_fairness_audit.ipynb`** — Run pigmentation-stratified fairness analysis
7. **`07_external_validation.ipynb`** — Validate on Messidor-2 dataset

---

## Sample Outputs

The pipeline generates the following types of outputs:

- **Class Distribution Charts** — DR grade distribution across the APTOS dataset
- **Preprocessing Comparisons** — Before/after grids showing Ben Graham + CLAHE normalization effects
- **Grad-CAM Heatmaps** — Attention maps highlighting retinal regions influencing predictions
- **Triple XAI Panels** — Side-by-side comparison of Grad-CAM, Integrated Gradients, and LIME per grade
- **Fairness Reports** — Per-group accuracy, sensitivity, and fairness metric tables across pigmentation levels
- **Confusion Matrices** — Normalized and raw count matrices for test-set performance

---

## Contributors

| Name | GitHub |
|------|--------|
| Aanya Reddy | [@AanyaReddy25](https://github.com/AanyaReddy25) |
| Contributor 2 | *To be updated* |

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- Ben Graham's preprocessing method from the [Kaggle DR Detection Competition (2015)](https://www.kaggle.com/c/diabetic-retinopathy-detection)
- [APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection) dataset
- [EfficientNet](https://arxiv.org/abs/1905.11946) architecture by Google Research
- [Captum](https://captum.ai/) library for Integrated Gradients
- [LIME](https://github.com/marcotcr/lime) for model-agnostic explanations
