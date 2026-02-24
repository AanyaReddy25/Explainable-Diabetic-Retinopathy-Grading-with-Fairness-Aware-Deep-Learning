# Explainable Diabetic Retinopathy Grading with Fairness-Aware Deep Learning

Diabetic Retinopathy (DR) is a leading cause of preventable blindness worldwide, yet early detection through manual fundus image grading is time-consuming and prone to inter-observer variability. This project implements an end-to-end deep learning pipeline that automates DR severity grading (Grades 0–4) from retinal fundus images using an EfficientNet-based architecture. It goes beyond classification by integrating a triple explainability framework (GradCAM, Integrated Gradients, LIME) to make predictions interpretable for clinicians, and includes a fairness audit module that evaluates model performance across different retinal pigmentation levels to detect potential demographic bias.

---

## Features

- **Age-Invariant Preprocessing** — Ben Graham's Gaussian Difference + CLAHE to normalize across patient demographics (age, skin tone, camera variation)
- **EfficientNet-B3 Backbone** — Transfer learning with Quadratic Weighted Kappa optimization for ordinal DR grading
- **Triple XAI Framework** — GradCAM (regional), Integrated Gradients (pixel-level), and LIME (superpixel) explanations
- **Fairness Audit** — Pigmentation-stratified evaluation with Equalized Odds and Demographic Parity metrics
- **Test-Time Augmentation (TTA)** — Improved prediction stability during inference
- **External Validation** — Generalizability assessment on Messidor-2 dataset

---

## Tech Stack

| Category | Tools |
|---|---|
| Deep Learning | PyTorch, timm (EfficientNet) |
| Image Processing | OpenCV, Pillow, Albumentations |
| Explainability (XAI) | Captum, LIME |
| ML / Metrics | scikit-learn, SciPy |
| Visualization | Matplotlib, Seaborn |
| Data Handling | Pandas, NumPy |
| Duplicate Detection | ImageHash (pHash) |

---

## Project Architecture

```
Input (Fundus Images)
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
│  Model Training      │  ← EfficientNet-B3, class-weighted CE loss, QWK metric
└────────┬────────────┘
         ▼
┌─────────────────────┐
│  Evaluation          │  ← Sealed test set, confusion matrix, TTA
└────────┬────────────┘
         ▼
┌────────┴────────────────────────────────┐
│          Explainability (XAI)           │
│  GradCAM │ Integrated Gradients │ LIME  │
└────────┬────────────────────────────────┘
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
| `02_preprocessing.ipynb` | RetinaPreprocessor class — Ben Graham's Gaussian Difference and CLAHE for age-invariant normalization |
| `03_model_training.ipynb` | EfficientNet-B3 training with class-weighted cross-entropy, AdamW optimizer, and cosine annealing scheduler |
| `03_model_training_fast.ipynb` | Optimized training variant with cached preprocessing for faster iteration |
| `04_evaluation_gradcam.ipynb` | Sealed test-set evaluation, confusion matrices, GradCAM visual explanations |
| `05_xai_advanced.ipynb` | Integrated Gradients and LIME implementations with triple XAI comparison |
| `06_fairness_audit.ipynb` | Pigmentation proxy estimation, per-group metrics, Equalized Odds and Demographic Parity analysis |
| `07_external_validation.ipynb` | Model generalization assessment on the Messidor-2 external dataset |
| `requirements.txt` | Python package dependencies |
| `1.png`, `output.png` | Sample output visualizations |

---

## Installation & Setup

### Prerequisites
- Python 3.8 or higher
- CUDA 11.0+ (optional, for GPU acceleration)

### Steps

```bash
# Clone the repository
git clone https://github.com/Vignan2659/Explainable-Diabetic-Retinopathy-Grading-with-Fairness-Aware-Deep-Learning.git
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

---

## How to Run

Execute the notebooks sequentially:

1. **`01_data_preparation.ipynb`** — Prepare dataset, verify integrity, create stratified splits
2. **`02_preprocessing.ipynb`** — Apply Ben Graham + CLAHE preprocessing pipeline
3. **`03_model_training.ipynb`** — Train EfficientNet model (or use `03_model_training_fast.ipynb` for cached version)
4. **`04_evaluation_gradcam.ipynb`** — Evaluate on test set and generate GradCAM heatmaps
5. **`05_xai_advanced.ipynb`** — Generate Integrated Gradients and LIME explanations
6. **`06_fairness_audit.ipynb`** — Run pigmentation-stratified fairness analysis
7. **`07_external_validation.ipynb`** — Validate on Messidor-2 dataset

> **Note:** Update the `PROJECT_ROOT` path in each notebook to match your local directory structure before running.

---

## Sample Outputs

The pipeline generates the following types of outputs:

- **Class Distribution Charts** — Bar and pie charts showing DR grade distribution across the APTOS dataset
- **Preprocessing Comparisons** — Before/after grids demonstrating the effect of Ben Graham + CLAHE normalization
- **GradCAM Heatmaps** — Overlaid attention maps showing which retinal regions influence the model's prediction
- **Triple XAI Panels** — Side-by-side comparison of GradCAM, Integrated Gradients, and LIME for each DR grade
- **Fairness Reports** — Per-group accuracy, sensitivity, and fairness metric tables across pigmentation levels
- **Confusion Matrices** — Normalized and raw count matrices for test-set performance

---

## Contributors

| Name | GitHub |
|------|--------|
| Vignan Karthikeya | [@Vignan2659](https://github.com/Vignan2659) |
| Contributor 2 | *Update here* |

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
