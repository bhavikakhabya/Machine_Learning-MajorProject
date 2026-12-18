# Breast Cancer Tumour Classifier (Case Study 29)

An end-to-end supervised Machine Learning project that classifies breast tumours as **Benign (`B`)** or **Malignant (`M`)** from digitized Fine Needle Aspirate (FNA) cell-nucleus measurements using a **Support Vector Machine (SVM)**, accompanied by an interactive **Streamlit** web application for batch CSV prediction and downloadable diagnostic reports.

> **Disclaimer:** This project is developed strictly for educational and academic purposes (B.Tech CSE 2025–29, Semester III — Machine Learning Case Study 29). It is not a medical diagnosis tool and must not be used for clinical decisions.

---

## Project Highlights

- **Dataset:** Breast Cancer Wisconsin Diagnostic dataset (`Dataset/data.csv` — 569 records, 30 numerical nuclear features; 357 Benign / 212 Malignant).
- **Leakage-Free Preprocessing:** Removes trailing empty column (`Unnamed: 32`) and identifier (`id`), applies an **80/20 stratified split** (`455` train / `114` test, `random_state=42`), and fits `StandardScaler` exclusively on training data.
- **SVM Evaluation & Benchmarking:**
  - **Baseline Linear SVM (`C=1`):** **96.49%** test accuracy, **100.00%** specificity, **90.48%** sensitivity (`38` support vectors).
  - **Tuned Linear SVM (`C=0.1`):** **98.25%** test accuracy, **100.00%** specificity, **95.24%** sensitivity (`52` support vectors).
  - **Linear vs. RBF Kernel (`C=1`):** Linear achieves **96.49%** (`38` SVs) vs. RBF **97.37%** (`107` SVs).
  - **2D Decision Boundary:** Visualizes hyperplane, ±1 margin bands, and support vectors using scaled `radius_mean` and `texture_mean`.
- **Interactive Web App (`app.py`):** Upload a CSV file, inspect dataset metrics & preview, run validated batch predictions, view Benign/Malignant counts, and export `tumour_prediction_results.csv`.

---

## Repository Structure

```text
ML-MajorProject/
├── Dataset/
│   └── data.csv                  # Breast Cancer Wisconsin Diagnostic dataset (569 x 33)
├── src/
│   └── ml_majorproject/
│       └── __init__.py           # Package entry module
├── Tumour_Classifier.ipynb       # EDA, preprocessing, SVM training, tuning, plots & export
├── app.py                        # Streamlit web application for batch CSV inference
├── svm_tumour_model.pkl          # Serialized SVC(kernel="linear", C=1) model
├── scaler.pkl                    # Serialized StandardScaler fitted on training split
├── feature_names.pkl             # Ordered list of 30 training feature names
├── Case_Study_29_Report.pdf      # Complete academic Case Study 29 report
├── pyproject.toml                # Project metadata & build configuration (uv_build)
├── requirements.txt              # Python runtime dependencies
└── README.md                     # Project documentation
```

---

## Machine Learning Pipeline

1. **Data Cleaning & Audit (`Tumour_Classifier.ipynb`)**
   - Drops `Unnamed: 32` (569 missing values) and `id`.
   - Verifies zero duplicate rows and zero nulls across all 30 predictive features.
   - Maps target `diagnosis`: `B -> 0` (Benign) and `M -> 1` (Malignant).
2. **Exploratory Data Analysis**
   - Class distribution countplot (`357` Benign vs. `212` Malignant).
   - `radius_mean` histogram and diagnosis-grouped boxplot.
   - Correlation heatmap across `radius_mean`, `perimeter_mean`, and `area_mean` (`r = 0.9979` between radius and perimeter; `r = 0.9874` between radius and area).
3. **Splitting & Feature Standardization**
   - Stratified split: `455` training samples (`285` B, `170` M) and `114` testing samples (`72` B, `42` M).
   - `StandardScaler` fitted on `X_train` and applied to `X_test` and inference CSV inputs.
4. **Model Training, Tuning & Comparison**

| Model Configuration | Test Accuracy | Confusion Matrix `[TN, FP; FN, TP]` | Sensitivity (M Recall) | Specificity (B Recall) | Malignant F1 | Support Vectors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SVC(kernel="linear", C=0.1)` | **98.25%** | `[[72, 0], [2, 40]]` | **95.24%** | 100.00% | **97.56%** | 52 (`[26, 26]`) |
| `SVC(kernel="linear", C=1)` *(saved)* | 96.49% | `[[72, 0], [4, 38]]` | 90.48% | 100.00% | 95.00% | 38 (`[19, 19]`) |
| `SVC(kernel="linear", C=10)` | 97.37% | `[[72, 0], [3, 39]]` | 92.86% | 100.00% | 96.30% | 30 (`[18, 12]`) |
| `SVC(kernel="rbf", C=1)` | 97.37% | `[[72, 0], [3, 39]]` | 92.86% | 100.00% | 96.30% | 107 (`[50, 57]`) |

5. **Artifact Serialization**
   - Exports `svm_tumour_model.pkl`, `scaler.pkl`, and `feature_names.pkl` using `joblib`.

---

## Quickstart & Running Locally

### 1. Prerequisites
- Python `>= 3.10` (configured with Python `>= 3.14` in `pyproject.toml`)
- Core libraries (`requirements.txt`): `streamlit`, `pandas`, `numpy`, `scikit-learn`, `joblib`

### 2. Set Up Virtual Environment & Install Dependencies

```bash
# Using an existing virtual environment or creating a new one
python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the Streamlit Web Application

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (typically `http://localhost:8501`), upload `Dataset/data.csv` (or any CSV containing the 30 diagnostic features), and inspect:
- **Dataset Overview:** Total records and column count (`569` records, `33` columns for `Dataset/data.csv`).
- **Dataset Preview:** First 5 rows of the uploaded dataset.
- **Tumour Classification Results:** Summary counts (`Total Predictions: 569`, `Benign: 366`, `Malignant: 203` for the saved `C=1` model on `Dataset/data.csv`), record-by-record prediction table, and a **Download Prediction Report** button (`tumour_prediction_results.csv`).

### 4. Re-Run the Training Notebook (Optional)

```bash
jupyter notebook Tumour_Classifier.ipynb
```

---

## Input CSV Requirements (`app.py`)

Uploaded CSV files must contain all **30** cell-nucleus feature columns (`_mean`, `_se`, and `_worst` across `radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave points`, `symmetry`, and `fractal_dimension`).
- Optional metadata/label columns (`id`, `diagnosis`, `Unnamed: 32`) are stripped automatically before scaling.
- Missing required columns or non-numeric / missing values trigger explicit validation errors before prediction.

---

## Case Study Report

Full academic documentation—covering problem statement, dataset audit, EDA visualizations, preprocessing design, SVM mathematical formulation, evaluation metrics, live application screenshots, QA test log, risk register, and future scope—is available in [`Case_Study_29_Report.pdf`](./Case_Study_29_Report.pdf).

---

## Author

- **Name:** Bhavika Khabya
- **Roll Number:** 150096725198
- **Program:** B.Tech CSE 2025–29 (Semester III) — ITM Skills University
- **Subject:** Machine Learning (Case Study 29)
