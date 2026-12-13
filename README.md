# Water Quality Prediction and Analysis
Using machine learning to predict water potability helps students understand how data-driven screening tools can support early analysis alongside traditional testing. 

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-orange?logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)
An end-to-end supervised machine learning project for analyzing physicochemical water quality measurements and predicting drinking water **Potability** (`0` = Non-Potable, `1` = Potable), developed under the **VOIS AICTE Batch 2 (2026–2027)** program.

---

## Project Overview

Determining whether water is safe to drink depends on multiple interacting chemical and physical parameters rather than any single threshold. Raw water-testing spreadsheets often contain missing sensor readings, extreme outliers, and imbalanced class distributions that make direct modeling unreliable.

This project implements a leakage-free classification workflow from exploratory data analysis (EDA) to model comparison, feature importance inspection, and pipeline serialization—while explicitly documenting why ML screening models cannot replace certified laboratory water safety testing.

---

## Dataset Summary (`water_potability.csv`)

- **Dimensions:** `3,276` samples × `10` columns (`9` continuous `float64` measurements + `1` binary `int64` target)
- **Duplicates:** `0` exact duplicate rows
- **Target Distribution (`Potability`):**
  - `0` (Non-Potable): **1,998 samples (`60.99%`)**
  - `1` (Potable): **1,278 samples (`39.01%`)**
- **Missing Values (`1,265` rows / `38.61%` contain at least one blank):**
  - `Sulfate`: **781 missing (`23.84%`)**
  - `ph`: **491 missing (`14.99%`)**
  - `Trihalomethanes`: **162 missing (`4.95%`)**

### Features
| Feature | Description |
| :--- | :--- |
| `ph` | Acid–base balance of water (`0.00` to `14.00`) |
| `Hardness` | Capacity of water to precipitate soap (calcium & magnesium salts) |
| `Solids` | Total dissolved solids (TDS) in ppm |
| `Chloramines` | Amount of chloramine disinfectant in ppm |
| `Sulfate` | Dissolved sulfate concentration in mg/L |
| `Conductivity` | Electrical conductivity of water in μS/cm |
| `Organic_carbon` | Total organic carbon (TOC) in ppm |
| `Trihalomethanes` | Disinfection by-products (THMs) in μg/L |
| `Turbidity` | Measure of light-emitting property / suspended solids in NTU |
| `Potability` | **Target:** `1` = Potable (safe), `0` = Non-Potable (unsafe) |

---

## Repository Structure

```text
├── Water_Quality_Prediction_VOIS_Batch2.ipynb   # Main analysis & modeling notebook
├── water_potability.csv                         # Input dataset
├── water_potability_rf_pipeline.joblib          # Saved Random Forest preprocessing + model pipeline
├── requirements.txt                             # Python dependencies
└── README.md                                    # Project documentation
```

---

## Methodology & Workflow

1. **Data Inspection & Cleaning:** Verified schema, data types, summary statistics, duplicate count (`0`), missing-value proportions, and IQR outliers (`325` rows / `9.92%`). Outliers were intentionally retained because extreme values (such as extreme `ph` and `Organic_carbon`, where `~76%` of outliers are non-potable) represent genuine water-safety signals rather than data-entry errors.
2. **Exploratory Data Analysis (EDA):** Visualized class balance, overlapping density histograms, class-wise outlier boxplots, and a correlation heatmap. All feature-to-target Pearson correlations fall between `-0.03` and `+0.03`, confirming non-linear relationships.
3. **Leakage-Free Preprocessing (`Pipeline`):**
   - Applied an **80/20 stratified train–test split** (`2,620` train / `656` test, `random_state=42`) to preserve the `61% / 39%` target ratio.
   - Wrapped `SimpleImputer(strategy='median')` inside Scikit-Learn `Pipeline` objects so imputation medians (`ph = 7.035`, `Sulfate = 333.074`, `Trihalomethanes = 66.566`) were learned **strictly from `X_train`**, preventing test-set data leakage.
   - Applied `StandardScaler()` only to linear models (`LogisticRegression`), leaving scale-invariant tree models unscaled.
4. **Model Training & Evaluation:** Trained and compared five pipelines across **Accuracy, Precision, Recall, F1-Score, and Confusion Matrices**, followed by feature importance analysis and serialized inference testing.

---

## Model Performance Comparison (Test Set, `n = 656`)

| Model | Accuracy | Precision | Recall | F1-Score | False Positives (Unsafe → Safe) | False Negatives (Safe → Unsafe) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Balanced)** | `0.5244` | `0.4146` | `0.5312` | **`0.4658`** | `192` | `120` |
| **Random Forest** *(Selected)* | `0.6677` | `0.6484` | `0.3242` | `0.4323` | `45` | `173` |
| **Random Forest (Balanced)** | **`0.6707`** | **`0.6786`** | `0.2969` | `0.4130` | **`36`** | `180` |
| **Decision Tree (`max_depth=8`)** | `0.6372` | `0.5750` | `0.2695` | `0.3670` | `51` | `187` |
| **Logistic Regression (Default)** | `0.6098` | `0.0000` | `0.0000` | `0.0000` | `0` | `256` |

### Key Takeaways
- **Accuracy Paradox:** Default `LogisticRegression` predicts `0` for every test row, scoring `60.98%` accuracy with `0.00` Precision, Recall, and F1—demonstrating why accuracy alone is unreliable on imbalanced data.
- **Safety-Focused Model Selection:** Although `Logistic Regression (Balanced)` achieved the highest raw F1-score (`0.4658`), it produced **192 False Positives** (misclassifying 192 unsafe samples as safe). **Random Forest** delivered the best practical balance (`66.77%` Accuracy, `64.84%` Precision, `0.4323` F1, and only `45` False Positives).
- **Feature Importance:** Random Forest distributed importance evenly across all 9 features (`9.58%`–`12.93%`), led by **`ph` (`12.93%`)**, **`Sulfate` (`12.76%`)**, **`Hardness` (`12.31%`)**, **`Chloramines` (`11.57%`)**, and **`Solids` (`11.25%`)**. In the Decision Tree, `ph` (`24.03%`), `Chloramines` (`19.85%`), and `Sulfate` (`16.39%`) dominated early splits.

---

## Quick Start & Usage

### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>
pip install -r requirements.txt
```

### 2. Run the Notebook
Open `Water_Quality_Prediction_VOIS_Batch2.ipynb` in **Google Colab** or **Jupyter Notebook** and run all cells sequentially.

### 3. Predict on a New Sample Using the Saved Pipeline
Because the saved `.joblib` artifact bundles both `SimpleImputer` and `RandomForestClassifier`, it safely handles raw inputs—even with missing values (`np.nan`):

```python
import joblib
import numpy as np
import pandas as pd

model = joblib.load("water_potability_rf_pipeline.joblib")

sample = pd.DataFrame([{
    "ph": 7.27,
    "Hardness": 155.16,
    "Solids": 31161.37,
    "Chloramines": 3.18,
    "Sulfate": 244.80,
    "Conductivity": 506.01,
    "Organic_carbon": 17.39,
    "Trihalomethanes": 73.12,
    "Turbidity": 3.79
}])

prediction = model.predict(sample)[0]
probabilities = model.predict_proba(sample)[0]

print("Prediction:", "Potable (1)" if prediction == 1 else "Non-Potable (0)")
print(f"Confidence -> Non-Potable: {probabilities[0]:.2%} | Potable: {probabilities[1]:.2%}")
```

---

## Limitations & Drinking Water Safety Disclaimer

> **Disclaimer:** This model is built strictly for educational analysis and early screening exploration. **It is NOT a substitute for certified laboratory testing or regulatory drinking-water standards.**

- **Missing Critical Hazards:** The dataset contains no microbiological measurements (e.g., *E. coli*, total coliforms, viruses, parasites) and no toxic heavy metals or chemical contaminants (lead, arsenic, mercury, nitrates, fluoride, pesticides).
- **High Missingness & Data Artifacts:** Nearly `24%` of `Sulfate` and `15%` of `ph` values are missing and imputed with training medians. Additionally, `Solids` averages `~22,014 ppm`, far exceeding standard WHO/BIS drinking-water TDS guidelines (`500–1,000 mg/L`), indicating synthetic or non-standard data characteristics.
- **Moderate Predictive Ceiling:** Even the top-performing Random Forest model reaches `~67%` test accuracy and still produces False Positives, which is unacceptable as standalone proof that water is safe to consume.

---

## Future Improvements

- Hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`) and decision-threshold tuning to further minimize False Positives.
- Benchmarking gradient-boosted ensembles (`XGBoost`, `LightGBM`, `CatBoost`) and iterative/KNN imputation inside cross-validated pipelines.
- Incorporating microbiological and heavy-metal laboratory parameters alongside IoT sensor streams for real-world monitoring prototypes.

---

## Tech Stack

- **Language:** Python
- **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`
- **Platform:** Google Colab

---

## Author

**Harsh Aanand**  
B.Tech in Computer Science and Engineering (2023–2027)  
Shri Phanishwar Nath Renu Engineering College (SPNREC), Araria — Bihar Engineering University, Patna
