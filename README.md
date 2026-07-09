# 🌸 CodeAlpha — Task 1: Iris Flower Classification

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data-150458?logo=pandas&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20accuracy-100%25-brightgreen)
![Status](https://img.shields.io/badge/Status-Completed-success)

Machine Learning project completed as **Task 1/4** of the **CodeAlpha Data Science Internship**.
Goal: train and evaluate models that classify Iris flowers into three species — *setosa*, *versicolor*, *virginica* — from four simple measurements.

## 📌 Table of contents

- [Dataset](#-dataset)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Methodology](#️-methodology)
- [Results](#-results)
- [How to run](#-how-to-run)
- [Project structure](#-project-structure)
- [Concepts demonstrated](#-concepts-demonstrated)

## 📊 Dataset

| Property | Value |
|---|---|
| Samples | 150 (50 per species — perfectly balanced) |
| Features | `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm` |
| Target | `Species` (3 classes) |
| Missing values | None |

## 🔍 Exploratory Data Analysis

*Setosa* is linearly separable; *versicolor* and *virginica* overlap slightly on petal measurements.

![Pairwise feature distributions](images/iris_pairplot.png)

## ⚙️ Methodology

```mermaid
flowchart LR
    A["📄 Iris.csv"] --> B["🔍 EDA"]
    B --> C["✂️ Stratified 80/20 split"]
    C --> D["⚖️ StandardScaler (Pipeline)"]
    D --> E["🤖 LogReg / KNN / Tree"]
    E --> F["📈 Accuracy + CV + Confusion matrix"]
```

1. **EDA** — pairplot, correlation heatmap, boxplots to assess class separability
2. **Stratified 80/20 train/test split** — 10 samples of each species held out for testing
3. **Standardization inside a `Pipeline`** — scaler fitted on the training set only (no data leakage)
4. **Three models compared** — Logistic Regression, KNN (k=5), Decision Tree (max_depth=4)
5. **Evaluation** — test accuracy, 5-fold cross-validation, classification report, confusion matrix

## 🏆 Results

| Model | Test accuracy | 5-fold CV |
|---|---|---|
| **Logistic Regression** | **100%** | **96.7% ± 2.1%** |
| KNN (k=5) | 96.7% | 96.7% ± 5.2% |
| Decision Tree (depth=4) | 93.3% | 95.3% ± 3.4% |

![Confusion matrix and feature importance](images/iris_eval.png)

**Key insights**

- *Setosa* is trivially separable (much smaller petals) — 100% for every model.
- The rare errors all sit on the *versicolor / virginica* boundary, where the classes overlap.
- **Petal length (55%) + petal width (44%)** carry ~98% of the discriminative information; sepal measurements are nearly useless.
- Cross-validation (~96.7%) is the trustworthy estimate — a perfect score on a single 30-sample split is partly luck.

**Example prediction**

```python
sample = [[5.9, 3.0, 5.1, 1.8]]  # sepal length/width, petal length/width (cm)
best_model.predict(sample)       # -> 'Iris-virginica'
```

## 🚀 How to run

```bash
git clone https://github.com/ahmedaytblq0/CodeAlpha_IrisFlowerClassification.git
cd CodeAlpha_IrisFlowerClassification
pip install scikit-learn pandas matplotlib seaborn notebook
jupyter notebook CodeAlpha_Iris_Classification_clean.ipynb
```

Then **Run All** — the notebook goes from data loading to final prediction in order.

## 📁 Project structure

```
├── CodeAlpha_Iris_Classification_clean.ipynb   # Full pipeline: EDA → training → evaluation → prediction
├── Iris.csv                                    # Dataset (150 rows)
├── images/                                     # Charts used in this README
│   ├── iris_pairplot.png
│   └── iris_eval.png
├── README.md
└── TODO.md
```

## 🧠 Concepts demonstrated

- Stratified train/test splitting and why it matters on small datasets
- Leakage-free preprocessing with `Pipeline` + `StandardScaler`
- Accuracy vs precision / recall / F1 — reading a classification report
- Cross-validation as a robustness check against lucky splits
- Feature importance and model interpretability (decision tree)

## 👤 Author

**Ahmed Ait Blaq** — Data Engineering student
CodeAlpha Data Science Internship — 2026

[![GitHub](https://img.shields.io/badge/GitHub-ahmedaytblq0-181717?logo=github)](https://github.com/ahmedaytblq0)
