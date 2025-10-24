# Wine Quality Analysis and Classification

## **Data Source:** This analysis uses the Red Wine Quality dataset. [DataSet](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009)

## Project Objective

The main objective of this project is to build a Machine Learning model that can predict whether a wine is of **"Good Quality"** (Class 1) or **"Poor Quality"** (Class 0) based solely on its physicochemical properties (acidity, alcohol, sulfates, etc.).

---

## Workflow and Methodology

The analysis followed a standard Machine Learning workflow:

1.  **Exploratory Data Analysis (EDA) and Preprocessing:**
    - Review of **Quality Distribution** and confirmation of class imbalance.
    - Creation of the binary target column: `is_good`.
    - Calculation and visualization of the **Correlation Matrix** (Heatmap).
2.  **Data Preparation:**
    - **Variable Separation:** Definition of Features ($\mathbf{X}$) and Target ($\mathbf{y}$). **The `quality` column was dropped from $\mathbf{X}$ to prevent Data Leakage.**
    - **Splitting:** Separation into training (80%) and test (20%) sets.
    - **Scaling:** Use of `StandardScaler` on $\mathbf{X}$ to normalize the features.
3.  **Modeling and Evaluation:**
    - Implementation of the **Logistic Regression** model.
    - Strict evaluation using **Recall** for the minority class (Good Quality).

---

## Key Analysis Findings

### 1. Correlation and Dominant Variables

- The characteristic with the strongest **positive correlation** with quality is **Alcohol**.
- **Density** was observed to have a notably **negative correlation** with quality.

### 2. Class Imbalance

- The dataset was confirmed to be significantly imbalanced. The majority class ("Poor Quality" or 0) represents approximately **84%** of the data, which makes the _Accuracy_ metric unreliable.

---

## Model Performance (Logistic Regression)

A Logistic Regression model was trained on the scaled data. Its key metrics are:

| Metric                             | Result     | Interpretation                                                                                    |
| :--------------------------------- | :--------- | :------------------------------------------------------------------------------------------------ |
| **Precision (Accuracy)**           | **0.8656** | The model is correct 86.56% of the time overall. **This value is inflated** due to the imbalance. |
| **Recall (Class 1: Good Quality)** | **0.2766** | **The model only correctly identified 27.66% of the wines that are truly Good Quality.**          |

### Interpretation and Conclusion

The low **Recall value (0.2766)** is the main finding. It indicates that the model has serious problems with **False Negatives** (wines that are Good Quality but are predicted as Poor). The linear model is too simple to capture the complex interactions of the chemical properties.

### Recommended Next Steps

To achieve an acceptable _Recall_, the following strategies are suggested:

1.  **Test More Robust Models:** Implement a non-linear model, such as **Random Forest** or **Gradient Boosting**, which can better handle the complex relationships that the linear Logistic Regression model cannot see.
2.  **Imbalance Handling:** Apply **Oversampling** techniques (e.g., **SMOTE**) to the training set to balance the representation of the minority class.
