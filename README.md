# Module 2 — Titanic Analytics Pipeline

This directory contains the end-to-end data analysis and machine learning pipeline for the Titanic dataset. The pipeline is structured into two clearly ordered Jupyter notebooks that communicate via a shared CSV file, and a serialized model pipeline.

## Project Structure
- [01_eda.ipynb](file:///c:/Users/kiran/OneDrive/Documents/MASAI/Analytics Pipeline/analytics/01_eda.ipynb): Data loading, profiling, cleaning, univariate/bivariate analysis, and data storytelling.
- [02_modeling.ipynb](file:///c:/Users/kiran/OneDrive/Documents/MASAI/Analytics Pipeline/analytics/02_modeling.ipynb): Train/test splitting, preprocessing pipeline, model training, evaluation, class imbalance handling, hyperparameter tuning, regression side-task, and serialization.
- [titanic.csv](file:///c:/Users/kiran/OneDrive/Documents/MASAI/Analytics Pipeline/analytics/titanic.csv): Cleaned offline dataset produced by the EDA notebook and consumed by the modeling notebook.
- [best_pipeline.joblib](file:///c:/Users/kiran/OneDrive/Documents/MASAI/Analytics Pipeline/analytics/best_pipeline.joblib): Complete, end-to-end fitted model pipeline (ColumnTransformer + Random Forest).
- [plots/](file:///c:/Users/kiran/OneDrive/Documents/MASAI/Analytics Pipeline/analytics/plots): Exported visualization charts.

---

## Part A — Profiling, Cleaning, and the Data Story

### 1. Data Profiling & Missing Values
The raw Seaborn Titanic dataset contains **891 rows** and **15 columns**. We measured the following missing-value rates per column containing missing values:
- **`age`**: 177 missing values (**19.8653%**)
- **`embarked`**: 2 missing values (**0.2245%**)
- **`embark_town`**: 2 missing values (**0.2245%**)
- **`deck`**: 688 missing values (**77.2166%**)

#### Handling Strategies Applied:
- **`embarked` & `embark_town` (Under 5% missing)**: We dropped the 2 rows with missing values directly since this has a negligible impact on dataset volume.
- **`age` (5%–30% missing)**: We imputed the missing values with the **median age** of the dataset (`28.0` years), which is robust to outliers and represents a skewed age distribution well.
- **`deck` (Over 30% missing)**: The missing-value rate is extremely high (77.22%). Imputation would introduce massive noise and create arbitrary patterns. Therefore, we **dropped the entire `deck` column**.

### 2. Univariate Analysis & Outliers
We ran the Interquartile Range (IQR) outlier detection method on the cleaned data (889 rows):
- **Age**:
  - $Q_1 = 22.0$, $Q_3 = 35.0$, $IQR = 13.0$
  - Outlier Bounds: $[2.5, 54.5]$
  - Outlier Count: **65** passengers (mostly infants/toddlers under 2.5 years, and seniors over 54.5 years).
- **Fare**:
  - $Q_1 = 7.90$, $Q_3 = 31.00$, $IQR = 23.10$
  - Outlier Bounds: $[-26.76, 65.66]$
  - Outlier Count: **114** passengers (mostly premium class passengers paying high fares).

#### Fare Central Tendency & Skewness:
- **Mean**: `32.0967`
- **Median**: `14.4542`
- **Mode**: `8.0500`

Ordering of metrics: $Mean > Median > Mode$. This confirms that the distribution of `fare` is **right-skewed** (positively skewed), driven by a long tail of high-paying passengers.

### 3. Bivariate Analysis
#### Survival Rates:
- **By Sex**:
  - Female: **74.04%**
  - Male: **18.89%**
- **By Passenger Class (Pclass)**:
  - 1st Class: **62.62%**
  - 2nd Class: **47.28%**
  - 3rd Class: **24.24%**
- **By Sex and Pclass Combined**:
  - 1st Class Female: **96.74%**
  - 2nd Class Female: **92.11%**
  - 3rd Class Female: **50.00%**
  - 1st Class Male: **36.89%**
  - 2nd Class Male: **15.74%**
  - 3rd Class Male: **13.54%**

#### Correlation Heatmap & Strongest Correlations:
The 6x6 correlation matrix was computed on: `survived`, `pclass`, `age`, `sibsp`, `parch`, `fare`.
The two strongest absolute off-diagonal correlations are:
1. **`pclass` and `fare` ($-0.5482$)**: Moderate-to-strong negative correlation, confirming that higher-numbered classes (3rd class) correspond to much lower ticket fares.
2. **`sibsp` and `parch` ($0.4145$)**: Moderate positive correlation, representing passengers traveling together in family units (siblings/spouses and parents/children).

### 4. Multivariate "Data Story" Charts
We generated 4 distinct charts under [plots/](file:///c:/Users/kiran/OneDrive/Documents/MASAI/Analytics Pipeline/analytics/plots):
- **Chart 1: Survival Rate by Passenger Class and Sex** ([story_1_survival_sex_class.png](file:///c:/Users/kiran/OneDrive/Documents/MASAI/Analytics Pipeline/analytics/plots/story_1_survival_sex_class.png)): Shows that females had a massive survival advantage across all classes. 1st and 2nd class females survived at rates over 90%, whereas 3rd class males survived at only 13.5%.
- **Chart 2: Fare Distribution by Pclass and Survival** ([story_2_fare_class_survival.png](file:///c:/Users/kiran/OneDrive/Documents/MASAI/Analytics Pipeline/analytics/plots/story_2_fare_class_survival.png)): Demonstrates that within each class, survivors paid a higher median ticket price. This indicates that premium cabins located closer to the deck or safety routes carried a survival advantage.
- **Chart 3: Violin Plot of Age by Survival and Sex** ([story_3_age_sex_survival.png](file:///c:/Users/kiran/OneDrive/Documents/MASAI/Analytics Pipeline/analytics/plots/story_3_age_sex_survival.png)): Highlights that young children (bulge at bottom left) had a higher rate of survival, while males between 18 and 40 had the lowest survival rates.
- **Chart 4: Survival by Embarkation Town and Class** ([story_4_survival_embark_class.png](file:///c:/Users/kiran/OneDrive/Documents/MASAI/Analytics Pipeline/analytics/plots/story_4_survival_embark_class.png)): Shows that Cherbourg passengers had the highest survival rates across classes, potentially indicating social or cabin assignment differences.

### 5. Exploratory Z-Score Standardization
Age and Fare Z-score check on the full dataset:
- **Before**: Age Mean = `29.3152`, Std = `12.9849` | Fare Mean = `32.0967`, Std = `49.6975`
- **After**: Age Mean = `0.0000`, Std = `1.0000` | Fare Mean = `0.0000`, Std = `1.0000`
- Plotted comparison is saved at [standardization_check.png](file:///c:/Users/kiran/OneDrive/Documents/MASAI/Analytics Pipeline/analytics/plots/standardization_check.png).

---

## Part B — Predictive Modeling

### 1. Stratified Split
We split the data into 80% training (711 rows) and 20% test (178 rows) sets, stratifying on `survived`. Stratification guarantees that both train and test partitions reflect the exact class ratio of approximately **38.2% survivors** and **61.8% deceased**, protecting evaluations from sampling bias.

### 2. Preprocessing & Leakage Prevention
Categorical columns (`sex`, `embarked`) and numeric columns (`age`, `fare`, `sibsp`, `parch`, `pclass`) were processed inside a `ColumnTransformer`. Imputation values (medians and modes) and scaling statistics were strictly **fit only on the training set** and applied to the test set in transform-only mode to prevent data leakage.

### 3. Model Results & Comparison Table

#### Classification Performance Comparison
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **81.46%** | 79.66% | **69.12%** | **74.02%** | **86.10%** |
| **Decision Tree (Max Depth = 4)** | 80.90% | **81.48%** | 64.71% | 72.13% | 85.60% |
| **Random Forest (Base)** | 80.34% | 77.05% | **69.12%** | 72.87% | 82.99% |

#### Regression Performance (Predicting Fare)
| Metric | Value |
| :--- | :---: |
| **Mean Absolute Error (MAE)** | 21.0986 |
| **Root Mean Squared Error (RMSE)** | 41.7021 |
| **R-squared ($R^2$)** | 34.82% |
| **Adjusted R-squared** | 32.13% |

*Note: Classification and regression metrics evaluate different target types (binary classes vs continuous dollars) and are presented separately.*

---

### 4. Class Imbalance Handling Comparison
We evaluated the Random Forest model under three imbalance strategies:
1. **Baseline (No Handling)**: Precision = `77.05%`, Recall = `69.12%`, F1-Score = **`72.87%`**
2. **Class Weight (Balanced)**: Precision = `72.46%`, Recall = `73.53%`, F1-Score = **`72.99%`**
3. **SMOTE Oversampling**: Precision = `75.76%`, Recall = `73.53%`, F1-Score = **`74.63%`**

**Conclusion**: SMOTE oversampling worked best, achieving the highest F1-Score of **74.63%**. It improved the recall of survivors significantly (from 69.12% to 73.53%) by creating synthetic training samples, while maintaining a higher precision than the simpler class weight balancing technique.

---

### 5. GridSearchCV Hyperparameter Tuning
We tuned the Random Forest using a 5-fold GridSearchCV over `n_estimators`, `max_depth`, and `max_features` with `oob_score=True`:
- **Best Hyperparameters**: `{'max_depth': 10, 'max_features': 'log2', 'n_estimators': 200}`
- **Out-of-Bag (OOB) Score**: **82.28%**

---

### 6. Regression Residual Analysis & Heteroscedasticity
The residual plot for our Fare regression model ([regression_residuals.png](file:///c:/Users/kiran/OneDrive/Documents/MASAI/Analytics Pipeline/analytics/plots/regression_residuals.png)) shows a prominent funnel shape: residuals are small for lower predicted values but widen dramatically as predicted values increase. 

This confirms **heteroscedasticity** (non-constant variance). The variance of ticket prices is naturally higher at upper classes, causing the model to make larger errors on high-priced tickets. A log-transformation on the target or a generalized linear model would be recommended to correct this.

---

## Deployment Recommendation & Verification

### Recommendation
Based on the metrics, I recommend deploying **Logistic Regression** (or the hyperparameter-tuned **Random Forest** with SMOTE). Logistic Regression achieves the highest test accuracy (**81.46%**), F1-Score (**74.02%**), and AUC (**86.10%**) among the base models, indicating strong discriminative ability. It is highly interpretable, computationally cheap, and generalizes well without overfitting. Alternatively, the tuned Random Forest pipeline offers comparable robust performance with an out-of-bag validation score of **82.28%** and is less sensitive to multicollinearity.

### Verification of Serialized Pipeline
The entire best-performing pipeline (preprocessing `ColumnTransformer` + tuned `RandomForestClassifier`) is serialized to disk as `best_pipeline.joblib`. 

We verified it by reloading and predicting on raw, unprocessed input data:
```python
import joblib
import pandas as pd

# Load complete pipeline
pipeline = joblib.load('best_pipeline.joblib')

# Predict on new, raw input
raw_passenger = pd.DataFrame([{
    'pclass': 3,
    'sex': 'male',
    'age': 22.0,
    'sibsp': 1,
    'parch': 0,
    'fare': 7.25,
    'embarked': 'S'
}])

prediction = pipeline.predict(raw_passenger)
probability = pipeline.predict_proba(raw_passenger)[:, 1]

print(f"Prediction: {prediction[0]} (Deceased) | Probability of survival: {probability[0]:.4f}")
# Output verified: Prediction = 0, Probability = 0.1404
```
This confirms that the serialized pipeline works end-to-end on raw new inputs, ensuring seamless deployment.
