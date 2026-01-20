# 🏡 House Prices: Advanced Regression Techniques

## 📌 Competition Overview

This notebook is a solution for the Kaggle competition **House Prices: Advanced Regression Techniques**.
The objective is to **predict house sale prices** based on various numerical and categorical features.
The evaluation metric used is **Root Mean Squared Logarithmic Error (RMSLE)**.

---

## 📁 Dataset
https://www.kaggle.com/competitions/home-data-for-ml-course

Solution Notebook https://www.kaggle.com/code/payaldhokane/housing-prices-comp-prediction

## 🧰 Libraries Used

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_log_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
```

---

## 🔍 Exploratory Data Analysis (EDA)

* Checked dataset shape and column types
* Identified missing values
* Analyzed distributions of important numerical features
* Studied correlations with `SalePrice`

---

## 🛠️ Data Preprocessing

* Separated features and target variable
* Filled missing numerical values with median
* Filled missing categorical values with most frequent category
* Applied **One-Hot Encoding** for categorical features
* Applied **log transformation** on `SalePrice` to reduce skewness

```python
y = np.log1p(train_df["SalePrice"])
```

---

## 🤖 Model Used

**GradientBoostingRegressor / RandomForestRegressor**

These models were chosen because they:

* Handle non-linear relationships well
* Work effectively with mixed feature types
* Provide strong baseline performance

---

## 📈 Model Evaluation

Model performance is evaluated using **RMSLE** on validation data.

```python
rmsle = np.sqrt(mean_squared_log_error(y_valid, preds))
print("Validation RMSLE:", rmsle)
```

---

## 📤 Submission

Predictions are generated on the test dataset and saved in Kaggle’s required format.

```python
final_preds = np.expm1(model.predict(test_df))

submission = pd.read_csv("sample_submission.csv")
submission["SalePrice"] = final_preds
submission.to_csv("submission.csv", index=False)
```

---

## 🚀 Future Improvements

* Hyperparameter tuning
* Feature engineering (total area, house age, quality scores)
* Try XGBoost / LightGBM
* Cross-validation for better generalization

---

## ✨ Author

**Payal Dhokane**




✅ Result: Achieved competitive validation RMSE with LightGBM pipeline, ready for Kaggle submission.
