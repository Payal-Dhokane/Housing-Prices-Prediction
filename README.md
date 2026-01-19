🏠 Housing Prices Prediction – Kaggle Competition
Overview

This project predicts house sale prices using the Kaggle Housing Prices dataset.
The goal is to build an accurate regression model using tabular data with both numerical and categorical features.
<br>
The notebook demonstrates a complete end-to-end workflow, including:

Data loading and exploration

Feature preprocessing

Model training and evaluation

Submission file generation
<br>
📂 Dataset

Training data: Contains features and target (SalePrice).

Test data: Contains features only (target to predict).

Data source: Kaggle – House Prices: Advanced Regression Techniques

Columns include:

Numeric features (e.g., GrLivArea, YearBuilt)

Categorical features (e.g., Neighborhood, HouseStyle)

Target: SalePrice
<br>
⚡ Notebook Highlights

Data Preprocessing

Missing value handling

Label encoding for categorical variables

Train/validation split

Model

LightGBM Regressor for fast and high-performing predictions

Hyperparameters tuned for regression accuracy

Evaluation

Validation using RMSE

Model performance check before submission

Submission

Generates submission.csv in Kaggle required format
<br>
🛠️ Libraries Used
numpy, pandas, matplotlib, seaborn
scikit-learn
lightgbm
<br>
🏆 Features / Advantages

Full one-cell end-to-end notebook ready for Kaggle submission

Handles both categorical and numerical features

Includes train/validation split for unbiased evaluation

Easily extendable for hyperparameter tuning or ensemble models
<br>


✅ Result: Achieved competitive validation RMSE with LightGBM pipeline, ready for Kaggle submission.
