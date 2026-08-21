# California Property Close Price Predictor

## Project Overview
This repository contains a machine learning pipeline and Streamlit application for predicting the closing price (final sales price) of single-family residential properties in California. 

The project encompasses data exploration, preprocessing, feature engineering, modeling, and deployment scripts.

## Dataset Source
The data is sourced from CRMLS (California Regional Multiple Listing Service). It contains historical close price data for real estate properties. The dataset was filtered to include only:
* `PropertyType` = "Residential"
* `PropertySubType` = "SingleFamilyResidence"

Note: The raw datasets are not included in this repository due to size and privacy constraints.

## Data Preprocessing & Feature Engineering
* **Cleaning:** Missing values were handled (imputed/flagged) and outliers were removed.
* **Encoding & Scaling:** Categorical fields were converted to numeric and numerical features were normalized.
* **Train/Test Split:** A time-based split was used, reserving the most recent month of data as the test set to evaluate forward-prediction performance.
* **Feature Engineering:** New composite features were created, including:
  * Non-linear transformations (`LivingArea_Sq`, `LivingArea_Cu`, `LotSize_Sq`)
  * Ratios (`BedBathRatio`)
  * Geographic aggregations (mapping properties to California School District Areas and defining regional Hubs).

## Models Tested
The following algorithms were evaluated against a baseline:
1. **Baseline Model:** Linear Regression
2. **Tree-Based Models:** Decision Tree Regressor, Random Forest Regressor
3. **Advanced Boosting:** Gradient Boosting (XGBoost, LightGBM, CatBoost)
4. **Final Model:** Optuna-Tuned Stacking Ensemble

## Best Results
Model: Stacking Ensemble (tuned via Optuna). 
Holdout test set performance metrics:
* **MdAPE (Median Absolute Percentage Error):** 7.56%
* **MAPE (Mean Absolute Percentage Error):** 11.38%

## Launching the App
The Streamlit app (`app.py`) predicts closing prices using the ensemble model. It accepts basic property features (Living Area, Beds, Baths, Lot Size), applies median defaults for advanced features, and calculates engineered features dynamically.

### Prerequisites
Install the dependencies via:
```bash
pip install streamlit pandas numpy joblib scikit-learn xgboost lightgbm catboost
```

### Running the Code

To reproduce the analysis and train the models from scratch:
1. Ensure the raw data files are placed in the appropriate `data/` or `raw/California/` directory as specified in the notebooks.
2. Run the Jupyter notebooks sequentially from `01_exploration.ipynb` through `07_evaluation.ipynb`.

To run the Streamlit application using the pre-trained models:
1. Clone or download this repository.
2. Navigate to the root directory of the repository:
   ```bash
   cd path/to/IDX-Exchange-repo
   ```
3. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```
4. The application will open in your default web browser at `http://localhost:8501`.
