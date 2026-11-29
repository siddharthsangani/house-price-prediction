# House Price Prediction: Bengaluru Real Estate

An end-to-end machine learning project that cleans real, messy property listings from Bengaluru, explores every feature in depth, and trains several regression models to predict house prices (in ₹ Lakhs).

## Dataset

`Bengaluru_House_Data.csv` has **13,320 listings** with 9 columns:

| Column | Description |
| --- | --- |
| `area_type` | Super built-up / Built-up / Plot / Carpet area |
| `availability` | Ready to move or expected possession date |
| `location` | Locality in Bengaluru |
| `size` | Bedrooms, e.g. `2 BHK`, `4 Bedroom` |
| `society` | Housing society name (often missing) |
| `total_sqft` | Area in sq. ft. (sometimes ranges or other units) |
| `bath` | Number of bathrooms |
| `balcony` | Number of balconies |
| `price` | Price in ₹ Lakhs (target) |

## What the notebook does

`Bengaluru_House_Price_Prediction.ipynb` is organised in phases:

1. **Setup and data loading**: finds the CSV in the project folder.
2. **Schema inspection**: missing-value check and summary statistics.
3. **Cleaning and feature extraction**
   - pulls the bedroom count (`bhk`) out of the `size` text
   - turns `total_sqft` ranges into midpoints and converts other units (sq. meter, sq. yards, acres, guntha)
   - fills missing `bath` / `balcony` based on `bhk`
   - adds `has_society` and `is_ready_to_move` flags
4. **Location grouping**: localities with 10 or fewer listings become `Other` (about 1,300 down to about 240 categories).
5. **Outlier removal and feature engineering**
   - at least 300 sq. ft. per bedroom
   - price-per-sq.ft. filter (mean ± 2σ) within each locality
   - BHK contradiction filter and bathroom sanity filter
   - engineered features: `sqft_per_room`, `bath_to_bhk`, `layout_complexity`
6. **Exploratory data analysis**: price distribution (raw vs. log), sq. ft., BHK, bathrooms, balconies, area type, possession status, society premium, most and least expensive localities, correlation heatmap.
7. **Modelling**
   - raw-price models: Dummy baseline, Linear, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting
   - log-price models using `TransformedTargetRegressor` (`log1p` target): Linear, Ridge, Random Forest, Gradient Boosting
8. **Diagnostics**: actual vs. predicted, residual distribution, residuals vs. fitted, feature importances.
9. **Inference**: `predict_bangalore_house_price()` estimates the price of a new property.
10. **Conclusions and insights**

## Results

Log-target models on the held-out 20% test split (output of the saved notebook run):

| Model | RMSE (₹ L) | MAE (₹ L) | R² |
| --- | ---: | ---: | ---: |
| Random Forest (log) | 56.05 | 25.35 | 0.810 |
| Gradient Boosting (log) | 58.24 | 24.75 | 0.794 |
| Linear Regression (log) | 89.41 | 34.90 | 0.516 |
| Ridge Regression (log) | 89.45 | 34.87 | 0.515 |

Tree ensembles clearly beat the linear models, and the biggest driver of price is `total_sqft`, followed by location.

## Example

```python
predict_bangalore_house_price(
    location="Whitefield", sqft=1200, bath=2, bhk=2,
    area_type="Super built-up  Area", is_ready=1, has_society=1,
)
```

## Getting started

```bash
git clone https://github.com/siddharthsangani/house-price-prediction.git
cd house-price-prediction
pip install -r requirements.txt
jupyter notebook Bengaluru_House_Price_Prediction.ipynb
```

Keep `Bengaluru_House_Data.csv` in the same folder as the notebook.

## Tech stack

Python 3.11 · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · Jupyter
