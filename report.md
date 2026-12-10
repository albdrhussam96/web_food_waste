# Bakery Food-Waste Forecasting App

## 1. Executive summary

This report documents the Streamlit interface, the data flow from the feature-engineering notebooks, and how the forecasting model and surplus calculations are connected. The app reads the prepared dataset, validates its schema, trains a forecasting model at runtime, and exposes the results through six pages: Home, Data, Charts, Forecast, Waste & Impact, and Model Accuracy.

The application is implemented in [app.py](./app.py). Its primary input is [bakery_features-1.csv](./bakery_features-1.csv). The analysis and preparation workflow is documented in [Step2_EDA_Rasha.ipynb](./Step2_EDA_Rasha.ipynb), [Step3_Feature_Engineering_Layan-1.ipynb](./Step3_Feature_Engineering_Layan-1.ipynb), and [Step4_Surplus_and_Impact_Rayan (1).ipynb](<./Step4_Surplus_and_Impact_Rayan (1).ipynb>).

## 2. Project files and responsibilities

| File | Responsibility |
|---|---|
| [app.py](./app.py) | Streamlit UI, data loading and validation, model training and evaluation, forecasts, visualizations, and surplus/impact calculations. |
| [bakery_features-1.csv](./bakery_features-1.csv) | Feature-engineered product-by-date sales dataset used by the app. |
| [Step2_EDA_Rasha.ipynb](./Step2_EDA_Rasha.ipynb) | Exploratory analysis of sales, calendar, weather, and possible stockouts. |
| [Step3_Feature_Engineering_Layan-1.ipynb](./Step3_Feature_Engineering_Layan-1.ipynb) | Calendar, holiday, weather, lag, rolling, and stockout feature preparation. |
| [Step4_Surplus_and_Impact_Rayan (1).ipynb](<./Step4_Surplus_and_Impact_Rayan (1).ipynb>) | Preparation-margin simulation and estimated surplus, food weight, meals, and value calculations. |
| [requirements.txt](./requirements.txt) | Python dependencies, including Streamlit, pandas, NumPy, and scikit-learn. |

The app does not load a separately saved model artifact. It trains the Random Forest from the feature CSV when the app starts and caches the trained estimator for reuse in the running Streamlit process.

## 3. Dataset and data contract

The supplied CSV contains **6,000 product-date records**, **21 columns**, **600 distinct dates**, and **10 distinct articles**. It covers **January 2, 2021 through September 30, 2022**. There are ten article rows for each recorded date. The article names include `BAGUETTE`, `BANETTE`, `CEREAL BAGUETTE`, `COUPE`, `CROISSANT`, `FORMULE SANDWICH`, `PAIN AU CHOCOLAT`, `SPECIAL BREAD`, `TARTELETTE`, and `TRADITIONAL BAGUETTE`.

The loader supports the notebook's `article` field by normalizing it to the app's `product` field. It requires the date, product, quantity, revenue, unit price, stockout indicators, model features, and associated feature columns. Dates and numeric fields are parsed and checked. Missing/invalid required values, duplicate date-product pairs, negative quantities, a missing file, or missing required columns produce an explicit error and stop the app rather than silently substituting demo data.

The model uses these 13 features:

1. `article_code`
2. `day_of_week`
3. `month`
4. `day_of_month`
5. `is_weekend`
6. `is_holiday`
7. `temp_mean`
8. `rain_mm`
9. `is_rainy`
10. `lag_1`
11. `lag_7`
12. `rolling_mean_7`
13. `prev_day_stockout`

The dataset also provides `is_stockout_article` and `is_stockout_likely`. The former is used to exclude potentially censored product-day observations from model training and validation. The latter is used as the prior-stockout input in a forecast.

## 4. Application structure and interface

The interface uses a sidebar radio control for navigation. The map page was removed because the supplied data has no bakery coordinates or location identifiers.

### Home

Displays total revenue, units sold, number of recorded sales dates, number of products, the dataset time range, source file, validation start date, and the potential product stockout rate. It links conceptually to the other app pages.

### Data

Displays the feature dataset in a table. Users can filter by one or more products and by a date range, and download the filtered rows as CSV.

### Charts

Shows total daily sales, total sales by product, average total sales by weekday, monthly revenue, the potential stockout rate by product, weather-versus-sales observations, and a selectable product's sales trend.

### Forecast

Allows the user to select a food product and forecast date, enter mean temperature and rainfall, indicate whether the date is a public holiday, and choose a forecast method. `COUPE` is excluded from product forecasting because Step 4 identifies it as a bread-slicing service rather than a food item.

For the Random Forest method, the app constructs a feature row from the selected date and user inputs plus the product's most recent sales history, then calls the trained estimator. The alternative lag baseline returns the computed `lag_7` value. If there is no sales history before the requested date, the page reports an error instead of returning a fabricated prediction.

### Waste & Impact

Shows estimated surplus items, surplus kilograms, meal equivalents, and estimated euro value, together with daily/monthly charts, product breakdowns, margin sensitivity, and row-level details. The user can set the preparation safety margin and kilograms per meal.

### Model Accuracy

Compares the Random Forest against two feature-based baselines on a chronological holdout set. The page shows MAE, RMSE, MAPE, the best method by MAE, and actual versus predicted series by product.

## 5. Data and model connection

### Loading and caching

The app looks for `bakery_features-1.csv` in the project root and then in the `data` subfolder. Loaded data is cached with Streamlit's data cache. A hash of the loaded dataframe is supplied to the model cache so a changed dataset causes model training to be refreshed.

### Training and validation

The model is a scikit-learn `RandomForestRegressor` configured with 120 trees, `min_samples_leaf=2`, `random_state=42`, and parallel jobs enabled. It is trained on the earlier **80% of unique dates** and evaluated on the later **20%**; the holdout begins on **June 1, 2022**. Both training and validation exclude rows whose `is_stockout_article` flag is set, and `COUPE` is excluded from the forecasting dataset.

The trained estimator is fit against the 13 feature columns above and predicts `quantity`. Forecast outputs are constrained to non-negative values. The evaluation uses **956 non-stockout product-days** in the later time period.

### Validation results

The current app run reports the following results (lower is better). Values are rounded to two decimals here.

| Method | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Random Forest | 11.96 | 23.79 | 40.47% |
| Lag-7 baseline | 19.11 | 38.70 | 51.46% |
| 7-row rolling mean | 18.44 | 36.24 | 52.26% |

MAPE ignores records where actual quantity is zero, because percentage error is undefined for those rows. The Random Forest performs best by MAE in the current validation run. Small changes in library versions or parallel floating-point execution can cause minor numerical variation.

## 6. Forecast input construction and assumptions

The prediction screen collects future weather values from the user because the supplied CSV contains historical weather only. The date's weekday, month, day of month, weekend flag, and holiday indicator are constructed from the selected date and checkbox. Rainfall is converted to the `is_rainy` flag using the feature-engineering threshold of more than 0.5 mm.

The article code and previous-stockout indicator are taken from the product's latest available historical record before the forecast date. The lag and rolling features are derived from up to the seven most recent recorded sales rows. In this dataset, `lag_7` means the seventh prior observed product record, consistent with the feature-engineering notebook; it should not be interpreted as a guaranteed observation exactly seven calendar days earlier when dates are missing.

Forecasts beyond the source data range are projections from historical patterns and manually supplied weather; they are not based on a live weather forecast or a separately trained production model artifact.

## 7. Surplus and impact calculation

The Waste & Impact page follows the procedure in Step 4:

1. Exclude `COUPE`.
2. For each product and weekday, calculate usual sales as the mean of the previous four matching-weekday observations; current-day sales are excluded with a one-row shift.
3. Calculate prepared quantity as the ceiling of usual sales multiplied by the selected safety margin. The default margin is **1.15**.
4. Calculate `surplus = max(prepared - quantity, 0)` and `sold_out = max(quantity - prepared, 0)`.
5. Convert surplus units to kilograms using the notebook's estimated product weights; calculate meals as kilograms divided by the user-selected kilograms per meal (default **0.5 kg**); calculate value as surplus units multiplied by unit price.

The configured weights (kg/item) are: baguette, traditional baguette, banette, and cereal baguette 0.25; special bread 0.40; croissant 0.06; pain au chocolat 0.07; formule sandwich 0.30; tartelette 0.10. Products without a configured weight are identified in the UI and excluded from kilogram and meal totals until a weight is provided.

At the default settings, applying the calculation to the supplied data yields approximately **63,980 surplus units**, **13,152.68 kg**, **26,305 meal-equivalents**, and **€88,439.35** in estimated value across 572 eligible dates. These are outputs of a historical simulation, not measurements of actual discarded food, produced inventory, donations, or realized savings. The item weights and meal conversion are assumptions.

## 8. Notebook-to-app workflow

- **Step 2 — EDA:** informs the sales, weekday, weather, and potential-stockout analyses shown in the Charts page and supports interpretation of the dataset.
- **Step 3 — Feature Engineering:** supplies the calendar, weather, lag, rolling, article-code, and stockout features consumed by the Random Forest and forecasting screen.
- **Step 4 — Surplus & Impact:** supplies the four-matching-weekday history, preparation-margin logic, product weights, meal conversion, and estimated value calculations used by Waste & Impact.
- **Streamlit app:** loads the resulting feature CSV and combines the analytical outputs into interactive pages.

The app currently requires the already feature-engineered CSV. It does not rerun notebook weather downloads or holiday/feature generation at application startup.

## 9. Dependencies and running the application

Dependencies are listed in [requirements.txt](./requirements.txt). Install them and launch the app from the project directory:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## 10. Verification and limitations

The implementation was syntax-checked and exercised with Streamlit's app testing utilities. All six pages loaded, the Forecast button completed a prediction, and the Model Accuracy page displayed numeric metrics on the chronological holdout.

Important limitations:

- The dataset has no location fields, so no map is provided.
- Weather for future forecast dates is manually entered.
- The Random Forest is trained at app runtime; no persisted model/versioning or external model registry is used.
- `is_stockout_article` is a heuristic flag, not proof of an observed inventory shortage.
- Surplus, kilograms, meals, and euro value are estimates based on a preparation rule and approximate weights, not measured food waste.
- The lag-7 feature is based on ordered observations, not necessarily calendar-day distance.
