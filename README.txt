Bakery Food-Waste Forecasting - Streamlit App

Run locally:
  python -m pip install -r requirements.txt
  python -m streamlit run app.py

The app loads the feature-engineered bakery data from the workspace root:
  bakery_features-1.csv
    Required: date, article (or product), quantity, revenue, unit_price,
    stockout flags, calendar/weather fields, and the engineered lag features.

Alternatively, place the same feature-engineered file here:
  data/bakery_features-1.csv

The Forecast page trains a Random Forest from the notebook's lag, calendar,
weather, and article features. Training uses the earlier 80% of dates and
excludes potential stockout rows; Model Accuracy reports results on the later
20% of dates against lag-based baselines. Forecast weather is entered by the
user because no future weather data is included.

The Waste & Impact page follows Step 4: it excludes COUPE, estimates usual
sales from the previous four matching weekdays, and applies the notebook's
item-weight estimates to calculate surplus, meals, and value.
