"""Bakery food-waste forecasting and surplus-impact Streamlit app."""
import os
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Bakery Waste Forecast", page_icon="🥖", layout="wide")

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "data")
MODEL_FEATURES = [
    "article_code",
    "day_of_week",
    "month",
    "day_of_month",
    "is_weekend",
    "is_holiday",
    "temp_mean",
    "rain_mm",
    "is_rainy",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "prev_day_stockout",
]
REQUIRED_COLUMNS = {
    "date",
    "product",
    "quantity",
    "unit_price",
    "revenue",
    "is_stockout_article",
    "is_stockout_likely",
    *MODEL_FEATURES,
}
SURPLUS_WEIGHTS_KG = {
    "TRADITIONAL BAGUETTE": 0.25,
    "BAGUETTE": 0.25,
    "BANETTE": 0.25,
    "CEREAL BAGUETTE": 0.25,
    "SPECIAL BREAD": 0.40,
    "CROISSANT": 0.06,
    "PAIN AU CHOCOLAT": 0.07,
    "FORMULE SANDWICH": 0.30,
    "TARTELETTE": 0.10,
}
KG_PER_MEAL = 0.5

# ---------------------------------------------------------------- data layer
@st.cache_data
def load_sales():
    paths = [
        os.path.join(APP_DIR, "bakery_features-1.csv"),
        os.path.join(DATA_DIR, "bakery_features-1.csv"),
    ]
    path = next((candidate for candidate in paths if os.path.exists(candidate)), None)
    if path is None:
        raise FileNotFoundError(
            "Could not find bakery_features-1.csv in the app folder or its data folder."
        )

    df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    if "product" not in df.columns and "article" in df.columns:
        df = df.rename(columns={"article": "product"})
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required feature columns: {', '.join(sorted(missing))}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    numeric = REQUIRED_COLUMNS - {"date", "product"}
    for column in numeric:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if df[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("The feature dataset contains missing or invalid required values.")
    if df.duplicated(["date", "product"]).any():
        raise ValueError("The feature dataset contains duplicate date/product rows.")
    if (df["quantity"] < 0).any():
        raise ValueError("Sales quantities cannot be negative.")
    df["product"] = df["product"].astype(str).str.strip()
    df = df.sort_values(["date", "product"]).reset_index(drop=True)
    df.attrs["source_path"] = path
    return df


@st.cache_resource
def train_model(dataset_fingerprint, _sales):
    food_sales = _sales[_sales["product"].str.upper() != "COUPE"].copy()
    dates = np.sort(food_sales["date"].unique())
    if len(dates) < 10:
        raise ValueError("At least ten unique sales dates are required to train and validate the model.")

    cutoff = dates[int(len(dates) * 0.8)]
    train = food_sales[
        (food_sales["date"] < cutoff) & (food_sales["is_stockout_article"] == 0)
    ]
    valid = food_sales[
        (food_sales["date"] >= cutoff) & (food_sales["is_stockout_article"] == 0)
    ].copy()
    if train.empty or valid.empty:
        raise ValueError("Not enough non-stockout records for a chronological train/test split.")

    model = RandomForestRegressor(
        n_estimators=120, min_samples_leaf=2, random_state=42, n_jobs=-1
    )
    model.fit(train[MODEL_FEATURES], train["quantity"])
    valid["random_forest"] = np.maximum(
        model.predict(valid[MODEL_FEATURES]), 0
    )
    valid["lag_7_baseline"] = valid["lag_7"].clip(lower=0)
    valid["rolling_mean_baseline"] = valid["rolling_mean_7"].clip(lower=0)
    return model, valid.reset_index(drop=True), cutoff


def metrics(df, col):
    err = df[col] - df["actual"]
    mae = err.abs().mean()
    rmse = float(np.sqrt((err**2).mean()))
    mape = (err.abs() / df["actual"].replace(0, np.nan)).mean() * 100
    return mae, rmse, mape


try:
    sales = load_sales()
    dataset_fingerprint = int(pd.util.hash_pandas_object(sales, index=True).sum())
    forecast_model, validation, validation_start = train_model(dataset_fingerprint, sales)
except (OSError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Unable to load the feature data or train the forecast model: {exc}")
    st.stop()


# --------------------------------------------------------------------- pages
def page_home():
    st.title("🥖 Bakery Food-Waste Forecasting")
    st.caption("Predict daily demand → prepare the right amount → waste less food.")
    c = st.columns(4)
    c[0].metric("Total revenue", f"€{sales['revenue'].sum():,.0f}")
    c[1].metric("Units sold", f"{sales['quantity'].sum():,.0f}")
    c[2].metric("Open days", f"{sales['date'].nunique():,}")
    c[3].metric("Products", sales["product"].nunique())
    st.write(f"**Period:** {sales['date'].min():%d %b %Y} → {sales['date'].max():%d %b %Y}")
    st.caption(
        f"Source: {os.path.basename(sales.attrs['source_path'])} · "
        f"Chronological model validation starts "
        f"{pd.Timestamp(validation_start):%d %b %Y}."
    )
    stockout_rate = sales["is_stockout_article"].mean() * 100
    st.metric("Potential product stockout rate", f"{stockout_rate:.1f}%")
    st.subheader("Pages")
    st.markdown(
        "- **Data** – browse and filter the daily sales table\n"
        "- **Charts** – understand sales patterns\n"
        "- **Forecast** – enter conditions and get tomorrow's prediction\n"
        "- **Waste & Impact** – surplus, meals and kg saved\n"
        "- **Model Accuracy** – chronological Random Forest and feature baselines"
    )


def page_data():
    st.title("📋 Data")
    prods = st.multiselect("Products", sorted(sales["product"].unique()), default=[])
    default_range = (sales["date"].min().date(), sales["date"].max().date())
    rng = st.date_input("Date range", default_range)
    df = sales.copy()
    if prods:
        df = df[df["product"].isin(prods)]
    if isinstance(rng, (tuple, list)):
        if len(rng) == 2:
            df = df[(df["date"].dt.date >= rng[0]) & (df["date"].dt.date <= rng[1])]
    st.write(f"{len(df):,} rows")
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Download CSV", df.to_csv(index=False), "filtered_sales.csv", "text/csv")


def page_charts():
    st.title("📊 Charts")
    total = sales.groupby("date")["quantity"].sum()
    st.subheader("Daily units sold")
    st.line_chart(total)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Units by product")
        st.bar_chart(sales.groupby("product")["quantity"].sum().sort_values())
    with c2:
        st.subheader("Average units by weekday")
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        wd = total.groupby(total.index.day_name()).mean().reindex(order).dropna()
        st.bar_chart(wd)

    st.subheader("Monthly revenue (€)")
    st.bar_chart(sales.groupby(sales["date"].dt.to_period("M").astype(str))["revenue"].sum())

    st.subheader("Potential stockouts by product")
    stockout_rate = (
        sales.groupby("product")["is_stockout_article"].mean().mul(100).sort_values()
    )
    st.bar_chart(stockout_rate)

    st.subheader("Daily weather and sales")
    weather_daily = sales.groupby("date").agg(
        quantity=("quantity", "sum"),
        temp_mean=("temp_mean", "first"),
        rain_mm=("rain_mm", "first"),
    )
    st.scatter_chart(weather_daily, x="temp_mean", y="quantity", color="rain_mm")

    st.subheader("Product trend")
    p = st.selectbox("Product", sorted(sales["product"].unique()))
    st.line_chart(sales[sales["product"] == p].set_index("date")["quantity"])


def page_forecast():
    st.title("🔮 Forecast")
    c1, c2 = st.columns(2)
    products = sorted(sales.loc[sales["product"].str.upper() != "COUPE", "product"].unique())
    product = c1.selectbox("Product", products)
    day = c1.date_input("Date", date.today() + timedelta(days=1))
    temp = c1.number_input("Mean temperature (°C)", -30.0, 50.0, 15.0, 0.5)
    rain = c1.number_input("Rainfall (mm)", 0.0, 500.0, 0.0, 0.5)
    holiday = c2.checkbox("Public holiday")
    model_choice = st.radio(
        "Forecast method",
        ["Random Forest", "Same weekday last week"],
        horizontal=True,
    )

    if st.button("Predict", type="primary"):
        history = sales[
            (sales["product"] == product) & (sales["date"] < pd.Timestamp(day))
        ].sort_values("date")
        if history.empty:
            st.error("There is no previous sales history for this product and date.")
            return
        recent = history["quantity"].tail(7)
        last = history.iloc[-1]
        features = pd.DataFrame(
            [
                {
                    "article_code": int(last["article_code"]),
                    "day_of_week": day.weekday(),
                    "month": day.month,
                    "day_of_month": day.day,
                    "is_weekend": int(day.weekday() in (5, 6)),
                    "is_holiday": int(holiday),
                    "temp_mean": temp,
                    "rain_mm": rain,
                    "is_rainy": int(rain > 0.5),
                    "lag_1": float(recent.iloc[-1]),
                    "lag_7": float(recent.iloc[-7]) if len(recent) >= 7 else float(recent.mean()),
                    "rolling_mean_7": float(recent.mean()),
                    "prev_day_stockout": int(last["is_stockout_likely"]),
                }
            ],
            columns=MODEL_FEATURES,
        )
        if model_choice == "Random Forest":
            est = float(forecast_model.predict(features)[0])
        else:
            est = float(features.loc[0, "lag_7"])
        st.metric(f"Predicted units of {product} on {day:%a %d %b}", f"{est:,.0f}")
        st.caption(f"Forecast method: {model_choice}. Weather values are entered by the user.")


def surplus_table(df, safety_margin, kg_per_meal):
    out = df[df["product"].str.upper() != "COUPE"].copy()
    out["weekday"] = out["date"].dt.dayofweek
    out = out.sort_values(["product", "date"])
    out["usual_sales"] = out.groupby(["product", "weekday"])["quantity"].transform(
        lambda values: values.shift(1).rolling(4, min_periods=4).mean()
    )
    out = out.dropna(subset=["usual_sales"]).copy()
    out["prepared"] = np.ceil(out["usual_sales"] * safety_margin)
    out["surplus"] = (out["prepared"] - out["quantity"]).clip(lower=0)
    out["sold_out"] = (out["quantity"] - out["prepared"]).clip(lower=0)
    out["kg_per_unit"] = out["product"].str.upper().map(SURPLUS_WEIGHTS_KG)
    out["surplus_kg"] = out["surplus"] * out["kg_per_unit"]
    out["meals"] = out["surplus_kg"] / kg_per_meal
    out["value_eur"] = out["surplus"] * out["unit_price"]
    return out


def page_waste():
    st.title("♻️ Waste & Impact")
    st.sidebar.markdown("### Waste assumptions")
    safety_margin = st.sidebar.slider("Preparation safety margin", 1.00, 1.30, 1.15, 0.01)
    kg_meal = st.sidebar.number_input(
        "kg of food per meal", 0.1, 1.0, KG_PER_MEAL, 0.05
    )

    t = surplus_table(sales, safety_margin, kg_meal)
    if t.empty:
        st.info("Not enough history to calculate surplus; four matching weekdays are required.")
        return

    missing_weights = sorted(
        t.loc[t["kg_per_unit"].isna(), "product"].dropna().unique()
    )
    if missing_weights:
        st.warning(
            "Weight estimates are missing for: "
            + ", ".join(missing_weights)
            + ". Their kg and meal impact is excluded until weights are added."
        )

    total_kg = t["surplus_kg"].sum(min_count=1)
    meals = total_kg / kg_meal if pd.notna(total_kg) else np.nan
    days = t["date"].nunique()
    c = st.columns(4)
    c[0].metric("Surplus items", f"{t['surplus'].sum():,.0f}")
    c[1].metric("Surplus food", f"{total_kg:,.1f} kg" if pd.notna(total_kg) else "Unavailable")
    c[2].metric("Meal equivalent", f"{meals:,.0f}" if pd.notna(meals) else "Unavailable")
    c[3].metric("Estimated value", f"€{t['value_eur'].sum():,.0f}")
    st.caption(
        f"Calculated across {days:,} days; average surplus: "
        f"{total_kg / days:,.1f} kg/day."
        if pd.notna(total_kg)
        else f"Calculated across {days:,} days."
    )
    st.write(
        f"Days with surplus: **{(t['surplus'] > 0).mean() * 100:.1f}%** · "
        f"Days sold out: **{(t['sold_out'] > 0).mean() * 100:.1f}%** · "
        f"Surplus as share of prepared food: "
        f"**{t['surplus'].sum() / t['prepared'].sum() * 100:.1f}%**"
    )

    st.subheader("Daily surplus (units)")
    st.line_chart(t.groupby("date")[["surplus", "sold_out"]].sum())

    st.subheader("Surplus by product (kg)")
    by_product = t.groupby("product")["surplus_kg"].sum().dropna().sort_values()
    st.bar_chart(by_product)

    st.subheader("Monthly surplus (kg)")
    monthly = t.set_index("date")["surplus_kg"].resample("MS").sum(min_count=1)
    st.bar_chart(monthly)

    st.subheader("Preparation margin sensitivity")
    sensitivity = []
    for margin in [1.00, 1.05, 1.10, 1.15, 1.20, 1.30]:
        prepared = np.ceil(t["usual_sales"] * margin)
        surplus = (prepared - t["quantity"]).clip(lower=0)
        kg = (surplus * t["kg_per_unit"]).sum(min_count=1)
        sensitivity.append(
            {
                "Margin": f"+{(margin - 1) * 100:.0f}%",
                "Surplus (kg)": kg,
                "Sold out (%)": ((t["quantity"] - prepared) > 0).mean() * 100,
            }
        )
    st.dataframe(
        pd.DataFrame(sensitivity).set_index("Margin").style.format(
            {"Surplus (kg)": "{:,.1f}", "Sold out (%)": "{:.1f}%"}
        ),
        width="stretch",
    )

    st.subheader("Daily surplus details")
    st.dataframe(
        t[
            [
                "date",
                "product",
                "quantity",
                "usual_sales",
                "prepared",
                "surplus",
                "sold_out",
                "surplus_kg",
                "meals",
                "value_eur",
            ]
        ].sort_values(["date", "product"], ascending=[False, True]),
        width="stretch",
        hide_index=True,
    )


def page_accuracy():
    st.title("🎯 Model Accuracy")
    scored = validation.rename(columns={"quantity": "actual"})
    rows = []
    for label, column in [
        ("Random Forest", "random_forest"),
        ("Lag-7 baseline", "lag_7_baseline"),
        ("7-row rolling mean", "rolling_mean_baseline"),
    ]:
        mae, rmse, mape = metrics(scored, column)
        rows.append({"Model": label, "MAE": mae, "RMSE": rmse, "MAPE %": mape})
    res = pd.DataFrame(rows).set_index("Model")
    best = res["MAE"].idxmin()
    st.success(f"Best model by MAE: **{best}**")
    st.dataframe(res.style.format("{:.2f}"), width="stretch")
    st.caption(
        f"Validation uses {len(validation):,} non-stockout product-days from "
        f"{pd.Timestamp(validation_start):%d %b %Y} onward; "
        "training uses earlier dates only."
    )
    st.subheader("MAE by method")
    st.bar_chart(res["MAE"])

    st.subheader("Actual vs predicted")
    p = st.selectbox("Product", sorted(validation["product"].unique()))
    sub = scored[scored["product"] == p].set_index("date")[
        ["actual", "random_forest", "lag_7_baseline"]
    ]
    sub.columns = ["Actual", "Random Forest", "Lag-7 baseline"]
    st.line_chart(sub)


PAGES = {
    "🏠 Home": page_home,
    "📋 Data": page_data,
    "📊 Charts": page_charts,
    "🔮 Forecast": page_forecast,
    "♻️ Waste & Impact": page_waste,
    "🎯 Model Accuracy": page_accuracy,
}

choice = st.sidebar.radio("Navigate", list(PAGES), key="page")
PAGES[choice]()
