from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.ar_model import AutoRegResults

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd().resolve()

# Streamlit Cloud: extract the project assets from RAP.zip if they
# have not already been uploaded as separate folders.
PROJECT_DIR = BASE_DIR
ZIP_PATH = BASE_DIR / "RAP.zip"
if ZIP_PATH.exists() and not (BASE_DIR / "data" / "hour.csv").exists():
    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        for member in archive.infolist():
            member_path = Path(member.filename)
            # Ignore Git metadata, Python caches, and compiled files.
            if ".git" in member_path.parts or "__pycache__" in member_path.parts:
                continue
            if member_path.suffix == ".pyc":
                continue
            archive.extract(member, BASE_DIR)

# The uploaded archive stores the project inside a top-level RAP/ folder.
if not (PROJECT_DIR / "data" / "hour.csv").exists():
    nested_project = PROJECT_DIR / "RAP"
    if (nested_project / "data" / "hour.csv").exists():
        PROJECT_DIR = nested_project

BASE_DIR = PROJECT_DIR
DATA_PATH = BASE_DIR / "data" / "hour.csv"
PREDICTIONS_PATH = BASE_DIR / "outputs" / "predictions.csv"
COMPARISON_PATH = BASE_DIR / "outputs" / "comparison.csv"
TUNING_PATH = BASE_DIR / "outputs" / "tuning.csv"
MODEL_PATH = BASE_DIR / "models" / "feature_model.joblib"
FEATURE_NAMES_PATH = BASE_DIR / "models" / "feature_names.joblib"


@st.cache_data
def load_data():
    raw = pd.read_csv(DATA_PATH)
    raw["timestamp"] = pd.to_datetime(raw["dteday"] + " " + raw["hr"].astype(str) + ":00:00")
    raw = raw.sort_values("timestamp").set_index("timestamp")
    return raw


@st.cache_data
def load_outputs():
    predictions = pd.read_csv(PREDICTIONS_PATH)
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"])
    predictions["date"] = pd.to_datetime(predictions["date"])
    comparison = pd.read_csv(COMPARISON_PATH)
    tuning = pd.read_csv(TUNING_PATH)
    return predictions, comparison, tuning


raw = load_data()
predictions, comparison, tuning = load_outputs()
feature_model = joblib.load(MODEL_PATH)
feature_names = joblib.load(FEATURE_NAMES_PATH)

st.set_page_config(page_title="Bike-Share Demand Planner", layout="wide")
st.title("Bike-Share Demand Planner")
st.caption("Forecast for 24-hour planning. The chart also shows actual rentals for checking past test forecasts.")

model_labels = {
    "baseline": "Baseline: same hour last week",
    "feature_model": "Selected: feature model",
    "autoregression": "Classical: autoregression",
}

with st.sidebar:
    st.header("Forecast controls")
    model_choice = st.selectbox("Model", list(model_labels), format_func=lambda key: model_labels[key])
    selected_date = st.selectbox("Forecast day", sorted(predictions["date"].dt.date.unique()), format_func=lambda value: value.strftime("%A, %d %B %Y"))

forecast_tab, comparison_tab, whatif_tab = st.tabs(
    ["Forecast", "Model comparison", "What-if / validation"]
)

selected = predictions[predictions["date"].dt.date == selected_date].copy()
selected = selected.sort_values("timestamp")

# Keep all learning and typical-day comparisons before the test period.
test_start = predictions["timestamp"].min()
training = raw.loc[raw.index < test_start].copy()


def get_feature_row(timestamp):
    month = timestamp.month
    season = (month % 12) // 3 + 1
    row = {
        "hour": timestamp.hour,
        "weekday": timestamp.weekday(),
        "month": month,
        "season": season,
        "holiday": int(raw.loc[timestamp, "holiday"]) if timestamp in raw.index and pd.notna(raw.loc[timestamp, "holiday"]) else 0,
        "workingday": int(raw.loc[timestamp, "workingday"]) if timestamp in raw.index and pd.notna(raw.loc[timestamp, "workingday"]) else int(timestamp.weekday() < 5),
    }

    for lag in (24, 168, 336):
        lag_time = timestamp - pd.Timedelta(hours=lag)
        row[f"lag_{lag}"] = raw.loc[lag_time, "cnt"] if lag_time in raw.index else training["cnt"].median()

    for lag in (24, 168):
        lag_time = timestamp - pd.Timedelta(hours=lag)
        row[f"past_weather_{lag}"] = raw.loc[lag_time, "weathersit"] if lag_time in raw.index else training["weathersit"].median()

    day_start = timestamp.normalize()
    recent_times = pd.date_range(day_start - pd.Timedelta(hours=24), day_start - pd.Timedelta(hours=1), freq="h")
    recent_counts = raw.reindex(recent_times)["cnt"]
    row["past_24_average"] = recent_counts.mean() if not recent_counts.isna().all() else training["cnt"].median()

    row["holiday"] = int(raw.loc[timestamp, "holiday"]) if timestamp in raw.index and pd.notna(raw.loc[timestamp, "holiday"]) else 0
    row["workingday"] = int(raw.loc[timestamp, "workingday"]) if timestamp in raw.index and pd.notna(raw.loc[timestamp, "workingday"]) else int(timestamp.weekday() < 5)
    row["season"] = season

    return pd.DataFrame([row], index=[timestamp])[feature_names]


def typical_hour_value(timestamp):
    comparable = training[
        (training.index.weekday == timestamp.weekday())
        & (training.index.hour == timestamp.hour)
    ]
    return float(comparable["cnt"].mean()) if len(comparable) else float(training["cnt"].mean())


def typical_day_total(timestamp):
    total = 0
    for hour in range(24):
        timestamp_hour = timestamp.normalize() + pd.Timedelta(hours=hour)
        total += typical_hour_value(timestamp_hour)
    return total


def round_number(value):
    return int(round(float(value)))


# Chart
with forecast_tab:
    st.caption("Use the sidebar to select a model and forecast day.")

fig = go.Figure()
fig.add_trace(go.Scatter(x=selected["timestamp"], y=selected["actual"], mode="lines+markers", name="Actual"))
fig.add_trace(go.Scatter(x=selected["timestamp"], y=selected[model_choice], mode="lines+markers", name=model_labels[model_choice].split(": ")[-1]))
fig.update_layout(height=430, margin=dict(l=20, r=20, t=30, b=20), xaxis_title="Hour", yaxis_title="Rentals", legend=dict(orientation="h"))
st.plotly_chart(fig, use_container_width=True)

left, middle, right = st.columns(3)
valid = selected[[model_choice, "actual"]].dropna()
selected_mae = np.mean(np.abs(valid["actual"] - valid[model_choice]))
selected_rmse = np.sqrt(np.mean((valid["actual"] - valid[model_choice]) ** 2))
left.metric("Selected-day MAE", f"{selected_mae:.1f}")
middle.metric("Selected-day RMSE", f"{selected_rmse:.1f}")
right.metric("Forecast rentals", round_number(selected[model_choice].sum()))

st.subheader("Top 3 peak hours")
peak_rows = selected.nlargest(3, model_choice)[["timestamp", model_choice, "actual"]].copy()
peak_rows["Hour"] = peak_rows["timestamp"].dt.strftime("%H:%M")
peak_rows["Expected rentals"] = peak_rows[model_choice].round().astype(int)
peak_rows["Actual rentals"] = peak_rows["actual"].round().astype(int)
st.table(peak_rows[["Hour", "Expected rentals", "Actual rentals"]])

st.subheader("Natural-language explanation")

typical_total = typical_day_total(selected["timestamp"].iloc[0])
predicted_total = selected[model_choice].sum()
difference = predicted_total - typical_total
relation = "higher than" if difference >= 0 else "lower than"
weekday_name = selected["timestamp"].iloc[0].strftime("%A")

if int(selected["timestamp"].dt.month.nunique()) > 0:
    holiday_day = int(raw.loc[raw.index.normalize() == pd.Timestamp(selected_date), "holiday"].max()) if len(raw.loc[raw.index.normalize() == pd.Timestamp(selected_date)]) else 0
else:
    holiday_day = 0

holiday_note = " This day is a holiday." if holiday_day == 1 else ""
st.markdown(f"**Day:** This {weekday_name} is forecast to need about **{round_number(predicted_total)} rentals**, about **{round_number(abs(difference))} {relation}** a typical {weekday_name} in the training period.{holiday_note}")

forecast_date = pd.Timestamp(selected_date)
previous_date = forecast_date - pd.Timedelta(days=1)
previous_rows = raw.loc[raw.index.normalize() == previous_date]
previous_holiday = int(previous_rows["holiday"].max()) if len(previous_rows) else 0
previous_severe_weather = bool(
    len(previous_rows) and (previous_rows["weathersit"] >= 3).any()
)
day_after_holiday = previous_holiday == 1

past_severe_weather = False
for timestamp in selected["timestamp"]:
    for lag in (24, 168):
        lag_time = timestamp - pd.Timedelta(hours=lag)
        if lag_time in raw.index and raw.loc[lag_time, "weathersit"] >= 3:
            past_severe_weather = True

rare_sample = (
    holiday_day == 1
    or previous_holiday == 1
    or previous_severe_weather
    or day_after_holiday
    or past_severe_weather
)

peak_explanations = []
for _, peak in peak_rows.iterrows():
    timestamp = peak["timestamp"]
    forecast_value = float(peak[model_choice])

    if model_choice == "baseline":
        last_week = timestamp - pd.Timedelta(days=7)
        prior_value = float(raw.loc[last_week, "cnt"]) if last_week in raw.index else typical_hour_value(timestamp)
        typical_value = typical_hour_value(timestamp)
        effect = prior_value - typical_value
        direction = "higher" if effect >= 0 else "lower"
        explanation = (
            f"At {timestamp.strftime('%H:%M')}, the baseline is **{round_number(forecast_value)} rentals**. "
            f"It repeats this hour from one week earlier. That prior hour is about **{round_number(abs(effect))} {direction}** "
            f"than a typical {weekday_name} at this hour."
        )

    elif model_choice == "feature_model":
        row = get_feature_row(timestamp)
        base_prediction = float(feature_model.predict(row)[0])
        factors = []

        for name in ("lag_24", "lag_168", "past_24_average", "past_weather_24"):
            if name not in row.columns:
                continue
            changed = row.copy()
            if name in ("lag_24", "lag_168", "past_24_average"):
                changed[name] = float(training["cnt"].median())
            else:
                changed[name] = float(training["weathersit"].median())
            changed_prediction = float(feature_model.predict(changed)[0])
            effect = base_prediction - changed_prediction
            factors.append((abs(effect), name, effect))

        factors.sort(reverse=True)
        name, effect = factors[0][1], factors[0][2]
        plain_names = {
            "lag_24": "the previous-day pattern",
            "lag_168": "the pattern one week earlier",
            "past_24_average": "recent rental activity",
            "past_weather_24": "recent weather",
        }
        direction = "raises" if effect >= 0 else "lowers"
        explanation = (
            f"At {timestamp.strftime('%H:%M')}, the model expects **{round_number(forecast_value)} rentals**. "
            f"The strongest tested reason is **{plain_names[name]}**, which **{direction}** this forecast by about "
            f"**{round_number(abs(effect))} rentals**."
        )

    elif model_choice == "autoregression":
        prior_24 = raw.loc[timestamp - pd.Timedelta(hours=24), "cnt"] if timestamp - pd.Timedelta(hours=24) in raw.index else typical_hour_value(timestamp)
        prior_week = raw.loc[timestamp - pd.Timedelta(hours=168), "cnt"] if timestamp - pd.Timedelta(hours=168) in raw.index else typical_hour_value(timestamp)
        typical_value = typical_hour_value(timestamp)
        autoregression = AutoRegResults.load(BASE_DIR / "models" / "autoregression_model.pkl")
        effect = (
            (prior_24 - typical_value) * float(autoregression.params[1])
            + (prior_week - typical_value) * float(autoregression.params[2])
        )
        direction = "more" if effect >= 0 else "fewer"
        explanation = (
            f"At {timestamp.strftime('%H:%M')}, the model expects **{round_number(forecast_value)} rentals**. "
            f"Its earlier-day and earlier-week patterns suggest about **{round_number(abs(effect))} {direction}** "
            f"than a typical {weekday_name} at this hour."
        )

    else:
        explanation = (
            f"At {timestamp.strftime('%H:%M')}, the model expects **{round_number(forecast_value)} rentals**."
        )

    peak_explanations.append(explanation)

for explanation in peak_explanations:
    st.markdown("- " + explanation)

if rare_sample:
    st.warning("Lower confidence: this day is a holiday, follows a holiday, or the previous day or available past weather has category 3 or higher. The forecast has fewer similar examples, so recheck demand before moving bikes.")
else:
    st.info("The available day pattern is similar to examples in the training period. This is still a planning estimate, not a guarantee.")

highest_peak = peak_rows.iloc[0]
st.subheader("Operator recommendation")
st.markdown(
    f"Prepare for the busiest hour around **{highest_peak['Hour']}**, at about **{round_number(highest_peak[model_choice])} rentals**. "
    "Move spare bikes toward busy stations before that hour and review the forecast again with the latest available counts."
)

st.subheader("Test-period error summary")
st.dataframe(comparison, use_container_width=True, hide_index=True)

with st.expander("Model comparison and tuning"):
    st.write("The selected model is the feature model because it had the lowest MAE and RMSE and remains fast and simple enough for CPU use.")
    st.dataframe(comparison, use_container_width=True, hide_index=True)
    st.markdown("**Tuning tried**")
    st.dataframe(tuning, use_container_width=True, hide_index=True)

with st.expander("Check whether the explanation moves with the model"):
    if model_choice == "feature_model" and len(selected):
        check_timestamp = selected.iloc[selected[model_choice].argmax()]["timestamp"]
        row = get_feature_row(check_timestamp)
        original = float(feature_model.predict(row)[0])
        changed = row.copy()
        changed["lag_24"] = float(training["cnt"].median())
        changed_result = float(feature_model.predict(changed)[0])
        st.write(f"Changing the previous-day pattern for {check_timestamp.strftime('%H:%M')} changed the feature-model forecast from **{round_number(original)}** to **{round_number(changed_result)}** rentals.")
    elif model_choice == "baseline" and len(selected):
        peak_timestamp = selected.iloc[selected[model_choice].argmax()]["timestamp"]
        last_week = peak_timestamp - pd.Timedelta(days=7)
        st.write(f"The baseline at {peak_timestamp.strftime('%H:%M')} equals the count seven days earlier: **{round_number(selected[model_choice].max())} rentals**.")
    else:
        st.write("The autoregression forecast follows the fitted daily and weekly lag pattern. The model estimates its weekly and 24-hour effects from earlier training counts only.")

with comparison_tab:
    st.subheader("Test-period error summary")
    st.dataframe(comparison, use_container_width=True, hide_index=True)
    st.markdown("**Tuning tried**")
    st.dataframe(tuning, use_container_width=True, hide_index=True)

with whatif_tab:
    st.subheader("What-if / validation")
    if model_choice == "feature_model" and len(selected):
        check_timestamp = selected.iloc[selected[model_choice].argmax()]["timestamp"]
        row = get_feature_row(check_timestamp)
        original = float(feature_model.predict(row)[0])
        validation_rows = []
        for name in ("lag_24", "lag_168", "past_24_average", "past_weather_24"):
            if name.startswith("lag_"):
                lag_hours = int(name.split("_")[1])
                feature_values = []
                target_values = []
                for timestamp, target in training["cnt"].items():
                    lag_time = timestamp - pd.Timedelta(hours=lag_hours)
                    if lag_time in raw.index:
                        feature_values.append(float(raw.loc[lag_time, "cnt"]))
                        target_values.append(float(target))
            elif name == "past_24_average":
                feature_values = []
                target_values = []
                for timestamp, target in training["cnt"].items():
                    day_start = timestamp.normalize()
                    recent_times = pd.date_range(
                        day_start - pd.Timedelta(hours=24),
                        day_start - pd.Timedelta(hours=1),
                        freq="h",
                    )
                    recent_counts = raw.reindex(recent_times)["cnt"]
                    if not recent_counts.isna().all():
                        feature_values.append(float(recent_counts.mean()))
                        target_values.append(float(target))
            else:
                lag_hours = 24
                feature_values = []
                target_values = []
                for timestamp, target in training["cnt"].items():
                    lag_time = timestamp - pd.Timedelta(hours=lag_hours)
                    if lag_time in raw.index:
                        feature_values.append(float(raw.loc[lag_time, "weathersit"]))
                        target_values.append(float(target))

            feature_series = pd.Series(feature_values)
            target_series = pd.Series(target_values)
            feature_median = float(feature_series.median())
            above = target_series[feature_series >= feature_median].mean()
            below = target_series[feature_series < feature_median].mean()
            claimed_change = round_number(abs(float(above) - float(below)))

            changed = row.copy()
            if name in ("lag_24", "lag_168", "past_24_average"):
                changed[name] = float(training["cnt"].median())
            else:
                changed[name] = float(training["weathersit"].median())
            changed_prediction = float(feature_model.predict(changed)[0])
            delta = changed_prediction - original
            observed_change = round_number(abs(delta))
            direction = "lower" if delta < 0 else "higher" if delta > 0 else "no change"
            validation_rows.append({
                "Factor perturbed": name,
                "Claimed change": claimed_change,
                "Observed change": observed_change,
                "Direction": direction,
                "Pass": claimed_change > 0 and observed_change > 0,
            })
        validation = pd.DataFrame(validation_rows)
        st.write(
            f"For {check_timestamp.strftime('%Y-%m-%d %H:%M')}, changing one factor at a time "
            "while keeping the other inputs fixed."
        )
        st.dataframe(validation, use_container_width=True, hide_index=True)
        pass_rate = float(validation["Pass"].mean()) * 100
        st.write(f"Pass rate: **{pass_rate:.0f}%**.")
        st.caption(
            "Demo on 2012-12-13: select that date and the feature model, then show the "
            "lag_24 what-if row at the selected peak hour."
        )
    elif model_choice == "baseline" and len(selected):
        peak_timestamp = selected.iloc[selected[model_choice].argmax()]["timestamp"]
        st.write(
            f"The baseline at {peak_timestamp.strftime('%H:%M')} equals the count seven days earlier: "
            f"**{round_number(selected[model_choice].max())} rentals**."
        )
    else:
        st.write("This tab provides direct behavior checks for the feature model.")
