import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

# Application configuration
st.set_page_config(
    page_title="Industrial Energy Forecasting",
    page_icon="⚡",
    layout="wide"
)

# Project directories
project_root = Path(__file__).resolve().parent
data_dir = project_root / "data" / "processed"
models_dir = project_root / "models"
results_dir = project_root / "results"


# Load historical energy data
@st.cache_data
def load_data():
    df = pd.read_csv(
        data_dir / "hourly_energy.csv",
        parse_dates=["timestamp"]
    )
    return df.sort_values("timestamp").reset_index(drop=True)


# Load trained forecasting model
@st.cache_resource
def load_model():
    return joblib.load(models_dir / "final_model.joblib")


# Load model metadata
@st.cache_data
def load_metadata():
    with open(models_dir / "model_metadata.json", "r") as file:
        return json.load(file)


hourly_df = load_data()
model = load_model()
metadata = load_metadata()

# Application title
st.title("Industrial Energy Consumption Forecasting")

st.write(
    "A machine learning-based application for forecasting "
    "hourly energy consumption and identifying high-demand periods."
)

# Sidebar navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Project Overview",
        "Historical Analysis",
        "Model Performance",
        "Energy Forecasting"
    ]
)

# Project overview
if page == "Project Overview":
    st.header("Project Overview")

    st.write(
        "This project uses historical steel industry energy "
        "consumption data to generate day-ahead energy forecasts."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Hourly Observations", f"{len(hourly_df):,}")
    col2.metric(
        "Forecast Horizon",
        f"{metadata['forecast_horizon_hours']} Hours"
    )
    col3.metric("Selected Model", metadata["model"])

    st.subheader("Project Objectives")

    st.markdown("""
    - Analyse historical energy consumption patterns.
    - Forecast hourly energy demand.
    - Identify high-demand periods.
    - Support sustainable industrial energy planning.
    """)

    st.subheader("Dataset Overview")

    st.write(
        f"Data period: "
        f"{hourly_df['timestamp'].min():%d %B %Y} to "
        f"{hourly_df['timestamp'].max():%d %B %Y}"
    )

    st.dataframe(
        hourly_df.head(10),
        use_container_width=True,
        hide_index=True
    )

elif page == "Historical Analysis":
    st.header("Historical Energy Analysis")

    # Date range selection
    start_date = hourly_df["timestamp"].min().date()
    end_date = hourly_df["timestamp"].max().date()

    selected_dates = st.date_input(
        "Select date range",
        value=(start_date, end_date),
        min_value=start_date,
        max_value=end_date
    )

    if len(selected_dates) == 2:
        filtered_df = hourly_df[
            (hourly_df["timestamp"].dt.date >= selected_dates[0]) &
            (hourly_df["timestamp"].dt.date <= selected_dates[1])
        ].copy()

        # Energy consumption metrics
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Consumption",
            f"{filtered_df['energy_kwh'].sum():,.2f} kWh"
        )

        col2.metric(
            "Average Hourly Consumption",
            f"{filtered_df['energy_kwh'].mean():.2f} kWh"
        )

        col3.metric(
            "Peak Hourly Consumption",
            f"{filtered_df['energy_kwh'].max():.2f} kWh"
        )

        # Daily energy consumption
        st.subheader("Daily Energy Consumption")

        daily_energy = (
            filtered_df.set_index("timestamp")["energy_kwh"]
            .resample("D")
            .sum()
        )

        st.line_chart(daily_energy)

        # Average hourly consumption
        st.subheader("Average Consumption by Hour")

        filtered_df["hour"] = filtered_df["timestamp"].dt.hour

        hourly_pattern = (
            filtered_df.groupby("hour")["energy_kwh"].mean()
        )

        st.bar_chart(hourly_pattern)

        # Historical data
        with st.expander("View Historical Data"):
            st.dataframe(
                filtered_df[["timestamp", "energy_kwh"]],
                use_container_width=True,
                hide_index=True
            )

    else:
        st.info("Please select a start and end date.")

elif page == "Model Performance":
    st.header("Model Performance")

    # Load evaluation results
    tables_dir = results_dir / "tables"

    test_results = pd.read_csv(
        tables_dir / "test_performance.csv",
        index_col=0
    )

    test_predictions = pd.read_csv(
        tables_dir / "test_predictions.csv",
        parse_dates=["timestamp"]
    )

    importance_df = pd.read_csv(
        tables_dir / "feature_importance.csv"
    )

    # Selected model metrics
    final_results = test_results.loc["Final Random Forest"]

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"{final_results['MAE']:.2f} kWh")
    col2.metric("RMSE", f"{final_results['RMSE']:.2f} kWh")
    col3.metric("R² Score", f"{final_results['R2']:.4f}")

    # Model comparison
    st.subheader("Model Comparison")

    st.dataframe(
        test_results.round(4),
        use_container_width=True
    )

    st.write(
        f"The selected Random Forest model reduced MAE by "
        f"{final_results['MAE Improvement (%)']:.2f}% "
        f"compared to the weekly seasonal baseline."
    )

    # Actual vs predicted consumption
    st.subheader("Actual vs Predicted Consumption")

    days = st.slider(
        "Number of test days to display",
        min_value=1,
        max_value=56,
        value=7
    )

    plot_df = test_predictions.head(days * 24)

    st.line_chart(
        plot_df.set_index("timestamp")[
            ["Actual", "Predicted"]
        ]
    )

    # Feature importance
    st.subheader("Feature Importance")

    st.bar_chart(
        importance_df.set_index("Feature")["Importance"]
    )

    st.caption(
        "Feature importance indicates the relative contribution "
        "of each feature to the Random Forest model."
    )

elif page == "Energy Forecasting":
    st.header("24-Hour Energy Forecasting")

    st.write(
        "Generate hourly energy consumption forecasts "
        "using the trained Random Forest model."
    )

    # Forecast period
    forecast_start = (
        hourly_df["timestamp"].max() + pd.Timedelta(hours=1)
    )

    forecast_date = forecast_start.date()

    st.write(f"Forecast date: {forecast_date:%d %B %Y}")

    # Feature engineering
    def create_features(data):
        df = data.copy()

        df["hour"] = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["month"] = df["timestamp"].dt.month

        df["is_weekend"] = (
            df["day_of_week"] >= 5
        ).astype(int)

        df["hour_sin"] = np.sin(
            2 * np.pi * df["hour"] / 24
        )

        df["hour_cos"] = np.cos(
            2 * np.pi * df["hour"] / 24
        )

        for lag in [24, 48, 72, 168]:
            df[f"lag_{lag}"] = df["energy_kwh"].shift(lag)

        shifted_energy = df["energy_kwh"].shift(24)

        for window in [24, 168]:
            df[f"rolling_mean_{window}"] = (
                shifted_energy.rolling(window).mean()
            )

            df[f"rolling_std_{window}"] = (
                shifted_energy.rolling(window).std()
            )

        return df

    # Generate predictions
    if st.button("Generate Forecast", type="primary"):

        future_timestamps = pd.date_range(
            start=forecast_start,
            periods=24,
            freq="h"
        )

        future_df = pd.DataFrame({
            "timestamp": future_timestamps,
            "energy_kwh": np.nan
        })

        forecast_input = pd.concat(
            [hourly_df, future_df],
            ignore_index=True
        )

        forecast_features = create_features(forecast_input)

        X_future = forecast_features.tail(24)[
            metadata["features"]
        ]

        if X_future.isna().any().any():
            st.error("Insufficient historical data for forecasting.")
        else:
            predictions = model.predict(X_future)

            st.session_state["forecast_df"] = pd.DataFrame({
                "timestamp": future_timestamps,
                "Predicted_Energy_kWh": predictions
            })

    # Display forecast results
    if "forecast_df" in st.session_state:

        forecast_df = st.session_state["forecast_df"]

        energy = forecast_df["Predicted_Energy_kWh"]

        peak_hour = forecast_df.loc[energy.idxmax()]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Consumption",
            f"{energy.sum():.2f} kWh"
        )

        col2.metric(
            "Average Consumption",
            f"{energy.mean():.2f} kWh"
        )

        col3.metric(
            "Peak Consumption",
            f"{energy.max():.2f} kWh"
        )

        col4.metric(
            "Peak Demand Time",
            peak_hour["timestamp"].strftime("%H:%M")
        )

        # Forecast visualisation
        st.subheader("24-Hour Energy Forecast")

        st.line_chart(
            forecast_df.set_index("timestamp")[
                "Predicted_Energy_kWh"
            ]
        )

        # High-demand periods
        st.subheader("Top Five High-Demand Periods")

        peak_periods = forecast_df.nlargest(
            5, "Predicted_Energy_kWh"
        ).copy()

        peak_periods["timestamp"] = (
            peak_periods["timestamp"].dt.strftime("%H:%M")
        )

        st.dataframe(
            peak_periods.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Where operationally feasible, flexible industrial "
            "activities could be scheduled outside the "
            "predicted high-demand periods."
        )

        # Complete forecast
        with st.expander("View Complete Forecast"):
            st.dataframe(
                forecast_df.round(2),
                use_container_width=True,
                hide_index=True
            )

        # Download forecast
        st.download_button(
            label="Download Forecast CSV",
            data=forecast_df.to_csv(index=False),
            file_name="24_hour_energy_forecast.csv",
            mime="text/csv"
        )

        st.caption(
            "This forecast is based on historical data ending "
            "in December 2018. Actual consumption values for "
            "the forecast date are unavailable."
        )

st.sidebar.divider()
st.sidebar.caption("M516 – Business Project in Big Data & AI")
