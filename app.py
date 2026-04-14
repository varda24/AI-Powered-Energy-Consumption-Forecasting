import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score


# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(page_title="Energy Forecasting", layout="wide")

st.title("⚡ Energy Consumption Forecasting Dashboard")


# ---------------------------
# SIDEBAR SETTINGS
# ---------------------------
st.sidebar.header("⚙️ Settings")

data_size = st.sidebar.slider("Select Data Size", 10000, 100000, 50000)
forecast_steps = st.sidebar.slider("Forecast Hours", 12, 48, 24)


# ---------------------------
# FILE UPLOAD
# ---------------------------
uploaded_file = st.file_uploader("Upload Dataset (.txt)", type=["txt"])

if uploaded_file is not None:

    # ---------------------------
    # LOAD DATA
    # ---------------------------
    df = pd.read_csv(uploaded_file, sep=';', low_memory=False, na_values=['?'])

    st.subheader("📄 Raw Data")
    st.dataframe(df.head())

    # ---------------------------
    # CLEAN DATA
    # ---------------------------
    df['timestamp'] = pd.to_datetime(
        df['Date'] + ' ' + df['Time'],
        dayfirst=True,
        errors='coerce'
    )

    df['Global_active_power'] = pd.to_numeric(
        df['Global_active_power'],
        errors='coerce'
    )

    df = df[['timestamp', 'Global_active_power']].dropna()

    df.rename(columns={'Global_active_power': 'energy_consumption'}, inplace=True)

    df = df.sort_values('timestamp')

    # Reduce size (controlled by sidebar)
    df = df.head(data_size)

    # ---------------------------
    # RESAMPLE
    # ---------------------------
    df.set_index('timestamp', inplace=True)
    df = df.resample('h').mean()
    df = df.reset_index()

    st.subheader("🧹 Cleaned Data")
    st.dataframe(df.head())

    # ---------------------------
    # FEATURE ENGINEERING
    # ---------------------------
    df['hour'] = df['timestamp'].dt.hour
    df['day'] = df['timestamp'].dt.day
    df['month'] = df['timestamp'].dt.month

    df['lag_1'] = df['energy_consumption'].shift(1)
    df['lag_2'] = df['energy_consumption'].shift(2)
    df['lag_3'] = df['energy_consumption'].shift(3)

    df['rolling_mean_3'] = df['energy_consumption'].rolling(3).mean()
    df['rolling_mean_6'] = df['energy_consumption'].rolling(6).mean()
    df['rolling_std_6'] = df['energy_consumption'].rolling(6).std()

    df.dropna(inplace=True)

    # ---------------------------
    # MODEL TRAINING
    # ---------------------------
    X = df[['hour', 'day', 'month',
            'lag_1', 'lag_2', 'lag_3',
            'rolling_mean_3', 'rolling_mean_6', 'rolling_std_6']]

    y = df['energy_consumption']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    with st.spinner("Training model..."):
        model = RandomForestRegressor(n_estimators=100)
        model.fit(X_train, y_train)

    st.success("✅ Model trained successfully!")

    y_pred = model.predict(X_test)

    # ---------------------------
    # METRICS
    # ---------------------------
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    st.subheader("📊 Model Performance")

    col1, col2 = st.columns(2)
    col1.metric("RMSE", round(rmse, 4))
    col2.metric("R² Score", round(r2, 4))

    # ---------------------------
    # PLOT: ACTUAL VS PREDICTED
    # ---------------------------
    st.subheader("📉 Actual vs Predicted")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y_test.values, label="Actual")
    ax.plot(y_pred, label="Predicted")
    ax.legend()

    st.pyplot(fig)

    # ---------------------------
    # FUTURE FORECAST
    # ---------------------------
    st.subheader("🔮 Future Forecast")

    future = []
    last_row = df.iloc[-1:].copy()

    for _ in range(forecast_steps):
        X_input = last_row[['hour', 'day', 'month',
                            'lag_1', 'lag_2', 'lag_3',
                            'rolling_mean_3', 'rolling_mean_6', 'rolling_std_6']]

        pred = model.predict(X_input)[0]
        future.append(pred)

        # Update lags
        last_row['lag_3'] = last_row['lag_2']
        last_row['lag_2'] = last_row['lag_1']
        last_row['lag_1'] = pred

        # Update rolling mean
        last_row['rolling_mean_3'] = (
            last_row['lag_1'] + last_row['lag_2'] + last_row['lag_3']
        ) / 3

    # Plot future
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(future, label="Future Forecast")
    ax2.legend()

    st.pyplot(fig2)

    # ---------------------------
    # DOWNLOAD BUTTON
    # ---------------------------
    future_df = pd.DataFrame(future, columns=["Forecast"])

    st.download_button(
        label="📥 Download Forecast CSV",
        data=future_df.to_csv(index=False),
        file_name="energy_forecast.csv",
        mime="text/csv"
    )