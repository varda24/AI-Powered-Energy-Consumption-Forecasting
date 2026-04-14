import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score


# =========================
# LOAD DATA
# =========================
def load_data(path):
    return pd.read_csv(path, sep=';', low_memory=False, na_values=['?'])


# =========================
# CLEAN DATA
# =========================
def clean_data(df):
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

    df.rename(columns={
        'Global_active_power': 'energy_consumption'
    }, inplace=True)

    df = df.sort_values('timestamp')

    return df


# =========================
# RESAMPLE
# =========================
def resample_data(df):
    df.set_index('timestamp', inplace=True)
    df = df.resample('h').mean()
    df = df.reset_index()
    return df


# =========================
# FEATURE ENGINEERING
# =========================
def create_features(df):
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

    return df


# =========================
# TRAIN MODEL
# =========================
def train_model(df):
    X = df[['hour', 'day', 'month',
            'lag_1', 'lag_2', 'lag_3',
            'rolling_mean_3', 'rolling_mean_6', 'rolling_std_6']]

    y = df['energy_consumption']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = RandomForestRegressor(n_estimators=100)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    return model, X_test, y_test, y_pred


# =========================
# EVALUATION
# =========================
def evaluate_model(y_test, y_pred):
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\n📊 Model Performance:")
    print("RMSE:", round(rmse, 4))
    print("R² Score:", round(r2, 4))


# =========================
# VISUALIZATION
# =========================
def plot_results(y_test, y_pred):
    plt.figure(figsize=(10, 5))
    plt.plot(y_test.values, label='Actual')
    plt.plot(y_pred, label='Predicted')
    plt.legend()
    plt.title("Energy Consumption Forecast")

    plt.savefig("outputs/result.png")
    plt.show()


# =========================
# FUTURE FORECAST
# =========================
def forecast_future(model, df, steps=24):
    future_preds = []

    last_row = df.iloc[-1:].copy()

    for _ in range(steps):
        X = last_row[['hour', 'day', 'month',
                      'lag_1', 'lag_2', 'lag_3',
                      'rolling_mean_3', 'rolling_mean_6', 'rolling_std_6']]

        pred = model.predict(X)[0]
        future_preds.append(pred)

        # Shift lag values
        last_row['lag_3'] = last_row['lag_2']
        last_row['lag_2'] = last_row['lag_1']
        last_row['lag_1'] = pred

        # Update rolling features
        last_row['rolling_mean_3'] = (
            last_row['lag_1'] + last_row['lag_2'] + last_row['lag_3']
        ) / 3

    return future_preds


def plot_future(future):
    import matplotlib.pyplot as plt
    import os

    # Ensure folder exists
    os.makedirs("outputs", exist_ok=True)

    plt.figure()
    plt.plot(future, label="Future Forecast")
    plt.title("Next 24 Hours Energy Prediction")
    plt.xlabel("Hours Ahead")
    plt.ylabel("Energy")
    plt.legend()

    # ✅ SAVE FIRST
    plt.savefig("outputs/future.png")

    # ✅ THEN SHOW
    plt.show()

    # ✅ FORCE CLOSE (important)
    plt.close()


# =========================
# MAIN
# =========================
def main():
    print("Loading dataset...")
    df = load_data("data/energy.txt")

    print("Cleaning data...")
    df = clean_data(df)

    # Reduce size for speed
    df = df.head(100000)

    print("Resampling data...")
    df = resample_data(df)

    print("Creating features...")
    df = create_features(df)

    print("Training model...")
    model, X_test, y_test, y_pred = train_model(df)

    evaluate_model(y_test, y_pred)

    print("Plotting results...")
    plot_results(y_test, y_pred)

    print("\n🔮 Forecasting next 24 hours...")
    future = forecast_future(model, df, steps=24)
    print(future)

    plot_future(future)
    

if __name__ == "__main__":
    main()