def create_features(df):
    df['hour'] = df['timestamp'].dt.hour
    df['day'] = df['timestamp'].dt.day
    df['month'] = df['timestamp'].dt.month

    # Lag feature
    df['lag_1'] = df['energy_consumption'].shift(1)

    df.dropna(inplace=True)

    return df