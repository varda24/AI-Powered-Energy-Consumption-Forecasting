import pandas as pd

def load_data(path):
    df = pd.read_csv(
        path,
        sep=';',
        low_memory=False,
        na_values=['?']
    )
    return df


def clean_data(df):
    # Combine Date + Time into timestamp
    df['timestamp'] = pd.to_datetime(
        df['Date'] + ' ' + df['Time'],
        errors='coerce'
    )

    # Convert energy column to numeric
    df['Global_active_power'] = pd.to_numeric(
        df['Global_active_power'],
        errors='coerce'
    )

    # Keep only required columns
    df = df[['timestamp', 'Global_active_power']]

    # Drop missing values
    df = df.dropna()

    # Rename column
    df.rename(columns={
        'Global_active_power': 'energy_consumption'
    }, inplace=True)

    # Sort by time (VERY IMPORTANT)
    df = df.sort_values('timestamp')

    return df