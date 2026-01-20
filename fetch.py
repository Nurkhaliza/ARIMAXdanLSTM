# ========================
# IMPORT
# ========================
import ccxt
import pandas as pd
import time
import os
import json
from datetime import datetime, timezone
from google.oauth2 import service_account
from pandas_gbq import read_gbq, to_gbq
from google.cloud import bigquery
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
import scipy.stats as stats
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error
)

# ========================
# 1. AUTH & SETUP BIGQUERY
# ========================
def get_credentials():
    """
    Mendapatkan credentials dari:
    1. Environment variable GCP_CREDENTIALS (untuk GitHub Actions)
    2. File JSON lokal (untuk development lokal)
    """
    gcp_creds_json = os.environ.get("GCP_CREDENTIALS")
    
    if gcp_creds_json:
        creds_dict = json.loads(gcp_creds_json)
        credentials = service_account.Credentials.from_service_account_info(creds_dict)
        print("✅ Using credentials from environment variable")
        return credentials
    
    local_file = "time-series-analysis-480002-e7649b18ed82.json"
    if os.path.exists(local_file):
        credentials = service_account.Credentials.from_service_account_file(local_file)
        print("✅ Using credentials from local file")
        return credentials
    
    raise Exception("❌ No credentials found! Set GCP_CREDENTIALS env var or provide JSON file.")


credentials = get_credentials()
project_id = "time-series-analysis-480002"
dataset_id = "SOL"

# Mapping interval ke nama tabel BigQuery
interval_table_map = {
    "1m": "SOL_1menit",
    "15m": "SOL_15menit",
    "1h": "SOL_1jam",
    "1d": "SOL_1hari",
    "1M": "SOL_1bulan"
}

# SOL listing date di KuCoin (Agustus 2021)
SOL_LISTING_DATE_1M = int(datetime(2021, 8, 4, tzinfo=timezone.utc).timestamp() * 1000)
SOL_LISTING_DATE_ALL = int(datetime(2021, 8, 1, tzinfo=timezone.utc).timestamp() * 1000)

# ==================== 1. LOAD DATA ====================
SERVICE_ACCOUNT = ""

client = bigquery.Client(credentials=credentials, project=credentials.project_id)

query = """
    SELECT *
    FROM time-series-analysis-480002.SOL.SOL_main
    ORDER BY timestamp
"""
df = client.query(query).to_dataframe()

print("Data shape:", df.shape)
df.head()

df['timestamp'] = pd.to_datetime(df['timestamp'])
df['time_numeric'] = (df['timestamp'] - df['timestamp'].min()).dt.total_seconds()

# Scaling agar exog stabil
df['time_scaled'] = (df['time_numeric'] - df['time_numeric'].mean()) / df['time_numeric'].std()

X = df['time_numeric']
Y = df['close']

correlation = X.corr(Y)
print("Korelasi waktu vs close:", correlation)

plt.figure(figsize=(6,4))
plt.scatter(X, Y, s=5)
plt.xlabel("Waktu (detik)")
plt.ylabel("Close Price")
plt.title("Scatter Plot X vs Y")
plt.grid(True)
plt.show()

# ==================== 3. ADF UJI STASIONERITAS ====================
result = adfuller(df['close'])
print("\nADF Awal")
print("ADF Statistic:", result[0])
print("p-value:", result[1])

# ==================== 4. DIFFERENCING ====================
df['close_diff_1'] = df['close'].diff()
df_diff = df.dropna()

print("Data shape setelah differencing:", df_diff.shape)
df_diff[['close', 'close_diff_1']].head()

# ==================== 5. ADF Setelah Differencing ====================
result_diff = adfuller(df_diff['close_diff_1'])
print("\nADF Setelah Differencing")
print("ADF Statistic:", result_diff[0])
print("p-value:", result_diff[1])

# ==================== PLOT DATA ASLI ====================
plt.figure(figsize=(12,4))
plt.plot(df['timestamp'], df['close'], linewidth=1)
plt.title("Data Asli (Sebelum Differencing)")
plt.xlabel("Waktu")
plt.ylabel("Close Price")
plt.grid(True)
plt.show()

# ==================== PLOT DATA SETELAH DIFFERENCING ====================
plt.figure(figsize=(12,4))
plt.plot(df_diff['timestamp'], df_diff['close_diff_1'], linewidth=1)
plt.title("Data Setelah Differencing 1x")
plt.xlabel("Waktu")
plt.ylabel("Close Price")
plt.grid(True)
plt.show()

# ==================== 6. ACF & PACF ====================
plt.figure(figsize=(10,4))
plot_acf(df_diff['close_diff_1'], lags=40)
plt.grid(True)
plt.title("ACF Setelah Differencing")
plt.show()

plt.figure(figsize=(10,4))
plot_pacf(df_diff['close_diff_1'], lags=40, method='ywm')
plt.grid(True)
plt.title("PACF Setelah Differencing")
plt.show()

# ==================== 7. ARIMAX MODEL ====================
y = df['close']
exog = df[['time_scaled']]

# ARIMAX(1,1,1)
model_111 = SARIMAX(y, exog=exog, order=(1,1,1), enforce_stationarity=False, enforce_invertibility=False)
result_111 = model_111.fit(method='lbfgs', maxiter=300, disp=False)
print(result_111.summary())

# ARIMAX(2,1,1)
model_211 = SARIMAX(y, exog=exog, order=(2,1,1), enforce_stationarity=False, enforce_invertibility=False)
result_211 = model_211.fit(method='lbfgs', maxiter=300, disp=False)
print(result_211.summary())

# ARIMAX(1,1,2)
model_112 = SARIMAX(y, exog=exog, order=(1,1,2), enforce_stationarity=False, enforce_invertibility=False)
result_112 = model_112.fit(method='lbfgs', maxiter=300, disp=False)
print(result_112.summary())

# ==================== 8. AIC TABLE ====================
aic_table = pd.DataFrame({
    "Model": ["ARIMAX(1,1,1)", "ARIMAX(2,1,1)", "ARIMAX(1,1,2)"],
    "AIC": [result_111.aic, result_211.aic, result_112.aic]
})
aic_table

# ==================== 9. RESIDUAL ANALYSIS ====================
residuals = result_112.resid

plt.figure(figsize=(12,4))
plt.plot(residuals)
plt.grid(True)
plt.title("Residual ARIMAX(1,1,2)")
plt.show()

plt.figure(figsize=(10,4))
plot_acf(residuals, lags=40)
plt.grid(True)
plt.title("ACF Residual")
plt.show()

lb_test = acorr_ljungbox(residuals, lags=[10,20], return_df=True)
lb_test

plt.figure(figsize=(6,4))
plt.hist(residuals, bins=50)
plt.grid(True)
plt.title("Histogram Residual")
plt.show()

plt.figure(figsize=(6,4))
stats.probplot(residuals, dist="norm", plot=plt)
plt.grid(True)
plt.title("Q-Q Plot Residual")
plt.show()

# ==================== 10. MULTI-HORIZON FORECAST ====================
horizons = {
    "1_menit": 1,
    "15_menit": 15,
    "1_jam": 60,
    "1_hari": 1440,
    "1_bulan": 43200
}

def arimax_forecast(result, df, steps):
    last_time = df['time_numeric'].iloc[-1]
    step_size = df['time_numeric'].diff().median()

    future_time = [last_time + step_size*(i+1) for i in range(steps)]
    exog_future = pd.DataFrame({'time_scaled':
        (pd.Series(future_time) - df['time_numeric'].mean()) / df['time_numeric'].std()
    })

    forecast = result.get_forecast(steps=steps, exog=exog_future)
    return forecast.predicted_mean, forecast.conf_int()

forecast_results = {}

for label, steps in horizons.items():
    pred, conf = arimax_forecast(result_112, df, steps)
    forecast_results[label] = {
        "prediksi": pred.iloc[-1],
        "lower_ci": conf.iloc[-1,0],
        "upper_ci": conf.iloc[-1,1],
    }

forecast_arimax = pd.DataFrame(forecast_results).T
forecast_arimax

# ==================== PLOT FORECAST ====================
plt.figure(figsize=(10,4))
plt.plot(df['timestamp'], df['close'], label='Aktual')

# Mapping frekuensi otomatis
freq_map = {
    "1 menit": "min",
    "15 menit": "15min",
    "1 jam": "H",
    "1 hari": "D",
    "1 bulan": "M"
}

for label, steps in horizons.items():
    pred, _ = arimax_forecast(result_112, df, steps)

    # Tentukan frekuensi berdasarkan label
    freq_value = freq_map.get(label, "min")  # default min kalau tidak ditemukan

    future_time = pd.date_range(
        start=df['timestamp'].iloc[-1],
        periods=steps+1,
        freq=freq_value
    )[1:]

    plt.plot(future_time, pred, linestyle='--', label=f'Forecast {label}')

plt.title("Forecast ARIMAX Multi-Horizon")
plt.xlabel("Waktu")
plt.ylabel("Close")
plt.grid(True)
plt.legend()
plt.show()

# ==================== 11. TRAIN TEST SPLIT ====================
train_size = int(len(df) * 0.8)
train = df.iloc[:train_size]
test  = df.iloc[train_size:]

y_train = train['close']
y_test  = test['close']

exog_train = train[['time_scaled']]
exog_test  = test[['time_scaled']]

# ==================== 12. FIT MODEL TRAIN ====================
model = SARIMAX(
    y_train,
    exog=exog_train,
    order=(1,1,2),
    enforce_stationarity=False,
    enforce_invertibility=False
)

result_train = model.fit(method='lbfgs', maxiter=500, disp=False)
print(result_train.summary())

# ==================== 13. FORECAST TEST ====================

forecast_test = result_train.get_forecast(
    steps=len(test),
    exog=exog_test
)

y_pred = forecast_test.predicted_mean
conf_int = forecast_test.conf_int()
conf_int.columns = ['lower_ci', 'upper_ci']


# ==================== PLOT AKTUAL VS PREDIKSI ====================
plt.figure(figsize=(12,5))
plt.plot(test['timestamp'], y_test, label='Aktual', linewidth=2)
plt.plot(test['timestamp'], y_pred, linestyle='--', linewidth=2, label='Prediksi ARIMAX')

plt.fill_between(test['timestamp'], conf_int['lower_ci'], conf_int['upper_ci'], alpha=0.3, label="Confidence Interval")

plt.title("Aktual vs Prediksi ARIMAX(1,1,2)")
plt.xlabel("Waktu")
plt.ylabel("Close")
plt.grid(True)
plt.legend()
plt.show()

# ==================== 14. METRIK AKURASI ====================
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae  = mean_absolute_error(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print("\nRMSE :", rmse)
print("MAE  :", mae)
print("MAPE :", mape)

# ==================== 15. EVALUASI PER HORIZON ====================
def evaluate_arimax_horizon(df, horizon, order=(1,1,2)):
    # Ensure there is enough data for both training and testing
    if len(df) <= horizon:
        print(f"Skipping horizon {horizon}: Not enough data for training with this horizon. DataFrame length: {len(df)}")
        return np.nan, np.nan, np.nan # Return NaN for metrics

    train = df.iloc[:-horizon]
    test  = df.iloc[-horizon:]

    # Check if training data is empty after slicing
    if train.empty:
        print(f"Skipping horizon {horizon}: Training data became empty after slicing. DataFrame length: {len(df)}")
        return np.nan, np.nan, np.nan

    y_train = train['close']
    y_test  = test['close']

    exog_train = train[['time_scaled']]
    exog_test  = test[['time_scaled']]

    model = SARIMAX(
        y_train,
        exog=exog_train,
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    result = model.fit(disp=False)
    forecast = result.get_forecast(steps=horizon, exog=exog_test)

    y_pred = forecast.predicted_mean

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

    return rmse, mae, mape


results = []

for label, h in horizons.items():
    rmse, mae, mape = evaluate_arimax_horizon(df, h)
    results.append([label, rmse, mae, mape])

evaluasi_arimax = pd.DataFrame(results, columns=["Horizon", "RMSE", "MAE", "MAPE"])
print(evaluasi_arimax)

# Pastikan timestamp datetime
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Ambil kolom target
data = df[['close']].values

# Split data
train_size = int(len(data) * 0.8)
train_data = data[:train_size]
test_data  = data[train_size:]

# Normalisasi Min-Max
scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_data)
test_scaled  = scaler.transform(test_data)

df_norm_check = pd.DataFrame({
    'Close_Asli': train_data.flatten(),
    'Close_Normalisasi': train_scaled.flatten()
})

print("Preview hasil normalisasi (Train Data):")
df_norm_check.head()

scaler_info = pd.DataFrame({
    'Keterangan': ['Minimum', 'Maximum'],
    'Nilai': [scaler.data_min_[0], scaler.data_max_[0]]
})

print("\nInformasi Skala Normalisasi:")
scaler_info

TIME_STEP = 60

def create_sequence(data, time_step):
    X, y = [], []
    for i in range(len(data) - time_step):
        X.append(data[i:i+time_step, 0])
        y.append(data[i+time_step, 0])
    return np.array(X), np.array(y)

X_train, y_train = create_sequence(train_scaled, TIME_STEP)
X_test, y_test   = create_sequence(test_scaled, TIME_STEP)

# Reshape untuk LSTM
X_train = X_train.reshape(X_train.shape[0], TIME_STEP, 1)
X_test  = X_test.reshape(X_test.shape[0], TIME_STEP, 1)

print("Jumlah data training :", X_train.shape)
print("Jumlah data testing  :", X_test.shape)

model = Sequential([
    Input(shape=(TIME_STEP, 1)),
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    LSTM(64),
    Dropout(0.2),
    Dense(1)
])

model.compile(
    optimizer='adam',
    loss='mse'
)

model.summary()

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

EPOCHS = 50
BATCH_SIZE = 32

history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test, y_test),
    callbacks=[early_stopping],
    verbose=1
)

y_train_pred = model.predict(X_train)
y_test_pred  = model.predict(X_test)

y_train_pred_denorm = scaler.inverse_transform(y_train_pred)
y_train_denorm      = scaler.inverse_transform(y_train.reshape(-1, 1))

y_test_pred_denorm = scaler.inverse_transform(y_test_pred)
y_test_denorm      = scaler.inverse_transform(y_test.reshape(-1, 1))

horizons_fast = {
    "1_menit": 1,
    "15_menit": 15,
    "1_jam": 60,
    "1_hari": 24,     # asumsi data per jam
    "1_bulan": 30     # asumsi data per hari
}

def fast_lstm_forecast(model, last_sequence, n_steps, scaler):
    preds = []
    seq = last_sequence.copy()

    for _ in range(n_steps):
        pred = model.predict(seq.reshape(1, TIME_STEP, 1), verbose=0)
        preds.append(pred[0, 0])
        seq = np.vstack([seq[1:], pred])

    preds = np.array(preds).reshape(-1, 1)
    preds_denorm = scaler.inverse_transform(preds)

    return preds_denorm

last_sequence = test_scaled[-TIME_STEP:]

forecast_results = {}

for horizon, steps in horizons_fast.items():
    forecast_results[horizon] = fast_lstm_forecast(
        model,
        last_sequence,
        steps,
        scaler
    )

# ==================== EVALUASI TRAINING ====================
mse_train  = mean_squared_error(y_train_denorm, y_train_pred_denorm)
rmse_train = np.sqrt(mse_train)
mae_train  = mean_absolute_error(y_train_denorm, y_train_pred_denorm)
mape_train = mean_absolute_percentage_error(
    y_train_denorm,
    y_train_pred_denorm
) * 100

akurasi_train = 100 - mape_train

# ==================== EVALUASI TESTING ====================
mse_test  = mean_squared_error(y_test_denorm, y_test_pred_denorm)
rmse_test = np.sqrt(mse_test)
mae_test  = mean_absolute_error(y_test_denorm, y_test_pred_denorm)
mape_test = mean_absolute_percentage_error(
    y_test_denorm,
    y_test_pred_denorm
) * 100

akurasi_test = 100 - mape_test

# ==================== SUMMARY TRAIN vs TEST ====================
eval_summary = pd.DataFrame({
    "Dataset": ["Training", "Testing"],
    "MSE": [mse_train, mse_test],
    "RMSE": [rmse_train, rmse_test],
    "MAE": [mae_train, mae_test],
    "MAPE": [mape_train, mape_test],
    "Akurasi": [akurasi_train, akurasi_test]
})

eval_summary

# ==================== EVALUASI FORECAST PER HORIZON ====================
evaluasi_lstm = []

for horizon, preds in forecast_results.items():
    n = len(preds)

    # data aktual terakhir
    actual = data[-n:]

    mse  = mean_squared_error(actual, preds)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(actual, preds)
    mape = mean_absolute_percentage_error(actual, preds) * 100
    akurasi = 100 - mape

    evaluasi_lstm.append([
        horizon,
        n,
        mse,
        rmse,
        mae,
        mape,
        akurasi
    ])

evaluasi_lstm = pd.DataFrame(
    evaluasi_lstm,
    columns=[
        "Horizon",
        "Jumlah_Prediksi",
        "MSE",
        "RMSE",
        "MAE",
        "MAPE",
        "Akurasi"
    ]
)

evaluasi_lstm

# ======================================================
# SETUP BIGQUERY CLIENT (SUDAH AUTENTIKASI COLAB)
# ======================================================
PROJECT_ID = "uasarw-483505"
DATASET_ID = "arimax_lstm"

client = bigquery.Client(credentials=credentials, project=PROJECT_ID)


# ======================================================
# BUAT DATASET (AMAN WALAU SUDAH ADA)
# ======================================================
dataset_ref = f"{PROJECT_ID}.{DATASET_ID}"
dataset = bigquery.Dataset(dataset_ref)
dataset.location = "US"

client.create_dataset(dataset, exists_ok=True)
print("✅ Dataset siap digunakan")


# ======================================================
# FUNGSI UPLOAD DATAFRAME
# ======================================================
def upload_to_bigquery(df, table_name):
    table_id = f"{PROJECT_ID}.{DATASET_ID}.{table_name}"

    job_config = bigquery.LoadJobConfig(
        write_disposition="WRITE_TRUNCATE"
    )

    job = client.load_table_from_dataframe(
        df,
        table_id,
        job_config=job_config
    )

    job.result()
    print(f"✅ {table_name} berhasil di-upload")


# ======================================================
# A. DATA AWAL & TRANSFORMASI
# ======================================================
upload_to_bigquery(df, "data_asli")
upload_to_bigquery(df_diff, "data_setelah_differencing")


# ======================================================
# B. HASIL ARIMAX
# ======================================================
upload_to_bigquery(
    forecast_arimax.reset_index(),
    "forecast_arimax"
)

upload_to_bigquery(
    evaluasi_arimax,
    "evaluasi_arimax"
)

# ======================================================
# C. HASIL LSTM
# ======================================================
upload_to_bigquery(
    df_norm_check,
    "lstm_normalisasi_train"
)

upload_to_bigquery(
    forecast_summary_lstm,
    "forecast_summary_lstm"
)

upload_to_bigquery(
    evaluasi_lstm,
    "evaluasi_lstm"
)


print("🎉 SEMUA DATA & HASIL BERHASIL DI-UPLOAD KE BIGQUERY SANDBOX")