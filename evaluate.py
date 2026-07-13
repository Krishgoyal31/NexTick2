import numpy as np
import pandas as pd
import yfinance as yf
import joblib

# --- PATCH: Fixes the 'Dense' layer error ---
import tensorflow as tf
from tensorflow.keras.layers import Dense

original_dense_init = Dense.__init__


def patched_dense_init(self, *args, **kwargs):
    kwargs.pop('quantization_config', None)
    original_dense_init(self, *args, **kwargs)


Dense.__init__ = patched_dense_init

from tensorflow.keras.models import load_model
# --------------------------------------------

from sklearn.metrics import mean_squared_error, mean_absolute_error

TICKERS = ["TCS.NS", "HDFCBANK.NS", "INFY.NS", "RELIANCE.NS"]
LOOKBACK_WINDOW = 60


def evaluate_models():
    print(f"{'Ticker':<15} | {'RMSE':<10} | {'MAE':<10}")
    print("-" * 40)

    for ticker in TICKERS:
        try:
            model_name = "stock_lstm_model.h5" if ticker == "RELIANCE.NS" else f"{ticker}_model.h5"
            scaler_name = "feature_scaler.pkl" if ticker == "RELIANCE.NS" else f"{ticker}_scaler.pkl"

            model = load_model(model_name)
            scaler = joblib.load(scaler_name)

            data = yf.download(ticker, period="1y").ffill().bfill()
            close_data = data['Close'].iloc[:, 0] if isinstance(data['Close'], pd.DataFrame) else data['Close']
            values = close_data.values.reshape(-1, 1)

            scaled_data = scaler.transform(values)

            X_test, y_test = [], []
            for i in range(LOOKBACK_WINDOW, len(scaled_data)):
                X_test.append(scaled_data[i - LOOKBACK_WINDOW:i, 0])
                y_test.append(scaled_data[i, 0])

            X_test, y_test = np.array(X_test), np.array(y_test)
            X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

            predictions = model.predict(X_test, verbose=0)
            predictions = scaler.inverse_transform(predictions)
            actuals = scaler.inverse_transform(y_test.reshape(-1, 1))

            rmse = np.sqrt(mean_squared_error(actuals, predictions))
            mae = mean_absolute_error(actuals, predictions)

            print(f"{ticker:<15} | {rmse:>10.2f} | {mae:>10.2f}")

        except Exception as e:
            print(f"{ticker:<15} | ERROR")


if __name__ == "__main__":
    evaluate_models()