# ============================================================
# LSTM-BASED STOCK PRICE FORECASTING
# Stock: RELIANCE.NS
# ============================================================

# Install yfinance in Google Colab
# Uncomment the next line if running in Colab
# !pip install yfinance

# ============================================================
# IMPORT LIBRARIES
# ============================================================

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# ============================================================
# CONFIGURATION
# ============================================================

TICKER = "RELIANCE.NS"
START_DATE = "2021-01-01"
END_DATE = "2026-01-01"

LOOKBACK = 60
TRAIN_SPLIT = 0.80

EPOCHS = 25
BATCH_SIZE = 32


# ============================================================
# STEP 1: DOWNLOAD STOCK DATA
# ============================================================

print("\n==========================================")
print("DOWNLOADING STOCK DATA")
print("==========================================")

data = yf.download(
    TICKER,
    start=START_DATE,
    end=END_DATE
)

if data.empty:
    raise ValueError(
        f"No stock data found for ticker: {TICKER}"
    )

print("\nStock Data Downloaded Successfully!")
print(data.head())

print("\nOriginal Dataset Shape:", data.shape)


# ============================================================
# STEP 2: EXTRACT CLOSING PRICE
# ============================================================

print("\n==========================================")
print("EXTRACTING CLOSING PRICES")
print("==========================================")

df = data[["Close"]].copy()

# Remove missing values
df.dropna(inplace=True)

print("\nClosing Price Data:")
print(df.head())

print("\nClosing Price Dataset Shape:", df.shape)


# ============================================================
# STEP 3: SCALE DATA
# ============================================================

print("\n==========================================")
print("SCALING STOCK DATA")
print("==========================================")

scaler = MinMaxScaler(
    feature_range=(0, 1)
)

scaled_data = scaler.fit_transform(df)

print(
    f"\nScaled Dataset Shape: {scaled_data.shape}"
)


# ============================================================
# STEP 4: CREATE LSTM SEQUENCES
# ============================================================

print("\n==========================================")
print("CREATING LSTM SEQUENCES")
print("==========================================")

X = []
y = []

for i in range(LOOKBACK, len(scaled_data)):

    # Previous 60 days
    X.append(
        scaled_data[i - LOOKBACK:i, 0]
    )

    # Next day's closing price
    y.append(
        scaled_data[i, 0]
    )


X = np.array(X)
y = np.array(y)


# Reshape for LSTM
# Shape:
# [samples, time_steps, features]

X = np.reshape(
    X,
    (
        X.shape[0],
        X.shape[1],
        1
    )
)

print("\nX Shape:", X.shape)
print("y Shape:", y.shape)


# ============================================================
# STEP 5: TRAIN TEST SPLIT
# ============================================================

print("\n==========================================")
print("SPLITTING TRAIN AND TEST DATA")
print("==========================================")

split_idx = int(
    len(X) * TRAIN_SPLIT
)

X_train = X[:split_idx]
X_test = X[split_idx:]

y_train = y[:split_idx]
y_test = y[split_idx:]


print(
    f"\nX_train Shape: {X_train.shape}"
)

print(
    f"y_train Shape: {y_train.shape}"
)

print(
    f"X_test Shape: {X_test.shape}"
)

print(
    f"y_test Shape: {y_test.shape}"
)


# ============================================================
# STEP 6: BUILD LSTM MODEL
# ============================================================

print("\n==========================================")
print("BUILDING LSTM MODEL")
print("==========================================")

model = Sequential([

    # First LSTM Layer
    LSTM(
        units=50,
        return_sequences=True,
        input_shape=(
            X_train.shape[1],
            1
        )
    ),

    Dropout(0.2),

    # Second LSTM Layer
    LSTM(
        units=50,
        return_sequences=False
    ),

    Dropout(0.2),

    # Output Layer
    Dense(
        units=1
    )

])


# ============================================================
# STEP 7: COMPILE MODEL
# ============================================================

model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

print("\nModel Architecture:\n")

model.summary()


# ============================================================
# STEP 8: EARLY STOPPING
# ============================================================

early_stop = EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True

)


# ============================================================
# STEP 9: TRAIN MODEL
# ============================================================

print("\n==========================================")
print("TRAINING LSTM MODEL")
print("==========================================")

history = model.fit(

    X_train,

    y_train,

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    validation_data=(
        X_test,
        y_test
    ),

    callbacks=[
        early_stop
    ]

)


# ============================================================
# STEP 10: MAKE PREDICTIONS
# ============================================================

print("\n==========================================")
print("MAKING STOCK PRICE PREDICTIONS")
print("==========================================")

predictions = model.predict(
    X_test
)


# ============================================================
# STEP 11: INVERSE TRANSFORM
# ============================================================

predictions_actual = scaler.inverse_transform(
    predictions
)

y_test_actual = scaler.inverse_transform(
    y_test.reshape(-1, 1)
)


# ============================================================
# STEP 12: MODEL EVALUATION
# ============================================================

print("\n==========================================")
print("MODEL EVALUATION")
print("==========================================")

mae = np.mean(
    np.abs(
        predictions_actual
        -
        y_test_actual
    )
)

rmse = np.sqrt(
    np.mean(
        (
            predictions_actual
            -
            y_test_actual
        ) ** 2
    )
)


print(
    f"\nMean Absolute Error (MAE): ₹{mae:.2f}"
)

print(
    f"Root Mean Squared Error (RMSE): ₹{rmse:.2f}"
)


# ============================================================
# STEP 13: PLOT ACTUAL VS PREDICTED PRICE
# ============================================================

print("\n==========================================")
print("DISPLAYING PREDICTION GRAPH")
print("==========================================")

plt.figure(
    figsize=(14, 6)
)

plt.plot(
    y_test_actual,
    label="Actual Stock Price"
)

plt.plot(
    predictions_actual,
    label="Predicted Stock Price"
)

plt.title(
    f"{TICKER} Stock Price Prediction Evaluation"
)

plt.xlabel(
    "Time Steps (Test Dataset)"
)

plt.ylabel(
    "Stock Price (₹)"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()


# ============================================================
# STEP 14: PLOT TRAINING LOSS
# ============================================================

plt.figure(
    figsize=(12, 5)
)

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title(
    "LSTM Model Training Loss"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Mean Squared Error Loss"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()


# ============================================================
# STEP 15: SAVE TRAINED MODEL
# ============================================================

print("\n==========================================")
print("SAVING TRAINED MODEL")
print("==========================================")

model.save(
    "stock_lstm_model.h5"
)


# ============================================================
# STEP 16: SAVE MINMAX SCALER
# ============================================================

joblib.dump(
    scaler,
    "feature_scaler.pkl"
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n==========================================")
print("TRAINING COMPLETED SUCCESSFULLY!")
print("==========================================")

print("\nSaved Files:")

print(
    "1. stock_lstm_model.h5"
)

print(
    "2. feature_scaler.pkl"
)

print(
    "\nCheck the left-side Files panel in Google Colab."
)

print(
    "Download both files for your PyCharm project."
)

print("\nLSTM Stock Prediction Model Ready! 🚀")