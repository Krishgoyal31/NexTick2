import os
import math
import joblib
import numpy as np
import pandas as pd
import yfinance as yf

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ============================================================
# TENSORFLOW VERSION COMPATIBILITY PATCH
# ============================================================

import tensorflow as tf
from tensorflow.keras.layers import Dense

original_dense_init = Dense.__init__


def patched_dense_init(self, *args, **kwargs):
    kwargs.pop("quantization_config", None)
    original_dense_init(self, *args, **kwargs)


Dense.__init__ = patched_dense_init

from tensorflow.keras.models import load_model


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="AXIOM Multi-Asset Forecasting Engine",
    description="LSTM-based stock price forecasting API for NEXTICK",
    version="1.0.0"
)


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get("/")
async def root():
    return {
        "status": "online",
        "engine": "NEXTICK",
        "service": "AXIOM Forecasting Engine",
        "message": "Neural forecasting infrastructure is operational"
    }


# ============================================================
# HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/health")
async def health():
    return {
        "status": "online",
        "engine": "NEXTICK",
        "service": "AXIOM Forecasting Engine"
    }


# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# ENGINE CONFIGURATION
# ============================================================

LOOKBACK_WINDOW = 60
PLOT_DAYS = 30


# ============================================================
# MODEL CACHE
# ============================================================

model_cache = {}
scaler_cache = {}


# ============================================================
# MODEL ARTIFACT ROUTER
# ============================================================

def get_asset_artifacts(ticker):
    """
    Dynamically loads and caches the correct LSTM model
    and scaler for the requested stock ticker.
    """

    # Return cached model if already loaded
    if ticker in model_cache:
        print(f"⚡ AXIOM CACHE: Using cached model for {ticker}")

        return (
            model_cache[ticker],
            scaler_cache[ticker]
        )

    # Map ticker to model files
    if ticker == "RELIANCE.NS":
        model_path = "stock_lstm_model.h5"
        scaler_path = "feature_scaler.pkl"

    else:
        model_path = f"{ticker}_model.h5"
        scaler_path = f"{ticker}_scaler.pkl"

    # Verify model files exist
    if not os.path.exists(model_path):
        raise HTTPException(
            status_code=404,
            detail=f"Model file missing for {ticker}: {model_path}"
        )

    if not os.path.exists(scaler_path):
        raise HTTPException(
            status_code=404,
            detail=f"Scaler file missing for {ticker}: {scaler_path}"
        )

    try:

        print(
            f"⚙️ AXIOM SYSTEM: Loading {ticker} neural network into memory..."
        )

        # Load LSTM model
        model = load_model(
            model_path,
            compile=False
        )

        # Load scaler
        scaler = joblib.load(
            scaler_path
        )

        # Store in RAM cache
        model_cache[ticker] = model
        scaler_cache[ticker] = scaler

        print(
            f"✅ AXIOM SYSTEM: {ticker} neural network initialized"
        )

        return model, scaler

    except Exception as e:

        print(
            f"❌ AXIOM ERROR: Failed loading {ticker}: {str(e)}"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                f"Failed to initialize neural network "
                f"for {ticker}: {str(e)}"
            )
        )


# ============================================================
# REQUEST MODEL
# ============================================================

class PredictionRequest(BaseModel):
    ticker: str


# ============================================================
# PREDICTION ENDPOINT
# ============================================================

@app.post("/api/predict")
async def predict_next_day(request: PredictionRequest):

    try:

        ticker = request.ticker.strip().upper()

        print("")
        print("================================================")
        print(f"🧠 AXIOM FORECAST REQUEST: {ticker}")
        print("================================================")

        # ----------------------------------------------------
        # LOAD MODEL
        # ----------------------------------------------------

        model, scaler = get_asset_artifacts(ticker)

        # ----------------------------------------------------
        # DOWNLOAD MARKET DATA
        # ----------------------------------------------------

        print(
            f"📡 MARKET DATA: Downloading historical data for {ticker}"
        )

        data = yf.download(
            ticker,
            period="1y",
            progress=False,
            auto_adjust=False
        )

        if data.empty:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Yahoo Finance returned empty dataset "
                    f"for {ticker}"
                )
            )

        # ----------------------------------------------------
        # CLEAN DATA
        # ----------------------------------------------------

        data = data.ffill().bfill()

        dates = (
            data.index
            .strftime("%Y-%m-%d")
            .tolist()
        )

        if "Close" not in data.columns:
            raise HTTPException(
                status_code=500,
                detail="Target variable 'Close' is missing"
            )

        close_data = data["Close"]

        if isinstance(close_data, pd.DataFrame):
            close_data = close_data.iloc[:, 0]

        prices_array = close_data.values.astype(float)

        # ----------------------------------------------------
        # NORMALIZE DATA
        # ----------------------------------------------------

        scaled_data = scaler.transform(
            prices_array.reshape(-1, 1)
        )

        required_data = LOOKBACK_WINDOW + PLOT_DAYS

        if len(scaled_data) < required_data:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Insufficient historical data depth "
                    f"for {ticker}"
                )
            )

        # ----------------------------------------------------
        # CREATE CHART PREDICTION BATCH
        # ----------------------------------------------------

        X_batch = []
        actuals = []
        plot_dates = []

        start_index = len(scaled_data) - PLOT_DAYS

        for i in range(
            start_index,
            len(scaled_data)
        ):

            sequence = scaled_data[
                i - LOOKBACK_WINDOW:i
            ]

            X_batch.append(sequence)

            actuals.append(
                float(prices_array[i])
            )

            plot_dates.append(
                dates[i]
            )

        X_batch = np.array(
            X_batch,
            dtype=np.float32
        )

        # ----------------------------------------------------
        # CHART PREDICTIONS
        # ----------------------------------------------------

        print(
            f"🧠 NEURAL ENGINE: Running batch inference for {ticker}"
        )

        predictions_scaled = model.predict(
            X_batch,
            verbose=0
        )

        predictions = (
            scaler
            .inverse_transform(predictions_scaled)
            .flatten()
            .tolist()
        )

        # ----------------------------------------------------
        # NEXT DAY PREDICTION
        # ----------------------------------------------------

        last_60 = scaled_data[
            -LOOKBACK_WINDOW:
        ].reshape(
            1,
            LOOKBACK_WINDOW,
            1
        )

        print(
            "🔮 AXIOM FORECAST: Computing next-day close price"
        )

        tomorrow_prediction_scaled = model.predict(
            last_60,
            verbose=0
        )

        tomorrow_prediction = float(
            scaler.inverse_transform(
                tomorrow_prediction_scaled
            )[0][0]
        )

        # ----------------------------------------------------
        # VALIDATE PREDICTION
        # ----------------------------------------------------

        if (
            math.isnan(tomorrow_prediction)
            or math.isinf(tomorrow_prediction)
        ):

            raise ValueError(
                "Neural network generated an invalid prediction"
            )

        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        response = {
            "ticker": ticker,
            "predicted_close": round(
                tomorrow_prediction,
                2
            ),
            "chart_dates": plot_dates,
            "chart_actuals": [
                round(value, 2)
                for value in actuals
            ],
            "chart_predictions": [
                round(float(value), 2)
                for value in predictions
            ]
        }

        print("")
        print(
            f"✅ AXIOM FORECAST COMPLETE: "
            f"{ticker} → ₹{response['predicted_close']}"
        )
        print("================================================")
        print("")

        return response

    except HTTPException:
        raise

    except Exception as e:

        print("")
        print(
            f"❌ AXIOM SYSTEM ERROR: {str(e)}"
        )
        print("")

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )