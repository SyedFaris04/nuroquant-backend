"""
backend/main.py
─────────────────────────────────────────────────────────────────────────────
FastAPI server — the bridge between your ML models and the React frontend.

ALL ENDPOINTS:
    GET  /                          health check
    GET  /tickers                   list of all available tickers
    GET  /overview                  all tickers with signals from all 4 models
    GET  /stock/{ticker}            OHLCV price history for one ticker
    GET  /explain/{ticker}          AI copilot explanation (all 4 models)
    GET  /compare/{ticker}          side-by-side 4-model comparison for ticker
    GET  /metrics                   all 4 model accuracy metrics (for Compare page)
    GET  /news/{ticker}             GDELT news headlines for one ticker
    GET  /game/question             random stock question for prediction game
    POST /game/answer               submit game answer, get result + score

HOW TO RUN LOCALLY:
    pip install fastapi uvicorn pandas numpy
    uvicorn main:app --reload --port 8000

HOW TO DEPLOY ON RENDER:
    Start command: uvicorn main:app --host 0.0.0.0 --port $PORT

CORS is enabled for all origins during development.
Restrict to your Vercel domain before final submission.
─────────────────────────────────────────────────────────────────────────────
"""

import json
import random
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import logging

from copilot_engine import explain, get_all_model_metrics, get_ticker_comparison

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("nuroquant-api")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent
PROCESSED_DIR   = BASE_DIR / "data" / "processed"
PREDICTIONS_DIR = BASE_DIR / "data" / "predictions"
NEWS_DIR        = BASE_DIR / "data" / "raw" / "news"
METRICS_FILE    = PREDICTIONS_DIR / "model_metrics.json"

PREDICTION_FILES = {
    "xgb_finance"    : PREDICTIONS_DIR / "xgb_finance_predictions.csv",
    "xgb_sentiment"  : PREDICTIONS_DIR / "xgb_sentiment_predictions.csv",
    "lstm_finance"   : PREDICTIONS_DIR / "lstm_finance_predictions.csv",
    "lstm_sentiment" : PREDICTIONS_DIR / "lstm_sentiment_predictions.csv",
}

FINANCE_CSV   = PROCESSED_DIR / "features_finance.csv"
SENTIMENT_CSV = PROCESSED_DIR / "features_sentiment.csv"

# ── App Setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "NuroQuant API",
    description = "Sentiment-enhanced stock signal prediction — FYP backend",
    version     = "1.0.0",
)

# CORS — allow React frontend to call this API
# Update the origins list to your Vercel URL before final submission
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],   # replace with ["https://nuroquant.vercel.app"] for production
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ── In-memory cache — loaded once at startup ───────────────────────────────────
_cache: dict = {}


def load_predictions() -> dict[str, pd.DataFrame]:
    """
    Load all prediction CSVs into memory at startup.
    Handles both new 4-variant files and old xgb_predictions/lstm_predictions files.
    """
    preds = {}

    new_files = {
        "xgb_finance"    : PREDICTIONS_DIR / "xgb_finance_predictions.csv",
        "xgb_sentiment"  : PREDICTIONS_DIR / "xgb_sentiment_predictions.csv",
        "lstm_finance"   : PREDICTIONS_DIR / "lstm_finance_predictions.csv",
        "lstm_sentiment" : PREDICTIONS_DIR / "lstm_sentiment_predictions.csv",
    }

    # Old files used as fallback before retraining is done
    old_files = {
        "xgb_finance"  : PREDICTIONS_DIR / "xgb_predictions.csv",
        "lstm_finance" : PREDICTIONS_DIR / "lstm_predictions.csv",
    }

    for key, path in new_files.items():
        if path.exists():
            try:
                df = pd.read_csv(path)
                df["date"] = pd.to_datetime(df["date"])
                df["ticker"] = df["ticker"].astype(str).str.upper()
                preds[key] = df
                logger.info(f"Loaded {key}: {len(df):,} rows")
            except Exception as e:
                logger.warning(f"Failed to load {path.name}: {e}")
        else:
            # Try old file as fallback
            old_path = old_files.get(key)
            if old_path and old_path.exists():
                try:
                    df = pd.read_csv(old_path)
                    df.columns = df.columns.str.strip()

                    # Normalise column names
                    col_map = {}
                    if "Ticker" in df.columns: col_map["Ticker"] = "ticker"
                    if "Date"   in df.columns: col_map["Date"]   = "date"
                    if "xgb_pred"  in df.columns: col_map["xgb_pred"]  = "predicted_signal"
                    if "xgb_prob"  in df.columns: col_map["xgb_prob"]  = "confidence_raw"
                    if "lstm_pred" in df.columns: col_map["lstm_pred"] = "predicted_signal"
                    if "lstm_prob" in df.columns: col_map["lstm_prob"] = "confidence_raw"
                    if "Target"    in df.columns: col_map["Target"]    = "actual_signal"
                    df = df.rename(columns=col_map)

                    if "confidence_raw" in df.columns:
                        df["confidence"] = (df["confidence_raw"] * 100).round(2)
                    if "predicted_signal" in df.columns:
                        df["signal_label"] = df["predicted_signal"].map({1: "BUY", 0: "SELL"})

                    df["date"] = pd.to_datetime(df["date"])
                    df["ticker"] = df["ticker"].astype(str).str.upper()
                    preds[key] = df
                    logger.info(f"Loaded {key} (fallback from {old_path.name}): {len(df):,} rows")
                except Exception as e:
                    logger.warning(f"Failed to load fallback {old_path.name}: {e}")
            else:
                logger.warning(f"No prediction file found for {key} — run train_xgboost.py / train_lstm.py")

    return preds


def load_features() -> pd.DataFrame:
    """
    Load feature data for OHLCV + indicators.
    Tries features_finance.csv first (generated by build_features.py),
    then falls back to features_stock.csv (from original notebooks).
    """
    for path in [FINANCE_CSV, PROCESSED_DIR / "features_stock.csv"]:
        if path.exists():
            try:
                df = pd.read_csv(path)
                df.columns = df.columns.str.strip()

                # Normalise column names — features_stock.csv uses Title Case
                col_map = {}
                if "Date"   in df.columns: col_map["Date"]   = "date"
                if "Ticker" in df.columns: col_map["Ticker"] = "ticker"
                if "RSI"    in df.columns: col_map["RSI"]    = "rsi"
                if "MACD"   in df.columns: col_map["MACD"]   = "macd"
                if "MACD_signal" in df.columns: col_map["MACD_signal"] = "macd_signal"
                if "BB_upper"    in df.columns: col_map["BB_upper"]    = "bb_upper"
                if "BB_mid"      in df.columns: col_map["BB_mid"]      = "bb_mid"
                if "BB_lower"    in df.columns: col_map["BB_lower"]    = "bb_lower"
                if "SMA_10"      in df.columns: col_map["SMA_10"]      = "sma_10"
                if "SMA_20"      in df.columns: col_map["SMA_20"]      = "sma_50"
                if "Target"      in df.columns: col_map["Target"]      = "signal"
                df = df.rename(columns=col_map)

                df["date"] = pd.to_datetime(df["date"])
                df["ticker"] = df["ticker"].astype(str).str.upper()
                logger.info(f"Loaded features from {path.name}: {len(df):,} rows")
                return df
            except Exception as e:
                logger.warning(f"Failed to load {path.name}: {e}")

    logger.warning("No feature file found — run build_features.py")
    return pd.DataFrame()


def load_news() -> pd.DataFrame:
    """Load combined GDELT news parquet."""
    news_path = NEWS_DIR / "all_news.parquet"
    if news_path.exists():
        df = pd.read_parquet(news_path)
        logger.info(f"Loaded all_news.parquet: {len(df):,} rows")
        return df
    logger.warning("all_news.parquet not found — run fetch_news.py")
    return pd.DataFrame()


@app.on_event("startup")
async def startup_event():
    """Load all data files into memory when the server starts."""
    logger.info("Starting NuroQuant API ...")
    _cache["predictions"] = load_predictions()
    _cache["features"]    = load_features()
    _cache["news"]        = load_news()

    # Get list of available tickers from predictions
    all_tickers = set()
    for df in _cache["predictions"].values():
        all_tickers.update(df["ticker"].unique())
    _cache["tickers"] = sorted(all_tickers)

    logger.info(f"Ready — {len(_cache['tickers'])} tickers available")


# ── Pydantic Models (request/response shapes) ─────────────────────────────────

class GameAnswer(BaseModel):
    ticker      : str
    date        : str
    user_signal : str   # "BUY" or "SELL"
    model_key   : str   # which model variant the question was from


class GameResult(BaseModel):
    correct         : bool
    actual_signal   : str
    confidence      : float
    explanation     : str
    points_earned   : int


# ── Helper Functions ───────────────────────────────────────────────────────────

def get_latest_signals_for_ticker(ticker: str) -> dict:
    """Get the most recent prediction from each of the 4 models for a ticker."""
    ticker  = ticker.upper()
    signals = {}

    for model_key, df in _cache.get("predictions", {}).items():
        ticker_df = df[df["ticker"] == ticker].sort_values("date")
        if not ticker_df.empty:
            row = ticker_df.iloc[-1]

            # Handle both column naming conventions
            signal_label = str(row.get("signal_label", "N/A"))
            if signal_label == "N/A" and "predicted_signal" in row:
                signal_label = "BUY" if int(row["predicted_signal"]) == 1 else "SELL"

            confidence = 50.0
            if "confidence" in row and pd.notna(row["confidence"]):
                confidence = round(float(row["confidence"]), 1)

            signals[model_key] = {
                "signal_label" : signal_label,
                "confidence"   : confidence,
                "date"         : row["date"].strftime("%Y-%m-%d"),
            }

    return signals


def get_ohlcv_for_ticker(ticker: str, days: int = 90) -> list[dict]:
    """Get the last N days of OHLCV + indicator data for a ticker."""
    features = _cache.get("features", pd.DataFrame())
    if features.empty:
        return []

    ticker_df = (
        features[features["ticker"] == ticker.upper()]
        .sort_values("date")
        .tail(days)
    )

    if ticker_df.empty:
        return []

    # Flexible column selection — works with both features_finance and features_stock
    possible_cols = [
        "date", "Open", "High", "Low", "Close", "Volume",
        "rsi", "macd", "macd_signal", "bb_upper", "bb_mid", "bb_lower",
        "sma_10", "sma_50", "ema_12", "ema_26",
    ]
    cols = [c for c in possible_cols if c in ticker_df.columns]

    result = ticker_df[cols].copy()
    result["date"] = result["date"].dt.strftime("%Y-%m-%d")
    result = result.where(pd.notna(result), None)
    return result.to_dict(orient="records")


def get_news_for_ticker(ticker: str, limit: int = 10) -> list[dict]:
    """Get the most recent news headlines for a ticker from GDELT."""
    news = _cache.get("news", pd.DataFrame())
    if news.empty:
        return []

    ticker_news = (
        news[news["ticker"] == ticker.upper()]
        .sort_values("date", ascending=False)
        .head(limit)
    )

    if ticker_news.empty:
        return []

    return ticker_news[["date", "title", "url", "source"]].to_dict(orient="records")


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/")
def health_check():
    """Health check — Render pings this to keep the server alive."""
    return {
        "status"  : "ok",
        "service" : "NuroQuant API",
        "tickers" : len(_cache.get("tickers", [])),
        "models"  : list(PREDICTION_FILES.keys()),
    }


@app.get("/tickers")
def get_tickers():
    """
    Returns the list of all available tickers.
    Used by the Overview page ticker dropdown and table.
    """
    tickers = _cache.get("tickers", [])
    if not tickers:
        raise HTTPException(
            status_code=503,
            detail="No tickers available — ensure training scripts have been run"
        )
    return {"tickers": tickers, "count": len(tickers)}


@app.get("/overview")
def get_overview():
    """
    Returns all tickers with their latest signal from all 4 models.
    This is the main data source for the Overview page table.

    Response shape per ticker:
    {
        ticker: "AAPL",
        signals: {
            xgb_finance:    { signal_label, confidence, date },
            xgb_sentiment:  { signal_label, confidence, date },
            lstm_finance:   { signal_label, confidence, date },
            lstm_sentiment: { signal_label, confidence, date },
        },
        overall_signal: "BUY",       ← majority vote
        overall_confidence: 72.3,
        agreement_level: "Strong"    ← "Strong" | "Moderate" | "Mixed"
    }
    """
    tickers = _cache.get("tickers", [])
    if not tickers:
        raise HTTPException(status_code=503, detail="No prediction data loaded")

    overview = []
    for ticker in tickers:
        signals = get_latest_signals_for_ticker(ticker)
        if not signals:
            continue

        # Majority vote for overall signal
        buy_count = sum(
            1 for s in signals.values() if s["signal_label"] == "BUY"
        )
        overall_signal = "BUY" if buy_count >= 2 else "SELL"

        all_conf = [s["confidence"] for s in signals.values()]
        avg_conf = round(float(np.mean(all_conf)), 1) if all_conf else 50.0

        n = len(signals)
        if buy_count == n or buy_count == 0:
            agreement = "Strong"
        elif buy_count == n - 1 or buy_count == 1:
            agreement = "Moderate"
        else:
            agreement = "Mixed"

        overview.append({
            "ticker"             : ticker,
            "signals"            : signals,
            "overall_signal"     : overall_signal,
            "overall_confidence" : avg_conf,
            "agreement_level"    : agreement,
        })

    return {"data": overview, "count": len(overview)}


@app.get("/stock/{ticker}")
def get_stock(
    ticker : str,
    days   : int = Query(default=90, ge=10, le=365),
):
    """
    Returns OHLCV + technical indicators for one ticker.
    Used by the Detail page stock chart and indicator panel.

    Query param:
        days — number of trading days to return (default 90, max 365)
    """
    ticker = ticker.upper()
    if ticker not in _cache.get("tickers", []):
        raise HTTPException(status_code=404, detail=f"Ticker '{ticker}' not found")

    ohlcv = get_ohlcv_for_ticker(ticker, days)
    if not ohlcv:
        raise HTTPException(
            status_code=404,
            detail=f"No OHLCV data available for {ticker}"
        )

    return {
        "ticker" : ticker,
        "days"   : len(ohlcv),
        "data"   : ohlcv,
    }


@app.get("/explain/{ticker}")
def get_explanation(ticker: str):
    """
    Returns full AI Copilot explanation for one ticker.
    Includes:
        - Signals from all 4 models
        - Technical indicator analysis (RSI, MACD, Bollinger, SMA)
        - Sentiment analysis (GDELT + WSB)
        - Plain English summary
        - Technical / Sentiment / Model scores for the contribution bar

    Used by the Detail page.
    """
    ticker = ticker.upper()
    if ticker not in _cache.get("tickers", []):
        raise HTTPException(status_code=404, detail=f"Ticker '{ticker}' not found")

    result = explain(ticker)

    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])

    return result


@app.get("/compare/{ticker}")
def get_ticker_compare(ticker: str):
    """
    Returns side-by-side model predictions for one ticker.
    Lighter than /explain — just the 4 model signals + agreement.
    Used by the Compare page ticker detail panel.
    """
    ticker = ticker.upper()
    if ticker not in _cache.get("tickers", []):
        raise HTTPException(status_code=404, detail=f"Ticker '{ticker}' not found")

    return get_ticker_comparison(ticker)


@app.get("/metrics")
def get_metrics():
    """
    Returns accuracy metrics for all 4 model variants.
    Used by the Compare page accuracy table and bar chart.

    Response shape:
    {
        "XGBoost_Finance Only": {
            model, variant, accuracy, f1, precision, recall, auc_roc
        },
        "XGBoost_Finance + Sentiment": { ... },
        "LSTM+Transformer_Finance Only": { ... },
        "LSTM+Transformer_Finance + Sentiment": { ... },
    }
    """
    metrics = get_all_model_metrics()

    if "error" in metrics:
        raise HTTPException(
            status_code=503,
            detail="Model metrics not found — run train_xgboost.py and train_lstm.py first"
        )

    return metrics


@app.get("/news/{ticker}")
def get_news(
    ticker : str,
    limit  : int = Query(default=10, ge=1, le=50),
):
    """
    Returns the most recent GDELT news headlines for one ticker.
    Used by the Detail page news feed section.

    Query param:
        limit — number of headlines to return (default 10, max 50)
    """
    ticker = ticker.upper()
    news   = get_news_for_ticker(ticker, limit)

    return {
        "ticker"  : ticker,
        "count"   : len(news),
        "articles": news,
    }


@app.get("/game/question")
def get_game_question(
    difficulty : str  = Query(default="medium", regex="^(easy|medium|hard)$"),
    model_key  : str  = Query(default="xgb_sentiment"),
):
    """
    Returns a random stock prediction question for the game page.
    Picks a random ticker + date from the prediction data.

    Query params:
        difficulty — "easy" (high confidence) | "medium" | "hard" (low confidence)
        model_key  — which model's predictions to use for the game

    Response:
    {
        ticker, date, close_price,
        hint_rsi, hint_macd_direction,
        model_key, difficulty
    }
    """
    preds = _cache.get("predictions", {})
    if model_key not in preds:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model_key '{model_key}'. "
                   f"Valid options: {list(preds.keys())}"
        )

    df = preds[model_key].copy()

    # Filter by difficulty — confidence level determines difficulty
    if difficulty == "easy":
        # High confidence = easier to guess
        df = df[df["confidence"] >= 70]
    elif difficulty == "hard":
        # Confidence near 50% = hardest (model is uncertain)
        df = df[(df["confidence"] >= 45) & (df["confidence"] <= 55)]
    # medium = no filter, any confidence

    if df.empty:
        # Fallback to any row if filter too strict
        df = preds[model_key].copy()

    # Pick a random row
    row = df.sample(1).iloc[0]
    ticker = str(row["ticker"])
    date   = row["date"].strftime("%Y-%m-%d")

    # Get hints from features
    features = _cache.get("features", pd.DataFrame())
    hint_rsi  = None
    hint_macd = None
    close     = None

    if not features.empty:
        feat_row = features[
            (features["ticker"] == ticker) &
            (features["date"].dt.strftime("%Y-%m-%d") == date)
        ]
        if not feat_row.empty:
            r         = feat_row.iloc[0]
            hint_rsi  = round(float(r.get("rsi",  np.nan)), 1) if not pd.isna(r.get("rsi")) else None
            macd      = r.get("macd", np.nan)
            macd_sig  = r.get("macd_signal", np.nan)
            if not pd.isna(macd) and not pd.isna(macd_sig):
                hint_macd = "bullish" if macd > macd_sig else "bearish"
            close     = round(float(r.get("Close", np.nan)), 2) if not pd.isna(r.get("Close")) else None

    return {
        "ticker"           : ticker,
        "date"             : date,
        "close_price"      : close,
        "hint_rsi"         : hint_rsi,
        "hint_macd"        : hint_macd,
        "model_key"        : model_key,
        "difficulty"       : difficulty,
        # Don't reveal the answer — frontend sends it back to /game/answer
        "_answer_token"    : f"{ticker}_{date}_{model_key}",
    }


@app.post("/game/answer")
def submit_game_answer(answer: GameAnswer) -> GameResult:
    """
    Receives the user's BUY/SELL guess and returns the result.
    Called when the player clicks BUY or SELL in the game.

    Request body:
        ticker, date, user_signal ("BUY"/"SELL"), model_key

    Response:
        correct, actual_signal, confidence, explanation, points_earned
    """
    preds = _cache.get("predictions", {})
    model_key = answer.model_key

    if model_key not in preds:
        raise HTTPException(status_code=400, detail=f"Unknown model_key '{model_key}'")

    df = preds[model_key]
    ticker = answer.ticker.upper()

    # Find the matching prediction row
    match = df[
        (df["ticker"] == ticker) &
        (df["date"].dt.strftime("%Y-%m-%d") == answer.date)
    ]

    if match.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No prediction found for {ticker} on {answer.date}"
        )

    row           = match.iloc[0]
    actual_signal = str(row.get("signal_label", "SELL"))
    confidence    = float(row.get("confidence", 50))
    correct       = answer.user_signal.upper() == actual_signal

    # Points: base 10, bonus for hard questions (low model confidence)
    base_points    = 10 if correct else 0
    confidence_gap = abs(confidence - 50)  # 0 = hardest, 50 = easiest
    difficulty_bonus = max(0, round((50 - confidence_gap) / 10)) if correct else 0
    points_earned  = base_points + difficulty_bonus

    # Plain English explanation for the result
    if correct:
        explanation = (
            f"Correct! The model predicted {actual_signal} for {ticker} "
            f"with {confidence:.1f}% confidence."
        )
    else:
        explanation = (
            f"Not quite — the model predicted {actual_signal} for {ticker} "
            f"with {confidence:.1f}% confidence. "
            f"{'High confidence suggests a strong signal.' if confidence > 70 else 'Low confidence means this was a tough one.'}"
        )

    return GameResult(
        correct       = correct,
        actual_signal = actual_signal,
        confidence    = confidence,
        explanation   = explanation,
        points_earned = points_earned,
    )
