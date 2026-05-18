"""
backend/copilot_engine.py
─────────────────────────────────────────────────────────────────────────────
The AI Copilot Engine — generates human-readable explanations for why
each model variant produced a BUY or SELL signal for a given ticker.

This is the XAI (Explainable AI) layer of NuroQuant. Instead of showing
your lecturer a black-box prediction, this engine breaks down:

    1. What the technical indicators say        (RSI, MACD, Bollinger)
    2. What the sentiment data says             (WSB + GDELT)
    3. What the model's confidence level means
    4. How all 4 model variants compare         (do they agree or disagree?)

USED BY:
    main.py  →  GET /explain/{ticker}
    GET /compare/{ticker}

─────────────────────────────────────────────────────────────────────────────
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import logging

logger = logging.getLogger("nuroquant-copilot")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent
PROCESSED_DIR   = BASE_DIR / "data" / "processed"
PREDICTIONS_DIR = BASE_DIR / "data" / "predictions"
METRICS_FILE    = PREDICTIONS_DIR / "model_metrics.json"

# Prediction file mapping — new 4-variant files first, old files as fallback
PREDICTION_FILES = {
    "xgb_finance"    : PREDICTIONS_DIR / "xgb_finance_predictions.csv",
    "xgb_sentiment"  : PREDICTIONS_DIR / "xgb_sentiment_predictions.csv",
    "lstm_finance"   : PREDICTIONS_DIR / "lstm_finance_predictions.csv",
    "lstm_sentiment" : PREDICTIONS_DIR / "lstm_sentiment_predictions.csv",
}

# Old prediction files from the original training notebooks (fallback)
OLD_PREDICTION_FILES = {
    "xgb_finance"   : PREDICTIONS_DIR / "xgb_predictions.csv",
    "lstm_finance"  : PREDICTIONS_DIR / "lstm_predictions.csv",
}

FEATURE_FILES = {
    "finance"   : PROCESSED_DIR / "features_finance.csv",
    "sentiment" : PROCESSED_DIR / "features_sentiment.csv",
}

# ── Data Classes ───────────────────────────────────────────────────────────────

@dataclass
class IndicatorSignal:
    """Represents one technical indicator's contribution to the signal."""
    name       : str
    value      : float
    signal     : str          # "bullish" | "bearish" | "neutral"
    reason     : str          # plain English explanation
    weight     : float        # contribution weight 0–1 (for the bar chart)


@dataclass
class SentimentSignal:
    """Represents sentiment data contribution."""
    source     : str          # "WSB" | "GDELT"
    score      : float        # compound score -1 to +1
    signal     : str          # "positive" | "negative" | "neutral"
    reason     : str
    weight     : float


@dataclass
class ModelPrediction:
    """One model variant's prediction for a ticker on a date."""
    model_key       : str     # e.g. "xgb_finance"
    model_label     : str     # e.g. "XGBoost (Finance Only)"
    signal_label    : str     # "BUY" | "SELL"
    signal          : int     # 1 | 0
    confidence      : float   # 0–100
    uses_sentiment  : bool


@dataclass
class CopilotExplanation:
    """Full explanation object returned to the frontend."""
    ticker              : str
    date                : str
    overall_signal      : str           # majority vote across all 4 models
    overall_confidence  : float         # average confidence
    agreement_level     : str           # "Strong" | "Moderate" | "Mixed"
    models              : list          # list of ModelPrediction dicts
    indicator_signals   : list          # list of IndicatorSignal dicts
    sentiment_signals   : list          # list of SentimentSignal dicts
    summary             : str           # 2–3 sentence plain English summary
    technical_score     : float         # 0–100 (how bullish technicals are)
    sentiment_score     : float         # 0–100 (how bullish sentiment is)
    model_score         : float         # 0–100 (avg model confidence for BUY)


# ── Label Helpers ──────────────────────────────────────────────────────────────

MODEL_LABELS = {
    "xgb_finance"    : "XGBoost (Finance Only)",
    "xgb_sentiment"  : "XGBoost (Finance + Sentiment)",
    "lstm_finance"   : "LSTM+Transformer (Finance Only)",
    "lstm_sentiment" : "LSTM+Transformer (Finance + Sentiment)",
}

USES_SENTIMENT = {
    "xgb_finance"    : False,
    "xgb_sentiment"  : True,
    "lstm_finance"   : False,
    "lstm_sentiment" : True,
}


# ── Indicator Analysis ─────────────────────────────────────────────────────────

def analyse_rsi(rsi: float) -> IndicatorSignal:
    """
    RSI interpretation:
        < 30  → oversold  → bullish (price likely to bounce up)
        > 70  → overbought → bearish (price likely to drop)
        30–70 → neutral
    """
    if pd.isna(rsi):
        return IndicatorSignal("RSI", 0, "neutral", "RSI data not available", 0.0)

    if rsi < 30:
        signal = "bullish"
        reason = f"RSI at {rsi:.1f} — stock is oversold, historically signals a price rebound"
        weight = 0.85
    elif rsi < 45:
        signal = "bullish"
        reason = f"RSI at {rsi:.1f} — mildly oversold, slight upward pressure expected"
        weight = 0.55
    elif rsi > 70:
        signal = "bearish"
        reason = f"RSI at {rsi:.1f} — stock is overbought, historically signals a pullback"
        weight = 0.15
    elif rsi > 55:
        signal = "bearish"
        reason = f"RSI at {rsi:.1f} — approaching overbought territory, momentum slowing"
        weight = 0.40
    else:
        signal = "neutral"
        reason = f"RSI at {rsi:.1f} — within neutral zone (30–55), no strong directional signal"
        weight = 0.50

    return IndicatorSignal("RSI (14)", rsi, signal, reason, weight)


def analyse_macd(macd: float, macd_signal: float) -> IndicatorSignal:
    """
    MACD interpretation:
        MACD > Signal → bullish crossover (momentum accelerating upward)
        MACD < Signal → bearish crossover (momentum slowing)
    """
    if pd.isna(macd) or pd.isna(macd_signal):
        return IndicatorSignal("MACD", 0, "neutral", "MACD data not available", 0.0)

    diff = macd - macd_signal

    if diff > 0.5:
        signal = "bullish"
        reason = (
            f"MACD ({macd:.3f}) is above signal line ({macd_signal:.3f}) — "
            "strong bullish momentum crossover"
        )
        weight = 0.80
    elif diff > 0:
        signal = "bullish"
        reason = (
            f"MACD ({macd:.3f}) slightly above signal ({macd_signal:.3f}) — "
            "mild bullish momentum"
        )
        weight = 0.60
    elif diff < -0.5:
        signal = "bearish"
        reason = (
            f"MACD ({macd:.3f}) below signal line ({macd_signal:.3f}) — "
            "strong bearish momentum crossover"
        )
        weight = 0.20
    else:
        signal = "bearish"
        reason = (
            f"MACD ({macd:.3f}) slightly below signal ({macd_signal:.3f}) — "
            "mild bearish pressure"
        )
        weight = 0.40

    return IndicatorSignal("MACD", macd, signal, reason, weight)


def analyse_bollinger(close: float, bb_upper: float,
                      bb_mid: float, bb_lower: float) -> IndicatorSignal:
    """
    Bollinger Band interpretation:
        Price near lower band → potentially oversold, bullish
        Price near upper band → potentially overbought, bearish
        Price near middle     → neutral
    """
    if any(pd.isna(v) for v in [close, bb_upper, bb_mid, bb_lower]):
        return IndicatorSignal("Bollinger Bands", 0, "neutral", "BB data not available", 0.0)

    band_width = bb_upper - bb_lower
    if band_width == 0:
        return IndicatorSignal("Bollinger Bands", close, "neutral", "Bands too narrow to interpret", 0.5)

    # Position within bands: 0 = at lower, 1 = at upper
    position = (close - bb_lower) / band_width

    if position < 0.20:
        signal = "bullish"
        reason = (
            f"Price (${close:.2f}) is near the lower Bollinger Band (${bb_lower:.2f}) — "
            "oversold condition, mean reversion likely upward"
        )
        weight = 0.80
    elif position < 0.40:
        signal = "bullish"
        reason = (
            f"Price (${close:.2f}) in lower half of bands — "
            "below midline (${bb_mid:.2f}), mild bullish bias"
        )
        weight = 0.60
    elif position > 0.80:
        signal = "bearish"
        reason = (
            f"Price (${close:.2f}) near upper Bollinger Band (${bb_upper:.2f}) — "
            "overbought condition, potential pullback"
        )
        weight = 0.20
    elif position > 0.60:
        signal = "bearish"
        reason = (
            f"Price (${close:.2f}) in upper half of bands — "
            "above midline, mild bearish bias"
        )
        weight = 0.40
    else:
        signal = "neutral"
        reason = (
            f"Price (${close:.2f}) near Bollinger midline (${bb_mid:.2f}) — "
            "consolidating, no strong directional signal"
        )
        weight = 0.50

    return IndicatorSignal("Bollinger Bands", close, signal, reason, weight)


def analyse_sma(close: float, sma_10: float, sma_50: float) -> IndicatorSignal:
    """
    SMA cross interpretation:
        Price > SMA50 and SMA10 > SMA50 → uptrend
        Price < SMA50 → downtrend
    """
    if any(pd.isna(v) for v in [close, sma_10, sma_50]):
        return IndicatorSignal("SMA Cross", 0, "neutral", "SMA data not available", 0.0)

    if close > sma_50 and sma_10 > sma_50:
        signal = "bullish"
        reason = (
            f"Price (${close:.2f}) and SMA10 (${sma_10:.2f}) both above SMA50 (${sma_50:.2f}) — "
            "confirmed uptrend"
        )
        weight = 0.75
    elif close < sma_50 and sma_10 < sma_50:
        signal = "bearish"
        reason = (
            f"Price (${close:.2f}) and SMA10 (${sma_10:.2f}) both below SMA50 (${sma_50:.2f}) — "
            "confirmed downtrend"
        )
        weight = 0.25
    elif close > sma_50:
        signal = "bullish"
        reason = (
            f"Price (${close:.2f}) above SMA50 (${sma_50:.2f}) — "
            "long-term uptrend intact"
        )
        weight = 0.65
    else:
        signal = "bearish"
        reason = (
            f"Price (${close:.2f}) below SMA50 (${sma_50:.2f}) — "
            "price under long-term average, bearish bias"
        )
        weight = 0.35

    return IndicatorSignal("SMA (10/50)", close, signal, reason, weight)


# ── Sentiment Analysis ─────────────────────────────────────────────────────────

def analyse_gdelt_sentiment(compound: float, article_count: int) -> SentimentSignal:
    """Interpret GDELT daily compound score."""
    if pd.isna(compound):
        return SentimentSignal(
            "GDELT News", 0.0, "neutral",
            "No news articles found for this ticker on this date", 0.5
        )

    confidence_note = (
        f"Based on {article_count} news article{'s' if article_count != 1 else ''}"
    )

    if compound > 0.2:
        signal = "positive"
        reason = f"GDELT news sentiment is positive (score: {compound:+.3f}). {confidence_note} with broadly positive coverage"
        weight = min(0.5 + compound * 0.4, 0.95)
    elif compound < -0.2:
        signal = "negative"
        reason = f"GDELT news sentiment is negative (score: {compound:+.3f}). {confidence_note} with broadly negative coverage"
        weight = max(0.5 + compound * 0.4, 0.05)
    else:
        signal = "neutral"
        reason = f"GDELT news sentiment is neutral (score: {compound:+.3f}). {confidence_note} with mixed or minimal coverage"
        weight = 0.50

    return SentimentSignal("GDELT News", compound, signal, reason, weight)


def analyse_wsb_sentiment(row: pd.Series) -> Optional[SentimentSignal]:
    """
    Interpret WSB/Reddit sentiment.
    Handles multiple possible column name formats.
    Returns None if no WSB data available.
    """
    # Try to find WSB sentiment column — handle different naming conventions
    wsb_col = None
    for col in ["wsb_sentiment", "sentiment_score", "wsb_score",
                "compound", "wsb_compound", "reddit_sentiment"]:
        if col in row.index and not pd.isna(row[col]):
            wsb_col = col
            break

    if wsb_col is None:
        return None

    score = float(row[wsb_col])

    if score > 0.2:
        signal = "positive"
        reason = f"Reddit/WSB community is bullish on this stock (sentiment: {score:+.3f})"
        weight = min(0.5 + score * 0.4, 0.95)
    elif score < -0.2:
        signal = "negative"
        reason = f"Reddit/WSB community is bearish on this stock (sentiment: {score:+.3f})"
        weight = max(0.5 + score * 0.4, 0.05)
    else:
        signal = "neutral"
        reason = f"Reddit/WSB sentiment is mixed or low volume (sentiment: {score:+.3f})"
        weight = 0.50

    return SentimentSignal("Reddit/WSB", score, signal, reason, weight)


# ── Agreement Analysis ─────────────────────────────────────────────────────────

def get_agreement_level(predictions: list[ModelPrediction]) -> str:
    """
    Classify how much the 4 model variants agree.
        4/4 same → "Strong"
        3/4 same → "Moderate"
        2/4 same → "Mixed"
    """
    buy_count = sum(1 for p in predictions if p.signal == 1)
    if buy_count == 4 or buy_count == 0:
        return "Strong"
    elif buy_count == 3 or buy_count == 1:
        return "Moderate"
    else:
        return "Mixed"


def majority_signal(predictions: list[ModelPrediction]) -> tuple[str, float]:
    """Returns (majority_signal_label, average_confidence)."""
    buy_count  = sum(1 for p in predictions if p.signal == 1)
    avg_conf   = np.mean([p.confidence for p in predictions])
    signal_label = "BUY" if buy_count >= 2 else "SELL"
    return signal_label, round(avg_conf, 1)


# ── Summary Generator ──────────────────────────────────────────────────────────

def generate_summary(ticker: str, overall_signal: str, agreement: str,
                     indicator_signals: list[IndicatorSignal],
                     sentiment_signals: list[SentimentSignal],
                     models: list[ModelPrediction]) -> str:
    """Generate a 2–3 sentence plain English summary for the dashboard."""

    # Count bullish indicators
    bullish_indicators = [s for s in indicator_signals if s.signal == "bullish"]
    bearish_indicators = [s for s in indicator_signals if s.signal == "bearish"]

    # Sentiment summary
    positive_sentiment = [s for s in sentiment_signals if s.signal == "positive"]
    negative_sentiment = [s for s in sentiment_signals if s.signal == "negative"]

    # Models that agree with overall signal
    agreeing_models = [m for m in models if m.signal_label == overall_signal]

    # Build summary
    parts = []

    # Part 1 — technical
    if len(bullish_indicators) > len(bearish_indicators):
        ind_names = ", ".join(s.name for s in bullish_indicators[:2])
        parts.append(
            f"{ticker} shows bullish technical signals from {ind_names}, "
            f"suggesting upward price momentum."
        )
    elif len(bearish_indicators) > len(bullish_indicators):
        ind_names = ", ".join(s.name for s in bearish_indicators[:2])
        parts.append(
            f"{ticker} shows bearish technical signals from {ind_names}, "
            f"suggesting downward price pressure."
        )
    else:
        parts.append(
            f"{ticker} shows mixed technical signals with no clear directional bias."
        )

    # Part 2 — sentiment (only if available)
    if sentiment_signals:
        if len(positive_sentiment) > len(negative_sentiment):
            parts.append(
                f"Market sentiment from news and social media is broadly positive, "
                f"supporting the {overall_signal} signal."
            )
        elif len(negative_sentiment) > len(positive_sentiment):
            parts.append(
                f"Market sentiment from news and social media is broadly negative, "
                f"adding conviction to the {overall_signal} signal."
            )

    # Part 3 — model agreement
    if agreement == "Strong":
        parts.append(
            f"All 4 model variants agree on a {overall_signal} signal — "
            f"this is a high-confidence recommendation."
        )
    elif agreement == "Moderate":
        parts.append(
            f"{len(agreeing_models)} out of 4 model variants signal {overall_signal} — "
            f"moderate confidence, consider risk management."
        )
    else:
        parts.append(
            f"Model variants are divided — treat this signal with caution "
            f"and consider waiting for stronger confirmation."
        )

    return " ".join(parts)


# ── Main Engine Function ───────────────────────────────────────────────────────

def get_latest_features(ticker: str, use_sentiment: bool) -> Optional[pd.Series]:
    """Get the most recent feature row for a ticker from the feature CSV."""
    file_key = "sentiment" if use_sentiment else "finance"
    feature_file = FEATURE_FILES[file_key]

    if not feature_file.exists():
        logger.warning(f"Feature file not found: {feature_file}")
        return None

    try:
        df = pd.read_csv(feature_file)
        df = df[df["ticker"] == ticker].sort_values("date")
        if df.empty:
            return None
        return df.iloc[-1]  # most recent row
    except Exception as e:
        logger.error(f"Error loading features for {ticker}: {e}")
        return None


def get_latest_prediction(ticker: str, model_key: str) -> Optional[dict]:
    """
    Get the most recent prediction for a ticker.
    Tries new 4-variant files first, falls back to old prediction files.
    Handles both old column names (xgb_pred/xgb_prob, lstm_pred/lstm_prob)
    and new column names (predicted_signal/confidence).
    """
    # Try new prediction file first
    pred_file = PREDICTION_FILES.get(model_key)
    if pred_file and pred_file.exists():
        try:
            df = pd.read_csv(pred_file)
            df = df[df["ticker"] == ticker].sort_values("date")
            if not df.empty:
                return df.iloc[-1].to_dict()
        except Exception as e:
            logger.error(f"Error loading {pred_file.name}: {e}")

    # Fall back to old prediction files — normalise column names
    old_file = OLD_PREDICTION_FILES.get(model_key)
    if old_file and old_file.exists():
        try:
            df = pd.read_csv(old_file)
            df.columns = df.columns.str.strip()

            # Normalise column names to match what the rest of the code expects
            col_map = {}
            if "Ticker" in df.columns: col_map["Ticker"] = "ticker"
            if "Date"   in df.columns: col_map["Date"]   = "date"
            if "xgb_pred"  in df.columns: col_map["xgb_pred"]  = "predicted_signal"
            if "xgb_prob"  in df.columns: col_map["xgb_prob"]  = "confidence_raw"
            if "lstm_pred" in df.columns: col_map["lstm_pred"] = "predicted_signal"
            if "lstm_prob" in df.columns: col_map["lstm_prob"] = "confidence_raw"
            if "Target"    in df.columns: col_map["Target"]    = "actual_signal"
            df = df.rename(columns=col_map)

            # Convert probability (0-1) to confidence (0-100)
            if "confidence_raw" in df.columns:
                df["confidence"] = df["confidence_raw"] * 100
            if "predicted_signal" in df.columns:
                df["signal_label"] = df["predicted_signal"].map({1: "BUY", 0: "SELL"})

            df["ticker"] = df["ticker"].astype(str).str.upper()
            df = df[df["ticker"] == ticker.upper()].sort_values("date")
            if not df.empty:
                return df.iloc[-1].to_dict()
        except Exception as e:
            logger.error(f"Error loading fallback {old_file.name}: {e}")

    logger.warning(f"No prediction found for {ticker} ({model_key})")
    return None


def explain(ticker: str) -> dict:
    """
    Main entry point — generates a full CopilotExplanation for a ticker.
    Called by FastAPI GET /explain/{ticker}

    Returns a dict (JSON-serialisable) with everything the frontend needs
    to render the Detail page.
    """
    ticker = ticker.upper()
    logger.info(f"Generating copilot explanation for {ticker}")

    # ── 1. Collect predictions from all 4 models ───────────────────────────────
    model_predictions = []
    for model_key, model_label in MODEL_LABELS.items():
        pred = get_latest_prediction(ticker, model_key)
        if pred:
            model_predictions.append(ModelPrediction(
                model_key      = model_key,
                model_label    = model_label,
                signal_label   = str(pred.get("signal_label", "SELL")),
                signal         = int(pred.get("predicted_signal", 0)),
                confidence     = float(pred.get("confidence", 50.0)),
                uses_sentiment = USES_SENTIMENT[model_key],
            ))

    if not model_predictions:
        return {
            "error"  : f"No predictions found for ticker '{ticker}'. "
                       "Ensure all training scripts have been run.",
            "ticker" : ticker,
        }

    # ── 2. Get latest features for indicator analysis ──────────────────────────
    # Use finance features for indicator analysis (same regardless of variant)
    latest_row = get_latest_features(ticker, use_sentiment=True)
    latest_finance_row = get_latest_features(ticker, use_sentiment=False)
    row = latest_row if latest_row is not None else latest_finance_row

    # ── 3. Analyse technical indicators ───────────────────────────────────────
    indicator_signals = []
    if row is not None:
        close    = row.get("Close",      np.nan)
        rsi      = row.get("rsi",        np.nan)
        macd     = row.get("macd",       np.nan)
        macd_sig = row.get("macd_signal", np.nan)
        bb_upper = row.get("bb_upper",   np.nan)
        bb_mid   = row.get("bb_mid",     np.nan)
        bb_lower = row.get("bb_lower",   np.nan)
        sma_10   = row.get("sma_10",     np.nan)
        sma_50   = row.get("sma_50",     np.nan)

        indicator_signals = [
            analyse_rsi(rsi),
            analyse_macd(macd, macd_sig),
            analyse_bollinger(close, bb_upper, bb_mid, bb_lower),
            analyse_sma(close, sma_10, sma_50),
        ]
    else:
        logger.warning(f"No feature row found for {ticker} — skipping indicator analysis")

    # ── 4. Analyse sentiment ───────────────────────────────────────────────────
    sentiment_signals = []
    if latest_row is not None:
        gdelt_compound = latest_row.get("gdelt_compound", np.nan)
        gdelt_count    = int(latest_row.get("gdelt_article_count", 0))
        sentiment_signals.append(analyse_gdelt_sentiment(gdelt_compound, gdelt_count))

        wsb_signal = analyse_wsb_sentiment(latest_row)
        if wsb_signal:
            sentiment_signals.append(wsb_signal)

    # ── 5. Compute scores ──────────────────────────────────────────────────────
    if indicator_signals:
        avg_ind_weight   = np.mean([s.weight for s in indicator_signals])
        technical_score  = round(avg_ind_weight * 100, 1)
    else:
        technical_score  = 50.0

    if sentiment_signals:
        avg_sent_weight  = np.mean([s.weight for s in sentiment_signals])
        sentiment_score  = round(avg_sent_weight * 100, 1)
    else:
        sentiment_score  = 50.0

    buy_confidences = [p.confidence for p in model_predictions if p.signal == 1]
    sell_confidences = [100 - p.confidence for p in model_predictions if p.signal == 0]
    all_buy_scores   = buy_confidences + [100 - c for c in sell_confidences]
    model_score      = round(np.mean(all_buy_scores), 1) if all_buy_scores else 50.0

    # ── 6. Overall signal & agreement ─────────────────────────────────────────
    overall_signal, overall_confidence = majority_signal(model_predictions)
    agreement_level = get_agreement_level(model_predictions)

    # ── 7. Generate plain English summary ─────────────────────────────────────
    summary = generate_summary(
        ticker, overall_signal, agreement_level,
        indicator_signals, sentiment_signals, model_predictions
    )

    # ── 8. Get date from latest prediction ────────────────────────────────────
    latest_date = "N/A"
    if model_predictions:
        pred_row = get_latest_prediction(ticker, model_predictions[0].model_key)
        if pred_row:
            latest_date = str(pred_row.get("date", "N/A"))

    # ── 9. Serialise and return ────────────────────────────────────────────────
    return {
        "ticker"             : ticker,
        "date"               : latest_date,
        "overall_signal"     : overall_signal,
        "overall_confidence" : overall_confidence,
        "agreement_level"    : agreement_level,
        "summary"            : summary,
        "technical_score"    : technical_score,
        "sentiment_score"    : sentiment_score,
        "model_score"        : model_score,
        "models"             : [
            {
                "model_key"      : p.model_key,
                "model_label"    : p.model_label,
                "signal_label"   : p.signal_label,
                "signal"         : p.signal,
                "confidence"     : p.confidence,
                "uses_sentiment" : p.uses_sentiment,
            }
            for p in model_predictions
        ],
        "indicator_signals"  : [
            {
                "name"   : s.name,
                "value"  : round(float(s.value), 4) if not pd.isna(s.value) else None,
                "signal" : s.signal,
                "reason" : s.reason,
                "weight" : round(s.weight, 3),
            }
            for s in indicator_signals
        ],
        "sentiment_signals"  : [
            {
                "source" : s.source,
                "score"  : round(float(s.score), 4),
                "signal" : s.signal,
                "reason" : s.reason,
                "weight" : round(s.weight, 3),
            }
            for s in sentiment_signals
        ],
    }


def get_all_model_metrics() -> dict:
    """
    Load model_metrics.json and return all 4 model performance metrics.
    Called by FastAPI GET /metrics
    """
    if not METRICS_FILE.exists():
        return {"error": "model_metrics.json not found — run training scripts first"}

    with open(METRICS_FILE, "r") as f:
        return json.load(f)


def get_ticker_comparison(ticker: str) -> dict:
    """
    Returns side-by-side predictions from all 4 models for one ticker.
    Called by FastAPI GET /compare/{ticker}
    Used by the Compare page in the dashboard.
    """
    ticker = ticker.upper()
    result = {
        "ticker"  : ticker,
        "models"  : [],
    }

    for model_key, model_label in MODEL_LABELS.items():
        pred = get_latest_prediction(ticker, model_key)
        if pred:
            result["models"].append({
                "model_key"     : model_key,
                "model_label"   : model_label,
                "signal_label"  : pred.get("signal_label", "N/A"),
                "confidence"    : pred.get("confidence", 0),
                "uses_sentiment": USES_SENTIMENT[model_key],
                "date"          : pred.get("date", "N/A"),
            })

    # Add agreement info
    if result["models"]:
        preds_obj = [
            ModelPrediction(
                model_key      = m["model_key"],
                model_label    = m["model_label"],
                signal_label   = m["signal_label"],
                signal         = 1 if m["signal_label"] == "BUY" else 0,
                confidence     = m["confidence"],
                uses_sentiment = m["uses_sentiment"],
            )
            for m in result["models"]
        ]
        result["overall_signal"], result["overall_confidence"] = majority_signal(preds_obj)
        result["agreement_level"] = get_agreement_level(preds_obj)

    return result
