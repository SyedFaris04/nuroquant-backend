"""
backend/train_xgboost.py
─────────────────────────────────────────────────────────────────────────────
Trains TWO XGBoost model variants and evaluates both:

    Variant A — XGBoost (Finance Only)
        Input : features_finance.csv
        Output: data/predictions/xgb_finance_predictions.csv
                data/models/xgb_finance.pkl

    Variant B — XGBoost (Finance + Sentiment)
        Input : features_sentiment.csv
        Output: data/predictions/xgb_sentiment_predictions.csv
                data/models/xgb_sentiment.pkl

Both variants share the same model architecture and hyperparameters
so the comparison is fair — the ONLY difference is the input features.

METRICS SAVED:
    data/predictions/model_metrics.json
    (appended — does not overwrite LSTM metrics if already present)

HOW TO RUN:
    pip install xgboost scikit-learn pandas numpy
    python train_xgboost.py

RUN THIS AFTER:  build_features.py
RUN THIS BEFORE: train_lstm.py  (so both write into the same metrics file)
─────────────────────────────────────────────────────────────────────────────
"""

import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, classification_report,
)
import xgboost as xgb
import logging

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("nuroquant-xgb")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent
PROCESSED_DIR   = BASE_DIR / "data" / "processed"
MODELS_DIR      = BASE_DIR / "data" / "models"
PREDICTIONS_DIR = BASE_DIR / "data" / "predictions"

FINANCE_CSV     = PROCESSED_DIR / "features_finance.csv"
SENTIMENT_CSV   = PROCESSED_DIR / "features_sentiment.csv"
METRICS_FILE    = PREDICTIONS_DIR / "model_metrics.json"

# Columns that are NOT features — always exclude these
NON_FEATURE_COLS = {"ticker", "date", "signal", "Date", "Ticker"}

# ── XGBoost Hyperparameters ────────────────────────────────────────────────────
# Same for both variants — fair comparison
XGB_PARAMS = {
    "n_estimators"      : 300,
    "max_depth"         : 5,
    "learning_rate"     : 0.05,
    "subsample"         : 0.8,
    "colsample_bytree"  : 0.8,
    "min_child_weight"  : 3,
    "gamma"             : 0.1,
    "reg_alpha"         : 0.1,      # L1 regularisation
    "reg_lambda"        : 1.0,      # L2 regularisation
    "use_label_encoder" : False,
    "eval_metric"       : "logloss",
    "random_state"      : 42,
    "n_jobs"            : -1,
}

# ── Utility Functions ──────────────────────────────────────────────────────────

def load_and_split(csv_path: Path):
    """
    Load a feature CSV and split into train/test using time-based split.
    We use the last 20% of dates as the test set — no data leakage.

    Returns:
        X_train, X_test, y_train, y_test, feature_cols, full_df
    """
    logger.info(f"Loading {csv_path.name} ...")
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    # Identify feature columns
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    logger.info(f"  Features: {len(feature_cols)} columns")
    logger.info(f"  Rows    : {len(df):,}")
    logger.info(f"  Tickers : {df['ticker'].nunique()}")

    # Time-based train/test split (80/20)
    split_date = df["date"].quantile(0.80)
    train_df = df[df["date"] <= split_date]
    test_df  = df[df["date"] >  split_date]

    logger.info(
        f"  Train: {train_df['date'].min().date()} → {train_df['date'].max().date()} "
        f"({len(train_df):,} rows)"
    )
    logger.info(
        f"  Test : {test_df['date'].min().date()} → {test_df['date'].max().date()} "
        f"({len(test_df):,} rows)"
    )

    X_train = train_df[feature_cols].values
    X_test  = test_df[feature_cols].values
    y_train = train_df["signal"].values
    y_test  = test_df["signal"].values

    return X_train, X_test, y_train, y_test, feature_cols, df, test_df


def compute_metrics(y_true, y_pred, y_prob, variant_name: str) -> dict:
    """Compute all evaluation metrics for one model variant."""
    metrics = {
        "model"     : "XGBoost",
        "variant"   : variant_name,
        "accuracy"  : round(accuracy_score(y_true, y_pred) * 100, 2),
        "f1"        : round(f1_score(y_true, y_pred, zero_division=0) * 100, 2),
        "precision" : round(precision_score(y_true, y_pred, zero_division=0) * 100, 2),
        "recall"    : round(recall_score(y_true, y_pred, zero_division=0) * 100, 2),
        "auc_roc"   : round(roc_auc_score(y_true, y_prob) * 100, 2),
    }
    return metrics


def save_predictions(df_test: pd.DataFrame, y_pred: np.ndarray,
                     y_prob: np.ndarray, out_path: Path):
    """
    Save per-row predictions alongside ticker and date.
    Columns: ticker | date | actual_signal | predicted_signal | confidence
    """
    out_df = df_test[["ticker", "date", "signal"]].copy()
    out_df = out_df.rename(columns={"signal": "actual_signal"})
    out_df["predicted_signal"] = y_pred
    out_df["confidence"]       = np.round(y_prob * 100, 2)
    out_df["signal_label"]     = out_df["predicted_signal"].map({1: "BUY", 0: "SELL"})
    out_df["date"]             = out_df["date"].dt.strftime("%Y-%m-%d")

    out_df.to_csv(out_path, index=False)
    logger.info(f"  Saved predictions → {out_path.name}")


def update_metrics_file(new_metrics: dict):
    """
    Load existing metrics JSON (if any), update/insert the new variant,
    then save back. This way XGBoost and LSTM both write to the same file.
    """
    all_metrics = {}
    if METRICS_FILE.exists():
        with open(METRICS_FILE, "r") as f:
            all_metrics = json.load(f)

    # Key = "XGBoost_Finance Only" etc.
    key = f"{new_metrics['model']}_{new_metrics['variant']}"
    all_metrics[key] = new_metrics

    with open(METRICS_FILE, "w") as f:
        json.dump(all_metrics, f, indent=2)

    logger.info(f"  Updated metrics → {METRICS_FILE.name}")


def get_feature_importance(model, feature_cols: list, top_n: int = 15) -> pd.DataFrame:
    """Return top-N feature importances as a DataFrame."""
    importance = model.feature_importances_
    fi_df = pd.DataFrame({
        "feature"    : feature_cols,
        "importance" : importance,
    }).sort_values("importance", ascending=False).head(top_n)
    return fi_df


# ── Train One Variant ──────────────────────────────────────────────────────────

def train_variant(csv_path: Path, variant_name: str,
                  model_out: Path, pred_out: Path):
    """
    Full train → evaluate → save pipeline for one XGBoost variant.
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Training XGBoost — {variant_name}")
    logger.info(f"{'='*60}")

    # Load data
    X_train, X_test, y_train, y_test, feature_cols, full_df, test_df = \
        load_and_split(csv_path)

    # Scale features — XGBoost doesn't strictly need scaling but it helps
    # when feature magnitudes differ a lot (e.g. Volume vs RSI)
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # Train
    logger.info("Training model ...")
    model = xgb.XGBClassifier(**XGB_PARAMS)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    # Predict
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]  # probability of BUY

    # Metrics
    metrics = compute_metrics(y_test, y_pred, y_prob, variant_name)

    logger.info(f"  Accuracy  : {metrics['accuracy']}%")
    logger.info(f"  F1 Score  : {metrics['f1']}%")
    logger.info(f"  Precision : {metrics['precision']}%")
    logger.info(f"  Recall    : {metrics['recall']}%")
    logger.info(f"  AUC-ROC   : {metrics['auc_roc']}%")

    print(f"\nClassification Report — XGBoost ({variant_name}):")
    print(classification_report(y_test, y_pred, target_names=["SELL", "BUY"]))

    # Feature importance
    fi_df = get_feature_importance(model, feature_cols)
    logger.info(f"\nTop 10 features ({variant_name}):")
    for _, row in fi_df.head(10).iterrows():
        bar = "█" * int(row["importance"] * 200)
        logger.info(f"  {row['feature']:30s} {bar} {row['importance']:.4f}")

    # Save model + scaler together as a dict
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(model_out, "wb") as f:
        pickle.dump({"model": model, "scaler": scaler, "features": feature_cols}, f)
    logger.info(f"  Saved model → {model_out.name}")

    # Save predictions
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    save_predictions(test_df, y_pred, y_prob, pred_out)

    # Update shared metrics file
    update_metrics_file(metrics)

    return metrics


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Variant A: Finance Only ────────────────────────────────────────────────
    if not FINANCE_CSV.exists():
        logger.error(f"Missing {FINANCE_CSV} — run build_features.py first")
        return

    metrics_a = train_variant(
        csv_path     = FINANCE_CSV,
        variant_name = "Finance Only",
        model_out    = MODELS_DIR / "xgb_finance.pkl",
        pred_out     = PREDICTIONS_DIR / "xgb_finance_predictions.csv",
    )

    # ── Variant B: Finance + Sentiment ────────────────────────────────────────
    if not SENTIMENT_CSV.exists():
        logger.error(f"Missing {SENTIMENT_CSV} — run build_features.py first")
        return

    metrics_b = train_variant(
        csv_path     = SENTIMENT_CSV,
        variant_name = "Finance + Sentiment",
        model_out    = MODELS_DIR / "xgb_sentiment.pkl",
        pred_out     = PREDICTIONS_DIR / "xgb_sentiment_predictions.csv",
    )

    # ── Final comparison ───────────────────────────────────────────────────────
    print("\n── XGBoost Model Comparison ──────────────────────────────────────")
    print(f"  {'Metric':<12} {'Finance Only':>16} {'Finance+Sentiment':>18} {'Δ Improvement':>15}")
    print(f"  {'-'*65}")
    for key in ["accuracy", "f1", "precision", "recall", "auc_roc"]:
        a_val = metrics_a[key]
        b_val = metrics_b[key]
        delta = b_val - a_val
        arrow = "▲" if delta > 0 else "▼"
        print(f"  {key:<12} {a_val:>15.2f}% {b_val:>17.2f}% {arrow}{abs(delta):>13.2f}%")
    print("──────────────────────────────────────────────────────────────────\n")
    print(f"All outputs saved to:")
    print(f"  {PREDICTIONS_DIR}/xgb_finance_predictions.csv")
    print(f"  {PREDICTIONS_DIR}/xgb_sentiment_predictions.csv")
    print(f"  {PREDICTIONS_DIR}/model_metrics.json")
    print(f"  {MODELS_DIR}/xgb_finance.pkl")
    print(f"  {MODELS_DIR}/xgb_sentiment.pkl\n")


if __name__ == "__main__":
    main()
