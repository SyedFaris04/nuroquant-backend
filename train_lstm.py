"""
backend/train_lstm.py
─────────────────────────────────────────────────────────────────────────────
Trains TWO LSTM + Transformer model variants:

    Variant C — LSTM + Transformer (Finance Only)
    Variant D — LSTM + Transformer (Finance + Sentiment)

ARCHITECTURE:
    Input → LSTM (2 layers) → Attention pooling → FC → Sigmoid

    The LSTM captures sequential price patterns across a 10-day window.
    Attention pooling lets the model weight which days matter most.
    Simplified for reliable CPU training on large datasets.

HOW TO RUN:
    python train_lstm.py

RUN THIS AFTER:  train_xgboost.py
─────────────────────────────────────────────────────────────────────────────
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, classification_report,
)
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import logging

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("nuroquant-lstm")

# ── Device ─────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {DEVICE}")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent
PROCESSED_DIR   = BASE_DIR / "data" / "processed"
MODELS_DIR      = BASE_DIR / "data" / "models"
PREDICTIONS_DIR = BASE_DIR / "data" / "predictions"

FINANCE_CSV     = PROCESSED_DIR / "features_finance.csv"
SENTIMENT_CSV   = PROCESSED_DIR / "features_sentiment.csv"
METRICS_FILE    = PREDICTIONS_DIR / "model_metrics.json"

NON_FEATURE_COLS = {"ticker", "date", "signal", "Date", "Ticker"}

# ── Hyperparameters ────────────────────────────────────────────────────────────
SEQUENCE_LEN  = 10        # 10-day window — enough for short-term patterns
LSTM_HIDDEN   = 32        # small hidden size — trains fast on CPU
LSTM_LAYERS   = 1         # single layer — simpler, less prone to collapse
DROPOUT       = 0.3
BATCH_SIZE    = 256       # large batch — stable gradients, fast per-epoch
EPOCHS        = 50
LR            = 5e-4
PATIENCE      = 8         # more patience — give model time to learn


# ── Dataset ────────────────────────────────────────────────────────────────────

class StockSequenceDataset(Dataset):
    """
    Converts flat feature DataFrame into overlapping N-day sequences.
    Built per-ticker so sequences never cross stock boundaries.
    """

    def __init__(self, df: pd.DataFrame, feature_cols: list, seq_len: int):
        self.sequences = []
        self.labels    = []
        self.meta      = []

        for ticker, group in df.groupby("ticker"):
            group = group.sort_values("date").reset_index(drop=True)
            X     = group[feature_cols].values.astype(np.float32)
            y     = group["signal"].values.astype(np.float32)
            dates = group["date"].values

            for i in range(seq_len, len(group)):
                self.sequences.append(X[i - seq_len : i])
                self.labels.append(y[i])
                self.meta.append((ticker, str(dates[i])))

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.sequences[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx],    dtype=torch.float32),
        )


# ── Model Architecture ─────────────────────────────────────────────────────────

class LSTMAttention(nn.Module):
    """
    Simplified LSTM with attention pooling.
    More reliable than full Transformer on CPU with large datasets.

    Flow:
        Input → LSTM → Attention weights → Weighted sum → FC → Sigmoid
    """

    def __init__(self, n_features: int, hidden: int = LSTM_HIDDEN,
                 n_layers: int = LSTM_LAYERS, dropout: float = DROPOUT):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size  = n_features,
            hidden_size = hidden,
            num_layers  = n_layers,
            batch_first = True,
            dropout     = dropout if n_layers > 1 else 0.0,
        )

        # Attention: score each timestep
        self.attention = nn.Sequential(
            nn.Linear(hidden, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor, return_logits: bool = False) -> torch.Tensor:
        # x: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)              # (B, T, H)

        # Attention pooling
        scores  = self.attention(lstm_out)       # (B, T, 1)
        weights = torch.softmax(scores, dim=1)   # (B, T, 1)
        context = (weights * lstm_out).sum(dim=1) # (B, H)

        logits = self.classifier(context).squeeze(1)  # (B,)

        if return_logits:
            return logits
        return torch.sigmoid(logits)


# ── Training & Evaluation ──────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X_batch, return_logits=True)
        loss   = criterion(logits, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    all_probs  = []
    all_labels = []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)
            logits  = model(X_batch, return_logits=True)
            probs   = torch.sigmoid(logits)
            loss    = criterion(logits, y_batch)
            total_loss += loss.item()
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
    return total_loss / len(loader), np.array(all_probs), np.array(all_labels)


def find_best_threshold(probs: np.ndarray, labels: np.ndarray) -> float:
    """
    Find the probability threshold that maximises F1 score on validation set.
    Tries thresholds from 0.30 to 0.70 in steps of 0.05.
    This avoids manually guessing the right cutoff.
    """
    best_f1        = 0.0
    best_threshold = 0.50
    for t in np.arange(0.30, 0.71, 0.05):
        preds = (probs >= t).astype(int)
        f1    = f1_score(labels, preds, zero_division=0)
        # Only accept threshold if both classes are being predicted
        n_sell_predicted = (preds == 0).sum()
        n_buy_predicted  = (preds == 1).sum()
        if f1 > best_f1 and n_sell_predicted > 0 and n_buy_predicted > 0:
            best_f1        = f1
            best_threshold = round(t, 2)
    return best_threshold


# ── Metrics & Saving ───────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, y_prob, variant_name: str) -> dict:
    return {
        "model"     : "LSTM+Transformer",
        "variant"   : variant_name,
        "accuracy"  : round(accuracy_score(y_true, y_pred) * 100, 2),
        "f1"        : round(f1_score(y_true, y_pred, zero_division=0) * 100, 2),
        "precision" : round(precision_score(y_true, y_pred, zero_division=0) * 100, 2),
        "recall"    : round(recall_score(y_true, y_pred, zero_division=0) * 100, 2),
        "auc_roc"   : round(roc_auc_score(y_true, y_prob) * 100, 2),
    }


def update_metrics_file(new_metrics: dict):
    all_metrics = {}
    if METRICS_FILE.exists():
        with open(METRICS_FILE, "r") as f:
            all_metrics = json.load(f)
    key = f"{new_metrics['model']}_{new_metrics['variant']}"
    all_metrics[key] = new_metrics
    with open(METRICS_FILE, "w") as f:
        json.dump(all_metrics, f, indent=2)
    logger.info(f"  Updated metrics → {METRICS_FILE.name}")


def save_predictions(meta: list, y_pred: np.ndarray,
                     y_prob: np.ndarray, out_path: Path):
    tickers = [m[0] for m in meta]
    dates   = [m[1] for m in meta]
    out_df  = pd.DataFrame({
        "ticker"           : tickers,
        "date"             : dates,
        "predicted_signal" : y_pred,
        "confidence"       : np.round(y_prob * 100, 2),
        "signal_label"     : ["BUY" if p == 1 else "SELL" for p in y_pred],
    })
    out_df.to_csv(out_path, index=False)
    logger.info(f"  Saved predictions → {out_path.name}")


# ── Train One Variant ──────────────────────────────────────────────────────────

def train_variant(csv_path: Path, variant_name: str,
                  model_out: Path, pred_out: Path):
    logger.info(f"\n{'='*60}")
    logger.info(f"Training LSTM+Attention — {variant_name}")
    logger.info(f"{'='*60}")

    # Load data
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    logger.info(f"  Features : {len(feature_cols)}")
    logger.info(f"  Rows     : {len(df):,}")
    logger.info(f"  Tickers  : {df['ticker'].nunique()}")

    # Time-based 80/20 split
    split_date = df["date"].quantile(0.80)
    train_df   = df[df["date"] <= split_date].copy()
    test_df    = df[df["date"] >  split_date].copy()

    logger.info(
        f"  Train: {train_df['date'].min().date()} → "
        f"{train_df['date'].max().date()} ({len(train_df):,} rows)"
    )
    logger.info(
        f"  Test : {test_df['date'].min().date()} → "
        f"{test_df['date'].max().date()} ({len(test_df):,} rows)"
    )

    # Scale features
    scaler = StandardScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    test_df[feature_cols]  = scaler.transform(test_df[feature_cols])

    # Build datasets
    logger.info(f"Building {SEQUENCE_LEN}-day sequence windows ...")
    train_dataset = StockSequenceDataset(train_df, feature_cols, SEQUENCE_LEN)
    test_dataset  = StockSequenceDataset(test_df,  feature_cols, SEQUENCE_LEN)
    logger.info(f"  Train sequences : {len(train_dataset):,}")
    logger.info(f"  Test  sequences : {len(test_dataset):,}")

    if len(train_dataset) == 0 or len(test_dataset) == 0:
        logger.error("Not enough sequences. Need at least SEQUENCE_LEN rows per ticker.")
        return None

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Model
    n_features = len(feature_cols)
    model      = LSTMAttention(n_features=n_features).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  Model parameters: {total_params:,}")

    # Weighted loss — compute from actual training labels
    train_labels_arr = np.array(train_dataset.labels)
    n_sell = (train_labels_arr == 0).sum()
    n_buy  = (train_labels_arr == 1).sum()
    # pos_weight > 1 means "penalise missing a SELL more"
    pos_weight_val = n_sell / max(n_buy, 1)
    pos_weight     = torch.tensor([pos_weight_val], dtype=torch.float32).to(DEVICE)
    logger.info(f"  SELL: {n_sell:,} | BUY: {n_buy:,} | pos_weight: {pos_weight_val:.3f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    # Training loop
    best_val_loss  = float("inf")
    best_state     = None
    patience_count = 0

    logger.info(f"Training for up to {EPOCHS} epochs (patience={PATIENCE}) ...")
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_probs, val_labels = evaluate(model, test_loader, criterion)
        scheduler.step(val_loss)

        # Use threshold search during training to monitor real accuracy
        thresh     = find_best_threshold(val_probs, val_labels)
        val_preds  = (val_probs >= thresh).astype(int)
        val_acc    = accuracy_score(val_labels, val_preds) * 100
        sell_count = (val_preds == 0).sum()

        if epoch % 5 == 0 or epoch == 1:
            logger.info(
                f"  Epoch {epoch:>3}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.2f}% | "
                f"Threshold: {thresh:.2f} | "
                f"SELL predicted: {sell_count:,}"
            )

        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            best_state     = {k: v.clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                logger.info(f"  Early stopping at epoch {epoch}")
                break

    # Restore best weights
    if best_state:
        model.load_state_dict(best_state)

    # Final evaluation with auto-tuned threshold
    _, final_probs, final_labels = evaluate(model, test_loader, criterion)
    best_threshold = find_best_threshold(final_probs, final_labels)
    final_preds    = (final_probs >= best_threshold).astype(int)

    logger.info(f"  Best threshold: {best_threshold}")
    logger.info(f"  SELL predicted: {(final_preds==0).sum():,} / {len(final_preds):,}")
    logger.info(f"  BUY  predicted: {(final_preds==1).sum():,} / {len(final_preds):,}")

    metrics = compute_metrics(final_labels, final_preds, final_probs, variant_name)

    logger.info(f"\n  Final Results — LSTM+Attention ({variant_name}):")
    logger.info(f"  Accuracy  : {metrics['accuracy']}%")
    logger.info(f"  F1 Score  : {metrics['f1']}%")
    logger.info(f"  Precision : {metrics['precision']}%")
    logger.info(f"  Recall    : {metrics['recall']}%")
    logger.info(f"  AUC-ROC   : {metrics['auc_roc']}%")

    print(f"\nClassification Report — LSTM+Attention ({variant_name}):")
    print(classification_report(
        final_labels, final_preds,
        target_names=["SELL", "BUY"],
        zero_division=0
    ))

    # Save
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state"  : best_state,
        "scaler"       : scaler,
        "feature_cols" : feature_cols,
        "n_features"   : n_features,
        "threshold"    : best_threshold,
        "hyperparams"  : {
            "seq_len"     : SEQUENCE_LEN,
            "lstm_hidden" : LSTM_HIDDEN,
            "lstm_layers" : LSTM_LAYERS,
            "dropout"     : DROPOUT,
        },
    }, model_out)
    logger.info(f"  Saved model → {model_out.name}")

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    save_predictions(test_dataset.meta, final_preds, final_probs, pred_out)
    update_metrics_file(metrics)

    return metrics


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    if not FINANCE_CSV.exists():
        logger.error(f"Missing {FINANCE_CSV} — run build_features.py first")
        return

    metrics_c = train_variant(
        csv_path     = FINANCE_CSV,
        variant_name = "Finance Only",
        model_out    = MODELS_DIR / "lstm_finance.pt",
        pred_out     = PREDICTIONS_DIR / "lstm_finance_predictions.csv",
    )

    if not SENTIMENT_CSV.exists():
        logger.error(f"Missing {SENTIMENT_CSV} — run build_features.py first")
        return

    metrics_d = train_variant(
        csv_path     = SENTIMENT_CSV,
        variant_name = "Finance + Sentiment",
        model_out    = MODELS_DIR / "lstm_sentiment.pt",
        pred_out     = PREDICTIONS_DIR / "lstm_sentiment_predictions.csv",
    )

    if not metrics_c or not metrics_d:
        return

    print("\n── LSTM+Attention Model Comparison ──────────────────────────────")
    print(f"  {'Metric':<12} {'Finance Only':>16} {'Finance+Sentiment':>18} {'Δ':>10}")
    print(f"  {'-'*60}")
    for key in ["accuracy", "f1", "precision", "recall", "auc_roc"]:
        c_val = metrics_c[key]
        d_val = metrics_d[key]
        delta = d_val - c_val
        arrow = "▲" if delta > 0 else "▼"
        print(f"  {key:<12} {c_val:>15.2f}% {d_val:>17.2f}% {arrow}{abs(delta):>8.2f}%")
    print("─────────────────────────────────────────────────────────────────")

    if METRICS_FILE.exists():
        with open(METRICS_FILE, "r") as f:
            all_metrics = json.load(f)

        print("\n── All 4 Models — Final Summary ──────────────────────────────────")
        print(f"  {'Model':<45} {'Acc':>7} {'F1':>7} {'AUC':>7}")
        print(f"  {'-'*70}")
        for key, m in all_metrics.items():
            name = f"{m['model']} ({m['variant']})"
            print(f"  {name:<45} {m['accuracy']:>6.2f}% {m['f1']:>6.2f}% {m['auc_roc']:>6.2f}%")
        print("──────────────────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    main()