"""PyTorch deep learning architectures for time-series stock forecasting (LSTM, GRU, Transformer)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_sequences(
    X: np.ndarray,
    y: np.ndarray | None = None,
    seq_len: int = 20,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Build sliding windows [samples, seq_len, features] strictly causally."""
    n = len(X)
    if n < seq_len:
        raise ValueError(f"Sequence length ({seq_len}) exceeds available rows ({n}).")

    xs = [X[i - seq_len + 1 : i + 1] for i in range(seq_len - 1, n)]
    X_seq = np.asarray(xs, dtype=np.float32)

    if y is None:
        return X_seq, None
    y_seq = np.asarray(y[seq_len - 1 :], dtype=np.float32)
    return X_seq, y_seq


class LSTMRegressor(nn.Module):
    """Multi-layer LSTM regressor for multi-feature financial time series."""

    def __init__(self, input_size: int, hidden_size: int = 48, num_layers: int = 2, dropout: float = 0.15):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class GRURegressor(nn.Module):
    """Multi-layer GRU regressor for multi-feature financial time series."""

    def __init__(self, input_size: int, hidden_size: int = 48, num_layers: int = 2, dropout: float = 0.15):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class TransformerRegressor(nn.Module):
    """Compact Transformer encoder regressor for sequential market features."""

    def __init__(
        self,
        input_size: int,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.proj = nn.Linear(input_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        # Learnable positional bias avoided for length flexibility; encoder attends over window
        enc = self.encoder(h)
        return self.head(enc[:, -1, :]).squeeze(-1)


def train_torch_regressor(
    model_type: str,
    X_train_s: np.ndarray,
    y_train_ret: np.ndarray,
    X_val_s: np.ndarray,
    y_val_ret: np.ndarray,
    seq_len: int = 20,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    hidden_size: int = 48,
    seed: int = 42,
) -> tuple[nn.Module, list[float], list[float]]:
    """Train a PyTorch sequence regressor on scaled returns target with early stopping."""
    _set_seed(seed)
    device = torch.device("cpu")

    X_tr_seq, y_tr_seq = create_sequences(X_train_s, y_train_ret, seq_len=seq_len)
    # Build validation sequences using trailing context from end of training set (strictly causal)
    val_context = np.vstack([X_train_s[-(seq_len - 1) :], X_val_s]) if seq_len > 1 else X_val_s
    X_va_seq, _ = create_sequences(val_context, None, seq_len=seq_len)
    y_va_seq = np.asarray(y_val_ret, dtype=np.float32)

    input_size = X_tr_seq.shape[2]
    if model_type == "LSTM":
        model: nn.Module = LSTMRegressor(input_size=input_size, hidden_size=hidden_size)
    elif model_type == "GRU":
        model = GRURegressor(input_size=input_size, hidden_size=hidden_size)
    elif model_type == "Transformer":
        model = TransformerRegressor(input_size=input_size, d_model=max(16, (hidden_size // 4) * 4))
    else:
        raise ValueError(f"Unsupported deep learning model type: {model_type}")

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.HuberLoss(delta=0.05)

    train_ds = TensorDataset(torch.from_numpy(X_tr_seq), torch.from_numpy(y_tr_seq))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)

    X_va_t = torch.from_numpy(X_va_seq).to(device)
    y_va_t = torch.from_numpy(y_va_seq).to(device)

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val = float("inf")
    best_state = None
    patience = 6
    stale = 0

    for _ in range(epochs):
        model.train()
        running = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running += float(loss.item()) * len(bx)
        train_loss = running / max(1, len(train_ds))
        train_losses.append(train_loss)

        model.eval()
        with torch.no_grad():
            val_pred = model(X_va_t)
            val_loss = float(criterion(val_pred, y_va_t).item())
        val_losses.append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, train_losses, val_losses


def predict_torch_regressor(
    model: nn.Module,
    context_X_s: np.ndarray,
    target_X_s: np.ndarray,
    seq_len: int = 20,
) -> np.ndarray:
    """Generate causal sequence predictions for target_X_s using preceding context_X_s."""
    model.eval()
    combined = np.vstack([context_X_s[-(seq_len - 1) :], target_X_s]) if seq_len > 1 else target_X_s
    X_seq, _ = create_sequences(combined, None, seq_len=seq_len)
    with torch.no_grad():
        preds = model(torch.from_numpy(X_seq)).cpu().numpy()
    return preds.astype(float)
