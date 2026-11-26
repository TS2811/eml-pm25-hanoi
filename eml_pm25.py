"""
EML (Exp-Minus-Log) Symbolic Regression for PM2.5 Prediction
Based on: "All elementary functions from a single operator" (Odrzywolek, 2026)

eml(x, y) = exp(x) - ln(y)

EML tree: every node is identical — only the structure changes.
Grammar: S -> 1 | x_i | eml(S, S)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. LOAD & PREPROCESS DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("EML PM2.5 PREDICTION MODEL")
print("=" * 60)

dfs = []
for y in [2022, 2023, 2024, 2025]:
    df = pd.read_csv(f"C:/Users/thana/OneDrive/Desktop/New folder/EML/{y}.csv")
    dfs.append(df)

df = pd.concat(dfs, ignore_index=True)
df["Local Time"] = pd.to_datetime(df["Local Time"])
df = df.sort_values("Local Time").reset_index(drop=True)

# Drop duplicates & missing PM25
df = df.dropna(subset=["PM25"])
df = df.drop_duplicates(subset=["Local Time"])

print(f"\n✓ Loaded {len(df):,} rows  ({df['Local Time'].min().date()} → {df['Local Time'].max().date()})")

# ─── Time features ───
df["hour"]  = df["Local Time"].dt.hour
df["month"] = df["Local Time"].dt.month
df["dow"]   = df["Local Time"].dt.dayofweek
df["hour_sin"]  = np.sin(2 * np.pi * df["hour"]  / 24)
df["hour_cos"]  = np.cos(2 * np.pi * df["hour"]  / 24)
df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
df["dow_sin"]   = np.sin(2 * np.pi * df["dow"]   / 7)
df["dow_cos"]   = np.cos(2 * np.pi * df["dow"]   / 7)

# ─── Lag features (PM25) ───
for lag in [1, 2, 3, 6, 12, 24]:
    df[f"pm25_lag{lag}"] = df["PM25"].shift(lag)

# ─── Rolling stats ───
df["pm25_roll6_mean"]  = df["PM25"].shift(1).rolling(6).mean()
df["pm25_roll24_mean"] = df["PM25"].shift(1).rolling(24).mean()
df["pm25_roll6_std"]   = df["PM25"].shift(1).rolling(6).std()

FEATURES = [
    "Temperature", "Relative Humidity", "Wind Speed", "Pressure",
    "CO", "NO2", "O3", "SO2", "PM10", "Clouds", "Precipitation",
    "hour_sin", "hour_cos", "month_sin", "month_cos", "dow_sin", "dow_cos",
    "pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_lag6", "pm25_lag12", "pm25_lag24",
    "pm25_roll6_mean", "pm25_roll24_mean", "pm25_roll6_std",
]
TARGET = "PM25"

# Fill small gaps in pollution columns via interpolation, then drop only feature NaN
for col in ["CO","NO2","O3","SO2"]:
    df[col] = df[col].interpolate(method="linear", limit=5)

df = df.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)
print(f"✓ Features: {len(FEATURES)}  |  Samples after lag/dropna: {len(df):,}")

# ─── Train/Val/Test split (chronological) ───
n = len(df)
n_train = int(n * 0.70)
n_val   = int(n * 0.15)

df_train = df.iloc[:n_train]
df_val   = df.iloc[n_train : n_train + n_val]
df_test  = df.iloc[n_train + n_val :]

# ─── Scale ───
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train = scaler_X.fit_transform(df_train[FEATURES].values).astype(np.float32)
y_train = scaler_y.fit_transform(df_train[[TARGET]].values).astype(np.float32).ravel()

X_val = scaler_X.transform(df_val[FEATURES].values).astype(np.float32)
y_val = scaler_y.transform(df_val[[TARGET]].values).astype(np.float32).ravel()

X_test = scaler_X.transform(df_test[FEATURES].values).astype(np.float32)
y_test = scaler_y.transform(df_test[[TARGET]].values).astype(np.float32).ravel()

print(f"✓ Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")


# ─────────────────────────────────────────────
# 2. EML TREE MODEL
# ─────────────────────────────────────────────

class EMLNode(nn.Module):
    """
    Single EML node: eml(a, b) = exp(a) - ln(b)
    Each input is a soft mixture of:
      - constant 1
      - any input feature x_i
      - child EML output (if not a leaf)
    """
    def __init__(self, n_features: int, has_child: bool = True):
        super().__init__()
        self.n_features = n_features
        self.has_child = has_child
        # logits for left input: [1, x0, x1, ..., x_{n-1}, child_left?]
        n_choices = 1 + n_features + (1 if has_child else 0)
        self.logits_left  = nn.Parameter(torch.zeros(n_choices))
        self.logits_right = nn.Parameter(torch.zeros(n_choices))

    def mix(self, logits, x, child_val):
        """Soft-mix: weighted sum over choices via softmax."""
        w = F.softmax(logits, dim=0)
        # constant 1
        parts = [w[0] * torch.ones(x.shape[0], device=x.device)]
        # each feature
        for i in range(self.n_features):
            parts.append(w[1 + i] * x[:, i])
        # child output
        if self.has_child and child_val is not None:
            parts.append(w[-1] * child_val)
        return sum(parts)

    def forward(self, x, child_left=None, child_right=None):
        a = self.mix(self.logits_left,  x, child_left)
        b = self.mix(self.logits_right, x, child_right)
        # eml(a, b) = exp(a) - ln(b)
        # clamp for numerical stability
        a_c = torch.clamp(a, -15, 15)
        b_c = torch.clamp(b, 1e-6, 1e6)
        return torch.exp(a_c) - torch.log(b_c)


class EMLTree(nn.Module):
    """
    Full binary EML tree of depth d.
    Depth 1: 1 node (leaf-level)
    Depth 2: 3 nodes
    Depth 3: 7 nodes
    ...
    All internal nodes use EML; leaves are linear combinations of inputs.
    Final output: linear readout from root + residual from simple linear model.
    """
    def __init__(self, n_features: int, depth: int = 3):
        super().__init__()
        self.depth = depth
        self.n_features = n_features

        # Build nodes level by level (root = level 0)
        self.nodes = nn.ModuleList()
        for level in range(depth):
            n_nodes_at_level = 2 ** level
            is_leaf = (level == depth - 1)
            for _ in range(n_nodes_at_level):
                self.nodes.append(EMLNode(n_features, has_child=not is_leaf))

        # Linear readout from root EML output
        self.output_scale = nn.Parameter(torch.tensor(1.0))
        self.output_bias  = nn.Parameter(torch.tensor(0.0))

        # Residual: simple linear over features (baseline)
        self.linear = nn.Linear(n_features, 1)

        # Blend: how much EML tree vs linear baseline
        self.blend = nn.Parameter(torch.tensor(0.5))

    def _run_subtree(self, x, node_idx: int, level: int):
        """Recursively evaluate subtree rooted at node_idx."""
        node = self.nodes[node_idx]
        if level == self.depth - 1:
            # Leaf: no children
            return node(x, None, None)
        # Children indices (complete binary tree layout)
        left_idx  = 2 * node_idx + 1  # won't work for sequential, use level-based
        # Use level-based indexing
        left_child_idx  = sum(2**l for l in range(level + 1)) + 2 * (node_idx - sum(2**l for l in range(level)))
        right_child_idx = left_child_idx + 1
        child_left  = self._run_subtree(x, left_child_idx,  level + 1)
        child_right = self._run_subtree(x, right_child_idx, level + 1)
        return node(x, child_left, child_right)

    def forward(self, x):
        # EML tree output
        eml_out = self._run_subtree(x, 0, 0)
        eml_out = torch.clamp(eml_out, -50, 50)
        eml_pred = self.output_scale * eml_out + self.output_bias

        # Linear baseline
        lin_pred = self.linear(x).squeeze(-1)

        # Blend
        alpha = torch.sigmoid(self.blend)
        return alpha * eml_pred + (1 - alpha) * lin_pred


# ─────────────────────────────────────────────
# 3. TRAINING
# ─────────────────────────────────────────────

DEVICE = torch.device("cpu")
DEPTH  = 3        # depth-3 EML tree (7 nodes)
EPOCHS = 200
LR     = 1e-3
BATCH  = 512

model = EMLTree(n_features=len(FEATURES), depth=DEPTH).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

X_tr = torch.tensor(X_train, device=DEVICE)
y_tr = torch.tensor(y_train, device=DEVICE)
X_v  = torch.tensor(X_val,   device=DEVICE)
y_v  = torch.tensor(y_val,   device=DEVICE)

dataset  = torch.utils.data.TensorDataset(X_tr, y_tr)
loader   = torch.utils.data.DataLoader(dataset, batch_size=BATCH, shuffle=True)

print(f"\n{'─'*60}")
print(f"Training EML Tree  (depth={DEPTH}, features={len(FEATURES)}, epochs={EPOCHS})")
print(f"{'─'*60}")

best_val_loss = float("inf")
best_state    = None
train_losses, val_losses = [], []

for epoch in range(1, EPOCHS + 1):
    model.train()
    batch_losses = []
    for xb, yb in loader:
        optimizer.zero_grad()
        pred = model(xb)
        loss = F.mse_loss(pred, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        batch_losses.append(loss.item())

    train_loss = np.mean(batch_losses)

    model.eval()
    with torch.no_grad():
        val_pred = model(X_v)
        val_loss = F.mse_loss(val_pred, y_v).item()

    scheduler.step(val_loss)
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if epoch % 20 == 0 or epoch == 1:
        print(f"  Epoch {epoch:3d}/{EPOCHS}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"blend={torch.sigmoid(model.blend).item():.2f}")

model.load_state_dict(best_state)
print(f"\n✓ Best val_loss = {best_val_loss:.4f}")


# ─────────────────────────────────────────────
# 4. EVALUATE
# ─────────────────────────────────────────────

model.eval()
X_te = torch.tensor(X_test, device=DEVICE)

with torch.no_grad():
    y_pred_scaled = model(X_te).numpy()

y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
y_true = scaler_y.inverse_transform(y_test.reshape(-1, 1)).ravel()

rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mae  = mean_absolute_error(y_true, y_pred)
r2   = r2_score(y_true, y_pred)

print(f"\n{'─'*60}")
print(f"TEST SET RESULTS")
print(f"{'─'*60}")
print(f"  RMSE : {rmse:.2f} μg/m³")
print(f"  MAE  : {mae:.2f}  μg/m³")
print(f"  R²   : {r2:.4f}")
print(f"  Mean PM2.5 (true): {y_true.mean():.2f}  predicted: {y_pred.mean():.2f}")

# ─── Baseline: Linear regression ───
from sklearn.linear_model import Ridge
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
y_base = scaler_y.inverse_transform(ridge.predict(X_test).reshape(-1,1)).ravel()
rmse_b = np.sqrt(mean_squared_error(y_true, y_base))
r2_b   = r2_score(y_true, y_base)
print(f"\n  Baseline (Ridge):  RMSE={rmse_b:.2f}  R²={r2_b:.4f}")
print(f"  EML improvement:   ΔRMSE={rmse_b-rmse:.2f}  ΔR²={r2-r2_b:.4f}")


# ─────────────────────────────────────────────
# 5. PLOTS
# ─────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("EML PM2.5 Prediction Model", fontsize=14, fontweight="bold")

# (a) Loss curves
ax = axes[0, 0]
ax.plot(train_losses, label="Train loss", alpha=0.8)
ax.plot(val_losses,   label="Val loss",   alpha=0.8)
ax.set_xlabel("Epoch"); ax.set_ylabel("MSE loss (scaled)")
ax.set_title("(a) Training Curves"); ax.legend(); ax.grid(alpha=0.3)

# (b) Scatter: predicted vs actual
ax = axes[0, 1]
lim = max(y_true.max(), y_pred.max()) * 1.05
ax.scatter(y_true, y_pred, s=4, alpha=0.2, color="steelblue")
ax.plot([0, lim], [0, lim], "r--", lw=1.5, label="Perfect")
ax.set_xlabel("Actual PM2.5 (μg/m³)"); ax.set_ylabel("Predicted PM2.5 (μg/m³)")
ax.set_title(f"(b) Predicted vs Actual  R²={r2:.3f}"); ax.legend(); ax.grid(alpha=0.3)

# (c) Time series (last 500 points)
ax = axes[1, 0]
n_show = 500
t = df_test["Local Time"].values[-n_show:]
ax.plot(t, y_true[-n_show:],  label="Actual",    lw=1.0, color="black", alpha=0.8)
ax.plot(t, y_pred[-n_show:],  label="EML pred",  lw=1.0, color="steelblue", alpha=0.8)
ax.set_xlabel("Date"); ax.set_ylabel("PM2.5 (μg/m³)")
ax.set_title("(c) Time Series (last 500h)"); ax.legend(); ax.grid(alpha=0.3)
plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)

# (d) Residual distribution
ax = axes[1, 1]
residuals = y_pred - y_true
ax.hist(residuals, bins=60, color="steelblue", edgecolor="white", alpha=0.8)
ax.axvline(0, color="red", lw=1.5, linestyle="--")
ax.set_xlabel("Residual (μg/m³)"); ax.set_ylabel("Count")
ax.set_title(f"(d) Residuals  mean={residuals.mean():.2f}  std={residuals.std():.2f}")
ax.grid(alpha=0.3)

plt.tight_layout()
out_path = "C:/Users/thana/OneDrive/Desktop/New folder/EML/eml_pm25_results.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\n✓ Plot saved → {out_path}")

# ─── Show EML blend ratio ───
alpha = torch.sigmoid(model.blend).item()
print(f"\n✓ Final EML blend: {alpha:.2f} (1.0=pure EML, 0.0=pure linear)")
print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
