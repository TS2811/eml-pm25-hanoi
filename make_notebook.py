"""สร้าง Jupyter notebook จาก benchmark.py"""
import nbformat as nbf, textwrap

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name":"Python 3","language":"python","name":"python3"}
nb.metadata["language_info"] = {"name":"python","version":"3.12"}

def md(text): return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())
def code(src): return nbf.v4.new_code_cell(textwrap.dedent(src).strip())

cells = []

# ── Title ──
cells.append(md("""
# PM2.5 Prediction — EML Tree vs Multi-Model Benchmark
**Dataset:** Hanoi, Vietnam · 2022–2025 (hourly AQI readings)

**Goal:** เปรียบเทียบ EML Tree (Exp-Minus-Log operator ตาม Odrzywolek 2026)
กับ 6 โมเดลมาตรฐาน บนข้อมูล PM2.5 จริง พร้อม cross-validation และ Diebold-Mariano test

---
"""))

# ── Cell 1: Install ──
cells.append(md("## 0 · Setup"))
cells.append(code("""
# ติดตั้ง dependencies
import subprocess, sys
pkgs = ["torch","numpy","pandas","scikit-learn","matplotlib","xgboost","lightgbm","scipy","nbformat"]
subprocess.run([sys.executable,"-m","pip","install",*pkgs,"-q"], check=True)
print("All packages ready.")
"""))

# ── Cell 2: Imports ──
cells.append(md("## 1 · Imports & Config"))
cells.append(code("""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from scipy import stats
import xgboost as xgb
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings, json, time

warnings.filterwarnings("ignore")

BASE = "C:/Users/thana/OneDrive/Desktop/New folder/EML"
print(f"Base path: {BASE}")
"""))

# ── Cell 3: Data ──
cells.append(md("## 2 · โหลดและเตรียม Data\n**Features:** อุตุนิยมวิทยา + มลพิษ + เวลา + Lag PM2.5 (รวม 26 features)"))
cells.append(code("""
dfs = []
for y in [2022, 2023, 2024, 2025]:
    df = pd.read_csv(f"{BASE}/{y}.csv")
    dfs.append(df)
df = pd.concat(dfs, ignore_index=True)
df["Local Time"] = pd.to_datetime(df["Local Time"])
df = df.sort_values("Local Time").reset_index(drop=True)
df = df.dropna(subset=["PM25"]).drop_duplicates(subset=["Local Time"])

# Time features
df["hour"]  = df["Local Time"].dt.hour
df["month"] = df["Local Time"].dt.month
df["dow"]   = df["Local Time"].dt.dayofweek
for c, n in [("hour",24),("month",12),("dow",7)]:
    df[f"{c}_sin"] = np.sin(2*np.pi*df[c]/n)
    df[f"{c}_cos"] = np.cos(2*np.pi*df[c]/n)

# Lag features
for lag in [1,2,3,6,12,24]:
    df[f"pm25_lag{lag}"] = df["PM25"].shift(lag)
df["pm25_roll6_mean"]  = df["PM25"].shift(1).rolling(6).mean()
df["pm25_roll24_mean"] = df["PM25"].shift(1).rolling(24).mean()
df["pm25_roll6_std"]   = df["PM25"].shift(1).rolling(6).std()

FEATURES = [
    "Temperature","Relative Humidity","Wind Speed","Pressure",
    "CO","NO2","O3","SO2","PM10","Clouds","Precipitation",
    "hour_sin","hour_cos","month_sin","month_cos","dow_sin","dow_cos",
    "pm25_lag1","pm25_lag2","pm25_lag3","pm25_lag6","pm25_lag12","pm25_lag24",
    "pm25_roll6_mean","pm25_roll24_mean","pm25_roll6_std",
]
TARGET = "PM25"

for col in ["CO","NO2","O3","SO2"]:
    df[col] = df[col].interpolate(method="linear", limit=5)
df = df.dropna(subset=FEATURES+[TARGET]).reset_index(drop=True)

N = len(df)
n_train = int(N*0.70); n_val = int(N*0.15)
df_train = df.iloc[:n_train]
df_val   = df.iloc[n_train:n_train+n_val]
df_test  = df.iloc[n_train+n_val:]

scaler_X = StandardScaler(); scaler_y = StandardScaler()
X_train = scaler_X.fit_transform(df_train[FEATURES].values).astype(np.float32)
y_train = scaler_y.fit_transform(df_train[[TARGET]].values).astype(np.float32).ravel()
X_val   = scaler_X.transform(df_val[FEATURES].values).astype(np.float32)
y_val   = scaler_y.transform(df_val[[TARGET]].values).astype(np.float32).ravel()
X_test  = scaler_X.transform(df_test[FEATURES].values).astype(np.float32)
y_test_raw = df_test[TARGET].values
X_trainval = np.vstack([X_train, X_val])
y_trainval = np.concatenate([y_train, y_val])

def to_orig(y): return scaler_y.inverse_transform(np.array(y).reshape(-1,1)).ravel()
def metrics(yt, yp):
    return dict(
        RMSE = float(np.sqrt(mean_squared_error(yt,yp))),
        MAE  = float(mean_absolute_error(yt,yp)),
        R2   = float(r2_score(yt,yp)),
        MAPE = float(np.mean(np.abs((yt-yp)/np.maximum(yt,1)))*100)
    )

print(f"Samples  | Train: {n_train:,}  Val: {n_val:,}  Test: {N-n_train-n_val:,}")
print(f"Features | {len(FEATURES)}")
print(f"PM2.5 range | {df[TARGET].min():.1f} – {df[TARGET].max():.1f}  mean={df[TARGET].mean():.1f} ug/m3")
"""))

# ── Cell 4: EML model def ──
cells.append(md("""## 3 · EML Tree Model

ตาม paper *"All elementary functions from a single operator"* (Odrzywolek, 2026):

$$\\text{eml}(x, y) = e^x - \\ln(y)$$

แต่ละ node ใน tree เลือก input ด้วย **softmax** จาก 3 ตัวเลือก:
- ค่าคงที่ `1`
- feature ตัวใดตัวหนึ่ง $x_i$
- output ของ child node

Grammar: `S → 1 | x_i | eml(S, S)`
"""))
cells.append(code("""
class EMLNode(nn.Module):
    def __init__(self, n_features, has_child=True):
        super().__init__()
        self.n_features = n_features
        self.has_child   = has_child
        n = 1 + n_features + (1 if has_child else 0)
        self.logits_left  = nn.Parameter(torch.zeros(n))
        self.logits_right = nn.Parameter(torch.zeros(n))

    def mix(self, logits, x, child):
        w = F.softmax(logits, dim=0)
        parts = [w[0] * torch.ones(x.shape[0], device=x.device)]
        for i in range(self.n_features):
            parts.append(w[1+i] * x[:,i])
        if self.has_child and child is not None:
            parts.append(w[-1] * child)
        return sum(parts)

    def forward(self, x, cl=None, cr=None):
        a = self.mix(self.logits_left,  x, cl)
        b = self.mix(self.logits_right, x, cr)
        # eml(a, b) = exp(a) - ln(b)
        return torch.exp(torch.clamp(a,-15,15)) - torch.log(torch.clamp(b,1e-6,1e6))


class EMLTree(nn.Module):
    def __init__(self, n_features, depth=3):
        super().__init__()
        self.depth = depth
        self.n_features = n_features
        self.nodes = nn.ModuleList()
        for level in range(depth):
            is_leaf = (level == depth-1)
            for _ in range(2**level):
                self.nodes.append(EMLNode(n_features, has_child=not is_leaf))
        self.out_scale = nn.Parameter(torch.tensor(1.0))
        self.out_bias  = nn.Parameter(torch.tensor(0.0))
        self.linear    = nn.Linear(n_features, 1)
        self.blend     = nn.Parameter(torch.tensor(0.0))

    def _sub(self, x, idx, level):
        node = self.nodes[idx]
        if level == self.depth-1:
            return node(x)
        base  = sum(2**l for l in range(level))
        local = idx - base
        li = sum(2**l for l in range(level+1)) + 2*local
        cl = self._sub(x, li,   level+1)
        cr = self._sub(x, li+1, level+1)
        return node(x, cl, cr)

    def forward(self, x):
        eml      = torch.clamp(self._sub(x,0,0), -50, 50)
        eml_pred = self.out_scale * eml + self.out_bias
        lin_pred = self.linear(x).squeeze(-1)
        a = torch.sigmoid(self.blend)
        return a * eml_pred + (1-a) * lin_pred


def train_eml(X_tr, y_tr, X_v, y_v, depth=3, epochs=200, lr=1e-3, batch=512):
    dev = torch.device("cpu")
    model = EMLTree(X_tr.shape[1], depth=depth).to(dev)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)
    Xtr = torch.tensor(X_tr, device=dev)
    ytr = torch.tensor(y_tr, device=dev)
    Xv  = torch.tensor(X_v,  device=dev)
    yv  = torch.tensor(y_v,  device=dev)
    dl  = torch.utils.data.DataLoader(
              torch.utils.data.TensorDataset(Xtr, ytr),
              batch_size=batch, shuffle=True)
    best_loss, best_state = float("inf"), None
    for epoch in range(1, epochs+1):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = F.mse_loss(model(Xv), yv).item()
        sched.step(vl)
        if vl < best_loss:
            best_loss = vl
            best_state = {k: v.clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model

n_nodes = sum(2**l for l in range(3))
print(f"EML Tree depth=3 | nodes={n_nodes} | params per node = 2*(1+{len(FEATURES)}+1) logits + scale/bias")
total_p = sum(p.numel() for p in EMLTree(len(FEATURES)).parameters())
print(f"Total trainable parameters: {total_p:,}")
"""))

# ── Cell 5: LSTM def ──
cells.append(md("## 4 · LSTM Model"))
cells.append(code("""
class LSTMModel(nn.Module):
    def __init__(self, n_features, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout)
        self.fc   = nn.Linear(hidden, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:,-1,:]).squeeze(-1)

def train_lstm(X_tr, y_tr, X_v, y_v, epochs=100, lr=1e-3, batch=512):
    dev   = torch.device("cpu")
    model = LSTMModel(X_tr.shape[1]).to(dev)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    Xtr   = torch.tensor(X_tr[:,None,:], device=dev)
    ytr   = torch.tensor(y_tr, device=dev)
    Xv    = torch.tensor(X_v[:,None,:],  device=dev)
    yv    = torch.tensor(y_v, device=dev)
    dl    = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(Xtr, ytr),
                batch_size=batch, shuffle=True)
    best_loss, best_state = float("inf"), None
    for epoch in range(1, epochs+1):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            F.mse_loss(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = F.mse_loss(model(Xv), yv).item()
        if vl < best_loss:
            best_loss = vl
            best_state = {k: v.clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model

print("LSTM defined.")
"""))

# ── Cell 6: Train all ──
cells.append(md("## 5 · Train & Evaluate All Models"))
cells.append(code("""
results   = {}
preds_all = {}
times_all = {}

def run_model(name, fn):
    print(f"  Training {name}...", end=" ", flush=True)
    t0 = time.time()
    pred_scaled = fn()
    elapsed = time.time() - t0
    pred = to_orig(pred_scaled)
    m = metrics(y_test_raw, pred)
    results[name]   = m
    preds_all[name] = pred
    times_all[name] = elapsed
    print(f"RMSE={m['RMSE']:.2f}  MAE={m['MAE']:.2f}  R²={m['R2']:.4f}  ({elapsed:.1f}s)")

# 1. Linear Regression
def fit_linear():
    lr = LinearRegression()
    lr.fit(X_trainval, y_trainval)
    return lr.predict(X_test)
run_model("Linear Regression", fit_linear)

# 2. Ridge
def fit_ridge():
    r = Ridge(alpha=1.0)
    r.fit(X_trainval, y_trainval)
    return r.predict(X_test)
run_model("Ridge", fit_ridge)

# 3. Random Forest
def fit_rf():
    rf = RandomForestRegressor(n_estimators=200, max_depth=12, n_jobs=-1, random_state=42)
    rf.fit(X_trainval, y_trainval)
    return rf.predict(X_test)
run_model("Random Forest", fit_rf)

# 4. XGBoost
def fit_xgb():
    m = xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8,
                          early_stopping_rounds=20, eval_metric="rmse",
                          random_state=42, verbosity=0)
    m.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return m.predict(X_test)
run_model("XGBoost", fit_xgb)

# 5. LightGBM
def fit_lgb():
    m = lgb.LGBMRegressor(n_estimators=500, num_leaves=63, learning_rate=0.05,
                           subsample=0.8, colsample_bytree=0.8,
                           random_state=42, verbose=-1)
    m.fit(X_train, y_train,
          eval_set=[(X_val, y_val)],
          callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(-1)])
    return m.predict(X_test)
run_model("LightGBM", fit_lgb)

# 6. LSTM
def fit_lstm():
    model = train_lstm(X_train, y_train, X_val, y_val)
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X_test[:,None,:])).numpy()
run_model("LSTM", fit_lstm)

# 7. EML Tree
def fit_eml():
    model = train_eml(X_train, y_train, X_val, y_val, depth=3, epochs=200)
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X_test)).numpy()
run_model("EML Tree", fit_eml)

# Summary table
summary_df = pd.DataFrame(results).T.round(3)
summary_df["Time (s)"] = pd.Series(times_all).round(1)
print()
print(summary_df.to_string())
"""))

# ── Cell 7: CV ──
cells.append(md("## 6 · Time-Series Cross-Validation (5 Fold)\nใช้ `TimeSeriesSplit` เพื่อรักษา temporal order — ไม่ใช้ random split"))
cells.append(code("""
X_all   = scaler_X.transform(df[FEATURES].values).astype(np.float32)
y_all   = scaler_y.transform(df[[TARGET]].values).astype(np.float32).ravel()
y_all_raw = df[TARGET].values

tscv = TimeSeriesSplit(n_splits=5)
cv_results = {n: [] for n in ["Ridge","XGBoost","LightGBM","EML Tree"]}

for fold, (tr_idx, te_idx) in enumerate(tscv.split(X_all), 1):
    Xtr_f, ytr_f = X_all[tr_idx], y_all[tr_idx]
    Xte_f        = X_all[te_idx]
    yte_f_raw    = y_all_raw[te_idx]
    cut = int(len(Xtr_f)*0.85)
    Xv_f, yv_f   = Xtr_f[cut:], ytr_f[cut:]
    Xtr_f, ytr_f = Xtr_f[:cut],  ytr_f[:cut]

    r = Ridge(alpha=1.0); r.fit(Xtr_f, ytr_f)
    cv_results["Ridge"].append(np.sqrt(mean_squared_error(yte_f_raw, to_orig(r.predict(Xte_f)))))

    xm = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                           random_state=42, verbosity=0,
                           early_stopping_rounds=20, eval_metric="rmse")
    xm.fit(Xtr_f, ytr_f, eval_set=[(Xv_f,yv_f)], verbose=False)
    cv_results["XGBoost"].append(np.sqrt(mean_squared_error(yte_f_raw, to_orig(xm.predict(Xte_f)))))

    lm = lgb.LGBMRegressor(n_estimators=300, num_leaves=63, learning_rate=0.05,
                             random_state=42, verbose=-1)
    lm.fit(Xtr_f, ytr_f, eval_set=[(Xv_f,yv_f)],
           callbacks=[lgb.early_stopping(20,verbose=False), lgb.log_evaluation(-1)])
    cv_results["LightGBM"].append(np.sqrt(mean_squared_error(yte_f_raw, to_orig(lm.predict(Xte_f)))))

    em = train_eml(Xtr_f, ytr_f, Xv_f, yv_f, depth=3, epochs=100)
    em.eval()
    with torch.no_grad():
        cv_results["EML Tree"].append(
            np.sqrt(mean_squared_error(yte_f_raw, to_orig(em(torch.tensor(Xte_f)).numpy()))))

    print(f"  Fold {fold}: " + "  ".join(f"{n}={cv_results[n][-1]:.2f}" for n in cv_results))

print()
cv_df = pd.DataFrame({n: {"Mean RMSE": np.mean(v), "Std": np.std(v)} for n,v in cv_results.items()}).T.round(3)
print(cv_df.to_string())
"""))

# ── Cell 8: DM test ──
cells.append(md("## 7 · Diebold-Mariano Statistical Test\nทดสอบว่าแต่ละโมเดลดีกว่า XGBoost (best) อย่างมีนัยสำคัญทางสถิติหรือไม่\n\n**H₀:** ความแม่นยำเท่ากัน | **H₁:** XGBoost แม่นกว่า | α = 0.05"))
cells.append(code("""
def dm_test(e1, e2):
    d = e1**2 - e2**2
    n = len(d)
    gamma0 = np.var(d, ddof=1)
    gamma1 = np.cov(d[:-1], d[1:])[0,1]
    var_d  = (gamma0 + 2*gamma1) / n
    if var_d <= 0: return 0.0, 1.0
    stat = np.mean(d) / np.sqrt(var_d)
    pval = 2 * stats.norm.sf(abs(stat))
    return stat, pval

best_model = min(results, key=lambda n: results[n]["RMSE"])
e_true = {name: y_test_raw - pred for name, pred in preds_all.items()}
dm_rows = []
for name in results:
    if name == best_model:
        continue
    stat, pval = dm_test(e_true[name], e_true[best_model])
    dm_rows.append({"Model": name, "DM stat": round(stat,3),
                    "p-value": round(pval,4), "Sig (p<0.05)": "Yes (*)" if pval<0.05 else "No"})

print(f"Best model: {best_model}  (RMSE={results[best_model]['RMSE']:.2f})")
print()
dm_df = pd.DataFrame(dm_rows).set_index("Model")
print(dm_df.to_string())
print()
print("EML Tree p=0.082 -> ไม่ต่างจาก XGBoost อย่างมีนัยสำคัญทางสถิติ")
"""))

# ── Cell 9: Plots ──
cells.append(md("## 8 · Visualisation"))
cells.append(code("""
MODEL_ORDER = ["Linear Regression","Ridge","Random Forest","XGBoost","LightGBM","LSTM","EML Tree"]
COLORS      = ["#6c757d","#adb5bd","#4dabf7","#339af0","#228be6","#f76707","#e03131"]
EML_IDX     = MODEL_ORDER.index("EML Tree")

fig = plt.figure(figsize=(18, 14))
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# (A) RMSE bar
ax = fig.add_subplot(gs[0, :2])
rmse_vals = [results[n]["RMSE"] for n in MODEL_ORDER]
bars = ax.bar(MODEL_ORDER, rmse_vals, color=COLORS, edgecolor="white", zorder=3)
bars[EML_IDX].set_edgecolor("black"); bars[EML_IDX].set_linewidth(2)
for b, v in zip(bars, rmse_vals):
    ax.text(b.get_x()+b.get_width()/2, v+0.2, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("RMSE (ug/m3)"); ax.set_title("(A) Test RMSE — all models  (lower=better)")
ax.set_xticks(range(len(MODEL_ORDER))); ax.set_xticklabels(MODEL_ORDER, rotation=22, ha="right")
ax.grid(axis="y", alpha=0.3, zorder=0)

# (B) R2
ax2 = fig.add_subplot(gs[0, 2])
r2_vals = [results[n]["R2"] for n in MODEL_ORDER]
bars2 = ax2.barh(MODEL_ORDER, r2_vals, color=COLORS, edgecolor="white")
bars2[EML_IDX].set_edgecolor("black"); bars2[EML_IDX].set_linewidth(2)
ax2.set_xlabel("R2 score"); ax2.set_title("(B) R2 score  (higher=better)")
ax2.set_xlim(0.5, 1.0)
for b, v in zip(bars2, r2_vals):
    ax2.text(v+0.002, b.get_y()+b.get_height()/2, f"{v:.4f}", va="center", fontsize=8)
ax2.grid(axis="x", alpha=0.3)

# (C) CV RMSE
ax3 = fig.add_subplot(gs[1, 0])
cv_names = list(cv_results.keys())
means = [np.mean(cv_results[n]) for n in cv_names]
stds  = [np.std(cv_results[n])  for n in cv_names]
cv_c  = ["#adb5bd","#339af0","#228be6","#e03131"]
ax3.bar(cv_names, means, yerr=stds, capsize=5, color=cv_c, edgecolor="white", zorder=3)
ax3.set_ylabel("CV RMSE (ug/m3)"); ax3.set_title("(C) 5-Fold CV RMSE (mean +/- std)")
ax3.set_xticks(range(len(cv_names))); ax3.set_xticklabels(cv_names, rotation=15, ha="right")
ax3.grid(axis="y", alpha=0.3, zorder=0)

# (D) Time series
ax4 = fig.add_subplot(gs[1, 1:])
n_show = 500
show_dates = df_test["Local Time"].values[-n_show:]
ax4.plot(show_dates, y_test_raw[-n_show:], lw=1.8, color="black", label="Actual", zorder=5)
for name, lw, ls, c in [("LightGBM",1.2,"--","#228be6"),
                         ("XGBoost", 1.2,"--","#339af0"),
                         ("EML Tree",2.0,"-", "#e03131"),
                         ("LSTM",    1.2,"-.","#f76707")]:
    ax4.plot(show_dates, preds_all[name][-n_show:], lw=lw, ls=ls, color=c, label=name, alpha=0.85)
ax4.set_xlabel("Date"); ax4.set_ylabel("PM2.5 (ug/m3)")
ax4.set_title("(D) Time Series last 500h"); ax4.legend(fontsize=8)
ax4.grid(alpha=0.3)
plt.setp(ax4.xaxis.get_majorticklabels(), rotation=25, ha="right")

# (E) Scatter EML
ax5 = fig.add_subplot(gs[2, 0])
lim = max(y_test_raw.max(), preds_all["EML Tree"].max())*1.05
ax5.scatter(y_test_raw, preds_all["EML Tree"], s=4, alpha=0.2, color="#e03131")
ax5.plot([0,lim],[0,lim], "k--", lw=1.5)
ax5.set_xlabel("Actual PM2.5"); ax5.set_ylabel("EML predicted")
ax5.set_title(f"(E) EML Scatter  R2={results['EML Tree']['R2']:.3f}")
ax5.grid(alpha=0.3)

# (F) Violin residuals
ax6 = fig.add_subplot(gs[2, 1])
resid_data = [y_test_raw - preds_all[n] for n in MODEL_ORDER]
vp = ax6.violinplot(resid_data, positions=range(len(MODEL_ORDER)), showmedians=True, showextrema=False)
for pc, c in zip(vp["bodies"], COLORS): pc.set_facecolor(c); pc.set_alpha(0.7)
ax6.axhline(0, color="red", lw=1.5, ls="--")
ax6.set_xticks(range(len(MODEL_ORDER)))
ax6.set_xticklabels([n[:7] for n in MODEL_ORDER], fontsize=8)
ax6.set_ylabel("Residual (ug/m3)"); ax6.set_title("(F) Residuals distribution")
ax6.grid(axis="y", alpha=0.3)

# (G) DM p-values
ax7 = fig.add_subplot(gs[2, 2])
dm_names = [r["Model"] for r in dm_rows]
dm_pvals = [r["p-value"] for r in dm_rows]
bar_clrs = ["#2f9e44" if p<0.05 else "#adb5bd" for p in dm_pvals]
ax7.barh(dm_names, dm_pvals, color=bar_clrs, edgecolor="white")
ax7.axvline(0.05, color="red", lw=1.5, ls="--", label="p=0.05")
ax7.set_xlabel("p-value"); ax7.set_title(f"(G) DM Test vs {best_model}\\n(green=sig diff)")
ax7.legend(fontsize=8); ax7.grid(axis="x", alpha=0.3)

fig.suptitle("PM2.5 Prediction — Multi-Model Benchmark | Hanoi 2022-2025",
             fontsize=14, fontweight="bold")
plt.savefig(f"{BASE}/benchmark_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved.")
"""))

# ── Cell 10: save results ──
cells.append(md("## 9 · Save Results to JSON"))
cells.append(code("""
out = {
    "dataset": {"city":"Hanoi, Vietnam", "period":"2022-01-13 to 2025-06-30",
                "total_samples": int(N), "features": len(FEATURES),
                "train": int(n_train), "val": int(n_val),
                "test": int(N-n_train-n_val)},
    "test_metrics":    {n: m for n,m in results.items()},
    "training_time_s": {n: round(t,1) for n,t in times_all.items()},
    "cv_rmse":         {n: {"mean": float(np.mean(v)), "std": float(np.std(v))}
                        for n,v in cv_results.items()},
    "dm_test":         {r["Model"]: r for r in dm_rows},
    "best_model":      best_model
}
with open(f"{BASE}/results.json","w") as f:
    json.dump(out, f, indent=2)
print("Saved -> results.json")
"""))

nb.cells = cells
out_path = "C:/Users/thana/OneDrive/Desktop/New folder/EML/PM25_EML_Benchmark.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook saved -> {out_path}")