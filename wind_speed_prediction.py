"""
2026 商学院机器学习课程项目 - 风速序列预测
============================================
任务：基于多高度传感器数据，完成单步与多步风速预测
模型：Linear Regression | LSTM | Transformer
作者：[学号_姓名]
日期：2026-07

环境要求（运行前执行）：
    pip install torch datasets scikit-learn pandas matplotlib seaborn numpy

数据源（自动下载）：
    https://huggingface.co/datasets/Antajitters/WindSpeed_10m
    https://huggingface.co/datasets/Antajitters/WindSpeed_50m
    https://huggingface.co/datasets/Antajitters/WindSpeed_100m
"""

import os, warnings, json, math
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from datasets import load_dataset

# ─────────────────────────────────────────────────────────────
# 全局配置
# ─────────────────────────────────────────────────────────────
SEED        = 42
DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE  = 64
EPOCHS      = 50
LR          = 1e-3
SEQ_LEN     = 8     # 历史窗口（小时）
HORIZON_A   = 1     # 多步 A 预测步数
HORIZON_B   = 16    # 多步 B 预测步数
OUT_DIR     = 'output'

os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(SEED)
torch.manual_seed(SEED)
print(f"Device: {DEVICE}")

# ─────────────────────────────────────────────────────────────
# 一、数据加载与合并
# ─────────────────────────────────────────────────────────────
def load_and_merge_data():
    """从 HuggingFace 下载三个高度的数据集并按时间戳合并。"""
    print("\n[1/6] 加载数据集 ...")
    dfs = {}
    for height, repo in [
        ('10m',  'Antajitters/WindSpeed_10m'),
        ('50m',  'Antajitters/WindSpeed_50m'),
        ('100m', 'Antajitters/WindSpeed_100m'),
    ]:
        ds = load_dataset(repo, split='train')
        df = ds.to_pandas()
        # 统一列名（小写 + 去空格）
        df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
        # 找时间戳列
        ts_col = next((c for c in df.columns if 'time' in c or 'date' in c), df.columns[0])
        df['timestamp'] = pd.to_datetime(df[ts_col])
        # 重命名特征列，添加高度后缀
        ws_col = next(c for c in df.columns if 'wind' in c and 'speed' in c)
        df.rename(columns={
            ws_col: f'wind_speed_{height}',
            'wind_direction': f'wind_direction_{height}',
            'temperature':    f'temperature_{height}',
            'pressure':       f'pressure_{height}',
            'humidity':       f'humidity_{height}',
        }, inplace=True, errors='ignore')
        dfs[height] = df
        print(f"  {height}: {len(df)} 条记录")
    # 合并
    df_merge = dfs['10m']
    for h in ['50m', '100m']:
        df_merge = pd.merge(df_merge, dfs[h], on='timestamp', how='inner',
                            suffixes=('', f'_{h}'))
    df_merge = df_merge.sort_values('timestamp').reset_index(drop=True)
    print(f"  合并后总记录: {len(df_merge)}")
    return df_merge

# ─────────────────────────────────────────────────────────────
# 二、数据清洗与特征工程
# ─────────────────────────────────────────────────────────────
def clean_and_engineer(df):
    """处理缺失值、异常值，并构造时序特征。"""
    print("\n[2/6] 数据清洗与特征工程 ...")
    ws_cols = [c for c in df.columns if 'wind_speed' in c]

    # 2.1 异常值检测：IQR 法（3 倍 IQR 之外置为 NaN）
    for col in ws_cols:
        if col in df.columns:
            Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            IQR = Q3 - Q1
            mask = (df[col] < Q1 - 3*IQR) | (df[col] > Q3 + 3*IQR)
            print(f"  异常值: {col} 发现 {mask.sum()} 个 → 置 NaN")
            df.loc[mask, col] = np.nan

    # 2.2 缺失值：线性插值
    before_na = df.isnull().sum().sum()
    df = df.interpolate(method='linear')
    df = df.fillna(method='bfill').fillna(method='ffill')
    print(f"  缺失值: 修复前 {before_na} 个，修复后 {df.isnull().sum().sum()} 个")

    # 2.3 时间特征（周期编码）
    if 'timestamp' in df.columns:
        df['hour']     = df['timestamp'].dt.hour
        df['dayofyear']= df['timestamp'].dt.dayofyear
    else:
        df['hour']     = df.index % 24
        df['dayofyear']= (df.index // 24) % 365

    df['hour_sin'] = np.sin(2*np.pi*df['hour']/24)
    df['hour_cos'] = np.cos(2*np.pi*df['hour']/24)
    df['doy_sin']  = np.sin(2*np.pi*df['dayofyear']/365)
    df['doy_cos']  = np.cos(2*np.pi*df['dayofyear']/365)

    # 2.4 滞后特征与滑动统计（基于 10m 风速）
    tgt = 'wind_speed_10m' if 'wind_speed_10m' in df.columns else ws_cols[0]
    for lag in [1, 2, 3, 6, 12, 24]:
        df[f'ws_lag_{lag}'] = df[tgt].shift(lag)
    df['ws_roll_mean_6'] = df[tgt].rolling(6, min_periods=1).mean()
    df['ws_roll_std_6']  = df[tgt].rolling(6, min_periods=1).std().fillna(0)

    df = df.dropna().reset_index(drop=True)
    print(f"  清洗后样本数: {len(df)}")
    return df, tgt

# ─────────────────────────────────────────────────────────────
# 三、数据集划分 7:2:1
# ─────────────────────────────────────────────────────────────
def split_data(df, tgt):
    """按 7:2:1 划分，不打乱顺序（时序数据不可随机划分）。"""
    N = len(df)
    n_tr = int(N * 0.7)
    n_va = int(N * 0.2)
    train = df.iloc[:n_tr]
    val   = df.iloc[n_tr:n_tr+n_va]
    test  = df.iloc[n_tr+n_va:]
    print(f"\n[3/6] 数据划分: 训练={len(train)}, 验证={len(val)}, 测试={len(test)}")
    return train, val, test

# ─────────────────────────────────────────────────────────────
# 四、PyTorch Dataset（滑动窗口）
# ─────────────────────────────────────────────────────────────
class WindDataset(Dataset):
    """将时序 DataFrame 切成 (seq_len, features) → (horizon,) 样本对。"""
    def __init__(self, data: np.ndarray, seq_len: int, horizon: int):
        self.X, self.y = [], []
        for i in range(seq_len, len(data) - horizon + 1):
            self.X.append(data[i-seq_len:i])        # (seq_len, n_feat)
            self.y.append(data[i:i+horizon, 0])     # (horizon,)  第0列=目标
        self.X = torch.tensor(np.array(self.X), dtype=torch.float32)
        self.y = torch.tensor(np.array(self.y), dtype=torch.float32)

    def __len__(self):  return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

# ─────────────────────────────────────────────────────────────
# 五、模型定义
# ─────────────────────────────────────────────────────────────
class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden=128, num_layers=2, horizon=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc   = nn.Linear(hidden, horizon)

    def forward(self, x):
        out, _ = self.lstm(x)          # (B, T, H)
        return self.fc(out[:, -1, :])  # (B, horizon)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])

class TransformerModel(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4,
                 num_layers=2, horizon=1, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc    = PositionalEncoding(d_model, dropout=dropout)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=128,
                                               dropout=dropout, batch_first=True)
        self.encoder    = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.fc         = nn.Linear(d_model, horizon)

    def forward(self, x):
        x = self.input_proj(x)     # (B, T, d_model)
        x = self.pos_enc(x)
        x = self.encoder(x)        # (B, T, d_model)
        return self.fc(x[:, -1])   # (B, horizon)

# ─────────────────────────────────────────────────────────────
# 六、训练与评估工具
# ─────────────────────────────────────────────────────────────
def calc_metrics(y_true, y_pred):
    mse  = mean_squared_error(y_true, y_pred)
    rmse = math.sqrt(mse)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    return dict(MSE=round(mse,4), RMSE=round(rmse,4),
                MAE=round(mae,4), R2=round(r2,4))

def train_deep(model, train_loader, val_loader, epochs=EPOCHS, lr=LR, tag=''):
    model = model.to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    crit  = nn.MSELoss()
    best_val, best_state = float('inf'), None
    tr_losses, va_losses = [], []

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            pred = model(xb)
            loss = crit(pred, yb)
            loss.backward(); opt.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(train_loader.dataset)

        model.eval()
        va_loss = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                va_loss += crit(model(xb), yb).item() * len(xb)
        va_loss /= len(val_loader.dataset)
        sched.step()

        tr_losses.append(tr_loss); va_losses.append(va_loss)
        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0:
            print(f"    [{tag}] Epoch {ep:3d}/{epochs}  tr={tr_loss:.4f}  va={va_loss:.4f}")

    model.load_state_dict(best_state)
    return model, tr_losses, va_losses

def predict_deep(model, loader):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in loader:
            preds.append(model(xb.to(DEVICE)).cpu().numpy())
            trues.append(yb.numpy())
    return np.concatenate(preds), np.concatenate(trues)

# ─────────────────────────────────────────────────────────────
# 七、单次实验流程（针对一个预测任务）
# ─────────────────────────────────────────────────────────────
def run_task(task_name, seq_len, horizon, feat_arr, feat_cols, tgt_idx,
             tr_idx, va_idx, te_idx, scaler):
    """
    feat_arr : 已标准化的 numpy 数组 (N, n_feat)，第 0 列为目标
    """
    print(f"\n=== 任务: {task_name}  seq={seq_len}  horizon={horizon} ===")

    def make_XY(idx_range):
        X, Y = [], []
        for i in range(seq_len, len(idx_range) - horizon + 1):
            X.append(feat_arr[idx_range[i-seq_len:i]])
            Y.append(feat_arr[idx_range[i:i+horizon], tgt_idx])
        return np.array(X), np.array(Y)

    X_tr, Y_tr = make_XY(tr_idx)
    X_va, Y_va = make_XY(va_idx)
    X_te, Y_te = make_XY(te_idx)

    n_feat = feat_arr.shape[1]

    # --- A. Linear Regression (展平输入) ---
    lr_model = Ridge(alpha=1.0)
    lr_model.fit(X_tr.reshape(len(X_tr), -1), Y_tr.reshape(len(Y_tr), -1))
    p_lr = lr_model.predict(X_te.reshape(len(X_te), -1))
    m_lr = calc_metrics(Y_te.flatten(), p_lr.flatten())
    print(f"  LR      : {m_lr}")

    # --- B. LSTM ---
    tr_ds = WindDataset(feat_arr[tr_idx], seq_len, horizon)
    va_ds = WindDataset(feat_arr[va_idx], seq_len, horizon)
    te_ds = WindDataset(feat_arr[te_idx], seq_len, horizon)
    tr_dl = DataLoader(tr_ds, BATCH_SIZE, shuffle=True,  drop_last=False)
    va_dl = DataLoader(va_ds, BATCH_SIZE, shuffle=False, drop_last=False)
    te_dl = DataLoader(te_ds, BATCH_SIZE, shuffle=False, drop_last=False)

    lstm = LSTMModel(n_feat, hidden=128, num_layers=2, horizon=horizon)
    lstm, lstm_tr, lstm_va = train_deep(lstm, tr_dl, va_dl, tag='LSTM')
    p_lstm, Y_te_dl = predict_deep(lstm, te_dl)
    m_lstm = calc_metrics(Y_te_dl.flatten(), p_lstm.flatten())
    print(f"  LSTM    : {m_lstm}")

    # --- C. Transformer ---
    trf = TransformerModel(n_feat, d_model=64, nhead=4, num_layers=2, horizon=horizon)
    trf, trf_tr, trf_va = train_deep(trf, tr_dl, va_dl, tag='Transformer')
    p_trf, _ = predict_deep(trf, te_dl)
    m_trf = calc_metrics(Y_te_dl.flatten(), p_trf.flatten())
    print(f"  Transformer: {m_trf}")

    # 反标准化（只对目标列）
    tgt_mean = scaler.mean_[tgt_idx]
    tgt_std  = scaler.scale_[tgt_idx]
    def unscale(arr): return arr * tgt_std + tgt_mean
    y_true_r  = unscale(Y_te_dl[:, 0] if horizon > 1 else Y_te_dl.flatten())
    p_lr_r    = unscale(p_lr[:, 0]    if horizon > 1 else p_lr.flatten())
    p_lstm_r  = unscale(p_lstm[:, 0]  if horizon > 1 else p_lstm.flatten())
    p_trf_r   = unscale(p_trf[:, 0]   if horizon > 1 else p_trf.flatten())

    return {
        'task': task_name, 'horizon': horizon,
        'metrics': {'Linear Regression': m_lr, 'LSTM': m_lstm, 'Transformer': m_trf},
        'pred': {'true': y_true_r, 'LR': p_lr_r, 'LSTM': p_lstm_r, 'Transformer': p_trf_r},
        'loss': {'lstm_tr': lstm_tr, 'lstm_va': lstm_va,
                 'trf_tr': trf_tr,  'trf_va': trf_va},
        'models': {'lstm': lstm, 'transformer': trf},
    }

# ─────────────────────────────────────────────────────────────
# 八、可视化
# ─────────────────────────────────────────────────────────────
def plot_distributions(df, tgt):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle('Feature Distribution', fontsize=14, fontweight='bold')
    cols_colors = [
        (tgt, 'steelblue'), ('wind_direction_10m','darkorange'),
        ('temperature_10m', 'tomato'), ('pressure_10m','purple'),
        ('humidity_10m','teal'), ('wind_speed_50m','green'),
    ]
    for ax, (col, color) in zip(axes.flat, cols_colors):
        c = col if col in df.columns else tgt
        ax.hist(df[c].dropna(), bins=50, color=color, alpha=0.85, edgecolor='white')
        ax.set_title(c, fontsize=9)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/fig1_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()

def plot_correlation(df):
    num_cols = [c for c in df.select_dtypes(include=np.number).columns
                if c not in ['hour','dayofyear'] and 'lag' not in c][:8]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlBu_r',
                vmin=-1, vmax=1, ax=ax, linewidths=0.5)
    ax.set_title('Feature Correlation Matrix', fontsize=13)
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/fig2_correlation.png', dpi=150, bbox_inches='tight')
    plt.close()

def plot_predictions(result, show=200):
    task = result['task']
    pred = result['pred']
    y_t  = pred['true'][:show]
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    fig.suptitle(f'Prediction vs True — {task}', fontsize=13, fontweight='bold')
    for ax, (name, color) in zip(axes, [
        ('LR','#e74c3c'), ('LSTM','#2980b9'), ('Transformer','#27ae60')
    ]):
        ax.plot(y_t, label='True', color='#2c3e50', lw=1.3)
        ax.plot(pred[name][:show], label=name, color=color, lw=1.0, alpha=0.85)
        m = result['metrics'].get('Linear Regression' if name=='LR' else name, {})
        ax.set_title(f"{name}  RMSE={m.get('RMSE',''):.3f}  R²={m.get('R2',''):.3f}")
        ax.legend(); ax.set_ylabel('Wind Speed (m/s)')
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    axes[-1].set_xlabel('Test Sample Index')
    plt.tight_layout()
    fname = task.replace(' ','_').replace('(','').replace(')','').replace('→','to')
    plt.savefig(f'{OUT_DIR}/fig_pred_{fname}.png', dpi=150, bbox_inches='tight')
    plt.close()

def plot_loss(result):
    loss = result['loss']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Training Loss — {result['task']}", fontsize=12)
    for ax, name, tr_key, va_key in [
        (axes[0], 'LSTM',        'lstm_tr', 'lstm_va'),
        (axes[1], 'Transformer', 'trf_tr',  'trf_va'),
    ]:
        ax.plot(loss[tr_key], label='Train', color='#2980b9')
        ax.plot(loss[va_key], label='Val',   color='#e74c3c', ls='--')
        ax.set_title(name); ax.set_xlabel('Epoch'); ax.set_ylabel('MSE Loss')
        ax.legend(); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fname = result['task'].replace(' ','_').replace('(','').replace(')','').replace('→','to')
    plt.savefig(f'{OUT_DIR}/fig_loss_{fname}.png', dpi=150, bbox_inches='tight')
    plt.close()

# ─────────────────────────────────────────────────────────────
# 九、主流程
# ─────────────────────────────────────────────────────────────
def main():
    df_raw = load_and_merge_data()
    df, tgt = clean_and_engineer(df_raw)
    print("\n[4/6] 生成数据可视化图表 ...")
    plot_distributions(df, tgt)
    plot_correlation(df)
    train_df, val_df, test_df = split_data(df, tgt)
    drop_cols = ['timestamp'] if 'timestamp' in df.columns else []
    feat_cols = [c for c in df.select_dtypes(include=np.number).columns
                 if c not in drop_cols]
    feat_cols = [tgt] + [c for c in feat_cols if c != tgt]
    tgt_idx   = 0
    scaler = StandardScaler()
    scaler.fit(train_df[feat_cols].values)
    all_arr = scaler.transform(df[feat_cols].values)
    N   = len(df); n_tr = len(train_df); n_va = len(val_df)
    tr_idx = np.arange(0, n_tr)
    va_idx = np.arange(n_tr, n_tr + n_va)
    te_idx = np.arange(n_tr + n_va, N)
    print(f"\n[5/6] 训练与评估模型 ...")
    all_results = []
    for task_name, seq, hor in [
        ('单步预测',      1,       1),
        ('多步预测A',     SEQ_LEN, HORIZON_A),
        ('多步预测B',     SEQ_LEN, HORIZON_B),
    ]:
        r = run_task(task_name, seq, hor, all_arr, feat_cols, tgt_idx,
                     tr_idx, va_idx, te_idx, scaler)
        all_results.append(r)
    print(f"\n[6/6] 保存结果图表与模型 ...")
    for r in all_results:
        plot_predictions(r)
        plot_loss(r)
        for mname, model in r['models'].items():
            fname = (f"{r['task']}_{mname}.pth"
                     .replace(' ','_').replace('(','').replace(')',''))
            torch.save(model.state_dict(), os.path.join(OUT_DIR, fname))
            print(f"  Saved {fname}")
    summary = {r['task']: r['metrics'] for r in all_results}
    with open(os.path.join(OUT_DIR, 'metrics_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n指标汇总：")
    for task, ms in summary.items():
        print(f"  {task}:")
        for model, m in ms.items():
            print(f"    {model:20s}  {m}")
    print(f"\n所有文件已保存至 ./{OUT_DIR}/")

if __name__ == '__main__':
    main()


