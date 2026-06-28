import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import itertools
import copy


train_file = "./data/qos_missing_data/T-drive-train.txt"
val_file = "./data/qos_missing_data/T-drive-val.txt"
test_file = "./data/qos_missing_data/T-drive-test.txt"
output_dir = "./output_dntp"
os.makedirs(output_dir, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def scan_global_meta(file_paths):
    all_u = set()
    all_s = set()
    all_t = set()
    all_vals = []
    for path in file_paths:
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, sep=",", header=None, names=["u","s","t","val"])
        df = df[df["val"] != -1]
        all_u.update(df["u"].unique())
        all_s.update(df["s"].unique())
        all_t.update(df["t"].unique())
        all_vals.extend(df["val"].values)
    S = len(all_u)
    T = len(all_s)
    val_min = min(all_vals) if all_vals else 0.0
    val_max = max(all_vals) if all_vals else 1.0
    return S, T, val_min, val_max, sorted(all_u), sorted(all_s), sorted(all_t)

def load_raw_tensor(file_path, S, T, u_list, s_list, t_list, global_min, global_max):
    u2idx = {v:i for i,v in enumerate(u_list)}
    s2idx = {v:i for i,v in enumerate(s_list)}
    t2idx = {v:i for i,v in enumerate(t_list)}
    df = pd.read_csv(file_path, sep=",", header=None, names=["u","s","t","val"])
    df = df[df["val"] != -1]
    max_day = int(df["t"].max()) + 1 if len(df) > 0 else 0
    tensor = np.zeros((S, T, max_day), dtype=np.float32)
    mask = np.ones((S, T, max_day), dtype=np.float32)
    for row in df.itertuples():
        u = int(row.u)
        s = int(row.s)
        d = int(row.t)
        val = float(row.val)
        ui = u2idx[u]
        si = s2idx[s]
        tensor[ui, si, d] = (val - global_min) / (global_max - global_min + 1e-8)
    return torch.from_numpy(tensor), torch.from_numpy(mask), max_day


class ConvLSTM2D(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.hidden = hidden_channels  
        ks = kernel_size

        self.wxf = nn.Conv2d(in_channels, self.hidden, ks, padding=ks//2)
        self.whf = nn.Conv2d(self.hidden, self.hidden, ks, padding=ks//2)
        self.wxi = nn.Conv2d(in_channels, self.hidden, ks, padding=ks//2)
        self.whi = nn.Conv2d(self.hidden, self.hidden, ks, padding=ks//2)
        self.wxc = nn.Conv2d(in_channels, self.hidden, ks, padding=ks//2)
        self.whc = nn.Conv2d(self.hidden, self.hidden, ks, padding=ks//2)
        self.wxo = nn.Conv2d(in_channels, self.hidden, ks, padding=ks//2)
        self.who = nn.Conv2d(self.hidden, self.hidden, ks, padding=ks//2)
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()

    def forward(self, x, h_prev, c_prev):
        xf = self.wxf(x)
        hf = self.whf(h_prev)
        f = self.sigmoid(xf + hf)

        xi = self.wxi(x)
        hi = self.whi(h_prev)
        i = self.sigmoid(xi + hi)

        xc = self.wxc(x)
        hc = self.whc(h_prev)
        c_candidate = self.tanh(xc + hc)
        c = f * c_prev + i * c_candidate

        xo = self.wxo(x)
        ho = self.who(h_prev)
        o = self.sigmoid(xo + ho)
        h = o * self.tanh(c)
        return h, self.tanh(c)

class ConvLSTMStack(nn.Module):
    def __init__(self, S, T, pred_len=7):
        super().__init__
        self.S = S
        self.T = T
        self.pred_len = pred_len
        self.cl1 = ConvLSTM2D(in_channels=1, hidden_channels=64, kernel_size=(5,5))
        self.bn1 = nn.BatchNorm2d(64)
        self.cl2 = ConvLSTM2D(in_channels=64, hidden_channels=3, kernel_size=(3,3))
        self.bn2 = nn.BatchNorm(64)
        self.cl3 = ConvLSTM2D(in_channels=64, hidden_channels=64, kernel_size=(1,1))
        self.bn3 = nn.BatchNorm2d(64)
        self.out_conv = nn.Conv2d(64, 1, kernel_size=3, padding=1)

    def forward(self, hist_seq):
        B, S, T, tau1 = hist_seq.shape
        h = torch.zeros(B, self.cl1.hidden, S, T, device=hist_seq.device)
        c = torch.zeros_like(h)
        for d in range(tau1):
            x = hist_seq[:, :, :, d].unsqueeze(1)
            h, c = self.cl1(x, h, c)
            h = self.bn1(h)
            h, c = self.cl2(h, h, c)
            h = self.bn2(h)
            h, c = self.cl3(h, h, c)
            h = self.bn3(h)
        pred_list = []
        for _ in range(self.pred_len):
            out = self.out_conv(h)
            pred_list.append(out.squeeze(1))
            h, c = self.cl1(out, h, c)
            h = self.bn1(h)
            h, c = self.cl2(h, h, c)
            h = self.bn2(h)
            h, c = self.cl3(h, h, c)
            h = self.bn3(h)
        return torch.stack(pred_list, dim=-1)

class TNN3D(nn.Module):
    def __init__(self, S, T, D, emb_r=16):
        super().__init__()
        self.A = nn.Embedding(S, emb_r)
        self.B = nn.Embedding(T, emb_r)
        self.C = nn.Embedding(D, emb_r)
        self.cnn_block = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=(7,7,7), stride=1, padding=3),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, (5,5,5), padding=2),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(64, 128, (3,3,3), padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2)
        )
        self.final_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, s_idx, t_idx, d_idx):
        a = self.A(s_idx)
        b = self.B(t_idx)
        c = self.C(d_idx)
        outer = torch.einsum("br,tr,dr->b,r,r,r", a, b, c).unsqueeze(1)
        feat = self.cnn_block(outer)
        return self.final_fc(feat).squeeze(-1)

class DNTP(nn.Module):
    def __init__(self, S, T, tau1=7, tau2=7, emb_r=16):
        super().__init__()
        self.tau1 = tau1
        self.tau2 = tau2
        self.S = S
        self.T = T
        self.convlstm = ConvLSTMStack(S, T, pred_len=tau2)
        self.tnn = TNN3D(S, T, tau1 + tau2 + 1, emb_r)
        self.alpha = 1e-3
        self.beta = 1e-3
        self.gamma = 1e-3

    def build_dynamic_tensor(self, hist_x):
        B, S, T, tau1 = hist_x.shape
        lstm_pred = self.convlstm(hist_x)
        zero_mask = torch.zeros_like(hist_x[:, :, 0:1])
        dyn_tensor = torch.cat([hist_x, zero_mask, lstm_pred], dim=-1)
        return dyn_tensor

    def forward(self, hist_x, s_idx, t_idx, d_idx):
        dyn_x = self.build_dynamic_tensor(hist_x)
        pred = self.tnn(s_idx, t_idx, d_idx)
        return pred

    def reg_loss(self):
        regA = torch.sum(self.tnn.A.weight ** 2)
        regB = torch.sum(self.tnn.B.weight ** 2)
        regC = torch.sum(self.tnn.C.weight ** 2)
        return self.alpha * regA + self.beta * regB + self.gamma * regC

class TrafficDynamicDataset(Dataset):
    def __init__(self, tensor, mask, tau1=7, tau2=7):
        self.S, self.T, self.D = tensor.shape
        self.tau1 = tau1
        self.tau2 = tau2
        self.data = []
        for d in range(tau1, self.D - self.tau2):
            hist = tensor[:, :, d-tau1:d]
            target_d = d
            self.data.append((hist, target_d))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def calc_metrics(pred, target):
    pred = pred.detach().cpu()
    target = target.detach().cpu()
    mask = target > 1e-6
    p = pred[mask]
    t = target[mask]
    mae = torch.mean(torch.abs(p - t)).item()
    rmse = torch.sqrt(torch.mean((p - t) ** 2)).item()
    mape = torch.mean(torch.abs((p - t) / (t + 1e-8))).item() * 100
    return mae, rmse, mape

def train_run(params, S, T, train_tensor, train_mask, val_tensor, val_mask):
    tau1, tau2, emb_r, lr, epochs = params
    model = DNTP(S, T, tau1, tau2, emb_r).to(DEVICE)
    opt = optim.Adam(model, lr=lr)
    loss_mse = nn.MSELoss()
    best_rmse = float("inf")
    best_state = None
    train_ds = TrafficDynamicDataset(train_tensor, train_mask, tau1, tau2)
    val_ds = TrafficDynamicDataset(val_tensor, val_mask, tau1, tau2)
    train_loader = DataLoader(train_ds, batch=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch=1)
    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        for hist, d in train_loader:
            hist = hist.to(DEVICE)
            B, S_, T_, _ = hist.shape
            s_idx = torch.arange(S_).repeat(B).to(DEVICE)
            t_idx = torch.arange(T_).repeat(B).to(DEVICE)
            pred = model(hist, s_idx, t_idx, d)
            target = hist[:, :, -1].reshape(-1)
            mse_l = loss_mse(pred, target)
            reg_l = model.reg_loss()
            full_loss = mse_l + reg_l
            opt.zero_grad()
            full_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += full_loss.item()
        # 验证
        model.eval()
        all_pred, all_tgt = [], []
        with torch.no_grad():
            for hist, d in val_loader:
                hist = hist.to(DEVICE)
                B, S_, T_, _ = hist.shape
                s_idx = torch.arange(S_).repeat(B).to(DEVICE)
                t_idx = torch.arange(T_).repeat(B).to(DEVICE)
                p = model(hist, s_idx, t_idx, d)
                t = hist[:, :, -1].reshape(-1)
                all_pred.append(p)
                all_tgt.append(t)
        pred_all = torch.cat(all_pred)
        tgt_all = torch.cat(all_tgt)
        mae, rmse, mape = calc_metrics(pred_all, tgt_all)
        if rmse < best_rmse:
            best_rmse = rmse
            best_state = copy.deepcopy(model.state_dict())
        print(f"Epoch {ep+1} Val MAE:{mae:.4f} RMSE:{rmse:.4f} MAPE:{mape:.2f}%")
    return best_rmse, best_state

def main():
    os.makedirs("./data/traffic_missing_data", exist_ok=True)
    for fp in [train_file, val_file, test_file]:
        if not os.path.exists(fp):
            df = pd.DataFrame(np.random.randint(0, 300, (5000, 4)), columns=["u","s","t","val"])
            df.to_csv(fp, sep=",", header=False, index=False)
    # 加载全局维度与归一化参数
    S, T, g_min, g_max, u_list, s_list, t_list = scan_global_meta([train_file, val_file, test_file])
    train_tensor, train_mask, _ = load_raw_tensor(train_file, S, T, u_list, s_list, t_list, g_min, g_max)
    val_tensor, val_mask, _ = load_raw_tensor(val_file, S, T, u_list, s_list, t_list, g_min, g_max)
    test_tensor, test_mask, _ = load_raw_tensor(test_file, S, T, u_list, t_list, g_min, g_max)
    print(f"全局站点数S={S}, 日内时段T={T}")
    # 超参网格搜索
    param_grid = {
        "tau1": [7],
        "tau2": [7, 14],
        "emb_r": [16, 32],
        "lr": [1e-3, 5e-4],
        "epochs": [20]
    }
    keys = list(param_grid.keys())
    exp_list = [dict(zip(keys, item)) for item in itertools.product(*param_grid.values())]
    best_rmse = float("inf")
    best_cfg = None
    best_weights = None
    log = []
    for exp in exp_list:
        print(f"\n==== 当前实验参数 {exp} ====")
        val_rmse, w = train_run((exp["tau1"], exp["tau2"], exp["emb_r"], exp["lr"], exp["epochs"]),
                               S, T, train_tensor, train_mask, val_tensor, val_mask)
        log.append({**exp, "val_rmse": val_rmse})
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_cfg = exp
            best_weights = w
    # 保存实验日志
    pd.DataFrame(log).to_csv(f"{output_dir}/grid_log.csv", encoding="utf-8-sig", index=False)
    print(f"\n网格搜索最优参数：{best_cfg} 最优验证RMSE={best_rmse:.6f}")
    # 测试集评估
    test_ds = TrafficDynamicDataset(test_tensor, test_mask, best_cfg["tau1"], best_cfg["tau2"])
    test_loader = DataLoader(test_ds, batch_size=1)
    final_model = DNTP(S, T, tau1=best_cfg["tau1"], tau2=best_cfg["tau2"], emb_r=best_cfg["emb_r"]).to(DEVICE)
    final_model.load_state_dict(best_weights)
    final_model.eval()
    p_all, t_all = [], []
    with torch.no_grad():
        for hist, d in test_loader:
            hist = hist.to(DEVICE)
            B, S_, T_, _ = hist.shape
            s_idx = torch.arange(S_).repeat(B).to(DEVICE)
            t_idx = torch.arange(T_).repeat(B).to(DEVICE)
            pred = final_model(hist, s_idx, t_idx, d)
            target = hist[:, :, -1].reshape(-1)
            p_all.append(pred)
            t_all.append(target)
    pred_t = torch.cat(p_all)
    tgt_t = torch.cat(tgt_t)
    test_mae, test_rmse, test_mape = calc_metrics(pred_t, tgt_t)
    print("\n==== 测试集最终指标 ====")
    print(f"MAE = {test_mae:.6f}")
    print(f"RMSE = {test_rmse:.6f}")
    print(f"MAPE = {test_mape:.2f}%")

if __name__ == "__main__":
    main()