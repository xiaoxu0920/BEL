import os
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.linalg import eigh
from itertools import product
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")


train_file = "./data/qos_missing_data/T-drive-train.txt"
val_file = "./data/qos_missing_data/T-drive-val.txt"
test_file = "./data/qos_missing_data/T-drive-test.txt"
output_dir = "./output_gmcl"
os.makedirs(output_dir, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"运行设备: {device}")


def logistic_transform(x: float):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))

def inverse_logistic(x: float):
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return -np.log((1 / x) - 1)


def load_all_datasets():
    all_df = []
    paths = [train_file, val_file, test_file]
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"缺失数据集文件: {p}")
        df = pd.read_csv(p, header=None, names=["u", "s", "t", "q"])
        df = df.dropna()
        df = df[df["q"] >= 0]
        all_df.append(df)
    df_total = pd.concat(all_df)

    u_unique = sorted(df_total["u"].unique())
    s_unique = sorted(df_total["s"].unique())
    t_unique = sorted(df_total["t"].unique())
    u2id = {uid: idx for idx, uid in enumerate(u_unique)}
    s2id = {sid: idx for idx, sid in enumerate(s_unique)}
    t2id = {tid: idx for idx, tid in enumerate(t_unique)}
    m = len(u_unique)
    n = len(s_unique)
    k = len(t_unique)

    def parse_df(df):
        samples = []
        for _, row in df.iterrows():
            u = u2id[row["u"]]
            s = s2id[row["s"]]
            t = t2id[row["t"]]
            q_raw = float(row["q"])
            q_norm = logistic_transform(q_raw)
            samples.append([u, s, t, q_norm])
        return torch.tensor(samples, dtype=torch.float32).to(device)

    train_data = parse_df(all_df[0])
    val_data = parse_df(all_df[1])
    test_data = parse_df(all_df[2])
    return train_data, val_data, test_data, m, n, k, u2id, s2id, t2id


class GraphBuilder:
    def __init__(self, m, n, k):
        self.m = m     
        self.n = n     
        self.k = k     


        self.off_u_global = 0
        self.off_s_global = m
        self.off_t_global = m + n
        self.off_u_local = m + n + k
        self.off_s_local = m + n + k + m * k
        self.total_nodes = m + n + k + m * k + n * k

    def build_norm_adj(self, train_samples):
        A = torch.zeros((self.total_nodes, self.total_nodes), dtype=torch.float32, device=device)
        for i in range(self.m):
            for t in range(self.k):
                lid = self.off_u_local + i * self.k + t
                A[lid, self.off_u_global + i] = 1.0
                A[self.off_u_global + i] = 1.0

        for j in range(self.n):
            for t in range(self.k):
                lid = self.off_s_local + j * self.k + t
                A[lid, self.off_s_global + j] = 1.0
                A[self.off_s_global + j, lid] = 1.0

        for samp in train_samples:
            u, s, t, _ = samp.long()
            ul = self.off_u_local + u * self.k + t
            sl = self.off_s_local + s * self.k + t
            A[ul, sl] = 1.0
            A[sl, ul] = 1.0

        for t in range(self.k - 1):
            t1 = self.off_t_global + t
            t2 = self.off_t_global + t + 1
            A[t1, t2] = 1.0
            A[t2, t1] = 1.0

        for t in range(self.k):
            tg = self.off_t_global + t
            for i in range(self.m):
                ul = self.off_u_local + i * self.k + t
                A[tg, ul] = 1.0
                A[ul, tg] = 1.0
            for j in range(self.n):
                sl = self.off_s_local + j * self.k + t
                A[tg, sl] = 1.0
                A[sl, tg] = 1.0

        deg = A.sum(dim=1)
        deg_inv_sqrt = torch.where(deg > 1e-6, torch.pow(deg, -0.5), torch.zeros_like(deg))
        D_inv_sqrt = torch.diag(deg_inv_sqrt)
        A_norm = D_inv_sqrt @ A @ D_inv_sqrt
        return A_norm

def evd_aug_adj(A_norm, top_k=32):
    A_np = A_norm.detach().cpu().numpy()
    A_np = A_np + 1e-8 * np.eye(A_np.shape[0])
    vals, vecs = eigh(A_np)
    desc_idx = np.argsort(vals)[::-1]
    vals_top = vals[desc_idx[:top_k]]
    vecs_top = vecs[:, desc_idx[:top_k]]
    A_hat = vecs_top @ np.diag(vals_top) @ vecs_top.T
    return torch.from_numpy(A_hat).float().to(device)


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout_p=0.05):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout_p)
    def forward(self, x, A):
        x = self.dropout(x)
        x = torch.matmul(A, x)
        x = self.linear(x)
        return x

class HOIL(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3 * emb_dim, 48),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(48, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.ReLU()
        )
        self.fuse_proj = nn.Linear(16 + emb_dim, 1)
    def forward(self, vu, vs, vt):
        concat = torch.cat([vu, vs, vt], dim=-1)
        e1 = self.mlp(concat)
        e2 = vu * vs * vt
        fuse = torch.cat([e1, e2], dim=-1)
        pred = self.fuse_proj(fuse).squeeze(-1)
        return pred

class GMCL(nn.Module):
    def __init__(self, graph_builder, emb_dim, gcn_layers=2, dropout_p=0.05, use_cl=True, evd_top=32):
        super().__init__()
        self.gb = graph_builder
        self.use_cl = use_cl
        self.evd_top = evd_top
        self.embedding = nn.Embedding(graph_builder.total_nodes, emb_dim)
        self.gcn_main = nn.ModuleList([GCNLayer(emb_dim, emb_dim, dropout_p) for _ in range(gcn_layers)])
        if self.use_cl:
            self.gcn_aug = nn.ModuleList([GCNLayer(emb_dim, emb_dim, dropout_p) for _ in range(gcn_layers)])
        self.hoil = HOIL(emb_dim)
        self.emb_dim = emb_dim
        self.gcn_depth = gcn_layers

    def get_graph_emb(self, adj_mat, gcn_blocks):
        x = self.embedding.weight
        for layer in gcn_blocks:
            x = layer(x, adj_mat)
        return x

    def forward(self, A_main, A_aug, batch_u, batch_s, batch_t):
        emb_main = self.get_graph_emb(A_main, self.gcn_main)
        vu = emb_main[self.gb.off_u_global + batch_u]
        vs = emb_main[self.gb.off_s_global + batch_s]
        vt = emb_main[self.gb.off_t_global + batch_t]
        pred_qos = self.hoil(vu, vs, vt)

        cl_loss = torch.tensor(0.0, device=device)
        if self.use_cl:
            emb_aug = self.get_graph_emb(A_aug, self.gcn_aug)
            tau = 0.1
            v_batch = emb_main[self.gb.off_u_global + batch_u]
            g_batch = emb_aug[self.gb.off_u_global + batch_u]
            sim_matrix = torch.matmul(v_batch, g_batch.T) / tau
            pos_sim = torch.diag(sim_matrix)
            exp_pos = torch.exp(torch.clamp(pos_sim, -20, 20))
            exp_all = torch.exp(torch.clamp(sim_matrix, -20)).sum(dim=1)
            info_nce = -torch.mean(torch.log(exp_pos / (exp_all + 1e-8)))
            cl_loss = info_nce
        return pred_qos, cl_loss



def compute_metrics(pred_norm, true_norm, raw=False):
    if raw:
        pred = inverse_logistic(pred_norm.detach().cpu().numpy())
        true = inverse_logistic(true_norm.detach().cpu())
    else:
        pred = pred_norm.detach().cpu().numpy()
        true = true_norm.detach().cpu().numpy()
    abs_err = np.abs(pred - true)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(abs_err ** 2)))
    return mae, rmse

def train_epoch(model, A_main, A_aug, train_data, batch_size, beta_cl, lamb_l2, optimizer):
    model.train()
    total_loss = 0.0
    shuffle_idx = torch.randperm(len(train_data))
    train_shuffle = train_data[shuffle_idx]
    for start in tqdm(range(0, len(train_shuffle), batch_size), desc="训练批次"):
        batch = train_shuffle[start:start + batch_size]
        bu = batch[:, 0].long()
        bs = batch[:, 1].long()
        bt = batch[:, 2].long()
        b_q_true = batch[:, 3]
        pred, cl_loss = model(A_main, A_aug, bu, bs, bt)
        l1_loss = torch.mean(torch.abs(pred - b_q_true))
        l2_reg = sum(torch.sum(p ** 2) for p in model.parameters())
        full_loss = l1_loss + beta_cl * cl_loss + lamb_l2 * l2_reg
        optimizer.zero_grad()
        full_loss.backward()
        optimizer.step()
        total_loss += full_loss.item() * len(batch)
    return total_loss / len(train_shuffle)

def eval_model(model, A_main, A_aug, eval_data):
    model.eval()
    with torch.no_grad():
        bu = eval_data[:, 0].long()
        bs = eval_data[:, 1].long()
        bt = eval_data[:, 2].long()
        b_q_true = eval_data[:, 3]
        pred, _ = model(A_main, A_aug, bu, bs, bt)
        mae_norm, rmse_norm = compute_metrics(pred, b_q_true, raw=False)
        mae_raw, rmse_raw = compute_metrics(pred, b_q_true, raw=True)
    return mae_norm, rmse_norm, mae_raw, rmse_raw


def grid_search(gb, A_main, A_aug, train_data, val_data, epoch=15):
    param_grid = {
        "emb_dim": [8, 16, 32],
        "beta_cl": [0.0001, 0.001, 0.01],
        "lamb_l2": [1e-4, 1e-3],
        "dropout": [0.05, 0.1]
    }
    best_rmse = float("inf")
    best_param = None
    log_records = []
    for emb, beta, lamb, dp in product(param_grid["emb_dim"], param_grid["beta_cl"], param_grid["lamb_l2"], param_grid["dropout"]):
        print(f"\n==== 当前超参 emb={emb}, β={beta}, λ={lamb}, dp={dp} ====")

        tmp_model = GMCL(graph_builder=gb, emb_dim=emb, gcn_layers=2, dropout_p=dp, use_cl=True).to(device)
        opt = optim.Adam(tmp_model.parameters(), lr=1e-3)
        best_val_this_round = float("inf")
        for e in range(epoch):
            loss = train_epoch(tmp_model, A_main, A_aug, train_data, 1024, beta, lamb, opt)
            _, val_rmse, _, _ = eval_model(tmp_model, A_main, A_aug, val_data)
            if val_rmse < best_val_this_round:
                best_val_this_round = val_rmse
            print(f"Epoch{e+1} loss:{loss:.4f} 验证RMSE:{val_rmse:.4f}")
        log_records.append({
            "emb_dim": emb,
            "beta_cl": beta,
            "lamb_l2": lamb,
            "dropout": dp,
            "best_val_rmse_norm": best_val_this_round
        })


        if best_val_this_round < best_rmse:
            best_rmse = best_val_this_round
            best_param = {"emb_dim": emb, "beta_cl": beta, "lamb_l2": lamb, "dropout": dp}
    log_df = pd.DataFrame(log_records)
    log_df.to_csv(f"{output_dir}/grid_search_log.csv", index=False, encoding="utf-8-sig")
    print(f"\n网格搜索完成，最优参数：{best_param}，最优验证RMSE：{best_rmse:.6f}")
    return best_param, log_df



if __name__ == "__main__":
    train_d, val_d, test_d, m_user, n_svc, k_time, _, _, _ = load_all_datasets()
    print(f"数据集规模：用户{m_user} | 服务{n_svc} | 时间片{k_time}")
    print(f"训练样本{len(train_d)} | 验证样本{len(val_d)} | 测试样本{len(test_d)}")

    graph_builder = GraphBuilder(m_user, n_svc, k_time)
    A_original = graph_builder.build_norm_adj(train_d)
    A_enhance = evd_aug_adj(A_original, top_k=32)

    best_hp, grid_log = grid_search(graph_builder, A_original, A_enhance, train_d, val_d, epoch=15)

    final_model = GMCL(
        graph_builder=graph_builder,
        emb_dim=best_hp["emb_dim"],
        gcn_layers=2,
        dropout_p=best_hp["dropout"],
        use_cl=True
    ).to(device)
    optimizer = optim.Adam(final_model.parameters(), lr=1e-3)
    total_train_epoch = 50
    for ep in range(total_train_epoch):
        train_loss = train_epoch(final_model, A_original, A_enhance, train_d, 1024, best_hp["beta_cl"], best_hp["lamb_l2"], optimizer)
        mae_n, rmse_n, mae_r, rmse_r = eval_model(final_model, A_original, A_enhance, val_d)
        print(f"\n完整训练 Epoch {ep+1}/{total_train_epoch}")
        print(f"训练损失：{train_loss:.5f}")
        print(f"验证集(归一化) MAE:{mae_n:.5f} RMSE:{rmse_n:.5f}")
        print(f"验证集(原始QoS) MAE:{mae_r:.5f} RMSE:{rmse_r:.5f}")



    test_mae_n, test_rmse_n, test_mae_r, test_rmse_r = eval_model(final_model, A_original, A_enhance, test_d)
    print("\n==================== 测试集最终评估结果 ====================")
    print("Logistic归一化值域指标")
    print(f"MAE = {test_mae_n:.6f}, RMSE = {test_rmse_n:.6f}")
    print("原始响应时间真实指标")
    print(f"MAE = {test_mae_r:.6f}, RMSE = {test_rmse_r:.6f}")