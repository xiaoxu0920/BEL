import os
import random
import numpy as np
import pandas as pd
from itertools import product



def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
set_seed(42)


train_file = "./data/qos_missing_data/T-drive-train.txt"
val_file = "./data/qos_missing_data/T-drive-val.txt"
test_file = "./data/qos_missing_data/T-drive-test.txt"
output_dir = "./output_acelf"
os.makedirs(output_dir, exist_ok=True)


class DatasetIDMapper:
    def __init__(self):
        self.user_to_idx = {}
        self.service_to_idx = {}
        self.time_to_idx = {}

    def fit_u(self, raw_u):
        if raw_u not in self.user_to_idx:
            self.user_to_idx[raw_u] = len(self.user_to_idx)
        return self.user_to_idx[raw_u]

    def fit_s(self, raw_s):
        if raw_s not in self.service_to_idx:
            self.service_to_idx[raw_s] = len(self.service_to_idx)
        return self.service_to_idx[raw_s]

    def fit_t(self, raw_t):
        if raw_t not in self.time_to_idx:
            self.time_to_idx[raw_t] = len(self.time_to_idx)
        return self.time_to_idx[raw_t]


def log_norm(q_val):
    """论文对数预处理缓解QoS长尾分布"""
    q_clamp = np.clip(q_val, 1e-6, 1e4)
    return np.log1p(q_clamp)

def inv_log_norm(norm_q):
    """修复exp数值溢出，限制输入范围"""
    norm_clamp = np.clip(norm_q, 0, 12)
    return np.exp(norm_clamp) - 1 


def load_qos_data(file_path, mapper, is_train=True):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在：{file_path}")
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            line = line.replace(",", " ")
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                raw_u = int(parts[0])
                raw_s = int(parts[1])
                raw_t = int(parts[2])
                q_raw = float(parts[3])
                if q_raw < 0:
                    continue
                q_norm = log_norm(q_raw)
                if is_train:
                    u = mapper.fit_u(raw_u)
                    s = mapper.fit_s(raw_s)
                    t = mapper.fit_t(raw_t)
                else:
                    if raw_u not in mapper.user_to_idx or raw_s not in mapper.service_to_idx or raw_t not in mapper.time_to_idx:
                        continue
                    u = mapper.user_to_idx[raw_u]
                    s = mapper.service_to_idx[raw_s]
                    t = mapper.time_to_idx[raw_t]
                data.append((u, s, t, q_norm))
            except ValueError:
                continue
    return data

def preprocess_splits(train_p, val_p, test_p):
    mapper = DatasetIDMapper()
    train_data = load_qos_data(train_p, mapper, is_train=True)
    val_data = load_qos_data(val_p, mapper, is_train=False)
    test_data = load_qos_data(test_p, mapper, is_train=False) # 同步修正此处
    M = len(mapper.user_to_idx)
    N = len(mapper.service_to_idx)
    T = len(mapper.time_to_idx)
    print(f"数据集规模：用户{M} | 服务{N} | 时间片{T}")
    print(f"训练样本:{len(train_data)} 验证样本:{len(val_data)} 测试样本:{len(test_data)}")
    return train_data, val_data, test_data, M, N, T

class ACELF:
    def __init__(
        self, num_users, num_services, latent_dim,
        lr, lambda_p, lambda_q, init_lambda_g,
        Kp, Ki, Kd, lambda_min=5e-3, lambda_max=0.5
    ):
        self.M = num_users   
        self.N = num_services 
        self.d = latent_dim   
        self.lr = lr
        self.lp = lambda_p
        self.lq = lambda_q
        self.lg = init_lambda_g
        self.lg_min = lambda_min
        self.lg_max = lambda_max


        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd


        self.e_k2 = 0.0
        self.e_k1 = 0.0
        self.e_k0 = 0.0


        self.P = np.random.uniform(-0.05, 0.05, (self.M, self.d))
        self.Q = np.random.uniform(-0.05, 0.05, (self.N, self.d))
        self.G = np.random.uniform(-0.05, 0.05, (self.d, self.d))
        self.mu = 0.0
        self.b = np.zeros(self.M)
        self.c = np.zeros(self.N)

    def predict(self, u, s):
        inter = np.dot(self.P[u], np.dot(self.G, self.Q[s]))
        pred = self.mu + self.b[u] + self.c[s] + inter
        return np.clip(pred, 1e-6, 20.0)

    def calc_full_loss(self, data):
        if len(data) == 0:
            return float("inf"), float("inf")
        mse_sum = 0.0
        for u, s, t, r_true in data:
            r_hat = self.predict(u, s)
            mse_sum += (r_true - r_hat) ** 2
        mse_avg = mse_sum / len(data)

        reg_p = 0.5 * self.lp * np.sum(np.square(self.P))
        reg_q = 0.5 * self.lq * np.sum(np.square(self.Q))
        reg_g = 0.5 * self.lg * np.sum(np.square(self.G))
        total_loss = mse_avg + reg_p + reg_q + reg_g
        Jk = total_loss
        return total_loss, Jk

    def calc_metrics(self, data):
        abs_err_sum = 0.0
        sq_err_sum = 0.0
        cnt = len(data)
        if cnt == 0:
            return 1e9, 1e9, 1e9
        for u, s, t, rn in data:
            rp = self.predict(u, s)
            r_true = inv_log_norm(rn)
            r_pred = inv_log_norm(rp)
            diff = r_true - r_pred
            abs_err_sum += abs(diff)
            sq_err_sum += diff ** 2
        mae = abs_err_sum / cnt
        mse = sq_err_sum / cnt
        rmse = np.sqrt(mse)
        return mae, rmse, mse 
    def train_single_sample(self, u, s, r_true):
        r_hat = self.predict(u, s)
        e = r_true - r_hat


        Pu = self.P[u].copy()
        Qs = self.Q[s].copy()
        G_old = self.G.copy()
        bu_old = self.b[u]
        cs_old = self.c[s]


        grad_p = -e * np.dot(G_old, Qs) + self.lp * Pu
        grad_q = -e * np.dot(G_old.T, Pu) + self.lq * Qs
        grad_g = -e * np.outer(Pu, Qs) + self.lg * G_old
        grad_b = -e
        grad_c = -e
        grad_mu = -e 


        grad_p = np.clip(grad_p, -1.0, 1.0)
        grad_q = np.clip(grad_q, -1.0, 1.0)
        grad_g = np.clip(grad_g, -1.0, 1.0)


        self.P[u] -= self.lr * grad_p
        self.Q[s] -= self.lr * grad_q
        self.G -= self.lr * grad_g
        self.b[u] -= self.lr * grad_b
        self.c[s] -= self.lr * grad_c
        self.mu -= self.lr * grad_mu

    def train_epoch(self, train_data):
        random.shuffle(train_data)
        for u, s, t, q in train_data:
            self.train_single_sample(u, s, q)

    def update_pid_lambda_g(self, Jk, epoch):
        J_star = 0.0
        e0 = J_star - Jk
        if epoch == 1:
            self.e_k2 = e0
            self.e_k1 = e0
            self.e_k0 = e0
        else:
            self.e_k2 = self.e_k1
            self.e_k1 = self.e_k0
            self.e_k0 = e0
        delta_lg = self.Kp * (self.e_k0 - self.e_k1) + self.Ki * self.e_k0 + self.Kd * (self.e_k0 - 2 * self.e_k1 + self.e_k2)
        self.lg += delta_lg

        self.lg = np.clip(self.lg, self.lg_min, self.lg_max)


def grid_search_acelf(train_d, val_d, test_d, M, N, max_epoch=15, early_stop_pat=5):
    param_grid = {
        "latent_dim": [10, 20],
        "lr": [0.001, 0.005],
        "lp_lq": [0.01, 0.05],
        "Kp": [0.01, 0.05],
        "Ki": [0.001, 0.01, 0.05],
        "Kd": [0.001, 0.01, 0.05]
    }
    grid_log = []
    best_rmse = float("inf")
    best_config = None
    best_weights = None
    keys, value_lists = zip(*param_grid.items())
    exp_combs = [dict(zip(keys, v)) for v in product(*value_lists)]
    print(f"总超参组合数量：{len(exp_combs)}")

    for exp_idx, cfg in enumerate(exp_combs):
        print(f"\n===== 实验 {exp_idx+1}/{len(exp_combs)} 配置：{cfg} =====")
        model = ACELF(
            num_users=M, num_services=N, latent_dim=cfg["latent_dim"],
            lr=cfg["lp_lq"], lambda_p=cfg["lp_lq"], lambda_q=cfg["lp_lq"],
            init_lambda_g=0.05, Kp=cfg["Kp"], Ki=cfg["Ki"], Kd=cfg["Kd"]
        )
        min_val_rmse = float("inf")
        no_improve_cnt = 0
        final_lg = 0.0
        for ep in range(1, max_epoch + 1):
            model.train_epoch(train_d)
            _, J_val = model.calc_full_loss(val_d)
            val_mae, val_rmse, val_mse = model.calc_metrics(val_d)
            model.update_pid_lambda_g(J_val, ep)
            final_lg = model.lg

            if val_rmse < min_val_rmse:
                min_val_rmse = val_rmse
                no_improve_cnt = 0
            else:
                no_improve_cnt += 1
                if no_improve_cnt >= early_stop_pat:
                    print(f"第{ep}轮触发早停")
                    break
            print(f"Epoch{ep} 验证RMSE={val_rmse:.5f} 当前λG={final_lg:.4f}")

        grid_log.append({
            **cfg, "best_val_rmse": min_val_rmse, "final_lambda_g": final_lg
        })

        if min_val_rmse < best_rmse:
            best_rmse = min_val_rmse
            best_config = cfg
            best_weights = {
                "P": model.P.copy(), "Q": model.Q.copy(), "G": model.G.copy(),
                "mu": model.mu, "b": model.b.copy(), "c": model.c.copy(), "lg": model.lg
            }

    log_df = pd.DataFrame(grid_log)
    log_df.to_csv(f"{output_dir}/acelf_grid_log.csv", index=False, encoding="utf-8-sig")
    print(f"\n网格搜索完成！最优参数：{best_config}，最优验证RMSE={best_rmse:.5f}")

    final_model = ACELF(
        M, N, best_config["latent_dim"], best_config["lr"],
        best_config["lp_lq"], best_config["lp_lq"],
        init_lambda_g=best_weights["lg"],
        Kp=best_config["Kp"], Ki=best_config["Ki"], Kd=best_config["Kd"]
    )
    final_model.P = best_weights["P"]
    final_model.Q = best_weights["Q"]
    final_model.G = best_weights["G"]
    final_model.mu = best_weights["mu"]
    final_model.b = best_weights["b"]
    final_model.c = best_weights["c"]

    test_mae, test_rmse, test_mse = final_model.calc_metrics(test_d)
    print("\n==================== 测试集最终指标 ====================")
    print(f"MAE  = {test_mae:.6f}")
    print(f"RMSE = {test_rmse:.6f}")
    print(f"MSE  = {test_mse:.6f}")
    return best_config, log_df, final_model


if __name__ == "__main__":
    train_data, val_data, test_data, M_users, N_svc, T_slot = preprocess_splits(train_file, val_file, test_file)
    best_cfg, log_data, acelf_final = grid_search_acelf(train_data, val_data, test_data, M_users, N_svc, max_epoch=10, early_stop_pat=3)