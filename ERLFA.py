import os
import time
import math
import numpy as np
import pandas as pd
from itertools import product
from tqdm import tqdm



def set_seed(seed=42):
    np.random.seed(seed)
set_seed(42)


train_file = "./data/qos_missing_data/T-drive-train.txt"
val_file = "./data/qos_missing_data/T-drive-val.txt"
test_file = "./data/qos_missing_data/T-drive-test.txt"
output_dir = "./output_erlfa"
os.makedirs(output_dir, exist_ok=True)


class IDMapper:
    def __init__(self):
        self.u_map = dict()    
        self.s_map = dict()    
        self.t_map = dict()  

    def get_u(self, raw_u):
        if raw_u not in self.u_map:
            self.u_map[raw_u] = len(self.u_map)
        return self.u_map[raw_u]

    def get_s(self, raw_s):
        if raw_s not in self.s_map:
            self.s_map[raw_s] = len(self.s_map)
        return self.s_map[raw_s]

    def get_t(self, raw_t):
        if raw_t not in self.t_map:
            self.t_map[raw_t] = len(self.t_map)
        return self.t_map[raw_t]


def load_data(filepath, mapper, is_train=True):
    data = []
    if not os.path.exists(filepath):
        print(f"文件缺失: {filepath}")
        return data
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.replace(",", " ").split()
            if len(parts) < 4:
                continue
            try:
                raw_u = int(parts[0])
                raw_s = int(parts[1])
                raw_t = int(parts[2])
                qos = float(parts[3])
                if qos < 0:
                    continue
                if is_train:
                    u = mapper.get_u(raw_u)
                    s = mapper.get_s(raw_s)
                    t = mapper.get_t(raw_t)
                else:
                    if raw_u not in mapper.u_map or raw_s not in mapper.s_map or raw_t not in mapper.t_map:
                        continue
                    u = mapper.u_map[raw_u]
                    s = mapper.s_map[raw_s]
                    t = mapper.t_map[raw_t]
                data.append((u, s, qos))  
            except ValueError:
                continue
    return data


class ERLFA:
    def __init__(self, num_users, num_items, f_dim=20, lr=0.01, lambda_1=1e-3, lambda_2=1e-2, method="FOBOS", L=1.0):
        self.M = num_users
        self.N = num_items
        self.f = f_dim
        self.gamma = lr       
        self.l1 = lambda_1     
        self.l2 = lambda_2     
        self.L = L            
        self.method = method

  
  
        self.P = np.random.normal(0, 0.05, (self.M, self.N))
        self.P = np.random.normal(0, 0.05, (self.M, self.f))
        self.Q = np.random.normal(0, 0.05, (self.N, self.f))

    def predict(self, u, i):
        pred = np.dot(self.P[u], self.Q[i])
        return np.clip(pred, 1e-3, 1000)  

    def calc_loss(self, data):
        mse_sum = 0.0
        for u, i, r in data:
            r_hat = self.predict(u, i)
            mse_sum += (r - r_hat) ** 2
        mse = mse_sum / len(data)
        l1_p = np.sum(np.abs(self.P))
        l1_q = np.sum(np.abs(self.Q))
        l2_p = np.sum(np.square(self.P))
        l2_q = np.sum(np.square(self.Q))
        full_loss = mse + self.l1*(l1_p + l1_q) + self.l2*(l2_p + l2_q)
        return full_loss, mse

    def evaluate(self, data):
        if len(data) == 0:
            return float("inf"), float("inf")
        abs_err = 0.0
        sq_err = 0.0
        for u, i, r in data:
            r_hat = self.predict(u, i)
            abs_err += abs(r - r_hat)
            sq_err += (r - r_hat) ** 2
        mae = abs_err / len(data)
        rmse = math.sqrt(sq_err / len(data))
        return mae, rmse

    def fobos_update(self, u, i, e_ui):
        p_old = self.P[u].copy()
        q_old = self.Q[i].copy()


        p_half = p_old + self.gamma * e_ui * q_old
        q_half = q_old + self.gamma * e_ui * p_old
        threshold = self.gamma * self.l1
        scale = 1.0 / (1.0 + self.gamma * self.l2)


        self.P[u] = np.where(p_half > threshold, scale*(p_half-threshold),
                    np.where(p_half < -threshold, scale*(p_half+threshold), 0.0))
        self.Q[i] = np.where(q_half > threshold, scale*(q_half-threshold),
                    np.where(q_half < -threshold, scale*(q_half+threshold), 0.0))

    def spgd_update(self, u, i, e_ui):
        p_old = self.P[u].copy()
        q_old = self.Q[i].copy()
        threshold = self.l1 / self.L


        z = p_old + (self.gamma / self.L) * e_ui * q_old - (self.gamma * self.l2 / self.L) * p_old
        y = q_old + (self.gamma / self.L) * e_ui * p_old - (self.gamma * self.l2 / self.L) * q_old


        self.P[u] = np.where(z > threshold, z - threshold,
                    np.where(z < -threshold, z + threshold, 0.0))
        self.Q[i] = np.where(y > threshold, y - threshold,
                    np.where(y < -threshold, y + threshold, 0.0))

    def train_epoch(self, train_data):
        shuffled = train_data.copy()
        np.random.shuffle(shuffled)
        total_loss = 0.0
        for u, i, r in shuffled:
            r_hat = self.predict(u, i)
            e_ui = r - r_hat
            if np.isnan(e_ui) or np.isinf(e_ui):
                continue
            if self.method == "FOBOS":
                self.fobos_update(u, i, e_ui)
            elif self.method == "SPGD":
                self.spgd_update(u, i, e_ui)
        full_loss, _ = self.calc_loss(train_data)
        return full_loss


def grid_search(train_path, val_path, test_path):
    mapper = IDMapper()
    train_data = load_data(train_path, mapper, True)
    val_data = load_data(val_path, mapper, False)
    test_data = load_data(test_path, mapper, False)
    M = len(mapper.u_map)
    N = len(mapper.s_map)
    print(f"用户数{M} 服务数{N} | 训练{len(train_data)} 验证{len(val_data)} 测试{len(test_data)}")
    if len(train_data) == 0:
        print("训练集为空，终止实验")
        return None, None


    param_grid = {
        "f_dim": [10, 20],
        "lr": [0.001, 0.005, 0.01],
        "lambda_1": [0, 1e-4, 1e-3, 1e-2], 
        "lambda_2": [1e-3, 1e-2],
        "method": ["FOBOS", "SPGD"],
        "L": [1.0]
    }
    keys, vals = zip(*param_grid.items())
    exp_list = [dict(zip(keys, v)) for v in product(*vals)]
    log = []
    best_rmse = float("inf")
    best_cfg = None
    best_weight = None
    max_epoch = 1000
    tol = 1e-7
    patience = 5

    print(f"超参组合总数:{len(exp_list)}")
    for exp_idx, cfg in enumerate(exp_list):
        print(f"\n==== 实验{exp_idx+1} {cfg} ====")
        model = ERLFA(M, N, f_dim=cfg["f_dim"], lr=cfg["lr"],
                      lambda_1=cfg["lambda_1"], lambda_2=cfg["lambda_2"],
                      method=cfg["method"], L=cfg["L"])
        best_run_rmse = float("inf")
        pre_rmse = float("inf")
        stop_flag = False
        for ep in range(max_epoch):
            loss = model.train_epoch(train_data)
            val_mae, val_rmse = model.evaluate(val_data)


            if abs(val_rmse - pre_rmse) < tol:
                stop_flag = True
            if val_rmse < best_run_rmse:
                best_run_rmse = val_rmse
            pre_rmse = val_rmse
            if stop_flag:
                print(f"Epoch{ep+1} 达到收敛阈值，提前终止")
                break
            if (ep+1) % 200 == 0:
                print(f"Epoch{ep+1} loss={loss:.4f} val_RMSE={val_rmse:.5f}")
        log.append({**cfg, "best_val_rmse": best_run_rmse})
        if best_run_rmse < best_rmse:
            best_rmse = best_run_rmse
            best_cfg = cfg
            best_weight = {"P": model.P.copy(), "Q": model.Q}


    log_df = pd.DataFrame(log)
    log_df.to_csv(f"{output_dir}/erlfa_grid_log.csv", index=False, encoding="utf-8-sig")
    print(f"\n网格搜索完成，最优参数{best_cfg}，最优验证RMSE={best_rmse:.6f}")


    final = ERLFA(M, N, f_dim=best_cfg["f_dim"], lr=best_cfg["lr"],
                  lambda_1=best_cfg["lambda_1"], lambda_2=best_cfg["lambda_2"],
                  method=best_cfg["method"], L=best_cfg["L"])
    final.P = best_weight["P"]
    final.Q = best_weight["Q"]
    test_mae, test_rmse = final.evaluate(test_data)
    print(f"\n【测试集结果】MAE={test_mae:.6f} RMSE={test_rmse:.6f}")
    return best_cfg, log_df


def gen_sample_data():
    os.makedirs("./data/qos_missing_data", exist_ok=True)
    paths = [train_file, val_file, test_file]
    for fp in paths:
        if os.path.exists(fp):
            continue
        with open(fp, "w", encoding="utf-8") as f:
            for _ in range(600):
                u = np.random.randint(1, 200)
                s = np.random.randint(1, 80)
                t = np.random.randint(1, 30)
                q = np.random.uniform(2, 80)
                f.write(f"{u},{s},{t},{q:.3f}\n")

if __name__ == "__main__":
    gen_sample_data()
    grid_search(train_file, val_file, test_file)