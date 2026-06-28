import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from itertools import product



def build_global_mapping(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"数据集文件不存在：{file_path}")
    df = pd.read_csv(file_path, header=None, names=["u", "s", "t", "q"])
    df = df.dropna(subset=["u", "s", "t", "q"])
    df = df[df["q"] >= 0.0]

    df["u"] = df["u"].astype(int)
    df["s"] = df["s"].astype(int)
    df["t"] = df["t"].astype(int)
    u_list = sorted(df["u"].unique())
    s_list = sorted(df["s"].unique())
    t_list = sorted(df["t"].unique())
    u2idx = {uid: idx for idx, uid in enumerate(u_list)}
    s2idx = {sid: idx for idx, sid in enumerate(s_list)}
    t2idx = {tid: idx for idx, tid in enumerate(t_list)}
    return u2idx, s2idx, t2idx

def read_data(file_path, u2idx, s2idx, t2idx):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"数据集文件不存在：{file_path}")
    df = pd.read_csv(file_path, header=None, names=["u", "s", "t", "q"])
    df = df.dropna(subset=["u", "s", "t", "q"])
    df = df[df["q"] >= 0.0]
    df["u"] = df["u"].astype(int)
    df["s"] = df["s"].astype(int)
    df["t"] = df["t"].astype(int)
    obs = {}
    for _, row in df.iterrows():
        u = row["u"]
        s = row["s"]
        t = row["t"]
        q = float(row["q"])
        i = u2idx[u]
        j = s2idx[s]
        k = t2idx[t]
        obs[(i, j, k)] = q
    m = len(u2idx)
    n = len(s2idx)
    tk = len(t2idx)
    return obs, m, n, tk

def load_all_split():
    u2idx, s2idx, t2idx = build_global_mapping(train_file)
    train_obs, m, n, tk = read_data(train_file, u2idx, s2idx)
    val_obs, _, _, _ = read_data(val_file, u2idx, s2idx)
    test_obs, _, _, _ = read_data(test_file, u2idx, s2idx)
    return train_obs, val_obs, test_obs, m, n, tk


def compute_eval(model, obs_dict):
    err_sum_abs = 0.0
    err_sum_sq = 0.0
    total = len(obs_dict)
    if total == 0:
        return 1e9, 1e9
    for (i, j, k), y_true in obs_dict.items():
        y_pred = model.predict(i, j, k)
        diff = y_true - y_pred
        err_sum_abs += abs(diff)
        err_sum_sq += diff ** 2
    mae = err_sum_abs / total
    rmse = np.sqrt(err_sum_sq / total)
    return round(mae, 6), round(rmse, 6)

class BNTucF:
    def __init__(
        self, m_user, n_svc, t_slot,
        P, Q, R,
        lam_g,    
        lam_f,    
        lam_b,   
        use_bias=True, use_adm=True
    ):

        self.m = m_user
        self.n = n_svc
        self.t = t_slot
        self.P = P
        self.Q = Q
        self.R = R

        self.lam_g = lam_g
        self.lam_f = lam_f
        self.lam_b = lam_b

        self.use_bias = use_bias
        self.use_adm = use_adm

        self.G = np.random.uniform(0.0, 0.04, (P, Q, R))
        self.U = np.random.uniform(0.0, 0.04, (m_user, P))
        self.S = np.random.uniform(0.0, 0.04, (n_svc, Q))
        self.T = np.random.uniform(0.0, 0.04, (t_slot, R))

        self.c = np.random.uniform(0.0, 0.04, m_user) if use_bias else np.zeros(m_user)
        self.d = np.random.uniform(0.0, 0.04, n_svc) if use_bias else np.zeros(n_svc)
        self.e = np.random.uniform(0.0, 0.04, t_slot) if use_bias else np.zeros(t_slot)

    def predict(self, i, j, k):
        inter = 0.0
        for p in range(self.P):
            for q in range(self.Q):
                for r in range(self.R):
                    inter += self.G[p,q,r] * self.U[i,p] * self.S[j,q] * self.T[k,r]
        bias = 0.0
        if self.use_bias:
            bias = self.c[i] + self.d[j] + self.e[k]
        return inter + self._clip_pred(bias + inter)

    def _clip_pred(self, val):
        return max(val, 1e-6)

    def update_G(self, obs):
        nom = np.zeros_like(self.G)
        den = np.zeros_like(self.G)
        for (i,j,k), y in obs.items():
            y_hat = self.predict(i,j,k)
            for p in range(self.P):
                for q in range(self.Q):
                    for r in range(self.R):
                        uvst = self.U[i,p] * self.S[j,q] * self.T[k,r]
                        nom[p,q,r] += y * uvst
                        den[p,q,r] += y_hat * uvst + self.lam_g * self.G[p,q,r]
        den = np.clip(den, 1e-8, np.inf)
        self.G = self.G * nom / den


    def update_U(self, obs):
        for i in range(self.m):
            sub = [(j,k,y) for (ii,j,k),y in obs.items() if ii == i]
            if len(sub) == 0:
                continue
            for p in range(self.P):
                nom = 0.0
                den = 0.0
                for j,k,y in sub:
                    y_hat = self.predict(i,j,k)
                    cross = 0.0
                    for q in range(self.Q):
                        for r in range(self.R):
                            cross += self.G[p,q,r] * self.S[j,q] * self.T[k,r]
                    nom += y * cross
                    den += y_hat * cross + self.lam_f * self.U[i,p]
                den = max(den, 1e-8)
                self.U[i,p] = self.U[i,p] * nom / den


    def update_S(self, obs):
        for j in range(self.n):
            sub = [(i,k,y) for (i,jj,k),y in obs.items() if jj == j]
            if len(sub) == 0:
                continue
            for q in range(self.Q):
                nom = 0.0
                den = 0.0
                for i,k,y in sub:
                    y_hat = self.predict(i,j,k)
                    cross = 0.0
                    for p in range(self.P):
                        for r in range(self.R):
                            cross += self.G[p,q,r] * self.U[i,p] * self.T[k,r]
                    nom += y * cross
                    den += y_hat * cross + self.lam_f * self.S[j,q]
                den = max(den, 1e-8)
                self.S[j,q] = self.S[j,q] * nom / den

    def update_T(self, obs):
        for k in range(self.t):
            sub = [(i,j,y) for (i,j,kk),y in obs.items() if kk == k]
            if len(sub) == 0:
                continue
            for r in range(self.R):
                nom = 0.0
                den = 0.0
                for i,j,y in sub:
                    y_hat = self.predict(i,j,k)
                    cross = 0.0
                    for p in range(self.P):
                        for q in range(self.Q):
                            cross += self.G[p,q,r] * self.U[i,p] * self.S[j,q]
                    nom += y * cross
                    den += y_hat * cross + self.lam_f * self.T[k,r]
                den = max(den, 1e-8)
                self.T[k,r] = self.T[k,r] * nom / den

    def update_c(self, obs):
        if not self.use_bias:
            return
        for i in range(self.m):
            sub = [(j,k,y) for (ii,j,k),y in obs.items() if ii == i]
            if len(sub) == 0:
                continue
            nom = sum(y for _,_,y in sub)
            den = 0.0
            for j,k,y in sub:
                y_hat = self.predict(i,j,k)
                den += y_hat
            den += self.lam_b * self.c[i]
            den = max(den, 1e-8)
            self.c[i] = self.c[i] * nom / den


    def update_d(self, obs):
        if not self.use_bias:
            return
        for j in range(self.n):
            sub = [(i,k,y) for (i,jj,k),y in obs.items() if jj == j]
            if len(sub) == 0:
                continue
            nom = sum(y for i,k,y in sub)
            den = 0.0
            for i,k,y in sub:
                y_hat = self.predict(i,j,k)
                den += y_hat
            den += self.lam_b * self.d[j]
            den = max(den, 1e-8)
            self.d[j] = self.d[j] * nom / den


    def update_e(self, obs):
        if not self.use_bias:
            return
        for k in range(self.t):
            sub = [(i,j,y) for (i,j,kk),y in obs.items() if kk == k]
            if len(sub) == 0:
                continue
            nom = sum(y for i,j,y in sub)
            den = 0.0
            for i,j,y in sub:
                y_hat = self.predict(i,j,k)
                den += y_hat
            den += self.lam_b * self.e[k]
            den = max(den, 1e-8)
            self.e[k] = self.e[k] * nom / den

    def train_epoch(self, train_obs):
        if self.use_adm:
            self.update_G(train_obs)
            self.update_U(train_obs)
            self.update_S(train_obs)
            self.update_T(train_obs)
            self.update_c(train_obs)
            self.update_d(train_obs)
            self.update_e(train_obs)
        else:
            self.update_G(train_obs)
            self.update_U(train_obs)
            self.update_S(train_obs)
            self.update_T(train_obs)


def grid_search(train_obs, val_obs, m, n, tk, max_epoch=20, tol=1e-5):
    param_grid = {
        "rank": [(5,5,5), (10,5,5), (5,10,5), (5,5,10), (10,10,10)],
        "lam_g": [1e-4, 1e-3],
        "lam_f": [1e-3, 1e-2],
        "lam_b": [1e-3, 1e-2]
    }
    best_rmse = float("inf")
    best_param = None
    log_records = []
    for rank_tuple, lg, lf, lb in product(param_grid["rank"], param_grid["lam_g"], param_grid["lam_f"], param_grid["lam_b"]):
        P, Q, R = rank_tuple
        print(f"\n========== 当前超参 rank={rank_tuple}, λg={lg}, λf={lf}, λb={lb} ==========")
        model = BNTucF(m, n, tk, P, Q, R, lam_g=lg, lam_f=lf, lam_b=lb)
        best_val_rmse = float("inf")
        prev_rmse = float("inf")
        for e in range(max_epoch):
            model.train_epoch(train_obs)
            val_mae, val_rmse = compute_eval(model, val_obs)

            if abs(val_rmse - prev_rmse) < tol:
                print(f"迭代{e+1} 满足收敛阈值，提前终止本轮训练")
                break
            prev_rmse = val_rmse
            print(f"Epoch {e+1:2d} | 验证MAE={val_mae:.5f} | 验证RMSE={val_rmse:.5f}")
        if best_val_rmse < best_rmse:
            best_val_rmse = val_rmse
        log_records.append({
            "P": P, "Q": Q, "R": R,
            "lam_g": lg, "lam_f": lf, "lam_b": lb,
            "best_val_rmse": best_val_rmse
        })
        if best_val_rmse < best_rmse:
            best_rmse = best_val_rmse
            best_param = {"P": P, "Q": Q, "R": R, "lam_g": lg, "lam_f": lf, "lam_b": lb}

    log_df = pd.DataFrame(log_records)
    log_df.to_csv(f"{output_dir}/grid_search_log.csv", index=False, encoding="utf-8-sig")
    print(f"\n网格搜索全部完成！最优参数：{best_param}，最优验证RMSE={best_rmse:.6f}")
    return best_param, log_df


train_file = "./data/qos_missing_data/T-drive-train.txt"
val_file = "./data/qos_missing_data/T-drive-val.txt"
test_file = "./data/qos_missing_data/T-drive-test.txt"
output_dir = "./output_bntucf"

os.makedirs(output_dir, exist_ok=True)


if __name__ == "__main__":
    train_obs, val_obs, test_obs, m_user, n_svc, t_num = load_all_split()
    print("="*60)
    print(f"数据集统计：用户={m_user}, 服务={n_svc}, 时间片={t_num}")
    print(f"训练样本量：{len(train_obs)} | 验证样本量：{len(val_obs)} | 测试样本量：{len(test_obs)}")
    print("="*60)

    best_hp, grid_log = grid_search(train_obs, val_obs, m_user, n_svc, t_num, max_epoch=20, tol=1e-5)

    P_opt = best_hp["P"]
    Q_opt = best_hp["Q"]
    R_opt = best_hp["R"]
    lg_opt = best_hp["lam_g"]
    lf_opt = best_hp["lam_f"]
    lb_opt = best_hp["lam_b"]

    final_model = BNTucF(
        m_user=m_user,
        n_svc=n_svc,
        t_slot=t_num,
        P=P_opt, Q=Q_opt, R=R_opt,
        lam_g=lg_opt,
        lam_f=lf_opt,
        lam_b=lb_opt,
        use_bias=True,
        use_adm=True
    )
    total_epoch = 50
    tol = 1e-5
    prev_val_rmse = float("inf")
    print("\n开始完整训练模型：")
    for ep in range(total_epoch):
        final_model.train_epoch(train_obs)
        val_mae, val_rmse = compute_eval(final_model, val_obs)
        print(f"\n训练轮次 {ep+1}/{total_epoch}")
        print(f"验证集 MAE = {val_mae:.5f}, RMSE = {val_rmse:.5f}")
        if abs(val_rmse - prev_val_rmse) < tol:
            print("检测到收敛，提前停止训练！")
            break
        prev_val_rmse = val_rmse

    test_mae, test_rmse = compute_eval(final_model, test_obs)
    print("\n" + "="*50)
    print("【测试集最终预测指标】")
    print(f"MAE  = {test_mae:.6f}")
    print(f"RMSE = {test_rmse:.6f}")
    print("="*50)