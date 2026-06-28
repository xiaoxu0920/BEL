import math
import os
import numpy as np
import pandas as pd
from itertools import product
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")


train_file = "./data/qos_missing_data/T-drive-train.txt"
val_file = "./data/qos_missing_data/T-drive-val.txt"
test_file = "./data/qos_missing_data/T-drive-test.txt"



os.makedirs("./output", exist_ok=True)


def logistic_transform(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))

def inverse_logistic(x: float) -> float:
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return -np.log((1.0 / x) - 1.0)

def load_data(file_path: str):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"数据集文件不存在：{file_path}")
    df = pd.read_csv(file_path, header=None, names=["u", "s", "t", "q"])

    df = df.dropna()
    df = df[df["q"] >= 0]


    all_u = sorted(df["u"].unique())
    all_s = sorted(df["s"].unique())
    all_t = sorted(df["t"].unique())
    u2idx = {uid: idx for idx, uid in enumerate(all_u)}
    s2idx = {sid: idx for idx, sid in enumerate(all_s)}
    t2idx = {tid: idx for idx, tid in enumerate(all_t)}
    m = len(u2idx)
    n = len(s2idx)
    k = len(t2idx)

    obs_dict = {}
    user_inv = [[] for _ in range(m)]  
    for _, row in df.iterrows():
        u, s, t, q = row["u"], row["s"], row["t"], row["q"]
        i = u2idx[u]
        j = s2idx[s]
        t_idx = t2idx[t]
        q_norm = logistic_transform(q)
        obs_dict[(i, j, t_idx)] = q_norm
        if j not in user_inv[i]:
            user_inv[i].append(j)
    return obs_dict, user_inv, m, n, k, u2idx, s2idx, t2idx


class TMFModel:
    def __init__(self, m: int, n: int, k: int, d=25, lr=0.8, reg=0.001):
        self.m = m     
        self.n = n    
        self.k = k      
        self.d = d    
        self.lr = lr    
        self.reg = reg  

  
        self.q = np.random.normal(0, 0.1, (k, m))       
        self.v = np.random.normal(0, 0.1, (k, n))       
        self.U = np.random.normal(0, 0.1, (k, m, d))    
        self.S = np.random.normal(0, 0.1, (k, n, d))    
        self.Y = np.random.normal(0, 0.1, (k, n, d))    

    def predict_single(self, i: int, j: int, t: int, user_inv_i: list):

        bias_u = self.q[t, i]
        bias_s = self.v[t, j]
        u_vec = self.U[t, i].copy()


        len_i = len(user_inv_i)
        if len_i > 0:
            sqrt_len = math.sqrt(len_i)
            y_sum = np.sum(self.Y[t, user_inv_i], axis=0) / sqrt_len
            u_vec += y_sum
        pred = bias_u + bias_s + np.dot(u_vec, self.S[t, j])
        return pred

    def sgd_train(self, train_obs, user_inv, epochs=10):
        train_keys = list(train_obs.keys())
        for epoch in tqdm(range(epochs), desc="TMF SGD训练"):
            np.random.shuffle(train_keys)
            total_loss = 0.0
            for (i, j, t), r_true in train_keys:
                r_pred = self.predict_single(i, j, t, user_inv[i])
                err = r_true - r_pred
                total_loss += err ** 2

                len_i = len(user_inv[i])
                sqrt_len = math.sqrt(len_i) if len_i > 0 else 1.0
                y_sum = np.sum(self.Y[t, user_inv[i]], axis=0) / sqrt_len if len_i > 0 else 0



                grad_u = err * self.S[t, j] + self.reg * self.U[t, i]
                self.U[t, i] -= self.lr * grad_u



                u_adjust = self.U[t, i] + y_sum
                grad_s = err * u_adjust + self.reg * self.S[t, j]
                self.S[t, j] -= self.lr * grad_s


                for h in user_inv[i]:
                    grad_y = err * self.S[t, j] / sqrt_len + self.reg * self.Y[t, h]
                    self.Y[t, h] -= self.lr * grad_y



                grad_q = err + self.reg * self.q[t, i]
                self.q[t, i] -= self.lr * grad_q



                grad_v = err + self.reg * self.v[t, j]
                self.v[t, j] -= self.lr * grad_v
            avg_loss = total_loss / len(train_keys)
            print(f"Epoch {epoch+1}/{epochs} | 训练均方损失: {avg_loss:.6f}")
        return self

    def get_target_pred(self, obs_dict, user_inv):
        pred_dict = {}
        for (i, j, t), _ in obs_dict.items():
            pred_dict[(i, j, t)] = self.predict_single(i, j, t, user_inv[i])
        return pred_dict


def temporal_smooth_dict(pred_dict, m, n, k):
    pred_mat = np.zeros((m, n, k))
    for (i, j, t), val in pred_dict.items():
        pred_mat[i, j, t] = val

    smooth_mat = np.zeros_like(pred_mat)
    for i in range(m):
        for j in range(n):
            seq = pred_mat[i, j, :]
            for t in range(k):
                if t == 0:
                    smooth_mat[i, j, t] = (2 * seq[t] + seq[t+1]) / 3.0
                elif t == k - 1:
                    smooth_mat[i, j, t] = (2 * seq[t] + seq[t-1]) / 3.0
                else:
                    smooth_mat[i, j, t] = (seq[t-1] + 2 * seq[t] + seq[t+1]) / 4.0

    smooth_pred = {}
    for coord in pred_dict.keys():
        i, j, t = coord
        smooth_pred[coord] = smooth_mat[i, j, t]
    return smooth_pred


def calculate_metrics(obs_dict, pred_dict, restore_raw: bool = False):
    abs_err_sum = 0.0
    sq_err_sum = 0.0
    total = len(obs_dict)
    if total == 0:
        return 1e9, 1e9
    for coord, r_true in obs_dict.items():
        r_pred = pred_dict[coord]
        if restore_raw:
            r_true = inverse_logistic(r_true)
            r_pred = inverse_logistic(r_pred)
        err = r_true - r_pred
        abs_err_sum += abs(err)
        sq_err_sum += err ** 2
    mae = abs_err_sum / total
    rmse = np.sqrt(sq_err_sum / total)
    return round(mae, 6), round(rmse, 6)


def grid_search(train_obs, val_obs, train_user_inv, m, n, k, epochs=8):
    param_grid = {
        "d": [10, 20, 25, 30, 40],
        "lr": [0.1, 0.5, 0.8, 1.0],
        "reg": [0.0001, 0.001, 0.01]
    }
    best_rmse = float("inf")
    best_params = None
    grid_log = []
    print("========== 开始超参数网格搜索 ==========")
    for d, lr, reg in product(param_grid["d"], param_grid["lr"], param_grid["reg"]):
        print(f"\n当前参数 d={d}, lr={lr}, reg={reg}")
        model = TMFModel(m, n, k, d=d, lr=lr, reg=reg)
        model.sgd_train(train_obs, train_user_inv, epochs=epochs)


        val_pred_raw = model.get_target_pred(val_obs, train_user_inv)
        val_pred_smooth = temporal_smooth_dict(val_pred_raw, m, n, k)
        val_mae, val_rmse = calculate_metrics(val_obs, val_pred_smooth, restore_raw=False)
        grid_log.append({
            "d": d, "lr": lr, "reg": reg,
            "val_mae_norm": val_mae,
            "val_rmse_norm": val_rmse
        })
        print(f"验证集 MAE={val_mae}, RMSE={val_rmse}")
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_params = {"d": d, "lr": lr, "reg": reg}


    grid_df = pd.DataFrame(grid_log)
    grid_df.to_csv("./output/hyperparam_search_result.csv", index=False, encoding="utf-8")
    print(f"\n========== 网格搜索完成 ==========")
    print(f"最优超参数组合：{best_params}")
    print(f"验证集最优归一化RMSE：{best_rmse:.6f}")
    return best_params, grid_df



if __name__ == "__main__":

    print("加载训练集...")
    train_obs, train_inv, m, n, k, u2idx, s2idx, t2idx = load_data(train_file)
    print("加载验证集...")
    val_obs, val_inv, _, _, _, _, _, _ = load_data(val_file)
    print("加载测试集...")
    test_obs, test_inv, _, _, _, _, _, _ = load_data(test_file)

    print(f"\n数据集概况：用户={m}, 服务={n}, 时间片={k}")
    print(f"训练样本：{len(train_obs)} | 验证样本：{len(val_obs)} | 测试样本：{len(test_obs)}")


    best_params, grid_result = grid_search(train_obs, val_obs, train_inv, m, n, k, epochs=8)


    print("\n使用最优超参重新完整训练模型...")
    final_model = TMFModel(
        m=m, n=n, k=k,
        d=best_params["d"],
        lr=best_params["lr"],
        reg=best_params["reg"]
    )
    final_model.sgd_train(train_obs, train_inv, epochs=12)


    test_pred_raw = final_model.get_target_pred(test_obs, train_inv)
    test_pred_smooth = temporal_smooth_dict(test_pred_raw, m, n, k)


    mae_norm, rmse_norm = calculate_metrics(test_obs, test_pred_smooth, restore_raw=False)
    mae_raw, rmse_raw = calculate_metrics(test_obs, test_pred_smooth, restore_raw=True)

    print("\n==================== 测试集最终评估结果 ====================")
    print(f"归一化QoS指标（Logistic映射后）：")
    print(f"MAE = {mae_norm}, RMSE = {rmse_norm}")
    print(f"\n原始真实响应时间指标（逆Logistic还原）：")
    print(f"MAE = {mae_raw}, RMSE = {rmse_raw}")
