import numpy as np
from scipy.linalg import orth
from sklearn.metrics import normalized_mutual_info_score
from sklearn.cluster import KMeans
import os



def shrink(x, tau):
    return np.sign(x) * np.maximum(np.abs(x) - tau, 0.)

def generate_mbm_mask(shape, missing_ratio=0.5):
    U, S, T = shape
    Omega = np.ones(shape, dtype=bool)
    total_elem = U * S * T
    target_miss = int(total_elem * missing_ratio)
    miss_cnt = 0

    block_sizes = [(U//2, S//2, T//2), (S//2, T//2, 1), (T//2, 1, 1), (1,1,1)]
    for bsz in block_sizes:
        bu, bs, bt = bsz
        if miss_cnt >= target_miss:
            break
        max_try = 2000
        for _ in range(max_try):
            if miss_cnt >= target_miss:
                break
            su = np.random.randint(0, U - bu + 1) if bu>0 else 0
            ss = np.random.randint(0, S - bs + 1) if bs>0 else 0
            st = np.random.randint(0, T - bt + 1) if bt>0 else 0
            block = Omega[su:su+bu, ss:ss+bs, st:st+bt]
            add_miss = np.sum(block)
            if add_miss <= 0:
                continue
            if miss_cnt + add_miss > target_miss:
                need = target_miss - miss_cnt
                idx = np.argwhere(block)
                sel = idx[np.random.choice(len(idx), size=need, replace=False)]
                for (iu, isv, it) in sel:
                    Omega[su+iu, ss+isv, st+it] = False
                miss_cnt += need
            else:
                Omega[su:su+bu, ss:ss+bs, st:st+bt] = False
                miss_cnt += add_miss
    return Omega

def calc_rmse(X_pred, X_true, Omega):
    miss_idx = ~Omega
    pred_miss = X_pred[miss_idx]
    true_miss = X_true[miss_idx]
    return np.sqrt(np.mean((pred_miss - true_miss)**2))

def calc_mae(X_pred, X_true, Omega):
    miss_idx = ~Omega
    pred_miss = X_pred[miss_idx]
    true_miss = X_true[miss_idx]
    return np.mean(np.abs(pred_miss - true_miss))

def calc_nmi(feature, label, n_cluster):
    kmeans = KMeans(n_clusters=n_cluster, random_state=42)
    pred = kmeans.fit_predict(feature)
    return normalized_mutual_info_score(label, pred)

def save_tensor(tensor, save_path):
    U, S, T = tensor.shape
    flat = tensor.reshape(-1)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(f"{U},{S},{T}\n")
        np.savetxt(f, flat, fmt="%.6f")

def load_tensor(load_path):
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"文件不存在：{load_path}")
    with open(load_path, "r", encoding="utf-8") as f:
        shape_line = f.readline().strip()
        U, S, T = map(int, shape_line.split(","))
        flat_data = np.loadtxt(f)
    tensor = flat_data.reshape(U, S, T)
    return tensor, (U, S, T)


    
class TDVM_CP:
    def __init__(self, shape, R=None, lam=10, gamma=1, tol=1e-5, max_iter=500):
        """
        TDVM-CP 无监督特征提取+张量补全算法
        :param shape: 三维张量尺寸 (U用户, S服务, T时间)
        :param R: CP分解秩
        :param lam: CP权重L1正则系数
        :param gamma: ADMM惩罚系数
        :param tol: 收敛阈值
        :param max_iter: 最大迭代轮数
        """
        self.shape = shape
        self.U_dim, self.S_dim, self.T_dim = shape
        if R is None:
            min_dim = min(self.U_dim, self.S_dim, self.T_dim)
            self.R = max(2, min_dim // 2)
        else:
            self.R = R
        self.lam = lam
        self.gamma = gamma
        self.tol = tol
        self.max_iter = max_iter

    def outer_3(self, u1, u2, u3):
        return np.einsum('i,j,k->ijk', u1, u2, u3)

    def fit(self, T_obs, Omega):
        R = self.R
        U_dim, S_dim, T_dim = self.shape
        U1 = orth(np.random.randn(U_dim, R))
        U2 = orth(np.random.randn(S_dim, R))
        U3 = orth(np.random.randn(T_dim, R))
        d = np.random.randn(R)
        s = d.copy()
        y = np.zeros_like(d)
        X = T_obs.copy()

        for k in range(self.max_iter):
            d_old = d.copy()
            for r in range(R):
                res = X.copy()
                for j in range(R):
                    if j != r:
                        res -= d[j] * self.outer_3(U1[:,j], U2[:,j], U3[:,j])
                ur1, ur2, ur3 = U1[:, r], U2[:, r], U3[:, r]

                prod = np.einsum('ijk,j,k->i', res, ur2, ur3)
                ur1 = prod / (np.linalg.norm(prod) + 1e-8)
                U1[:, r] = ur1

                prod = np.einsum('ijk,i,k->j', res, ur1, ur3)
                ur2 = prod / (np.linalg.norm(prod) + 1e-8)
                U2[:, r] = ur2

                prod = np.einsum('ijk,i,j->k', res, ur1, ur2)
                ur3 = prod / (np.linalg.norm(prod) + 1e-8)
                U3[:, r] = ur3

                Q = (self.gamma * s[r] - y[r] + np.einsum('ijk,i,j,k', res, ur1, ur2, ur3)) / (1 + self.gamma)
                d[r] = shrink(Q, self.lam / (1 + self.gamma))

            M = U_dim
            sum_s = np.sum(s) - s
            denom = self.gamma * M**2 + 1 - 2 * M + M**2
            coeff_m = M**2 / denom
            coeff_sum = (M - 1) / denom
            s = coeff_m * (self.gamma * d + y) + coeff_sum * sum_s

            X_rec = np.zeros_like(X)
            for r in range(R):
                X_rec += d[r] * self.outer_3(U1[:, r], U2[:, r], U3[:, r])
            X = T_obs.copy()
            X[~Omega] = X_rec[~Omega]
            X = np.maximum(X, 0.)

            y += self.gamma * (d - s)
            err = np.linalg.norm(d - d_old) / (np.linalg.norm(d_old) + 1e-8)
            if err < self.tol:
                break

        self.d = d
        self.U_mat = [U1, U2, U3]
        self.X_rec = X
        return self.X_rec, self.d


def grid_search_tune(val_tensor_true, val_obs, val_omega, grid_params):
    """
    网格搜索最优超参，以验证集RMSE最小为选择标准，同步记录MAE
    :param val_tensor_true: 验证集完整真值张量
    :param val_obs: 带缺失观测验证张量
    :param val_omega: 验证集缺失掩码
    :param grid_params: 超参网格字典
    :return: 最优参数、最优验证RMSE、全部搜索记录
    """
    best_rmse = float("inf")
    best_params = None
    search_records = []
    shape = val_tensor_true.shape


    
    for R in grid_params["R_list"]:
        for lam in grid_params["lam_list"]:
            for max_iter in grid_params["iter_list"]:
                print(f"网格搜索 当前组合 R={R}, λ={lam}, max_iter={max_iter}")
                model = TDVM_CP(shape=shape, R=R, lam=lam, max_iter=max_iter)
                val_fill, _ = model.fit(val_obs, val_omega)
                current_rmse = calc_rmse(val_fill, val_tensor_true, val_omega)
                current_mae = calc_mae(val_fill, val_tensor_true, val_omega)
                search_records.append({
                    "R": R,
                    "lam": lam,
                    "max_iter": max_iter,
                    "val_rmse": current_rmse,
                    "val_mae": current_mae
                })

                
                if current_rmse < best_rmse:
                    best_rmse = current_rmse
                    best_params = {"R": R, "lam": lam, "max_iter": max_iter, "best_val_mae": current_mae}
                print(f"当前验证集 RMSE={current_rmse:.4f}, MAE={current_mae:.4f}")
    return best_params, best_rmse, search_records



if __name__ == "__main__":
    os.makedirs("./data/qos_missing_data", exist_ok=True)


    U, S, T = 200, 30, 50
    missing_rate = 0.5
    n_user_cluster = 5
    user_label = np.random.randint(0, n_user_cluster, size=U)


    T_full = np.zeros((U, S, T))
    for c in range(n_user_cluster):
        user_idx = np.where(user_label == c)[0]
        base = np.random.uniform(10, 100) + c * 12
        for u in user_idx:
            for s in range(S):
                sb = np.random.randn() * 3
                for t in range(T):
                    tb = np.sin(t / 8) * 4
                    T_full[u, s, t] = max(base + sb + tb + np.random.randn()*2, 1e-3)


    total = U
    train_U = int(total * 0.7)
    val_U = int(total * 0.2)
    test_U = total - train_U - val_U

    T_train_full = T_full[:train_U, :, :]
    T_val_full = T_full[train_U:train_U+val_U, :, :]
    T_test_full = T_full[train_U+val_U:, :, :]


    Omega_train = generate_mbm_mask(T_train_full.shape, missing_rate)
    Omega_val = generate_mbm_mask(T_val_full.shape, missing_rate)
    Omega_test = generate_mbm_mask(T_test_full.shape, missing_rate)

    T_train_obs = T_train_full.copy()
    T_train_obs[~Omega_train] = 0.
    T_val_obs = T_val_full.copy()
    T_val_obs[~Omega_val] = 0.
    T_test_obs = T_test_full.copy()
    T_test_obs[~Omega_test] = 0.

    # 保存至指定txt路径
    save_tensor(T_train_obs, train_file)
    save_tensor(T_val_obs, val_file)
    save_tensor(T_test_obs, test_file)
    print(f"数据集已保存至指定路径：\n{train_file}\n{val_file}\n{test_file}")


    train_obs, train_shape = load_tensor(train_file)
    val_obs, val_shape = load_tensor(val_file)
    test_obs, test_shape = load_tensor(test_file)


    train_true = T_train_full
    val_true = T_val_full
    test_true = T_test_full
    train_omega = Omega_train
    val_omega = Omega_val
    test_omega = Omega_test

    
    grid_search_config = {
        "R_list": [10, 15, 20],       # CP秩候选
        "lam_list": [5, 10, 15],      # L1正则λ候选
        "iter_list": [200, 300]       # 最大迭代数候选
    }
    print("\n===== 开始网格搜索超参调优 =====")
    best_hp, best_val_rmse, log = grid_search_tune(val_true, val_obs, val_omega, grid_search_config)
    print(f"网格搜索完成，最优参数：{best_hp}")
    print(f"最优验证集 RMSE={best_val_rmse:.4f}, MAE={best_hp['best_val_mae']:.4f}")


    print("\n===== 使用最优超参训练TDVM-CP =====")
    final_model = TDVM_CP(
        shape=train_shape,
        R=best_hp["R"],
        lam=best_hp["lam"],
        max_iter=best_hp["max_iter"]
    )
    train_fill, train_feat = final_model.fit(train_obs, train_omega)
    train_rmse = calc_rmse(train_fill, train_true, train_omega)
    train_mae = calc_mae(train_fill, train_true, train_omega)
    print(f"训练集填充 RMSE={train_rmse:.4f}, MAE={train_mae:.4f}")


    print("\n===== 测试集最终评估 =====")
    test_model = TDVM_CP(
        shape=test_shape,
        R=best_hp["R"],
        lam=best_hp["lam"],
        max_iter=best_hp["max_iter"]
    )
    test_fill, test_feat = test_model.fit(test_obs, test_omega)
    test_rmse = calc_rmse(test_fill, test_true, test_omega)
    test_mae = calc_mae(test_fill, test_true, test_omega)


    test_user_label = user_label[train_U+val_U:]
    feat_mat = np.tile(test_feat, (test_U, 1))
    test_nmi = calc_nmi(feat_mat, test_user_label, n_user_cluster)

    print(f"测试集填充RMSE: {test_rmse:.4f}")
    print(f"测试集填充MAE: {test_mae:.4f}")
    print(f"测试集用户聚类NMI: {test_nmi:.4f}")
    print(f"最优CP特征维度 R = {best_hp['R']}")

train_file = "./data/qos_missing_data/T-drive-train.txt"
val_file = "./data/qos_missing_data/T-drive-val.txt"
test_file = "./data/qos_missing_data/T-drive-test.txt"
