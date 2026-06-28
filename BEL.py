import os
import math
import numpy as np
from itertools import product
from numba import njit

def set_seed(seed=42):
    np.random.seed(seed)
set_seed()



class TensorIDMapper:
    def __init__(self):
        self.i_map = {} # User
        self.j_map = {} # Service
        self.k_map = {} # Time
        
    def get_i(self, raw):
        if raw not in self.i_map: self.i_map[raw] = len(self.i_map)
        return self.i_map[raw]
        
    def get_j(self, raw):
        if raw not in self.j_map: self.j_map[raw] = len(self.j_map)
        return self.j_map[raw]
        
    def get_k(self, raw):
        if raw not in self.k_map: self.k_map[raw] = len(self.k_map)
        return self.k_map[raw]

def load_qos_data(filepath, mapper, is_train=True):
    data = []
    if not os.path.exists(filepath):
        print(f" 未找到文件 {filepath}")
        return np.array(data)

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().replace(',', ' ').replace(':', ' ').split()
            if len(parts) >= 4:
                raw_i, raw_j, raw_k = parts[0], parts[1], parts[2]
                val_str = parts[-1]
                
                try:
                    val = float(val_str)
                    if is_train:
                        i = mapper.get_i(raw_i)
                        j = mapper.get_j(raw_j)
                        k = mapper.get_k(raw_k)
                    else:
                        if raw_i in mapper.i_map and raw_j in mapper.j_map and raw_k in mapper.k_map:
                            i = mapper.i_map[raw_i]
                            j = mapper.j_map[raw_j]
                            k = mapper.k_map[raw_k]
                        else:
                            continue
                    
                    data.append([i, j, k, val])
                except ValueError:
                    continue
    

    return np.array(data, dtype=np.float64)


@njit(nopython=True)
def _evaluate_numba(data_arr, G, U, D, S, a, b, c):
    M, N, L = G.shape
    squared_err = 0.0
    abs_err = 0.0
    n_samples = data_arr.shape[0]
    
    if n_samples == 0:
        return 0.0, 0.0
        
    for row in range(n_samples):
        i = int(data_arr[row, 0])
        j = int(data_arr[row, 1])
        k = int(data_arr[row, 2])
        y_ijk = data_arr[row, 3]
        
        core_interaction = 0.0
        for m in range(M):
            for n in range(N):
                for l in range(L):
                    core_interaction += G[m, n, l] * U[i, m] * D[j, n] * S[k, l]
                    
        y_hat = core_interaction + a[i] + b[j] + c[k]
        
        if np.isnan(y_hat) or np.isinf(y_hat):
            y_hat = 0.0
            
        err = y_ijk - y_hat
        squared_err += err ** 2
        abs_err += abs(err)
        
    return math.sqrt(squared_err / n_samples), abs_err / n_samples

@njit(nopython=True)
def _train_epoch_numba(train_data_arr, G, U, D, S, a, b, c, gamma, lambda_1, lambda_2, kappa):
    np.random.shuffle(train_data_arr)
    
    M, N, L = G.shape
    l2_scale = 1.0 / (1.0 + gamma * lambda_2)
    tau_1 = gamma * lambda_1
    tau_k = gamma * kappa
    
    for row in range(train_data_arr.shape[0]):
        i = int(train_data_arr[row, 0])
        j = int(train_data_arr[row, 1])
        k = int(train_data_arr[row, 2])
        y_ijk = train_data_arr[row, 3]
        

        core_interaction = 0.0
        for m in range(M):
            for n in range(N):
                for l in range(L):
                    core_interaction += G[m, n, l] * U[i, m] * D[j, n] * S[k, l]
                    
        y_hat = core_interaction + a[i] + b[j] + c[k]
        e_ijk = y_ijk - y_hat
        
        if np.isnan(e_ijk) or np.isinf(e_ijk): 
            continue
            
        G_old = np.copy(G)
        U_i = np.copy(U[i])
        D_j = np.copy(D[j])
        S_k = np.copy(S[k])
        


        for m in range(M):
            for n in range(N):
                for l in range(L):
                    g_half = G_old[m, n, l] + gamma * e_ijk * U_i[m] * D_j[n] * S_k[l]

                    
                    if g_half > tau_1: g_half = g_half - tau_1
                    elif g_half < -tau_1: g_half = g_half + tau_1
                    else: g_half = 0.0
                    
                    G[m, n, l] = g_half * l2_scale

        for m in range(M):
            u_half_delta = 0.0
            for n in range(N):
                for l in range(L):
                    u_half_delta += G_old[m, n, l] * D_j[n] * S_k[l]
                    
            u_half = U_i[m] + gamma * e_ijk * u_half_delta
            
            if u_half > tau_1: u_half = u_half - tau_1
            elif u_half < -tau_1: u_half = u_half + tau_1
            else: u_half = 0.0
            U[i, m] = u_half * l2_scale
            

        for n in range(N):
            d_half_delta = 0.0
            for m in range(M):
                for l in range(L):
                    d_half_delta += G_old[m, n, l] * U_i[m] * S_k[l]
                    
            d_half = D_j[n] + gamma * e_ijk * d_half_delta
            
            if d_half > tau_1: d_half = d_half - tau_1
            elif d_half < -tau_1: d_half = d_half + tau_1
            else: d_half = 0.0
            D[j, n] = d_half * l2_scale
            

        for l in range(L):
            s_half_delta = 0.0
            for m in range(M):
                for n in range(N):
                    s_half_delta += G_old[m, n, l] * U_i[m] * D_j[n]
                    
            s_half = S_k[l] + gamma * e_ijk * s_half_delta
            
            if s_half > tau_1: s_half = s_half - tau_1
            elif s_half < -tau_1: s_half = s_half + tau_1
            else: s_half = 0.0
            S[k, l] = s_half * l2_scale
            

        a_half = a[i] + gamma * e_ijk
        b_half = b[j] + gamma * e_ijk
        c_half = c[k] + gamma * e_ijk
        
        if a_half > tau_k: a_half = a_half - tau_k
        elif a_half < -tau_k: a_half = a_half + tau_k
        else: a_half = 0.0
        a[i] = a_half * l2_scale
        
        if b_half > tau_k: b_half = b_half - tau_k
        elif b_half < -tau_k: b_half = b_half + tau_k
        else: b_half = 0.0
        b[j] = b_half * l2_scale
        
        if c_half > tau_k: c_half = c_half - tau_k
        elif c_half < -tau_k: c_half = c_half + tau_k
        else: c_half = 0.0
        c[k] = c_half * l2_scale



class BEL:
    def __init__(self, I, J, K, M, N, L, lr, lambda_1, lambda_2, kappa):
        self.gamma = lr         
        self.lambda_1 = lambda_1 
        self.lambda_2 = lambda_2 
        self.kappa = kappa       
        
        self.G = np.random.uniform(-0.05, 0.05, (M, N, L))
        self.U = np.random.uniform(-0.05, 0.05, (I, M))
        self.D = np.random.uniform(-0.05, 0.05, (J, N))
        self.S = np.random.uniform(-0.05, 0.05, (K, L))
        
        self.a = np.random.uniform(-0.05, 0.05, I)
        self.b = np.random.uniform(-0.05, 0.05, J)
        self.c = np.random.uniform(-0.05, 0.05, K)

    def evaluate(self, data_arr):
        return _evaluate_numba(
            data_arr, self.G, self.U, self.D, self.S, 
            self.a, self.b, self.c
        )

    def train_epoch(self, train_data_arr):
        _train_epoch_numba(
            train_data_arr, self.G, self.U, self.D, self.S, 
            self.a, self.b, self.c, 
            self.gamma, self.lambda_1, self.lambda_2, self.kappa
        )


def grid_search(train_file, val_file, test_file):
    mapper = TensorIDMapper()
    train_data = load_qos_data(train_file, mapper, is_train=True)
    val_data = load_qos_data(val_file, mapper, is_train=False)
    test_data = load_qos_data(test_file, mapper, is_train=False)
    
    if len(train_data) == 0:
        print(" 训练集为空，请检查文件路径或格式")
        return

    I, J, K = len(mapper.i_map), len(mapper.j_map), len(mapper.k_map)
    print(f" 数据加载成功 | User: {I} | Service: {J} | Time: {K}")
    print(f" 样本量, 训练: {len(train_data)} | 验证: {len(val_data)} | 测试: {len(test_data)}\n")


    param_grid = {
        'rank': [(10, 10, 10)],             
        'lr': [0.001],                     
        'lambda_1': [1e-3, 1e-2],           
        'lambda_2': [1e-2, 1e-1],           
        'kappa': [1e-5]                    
    }
    
    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in product(*values)]
    
    best_rmse = float('inf')
    best_params = None
    best_model_weights = None
    max_epochs = 15
    patience = 3 
    
    print("-" * 75)
    print(f" BEL模型的FOBOS优化网格搜索 (组合数: {len(combinations)})")
    print("-" * 75)
    


    _dummy_model = BEL(I, J, K, 2, 2, 2, 0.01, 0.01, 0.01, 0.01)
    if len(train_data) > 0:
        _dummy_model.train_epoch(train_data[:2])
    
    for idx, cfg in enumerate(combinations):
        M, N, L = cfg['rank']
        model = BEL(
            I=I, J=J, K=K, M=M, N=N, L=L, lr=cfg['lr'],
            lambda_1=cfg['lambda_1'], lambda_2=cfg['lambda_2'], kappa=cfg['kappa']
        )
        
        stagnant = 0
        min_val_rmse = float('inf')
        
        for epoch in range(1, max_epochs + 1):
            model.train_epoch(train_data)
            val_rmse, val_mae = model.evaluate(val_data)
            
            if math.isnan(val_rmse) or math.isinf(val_rmse):
                min_val_rmse = float('inf')
                break
                
            if val_rmse < min_val_rmse:
                min_val_rmse = val_rmse
                stagnant = 0
                best_weights_in_run = {
                    'G': model.G.copy(), 'U': model.U.copy(), 'D': model.D.copy(), 'S': model.S.copy(),
                    'a': model.a.copy(), 'b': model.b.copy(), 'c': model.c.copy()
                }
            else:
                stagnant += 1
                if stagnant >= patience: break 
                    
        print(f" 实验 {idx+1:02d}/{len(combinations)} 参数: {cfg}")
        print(f" 验证集收敛 RMSE: {min_val_rmse:.4f}")
        
        if min_val_rmse < best_rmse:
            best_rmse = min_val_rmse
            best_params = cfg
            best_model_weights = best_weights_in_run

    if best_params is None: return

    print("\n" + "=" * 75)
    print("网格搜索完成，得出最佳超参数配置：")
    for k, v in best_params.items():
        print(f"    {k}: {v}")
    
    final_model = BEL(
        I=I, J=J, K=K, M=best_params['rank'][0], N=best_params['rank'][1], L=best_params['rank'][2],
        lr=best_params['lr'], lambda_1=best_params['lambda_1'], 
        lambda_2=best_params['lambda_2'], kappa=best_params['kappa']
    )
    final_model.G, final_model.U, final_model.D, final_model.S = best_model_weights['G'], best_model_weights['U'], best_model_weights['D'], best_model_weights['S']
    final_model.a, final_model.b, final_model.c = best_model_weights['a'], best_model_weights['b'], best_model_weights['c']
    
    test_rmse, test_mae = final_model.evaluate(test_data)
    print(f"\n 最优BEL模型在未知测试集 (T-drive-test) 上的表现:")
    print(f"   RMSE: {test_rmse:.4f}")
    print(f"   MAE : {test_mae:.4f}")
    print("=" * 75)

if __name__ == '__main__':
    train_file = "./data/qos_missing_data/T-drive-train.txt"
    val_file = "./data/qos_missing_data/T-drive-val.txt"
    test_file = "./data/qos_missing_data/T-drive-test.txt"
    

    os.makedirs("./data/traffic_missing_data", exist_ok=True)
    for path in [train_file, val_file, test_file]:
        if not os.path.exists(path):
            with open(path, "w", encoding='utf-8') as f:
                for _ in range(400):
                    f.write(f"{np.random.randint(1, 100)}\t{np.random.randint(1, 30)}\t{np.random.randint(1, 24)}\t{np.random.uniform(20.0, 80.0):.2f}\n")
                    
    grid_search(train_file, val_file, test_file)