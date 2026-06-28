import os
import math
import numpy as np
from itertools import product

def set_seed(seed=42):
    np.random.seed(seed)
set_seed()


class TensorIDMapper:
    def __init__(self):
        self.i_map = {} # Road
        self.j_map = {} # Day
        self.k_map = {} # Interval
        
    def get_i(self, raw):
        if raw not in self.i_map: self.i_map[raw] = len(self.i_map)
        return self.i_map[raw]
        
    def get_j(self, raw):
        if raw not in self.j_map: self.j_map[raw] = len(self.j_map)
        return self.j_map[raw]
        
    def get_k(self, raw):
        if raw not in self.k_map: self.k_map[raw] = len(self.k_map)
        return self.k_map[raw]

def load_traffic_data(filepath, mapper, is_train=True):
    data = []
    if not os.path.exists(filepath):
        print(f" Warning: File not found {filepath}")
        return data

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
                    
                    data.append((i, j, k, val))
                except ValueError:
                    continue
                    

    if is_train:
        return [(idx, i, j, k, val) for idx, (i, j, k, val) in enumerate(data)]
    else:
        return data

class TDL:
    def __init__(self, I, J, K, R, lr, reg_1, reg_2, reg_3, K_P, K_I, K_D, num_train, global_mean):
        self.I, self.J, self.K = I, J, K
        self.R = R
        self.lr = lr
        self.reg_1 = reg_1 
        self.reg_2 = reg_2 
        self.reg_3 = reg_3 
        
        self.K_P = K_P
        self.K_I = K_I
        self.K_D = K_D
        self.mu = global_mean
        

        self.G = np.random.normal(0, 0.05, (R, R, R))
        self.U = np.random.normal(0, 0.05, (I, R))
        self.D = np.random.normal(0, 0.05, (J, R))
        self.T = np.random.normal(0, 0.05, (K, R))
        
        self.a = np.zeros(I)
        self.b = np.zeros(J)
        self.c = np.zeros(K)
        

        self.E_prev = np.zeros(num_train)
        self.E_sum = np.zeros(num_train)

    def predict(self, i, j, k):
        core_interaction = np.einsum('mnl,m,n,l->', self.G, self.U[i], self.D[j], self.T[k])
        return self.mu + core_interaction + self.a[i] + self.b[j] + self.c[k]

    def evaluate(self, data):
        if not data or len(data) == 0:
            return float('inf'), float('inf')
            
        squared_err = 0.0
        abs_err = 0.0
        for i, j, k, r_ijk in data:
            r_hat = self.predict(i, j, k)
            

            if np.isnan(r_hat) or np.isinf(r_hat):
                r_hat = self.mu 
                
            err = r_ijk - r_hat
            squared_err += err ** 2
            abs_err += abs(err)
            
        return math.sqrt(squared_err / len(data)), abs_err / len(data)

    def train_epoch(self, train_data):
        shuffled = list(train_data)
        np.random.shuffle(shuffled)
        
        for idx, i, j, k, y in shuffled:
            y_hat = self.predict(i, j, k)
            e = y - y_hat
            

            if np.isnan(e) or np.isinf(e):
                continue

            e_adj = self.K_P * e + self.K_I * (self.E_sum[idx] + e) + self.K_D * (e - self.E_prev[idx])
            

            self.E_sum[idx] += e
            self.E_prev[idx] = e
            

            grad_u = e_adj * np.einsum('mnl,n,l->m', self.G, self.D[j], self.T[k]) - self.reg_2 * self.U[i]
            grad_d = e_adj * np.einsum('mnl,m,l->n', self.G, self.U[i], self.T[k]) - self.reg_2 * self.D[j]
            grad_t = e_adj * np.einsum('mnl,m,n->l', self.G, self.U[i], self.D[j]) - self.reg_2 * self.T[k]
            grad_g = e_adj * np.einsum('m,n,l->mnl', self.U[i], self.D[j], self.T[k]) - self.reg_1 * self.G
            
            grad_a = e_adj - self.reg_3 * self.a[i]
            grad_b = e_adj - self.reg_3 * self.b[j]
            grad_c = e_adj - self.reg_3 * self.c[k]
            

            np.clip(grad_u, -5.0, 5.0, out=grad_u)
            np.clip(grad_d, -5.0, 5.0, out=grad_d)
            np.clip(grad_t, -5.0, 5.0, out=grad_t)
            np.clip(grad_g, -5.0, 5.0, out=grad_g)
            

            self.U[i] += self.lr * grad_u
            self.D[j] += self.lr * grad_d
            self.T[k] += self.lr * grad_t
            self.G += self.lr * grad_g
            
            self.a[i] += self.lr * grad_a
            self.b[j] += self.lr * grad_b
            self.c[k] += self.lr * grad_c


def grid_search(train_file, val_file, test_file):
    mapper = TensorIDMapper()
    train_data = load_traffic_data(train_file, mapper, is_train=True)
    val_data = load_traffic_data(val_file, mapper, is_train=False)
    test_data = load_traffic_data(test_file, mapper, is_train=False)
    
    num_train = len(train_data)
    if num_train == 0:
        print(" Error: Training set is empty. Check data paths and format.")
        return

    I, J, K = len(mapper.i_map), len(mapper.j_map), len(mapper.k_map)
    global_mean = np.mean([x[-1] for x in train_data])
    
    print(f" Data Loaded | Road(I): {I} | Day(J): {J} | Interval(K): {K}")
    print(f" Samples -> Train: {num_train} | Val: {len(val_data)} | Test: {len(test_data)} | Traffic Mean: {global_mean:.2f}\n")

    param_grid = {
        'R': [10, 15, 20],          
        'lr': [0.001, 0.005],       
        'reg': [0.001, 0.01, 0.02],              
        'K_P': [1.0, 2.0],                
        'K_I': [0.001, 0.005],       
        'K_D': [0.01, 0.05]          
    }
    
    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in product(*values)]
    
    best_rmse = float('inf')
    best_params = None
    best_model_weights = None
    max_epochs = 15
    patience = 3 
    
    print("=" * 70)
    print(f" Starting TDL Hyperparameter Grid Search (Total combos: {len(combinations)})")
    print("=" * 70)
    
    for idx, cfg in enumerate(combinations):
        model = TDL(
            I=I, J=J, K=K, R=cfg['R'], lr=cfg['lr'],
            reg_1=cfg['reg'], reg_2=cfg['reg'], reg_3=cfg['reg'],
            K_P=cfg['K_P'], K_I=cfg['K_I'], K_D=cfg['K_D'],
            num_train=num_train, global_mean=global_mean
        )
        
        stagnant = 0
        min_val_rmse = float('inf')
        best_weights_in_run = None
        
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
                    'G': model.G.copy(), 'U': model.U.copy(), 'D': model.D.copy(), 'T': model.T.copy(),
                    'a': model.a.copy(), 'b': model.b.copy(), 'c': model.c.copy()
                }
            else:
                stagnant += 1
                if stagnant >= patience:
                    break 
                    
        print(f"🔹 [Run {idx+1:02d}/{len(combinations)}] Params: {cfg}")
        print(f"   ↳ Converged Val RMSE: {min_val_rmse:.4f}")
        
        if min_val_rmse < best_rmse and best_weights_in_run is not None:
            best_rmse = min_val_rmse
            best_params = cfg
            best_model_weights = best_weights_in_run

    if best_params is None:
        print("\n Training failed. No parameters converged.")
        return


    print("\n" + "*" * 70)
    print("Grid Search Complete! Best Configuration:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")
    
    final_model = TDL(
        I=I, J=J, K=K, R=best_params['R'], lr=best_params['lr'],
        reg_1=best_params['reg'], reg_2=best_params['reg'], reg_3=best_params['reg'],
        K_P=best_params['K_P'], K_I=best_params['K_I'], K_D=best_params['K_D'],
        num_train=num_train, global_mean=global_mean
    )

    final_model.G, final_model.U, final_model.D, final_model.T = best_model_weights['G'], best_model_weights['U'], best_model_weights['D'], best_model_weights['T']
    final_model.a, final_model.b, final_model.c = best_model_weights['a'], best_model_weights['b'], best_model_weights['c']
    
    test_rmse, test_mae = final_model.evaluate(test_data)
    print(f"\n Best TDL Model Performance on Unseen Test Set:")
    print(f"   RMSE: {test_rmse:.4f}")
    print(f"   MAE : {test_mae:.4f}")
    print("*" * 70)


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