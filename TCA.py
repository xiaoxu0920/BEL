import os
import time
import random
import math
import copy
import itertools
from collections import defaultdict

class Quadrup:
    def __init__(self):
        self.uID = 0
        self.sID = 0
        self.tID = 0
        self.value = 0.0

class RTuple:
    def __init__(self):
        self.rowID = 0
        self.colID = 0
        self.mvalue = 0.0

class M4_TCA:
    def __init__(self, input_train_file, input_val_file, input_test_file, separator, 
                 rank, eta, lambda_reg):
        self.inputTrainFile = input_train_file
        self.inputValFile = input_val_file
        self.inputTestFile = input_test_file
        self.separator = separator
        
        self.trainData = []
        self.valData = []
        self.testData = []
        
        self.uNum = 0
        self.sNum = 0
        self.tNum = 0
        self.trainDataNum = 0
        self.valDataNum = 0
        self.testDataNum = 0
        
        # Hyperparameters
        self.rank = rank
        self.eta = eta
        self.lambda_u = lambda_reg
        self.lambda_s = lambda_reg
        self.lambda_t = lambda_reg
        
        self.U = None
        self.S = None
        self.T = None
        
        # Best model states
        self.best_U = None
        self.best_S = None
        self.best_T = None
        
        self.trainingRound = 1000
        self.convergenceRound = 1000
        
        self.flagRMSE = False
        self.flagMAE = False
        self.minValRMSE = float('inf')
        self.minValMAE = float('inf')
        self.minRMSERound = 0
        self.minMAERound = 0
        self.delayCount = 10
        
        self.USlice = defaultdict(list)
        self.SSlice = defaultdict(list)
        self.TSlice = defaultdict(list)
        self.randMax = 0.05
        self.randMin = 0.04

    def init_data(self, input_file, data_list, data_type):
        if not os.path.exists(input_file):
            print(f"Warning: File {input_file} not found. Skipping.")
            return

        with open(input_file, 'r') as f:
            for line in f:
                parts = line.strip().split(self.separator)
                if len(parts) < 4:
                    continue

                uID = int(parts[0])
                sID = int(float(parts[1]))
                tID = int(float(parts[2]))
                value = float(parts[3])


                self.uNum = max(self.uNum, uID)
                self.sNum = max(self.sNum, sID)
                self.tNum = max(self.tNum, tID)

                if data_type == 1:
                    self.trainDataNum += 1
                elif data_type == 2:
                    self.valDataNum += 1
                elif data_type == 0:
                    self.testDataNum += 1

                qtemp = Quadrup()
                qtemp.uID = uID
                qtemp.sID = sID
                qtemp.tID = tID
                qtemp.value = value
                data_list.append(qtemp)

    def part_slice(self):
        for slice1 in self.trainData:
            rtemp = RTuple()
            rtemp.rowID = slice1.sID
            rtemp.colID = slice1.tID
            rtemp.mvalue = slice1.value
            self.USlice[slice1.uID].append(rtemp)

            rtemp = RTuple()
            rtemp.rowID = slice1.uID
            rtemp.colID = slice1.tID
            rtemp.mvalue = slice1.value
            self.SSlice[slice1.sID].append(rtemp)

            rtemp = RTuple()
            rtemp.rowID = slice1.uID
            rtemp.colID = slice1.sID
            rtemp.mvalue = slice1.value
            self.TSlice[slice1.tID].append(rtemp)

    def init_UST(self):
        self.U = [[0.0] * (self.rank + 1) for _ in range(self.uNum + 1)]
        self.S = [[0.0] * (self.rank + 1) for _ in range(self.sNum + 1)]
        self.T = [[0.0] * (self.rank + 1) for _ in range(self.tNum + 1)]

        for i in range(1, self.uNum + 1):
            for j in range(1, self.rank + 1):
                self.U[i][j] = self.randMin + random.random() * (self.randMax - self.randMin)

        for i in range(1, self.sNum + 1):
            for j in range(1, self.rank + 1):
                self.S[i][j] = self.randMin + random.random() * (self.randMax - self.randMin)

        for i in range(1, self.tNum + 1):
            for j in range(1, self.rank + 1):
                self.T[i][j] = self.randMin + random.random() * (self.randMax - self.randMin)

    def evaluate(self, data_list, data_num, current_U, current_S, current_T):
        if data_num == 0:
            return float('inf'), float('inf')
            
        RMSEUp = 0.0
        MAEUp = 0.0

        for item in data_list:
            ytemp = 0.0
            for r in range(1, self.rank + 1):
                ytemp += current_U[item.uID][r] * current_S[item.sID][r] * current_T[item.tID][r]

            RMSEUp += (item.value - ytemp) ** 2
            MAEUp += abs(item.value - ytemp)

        rmse = math.sqrt(RMSEUp / data_num)
        mae = MAEUp / data_num
        return rmse, mae

    def train_model(self):
        for tr in range(1, self.trainingRound + 1):
            for l in range(1, self.rank + 1):
                for k in range(1, self.uNum + 1):
                    MAEUp, y_hat_t = 0.0, 0.0
                    if k in self.USlice:
                        for ttemp in self.USlice[k]:
                            y_hat_t_part = sum(self.U[k][r] * self.S[ttemp.rowID][r] * self.T[ttemp.colID][r] for r in range(1, self.rank + 1))
                            MAEUp += ttemp.mvalue * self.S[ttemp.rowID][l] * self.T[ttemp.colID][l]
                            y_hat_t += y_hat_t_part * self.S[ttemp.rowID][l] * self.T[ttemp.colID][l]
                    self.U[k][l] += self.eta * MAEUp - self.eta * (y_hat_t + self.lambda_u * self.U[k][l])


            for l in range(1, self.rank + 1):
                for k in range(1, self.sNum + 1):
                    MAEUp, y_hat_t = 0.0, 0.0
                    if k in self.SSlice:
                        for ttemp in self.SSlice[k]:
                            y_hat_t_part = sum(self.S[k][r] * self.U[ttemp.rowID][r] * self.T[ttemp.colID][r] for r in range(1, self.rank + 1))
                            MAEUp += ttemp.mvalue * self.U[ttemp.rowID][l] * self.T[ttemp.colID][l]
                            y_hat_t += y_hat_t_part * self.U[ttemp.rowID][l] * self.T[ttemp.colID][l]
                    self.S[k][l] += self.eta * MAEUp - self.eta * (y_hat_t + self.lambda_s * self.S[k][l])


            for l in range(1, self.rank + 1):
                for k in range(1, self.tNum + 1):
                    MAEUp, y_hat_t = 0.0, 0.0
                    if k in self.TSlice:
                        for ttemp in self.TSlice[k]:
                            y_hat_t_part = sum(self.T[k][r] * self.U[ttemp.rowID][r] * self.S[ttemp.colID][r] for r in range(1, self.rank + 1))
                            MAEUp += ttemp.mvalue * self.U[ttemp.rowID][l] * self.S[ttemp.colID][l]
                            y_hat_t += y_hat_t_part * self.U[ttemp.rowID][l] * self.S[ttemp.colID][l]
                    self.T[k][l] += self.eta * MAEUp - self.eta * (y_hat_t + self.lambda_t * self.T[k][l])


            val_rmse, val_mae = self.evaluate(self.valData, self.valDataNum, self.U, self.S, self.T)
            

            if val_rmse < self.minValRMSE - 1.0e-4:
                self.minValRMSE = val_rmse
                self.minRMSERound = tr

                self.best_U = copy.deepcopy(self.U)
                self.best_S = copy.deepcopy(self.S)
                self.best_T = copy.deepcopy(self.T)
                self.flagRMSE = False 
            elif tr - self.minRMSERound >= self.delayCount:
                self.flagRMSE = True

            if val_mae < self.minValMAE - 1.0e-4:
                self.minValMAE = val_mae
                self.minMAERound = tr
                self.flagMAE = False
            elif tr - self.minMAERound >= self.delayCount:
                self.flagMAE = True

            if self.flagRMSE and self.flagMAE:
                self.convergenceRound = tr
                break

        return self.minValRMSE, self.minValMAE

    def test_model(self):
        if self.best_U is None:
            return float('inf'), float('inf')
        return self.evaluate(self.testData, self.testDataNum, self.best_U, self.best_S, self.best_T)


if __name__ == "__main__":
    print("实验开始------------TCA Grid Search-----------------")
    all_start = time.time()

    train_file = "./data/qos_missing_data/T-drive-train.txt"
    val_file = "./data/qos_missing_data/T-drive-val.txt"
    test_file = "./data/qos_missing_data/T-drive-test.txt"


    os.makedirs("./data/traffic_missing_data", exist_ok=True)
    for f in [train_file, val_file, test_file]:
        if not os.path.exists(f):
            with open(f, 'w') as file:
                file.write("1\t1\t1\t0.5\n")


    param_grid = {
        'rank': [10, 20],
        'eta': [4.0e-6, 1.0e-5],
        'lambda_reg': [0.1, 0.05]
    }
    
    keys = param_grid.keys()
    combinations = [dict(zip(keys, values)) for values in itertools.product(*param_grid.values())]

    best_global_val_rmse = float('inf')
    best_params = None
    best_test_metrics = None


    for idx, params in enumerate(combinations):
        print(f"\n[{idx+1}/{len(combinations)}] 测试参数组合: {params}")
        

        tca_model = M4_TCA(
            train_file, val_file, test_file, separator=":",
            rank=params['rank'], eta=params['eta'], lambda_reg=params['lambda_reg']
        )
        

        tca_model.init_data(tca_model.inputTrainFile, tca_model.trainData, 1)
        tca_model.init_data(tca_model.inputValFile, tca_model.valData, 2)
        tca_model.init_data(tca_model.inputTestFile, tca_model.testData, 0)
        

        tca_model.part_slice()
        tca_model.init_UST()
        
        val_rmse, val_mae = tca_model.train_model()
        print(f"验证集收敛 -> 最优 Val RMSE: {val_rmse:.6f}, Val MAE: {val_mae:.6f} (在第 {tca_model.minRMSERound} 轮)")

        if val_rmse < best_global_val_rmse:
            best_global_val_rmse = val_rmse
            best_params = params


            test_rmse, test_mae = tca_model.test_model()
            best_test_metrics = (test_rmse, test_mae)


    print("\n" + "="*50)
    print("网格搜索结束")
    print("="*50)
    print(f"全局最优验证集 RMSE: {best_global_val_rmse:.6f}")
    print(f"对应的最佳超参数: {best_params}")
    print(f"在测试集上的最终表现, Test RMSE: {best_test_metrics[0]:.6f}, Test MAE: {best_test_metrics[1]:.6f}")

    all_end = time.time()
    print(f"\n整个实验总共耗时为：{(all_end - all_start) / 60.0:.2f} ")