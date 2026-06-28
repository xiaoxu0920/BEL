import os
import time
import random
import math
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


class M3_HDOP:
    def __init__(self, separator):
        self.separator = separator
        self.trainData = []
        self.valData = []
        self.testData = []
        
        self.uNum = 0
        self.sNum = 0
        self.tNum = 0
        
        self.U = None
        self.S = None
        self.T = None
        self.U_ass = None
        self.S_ass = None
        self.T_ass = None
        
        self.loss_past = 0.0
        self.loss_now = 0.0
        
        self.der_past_U = None
        self.der_past_S = None
        self.der_past_T = None
        self.der_now_U = None
        self.der_now_S = None
        self.der_now_T = None
        
        self.eta_U = None
        self.eta_S = None
        self.eta_T = None
        

        self.eta_init = 0.1
        self.lambda_val = 1.0e-7
        
        self.Max_Step_Size = 0.1
        self.Min_Step_Size = 3.0e-4
        self.eta_plus = 1.01
        self.eta_sub = 0.5
        
        self.trainingRound = 1000
        self.delayCount = 10
        self.randMax = 0.5
        self.randMin = 0.4
        
        self.USlice = None
        self.SSlice = None
        self.TSlice = None

    def init_data(self, input_file, data_list, dataset_type):
        count = 0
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

                count += 1

                qtemp = Quadrup()
                qtemp.uID = uID
                qtemp.sID = sID
                qtemp.tID = tID
                qtemp.value = value
                data_list.append(qtemp)

        print(f"{dataset_type.capitalize()}集加载完成，样本数：{count}")

    def part_slice(self):
        self.USlice = defaultdict(list)
        self.SSlice = defaultdict(list)
        self.TSlice = defaultdict(list)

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

    def reset_parameters(self, rank, lambda_val, eta_init):
        self.lambda_val = lambda_val
        self.eta_init = eta_init
        
        self.U = [[0.0] * (rank + 1) for _ in range(self.uNum + 1)]
        self.S = [[0.0] * (rank + 1) for _ in range(self.sNum + 1)]
        self.T = [[0.0] * (rank + 1) for _ in range(self.tNum + 1)]
        self.U_ass = [[0.0] * (rank + 1) for _ in range(self.uNum + 1)]
        self.S_ass = [[0.0] * (rank + 1) for _ in range(self.sNum + 1)]
        self.T_ass = [[0.0] * (rank + 1) for _ in range(self.tNum + 1)]
        self.eta_U = [[0.0] * (rank + 1) for _ in range(self.uNum + 1)]
        self.eta_S = [[0.0] * (rank + 1) for _ in range(self.sNum + 1)]
        self.eta_T = [[0.0] * (rank + 1) for _ in range(self.tNum + 1)]
        self.der_past_U = [[0.0] * (rank + 1) for _ in range(self.uNum + 1)]
        self.der_past_S = [[0.0] * (rank + 1) for _ in range(self.sNum + 1)]
        self.der_past_T = [[0.0] * (rank + 1) for _ in range(self.tNum + 1)]
        self.der_now_U = [[0.0] * (rank + 1) for _ in range(self.uNum + 1)]
        self.der_now_S = [[0.0] * (rank + 1) for _ in range(self.sNum + 1)]
        self.der_now_T = [[0.0] * (rank + 1) for _ in range(self.tNum + 1)]

        for i in range(1, self.uNum + 1):
            for j in range(1, rank + 1):
                self.U[i][j] = self.randMin + random.random() * (self.randMax - self.randMin)

        for i in range(1, self.sNum + 1):
            for j in range(1, rank + 1):
                self.S[i][j] = self.randMin + random.random() * (self.randMax - self.randMin)

        for i in range(1, self.tNum + 1):
            for j in range(1, rank + 1):
                self.T[i][j] = self.randMin + random.random() * (self.randMax - self.randMin)

    def evaluate(self, dataset, rank):
        if not dataset:
            return 0.0, 0.0
            
        RMSEUp = 0.0
        MAEUp = 0.0
        for data in dataset:
            ytemp = 0.0
            for yr in range(1, rank + 1):
                ytemp += self.U[data.uID][yr] * self.S[data.sID][yr] * self.T[data.tID][yr]

            RMSEUp += (data.value - ytemp) ** 2
            MAEUp += abs(data.value - ytemp)

        rmse = math.sqrt(RMSEUp / len(dataset))
        mae = MAEUp / len(dataset)
        return rmse, mae

    def train(self, rank):
        starttime = time.time()
        
        min_val_RMSE = 100.0
        min_val_MAE = 100.0
        min_val_RMSERound = 0
        min_val_MAERound = 0
        

        best_test_RMSE_at_val = 100.0 
        best_test_MAE_at_val = 100.0
        
        flagRMSE = False
        flagMAE = False
        convergenceRound = self.trainingRound


        loss_fir = 0.0
        for temp in self.valData:
            ytemp = 0.0
            ztemp = 0.0
            for k in range(1, rank + 1):
                ytemp += self.U[temp.uID][k] * self.S[temp.sID][k] * self.T[temp.tID][k]
                ztemp += self.lambda_val * (self.U[temp.uID][k] ** 2)
                ztemp += self.lambda_val * (self.S[temp.sID][k] ** 2)
                ztemp += self.lambda_val * (self.T[temp.tID][k] ** 2)
            loss_fir += (temp.value - ytemp) ** 2 + ztemp

        self.loss_past = loss_fir

        for tr in range(1, rank + 1):
            for k in range(1, self.uNum + 1):
                if k in self.USlice:
                    for ttemp in self.USlice[k]:
                        RMSEUp = sum([self.U[k][yr] * self.S[ttemp.rowID][yr] * self.T[ttemp.colID][yr] for yr in range(1, rank + 1)])
                        err = ttemp.mvalue - RMSEUp
                        
                        self.der_past_U[k][tr] = -1.0 * self.S[ttemp.rowID][tr] * self.T[ttemp.colID][tr] * err + self.lambda_val * self.U[k][tr]
                        self.der_now_U[k][tr] = self.der_past_U[k][tr]
                        self.U_ass[k][tr] = self.U[k][tr]

                        ytemp = 1.0 if self.der_now_U[k][tr] > 0.0 else (-1.0 if self.der_now_U[k][tr] < 0.0 else 0.0)
                        self.eta_U[k][tr] = self.eta_init
                        self.U[k][tr] -= ytemp * self.eta_U[k][tr]


            for k in range(1, self.sNum + 1):
                if k in self.SSlice:
                    for ttemp in self.SSlice[k]:
                        RMSEUp = sum([self.U[ttemp.rowID][yr] * self.S[k][yr] * self.T[ttemp.colID][yr] for yr in range(1, rank + 1)])
                        err = ttemp.mvalue - RMSEUp
                        
                        self.der_past_S[k][tr] = -1.0 * self.U[ttemp.rowID][tr] * self.T[ttemp.colID][tr] * err + self.lambda_val * self.S[k][tr]
                        self.der_now_S[k][tr] = self.der_past_S[k][tr]
                        self.S_ass[k][tr] = self.S[k][tr]

                        ytemp = 1.0 if self.der_now_S[k][tr] > 0.0 else (-1.0 if self.der_now_S[k][tr] < 0.0 else 0.0)
                        self.eta_S[k][tr] = self.eta_init
                        self.S[k][tr] -= ytemp * self.eta_S[k][tr]


            for k in range(1, self.tNum + 1):
                if k in self.TSlice:
                    for ttemp in self.TSlice[k]:
                        RMSEUp = sum([self.U[ttemp.rowID][yr] * self.S[ttemp.colID][yr] * self.T[k][yr] for yr in range(1, rank + 1)])
                        err = ttemp.mvalue - RMSEUp
                        
                        self.der_past_T[k][tr] = -1.0 * self.U[ttemp.rowID][tr] * self.S[ttemp.colID][tr] * err + self.lambda_val * self.T[k][tr]
                        self.der_now_T[k][tr] = self.der_past_T[k][tr]
                        self.T_ass[k][tr] = self.T[k][tr]

                        ytemp = 1.0 if self.der_now_T[k][tr] > 0.0 else (-1.0 if self.der_now_T[k][tr] < 0.0 else 0.0)
                        self.eta_T[k][tr] = self.eta_init
                        self.T[k][tr] -= ytemp * self.eta_T[k][tr]

  
  
        for tr in range(2, self.trainingRound + 1):
            loss_sec = 0.0

            for temp in self.valData:
                MAEUp = sum([self.U[temp.uID][yr] * self.S[temp.sID][yr] * self.T[temp.tID][yr] for yr in range(1, rank + 1)])
                endtime1 = sum([self.lambda_val * (self.U[temp.uID][yr] ** 2) + self.lambda_val * (self.S[temp.sID][yr] ** 2) + self.lambda_val * (self.T[temp.tID][yr] ** 2) for yr in range(1, rank + 1)])
                loss_sec += (temp.value - MAEUp) ** 2 + endtime1

            self.loss_now = loss_sec


            for l in range(1, rank + 1):
                for k in range(1, self.uNum + 1):
                    if k in self.USlice:
                        for ttemp in self.USlice[k]:
                            t_vir = sum([self.U[k][r] * self.S[ttemp.rowID][r] * self.T[ttemp.colID][r] for r in range(1, rank + 1)])
                            err = ttemp.mvalue - t_vir
                            self.der_now_U[k][l] = -1.0 * self.S[ttemp.rowID][l] * self.T[ttemp.colID][l] * err + self.lambda_val * self.U[k][l]

                            if self.der_now_U[k][l] * self.der_past_U[k][l] > 0.0:
                                self.U_ass[k][l] = self.U[k][l]
                                self.der_past_U[k][l] = self.der_now_U[k][l]
                                self.eta_U[k][l] = min(self.eta_U[k][l] * self.eta_plus, self.Max_Step_Size)
                            elif self.der_now_U[k][l] * self.der_past_U[k][l] < 0.0:
                                if self.loss_now > self.loss_past:
                                    self.der_past_U[k][l] = self.der_now_U[k][l]
                                    self.U[k][l] = self.U_ass[k][l]
                                else:
                                    self.U_ass[k][l] = self.U[k][l]
                                    self.der_past_U[k][l] = self.der_now_U[k][l]
                                self.eta_U[k][l] = max(self.eta_U[k][l] * self.eta_sub, self.Min_Step_Size)
                            else:
                                self.U_ass[k][l] = self.U[k][l]
                                self.der_past_U[k][l] = self.der_now_U[k][l]

                            sign_t = 1.0 if self.der_now_U[k][l] > 0.0 else (-1.0 if self.der_now_U[k][l] < 0.0 else 0.0)
                            self.U[k][l] -= sign_t * self.eta_U[k][l]

            for l in range(1, rank + 1):
                for k in range(1, self.sNum + 1):
                    if k in self.SSlice:
                        for ttemp in self.SSlice[k]:
                            t_vir = sum([self.U[ttemp.rowID][r] * self.S[k][r] * self.T[ttemp.colID][r] for r in range(1, rank + 1)])
                            err = ttemp.mvalue - t_vir
                            self.der_now_S[k][l] = -1.0 * self.U[ttemp.rowID][l] * self.T[ttemp.colID][l] * err + self.lambda_val * self.S[k][l]

                            if self.der_now_S[k][l] * self.der_past_S[k][l] > 0.0:
                                self.S_ass[k][l] = self.S[k][l]
                                self.der_past_S[k][l] = self.der_now_S[k][l]
                                self.eta_S[k][l] = min(self.eta_S[k][l] * self.eta_plus, self.Max_Step_Size)
                            elif self.der_now_S[k][l] * self.der_past_S[k][l] < 0.0:
                                if self.loss_now > self.loss_past:
                                    self.der_past_S[k][l] = self.der_now_S[k][l]
                                    self.S[k][l] = self.S_ass[k][l]
                                else:
                                    self.S_ass[k][l] = self.S[k][l]
                                    self.der_past_S[k][l] = self.der_now_S[k][l]
                                self.eta_S[k][l] = max(self.eta_S[k][l] * self.eta_sub, self.Min_Step_Size)
                            else:
                                self.S_ass[k][l] = self.S[k][l]
                                self.der_past_S[k][l] = self.der_now_S[k][l]

                            sign_t = 1.0 if self.der_now_S[k][l] > 0.0 else (-1.0 if self.der_now_S[k][l] < 0.0 else 0.0)
                            self.S[k][l] -= sign_t * self.eta_S[k][l]

            for l in range(1, rank + 1):
                for k in range(1, self.tNum + 1):
                    if k in self.TSlice:
                        for ttemp in self.TSlice[k]:
                            t_vir = sum([self.U[ttemp.rowID][r] * self.S[ttemp.colID][r] * self.T[k][r] for r in range(1, rank + 1)])
                            err = ttemp.mvalue - t_vir
                            self.der_now_T[k][l] = -1.0 * self.U[ttemp.rowID][l] * self.S[ttemp.colID][l] * err + self.lambda_val * self.T[k][l]

                            if self.der_now_T[k][l] * self.der_past_T[k][l] > 0.0:
                                self.T_ass[k][l] = self.T[k][l]
                                self.der_past_T[k][l] = self.der_now_T[k][l]
                                self.eta_T[k][l] = min(self.eta_T[k][l] * self.eta_plus, self.Max_Step_Size)
                            elif self.der_now_T[k][l] * self.der_past_T[k][l] < 0.0:
                                if self.loss_now > self.loss_past:
                                    self.der_past_T[k][l] = self.der_now_T[k][l]
                                    self.T[k][l] = self.T_ass[k][l]
                                else:
                                    self.T_ass[k][l] = self.T[k][l]
                                    self.der_past_T[k][l] = self.der_now_T[k][l]
                                self.eta_T[k][l] = max(self.eta_T[k][l] * self.eta_sub, self.Min_Step_Size)
                            else:
                                self.T_ass[k][l] = self.T[k][l]
                                self.der_past_T[k][l] = self.der_now_T[k][l]

                            sign_t = 1.0 if self.der_now_T[k][l] > 0.0 else (-1.0 if self.der_now_T[k][l] < 0.0 else 0.0)
                            self.T[k][l] -= sign_t * self.eta_T[k][l]

            self.loss_past = self.loss_now


            val_RMSE, val_MAE = self.evaluate(self.valData, rank)
            test_RMSE, test_MAE = self.evaluate(self.testData, rank)

            if abs(val_RMSE - min_val_RMSE) >= 1.0e-4 and val_RMSE < min_val_RMSE:
                min_val_RMSE = val_RMSE
                min_val_RMSERound = tr
                best_test_RMSE_at_val = test_RMSE
            elif tr - min_val_RMSERound >= self.delayCount:
                flagRMSE = True

            if abs(val_MAE - min_val_MAE) >= 1.0e-4 and val_MAE < min_val_MAE:
                min_val_MAE = val_MAE
                min_val_MAERound = tr
                best_test_MAE_at_val = test_MAE
            elif tr - min_val_MAERound >= self.delayCount:
                flagMAE = True

            if flagRMSE and flagMAE:
                convergenceRound = tr
                break

        endtime = time.time()
        print(f"训练耗时：{(endtime - starttime) / 60.0:.2f} 分钟。收敛轮数：{convergenceRound}")
        return min_val_RMSE, min_val_MAE, best_test_RMSE_at_val, best_test_MAE_at_val


if __name__ == "__main__":
    print("============= 实验开始：带网格搜索的HDOP =============")
    all_start = time.time()

    train_file = "./data/qos_missing_data/T-drive-train.txt"
    val_file = "./data/qos_missing_data/T-drive-val.txt"
    test_file = "./data/qos_missing_data/T-drive-test.txt"

    os.makedirs("./data/qos_missing_data", exist_ok=True)


    if not os.path.exists(val_file):
        print(f"注意: 未找到验证集文件 {val_file}。请先划分验证集。")

    hdop = M3_HDOP(":")
    hdop.init_data(train_file, hdop.trainData, 'train')
    hdop.init_data(val_file, hdop.valData, 'val')
    hdop.init_data(test_file, hdop.testData, 'test')
    

    hdop.part_slice()


    param_grid = {
        'ranks': [10, 20, 15],
        'lambda_vals': [1.0e-7, 1.0e-6],
        'eta_inits': [0.05, 0.1]
    }

    best_val_rmse_overall = float('inf')
    best_params = {}
    best_test_results = {}


    for r in param_grid['ranks']:
        for lam in param_grid['lambda_vals']:
            for eta in param_grid['eta_inits']:
                print(f"\n---> 开始测试超参数组合: Rank={r}, Lambda={lam}, Eta_init={eta} <---")
                try:
                    hdop.reset_parameters(r, lam, eta)

                    val_rmse, val_mae, test_rmse, test_mae = hdop.train(r)
                    
                    print(f"该组合结果 -> 验证集 RMSE: {val_rmse:.4f}, 测试集 RMSE: {test_rmse:.4f}")

                    if val_rmse < best_val_rmse_overall:
                        best_val_rmse_overall = val_rmse
                        best_params = {'rank': r, 'lambda_val': lam, 'eta_init': eta}
                        best_test_results = {'RMSE': test_rmse, 'MAE': test_mae}

                except Exception as e:
                    print(f"当前参数组合发生错误: {e}")
                    import traceback
                    traceback.print_exc()

    all_end = time.time()
    
    print("\n================== 网格搜索结束 ==================")
    print(f"总耗时：{(all_end - all_start) / 60.0:.2f} 分钟。")
    print("最优超参数组合：")
    print(f"  隐特征维度 (Rank): {best_params.get('rank')}")
    print(f"  正则化系数 (Lambda): {best_params.get('lambda_val')}")
    print(f"  初始学习率 (Eta_init): {best_params.get('eta_init')}")
    print("该参数组合下，最优模型在测试集上的表现为：")
    print(f"  测试集 RMSE: {best_test_results.get('RMSE'):.4f}")
    print(f"  测试集 MAE: {best_test_results.get('MAE'):.4f}")