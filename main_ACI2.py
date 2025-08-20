import optimize_ACI2
import pandas as pd
import datetime
from ACI import runACI

import configuration.config as config

import numpy as np
# data 
from sklearn.datasets import fetch_california_housing

alpha_all = config.alpha
alpha_range = config.alpha_range
print(alpha_range)
step = config.step_ACI
tinit = 500

# Load California Housing dataset
housing = fetch_california_housing(as_frame=True)
X = housing.data.iloc[:3000, :]
y = housing.target.iloc[:3000]

# ハイパーパラメータ（適宜調整）
alpha_all = np.full_like(y.values, 0.1)  # 例: alpha = 0.1
alpha2 = alpha_all.flatten()
Iter = len(y)

learn = optimize_ACI2.ACIlearning_hal(Iter=Iter, alpha=alpha2)

# 説明変数の選択（すべて使う場合は以下）
columns = X.columns.tolist()

# runACIを実行
ACI_data = runACI(
    Y=y,
    X=X[columns],
    alpha=alpha_range,
    gamma=step,        # 適宜調整
    tinit=tinit,          # 適宜調整
    splitSize=0.75     # 学習・キャリブレーション分割
    )

coverage = ACI_data[0]
input_ACI = ACI_data[1]
func_est_final = ACI_data[2]
adaptErrSeq = ACI_data[3]
rangeA = ACI_data[4]
box = ACI_data[5]

now = datetime.datetime.now()
learn.eval_ACI(
    coverage=coverage,
    func_est_final=func_est_final,
    input=input_ACI,
    adaptErrSeq=adaptErrSeq,
    rangeA=rangeA,
    box=box,
    gamma=0.01,            # 同上
    func_est=func_est_final
    )

learn.save_ACI()
                                
with open('logACI_hal.txt', 'a') as f:
    f.write('\n---------------------------------------------')
    f.write('END')