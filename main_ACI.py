import optimize_ACI2
import pandas as pd
import datetime
from ACI import runACI

import configuration.config as config

import numpy as np

# データセット選択
#dataset_name = "Election"  # "Election", "California", "BikeSharing", "MEPS" など
dataset_name = "BikeSharing"

# データの読み込みと特徴量選択
if dataset_name == "Election":
    data = pd.read_csv("SortedElectionData.csv")
    target = "NormalizedVoteChange"
    columns = [
        'age_20To29', 'age_30To44', 'age_45To64', 'age_65plus',
        "Percent of adults with a bachelor's degree or higher, 2008-12",
        'Median_Household_Income_2021',
        'ba_per', 'ia_per', 'aa_per', 'na_per', 'w_per', 'h_per'
    ]

elif dataset_name == "California":
    from sklearn.datasets import fetch_california_housing
    housing = fetch_california_housing(as_frame=True)
    data = housing.frame.iloc[:3000, :]
    target = "MedHouseVal"
    columns = list(housing.feature_names)

elif dataset_name == "BikeSharing":
    data = pd.read_csv("BikeSharing.csv").iloc[:3000, :]
    target = "cnt"  # 総レンタル数
    columns = ['season', 'yr', 'mnth', 'hr', 'weekday', 'temp', 'atemp', 'hum', 'windspeed']

elif dataset_name == "MEPS":
    data = pd.read_csv("meps.csv").iloc[:3000, :]
    target = "TOTEXP19"
    columns = [
        "AGE19X", "POVCAT19",
        "OBTOTV19", "ERTOT19", "RXEXP19", "IPDIS19"
    ]

else:
    raise ValueError(f"Unknown dataset: {dataset_name}")


# カラム確認
missing_columns = [col for col in columns if col not in data.columns]
if missing_columns:
    raise ValueError(f"以下のカラムがデータフレームに存在しません: {missing_columns}")

# 実験設定
alpha_all = config.alpha
alpha2 = alpha_all.flatten()
tinit = 500
step = config.gamma[0]  # 例
alpha_range = config.alpha_range

Iter = np.size(data[target])
print(f"データ数: {Iter}")

learn = optimize_ACI2.ACIlearning_hal(Iter=Iter, alpha=alpha2)

# 実験実行
ACI_data = runACI(Y=data[target], X=data[columns],
                  alpha=alpha_range, gamma=step, tinit=tinit, splitSize=0.75)

coverage = ACI_data[0]
input_ACI = ACI_data[1]
func_est_final = ACI_data[2]
adaptErrSeq = ACI_data[3]
rangeA = ACI_data[4]
box = ACI_data[5]

# 評価 & 保存
now = datetime.datetime.now()
learn.eval_ACI(coverage=coverage, func_est_final=func_est_final,
               input=input_ACI, adaptErrSeq=adaptErrSeq,
               rangeA=rangeA, box=box, gamma=step, func_est=func_est_final)
learn.save_ACI(savename=dataset_name)

# 保存ファイル名を dataset_name に応じて変える
save_log = f"logACI_hal_{dataset_name}.txt"
with open(save_log, 'a') as f:
    f.write('\n---------------------------------------------')
    f.write(f"\nEND ({dataset_name}) at {now}")
