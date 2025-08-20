import optimize_ny_stan
from integrate import data_integrate as integrate
from integrate import data_integrate_CQRhal as integrate_CQR

import pandas as pd
import datetime
import configuration.config as config
import configuration.address as address

import numpy as np

# === データセットを選択 ===
#dataset_name = "california"  # "boston" / "bike" / "meps" / "custom"
#dataset_name = "bike"
dataset_name = "meps"
#dataset_name = "custom"

if dataset_name == "california":
    from sklearn.datasets import fetch_california_housing
    data = fetch_california_housing(as_frame=True)
    X = data.data.iloc[:3000, :]
    y = data.target.iloc[:3000]

elif dataset_name == "boston":
    from sklearn.datasets import load_boston
    data = load_boston()
    X = pd.DataFrame(data.data, columns=data.feature_names).iloc[:500, :]
    y = pd.Series(data.target).iloc[:500]

elif dataset_name == "bike":
    data = pd.read_csv("BikeSharing.csv")
    # 'cnt' と 'dteday' を除外
    X = data[["temp","atemp","hum","windspeed","casual","registered"]].iloc[:3000, :]
# レンタル数と日付を除外
    y = data["cnt"].iloc[:3000]


elif dataset_name == "meps":
    data = pd.read_csv("meps.csv")
    X = data.drop(columns=["TOTEXP19"]).iloc[:3000, :]
    y = data["TOTEXP19"].iloc[:3000]

elif dataset_name == "custom":
    data = pd.read_csv("my_dataset.csv")
    X = data.drop(columns=["target"])
    y = data["target"]

else:
    raise ValueError("Unknown dataset")


# === 学習処理 ===
tinit = 500
method = 'multi_kernel'

learn = optimize_ny_stan.online_learning_hal(
    Y=y, X=X, method=eval('address.' + str(method))
)

for loss_temp in config.losses:
    for gamma in config.gamma:
        print(f"[Dataset: {dataset_name}] gamma={gamma}")
        loss = eval('address.' + str(loss_temp))
        loss['gamma'] = gamma

        learn.learning(loss=loss)
        learn.eval()
        
        # === データセットごとにファイル名を変える ===
        save_name = f"results_{dataset_name}_gamma{gamma}.npz"
        learn.save(filename=save_name)

        now = datetime.datetime.now()
        print(f"Saved: {save_name} at {now}")

# === ログに残す ===
with open(f'logCQR_hal_{dataset_name}.txt', 'a') as f:
    f.write('\n---------------------------------------------')
    f.write('END\n')
