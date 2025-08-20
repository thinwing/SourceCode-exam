import optimize_real
from integrate import data_integrate as integrate
from integrate import data_integrate_CQRhal as integrate_CQR

import pandas as pd
import datetime
import configuration.config as config
import configuration.address as address

import numpy as np

from sklearn.datasets import fetch_california_housing

# data 

#alpha_all = config.alpha_all[config.start:config.limit]
alpha_all = config.alpha

with open('logCQR_hal.txt', 'a') as f:
    f.write('start')
    f.write('\n---------------------------------------------')


# データセット選択
#dataset_name = "Election"  # "Election", "California", "BikeSharing", "MEPS" など
dataset_name = "MEPS"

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
    #columns = ['season', 'yr', 'mnth', 'hr', 'weekday', 'temp', 'atemp', 'hum', 'windspeed']
    columns = ['mnth', 'hr', 'temp', 'atemp', 'hum', 'windspeed']

elif dataset_name == "MEPS":
    data = pd.read_csv("meps.csv").iloc[:3000, :]
    target = "TOTEXP19"
    columns = [
        "AGE19X", "POVCAT19",
        "OBTOTV19", "ERTOT19", "RXEXP19", "IPDIS19"
    ]
    #columns = [
    #    "AGE19X", "POVCAT19",        "OBTOTV19", "RXEXP19"
    #]

else:
    raise ValueError(f"Unknown dataset: {dataset_name}")


method = 'multi_kernel'

learn = optimize_real.online_learning_hal(Y=data[target], X=data[columns], method = eval('address.' + str(method)))


for loss_temp in config.losses:
    for gamma in config.gamma:
        loss = eval('address.' + str(loss_temp))
        loss['gamma'] = gamma
        #learn.pre_learning()
        learn.learning(loss=loss)
        learn.eval()
        learn.save(savename=dataset_name)
        now = datetime.datetime.now()


        with open('logCQR_hal.txt', 'a') as f:
            f.write('\n---------------------------------------------')
            f.write('END')