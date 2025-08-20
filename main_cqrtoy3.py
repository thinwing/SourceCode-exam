import optimize_CQRtoy3
from integrate import data_integrate as integrate
from integrate import data_integrate_CQRhal as integrate_CQR

import datetime
import configuration.config as config
import configuration.address as address

import pandas as pd
import numpy as np

# data 

alpha_all = config.alpha
print(alpha_all)

tinit = 500
data = pd.read_csv("SortedElectionData.csv")
columns = ['age_20To29', 'age_65plus', "Bachelor's degree or higher, 2008-12", 'Median_Household_Income_2021', 'ba_per']
#columns = ['age_20To29', 'age_30To44', 'age_45To64', 'age_65plus', "Bachelor's degree or higher, 2008-12", 'Median_Household_Income_2021', 'ba_per', 'ia_per', 'aa_per', 'na_per', 'w_per', 'h_per']

method = 'single_kernel'
for index_alpha, alpha in enumerate(alpha_all):
    learn = optimize_CQRtoy3.online_learning_hal(Y=data['NormalizedVoteChange'], X=data[columns], method = eval('address.' + str(method)), alpha=alpha)
    for loss_temp in config.losses:
        for gamma in config.gamma:
            print(gamma)
            loss = eval('address.' + str(loss_temp))
            loss['gamma'] = gamma
            #learn.pre_learning()
            learn.learning(loss=loss)
            learn.eval()
            learn.save()
            now = datetime.datetime.now()

with open('logCQR_hal.txt', 'a') as f:
    f.write('\n---------------------------------------------')
    f.write('END')