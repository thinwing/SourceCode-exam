import optimize_real
from integrate import data_integrate as integrate
from integrate import data_integrate_CQRhal as integrate_CQR

import pandas as pd
import datetime
import configuration.config as config
import configuration.address as address

import numpy as np

# data 

#alpha_all = config.alpha_all[config.start:config.limit]
alpha_all = config.alpha

with open('logCQR_hal.txt', 'a') as f:
    f.write('start')
    f.write('\n---------------------------------------------')

tinit = 500
data = pd.read_csv("SortedElectionData.csv")
#columns = ['age_20To29', 'age_65plus', "Bachelor's degree or higher, 2008-12", 'Median_Household_Income_2021', 'ba_per']
#columns = ['age_20To29', 'age_30To44', 'age_45To64', 'age_65plus', "Bachelor's degree or higher, 2008-12", 'Median_Household_Income_2021', 'ba_per', 'ia_per', 'aa_per', 'na_per', 'w_per', 'h_per']
columns = ['age_20To29', 'age_30To44', 'age_45To64', 'age_65plus', "Percent of adults with a bachelor's degree or higher, 2008-12", 'Median_Household_Income_2021', 'ba_per', 'ia_per', 'aa_per', 'na_per', 'w_per', 'h_per']
method = 'multi_kernel'

learn = optimize_real.online_learning_hal(Y=data['NormalizedVoteChange'], X=data[columns], method = eval('address.' + str(method)))


for loss_temp in config.losses:
    for gamma in config.gamma:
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