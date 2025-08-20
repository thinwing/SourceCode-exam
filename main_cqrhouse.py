import optimize_CQR2
from integrate import data_integrate as integrate
from integrate import data_integrate_CQRhal as integrate_CQR

import pandas as pd
import datetime
import configuration.config as config
import configuration.address as address

import numpy as np

from sklearn.datasets import load_boston

import pandas as pd
import numpy as np

from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing(as_frame=True)
X = housing.data.iloc[:3000, :]
y = housing.target.iloc[:3000]

alpha_all = config.alpha

with open('logCQR_hal.txt', 'a') as f:
    f.write('start')
    f.write('\n---------------------------------------------')

tinit = 500

method = 'multi_kernel'

learn = optimize_CQR2.online_learning_hal(Y=y, X=X, method=eval('address.' + str(method)))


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