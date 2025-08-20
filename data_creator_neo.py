import data_neo as dt
from integrate import data_integrate as integrate

import configuration.config as config

from os import makedirs as mkdir

#データを作成するプログラム
#noise_type = 'linear_expansion'
noise_type = 'exp_wave'
outlier_type = 'sparse'
outlier_rate = config.outlier_rate
var_type = config.var_type
for i in range(1, config.trial):
    data_path = 'exp_data/' + 'dim=' + str(config.input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate) + '/var_type=' + str(var_type) + '/Iter=' + str(config.Iter) + '/trial=' + str(i + 1)
    dt.dt(data_path=data_path, Iter=config.Iter, input_dim=config.input_dim, noise_type=noise_type, outlier_type=outlier_type, outlier_rate=outlier_rate, var_type=var_type)