import data as dt
from integrate import data_integrate as integrate

import configuration.config as config

from os import makedirs as mkdir

#データを作成するプログラム
#noise_type = 'linear_expansion'
noise_type = 'exp_wave'
outlier_type = 'sparse'
outlier_rate = config.outlier_rate
for i in range(config.trial):
    data_path = 'exp_data/' + 'dim=' + str(config.input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate) + '/Iter=' + str(config.Iter) + '/trial=' + str(i + 1)
    dt.dtlo(data_path=data_path, Iter=config.Iter, input_dim=config.input_dim, noise_type=noise_type, outlier_type=outlier_type, outlier_rate=outlier_rate)
    dt.dthi(data_path=data_path, Iter=config.Iter, input_dim=config.input_dim, noise_type=noise_type, outlier_type=outlier_type, outlier_rate=outlier_rate)
    dt.dthal(data_path=data_path, Iter=config.Iter, input_dim=config.input_dim, noise_type=noise_type, outlier_type=outlier_type, outlier_rate=outlier_rate)