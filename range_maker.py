import numpy as np
import configuration.config as config
import configuration.address as address 
from algorithms import *
from os import makedirs as mkdir
from algorithms.online.loss_function import updating
from scipy import stats
import math
import csv
import optimize_CQR
from integrate import data_integrate as integrate
from integrate import data_integrate_CQRhal as integrate_CQR

import datetime
import configuration.config as config
import configuration.address as address

import optimize_ACI2
import pandas as pd
import datetime
from ACI2 import runACI

import configuration.config as config

def gt(data_path, observation, noise, data, alpha):
    #sr = ground_truth_toy(output_true_test=data['output_true_test'], output_test=observation['output_test'], noise=noise['noise_test'], alpha=alpha)
    sr = ground_truth_toy(output_true_test=data['output_true_test'], noise=noise['noise_test'], tinit=500, alpha=alpha)
    data_path_temp = data_path + '/base'
    mkdir(data_path_temp, exist_ok=True)
    data_path = data_path_temp + '/' + str(address.same_range['save_name']) + '.npz'
    print(data_path)
    np.savez_compressed(data_path, gd_time=sr)
    return sr
# data 

alpha_all = config.alpha_all[config.start:config.limit]

with open('logCQR_hal.txt', 'a') as f:
    f.write('start')
    f.write('\n---------------------------------------------')
            
for noise_type in config.noise_types:
    for outlier_type in config.outlier_types:
            outlier_rate = config.outlier_rate
            with open('logCQR_hal.txt', 'a') as f:
                f.write('\nlo')
                f.write('\nnoise_type : ' + str(noise_type))
                f.write('\noutlier_type : ' + str(outlier_type))
                f.write('\noutlier_rate : ' + str(outlier_rate))
                f.write('\n---------------------------------------------')

            #for index_method, method in enumerate(config.methods):
                #'multi_kernel'のみで実験したい場合に使います
                method = 'multi_kernel'
                with open('logCQR_hal.txt', 'a') as f:
                    f.write('\nMethod : ' + str(method))

                for index_alpha, alpha in enumerate(alpha_all):
                    with open('logCQR_hal.txt', 'a') as f:
                        f.write('\n---------------------------------------------')
                        f.write('\n' +  str(index_alpha + 1) + ' / ' + str(len(alpha_all)) + ' : ' + str(alpha))
                        f.write('\n---------------------------------------------')
                        
                    for i in range(config.trial):
                        data_path = 'exp_data/' + 'dim=' + str(config.input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate) + '/var_type=' + str(config.var_type) + '/Iter=' + str(config.Iter) + '/trial=' + str(i+1) + '/' 
                        observation = np.load(data_path + 'outlier.npz')
                        noise = np.load(data_path + 'noise.npz')
                        data = np.load(data_path + 'data.npz')
                        
                        grd_truth = gt(data_path=data_path, observation=observation, noise=noise, data=data, alpha=alpha)
