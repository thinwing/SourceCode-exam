import optimize_ACI2
import pandas as pd
import datetime
from ACI2 import runACI

import configuration.config as config

import numpy as np
# data 

alpha_all = config.alpha_ACI
alpha_range = config.alpha_range
print(alpha_all[1])
step = config.step_ACI
tinit = 500

for noise_type in config.noise_types:
    for outlier_type in config.outlier_types:
        outlier_rate = config.outlier_rate
        with open('ACI_toy.txt', 'a') as f:
            f.write('\nhal')
            f.write('\nnoise_type : ' + str(noise_type))
            f.write('\noutlier_type : ' + str(outlier_type))
            f.write('\noutlier_rate : ' + str(outlier_rate))
            f.write('\n---------------------------------------------')
        
        for index_alpha, alpha in enumerate(alpha_all):
            with open('ACI_toy.txt', 'a') as f:
                f.write('\n---------------------------------------------')
                f.write('\n' +  str(index_alpha + 1) + ' / ' + str(len(alpha_all)) + ' : ' + str(alpha))
                f.write('\n---------------------------------------------')

            for i in range(config.trial):
                data_path = 'exp_data/' + 'dim=' + str(config.input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate) + '/var_type=' + str(config.var_type) + '/Iter=' + str(config.Iter) + '/trial=' + str(i+1) + '/' 
                observation = np.load(data_path + 'outlier.npz')
                noise = np.load(data_path + 'noise.npz')
                data = np.load(data_path + 'data.npz')


                Iter = config.Iter
                learn = optimize_ACI2.ACIlearning_hal(Iter=Iter, alpha = alpha_all)
                data_path_gt = 'result/text/dim=' + str(config.input_dim) + '/' + str(config.noise_type) + '/' + str(config.outlier_type) + '/outlier_rate=' + str(outlier_rate) + '/Iter=' + str(config.Iter) + '/alpha=' + str(config.alpha_range) + '/hal' + '/trial=' + str(i+1) + '/base/same_range.npz'
                
                tinit = 500
                
                ACI_data = runACI(Y=observation['output_test'], X=data['input_test'], alpha=alpha_range, gamma=step, tinit=tinit, splitSize=0.75, data_path=data_path_gt)
                coverage = ACI_data[0]
                input_ACI = ACI_data[1]
                func_est_final = ACI_data[2]
                adaptErrSeq = ACI_data[3]
                rangeA = ACI_data[4]
                box = ACI_data[5]
                func_est = ACI_data[6]

                now = datetime.datetime.now()
                learn.eval_ACI(coverage=coverage, func_est_final=func_est_final, input=input_ACI, adaptErrSeq=adaptErrSeq, rangeA=rangeA, box=box, gamma=step, func_est=func_est)
                learn.save_ACI_trial(trial=i)
                learn.save_ACI_func(trial=i)
                with open('logACI_hal.txt', 'a') as f:
                    f.write('\n' + '\t' + str(i + 1) + ' / ' + str(config.trial) + ' : ' + str(now))
                    f.write('\n' + '\t\tCoverage rate = ' + str(coverage))
                                
        with open('logACI_hal.txt', 'a') as f:
            f.write('\n---------------------------------------------')
            f.write('END')