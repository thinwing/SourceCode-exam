import optimize
import optimize
from integrate import data_integrate_hal as integrate

import datetime
import configuration.config as config
import configuration.address as address
import numpy as np
from os import makedirs as mkdir

def range_error(range_gt, range_exam):
    db_high = np.sum((range_exam - range_gt) ** 2) / np.sum(range_gt ** 2, axis=0)        
            
    return db_high

alpha_all = config.alpha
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
                        print(i+1) 
                        data_path = 'exp_data/' + 'dim=' + str(config.input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate) + '/var_type=' + str(config.var_type) + '/Iter=' + str(config.Iter) + '/trial=' + str(i+1) + '/base/'
                        result = np.load(data_path + 'same_range.npz')
                        if i == 0:
                            range_ave = result['gd_time'] / config.trial
                        else:
                            range_ave += result['gd_time'] / config.trial
                    data_path_gt = 'result/text/dim=' + str(config.input_dim) + '/' + str(config.noise_type) + '/' + str(config.outlier_type) + '/outlier_rate=' + str(outlier_rate)+ '/var_type=' + str(config.var_type) + '/Iter=' + str(config.Iter) + '/alpha=' + str(config.alpha_range)
                    data_path_ACI = data_path_gt + '/online/pinball_moreau/\u03b3=' + str(config.gamma[0]) + '/step=' + str(config.step_ACI) + '/QR/ACI.npz'
                    observation_ACI = np.load(data_path_ACI)
                    range_ACI = observation_ACI['range_ave']
                    data_path_CQR = data_path_gt + '/online/pinball_moreau/\u03b3=' + str(config.gamma[0]) + '/step=' + str(config.step_ACI) + '/CQR/multi_kernel.npz'
                    observation_CQR = np.load(data_path_CQR)
                    range_CQR = observation_CQR['range_ave']
                    data_path_Ich = data_path_gt+ '/online/pinball_moreau/\u03b3=' + str(config.gamma[0])  + '/Ichinose/multi_kernel.npz'
                    observation_Ich = np.load(data_path_Ich)
                    range_Ich = observation_Ich['range_ave']
                    
                    start = 500
                    range_Ich = observation_Ich['range_ave'][start:]
                    end = len(range_ave)
                    print(end)
                    count_range = int(end)
                    error_box_CQR = np.zeros((count_range))
                    error_box_Ich = np.zeros((count_range))
                    error_box_ACI = np.zeros((count_range))
                    for t in range(count_range):
                        error_box_ACI[t] = range_error(range_gt=range_ave[t], range_exam=range_ACI[t])
                        error_box_Ich[t] = range_error(range_gt=range_ave[t], range_exam=range_Ich[t])
                        error_box_CQR[t] = range_error(range_gt=range_ave[t], range_exam=range_CQR[t])

save_path_add = data_path_gt + '/online/pinball_moreau/\u03b3=' + str(config.gamma[0]) + '/step=' + str(config.step_ACI) + '/base'
save_path = data_path_gt + '/online/pinball_moreau/\u03b3=' + str(config.gamma[0]) + '/step=' + str(config.step_ACI) + '/base/range.npz'
mkdir(save_path_add, exist_ok=True)
np.savez_compressed(save_path, error_ACI=error_box_ACI, error_Ich=error_box_Ich, error_CQR=error_box_CQR)
print(save_path)