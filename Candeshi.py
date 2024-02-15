import graph
import data as dt
import optimize_candes
import datetime
from integrate import data_integrate as integrate
from ACI3 import runACI3
import csv

import configuration.config as config
import configuration.graph_config as graph_config
import configuration.address as address

import numpy as np
# data 

alpha_all = config.alpha_all[config.start:config.limit]
alpha_range = config.alpha_range

with open('log4.txt', 'a') as f:
    f.write('start')
    f.write('\n---------------------------------------------')
for noise_type in config.noise_types:
    for outlier_type in config.outlier_types:
        #for outlier_rate in config.outlier_rate:
        outlier_rate = config.outlier_rate
        with open('log4.txt', 'a') as f:
            f.write('\nhi')
            f.write('\nnoise_type : ' + str(noise_type))
            f.write('\noutlier_type : ' + str(outlier_type))
            f.write('\noutlier_rate : ' + str(outlier_rate))
            f.write('\n---------------------------------------------')
        
        for index_alpha, alpha in enumerate(alpha_all):
            with open('log4.txt', 'a') as f:
                f.write('\n---------------------------------------------')
                f.write('\n' +  str(index_alpha + 1) + ' / ' + str(len(alpha_all)) + ' : ' + str(alpha))
                f.write('\n---------------------------------------------')

            for i in range(25, config.trial):
                data_path = 'exp_data/' + 'dim=' + str(config.input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate) + '/Iter=' + str(config.Iter) + '/trial=' + str(i+1) + '/hi/' 
                observation = np.load(data_path + 'outlier.npz')
                noise = np.load(data_path + 'noise.npz')
                data = np.load(data_path + 'data.npz')
                
                learn = optimize_candes.ACIlearning_hi(observation=observation, noise=noise, Iter=config.Iter, alpha=alpha, trial=i+1, outlier_rate=outlier_rate)
                grd_truth = optimize_candes.gt(data_path=learn.data_path, observation=observation, noise=noise, data=data, alpha=alpha)
                data_path_gt = 'result/text/dim=1' + '/' + str(config.noise_type) + '/' + str(config.outlier_type) + '/=' + str(outlier_rate) + '/Iter=' + str(config.Iter) + '/alpha=' + str(config.alpha_range) + '/hi' + '/trial=' + str(i+1) + '/base/same_range.npz'
                
                ACI_data = runACI3(Y=observation['output_test'], X=data['input_test'], alpha=alpha_range, gamma=0.0025, tinit=4000, splitSize=0.75, data_path=data_path_gt)
                coverage = ACI_data[0]
                input_ACI = ACI_data[1]
                func_est_final = ACI_data[2]
                adaptErrSeq = ACI_data[3]
                rangeA = ACI_data[4]
                box = ACI_data[5]

                now = datetime.datetime.now()
                #data_path_temp = data_path
                #data_path = 'truth/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate)  +'/Iter=' + str(config.Iter) + '/trial=' + str(i+1) + '/' 
                #true = np.load(data_path + 'grd_truth.npz')
                #grd_truth = true['arr_0']
                #data_path = data_path_temp
                #sr_path = 'result/text/dim=1/linear_expansion/sparse/outlier_rate=' + str(outlier_rate) + '/Iter=' + str(config.Iter) + '/alpha=0.95/trial=' + str(i+1) + '/base/same_rangeA.npz'
                #ground_result = np.load(sr_path)
                #grd_truth = ground_result['func_est']
                
                
                learn.eval_ACI(ground_truth=grd_truth, coverage=coverage, func_est_final=func_est_final, input=input_ACI, adaptErrSeq=adaptErrSeq, rangeA=rangeA, box=box, gamma=0.0025)
                learn.save_ACI()
                with open('log4.txt', 'a') as f:
                    f.write('\n' + '\t' + str(i + 1) + ' / ' + str(config.trial) + ' : ' + str(now))
                    f.write('\n' + '\t\tCoverage rate = ' + str(coverage))
                                
        with open('log4.txt', 'a') as f:
            f.write('\n---------------------------------------------')
            f.write('END')