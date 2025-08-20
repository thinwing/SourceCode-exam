import numpy as np
import configuration.config as config
import configuration.address as address 
from algorithms import *
from os import makedirs as mkdir
import csv

def gt(data_path, observation, noise, data, alpha):
    sr, grd_truth, same_range, range_gt_ave = ground_truth(output_true_test=data['output_true_test'], output_test=observation['output_test'], noise=noise['noise_test'], alpha=alpha)
    data_path_temp = data_path + '/base'
    mkdir(data_path_temp, exist_ok=True)
    data_path = data_path_temp + '/' + str(address.same_range['save_name']) + '.npz'
    np.savez_compressed(data_path, func_est=sr, range_ave=same_range)
    data_path = data_path_temp + '/' + str(address.ground_truth['save_name']) + '.npz'
    np.savez_compressed(data_path, func_est=grd_truth, range_ave=range_gt_ave)
    data_path = data_path_temp + '/exp_data.npz'
    np.savez_compressed(data_path, input_train=data['input_train'], input_test=data['input_test'], output_true_train=data['output_true_train'], output_true_test=data['output_true_test'], observation_train=observation['output_train'], observation_test=observation['output_test']) 
   
    return sr

class base_learning_hal():
    def __init__(self, observation, noise, data, alpha, method, trial, outlier_rate):
        self.output_train = observation['output_train']
        self.output_test = observation['output_test']
        alpha_range = round(alpha[1] - alpha[0], 3)
        self.input_train = data['input_train']
        self.output_true_train = data['output_true_train']
        
        self.input_test = data['input_test']
        self.output_true_test = data['output_true_test']
        
        self.output_test_noise = observation['output_test_noise']

        self.noise_max = noise['noise_test']
        
        self.alpha = alpha
        self.Iter = len(self.output_test)
        self.method = method
        
        self.data_path_temp = 'result/text/dim=' + str(len(self.input_train[0])) + '/' + str(noise['noise_type']) + '/' + str(observation['outlier_type']) + '/outlier_rate=' + str(outlier_rate) + '/var_type=' + str(config.var_type) + '/Iter=' + str(self.Iter) + '/alpha=' + str(alpha_range)
        self.data_path = self.data_path_temp + '/hal/trial=' + str(trial) + '/'
        self.func_est_c_data = {}
        mkdir(self.data_path, exist_ok=True)
        print('smart')
        print(alpha)
             
    def eval(self, ground_truth):
        self.coverage = coverage(func_est=self.func_est, output_test=self.output_test, alpha=self.alpha, Iter=self.Iter, method=self.method)
        self.coverage_all = self.errt
        self.range_func_est_ave, self.coverage_db = error(func_est=self.func_est, gt=ground_truth, Iter=self.Iter, method=self.method)

class online_learning_hal(base_learning_hal):
    def pre_learning(self):
        tinit = 500
        self.train1 = self.input_train[:tinit]
        self.train2 = self.output_train[:tinit]
        ol = eval(self.method['method'])(input=self.train1, dict_band=self.method['dict_band'])        

        ol.dict_define(self.method['variable'])
        self.kernel_vector = ol.kernel_vector(self.input_train)
        self.kernel_vector_eval = ol.kernel_vector(self.input_test)
        
    def learning(self, loss):
        tinit = 500
        self.loss = loss
        #係数更新を毎時刻行う
        gd = grad(alpha=self.alpha, loss=loss, Iter=self.Iter, kernel_vector=self.kernel_vector, kernel_vector_eval=self.kernel_vector_eval, output_train=self.output_train)
        self.learned = gd.learning(step_size=config.step_size)
        self.func_est = self.learned[0]
        self.errt = 0
        self.range = int(self.Iter - tinit)
        #self.Iter_X = int(self.Iter * 4/5)
        #self.errt = np.zeros((int(self.Iter * 1/5)))
        self.errt = np.zeros((self.range))
        t = 0
        #errt算出
        #for i in range(self.Iter_X, self.Iter):
        for i in range(tinit, self.Iter-10):
            if self.func_est[0,i-1,i] <= self.output_train[i+10] <= self.func_est[1,i-1,i]:
                self.errt[t] = 1.0
            self.func_est_c_data[f"time_{i}"] = self.func_est[:,i-1,:i]
            t += 1
        
        self.kernel_weight = self.learned[1]
        
        self.func_check = self.func_est[0,:,:]
        self.func_check_up = self.func_est[1,:,:]

        self.func_est_final = self.func_est[:, - 1, :]
        self.Iter = gd.Iter

        self.cov = np.sum(self.errt)/self.range

        self.func_est_c_data[f"time_{i}"] = self.func_est_final

    def save(self):
        data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma'])  + '/Ichinose'
        mkdir(data_path, exist_ok=True) 
        data_path = data_path +  '/' + str(self.method['save_name']) + '.npz'
        print(data_path)
        np.savez_compressed(data_path, coverage=self.coverage, coverage2=self.cov, coverage_all=self.coverage_all, range_ave=self.range_func_est_ave, coverage_db=self.coverage_db, func_est=self.func_est_final)

    def saveX(self):
        data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma'])  + '/Ichinose'
        mkdir(data_path, exist_ok=True) 
        data_path = data_path +  '/func' + '.npz'
        print(data_path)
        np.savez_compressed(data_path, func = self.func_est_c_data)