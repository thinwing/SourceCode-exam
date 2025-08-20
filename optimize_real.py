import numpy as np
import configuration.config as config
import configuration.address as address 
from algorithms import *
from os import makedirs as mkdir
import csv
import sys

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
    def __init__(self, Y, X, method):
        # Data LOADING
        self.Iter = np.size(Y)
        self.alpha0 = config.alpha
        self.alpha = self.alpha0.flatten()

        self.method = method
        
        self.data_path_temp = 'result/text/dim=1'
        self.data_path = self.data_path_temp + '/hal/'
        mkdir(self.data_path, exist_ok=True)

        self.output_test = Y
        self.input_test = X
             
    def eval(self):
        #self.coverage_all = coverage(func_est=self.func_est_final, output_test=self.output_test, alpha=self.alpha, Iter=self.Iter, method=self.method)
        # print(self.coverage_all)
        #self.coverage = coverage(func_est=self.func_est_final, output_test=self.output_test, alpha=self.alpha, Iter=self.Iter, method=self.method)
        self.cov_all = np.sum(self.errt)/(int(len(self.errt)))
        #print("-----------------------------------")
        #num_div = int(len(self.coverage[0]) / 10)
        #print("coverage_")
        #for i in range(10):
         #   print(self.coverage[0,i*num_div:i*num_div+5].reshape(1, -1))
        #print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        #for i in range(10):
         #   print(self.coverage[1,i*num_div:i*num_div+5].reshape(1, -1))

        #print("^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
        #print("coverage")
        #for i in range(10):
         #   print((self.coverage[1,i*num_div:i*num_div+5] - self.coverage[0,i*num_div:i*num_div+5]).reshape(1, -1))
        ground_truth = np.zeros((self.Iter))
        self.range_func_est_ave, self.coverage_db = error(func_est=self.func_est_final, gt=ground_truth, Iter=self.Iter, method=self.method)
        #print("-----------------------------------")
        #print("error")
        #print(10 * np.log10(self.coverage_db[2]).reshape(1, -1))
        #print(np.argmin(self.coverage_db[2]).reshape(1, -1))
        #print(np.min(10 * np.log10(self.coverage_db[2])).reshape(1, -1))

class online_learning_hal(base_learning_hal):
    def pre_learning(self):
        tinit = 500
        self.train1 = self.input_test[:tinit]
        self.train2 = self.output_test[:tinit]
        ol = eval(self.method['method'])(input=self.train1, dict_band=self.method['dict_band'])        

        ol.dict_define(self.method['variable'])
        self.kernel_vector = ol.kernel_vector(self.input_train)
        self.kernel_vector_eval = ol.kernel_vector(self.input_test)
        
    def learning(self, loss):
        tinit = 500
        self.loss = loss
        #係数更新を毎時刻行う
        self.input_train = self.input_test.iloc[:tinit,:]
        self.output_train = self.output_test.iloc[:tinit]
        self.input_train =self.input_train.values
        self.input_test = self.input_test.values
        self.output_test = self.output_test.values

        # トレーニングセットの列ノルムを使う場合
        norms = np.linalg.norm(self.input_train, axis=0)  # shape (8,)
        self.input_train =self.input_train/ norms
        self.input_test = self.input_test/ norms

        print(self.input_test)
        ol = eval(self.method['method'])(input=self.input_train, dict_band=self.method['dict_band'])        

        ol.dict_define(self.method['variable'])
        self.kernel_vector = ol.kernel_vector(self.input_test)
        self.kernel_vector_eval = ol.kernel_vector(self.input_test)
        gd = grad(alpha=self.alpha, loss=loss, Iter=self.Iter, kernel_vector=self.kernel_vector, kernel_vector_eval=self.kernel_vector_eval, output_train=self.output_test)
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
        print(self.func_est.shape)

        for i in range(tinit, self.Iter):
            #if self.func_est[0,i-1,i] <= self.output_train[i] <= self.func_est[1,i-1,i]:
            if self.func_est[0, i-1, i] <= self.output_test[i] <= self.func_est[1, i-1, i]:
                self.errt[t] = 1.0
            t += 1
        
        self.kernel_weight = self.learned[1]
        
        self.func_check = self.func_est[0,:,:]
        self.func_check_up = self.func_est[1,:,:]

        self.func_est_final = self.func_est[:, - 1, :]
        self.Iter = gd.Iter

        self.cov = np.sum(self.errt)/self.range

    def save(self, savename):
        data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma'])  + '/Ichinose' + '/' + str(savename) 
        mkdir(data_path, exist_ok=True) 
        data_path = data_path +  '/' + str(self.method['save_name']) + '.npz'
        print(data_path)
        np.savez_compressed(data_path, coverage=self.cov, coverage2=self.cov, coverage_all=self.errt, range_ave=self.range_func_est_ave, coverage_db=self.coverage_db, func_est=self.func_est_final)

    def saveX(self):
        data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma'])  + '/Ichinose'
        mkdir(data_path, exist_ok=True) 
        data_path = data_path +  '/func' + '.npz'
        print(data_path)
        np.savez_compressed(data_path, func = self.func_est_c_data)