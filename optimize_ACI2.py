import numpy as np
import configuration.config as config
import configuration.address as address 
from algorithms import *
from os import makedirs as mkdir

class ACIlearning():
    def __init__(self, alpha):
        alpha_range = round(alpha[1] - alpha[0], 3)
        
        self.alpha = alpha
        
        self.data_path_temp = 'result/text/dim=' + str(config.input_dim) + '/' + str(alpha_range) 
        self.data_path = self.data_path_temp + '/'
        mkdir(self.data_path, exist_ok=True)
             
    def eval_ACI(self, ground_truth, coverage, coverage_all, func_est_final, input, box, gamma):
        self.coverage = coverage
        self.coverage_all = coverage_all
        self.gamma = gamma
        self.grd_truth = ground_truth
        self.func_est_final = func_est_final
        self.input = input

        print("^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
        print("coverage")
        for i in range(10):
            print(self.coverage)
        #self.ACIでは'processing':'online'以外の情報は使いません
        self.ACI = {'method':'Kernel', 'variable':config.coherence, 'dict_band':config.dict_band_multi, 'save_name':'ACI', 'processing':'online'}
        #ACIでは'gamma'の値を使わないので適当に0.5と置いています
        self.loss = {'loss':'pinball_moreau', 'gamma':0.5}
        self.range_func_est_ave, self.coverage_db = error(func_est=self.func_est_final, gt=self.grd_truth, Iter=self.Iter, method = self.ACI)
        print("-----------------------------------")
        print("error")
        print(10 * np.log10(self.coverage_db[2, 0:5]).reshape(1, -1))
        print(np.argmin(self.coverage_db[2]).reshape(1, -1))
        print(np.min(10 * np.log10(self.coverage_db[2])).reshape(1, -1))

    def save_ACI(self):
        data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma'])+ '/step=' + str(self.gamma) 
        mkdir(data_path, exist_ok=True) 
        data_path = data_path + '/ACI.npz'
        np.savez_compressed(data_path, coverage=self.coverage, coverage_all=self.coverage_all, range_ave=self.range_func_est_ave, coverage_db=self.coverage_db, func_est=self.func_est_final, input=self.input, rangeA=self.rangeA, box = self.box)

class ACIlearning_hal():
    def __init__(self, Iter, alpha):
        # Data LOADING
        alpha_range = round(alpha[1] - alpha[0], 3)
        self.alpha = alpha
        self.Iter = Iter
        
        self.data_path_temp = 'result/text/dim=' + str(config.input_dim) + '/' + str(alpha_range)
        self.data_path = self.data_path_temp + '/'
        mkdir(self.data_path, exist_ok=True)
             
    def eval_ACI(self, coverage, func_est_final, input, adaptErrSeq, rangeA, box, gamma, func_est):
        self.coverage = coverage
        self.coverage_all = adaptErrSeq
        self.grd_truth = ground_truth
        self.func_est_final = func_est_final
        self.func_est = func_est
        self.input = input
        self.rangeA = rangeA
        self.box = box
        self.gamma = gamma
        self.ACI = {'method':'Kernel', 'variable':config.coherence, 'dict_band':config.dict_band_multi, 'save_name':'multi_kernel', 'processing':'online'}
        self.loss = {'loss':'pinball_moreau', 'gamma':0.5}
        print("-----------------------------------")
        print("error")

    def save_ACI(self, savename):
        data_path = self.data_path + '/online/' + '/' + str(savename)
        mkdir(data_path, exist_ok=True) 
        data_path = data_path + '/ACI.npz'
        np.savez_compressed(data_path, coverage=self.coverage, coverage_all=self.coverage_all, func_est=self.func_est_final, input=self.input, rangeA=self.rangeA, box = self.box)
        print(data_path)

    def save_ACI_trial(self, trial):
        data_path = self.data_path + '/trial=' + str(trial) + '/' + 'online/' + 'var_type=' + str(config.var_type) + '/step' + str(config.step_ACI)
        mkdir(data_path, exist_ok=True) 
        data_path = data_path + '/ACI.npz'
        np.savez_compressed(data_path, coverage=self.coverage, coverage_all=self.coverage_all, func_est=self.func_est_final, input=self.input, rangeA=self.rangeA, box = self.box)
    
    def save_ACI_func(self, trial):
        data_path = self.data_path + '/trial=' + str(trial) + '/' + 'online/' + 'var_type=' + str(config.var_type) + '/step' + str(config.step_ACI)
        mkdir(data_path, exist_ok=True) 
        data_path = data_path + '/func.npz'
        np.savez_compressed(data_path, func_est=self.func_est)