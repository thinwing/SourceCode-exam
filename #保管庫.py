import numpy as np
import configuration.config as config
import configuration.address as address 
from algorithms import *
from os import makedirs as mkdir
from range_get import range_get
from algorithms.online.loss_function import updating
import csv

def gt(data_path, observation, noise, data, alpha):
    sr, grd_truth, same_range, range_gt_ave = ground_truth(output_true_test=data['output_true_test'], output_test=observation['output_test'], noise=noise['noise_test'], alpha=alpha)
    #sr, grd_truth, same_range, range_gt_ave = ground_truth2(output_true_test=data['output_true_test'], output_test=observation['output_test'], noise=noise['noise_test'], alpha=alpha)
    data_path_temp = data_path + '/base'
    mkdir(data_path_temp, exist_ok=True)
    data_path = data_path_temp + '/' + str(address.same_range['save_name']) + '.npz'
    np.savez_compressed(data_path, func_est=sr, range_ave=same_range)
    data_path = data_path_temp + '/' + str(address.ground_truth['save_name']) + '.npz'
    np.savez_compressed(data_path, func_est=grd_truth, range_ave=range_gt_ave)
    data_path = data_path_temp + '/exp_data.npz'
    np.savez_compressed(data_path, input_train=data['input_train'], input_test=data['input_test'], output_true_train=data['output_true_train'], output_true_test=data['output_true_test'], observation_train=observation['output_train'], observation_test=observation['output_test'])
    return sr

def gtCQR(data_path, observation, noise, data, alpha):
    true_a, true_b, true_c = np.array_split(data['output_true_test'], 3, 0)
    obse_a, obse_b, obse_c = np.array_split(observation['output_test'], 3, 0)
    noise_a,noise_b,noise_c = np.array_split(noise['noise_test'], 3, 0)
    #sr, grd_truth, same_range, range_gt_ave = ground_truth(output_true_test=true_c, output_test=obse_c, noise=noise_c, alpha=alpha)
    true_x, true_d = np.array_split(true_c, 2, 0)
    obse_x, obse_d = np.array_split(obse_c, 2, 0)
    noise_x,noise_d = np.array_split(noise_c, 2, 0)
    sr, grd_truth, same_range, range_gt_ave = ground_truth(output_true_test=true_d, output_test=obse_d, noise=noise_d, alpha=alpha)
    sr2, grd_truth2, same_range2, range_gt_ave2 = ground_truth(output_true_test=data['output_true_test'], output_test=observation['output_test'], noise=noise['noise_test'], alpha=alpha)
    data_path_temp = data_path + '/base/CQRF'
    mkdir(data_path_temp, exist_ok=True)
    data_path = data_path_temp + '/' + str(address.same_range['save_name']) + '.npz'
    np.savez_compressed(data_path, func_est=sr2, range_ave=same_range2)
    data_path = data_path_temp + '/' + str(address.ground_truth['save_name']) + '.npz'
    np.savez_compressed(data_path, func_est=grd_truth2, range_ave=range_gt_ave2)
    data_path = data_path_temp + '/exp_data.npz'
    np.savez_compressed(data_path, input_train=data['input_train'], input_test=data['input_test'], output_true_train=data['output_true_train'], output_true_test=data['output_true_test'], observation_train=observation['output_train'], observation_test=observation['output_test']) 
    return sr, sr2

class base_learning_hi():
    def __init__(self, observation, noise, data, alpha, method, trial, outlier_rate):
        # Data LOADING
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
        self.Iter = int(len(self.output_test)/3)
        self.method = method
        
        self.data_path_temp = 'result/text/dim=' + str(len(self.input_train[0])) + '/' + str(noise['noise_type']) + '/' + str(observation['outlier_type']) + '/outlier_rate=' + str(outlier_rate) + '/Iter=' + str(self.Iter) + '/alpha=' + str(alpha_range) 
        self.data_path = self.data_path_temp + '/hi/trial=' + str(trial) + '/'
        mkdir(self.data_path, exist_ok=True)
             
    def eval(self, ground_truth):
        self.coverage_all = coverage(func_est=self.func_est_final, output_test=self.output_test, alpha=self.alpha, Iter=self.Iter, method=self.method)
        # print(self.coverage_all)
        self.coverage = coverage(func_est=self.func_est_final, output_test=self.output_test, alpha=self.alpha, Iter=self.Iter, method=self.method)
        print("-----------------------------------")
        num_div = int(len(self.coverage[0]) / 10)
        print("coverage_")
        for i in range(10):
            print(self.coverage[0,i*num_div:i*num_div+5].reshape(1, -1))
        print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        for i in range(10):
            print(self.coverage[1,i*num_div:i*num_div+5].reshape(1, -1))

        print("^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
        print("coverage")
        for i in range(10):
            print((self.coverage[1,i*num_div:i*num_div+5] - self.coverage[0,i*num_div:i*num_div+5]).reshape(1, -1))
        self.range_func_est_ave, self.coverage_db = error(func_est=self.func_est_final, gt=ground_truth, Iter=self.Iter, method=self.method)
        print("-----------------------------------")
        print("error")
        print(10 * np.log10(self.coverage_db[2]).reshape(1, -1))
        print(np.argmin(self.coverage_db[2]).reshape(1, -1))
        print(np.min(10 * np.log10(self.coverage_db[2])).reshape(1, -1))

class online_learning_hi(base_learning_hi):
    def pre_learning(self):
        ol = eval(self.method['method'])(input=self.input_train, dict_band=self.method['dict_band'])
        ol.dict_define(self.method['variable'])
        self.kernel_vector = ol.kernel_vector(self.input_train)
        self.kernel_vector_eval = ol.kernel_vector(self.input_test)
        
    def learning(self, loss):
        self.loss = loss

        if loss['loss'] == 'pmc_online':
            prim = primal(alpha=self.alpha, loss=loss , Iter=self.Iter, kernel_vector=self.kernel_vector, kernel_vector_eval=self.kernel_vector_eval, output_train=self.output_train)
            self.func_est = prim.learning(step_size=config.parameter_pdm, regular=config.regular_pdm)
            self.func_est_final = self.func_est[:, - 1, :]
            self.Iter = prim.Iter

        elif loss['loss'] == 'pmc_batch':
            prim = primal_batch(alpha=self.alpha, loss=loss , Iter=config.Iter_batch, kernel_vector=self.kernel_vector, kernel_vector_eval=self.kernel_vector_eval, output_train=self.output_train)
            self.func_est = prim.learning(step_size=config.parameter_pdm, regular=config.regular_pdm)
            self.func_est_final = self.func_est[:, - 1, :]
            self.Iter = prim.Iter

        else:
            print(self.Iter)
            #self.input_a, self.input_b, self.input_c = np.array_split(self.input_test, 3, 0)
            #self.input_d = np.vstack((self.input_a, self.input_b))
            #self.input_e, self.input_f = np.array_split(self.input_c, 2, 0)
            #self.input_g = np.vstack((self.input_d, self.input_e))
            #self.output_a, self.output_b, self.output_c = np.array_split(self.output_test, 3, 0)
            #self.output_d = np.vstack((self.output_a, self.output_b))
            #self.output_e, self.output_f = np.array_split(self.output_c, 2, 0)
            #self.output_g = np.vstack((self.output_d, self.output_e))
            
            #self.input_tr = self.input_g
            #self.output_tr = self.output_g
            #self.input_ca = self.input_g
            #self.output_ca = self.output_g
            #self.input_te = self.input_f
            #self.output_te = self.output_f
            
            #self.input_a, self.input_b, self.input_c = np.array_split(self.input_test, 3, 0)
            #self.input_d = np.vstack((self.input_a, self.input_b))
            #self.input_e, self.input_f = np.array_split(self.input_c, 2, 0)
            #self.output_a, self.output_b, self.output_c = np.array_split(self.output_test, 3, 0)
            #self.output_d = np.vstack((self.output_a, self.output_b))
            #self.output_e, self.output_f = np.array_split(self.output_c, 2, 0)
            
            #self.input_tr = self.input_d
            #self.output_tr = self.output_d
            #self.input_ca = self.input_e
            #self.output_ca = self.output_e
            #self.input_te = self.input_f
            #self.output_te = self.output_f
            self.last_sixth1 = self.input_test[-int(len(self.input_test)*1 / 5):]
            self.last_sixth2 = self.output_test[-int(len(self.output_test)*1 / 5):]

            self.last_sixthX = self.output_true_test[-int(len(self.output_test)*1 / 5):]

            # 最初の5/6をランダムに4/6と1/6に振り分ける
            self.first_five_sixths_array1 = self.input_test[:-int(len(self.input_test)*1 / 5)]
            self.first_five_sixths_array2 = self.output_test[:-int(len(self.output_test)*1 / 5)]

            self.first_five_sixths_arrayX = self.output_true_test[:-int(len(self.output_test)*1 / 5)]

            #self.permutation_indices_array1 = np.random.permutation(len(self.first_five_sixths_array1))

            #self.five_sixths_array1 = self.input_test[self.permutation_indices_array1]
            #self.five_sixths_array2 = self.output_test[self.permutation_indices_array1]

            #self.split_index = int(len(self.first_five_sixths_array1) * 4/5)

            #self.first_part1 = self.five_sixths_array1[:self.split_index]
            #self.second_part1 = self.five_sixths_array1[self.split_index:]

            #self.first_part2 = self.five_sixths_array2[:self.split_index]
            #self.second_part2 = self.five_sixths_array2[self.split_index:]
            
            self.first_part1 = self.first_five_sixths_array1[:-int(len(self.input_test)*1 / 5)]
            self.second_part1 = self.first_five_sixths_array1[-int(len(self.input_test)*1 / 5):]
            self.first_part2 = self.first_five_sixths_array2[:-int(len(self.input_test)*1 / 5)]
            self.second_part2 = self.first_five_sixths_array2[-int(len(self.input_test)*1 / 5):]

            #self.first_partX = self.first_five_sixths_arrayX[:-int(len(self.input_test)*1 / 5)]
            #elf.second_partX = self.first_five_sixths_arrayX[-int(len(self.input_test)*1 / 5):]
            
            self.input_tr = self.first_part1
            self.output_tr = self.first_part2
            self.input_ca = self.second_part1
            self.output_ca = self.second_part2
            self.input_te = self.last_sixth1
            self.output_te = self.last_sixth2
            self.Iter_tr = len(self.input_tr)
            self.Iter_te = len(self.input_te)
            #self.Iter_ca = len(self.input_ca)
 
            #self.output_caX = self.second_partX
            #self.output_teX = self.last_sixthX

            ol_tr = eval(self.method['method'])(input=self.first_five_sixths_array1, dict_band=self.method['dict_band'])        
            ol_tr.dict_define(self.method['variable'])
            self.train_vector = ol_tr.kernel_vector(self.input_tr)
            #トレーニングセットで重み計算
            gd = grad(alpha=self.alpha, loss=loss, Iter=self.Iter_tr, kernel_vector=self.train_vector, kernel_vector_eval=self.train_vector, output_train=self.output_tr)
            self.learned = gd.learning(step_size=config.step_size)
            self.func_est = self.learned[0]
            self.func_est_fin = np.zeros([len(self.alpha), 1, len(self.output_train)])      
            #self.func_est_fin = self.func_est[:, - 1, :]
            self.kernel_weight = self.learned[1]
            self.times = np.zeros(self.Iter_te)
            self.range = np.zeros(self.Iter_te)
            self.alphat = config.alpha_range
            self.box = np.zeros((3,self.Iter_te))
            for i in range(self.Iter_te):
                self.calib_vector = ol_tr.kernel_vector(self.input_ca)
                #キャリブレーションセットで区間構築
                self.func_calib = np.zeros([len(self.alpha), 1, len(self.output_ca)])      
                for a in range(len(self.alpha)):
                    self.func_calib[a,:,:] = np.dot(self.kernel_weight[a].T, self.calib_vector)
                self.func_low_c = self.func_calib[0].T
                self.func_high_c = self.func_calib[1].T
                self.func_hi=self.func_high_c.reshape(-1, 1)
                self.scores_c = np.maximum(self.output_ca - self.func_high_c.reshape(-1, 1), self.func_low_c.reshape(-1, 1) - self.output_ca)
                self.confQuantAdapt_c = np.percentile(self.scores_c, self.alphat * 100)
                print(self.alphat)
                print(self.confQuantAdapt_c)
                self.X_c = self.confQuantAdapt_c
                #ここまで時刻tでの予測区間推定
                #ここからt+1のデータがふくまれているかチェック
                #テストセットでカーネル計算
                if i == 0:
                    print('start')
                else:
                    self.Xrange = self.high_c[1] - self.low_c[0]
                    self.range[i-1] = np.sum(self.Xrange)/(len(self.high_c[1])) + 2*self.confQuantAdapt_c

                #テストセットでカーネル計算
                self.test_in = self.input_te[i]
                self.test_out = self.output_te[i]
                self.test_vector = ol_tr.kernel_vector(self.test_in)
                #テストセットで区間構築
                self.func_test = np.zeros([len(self.alpha), 1, len(self.test_in)])
                for a in range(len(self.alpha)):
                    self.func_test[a,:,:] = np.dot(self.kernel_weight[a].T, self.test_vector)
                self.func_low_t = self.func_test[0].T
                self.func_high_t = self.func_test[1].T            
                self.lower_t = self.func_low_t.reshape(-1, 1) - self.X_c.reshape(-1, 1)
                self.higher_t = self.func_high_t.reshape(-1, 1) + self.X_c.reshape(-1, 1)
                if self.lower_t <= self.test_out <= self.higher_t:
                    self.times[i] = 1.0
                    self.alphat += 0.005*(config.alpha_range - 1)
                else:
                    self.alphat += 0.005*(config.alpha_range)
                
                self.test_in = self.test_in.reshape(-1, 1)
                self.test_out = self.test_out.reshape(-1, 1)
                
                self.new_vector = ol_tr.kernel_vector(self.input_ca[0])
                for a in range(len(self.alpha)):
                    self.kernel_weight[a] = updating(output=self.output_ca[0], kernel_vector=self.new_vector, step_size=config.step_size, alpha=self.alpha[a], kernel_weight=self.kernel_weight[a], loss=self.loss)
                
                self.input_ca = np.delete(self.input_ca, 0, axis=0)
                self.output_ca = np.delete(self.output_ca, 0, axis=0)
                self.input_ca = np.vstack((self.input_ca,self.test_in))
                self.output_ca = np.vstack((self.output_ca,self.test_out))

                #self.output_caX = np.delete(self.output_caX, 0, axis=0)
                #self.output_caX = np.vstack((self.output_caX,self.output_teX[i]))

            self.calib_vector = ol_tr.kernel_vector(self.input_ca)
            #キャリブレーションセットで区間構築
            self.func_calib = np.zeros([len(self.alpha), 1, len(self.output_ca)])      
            for a in range(len(self.alpha)):
                self.func_calib[a,:,:] = np.dot(self.kernel_weight[a].T, self.calib_vector)
            self.func_low_c = self.func_calib[0].T
            self.func_high_c = self.func_calib[1].T
            self.func_hi=self.func_high_c.reshape(-1, 1)
            self.scores_c = np.maximum(self.output_ca - self.func_high_c.reshape(-1, 1), self.func_low_c.reshape(-1, 1) - self.output_ca)
            self.confQuantAdapt_c = np.percentile(self.scores_c, self.alphat * 100)
            print(self.alphat)
            print(self.confQuantAdapt_c)
            self.X_c = self.confQuantAdapt_c
            self.final_vector = ol_tr.kernel_vector(self.input_train)
            for a in range(len(self.alpha)):
                self.func_est_fin[a,:,:] = np.dot(self.kernel_weight[a].T, self.final_vector)
            self.XX = np.full([len(self.input_train), 1], self.confQuantAdapt_c)
            self.func_low_f = self.func_est_fin[0].T
            self.func_high_f = self.func_est_fin[1].T
            self.lower_f = self.func_low_f.reshape(-1, 1) - self.XX.reshape(-1, 1)
            self.higher_f = self.func_high_f.reshape(-1, 1) + self.XX.reshape(-1, 1)
            self.func_est_final = np.hstack((self.lower_f, self.higher_f)).T
            self.XXrange = self.func_est_final[1] - self.func_est_final[0]
            self.range[:,-1] = np.sum(self.XXrange)/len(self.input_train)


    def save(self):
        data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma']) + '/CQRF' 
        mkdir(data_path, exist_ok=True) 
        data_path = data_path + '/' + str(self.method['save_name']) + '.npz'
        print(data_path)
        np.savez_compressed(data_path, coverage=self.times, coverage_all=self.coverage, range_ave=self.range_func_est_ave, coverage_db=self.coverage_db, func_est=self.func_est_final, func_est_all=self.func_est_final, input_te = self.input_te, input_test = self.input_test)

class base_learning_lo():
    def __init__(self, observation, noise, data, alpha, method, trial, outlier_rate):
        # Data LOADING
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
        self.Iter = int(len(self.output_test)/3)
        self.method = method
        
        self.data_path_temp = 'result/text/dim=' + str(len(self.input_train[0])) + '/' + str(noise['noise_type']) + '/' + str(observation['outlier_type']) + '/outlier_rate=' + str(outlier_rate) + '/Iter=' + str(self.Iter) + '/alpha=' + str(alpha_range) 
        self.data_path = self.data_path_temp + '/lo/trial=' + str(trial) + '/'
        mkdir(self.data_path, exist_ok=True)
             
    def eval(self, ground_truth):
        self.coverage_all = coverage(func_est=self.func_est_final, output_test=self.output_test, alpha=self.alpha, Iter=self.Iter, method=self.method)
        # print(self.coverage_all)
        self.coverage = coverage(func_est=self.func_est_final, output_test=self.output_test, alpha=self.alpha, Iter=self.Iter, method=self.method)
        print("-----------------------------------")
        num_div = int(len(self.coverage[0]) / 10)
        print("coverage_")
        for i in range(10):
            print(self.coverage[0,i*num_div:i*num_div+5].reshape(1, -1))
        print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        for i in range(10):
            print(self.coverage[1,i*num_div:i*num_div+5].reshape(1, -1))

        print("^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
        print("coverage")
        for i in range(10):
            print((self.coverage[1,i*num_div:i*num_div+5] - self.coverage[0,i*num_div:i*num_div+5]).reshape(1, -1))
        self.range_func_est_ave, self.coverage_db = error(func_est=self.func_est_final, gt=ground_truth, Iter=self.Iter, method=self.method)
        print("-----------------------------------")
        print("error")
        print(10 * np.log10(self.coverage_db[2]).reshape(1, -1))
        print(np.argmin(self.coverage_db[2]).reshape(1, -1))
        print(np.min(10 * np.log10(self.coverage_db[2])).reshape(1, -1))

class online_learning_lo(base_learning_lo):
    def pre_learning(self):
        ol = eval(self.method['method'])(input=self.input_train, dict_band=self.method['dict_band'])
        ol.dict_define(self.method['variable'])
        self.kernel_vector = ol.kernel_vector(self.input_train)
        self.kernel_vector_eval = ol.kernel_vector(self.input_test)
        
    def learning(self, loss):
        self.loss = loss

        if loss['loss'] == 'pmc_online':
            prim = primal(alpha=self.alpha, loss=loss , Iter=self.Iter, kernel_vector=self.kernel_vector, kernel_vector_eval=self.kernel_vector_eval, output_train=self.output_train)
            self.func_est = prim.learning(step_size=config.parameter_pdm, regular=config.regular_pdm)
            self.func_est_final = self.func_est[:, - 1, :]
            self.Iter = prim.Iter

        elif loss['loss'] == 'pmc_batch':
            prim = primal_batch(alpha=self.alpha, loss=loss , Iter=config.Iter_batch, kernel_vector=self.kernel_vector, kernel_vector_eval=self.kernel_vector_eval, output_train=self.output_train)
            self.func_est = prim.learning(step_size=config.parameter_pdm, regular=config.regular_pdm)
            self.func_est_final = self.func_est[:, - 1, :]
            self.Iter = prim.Iter

        else:
            print(self.Iter)
            #self.input_a, self.input_b, self.input_c = np.array_split(self.input_test, 3, 0)
            #self.input_d = np.vstack((self.input_a, self.input_b))
            #self.input_e, self.input_f = np.array_split(self.input_c, 2, 0)
            #self.input_g = np.vstack((self.input_d, self.input_e))
            #self.output_a, self.output_b, self.output_c = np.array_split(self.output_test, 3, 0)
            #self.output_d = np.vstack((self.output_a, self.output_b))
            #self.output_e, self.output_f = np.array_split(self.output_c, 2, 0)
            #self.output_g = np.vstack((self.output_d, self.output_e))
            
            #self.input_tr = self.input_g
            #self.output_tr = self.output_g
            #self.input_ca = self.input_g
            #self.output_ca = self.output_g
            #self.input_te = self.input_f
            #self.output_te = self.output_f
            
            #self.input_a, self.input_b, self.input_c = np.array_split(self.input_test, 3, 0)
            #self.input_d = np.vstack((self.input_a, self.input_b))
            #self.input_e, self.input_f = np.array_split(self.input_c, 2, 0)
            #self.output_a, self.output_b, self.output_c = np.array_split(self.output_test, 3, 0)
            #self.output_d = np.vstack((self.output_a, self.output_b))
            #self.output_e, self.output_f = np.array_split(self.output_c, 2, 0)
            
            #self.input_tr = self.input_d
            #self.output_tr = self.output_d
            #self.input_ca = self.input_e
            #self.output_ca = self.output_e
            #self.input_te = self.input_f
            #self.output_te = self.output_f
            self.last_sixth1 = self.input_test[-int(len(self.input_test)*1 / 5):]
            self.last_sixth2 = self.output_test[-int(len(self.output_test)*1 / 5):]

            self.last_sixthX = self.output_true_test[-int(len(self.output_test)*1 / 5):]

            # 最初の5/6をランダムに4/6と1/6に振り分ける
            self.first_five_sixths_array1 = self.input_test[:-int(len(self.input_test)*1 / 5)]
            self.first_five_sixths_array2 = self.output_test[:-int(len(self.output_test)*1 / 5)]

            self.first_five_sixths_arrayX = self.output_true_test[:-int(len(self.output_test)*1 / 5)]

            #self.permutation_indices_array1 = np.random.permutation(len(self.first_five_sixths_array1))

            #self.five_sixths_array1 = self.input_test[self.permutation_indices_array1]
            #self.five_sixths_array2 = self.output_test[self.permutation_indices_array1]

            #self.split_index = int(len(self.first_five_sixths_array1) * 4/5)

            #self.first_part1 = self.five_sixths_array1[:self.split_index]
            #self.second_part1 = self.five_sixths_array1[self.split_index:]

            #self.first_part2 = self.five_sixths_array2[:self.split_index]
            #self.second_part2 = self.five_sixths_array2[self.split_index:]
            
            self.first_part1 = self.first_five_sixths_array1[:-int(len(self.input_test)*1 / 5)]
            self.second_part1 = self.first_five_sixths_array1[-int(len(self.input_test)*1 / 5):]
            self.first_part2 = self.first_five_sixths_array2[:-int(len(self.input_test)*1 / 5)]
            self.second_part2 = self.first_five_sixths_array2[-int(len(self.input_test)*1 / 5):]

            #self.first_partX = self.first_five_sixths_arrayX[:-int(len(self.input_test)*1 / 5)]
            #elf.second_partX = self.first_five_sixths_arrayX[-int(len(self.input_test)*1 / 5):]
            
            self.input_tr = self.first_part1
            self.output_tr = self.first_part2
            self.input_ca = self.second_part1
            self.output_ca = self.second_part2
            self.input_te = self.last_sixth1
            self.output_te = self.last_sixth2
            self.Iter_tr = len(self.input_tr)
            self.Iter_te = len(self.input_te)
            #self.Iter_ca = len(self.input_ca)
 
            #self.output_caX = self.second_partX
            #self.output_teX = self.last_sixthX

            ol_tr = eval(self.method['method'])(input=self.first_five_sixths_array1, dict_band=self.method['dict_band'])        
            ol_tr.dict_define(self.method['variable'])
            self.train_vector = ol_tr.kernel_vector(self.input_tr)
            #トレーニングセットで重み計算
            gd = grad(alpha=self.alpha, loss=loss, Iter=self.Iter_tr, kernel_vector=self.train_vector, kernel_vector_eval=self.train_vector, output_train=self.output_tr)
            self.learned = gd.learning(step_size=config.step_size)
            self.func_est = self.learned[0]
            self.func_est_fin = np.zeros([len(self.alpha), 1, len(self.output_train)])      
            #self.func_est_fin = self.func_est[:, - 1, :]
            self.kernel_weight = self.learned[1]
            self.times = np.zeros(self.Iter_te)
            self.range = np.zeros(self.Iter_te)
            self.alphat = config.alpha_range
            self.box = np.zeros((3,self.Iter_te))
            for i in range(self.Iter_te):
                self.calib_vector = ol_tr.kernel_vector(self.input_ca)
                #キャリブレーションセットで区間構築
                self.func_calib = np.zeros([len(self.alpha), 1, len(self.output_ca)])      
                for a in range(len(self.alpha)):
                    self.func_calib[a,:,:] = np.dot(self.kernel_weight[a].T, self.calib_vector)
                self.func_low_c = self.func_calib[0].T
                self.func_high_c = self.func_calib[1].T
                self.func_hi=self.func_high_c.reshape(-1, 1)
                self.scores_c = np.maximum(self.output_ca - self.func_high_c.reshape(-1, 1), self.func_low_c.reshape(-1, 1) - self.output_ca)
                self.confQuantAdapt_c = np.percentile(self.scores_c, self.alphat * 100)
                print(self.alphat)
                print(self.confQuantAdapt_c)
                self.X_c = self.confQuantAdapt_c
                #ここまで時刻tでの予測区間推定
                #ここからt+1のデータがふくまれているかチェック
                #テストセットでカーネル計算
                if i == 0:
                    print('start')
                else:
                    self.Xrange = self.func_high_c - self.func_low_c
                    self.range[i-1] = np.sum(self.Xrange)/(len(self.Xrange)) + 2*self.confQuantAdapt_c
                    self.gt_c = self.gt[:,calpoints]
                    self.func_est_c = np.hstack((self.func_low_c, self.func_high_c)).T
                    self.range_func_est_ave, self.coverage_db = error(func_est=self.func_est_c, gt=self.gt_c, Iter=len(lower), method = self.method)

                #テストセットでカーネル計算
                self.test_in = self.input_te[i]
                self.test_out = self.output_te[i]
                self.test_vector = ol_tr.kernel_vector(self.test_in)
                #テストセットで区間構築
                self.func_test = np.zeros([len(self.alpha), 1, len(self.test_in)])
                for a in range(len(self.alpha)):
                    self.func_test[a,:,:] = np.dot(self.kernel_weight[a].T, self.test_vector)
                self.func_low_t = self.func_test[0].T
                self.func_high_t = self.func_test[1].T            
                self.lower_t = self.func_low_t.reshape(-1, 1) - self.X_c.reshape(-1, 1)
                self.higher_t = self.func_high_t.reshape(-1, 1) + self.X_c.reshape(-1, 1)
                if self.lower_t <= self.test_out <= self.higher_t:
                    self.times[i] = 1.0
                    self.alphat += 0.005*(config.alpha_range - 1)
                else:
                    self.alphat += 0.005*(config.alpha_range)
                
                self.test_in = self.test_in.reshape(-1, 1)
                self.test_out = self.test_out.reshape(-1, 1)
                
                self.new_vector = ol_tr.kernel_vector(self.input_ca[0])
                for a in range(len(self.alpha)):
                    self.kernel_weight[a] = updating(output=self.output_ca[0], kernel_vector=self.new_vector, step_size=config.step_size, alpha=self.alpha[a], kernel_weight=self.kernel_weight[a], loss=self.loss)

                self.input_ca = np.delete(self.input_ca, 0, axis=0)
                self.output_ca = np.delete(self.output_ca, 0, axis=0)
                self.input_ca = np.vstack((self.input_ca,self.test_in))
                self.output_ca = np.vstack((self.output_ca,self.test_out))

            self.final_vector = ol_tr.kernel_vector(self.input_train)
            for a in range(len(self.alpha)):
                self.func_est_fin[a,:,:] = np.dot(self.kernel_weight[a].T, self.final_vector)
            self.XX = np.full([len(self.input_train), 1], self.confQuantAdapt_c)
            self.func_low_f = self.func_est_fin[0].T
            self.func_high_f = self.func_est_fin[1].T
            self.lower_f = self.func_low_f.reshape(-1, 1) - self.XX.reshape(-1, 1)
            self.higher_f = self.func_high_f.reshape(-1, 1) + self.XX.reshape(-1, 1)
            self.func_est_final = np.hstack((self.lower_f, self.higher_f)).T

    def save(self):
        data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma']) + '/CQRF' 
        mkdir(data_path, exist_ok=True) 
        data_path = data_path + '/' + str(self.method['save_name']) + '.npz'
        print(data_path)
        np.savez_compressed(data_path, coverage=self.times, coverage_all=self.coverage, range_ave=self.range_func_est_ave, coverage_db=self.coverage_db, func_est=self.func_est_final, func_est_all=self.func_est_final, input_te = self.input_te, input_test = self.input_test)

class base_learning_hal():
    def __init__(self, observation, noise, data, alpha, method, trial, outlier_rate):
        # Data LOADING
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
        self.Iter = int(len(self.output_test)/3)
        self.method = method
        
        self.data_path_temp = 'result/text/dim=' + str(len(self.input_train[0])) + '/' + str(noise['noise_type']) + '/' + str(observation['outlier_type']) + '/outlier_rate=' + str(outlier_rate) + '/Iter=' + str(self.Iter) + '/alpha=' + str(alpha_range) 
        self.data_path = self.data_path_temp + '/hal/trial=' + str(trial) + '/'
        mkdir(self.data_path, exist_ok=True)
             
    def eval(self, ground_truth):
        self.coverage_all = coverage(func_est=self.func_est_final, output_test=self.output_test, alpha=self.alpha, Iter=self.Iter, method=self.method)
        # print(self.coverage_all)
        self.coverage = coverage(func_est=self.func_est_final, output_test=self.output_test, alpha=self.alpha, Iter=self.Iter, method=self.method)
        print("-----------------------------------")
        num_div = int(len(self.coverage[0]) / 10)
        print("coverage_")
        for i in range(10):
            print(self.coverage[0,i*num_div:i*num_div+5].reshape(1, -1))
        print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        for i in range(10):
            print(self.coverage[1,i*num_div:i*num_div+5].reshape(1, -1))

        print("^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
        print("coverage")
        for i in range(10):
            print((self.coverage[1,i*num_div:i*num_div+5] - self.coverage[0,i*num_div:i*num_div+5]).reshape(1, -1))
        self.range_func_est_ave, self.coverage_db = error(func_est=self.func_est_final, gt=ground_truth, Iter=self.Iter, method=self.method)
        print("-----------------------------------")
        print("error")
        print(10 * np.log10(self.coverage_db[2]).reshape(1, -1))
        print(np.argmin(self.coverage_db[2]).reshape(1, -1))
        print(np.min(10 * np.log10(self.coverage_db[2])).reshape(1, -1))

class online_learning_hal(base_learning_hal):
    def pre_learning(self):
        ol = eval(self.method['method'])(input=self.input_train, dict_band=self.method['dict_band'])
        ol.dict_define(self.method['variable'])
        self.kernel_vector = ol.kernel_vector(self.input_train)
        self.kernel_vector_eval = ol.kernel_vector(self.input_test)
        
    def learning(self, loss):
        self.loss = loss

        if loss['loss'] == 'pmc_online':
            prim = primal(alpha=self.alpha, loss=loss , Iter=self.Iter, kernel_vector=self.kernel_vector, kernel_vector_eval=self.kernel_vector_eval, output_train=self.output_train)
            self.func_est = prim.learning(step_size=config.parameter_pdm, regular=config.regular_pdm)
            self.func_est_final = self.func_est[:, - 1, :]
            self.Iter = prim.Iter

        elif loss['loss'] == 'pmc_batch':
            prim = primal_batch(alpha=self.alpha, loss=loss , Iter=config.Iter_batch, kernel_vector=self.kernel_vector, kernel_vector_eval=self.kernel_vector_eval, output_train=self.output_train)
            self.func_est = prim.learning(step_size=config.parameter_pdm, regular=config.regular_pdm)
            self.func_est_final = self.func_est[:, - 1, :]
            self.Iter = prim.Iter

        else:
            print(self.Iter)
            #self.input_a, self.input_b, self.input_c = np.array_split(self.input_test, 3, 0)
            #self.input_d = np.vstack((self.input_a, self.input_b))
            #self.input_e, self.input_f = np.array_split(self.input_c, 2, 0)
            #self.input_g = np.vstack((self.input_d, self.input_e))
            #self.output_a, self.output_b, self.output_c = np.array_split(self.output_test, 3, 0)
            #self.output_d = np.vstack((self.output_a, self.output_b))
            #self.output_e, self.output_f = np.array_split(self.output_c, 2, 0)
            #self.output_g = np.vstack((self.output_d, self.output_e))
            
            #self.input_tr = self.input_g
            #self.output_tr = self.output_g
            #self.input_ca = self.input_g
            #self.output_ca = self.output_g
            #self.input_te = self.input_f
            #self.output_te = self.output_f
            
            #self.input_a, self.input_b, self.input_c = np.array_split(self.input_test, 3, 0)
            #self.input_d = np.vstack((self.input_a, self.input_b))
            #self.input_e, self.input_f = np.array_split(self.input_c, 2, 0)
            #self.output_a, self.output_b, self.output_c = np.array_split(self.output_test, 3, 0)
            #self.output_d = np.vstack((self.output_a, self.output_b))
            #self.output_e, self.output_f = np.array_split(self.output_c, 2, 0)
            
            #self.input_tr = self.input_d
            #self.output_tr = self.output_d
            #self.input_ca = self.input_e
            #self.output_ca = self.output_e
            #self.input_te = self.input_f
            #self.output_te = self.output_f
            self.last_sixth1 = self.input_test[-int(len(self.input_test)*1 / 5):]
            self.last_sixth2 = self.output_test[-int(len(self.output_test)*1 / 5):]

            self.last_sixthX = self.output_true_test[-int(len(self.output_test)*1 / 5):]

            # 最初の5/6をランダムに4/6と1/6に振り分ける
            self.first_five_sixths_array1 = self.input_test[:-int(len(self.input_test)*1 / 5)]
            self.first_five_sixths_array2 = self.output_test[:-int(len(self.output_test)*1 / 5)]

            self.first_five_sixths_arrayX = self.output_true_test[:-int(len(self.output_test)*1 / 5)]

            #self.permutation_indices_array1 = np.random.permutation(len(self.first_five_sixths_array1))

            #self.five_sixths_array1 = self.input_test[self.permutation_indices_array1]
            #self.five_sixths_array2 = self.output_test[self.permutation_indices_array1]

            #self.split_index = int(len(self.first_five_sixths_array1) * 4/5)

            #self.first_part1 = self.five_sixths_array1[:self.split_index]
            #self.second_part1 = self.five_sixths_array1[self.split_index:]

            #self.first_part2 = self.five_sixths_array2[:self.split_index]
            #self.second_part2 = self.five_sixths_array2[self.split_index:]
            
            self.first_part1 = self.first_five_sixths_array1[:-int(len(self.input_test)*1 / 5)]
            self.second_part1 = self.first_five_sixths_array1[-int(len(self.input_test)*1 / 5):]
            self.first_part2 = self.first_five_sixths_array2[:-int(len(self.input_test)*1 / 5)]
            self.second_part2 = self.first_five_sixths_array2[-int(len(self.input_test)*1 / 5):]

            #self.first_partX = self.first_five_sixths_arrayX[:-int(len(self.input_test)*1 / 5)]
            #elf.second_partX = self.first_five_sixths_arrayX[-int(len(self.input_test)*1 / 5):]
            
            self.input_tr = self.first_part1
            self.output_tr = self.first_part2
            self.input_ca = self.second_part1
            self.output_ca = self.second_part2
            self.input_te = self.last_sixth1
            self.output_te = self.last_sixth2
            self.Iter_tr = len(self.input_tr)
            self.Iter_te = len(self.input_te)
            #self.Iter_ca = len(self.input_ca)
 
            #self.output_caX = self.second_partX
            #self.output_teX = self.last_sixthX

            ol_tr = eval(self.method['method'])(input=self.first_five_sixths_array1, dict_band=self.method['dict_band'])        
            ol_tr.dict_define(self.method['variable'])
            self.train_vector = ol_tr.kernel_vector(self.input_tr)
            #トレーニングセットで重み計算
            gd = grad(alpha=self.alpha, loss=loss, Iter=self.Iter_tr, kernel_vector=self.train_vector, kernel_vector_eval=self.train_vector, output_train=self.output_tr)
            self.learned = gd.learning(step_size=config.step_size)
            self.func_est = self.learned[0]
            self.func_est_fin = np.zeros([len(self.alpha), 1, len(self.output_train)])      
            #self.func_est_fin = self.func_est[:, - 1, :]
            self.kernel_weight = self.learned[1]
            self.times = np.zeros(self.Iter_te)
            self.range = np.zeros(self.Iter_te)
            self.alphat = config.alpha_range
            self.box = np.zeros((3,self.Iter_te))
            for i in range(self.Iter_te):
                self.calib_vector = ol_tr.kernel_vector(self.input_ca)
                #キャリブレーションセットで区間構築
                self.func_calib = np.zeros([len(self.alpha), 1, len(self.output_ca)])      
                for a in range(len(self.alpha)):
                    self.func_calib[a,:,:] = np.dot(self.kernel_weight[a].T, self.calib_vector)
                self.func_low_c = self.func_calib[0].T
                self.func_high_c = self.func_calib[1].T
                self.func_hi=self.func_high_c.reshape(-1, 1)
                self.scores_c = np.maximum(self.output_ca - self.func_high_c.reshape(-1, 1), self.func_low_c.reshape(-1, 1) - self.output_ca)
                self.confQuantAdapt_c = np.percentile(self.scores_c, self.alphat * 100)
                print(self.alphat)
                print(self.confQuantAdapt_c)
                self.X_c = self.confQuantAdapt_c
                #ここまで時刻tでの予測区間推定
                #ここからt+1のデータがふくまれているかチェック
                #テストセットでカーネル計算
                if i == 0:
                    print('start')
                else:
                    self.ranumber = int(len(self.input_test)*4/5) + i
                    print(self.ranumber)
                    self.input_ran = self.input_train[:self.ranumber]
                    self.output_ran = self.output_train[:self.ranumber]
                    self.output_ran_true = self.output_true_train[:self.ranumber]
                    self.range_vector = ol_tr.kernel_vector(self.input_ran)
                    self.range_calib = np.zeros([len(self.alpha), 1, self.ranumber])
                    self.range_hi = self.range_calib[1] + self.X_C
                    self.range_lo = self.range_calib[0] - self.X_C
                    self.Xrange = np.zeros(self.ranumber)
                    for a in range(len(self.alpha)):
                        self.range_calib[a,:,:] = np.dot(self.kernel_weight[a].T, self.range_vector)
                    self.Xrange = self.range_hi[1] - self.range_lo[0]
                    self.range[i-1] = np.sum(self.Xrange)/self.ranumber
                    self.func_range = np.hstack((self.range_lo, self.range_hi)).T
                    #self.Xrange = self.func_high_c - self.func_low_c
                    #self.range[i-1] = np.sum(self.Xrange)/(len(self.func_high_c)) + 2*self.confQuantAdapt_c
                    self.sr = ground_truth3(output_true_test=self.output_ran_true, output_test=self.output_ran, alpha=self.alpha)
                    self.range_func_est_ave, self.coverage_db = error(func_est=self.func_range, gt=self.sr, Iter=self.ranumber, method = self.method)
                    self.coverage_db = np.array(self.coverage_db)
                    self.box[:,i-1] = self.coverage_db.flatten()
                
                self.test_in = self.input_te[i]
                self.test_out = self.output_te[i]
                self.test_vector = ol_tr.kernel_vector(self.test_in)
                #テストセットで区間構築
                self.func_test = np.zeros([len(self.alpha), 1, len(self.test_in)])
                for a in range(len(self.alpha)):
                    self.func_test[a,:,:] = np.dot(self.kernel_weight[a].T, self.test_vector)
                self.func_low_t = self.func_test[0].T
                self.func_high_t = self.func_test[1].T            
                self.lower_t = self.func_low_t.reshape(-1, 1) - self.X_c.reshape(-1, 1)
                self.higher_t = self.func_high_t.reshape(-1, 1) + self.X_c.reshape(-1, 1)
                if self.lower_t <= self.test_out <= self.higher_t:
                    self.times[i] = 1.0
                    self.alphat += 0.005*(config.alpha_range - 1)
                else:
                    self.alphat += 0.005*(config.alpha_range)
                
                self.test_in = self.test_in.reshape(-1, 1)
                self.test_out = self.test_out.reshape(-1, 1)
                
                self.new_vector = ol_tr.kernel_vector(self.input_ca[0])
                for a in range(len(self.alpha)):
                    self.kernel_weight[a] = updating(output=self.output_ca[0], kernel_vector=self.new_vector, step_size=config.step_size, alpha=self.alpha[a], kernel_weight=self.kernel_weight[a], loss=self.loss)
                
                self.input_ca = np.delete(self.input_ca, 0, axis=0)
                self.output_ca = np.delete(self.output_ca, 0, axis=0)
                self.input_ca = np.vstack((self.input_ca,self.test_in))
                self.output_ca = np.vstack((self.output_ca,self.test_out))

                #self.output_caX = np.delete(self.output_caX, 0, axis=0)
                #self.output_caX = np.vstack((self.output_caX,self.output_teX[i]))

            self.calib_vector = ol_tr.kernel_vector(self.input_ca)
            #キャリブレーションセットで区間構築
            self.func_calib = np.zeros([len(self.alpha), 1, len(self.output_ca)])      
            for a in range(len(self.alpha)):
                self.func_calib[a,:,:] = np.dot(self.kernel_weight[a].T, self.calib_vector)
            self.func_low_c = self.func_calib[0].T
            self.func_high_c = self.func_calib[1].T
            self.func_hi=self.func_high_c.reshape(-1, 1)
            self.scores_c = np.maximum(self.output_ca - self.func_high_c.reshape(-1, 1), self.func_low_c.reshape(-1, 1) - self.output_ca)
            self.confQuantAdapt_c = np.percentile(self.scores_c, self.alphat * 100)
            print(self.alphat)
            print(self.confQuantAdapt_c)
            self.X_c = self.confQuantAdapt_c
            self.final_vector = ol_tr.kernel_vector(self.input_train)
            for a in range(len(self.alpha)):
                self.func_est_fin[a,:,:] = np.dot(self.kernel_weight[a].T, self.final_vector)
            self.XX = np.full([len(self.input_train), 1], self.confQuantAdapt_c)
            self.func_low_f = self.func_est_fin[0].T
            self.func_high_f = self.func_est_fin[1].T
            self.lower_f = self.func_low_f.reshape(-1, 1) - self.XX.reshape(-1, 1)
            self.higher_f = self.func_high_f.reshape(-1, 1) + self.XX.reshape(-1, 1)
            self.func_est_final = np.hstack((self.lower_f, self.higher_f)).T
            self.XXrange = self.func_est_final[1] - self.func_est_final[0]
            self.range[:,-1] = np.sum(self.XXrange)/len(self.input_train)


    def save(self):
        data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma']) + '/CQRF' 
        mkdir(data_path, exist_ok=True) 
        data_path = data_path + '/' + str(self.method['save_name']) + '.npz'
        print(data_path)
        self.box[-1] = self.coverage_db.flatten()
        np.savez_compressed(data_path, coverage=self.times, coverage_all=self.coverage, range_ave=self.range_func_est_ave, coverage_db=self.coverage_db, func_est=self.func_est_final, func_est_all=self.func_est_final, input_te = self.input_te, input_test = self.input_test, range=self.range, box = self.box)

class base_learning():
    def __init__(self, observation, noise, data, alpha, method, trial, outlier_rate):
        # Data LOADING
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
        self.Iter = int(len(self.output_test)/3)
        self.method = method
        
        self.data_path_temp = 'result/text/dim=' + str(len(self.input_train[0])) + '/' + str(noise['noise_type']) + '/' + str(observation['outlier_type']) + '/outlier_rate=' + str(outlier_rate) + '/Iter=' + str(self.Iter) + '/alpha=' + str(alpha_range) 
        self.data_path = self.data_path_temp + '/trial=' + str(trial) + '/'
        mkdir(self.data_path, exist_ok=True)
             
    def eval(self, ground_truth):
        self.coverage_all = coverage(func_est=self.func_est_final, output_test=self.output_test, alpha=self.alpha, Iter=self.Iter, method=self.method)
        # print(self.coverage_all)
        self.coverage = coverage(func_est=self.func_est_final, output_test=self.output_test, alpha=self.alpha, Iter=self.Iter, method=self.method)
        print("-----------------------------------")
        num_div = int(len(self.coverage[0]) / 10)
        print("coverage_")
        for i in range(10):
            print(self.coverage[0,i*num_div:i*num_div+5].reshape(1, -1))
        print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        for i in range(10):
            print(self.coverage[1,i*num_div:i*num_div+5].reshape(1, -1))

        print("^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
        print("coverage")
        for i in range(10):
            print((self.coverage[1,i*num_div:i*num_div+5] - self.coverage[0,i*num_div:i*num_div+5]).reshape(1, -1))
        self.range_func_est_ave, self.coverage_db = error(func_est=self.func_est_final, gt=ground_truth, Iter=self.Iter, method=self.method)
        print("-----------------------------------")
        print("error")
        print(10 * np.log10(self.coverage_db[2]).reshape(1, -1))
        print(np.argmin(self.coverage_db[2]).reshape(1, -1))
        print(np.min(10 * np.log10(self.coverage_db[2])).reshape(1, -1))
       
class online_learning(base_learning):
    def pre_learning(self):
        ol = eval(self.method['method'])(input=self.input_train, dict_band=self.method['dict_band'])
        ol.dict_define(self.method['variable'])
        self.kernel_vector = ol.kernel_vector(self.input_train)
        self.kernel_vector_eval = ol.kernel_vector(self.input_test)
        
    def learning(self, loss):
        self.loss = loss

        if loss['loss'] == 'pmc_online':
            prim = primal(alpha=self.alpha, loss=loss , Iter=self.Iter, kernel_vector=self.kernel_vector, kernel_vector_eval=self.kernel_vector_eval, output_train=self.output_train)
            self.func_est = prim.learning(step_size=config.parameter_pdm, regular=config.regular_pdm)
            self.func_est_final = self.func_est[:, - 1, :]
            self.Iter = prim.Iter

        elif loss['loss'] == 'pmc_batch':
            prim = primal_batch(alpha=self.alpha, loss=loss , Iter=config.Iter_batch, kernel_vector=self.kernel_vector, kernel_vector_eval=self.kernel_vector_eval, output_train=self.output_train)
            self.func_est = prim.learning(step_size=config.parameter_pdm, regular=config.regular_pdm)
            self.func_est_final = self.func_est[:, - 1, :]
            self.Iter = prim.Iter

        else:
            print(self.Iter)
            self.last_sixth1 = self.input_test[-int(len(self.input_test)*1 / 5):]
            self.last_sixth2 = self.output_test[-int(len(self.output_test)*1 / 5):]

            # 最初の5/6をランダムに4/6と1/6に振り分ける
            self.first_five_sixths_array1 = self.input_test[:-int(len(self.input_test)*1 / 5)]
            self.first_five_sixths_array2 = self.output_test[:-int(len(self.output_test)*1 / 5)]

            #self.permutation_indices_array1 = np.random.permutation(len(self.first_five_sixths_array1))

            #self.five_sixths_array1 = self.input_test[self.permutation_indices_array1]
            #self.five_sixths_array2 = self.output_test[self.permutation_indices_array1]

            #self.split_index = int(len(self.first_five_sixths_array1) * 4/5)

            #self.first_part1 = self.five_sixths_array1[:self.split_index]
            #self.second_part1 = self.five_sixths_array1[self.split_index:]

            #self.first_part2 = self.five_sixths_array2[:self.split_index]
            #self.second_part2 = self.five_sixths_array2[self.split_index:]
            
            self.first_part1 = self.first_five_sixths_array1[:-int(len(self.input_test)*1 / 5)]
            self.second_part1 = self.first_five_sixths_array1[-int(len(self.input_test)*1 / 5):]
            self.first_part2 = self.first_five_sixths_array2[:-int(len(self.input_test)*1 / 5)]
            self.second_part2 = self.first_five_sixths_array2[-int(len(self.input_test)*1 / 5):]

            self.input_tr = self.first_part1
            self.output_tr = self.first_part2
            self.input_ca = self.second_part1
            self.output_ca = self.second_part2
            self.input_te = self.last_sixth1
            self.output_te = self.last_sixth2
            self.Iter_tr = len(self.input_tr)
            self.Iter_te = len(self.input_te)

            ol_tr = eval(self.method['method'])(input=self.first_five_sixths_array1, dict_band=self.method['dict_band'])        
            ol_tr.dict_define(self.method['variable'])
            self.train_vector = ol_tr.kernel_vector(self.input_tr)
            #トレーニングセットで重み計算
            gd = grad(alpha=self.alpha, loss=loss, Iter=self.Iter_tr, kernel_vector=self.train_vector, kernel_vector_eval=self.train_vector, output_train=self.output_tr)
            self.learned = gd.learning(step_size=config.step_size)
            self.func_est = self.learned[0]
            self.func_est_fin = np.zeros([len(self.alpha), 1, len(self.output_train)])      
            #self.func_est_fin = self.func_est[:, - 1, :]
            self.kernel_weight = self.learned[1]
            self.alphat = config.alpha_range
            self.times = np.zeros(self.Iter_te)
            self.range = np.zeros(self.Iter_te)
            for i in range(self.Iter_te):
                self.calib_vector = ol_tr.kernel_vector(self.input_ca)
                #キャリブレーションセットで区間構築
                self.func_calib = np.zeros([len(self.alpha), 1, len(self.output_ca)])      
                for a in range(len(self.alpha)):
                    self.func_calib[a,:,:] = np.dot(self.kernel_weight[a].T, self.calib_vector)
                
                #おまけ
                #self.input_ca = self.input_ca.reshape(-1)
                #self.func_calib[0] = self.func_calib[0].reshape(-1)
                #self.func_calib[1] = self.func_calib[1].reshape(-1)
                #savepath = 'beta'
                #range_get(input_test=self.input_ca, func_est=self.func_calib, savepath=savepath)

                #for i in range(self.Iter):        
                    # Pinball Moreau
                #キャリブレーションセットで適合性スコア計算
                 
                self.func_low_c = self.func_calib[0].T
                self.func_high_c = self.func_calib[1].T
                self.func_hi=self.func_high_c.reshape(-1, 1)
                self.scores_c = np.maximum(self.output_ca - self.func_high_c.reshape(-1, 1), self.func_low_c.reshape(-1, 1) - self.output_ca)
                self.confQuantAdapt_c = np.percentile(self.scores_c, self.alphat * 100)
                print(self.alphat)
                print(self.confQuantAdapt_c)
                self.X_c = self.confQuantAdapt_c
                #ここまで時刻tでの予測区間推定
                #ここからt+1のデータがふくまれているかチェック
                #テストセットでカーネル計算
                if i == 0:
                    print('start')
                else:
                    self.ranumber = int(len(self.input_test)*4/5) + i
                    print(self.ranumber)
                    self.input_ran = self.input_train[:self.ranumber]
                    self.output_ran = self.output_train[:self.ranumber]
                    self.output_ran_true = self.output_true_train[:self.ranumber]
                    self.range_vector = ol_tr.kernel_vector(self.input_ran)
                    self.range_calib = np.zeros([len(self.alpha), 1, self.ranumber])
                    self.range_hi = self.range_calib[1] + self.X_C
                    self.range_lo = self.range_calib[0] - self.X_C
                    self.Xrange = np.zeros(self.ranumber)
                    for a in range(len(self.alpha)):
                        self.range_calib[a,:,:] = np.dot(self.kernel_weight[a].T, self.range_vector)
                    self.Xrange = self.range_hi[1] - self.range_lo[0]
                    self.range[i-1] = np.sum(self.Xrange)/self.ranumber
                    self.func_range = np.hstack((self.range_lo, self.range_hi)).T
                    #self.Xrange = self.func_high_c - self.func_low_c
                    #self.range[i-1] = np.sum(self.Xrange)/(len(self.func_high_c)) + 2*self.confQuantAdapt_c
                    self.sr = ground_truth3(output_true_test=self.output_ran_true, output_test=self.output_ran, alpha=self.alpha)
                    self.range_func_est_ave, self.coverage_db = error(func_est=self.func_range, gt=self.sr, Iter=self.ranumber, method = self.method)
                    self.coverage_db = np.array(self.coverage_db)
                    self.box[:,i-1] = self.coverage_db.flatten()
                
                self.test_in = self.input_te[i]
                self.test_out = self.output_te[i]
                self.test_vector = ol_tr.kernel_vector(self.test_in)
                #テストセットで区間構築
                self.func_test = np.zeros([len(self.alpha), 1, len(self.test_in)])
                for a in range(len(self.alpha)):
                    self.func_test[a,:,:] = np.dot(self.kernel_weight[a].T, self.test_vector)
                self.func_low_t = self.func_test[0].T
                self.func_high_t = self.func_test[1].T            
                self.lower_t = self.func_low_t.reshape(-1, 1) - self.X_c.reshape(-1, 1)
                self.higher_t = self.func_high_t.reshape(-1, 1) + self.X_c.reshape(-1, 1)
                if self.lower_t <= self.test_out <= self.higher_t:
                    self.times[i] = 1.0
                    self.alphat += 0.005*(config.alpha_range - 1)
                else:
                    self.alphat += 0.005*(config.alpha_range)
                
                self.test_in = self.test_in.reshape(-1, 1)
                self.test_out = self.test_out.reshape(-1, 1)
                
                self.new_vector = ol_tr.kernel_vector(self.input_ca[0])
                for a in range(len(self.alpha)):
                    self.kernel_weight[a] = updating(output=self.output_ca[0], kernel_vector=self.new_vector, step_size=config.step_size, alpha=self.alpha[a], kernel_weight=self.kernel_weight[a], loss=self.loss)
                
                self.input_ca = np.delete(self.input_ca, 0, axis=0)
                self.output_ca = np.delete(self.output_ca, 0, axis=0)
                self.input_ca = np.vstack((self.input_ca,self.test_in))
                self.output_ca = np.vstack((self.output_ca,self.test_out))

                #self.output_caX = np.delete(self.output_caX, 0, axis=0)
                #self.output_caX = np.vstack((self.output_caX,self.output_teX[i]))

            self.calib_vector = ol_tr.kernel_vector(self.input_ca)
            #キャリブレーションセットで区間構築
            self.func_calib = np.zeros([len(self.alpha), 1, len(self.output_ca)])      
            for a in range(len(self.alpha)):
                self.func_calib[a,:,:] = np.dot(self.kernel_weight[a].T, self.calib_vector)
            self.func_low_c = self.func_calib[0].T
            self.func_high_c = self.func_calib[1].T
            self.func_hi=self.func_high_c.reshape(-1, 1)
            self.scores_c = np.maximum(self.output_ca - self.func_high_c.reshape(-1, 1), self.func_low_c.reshape(-1, 1) - self.output_ca)
            self.confQuantAdapt_c = np.percentile(self.scores_c, self.alphat * 100)
            print(self.alphat)
            print(self.confQuantAdapt_c)
            self.X_c = self.confQuantAdapt_c
            self.final_vector = ol_tr.kernel_vector(self.input_train)
            for a in range(len(self.alpha)):
                self.func_est_fin[a,:,:] = np.dot(self.kernel_weight[a].T, self.final_vector)
            self.XX = np.full([len(self.input_train), 1], self.confQuantAdapt_c)
            self.func_low_f = self.func_est_fin[0].T
            self.func_high_f = self.func_est_fin[1].T
            self.lower_f = self.func_low_f.reshape(-1, 1) - self.XX.reshape(-1, 1)
            self.higher_f = self.func_high_f.reshape(-1, 1) + self.XX.reshape(-1, 1)
            self.func_est_final = np.hstack((self.lower_f, self.higher_f)).T
            self.XXrange = self.func_est_final[1] - self.func_est_final[0]
            self.range[:,-1] = np.sum(self.XXrange)/len(self.input_train)


    def save(self):
        data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma']) + '/CQRF' 
        mkdir(data_path, exist_ok=True) 
        data_path = data_path + '/' + str(self.method['save_name']) + '.npz'
        print(data_path)
        self.box[-1] = self.coverage_db.flatten()
        np.savez_compressed(data_path, coverage=self.times, coverage_all=self.coverage, range_ave=self.range_func_est_ave, coverage_db=self.coverage_db, func_est=self.func_est_final, func_est_all=self.func_est_final, input_te = self.input_te, input_test = self.input_test, range=self.range, box = self.box)



import numpy as np
import algorithms.batch.QRNeuralNetwork
import configuration.config as config
import tensorflow as tf
import algorithms.evaluation.coverage
from algorithms.batch.QuantileRandomForest import QRF

def runACI(output, input, alpha, alpha_range, step, tinit, splitSize):
    T = len(output)    
    alpha = alpha.T
    alphaTrajectory = np.zeros(T - tinit)
    adaptErrSeq = np.zeros(T - tinit)
    rangeA = np.zeros(T - tinit)
    alphat = alpha_range
    coverage = 0.0
    
    for t in range(tinit, T):
        print(f"Done {t} time steps")
        trainPoints = np.random.choice(np.arange(t - 1), size=int(splitSize * (t - 1)), replace=False)
        calpoints = np.delete(np.arange(t - 1), trainPoints)
        Xtrain = input[trainPoints, :]
        Ytrain = output[trainPoints]
        XCal = input[calpoints, :]
        YCal = output[calpoints]

        # Fit quantile regression on the training set
        
        #QR = algorithms.batch.QRNeuralNetwork.QRNN(alpha=alpha, input_train=Xtrain, output_train=Ytrain)
        #QR.__init__(alpha=alpha, input_train=Xtrain, output_train=Ytrain)
        #QR.pre_learning()
        #low = QR.predict(input_test=XCal)[0]
        #high = QR.predict(input_test=XCal)[1]
        XCal_t = np.vstack((XCal, input[t]))
        YCal_t = np.vstack((YCal, output[t]))
        QR = QRF(alpha=alpha, input_train=Xtrain, output_train=Ytrain)
        QR.pre_learning()
        QRcal = QR.predict(input_test=XCal_t, num_split=config.num_split, num_estimator=config.num_estimator, max_depth=config.max_depth)
        
        lowX = QRcal[0,-1]
        highX =  QRcal[1,-1]
        
        lowC = QRcal[0]
        low = np.delete(lowC, -1)
        highC = QRcal[1]
        high = np.delete(highC, -1)
        lower = low.reshape(-1, 1)
        higher = high.reshape(-1, 1)
        length = higher - lower    
        scores = np.maximum(YCal - higher, lower - YCal)
        #コンフォーマル予測
        if alphat >= 1:
            confQuantAdapt = max(scores)
        elif alphat <= 0:
            confQuantAdapt = min(scores)
        else:
            confQuantAdapt = np.percentile(scores, alphat * 100)
        X = np.full([len(scores), 1], confQuantAdapt)
        higher = higher + X.reshape(-1, 1)
        lower = lower - X.reshape(-1, 1)
        scores = np.maximum(YCal - higher, lower - YCal)

        #lqrfitUpper = model.fit(q=1 - alpa / 2)
        #lqrfitLower = model.fit(q=alpa / 2)
        #Up_Array=np.vstack((lqrfitUpper.params, lqrfitUpper.params))
        #Low_Array=np.vstack((lqrfitLower.params, lqrfitLower.params))
        #onesA = np.array(np.ones(XCal.shape[0]))
        #ones = onesA.reshape(-1, 1)

        # Compute conformity score on the calibration set
        #predLowForCal = np.dot(np.hstack((ones, XCal)), Up_Array)
        #predUpForCal = np.dot(np.hstack((ones, XCal)), Low_Array)
        #scores = np.maximum(YCal - higher, lower - YCal)

        lower_n = lowX.reshape(-1, 1) - confQuantAdapt
        higher_n = highX.reshape(-1, 1) + confQuantAdapt
        newScore = max(output[t] - higher_n, lower_n - output[t])
    
        if alphat >= 1:
            adaptErrSeq[t - tinit] = 0
        elif alphat <= 0:
            adaptErrSeq[t - tinit] = 1
        else:
            confQuantAdapt = np.percentile(scores, alphat * 100)
            adaptErrSeq[t - tinit] = int(confQuantAdapt < newScore)

        alphaTrajectory[t - tinit] = alphat
        
        rangeA[t - tinit] = np.sum(length)/len(length) + 2*confQuantAdapt
        alphat += step * (adaptErrSeq[t - tinit] - 1 + alpha_range)

        if t >= (T - 1000):
            print(adaptErrSeq[t - tinit])
            coverage = coverage + adaptErrSeq[t - tinit]/1000
        #covlen = (np.where((scores <= 0), 1, 0))
        #print(t)
        #print(covlen)
        #Covrate = (np.sum(covlen) + int(newScore <= 0))/(t - len(trainPoints))
    
    final = QR.predict(input_test=input, num_split=config.num_split, num_estimator=config.num_estimator, max_depth=config.max_depth)
    low = final[0]
    high = final[1]
    XX = np.full([len(input), 1], confQuantAdapt)
    lower_n = low.reshape(-1, 1) - XX
    higher_n = high.reshape(-1, 1) + XX
    func_est_final = np.hstack((lower_n, higher_n)).T
    coverage = 1 - coverage

    return coverage, X, func_est_final, adaptErrSeq, rangeA









#提案法に使うかも？
for i in range(self.Iter_tr):
                ol_tr = eval(self.method['method'])(input=self.input_tr, dict_band=self.method['dict_band'])        
                ol_tr.dict_define(self.method['variable'])
                self.train_vector = ol_tr.kernel_vector(self.input_tr)
                #トレーニングセットで重み計算
                gd = grad(alpha=self.alpha, loss=loss, Iter=self.Iter_tr, kernel_vector=self.train_vector, kernel_vector_eval=self.train_vector, output_train=self.output_tr)
                self.learned = gd.learning(step_size=config.step_size)
                self.calib_vector = ol_tr.kernel_vector(self.input_ca)
                #キャリブレーションセットで区間構築
                self.func_calib = np.zeros([len(self.alpha), 1, len(self.output_ca)])      
                self.kernel_weight = self.learned[1]
                for a in range(len(self.alpha)):
                    self.func_calib[a,:,:] = np.dot(self.kernel_weight[a].T, self.calib_vector)
                
                #おまけ
                #self.input_ca = self.input_ca.reshape(-1)
                #self.func_calib[0] = self.func_calib[0].reshape(-1)
                #self.func_calib[1] = self.func_calib[1].reshape(-1)
                #savepath = 'beta'
                #range_get(input_test=self.input_ca, func_est=self.func_calib, savepath=savepath)

                #for i in range(self.Iter):        
                    # Pinball Moreau
                #キャリブレーションセットで適合性スコア計算
                self.func_low_c = self.func_calib[0].T
                self.func_high_c = self.func_calib[1].T
                self.func_hi=self.func_high_c.reshape(-1, 1)
                self.scores_c = np.maximum(self.output_ca - self.func_high_c.reshape(-1, 1), self.func_low_c.reshape(-1, 1) - self.output_ca)
                self.confQuantAdapt_c = np.percentile(self.scores_c, config.alpha_range * 100)
                print(self.confQuantAdapt_c)
                self.X_c = self.confQuantAdapt_c
                #テストセットでカーネル計算
                self.test_in = self.input_te[i]
                self.test_out = self.output_te[i]
                self.test_vector = ol_tr.kernel_vector(self.test_in)
                #テストセットで区間構築
                self.func_test = np.zeros([len(self.alpha), 1, len(self.test_in)])
                for a in range(len(self.alpha)):
                    self.func_test[a,:,:] = np.dot(self.kernel_weight[a].T, self.test_vector)
                self.func_low_t = self.func_test[0].T
                self.func_high_t = self.func_test[1].T            
                self.lower_t = self.func_low_t.reshape(-1, 1) - self.X_c.reshape(-1, 1)
                self.higher_t = self.func_high_t.reshape(-1, 1) + self.X_c.reshape(-1, 1)
                if self.lower_t <= self.test_out <= self.higher_t:
                    self.errt = self.errt + 1/(self.Iter_tr)
                
                self.test_in = self.test_in.reshape(-1, 1)
                self.test_out = self.test_out.reshape(-1, 1)
                
                self.new_vector = ol_tr.kernel_vector(self.input_ca[0])
                print(self.new_vector.shape)
                for a in range(len(self.alpha)):
                    self.kernel_weight[a] = updating(output=self.output_ca[0], kernel_vector=self.new_vector, step_size=config.step_size, alpha=self.alpha[a], kernel_weight=self.kernel_weight[a], loss=self.loss) 

                self.input_tr = np.delete(self.input_tr, 0, axis=0)
                self.output_tr = np.delete(self.output_tr, 0, axis=0)
                self.input_tr = np.vstack((self.input_tr,self.input_ca[0]))
                self.output_tr = np.vstack((self.output_tr,self.output_ca[0]))
                self.input_ca = np.delete(self.input_ca, 0, axis=0)
                self.output_ca = np.delete(self.output_ca, 0, axis=0)
                self.input_ca = np.vstack((self.input_ca,self.test_in))
                self.output_ca = np.vstack((self.output_ca,self.test_out))
                print(len(self.output_ca))

            self.final_vector = ol_tr.kernel_vector(self.input_train)
            for a in range(len(self.alpha)):
                self.func_est_fin[a,:,:] = np.dot(self.kernel_weight[a].T, self.final_vector)
            self.XX = np.full([len(self.input_train), 1], self.confQuantAdapt_c)
            self.func_low_f = self.func_est_fin[0].T
            self.func_high_f = self.func_est_fin[1].T
            self.lower_f = self.func_low_f.reshape(-1, 1) - self.XX.reshape(-1, 1)
            self.higher_f = self.func_high_f.reshape(-1, 1) + self.XX.reshape(-1, 1)
            self.func_est_final = np.hstack((self.lower_f, self.higher_f)).T
#保管庫
data_path_temp = data_path
    data_path ='truth/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate)  +'/Iter=' + str(config.Iter) + '/trial=' + str(i+1)  
    mkdir(data_path, exist_ok=True)
    data_path = data_path + '/grd_truth.npz'
    np.savez_compressed(data_path, grd_truth)
    data_path = data_path_temp


import graph
import data as dt
import optimize
from integrate import data_integrate as integrate
from algorithms.online.gradient_descent import online_learning as grad

import datetime
import configuration.config as config
import configuration.graph_config as graph_config
import configuration.address as address


import numpy as np

# data 

import graph
import data as dt
import optimize
from integrate import data_integrate as integrate
from algorithms.online.gradient_descent import online_learning as grad

import datetime
import configuration.config as config
import configuration.graph_config as graph_config
import configuration.address as address


import numpy as np

# data 

alpha_all = config.alpha_all[config.start:config.limit]

# num = config.num_divide
# if num > 0:
#     num_len = int(len(alpha_all_temp) / 3)
#     if num < 3:
#         alpha_all = alpha_all_temp[(num - 1) * num_len : num * num_len]
#     else:
#         alpha_all = alpha_all_temp[(num - 1) * num_len :]
# else:
#     alpha_all = alpha_all_temp

if config.data_flag == 'on':
    for noise_type in config.noise_type_all:
        for outlier_type in config.outlier_type_all:
            for outlier_rate in config.outlier_rate:
                for i in range(config.trial):
                    data_path = 'exp_data/' + 'dim=' + str(config.input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate) + '/Iter=' + str(config.Iter) + '/trial=' + str(i + 1)
                    dt.dt(data_path=data_path, Iter=config.Iter, input_dim=config.input_dim, noise_type=noise_type, outlier_type=outlier_type, outlier_rate=outlier_rate)

if config.calib_flag == 'on':
    for noise_type in config.noise_type_all:
    #for noise_type in config.noise_types:
        for outlier_type in config.outlier_type_all:
        #for outlier_type in config.outlier_types:
            for outlier_rate in config.outlier_rate:
                for i in range(config.trial):
                    data_path = 'exp_data/' + 'dim=' + str(config.input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate) + '/Iter=' + str(config.Iter) + '/trial=' + str(i + 1)
                    dt.dt_c(data_path=data_path, Iter=config.Iter, input_dim=config.input_dim, noise_type=noise_type, outlier_type=outlier_type, outlier_rate=outlier_rate)

if config.optimize_flag == 'all':
    for noise_type in config.noise_type_all:
        for outlier_type in config.outlier_type_all:
            for outlier_rate in config.outlier_rate:
                for method in config.method_all:
                    for alpha in config.alpha_all:
                        for i in range(config.trial):
                            data_path = 'exp_data/' + 'dim=' + str(config.input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate)  +'/Iter=' + str(config.Iter) + '/trial=' + str(i+1) + '/' 
                            observation = np.load(data_path + 'outlier.npz')
                            noise = np.load(data_path + 'noise.npz')
                            data = np.load(data_path + 'data.npz')
                            data_c = np.load(data_path + 'calib/data_c.npz')
                            observation_c = np.load(data_path + 'calib/outlier_c.npz')
                            
                            if eval('address.' + config.method)['processing'] == 'batch':
                                learn = optimize.batch_learning(observation=observation, noise=noise, data=data, alpha=alpha, method=eval('address.' + method), trial=i+1)
                                grd_truth = optimize.gt(data_path=learn.data_path, observation=observation, noise=noise, data=data, alpha=alpha)
                                learn.pre_learning()
                                learn.learning()
                                learn.eval(ground_truth=grd_truth)
                                learn.save()
                                
                            elif eval('address.' + config.method)['processing'] == 'online':
                                learn = optimize.online_learning(observation=observation, noise=noise, data=data, alpha=alpha, method=eval('address.' + method), trial=i+1)
                                grd_truth = optimize.gt(data_path=learn.data_path, observation=observation, noise=noise, data=data, alpha=alpha)
                                learn.pre_learning()
                                for loss in config.loss_all:
                                    learn.learning(loss=eval('address.' + loss))
                                    learn.eval(ground_truth=grd_truth)
                                    learn.save()
                            else:
                                print('ERROR: You should choose a method correctly.')
            
elif config.optimize_flag == 'custom':    
    for noise_type in config.noise_types:
        for outlier_type in config.outlier_types:
            #for outlier_rate in config.outlier_rate:
                outlier_rate = 0.1
                with open('log.txt', 'w') as f:
                    f.write('noise_type : ' + str(noise_type))
                    f.write('\noutlier_type : ' + str(outlier_type))
                    f.write('\noutlier_rate : ' + str(outlier_rate))
                    f.write('\n---------------------------------------------')

                for index_method, method in enumerate(config.methods):
                    with open('log.txt', 'a') as f:
                        f.write('\nMethod : ' + str(method))

                    for index_alpha, alpha in enumerate(alpha_all):
                        with open('log.txt', 'a') as f:
                            f.write('\n---------------------------------------------')
                            f.write('\n' +  str(index_alpha + 1) + ' / ' + str(len(alpha_all)) + ' : ' + str(alpha))
                            f.write('\n---------------------------------------------')
                            
                        for i in range(config.trial):
                            data_path = 'exp_data/' + 'dim=' + str(config.input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate) + '/Iter=' + str(config.Iter) + '/trial=' + str(i+1) + '/' 
                            observation = np.load(data_path + 'outlier.npz')
                            noise = np.load(data_path + 'noise.npz')
                            data = np.load(data_path + 'data.npz')
                            data_c = np.load(data_path + 'calib/data_c.npz')
                            observation_c = np.load(data_path + 'calib/outlier_c.npz')
                            
                            if eval('address.' + str(method))['processing'] == 'batch':
                                learn = optimize.batch_learning(observation=observation, noise=noise, data=data, alpha=alpha, method=eval('address.' + str(method)), trial=i+1, outlier_rate=outlier_rate)
                                grd_truth = optimize.gt(data_path=learn.data_path, observation=observation, noise=noise, data=data, alpha=alpha)
                                learn.pre_learning()
                                learn.learning()
                                learn.eval(ground_truth=grd_truth)
                                learn.save()
                                
                            elif eval('address.' + str(method))['processing'] == 'online':
                                learn = optimize.online_learning(observation=observation, noise=noise, data=data, alpha=alpha, method=eval('address.' + str(method)), trial=i+1, outlier_rate=outlier_rate, observation_c=observation_c, data_c=data_c)
                                grd_truth = optimize.gt(data_path=learn.data_path, observation=observation, noise=noise, data=data, alpha=alpha)
                                learn.pre_learning()
                                for loss_temp in config.losses:
                                    if str(loss_temp) == 'pinball':
                                        loss = eval('address.' + str(loss_temp))
                                        loss['gamma'] = 0
                                        learn.learning(loss=loss)
                                        learn.eval(ground_truth=grd_truth)
                                        covlen = learn.CQR(data_c=data_c, observation_c=observation_c)
                                        learn.save()
                                        
                                    else:
                                        for gamma in config.gamma:
                                            loss = eval('address.' + str(loss_temp))
                                            loss['gamma'] = gamma
                                            learn.learning(loss=loss)
                                            learn.eval(ground_truth=grd_truth)
                                            XX = learn.CQR(data_c=data_c, observation_c=observation_c)[0]
                                            learn.save()
                            else:
                                print('ERROR: You should choose a method correctly.')

                            now = datetime.datetime.now()
                            with open('log.txt', 'a') as f:
                                f.write('\n' + '\t' + str(i + 1) + ' / ' + str(config.trial) + ' : ' + str(now))
                                f.write('\n' + '\t\tCoverage rate = ' + str((learn.coverage[1] - learn.coverage[0])[-1]))

                        if eval('address.' + str(method))['processing'] == 'batch':
                            integrate(data_path=learn.data_path_temp, method=str(method), loss=False, gamma=False, trial=config.trial)        
            
                        elif eval('address.' + str(method))['processing'] == 'online':
                            for loss_temp in config.losses:
                                if str(loss_temp) == 'pinball':
                                    integrate(data_path=learn.data_path_temp, method=str(method), loss=loss_temp, gamma=0, trial=config.trial)
                                else:
                                    for gamma in config.gamma:
                                        integrate(data_path=learn.data_path_temp, method=str(method), loss=loss_temp, gamma=gamma, trial=config.trial)   

                    #CQR追加パッチ
                    func_est_final = learn.func_est_final.T
                    func_low = func_est_final[:,0]
                    func_high = func_est_final[:,1]
                    scores = learn.CQR(data_c=data_c, observation_c=observation_c)[1]
                    X = np.full([len(func_low), 1], scores)
                    higher = func_high.reshape(-1, 1) + X.reshape(-1, 1)
                    print(X.reshape(-1, 1))
                    print(higher)
                    lower = func_low.reshape(-1, 1) - X.reshape(-1, 1)
                    coverage_h = np.where((higher - learn.output_test > 0), 1, 0)
                    coverage_l = np.where((lower - learn.output_test > 0), 1, 0)
                    XXX = np.sum(coverage_h - coverage_l)
                    covlen = str((XXX + XX)/(2*config.Iter))
                    yobi = str(XXX/config.Iter)
                    saikakunin = str(XX/config.Iter)
                    with open('log.txt', 'a') as f:
                        f.write('\n---------------------------------------------')
                        f.write('\n' + '\t\tCQR Coverage rate = ' + str(covlen))
                        f.write('\n' + '\t\tichiou = ' + str(yobi))
                        f.write('\n' + '\t\tkakunin = ' + str(saikakunin))

                            
                    with open('log.txt', 'a') as f:
                        f.write('\n---------------------------------------------')
                        f.write('END')


alpha_all = config.alpha_all[config.start:config.limit]

# num = config.num_divide
# if num > 0:
#     num_len = int(len(alpha_all_temp) / 3)
#     if num < 3:
#         alpha_all = alpha_all_temp[(num - 1) * num_len : num * num_len]
#     else:
#         alpha_all = alpha_all_temp[(num - 1) * num_len :]
# else:
#     alpha_all = alpha_all_temp

if config.data_flag == 'on':
    for noise_type in config.noise_type_all:
        for outlier_type in config.outlier_type_all:
            for outlier_rate in config.outlier_rate:
                for i in range(config.trial):
                    data_path = 'exp_data/' + 'dim=' + str(config.input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate) + '/Iter=' + str(config.Iter) + '/trial=' + str(i + 1)
                    dt.dt(data_path=data_path, Iter=config.Iter, input_dim=config.input_dim, noise_type=noise_type, outlier_type=outlier_type, outlier_rate=outlier_rate)

if config.calib_flag == 'on':
    for noise_type in config.noise_type_all:
    #for noise_type in config.noise_types:
        for outlier_type in config.outlier_type_all:
        #for outlier_type in config.outlier_types:
            for outlier_rate in config.outlier_rate:
                for i in range(config.trial):
                    data_path = 'exp_data/' + 'dim=' + str(config.input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate) + '/Iter=' + str(config.Iter) + '/trial=' + str(i + 1)
                    dt.dt_c(data_path=data_path, Iter=config.Iter, input_dim=config.input_dim, noise_type=noise_type, outlier_type=outlier_type, outlier_rate=outlier_rate)

if config.optimize_flag == 'all':
    for noise_type in config.noise_type_all:
        for outlier_type in config.outlier_type_all:
            for outlier_rate in config.outlier_rate:
                for method in config.method_all:
                    for alpha in config.alpha_all:
                        for i in range(config.trial):
                            data_path = 'exp_data/' + 'dim=' + str(config.input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate)  +'/Iter=' + str(config.Iter) + '/trial=' + str(i+1) + '/' 
                            observation = np.load(data_path + 'outlier.npz')
                            noise = np.load(data_path + 'noise.npz')
                            data = np.load(data_path + 'data.npz')
                            data_c = np.load(data_path + 'calib/data_c.npz')
                            observation_c = np.load(data_path + 'calib/outlier_c.npz')
                            
                            if eval('address.' + config.method)['processing'] == 'batch':
                                learn = optimize.batch_learning(observation=observation, noise=noise, data=data, alpha=alpha, method=eval('address.' + method), trial=i+1)
                                grd_truth = optimize.gt(data_path=learn.data_path, observation=observation, noise=noise, data=data, alpha=alpha)
                                learn.pre_learning()
                                learn.learning()
                                learn.eval(ground_truth=grd_truth)
                                learn.save()
                                
                            elif eval('address.' + config.method)['processing'] == 'online':
                                learn = optimize.online_learning(observation=observation, noise=noise, data=data, alpha=alpha, method=eval('address.' + method), trial=i+1)
                                grd_truth = optimize.gt(data_path=learn.data_path, observation=observation, noise=noise, data=data, alpha=alpha)
                                learn.pre_learning()
                                for loss in config.loss_all:
                                    learn.learning(loss=eval('address.' + loss))
                                    learn.eval(ground_truth=grd_truth)
                                    learn.save()
                            else:
                                print('ERROR: You should choose a method correctly.')
            
elif config.optimize_flag == 'custom':    
    for noise_type in config.noise_types:
        for outlier_type in config.outlier_types:
            #for outlier_rate in config.outlier_rate:
                outlier_rate = 0.1
                with open('log.txt', 'w') as f:
                    f.write('noise_type : ' + str(noise_type))
                    f.write('\noutlier_type : ' + str(outlier_type))
                    f.write('\noutlier_rate : ' + str(outlier_rate))
                    f.write('\n---------------------------------------------')

                for index_method, method in enumerate(config.methods):
                    with open('log.txt', 'a') as f:
                        f.write('\nMethod : ' + str(method))

                    for index_alpha, alpha in enumerate(alpha_all):
                        with open('log.txt', 'a') as f:
                            f.write('\n---------------------------------------------')
                            f.write('\n' +  str(index_alpha + 1) + ' / ' + str(len(alpha_all)) + ' : ' + str(alpha))
                            f.write('\n---------------------------------------------')
                            
                        for i in range(config.trial):
                            data_path = 'exp_data/' + 'dim=' + str(config.input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate) + '/Iter=' + str(config.Iter) + '/trial=' + str(i+1) + '/' 
                            observation = np.load(data_path + 'outlier.npz')
                            noise = np.load(data_path + 'noise.npz')
                            data = np.load(data_path + 'data.npz')
                            data_c = np.load(data_path + 'calib/data_c.npz')
                            observation_c = np.load(data_path + 'calib/outlier_c.npz')
                            
                            if eval('address.' + str(method))['processing'] == 'batch':
                                learn = optimize.batch_learning(observation=observation, noise=noise, data=data, alpha=alpha, method=eval('address.' + str(method)), trial=i+1, outlier_rate=outlier_rate)
                                grd_truth = optimize.gt(data_path=learn.data_path, observation=observation, noise=noise, data=data, alpha=alpha)
                                learn.pre_learning()
                                learn.learning()
                                learn.eval(ground_truth=grd_truth)
                                learn.save()
                                
                            elif eval('address.' + str(method))['processing'] == 'online':
                                learn = optimize.online_learning(observation=observation, noise=noise, data=data, alpha=alpha, method=eval('address.' + str(method)), trial=i+1, outlier_rate=outlier_rate, observation_c=observation_c, data_c=data_c)
                                grd_truth = optimize.gt(data_path=learn.data_path, observation=observation, noise=noise, data=data, alpha=alpha)
                                learn.pre_learning()
                                for loss_temp in config.losses:
                                    if str(loss_temp) == 'pinball':
                                        loss = eval('address.' + str(loss_temp))
                                        loss['gamma'] = 0
                                        learn.learning(loss=loss)
                                        learn.eval(ground_truth=grd_truth)
                                        covlen = learn.CQR(data_c=data_c, observation_c=observation_c)
                                        learn.save()
                                        
                                    else:
                                        for gamma in config.gamma:
                                            loss = eval('address.' + str(loss_temp))
                                            loss['gamma'] = gamma
                                            learn.learning(loss=loss)
                                            learn.eval(ground_truth=grd_truth)
                                            XX = learn.CQR(data_c=data_c, observation_c=observation_c)[0]
                                            learn.save()
                            else:
                                print('ERROR: You should choose a method correctly.')

                            now = datetime.datetime.now()
                            with open('log.txt', 'a') as f:
                                f.write('\n' + '\t' + str(i + 1) + ' / ' + str(config.trial) + ' : ' + str(now))
                                f.write('\n' + '\t\tCoverage rate = ' + str((learn.coverage[1] - learn.coverage[0])[-1]))

                        if eval('address.' + str(method))['processing'] == 'batch':
                            integrate(data_path=learn.data_path_temp, method=str(method), loss=False, gamma=False, trial=config.trial)        
            
                        elif eval('address.' + str(method))['processing'] == 'online':
                            for loss_temp in config.losses:
                                if str(loss_temp) == 'pinball':
                                    integrate(data_path=learn.data_path_temp, method=str(method), loss=loss_temp, gamma=0, trial=config.trial)
                                else:
                                    for gamma in config.gamma:
                                        integrate(data_path=learn.data_path_temp, method=str(method), loss=loss_temp, gamma=gamma, trial=config.trial)   

                    #CQR追加パッチ
                    func_est_final = learn.func_est_final.T
                    func_low = func_est_final[:,0]
                    func_high = func_est_final[:,1]
                    scores = learn.CQR(data_c=data_c, observation_c=observation_c)[1]
                    X = np.full([len(func_low), 1], scores)
                    higher = func_high.reshape(-1, 1) + X.reshape(-1, 1)
                    print(X.reshape(-1, 1))
                    print(higher)
                    lower = func_low.reshape(-1, 1) - X.reshape(-1, 1)
                    coverage_h = np.where((higher - learn.output_test > 0), 1, 0)
                    coverage_l = np.where((lower - learn.output_test > 0), 1, 0)
                    XXX = np.sum(coverage_h - coverage_l)
                    covlen = str((XXX + XX)/(2*config.Iter))
                    yobi = str(XXX/config.Iter)
                    saikakunin = str(XX/config.Iter)
                    with open('log.txt', 'a') as f:
                        f.write('\n---------------------------------------------')
                        f.write('\n' + '\t\tCQR Coverage rate = ' + str(covlen))
                        f.write('\n' + '\t\tichiou = ' + str(yobi))
                        f.write('\n' + '\t\tkakunin = ' + str(saikakunin))

                            
                    with open('log.txt', 'a') as f:
                        f.write('\n---------------------------------------------')
                        f.write('END')

#旧Candes

import numpy as np
from numpy import percentile
from numpy.linalg import lstsq

def runACI3(Y, X, alpha, gamma, tinit, splitSize):
    T = len(Y)
    alphaTrajectory = np.zeros(T - tinit)
    adaptErrSeq = np.zeros(T - tinit)
    #noAdaptErrorSeq = np.zeros(T - tinit)
    coverage = 0
    alpha = 1 - alpha
    alphat = alpha
    rangeA = np.zeros(T - tinit)
    for t in range(tinit, T):
        trainPoints = np.random.choice(np.arange(t - 1), size=int(round(splitSize * (t - 1))), replace=False)
        calpoints = np.delete(np.arange(t - 1), trainPoints)
        Xtrain = X[trainPoints]
        Ytrain = Y[trainPoints]
        XCal = X[calpoints]
        YCal = Y[calpoints]

        lqrfitUpper = lstsq(np.concatenate([np.ones((Xtrain.shape[0], 1)), Xtrain], axis=1), Ytrain, rcond=None)[0]
        lqrfitLower = lstsq(np.concatenate([np.ones((Xtrain.shape[0], 1)), Xtrain], axis=1), Ytrain, rcond=None)[0]

        predLowForCal = np.dot(np.concatenate([np.ones((XCal.shape[0], 1)), XCal], axis=1), lqrfitLower)
        predUpForCal = np.dot(np.concatenate([np.ones((XCal.shape[0], 1)), XCal], axis=1), lqrfitUpper)
        scores = np.array([max(YCal[i] - predUpForCal[i], predLowForCal[i] - YCal[i]) for i in range(len(YCal))])
        qUp = np.dot(np.array([1] + list(X[t])), lqrfitUpper)
        qLow = np.dot(np.array([1] + list(X[t])), lqrfitLower)
        newScore = max(Y[t] - qUp, qLow - Y[t])

        confQuantNaive = percentile(scores, 100 * (1 - alpha))
        #noAdaptErrorSeq[t - tinit] = int(confQuantNaive < newScore)

        if alphat >= 1:
            adaptErrSeq[t - tinit] = 1
        elif alphat <= 0:
            adaptErrSeq[t - tinit] = 0
        else:
            confQuantAdapt = percentile(scores, 100 * (1 - alphat))
            adaptErrSeq[t - tinit] = int(confQuantAdapt < newScore)

        alphaTrajectory[t - tinit] = alphat
        rangeA[t - tinit] = 2*confQuantAdapt

        alphat = alphat + gamma * (alpha - adaptErrSeq[t - tinit])
        if t >= (T - 1000):
            print(adaptErrSeq[t - tinit])
            coverage = coverage + adaptErrSeq[t - tinit]/1000
        
        print(f"Done {t} time steps")
    low = np.dot(np.concatenate([np.ones((X.shape[0], 1)), X], axis=1), lqrfitLower)
    high = np.dot(np.concatenate([np.ones((X.shape[0], 1)), X], axis=1), lqrfitUpper)
    XX = np.full([len(X), 1], confQuantAdapt)
    lower_n = low.reshape(-1, 1) - XX
    higher_n = high.reshape(-1, 1) + XX
    func_est_final = np.hstack((lower_n, higher_n)).T
    coverage = 1 - coverage
    print(coverage)
    #return alphaTrajectory, adaptErrSeq, noAdaptErrorSeq
    return coverage, X, func_est_final, adaptErrSeq, rangeA
