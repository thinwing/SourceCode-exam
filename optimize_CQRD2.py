import numpy as np
import configuration.config as config
import configuration.address as address 
from algorithms import *
from os import makedirs as mkdir
from algorithms.online.loss_function import updating
import csv

class base_learning_hal():
    def __init__(self, Y, X, method):
        self.Iter = np.size(Y)
        self.alpha0 = config.alpha
        self.alpha = self.alpha0.flatten()

        # Data LOADING
        self.Iter = np.size(Y)
        self.alpha = config.alpha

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
        self.cov_all = np.sum(self.times)/(int(len(self.times)))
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
        print('Yatto')
        ol = eval(self.method['method'])(input=self.input_test.values, dict_band=self.method['dict_band'])
        #ol = Kernel(input=self.input_test, dict_band=0.1)
        ol.dict_define(self.method['variable'])
        self.kernel_vector = ol.kernel_vector(self.input_test.values)
        print(self.kernel_vector)
        #self.kernel_vector_eval = ol.kernel_vector(self.input_test)
        
    def learning(self, loss):
        self.loss = loss

        print(self.Iter)
        self.last_sixth1 = self.input_test.iloc[500:,:]
        self.last_sixth2 = self.output_test.iloc[500:]

        # テストセット
        self.first_five_sixths_array1 = self.input_test.iloc[:500,:]
        self.first_five_sixths_array2 = self.output_test.iloc[:500]

        self.counter = len(self.first_five_sixths_array2)

        # トレーニングセットとキャリブレーションセットに分割
        self.first_part1 = self.first_five_sixths_array1.iloc[:-int(self.counter*1 / 4),:]
        self.second_part1 = self.first_five_sixths_array1.iloc[-int(self.counter*1 / 4):,:]
        self.first_part2 = self.first_five_sixths_array2.iloc[:-int(self.counter*1 / 4)]
        self.second_part2 = self.first_five_sixths_array2.iloc[-int(self.counter*1 / 4):]
        
        self.input_tr = self.first_part1.values
        self.output_tr = self.first_part2
        self.input_ca = self.second_part1.values
        self.output_ca = self.second_part2
        self.input_te = self.last_sixth1.values
        self.output_te = self.last_sixth2
        self.Iter_tr = len(self.input_tr)
        self.Iter_te = len(self.input_te)
        self.ranumber = int(500)

        #トレーニングセットのカーネルベクトルを定義
        #ol_tr = eval(self.method['method'])(input=self.first_five_sixths_array1, dict_band=self.method['dict_band'])
        print("self.first_five_sixths_array1.values")
        print(self.first_five_sixths_array1.values)
        ol_tr = eval(self.method['method'])(input=self.first_five_sixths_array1.values, dict_band=self.method['dict_band'])

        print("ACE")
        print(self.method['variable'])

        ol_tr.dict_define(self.method['variable'])
        print(self.input_tr.shape)
        self.train_vector = ol_tr.kernel_vector(self.input_tr)
        print('Tough')
        print(self.train_vector.shape)
        #トレーニングセットでカーネルの重み計算
        gd = grad(alpha=self.alpha, loss=loss, Iter=self.Iter_tr, kernel_vector=self.train_vector, kernel_vector_eval=self.train_vector, output_train=self.output_tr)
        print('gd')
        self.learned = gd.learning(step_size=config.step_size)
        self.func_est = self.learned[0]
        self.func_est_fin = np.zeros([len(self.alpha), 1, len(self.output_test)])      
        self.kernel_weight = self.learned[1]
        print(self.kernel_weight.shape)
        self.times = np.zeros(self.Iter_te)
        self.range = np.zeros(self.Iter_te)
        self.alphat = config.alpha_range
        self.box = np.zeros((3,self.Iter_te))
        print('GO')
        for i in range(self.Iter_te):
            #キャリブレーションセットのベクトル計算
            print(self.input_ca.shape)
            self.calib_vector = ol_tr.kernel_vector(self.input_ca)
            print('Tough')
            print(self.calib_vector.shape)
            self.alpha = self.alpha.flatten()
            print('syaro')
            self.func_calib = np.zeros([len(self.alpha), 1, len(self.output_ca)])      
            print('saz')
            #重みと掛ける
            print((self.alpha))
            for a in range(len(self.alpha)):
                self.func_calib[a,:,:] = np.dot(self.kernel_weight[a].T, self.calib_vector)
            #適合性スコア算出
            self.func_low_c = self.func_calib[0].T
            self.func_high_c = self.func_calib[1].T
            self.func_hi=self.func_high_c.reshape(-1, 1)
            self.output_ca = np.asarray(self.output_ca).reshape(-1, 1)

            self.scores_c = np.maximum(self.output_ca.reshape(-1, 1) - self.func_high_c.reshape(-1, 1), self.func_low_c.reshape(-1, 1) - self.output_ca.reshape(-1, 1))
            if self.alphat >= 1:
                self.confQuantAdapt_c = np.percentile(self.scores_c, 100)
            elif self.alphat <= 0:
                self.confQuantAdapt_c = np.percentile(self.scores_c, 0)
            else:
                self.confQuantAdapt_c = np.percentile(self.scores_c, self.alphat * 100)
            
            self.X_c = self.confQuantAdapt_c
            #ここまで時刻tでの予測区間推定
            #ここからt+1のテストセットのデータがふくまれているかチェック
            if i == 0:
                print('start')
            else:
                #区間幅の平均を算出
                #不要ならば飛ばすことで計算時間を短縮可能
                #self.ranumber = int(len(self.input_test)*4/5) + i
                self.ranumber = int(500) + i
                print(self.ranumber)
                self.input_ran = self.input_test.iloc[:self.ranumber,:]
                self.output_ran = self.output_test[:self.ranumber]
                self.range_vector = ol_tr.kernel_vector(self.input_ran.values)
                self.range_calib = np.zeros([len(self.alpha), 1, self.ranumber])
                self.Xrange = np.zeros(self.ranumber)
                for a in range(len(self.alpha)):
                    self.range_calib[a,:,:] = np.dot(self.kernel_weight[a].T, self.range_vector)
                    
                self.XX_c = np.full([self.ranumber, 1], self.confQuantAdapt_c)
                self.func_low_XX = self.range_calib[0].T
                self.func_high_XX = self.range_calib[1].T
                
                self.range_hi = self.func_high_XX.reshape(-1, 1) + self.XX_c.reshape(-1, 1)
                self.range_lo = self.func_low_XX.reshape(-1, 1) - self.XX_c.reshape(-1, 1)
                self.Xrange = self.range_hi - self.range_lo
                self.range[i-1] = np.sum(self.Xrange)/self.ranumber
                self.func_range = np.hstack((self.range_lo, self.range_hi)).T
                            
            #テストセットのカーネルベクトル計算
            self.test_in = self.input_te
            self.test_out = self.output_te
            self.test_vector = ol_tr.kernel_vector(self.test_in)
            self.func_test = np.zeros([len(self.alpha), 1, len(self.test_in)])
            #重みと掛ける
            for a in range(len(self.alpha)):
                self.func_test[a,:,:] = np.dot(self.kernel_weight[a].T, self.test_vector)
            self.func_low_t = self.func_test[0].T
            self.func_high_t = self.func_test[1].T
            #テストセットのデータが区間に含まれるかチェック          
            self.lower_t = self.func_low_t.reshape(-1, 1) - self.X_c.reshape(-1, 1)
            self.higher_t = self.func_high_t.reshape(-1, 1) + self.X_c.reshape(-1, 1)
            #errt算出
            #alphat更新
            if self.lower_t[0] <= self.test_out.iloc[0] <= self.higher_t[0]:
                self.times[i] = 1.0
                self.alphat += config.step_ACI*(config.alpha_range - 1)
            else:
                self.alphat += config.step_ACI*(config.alpha_range)
            
            #self.test_in = self.test_in[0].reshape(-1, 1)
            self.test_in = self.test_in[0].reshape(1, -1)
            #self.test_out = self.test_out.iloc[0].reshape(-1, 1)
            self.test_out = self.test_out.iloc[0].reshape(1, -1)
            
            #キャリブレーションセットで一番古いデータをテストセットに移行
            #テストセットでカーネルの係数更新
            self.new_vector = ol_tr.kernel_vector(self.input_ca[0].reshape(1,-1))
            for a in range(len(self.alpha)):
                self.kernel_weight[a] = updating(output=self.output_ca[0], kernel_vector=self.new_vector, step_size=config.step_size, alpha=self.alpha[a], kernel_weight=self.kernel_weight[a], loss=self.loss)

            #キャリブレーションセットで一番古いデータを削除
            self.input_ca = np.delete(self.input_ca, 0, axis=0)
            self.output_ca = np.delete(self.output_ca, 0, axis=0)
            #読み取ったテストセットをキャリブレーションセットに追加
            print(self.test_in.shape)
            print(self.input_ca.shape)
            self.input_ca = np.vstack((self.input_ca,self.test_in))
            self.output_ca = np.vstack((self.output_ca,self.test_out))

            self.multi = len(self.method['dict_band'])
            #再定義
            ol_tr.dict_add(self.method['variable'], self.input_test.values[self.ranumber - 1,:])
            if self.multi == 1:
                self.zero = np.zeros((2,1,1))
                self.kernel_weight = np.hstack((self.kernel_weight,self.zero))
            else:
                previous_insert = 0
                zero_positions = np.argwhere(self.kernel_weight == 0)
                steps = self.multi
                current_number = int(self.kernel_weight.shape[1]/self.multi)
                
                current_size = self.kernel_weight.shape[1]
                print("current_size",current_size)
                new_size = current_size + self.multi
                new_kernel_weight = np.zeros((2, new_size, 1))
                counter = 0
                for step in range(steps):
                    print('step:',step)
                    #insert_positions = [2400 * (i + 1) + (i + 1) for i in range(step + 1)]
                    new_kernel_weight[:, current_number * (step) + step:current_number * (step + 1) + step, :] = self.kernel_weight[:, current_number * (step):current_number * (step + 1), :]
                    print(new_kernel_weight.size)

                #for step in range(steps):
                 #   print('step:',step)
                  #  #insert_positions = [2400 * (i + 1) + (i + 1) for i in range(step + 1)]
                   # insert_positions = [current_number * (step + 1) + (step + 1)]
                    #counter += 1
                    #print('nsize:',new_size)
                    #print('osize:',len(self.kernel_weight[0]))
                    #print('insert',insert_positions)
                    #for i, pos in enumerate(insert_positions):
                     #   print('pos',pos)
                      #  print('pre',previous_insert + i)
                       # print('newlen',print(new_kernel_weight[:, previous_insert + i:pos-1, :].shape))
                        #new_kernel_weight[:, previous_insert + i:pos-1, :] = self.kernel_weight[:, previous_insert + i:pos-1, :]
                        #print(new_kernel_weight.size)
                        #previous_insert = pos                    
                    #new_kernel_weight[:, previous_insert + counter:, :] = self.kernel_weight[:, previous_insert:, :]
                    #new_kernel_weight[:, :previous_insert, :] = self.kernel_weight[:, :previous_insert, :]
                self.kernel_weight = new_kernel_weight

            
            zero_positions = np.argwhere(self.kernel_weight == 0)
            print(zero_positions)
            print(self.kernel_weight.shape)
            print("Asura")

        self.calib_vector = ol_tr.kernel_vector(self.input_ca)
        #キャリブレーションセットで区間構築
        self.func_calib = np.zeros([len(self.alpha), 1, len(self.output_ca)])      
        for a in range(len(self.alpha)):
            self.func_calib[a,:,:] = np.dot(self.kernel_weight[a].T, self.calib_vector)
        self.func_low_c = self.func_calib[0].T
        self.func_high_c = self.func_calib[1].T
        self.func_hi=self.func_high_c.reshape(-1, 1)
        self.scores_c = np.maximum(self.output_ca - self.func_high_c.reshape(-1, 1), self.func_low_c.reshape(-1, 1) - self.output_ca)
        if self.alphat >= 1:
                self.confQuantAdapt_c = np.percentile(self.scores_c, 100)
        elif self.alphat <= 0:
            self.confQuantAdapt_c = np.percentile(self.scores_c, 0)
        else:
            self.confQuantAdapt_c = np.percentile(self.scores_c, self.alphat * 100)
        self.X_c = self.confQuantAdapt_c
        
        self.final_vector = ol_tr.kernel_vector(self.input_test.values)
        for a in range(len(self.alpha)):
            self.func_est_fin[a,:,:] = np.dot(self.kernel_weight[a].T, self.final_vector)
        self.XX = np.full([self.Iter, 1], self.confQuantAdapt_c)
        self.func_low_f = self.func_est_fin[0].T
        self.func_high_f = self.func_est_fin[1].T
        self.lower_f = self.func_low_f.reshape(-1, 1) - self.XX.reshape(-1, 1)
        self.higher_f = self.func_high_f.reshape(-1, 1) + self.XX.reshape(-1, 1)
        self.func_est_final = np.hstack((self.lower_f, self.higher_f)).T
        self.XXrange = self.func_est_final[1] - self.func_est_final[0]
        self.range[-1] = np.sum(self.XXrange)/self.Iter
        #self.range[-1] = 0.0

    def save(self):
        data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma']) + '/CQR' 
        mkdir(data_path, exist_ok=True) 
        data_path = data_path + '/' + str(self.method['save_name']) + '.npz'
        print(data_path)
        np.savez_compressed(data_path, coverage_all=self.times, covX = self.cov_all, range_ave=self.range_func_est_ave,  range=self.range)