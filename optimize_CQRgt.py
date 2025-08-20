import numpy as np
import configuration.config as config
import configuration.address as address 
from algorithms import *
from os import makedirs as mkdir
from algorithms.online.loss_function import updating
from scipy import stats

def veczeromin(vec):
    vec = np.array(vec)
    min_val = vec.min()
    if min_val < 0:
        vec[vec == min_val] = 0
    return vec

def pinball(u,alpha):
    pin = alpha*u - veczeromin(u)
    #print('ss')
    #print(alpha)
    #print(u)
    #print(alpha*u)
    #print(veczeromin(u))
    return pin

class base_learning_hal():
    def __init__(self, observation, noise, data, alpha, method, trial, outlier_rate):
        # Data LOADING
        self.output_train = observation['output_train']
        self.output_test = observation['output_test']
        alpha_range = round(alpha[1] - alpha[0], 3)
        self.input_train = data['input_train']
        self.output_true_train = data['output_true_train']
        self.func_est_c_data = {}

        self.input_test = data['input_test']
        self.output_true_test = data['output_true_test']
        
        self.output_test_noise = observation['output_test_noise']

        self.noise_max = noise['noise_test']
        
        self.alpha = alpha
        self.Iter = config.Iter
        self.method = method
        #self.times = np.zeros(self.Iter)
        #self.func_est_final = np.zeros((2,self.Iter))
        
        self.data_path_temp = 'result/text/dim=' + str(len(self.input_train[0])) + '/' + str(noise['noise_type']) + '/' + str(observation['outlier_type']) + '/outlier_rate=' + str(outlier_rate) + '/var_type=' + str(config.var_type) + '/Iter=' + str(self.Iter) + '/alpha=' + str(alpha_range) 
        self.data_path = self.data_path_temp + '/hal/trial=' + str(trial) + '/'
        mkdir(self.data_path, exist_ok=True)
             
    def eval(self, ground_truth):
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
        ol = eval(self.method['method'])(input=self.input_train, dict_band=self.method['dict_band'])
        ol.dict_define(self.method['variable'])
        self.kernel_vector = ol.kernel_vector(self.input_train)
        self.kernel_vector_eval = ol.kernel_vector(self.input_test)
        
    def learning(self, loss):
        self.loss = loss
        self.rho = config.rho

        print('tenou')
        print(loss)

        print(self.Iter)
        dim = len(self.input_test[0])
        tinit = 500
        if dim == 1:
            self.last_sixth1 = self.input_test[tinit:]
            self.last_sixth2 = self.output_test[tinit:]

            # テストセット
            self.first_five_sixths_array1 = self.input_test[:tinit]
            self.first_five_sixths_array2 = self.output_test[:tinit]

            self.counter = len(self.first_five_sixths_array2)

            # トレーニングセットとキャリブレーションセットに分割
            self.first_part1 = self.first_five_sixths_array1[:-int(self.counter*1 / 4)]
            self.second_part1 = self.first_five_sixths_array1[-int(self.counter*1 / 4):]
            self.first_part2 = self.first_five_sixths_array2[:-int(self.counter*1 / 4)]
            self.second_part2 = self.first_five_sixths_array2[-int(self.counter*1 / 4):]

        else:
            self.last_sixth1 = self.input_test[tinit:,:]
            self.last_sixth2 = self.output_test[tinit:]

            # テストセット
            self.first_five_sixths_array1 = self.input_test[:tinit,:]
            self.first_five_sixths_array2 = self.output_test[:tinit]

            self.counter = len(self.first_five_sixths_array2)

            # トレーニングセットとキャリブレーションセットに分割
            self.first_part1 = self.first_five_sixths_array1[:-int(self.counter*1 / 4),:]
            self.second_part1 = self.first_five_sixths_array1[-int(self.counter*1 / 4):,:]
            self.first_part2 = self.first_five_sixths_array2[:-int(self.counter*1 / 4)]
            self.second_part2 = self.first_five_sixths_array2[-int(self.counter*1 / 4):]

        
        self.input_tr = self.first_part1
        self.output_tr = self.first_part2
        self.input_ca = self.second_part1
        self.output_ca = self.second_part2
        self.input_te = self.last_sixth1
        self.output_te = self.last_sixth2
        self.Iter_tr = len(self.input_tr)
        self.Iter_te = len(self.input_te)

        #トレーニングセットのカーネルベクトルを定義
        print(self.first_five_sixths_array1.shape)
        ol_tr = eval(self.method['method'])(input=self.first_five_sixths_array1, dict_band=self.method['dict_band'])
        ol_tr.dict_define(self.method['variable'])
        #print('piero')
        print(self.input_tr.shape)
        self.train_vector = ol_tr.kernel_vector(self.input_tr)
        #トレーニングセットでカーネルの重み計算
        #print(self.train_vector.shape)
        gd = grad(alpha=self.alpha, loss=loss, Iter=self.Iter_tr, kernel_vector=self.train_vector, kernel_vector_eval=self.train_vector, output_train=self.output_tr)
        self.learned = gd.learning(step_size=config.step_size)
        self.func_est = self.learned[0]
        self.func_est_fin = np.zeros([len(self.alpha), 1, len(self.output_train)])      
        self.kernel_weight = self.learned[1]
        #print(self.kernel_weight.shape)
        self.times = np.zeros(self.Iter_te)
        self.range = np.zeros(self.Iter_te)
        self.alphat = config.alpha_range
        self.box = np.zeros((3,self.Iter_te))
        
        self.alphaSeq = np.repeat(self.alphat,self.Iter_te,axis=0)
        self.errSeqAdapt = np.repeat(0,self.Iter_te,axis=0)
        self.errSeqFixed = np.repeat(0,self.Iter_te,axis=0)
        self.gammaSeq = np.repeat(0,self.Iter_te,axis=0)
        self.meanAlphaSeq = np.repeat(0,self.Iter_te,axis=0)
        self.meanErrSeq = np.repeat(0,self.Iter_te,axis=0)
        self.meanGammas = np.repeat(0,self.Iter_te,axis=0)
        #self.gammas = (0.001,0.002,0.004,0.008,0.0160,0.032,0.064,0.128)
        #self.gammas = (0.001,0.002,0.004,0.008,0.0160)
        self.gammas = (0.002,0.004,0.008,0.015,0.025)
        self.Iter_ga = len(self.gammas)

        self.expertAlphas = np.repeat(self.alphat,self.Iter_ga,axis=0)
        self.expertWs = np.repeat(1,self.Iter_ga,axis=0)
        self.curExpert = np.random.choice(np.arange(0, self.Iter_ga), 1, replace=False)
        self.expertCumulativeLosses = np.repeat(0,self.Iter_ga,axis=0)
        self.expertProbs = np.repeat(1/self.Iter_ga,self.Iter_ga,axis=0)
        self.gammastep = self.gammas[int(self.curExpert)]

        for i in range(self.Iter_te):
            self.sigma=1/1000
            self.eta=2.72
            
            #キャリブレーションセットのベクトル計算
            self.calib_vector = ol_tr.kernel_vector(self.input_ca)
            print('vector')
            print(self.calib_vector.shape)
            self.func_calib = np.zeros([len(self.alpha), 1, len(self.output_ca)])      
            #重みと掛ける
            print('weight')
            print(self.kernel_weight.shape)
        
            for a in range(len(self.alpha)):
                self.func_calib[a,:,:] = np.dot(self.kernel_weight[a].T, self.calib_vector)
                print('calib')
                print(self.func_calib.shape)
        
            #適合性スコア算出
            self.func_low_c = self.func_calib[0].T
            self.func_high_c = self.func_calib[1].T
            self.func_hi=self.func_high_c.reshape(-1, 1)
            self.scores_c = np.maximum(self.output_ca - self.func_high_c.reshape(-1, 1), self.func_low_c.reshape(-1, 1) - self.output_ca)
            
            print(self.expertAlphas)
            print(self.curExpert)
            self.alphat = self.expertAlphas.flatten()[self.curExpert]
            #ここから重みづけ            
            print('daichi')
            print(self.alphat)
            if self.alphat <= 0:
                self.confQuantAdapt_c = np.min(self.scores_c)
            elif self.alphat >= 1:
                self.confQuantAdapt_c = np.max(self.scores_c)
            else:
                self.confQuantAdapt_c = np.percentile(self.scores_c, self.alphat * 100)
            print(self.confQuantAdapt_c)
            self.X_c = self.confQuantAdapt_c

            self.xinv = np.linalg.pinv(self.input_ca)
            
                            
            #テストセットのカーネルベクトル計算
            self.test_in = self.input_te[i]
            self.test_out = self.output_te[i]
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
            if self.lower_t[0] <= self.test_out <= self.higher_t[0]:
                self.times[i] = 1.0
                self.alphat += config.step_ACI*(config.alpha_range - 1)
                #self.alphat += self.etas[i]*(config.alpha_range - 1)
            else:
                self.alphat += config.step_ACI*(config.alpha_range)
                #self.alphat += self.etas[i]*(config.alpha_range)
            
            self.test_in = self.test_in.reshape(1, -1)
            self.test_out = self.test_out.reshape(1, -1)
            
            self.newscore = np.maximum(self.test_out - self.higher_t.reshape(-1, 1), self.lower_t.reshape(-1, 1) - self.test_out)
            self.betas = stats.percentileofscore(self.scores_c.flatten(), self.newscore)/100
            self.alphaSeq[i] = self.alphat
            self.alphat_a = np.array(self.alphat)
            self.betas_a = np.array(self.betas)
            self.alpha_a = np.array(config.alpha_range)
            self.errSeqAdapt[i] = (self.alphat_a>self.betas_a).astype(int)
            self.errSeqFixed[i] = (self.alpha_a>self.betas_a).astype(int)
            print(self.curExpert)
            self.gammaSeq[i] = self.gammas[int(self.curExpert)]
            self.gammastep = self.gammas[int(self.curExpert)]
            self.meanAlphaSeq[i] = np.sum(self.expertProbs*self.expertAlphas)
            self.meanAlphaSeq_a = np.array(self.meanAlphaSeq[i])
            self.meanErrSeq[i] = (self.meanAlphaSeq_a>self.betas_a).astype(int)
            self.meanGammas[i] = np.sum(self.expertProbs*self.gammas)

            #print(self.betas)
            print(self.expertAlphas)
            #print(self.betas - self.expertAlphas)
            self.betaSeq = np.repeat(self.betas,self.Iter_ga,axis=0)
            self.rangeSeq = np.repeat(config.alpha_range,self.Iter_ga,axis=0)
            self.expertLosses = pinball(self.betaSeq.flatten() - self.expertAlphas.flatten(),self.rangeSeq.flatten())
            #print(self.expertLosses)
            self.expertAlphas = self.expertAlphas + self.gammas*(config.alpha_range-(self.expertAlphas>self.betas).astype(int))
            
            self.test_in = self.test_in.reshape(-1, 1)
            self.test_out = self.test_out.reshape(-1, 1)
            
            if(self.eta < float('inf')):
                #print(self.eta)
                print('Alice')
                print(self.expertLosses)
                self.expertBarWs = self.expertWs*np.exp(-self.eta*self.expertLosses)
                #expertNextWs = (1-sigma)*expertBarWs + sigma*(sum(expertBarWs))/k
                self.expertNextWs = (1-self.sigma)*self.expertBarWs/np.sum(self.expertBarWs) + self.sigma/self.Iter_ga
                
                #switch = rbinom(1,1,max(1-expertNextWs[curExpert]/expertWs[curExpert],0))
                self.expertProbs = self.expertNextWs/np.sum(self.expertNextWs)
                print(self.expertProbs)
                #if(switch == 1){
                self.curExpert = np.random.choice(np.arange(0, self.Iter_ga), 1, replace=False, p = self.expertProbs.flatten())
                #}
                self.expertWs = self.expertNextWs
                #print(self.expertWs)
            
            else:
                self.expertCumulativeLosses = self.expertCumulativeLosses + self.expertLosses
                self.curExpert = np.argmin(self.expertCumulativeLosses)

            #キャリブレーションセットで一番古いデータをトレーニングセットに移行
            #トレーニングセットでカーネルの係数更新
            self.new_vector = ol_tr.kernel_vector(self.input_ca[0].reshape(1,-1))
            print(self.new_vector.shape)
            for a in range(len(self.alpha)):
                #print('Garu')
                #print(self.kernel_weight.T)
                #print(self.new_vector)
                self.kernel_weight[a] = updating(output=self.output_ca[0], kernel_vector=self.new_vector, step_size=config.step_size, alpha=self.alpha[a], kernel_weight=self.kernel_weight[a], loss=self.loss)

            #キャリブレーションセットで一番古いデータを削除
            self.input_ca = np.delete(self.input_ca, 0, axis=0)
            self.output_ca = np.delete(self.output_ca, 0, axis=0)
            #読み取ったテストセットをキャリブレーションセットに追加
            print(self.test_in.shape)
            print(self.input_ca.shape)      
            self.input_ca = np.vstack((self.input_ca,self.test_in))
            self.output_ca = np.vstack((self.output_ca,self.test_out))

        self.calib_vector = ol_tr.kernel_vector(self.input_ca)
        #キャリブレーションセットで区間構築
        self.func_calib = np.zeros([len(self.alpha), 1, len(self.output_ca)])      
        for a in range(len(self.alpha)):
            self.func_calib[a,:,:] = np.dot(self.kernel_weight[a].T, self.calib_vector)
        self.func_low_c = self.func_calib[0].T
        self.func_high_c = self.func_calib[1].T
        self.func_hi=self.func_high_c.reshape(-1, 1)
        self.scores_c = np.maximum(self.output_ca - self.func_high_c.reshape(-1, 1), self.func_low_c.reshape(-1, 1) - self.output_ca)
        if self.alphat <= 0:
            self.confQuantAdapt_c = np.min(self.scores_c)
        elif self.alphat >= 1:
            self.confQuantAdapt_c = np.max(self.scores_c)
        else:
            self.confQuantAdapt_c = np.percentile(self.scores_c, self.alphat * 100)
            
        print(self.alphat)
        print(self.confQuantAdapt_c)
        self.X_c = self.confQuantAdapt_c
        self.final_vector = ol_tr.kernel_vector(self.input_train)
        for a in range(len(self.alpha)):
            print('Gara')
            print(self.kernel_weight.T)
            print(self.final_vector)
            self.func_est_fin[a,:,:] = np.dot(self.kernel_weight[a].T, self.final_vector)
        self.XX = np.full([len(self.input_train), 1], self.confQuantAdapt_c)
        self.func_low_f = self.func_est_fin[0].T
        self.func_high_f = self.func_est_fin[1].T
        self.lower_f = self.func_low_f.reshape(-1, 1) - self.XX.reshape(-1, 1)
        self.higher_f = self.func_high_f.reshape(-1, 1) + self.XX.reshape(-1, 1)
        self.func_est_final = np.hstack((self.lower_f, self.higher_f)).T
        self.XXrange = self.func_est_final[1] - self.func_est_final[0]
        self.range[-1] = np.sum(self.XXrange)/len(self.input_train)
        self.func_est_c_data[f"time_{i}"] = self.func_est_final

    def save(self):
        data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma']) + '/step=' + str(config.step_ACI) + '/CQRgt' 
        mkdir(data_path, exist_ok=True) 
        data_path = data_path + '/' + str(self.method['save_name']) + '.npz'
        print(data_path)
        self.box[:,-1] = self.coverage_db.flatten()
        np.savez_compressed(data_path, coverage_all=self.times, covX = self.cov_all, range_ave=self.range_func_est_ave, coverage_db=self.coverage_db, func_est=self.func_est_final, func_est_all=self.func_est_final, input_te = self.input_te, input_test = self.input_test, range=self.range, box = self.box)

    def saveX(self):
        data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma']) + '/step=' + str(config.step_ACI) + '/CQRgt' 
        mkdir(data_path, exist_ok=True) 
        data_path = data_path + '/func' + '.npz'
        print(data_path)
        self.box[:,-1] = self.coverage_db.flatten()
        np.savez_compressed(data_path, func = self.func_est_c_data)