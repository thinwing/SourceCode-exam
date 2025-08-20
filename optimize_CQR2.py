import numpy as np
import configuration.config as config
import configuration.address as address 
from algorithms import *
from os import makedirs as mkdir
from algorithms.online.loss_function import updating
from scipy.optimize import minimize_scalar
from collections import Counter
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import svds
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg import lstsq
import sys

class loss_func():
    def __init__(self, x, alpha):
        self.x = x
        self.alpha = alpha

    def pinball(self, gamma):
        if self.x > 0:
            result = self.alpha
            
        elif self.x < 0:
            result = self.alpha - 1
        
        else:
            result = self.x

        return result

    def pinball_moreau(self, gamma):
        x = self.x / gamma
        
        if x > self.alpha:
            result = self.alpha
        
        elif x < self.alpha - 1:
            result = self.alpha - 1
        
        else:
            result = x

        return result

    def pinball_smooth_relax(self, gamma):
        result = self.alpha - (1 / (1 + np.exp(self.x / gamma)))
        
        return result

    def pinball_huberized(self, gamma):
        # x = grad / delta
        x = self.x / gamma

        if x >= 1:
            result = self.alpha
        
        elif x <= -1:
            result = self.alpha - 1
        
        elif x < 0:
            result = (1 - self.alpha) * x
        
        else:
            result = self.alpha * x

        return result

def custom_pinv(A, tol=1e-10):
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    # 小さい特異値を無視
    S_inv = np.diag([1/s if s > tol else 0 for s in S])
    return Vt.T @ S_inv @ U.T

def pinv_lstsq(A):
    return lstsq(A, np.eye(A.shape[0]), cond=None)[0]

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

def pinv_cholesky(A):
    A_TA = A.T @ A
    c, lower = cho_factor(A_TA)
    return cho_solve((c, lower), A.T)

#勘違い克服版
def compute_rho(output, kernel_weight, kernel_vector, alpha, loss):
    # 勾配ノルムの最大値を求める
    grad_temp = (output - np.dot(kernel_weight.T, kernel_vector))
    if grad_temp.ndim == 1:
        ls = loss_func(x=grad_temp[0], alpha=alpha)
    else:
        ls = loss_func(x=grad_temp[0,0], alpha=alpha)
    rho_C = eval('ls.' + loss['loss'])(loss['gamma'])
    rho_C = abs(rho_C)
    return rho_C

def compute_new(kernel_vector):
    l2_norm = np.linalg.norm(kernel_vector)
    return l2_norm

def compute_gamma(scores_c, z):
    z = z.reshape(-1)
    scores_c = scores_c.reshape(-1)
    sorted_indices = np.argsort(scores_c)
    # zとscores_cを同じ順序で並べ替え
    z_s = z[sorted_indices]
    scores_s = scores_c[sorted_indices]
    endpoint = len(z_s)
    #print('ama')
    #print(scores_s)
    #print(z_s)
    max_grad = 0
    threshold = 1.0
    for i in range(1, endpoint):
        #print('mairi')
        now_grad = abs((scores_s[i]-scores_s[i-1])/(z_s[i]-z_s[i-1]))
        if abs(scores_s[i]-scores_s[i-1]) > threshold or abs(z_s[i]-z_s[i-1]) < threshold:
            now_grad = max_grad
        if now_grad > max_grad:
            max_grad = now_grad
        #print(max_grad)
        #print((scores_s[i]-scores_s[i-1]))
        #print((z_s[i]-z_s[i-1]))
    return max_grad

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
        print(self.input_train)
        sys.exit()
        ol = eval(self.method['method'])(input=self.input_train, dict_band=self.method['dict_band'])
        ol.dict_define(self.method['variable'])
        self.kernel_vector = ol.kernel_vector(self.input_train)
        self.kernel_vector_eval = ol.kernel_vector(self.input_test)
        
    def learning(self, loss):
        #dim = len(self.input_test[0])
        #self.rho2 = config.rho
        print(self.Iter)
        tinit = 500
        self.last_sixth1 = self.input_test.iloc[tinit:,:]
        self.last_sixth2 = self.output_test.iloc[tinit:]

        # テストセット
        self.first_five_sixths_array1 = self.input_test.iloc[:tinit,:]
        self.first_five_sixths_array2 = self.output_test.iloc[:tinit]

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

                #トレーニングセットのカーネルベクトルを定義
        #ol_tr = eval(self.method['method'])(input=self.first_five_sixths_array1, dict_band=self.method['dict_band'])
        print("self.first_five_sixths_array1.values")
        print(self.first_five_sixths_array1.values)
        ol_tr = eval(self.method['method'])(input=self.first_five_sixths_array1.values, dict_band=self.method['dict_band'])

        print("ACE")
        print(self.method['variable'])

        ol_tr.dict_define(self.method['variable'])
        print('piero')
        print(self.input_tr.shape)
        self.train_vector = ol_tr.kernel_vector(self.input_tr)
        print('Tough')
        print(self.train_vector.shape)
        #トレーニングセットでカーネルの重み計算
        gd = grad(alpha=self.alpha, loss=loss, Iter=self.Iter_tr, kernel_vector=self.train_vector, kernel_vector_eval=self.train_vector, output_train=self.output_tr)
        self.learned = gd.learning(step_size=config.step_size)
        self.func_est = self.learned[0]
        self.func_est_fin = np.zeros([len(self.alpha), 1, len(self.output_test)])      
        self.kernel_weight = self.learned[1]
        print('gd')
        print(self.alpha)
        print(self.func_est_fin.shape)
        print('Gr')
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
            print('syaro')
            self.alpha = self.alpha.flatten()
            print(self.alpha.shape)
            self.func_calib = np.zeros([len(self.alpha), 1, len(self.output_ca)])      
            print('saz')
            #重みと掛ける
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
                self.ranumber = int(tinit) + i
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
            self.test_in = self.input_te[i]
            self.test_out = self.output_te.iloc[i]
            print('kyu')
            print(self.test_in)
            print(self.test_out)
            self.test_vector = ol_tr.kernel_vector(self.test_in)
            self.func_test = np.zeros([len(self.alpha), 1, len(self.test_in)])
            #重みと掛ける
            for a in range(len(self.alpha)):
                self.func_test[a,:,:] = np.dot(self.kernel_weight[a].T, self.test_vector)
            print(self.func_test[a,:,:])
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
            else:
                self.alphat += config.step_ACI*(config.alpha_range)
            
            #self.test_in = self.test_in[i].reshape(1, -1)
            self.test_in = self.test_in.reshape(1, -1)

            #self.test_out = self.test_out.iloc[i].reshape(1, -1)
            self.test_out = self.test_out.reshape(1, -1)
            
            #キャリブレーションセットで一番古いデータをテストセットに移行
            #テストセットでカーネルの係数更新
            self.new_vector = ol_tr.kernel_vector(self.input_ca[0].reshape(1,-1))
            self.loss = loss
            for a in range(len(self.alpha)):
                self.kernel_weight[a] = updating(output=self.output_ca[0], kernel_vector=self.new_vector, step_size=config.step_size, alpha=self.alpha[a], kernel_weight=self.kernel_weight[a], loss=self.loss)
                #self.kernel_weight[a] = updating(output=self.output_ca[0], kernel_vector=self.new_vector, step_size=config.step_size, alpha=self.alpha[a], kernel_weight=self.kernel_weight[a])

            #キャリブレーションセットで一番古いデータを削除
            self.input_ca = np.delete(self.input_ca, 0, axis=0)
            self.output_ca = np.delete(self.output_ca, 0, axis=0)
            #読み取ったテストセットをキャリブレーションセットに追加
            print(self.test_in.shape)
            print(self.input_ca.shape)
            self.input_ca = np.vstack((self.input_ca,self.test_in))
            self.output_ca = np.vstack((self.output_ca,self.test_out))

            if i % 600 == 0:
                self.func_X = np.vstack([self.lower_t, self.higher_t])
                data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma']) + '/step=' + str(config.step_ACI) + '/CQR' + '/t=' + str(i)
                mkdir(data_path, exist_ok=True) 
                data_path = data_path + '/' + str(self.method['save_name']) + '.npz'
                print(data_path)
                np.savez_compressed(data_path, func_est = self.func_X)

        self.calib_vector = ol_tr.kernel_vector(self.input_ca)
        #キャリブレーションセットで区間構築
        print('kai')
        print(len(self.alpha))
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
        
        print(self.input_test.shape)
        
        self.final_vector = ol_tr.kernel_vector(self.input_test.values)
        print('Weight')
        print(self.kernel_weight.shape)
        print(self.final_vector.shape)
        print(self.func_est_fin.shape)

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
        data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma']) + '/step=' + str(config.step_ACI) + '/CQR' 
        mkdir(data_path, exist_ok=True) 
        data_path = data_path + '/' + str(self.method['save_name']) + '.npz'
        print(data_path)
        np.savez_compressed(data_path, func_est = self.func_est_final, coverage_all=self.times, covX = self.cov_all, range_ave=self.range_func_est_ave,  range=self.range)