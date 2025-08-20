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

        self.rho = 0.5
        self.alpha = alpha
        self.Iter = config.Iter
        self.method = method
        
        self.data_path_temp = 'result/text/dim=' + str(len(self.input_train[0])) + '/' + str(noise['noise_type']) + '/' + str(observation['outlier_type']) + '/outlier_rate=' + str(outlier_rate) + '/var_type=' + str(config.var_type) + '/Iter=' + str(self.Iter) + '/alpha=' + str(alpha_range) 
        self.data_path = self.data_path_temp + '/hal/trial=' + str(trial) + '/'
        mkdir(self.data_path, exist_ok=True)

    def eval(self, ground_truth):
        self.coverage_all = coverage(func_est=self.func_est_final, output_test=self.output_test, alpha=self.alpha, Iter=self.Iter, method=self.method)
        # print(self.coverage_all)
        self.coverage = coverage(func_est=self.func_est_final, output_test=self.output_test, alpha=self.alpha, Iter=self.Iter, method=self.method)
        self.cov_all = np.sum(self.times)/(int(len(self.times)))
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
        dim = len(self.input_test[0])
        tinit = 500
        #tinit = 3000
        self.rho2 = config.rho

        if dim == 1:
            self.last_sixth1 = self.input_test[tinit:]
            self.last_sixth2 = self.output_test[tinit:]

            self.last_sixthX = self.output_true_test[tinit:]

            # テストセット
            self.first_five_sixths_array1 = self.input_test[:tinit]
            self.first_five_sixths_array2 = self.output_test[:tinit]

            self.first_five_sixths_arrayX = self.output_true_test[:tinit]

        else:
            self.last_sixth1 = self.input_test[tinit:,:]
            self.last_sixth2 = self.output_test[tinit:]

            self.last_sixthX = self.output_true_test[tinit:]

            # テストセット
            self.first_five_sixths_array1 = self.input_test[:tinit,:]
            self.first_five_sixths_array2 = self.output_test[:tinit]

            self.counter = len(self.first_five_sixths_array2)

        self.loss = loss
        self.input_tr = self.first_five_sixths_array1
        self.output_tr = self.first_five_sixths_array2
        self.input_te = self.last_sixth1
        self.output_te = self.last_sixth2
        self.Iter_tr = len(self.input_tr)
        self.Iter_te = len(self.input_te)
        nu = np.zeros(self.Iter_tr)
        number = self.Iter_tr

        #トレーニングセットのカーネルベクトルを定義
        #print(self.first_five_sixths_array1.shape)
        ol_tr = eval(self.method['method'])(input=self.first_five_sixths_array1, dict_band=self.method['dict_band'])
        ol_tr.dict_define(self.method['variable'])
        #print('piero')
        #print(self.input_tr.shape)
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
        self.times2 = np.zeros(self.Iter_te)
        self.range = np.zeros(self.Iter_te)
        self.alphat = config.alpha_range
        self.box = np.zeros((3,self.Iter_te))
        self.trliab = len(self.output_tr)
        
        self.epsilon = 0.1
        self.etas = np.array([1/(t**(1/2+self.epsilon)) for t in range(1, (self.Iter_te)+1)])

        for i in range(self.Iter_te - 10):
            #kuka
            self.func_trlib = np.zeros([len(self.alpha), 1, len(self.output_tr)])

            for a in range(len(self.alpha)):
                self.func_trlib[a,:,:] = np.dot(self.kernel_weight[a].T, self.train_vector)
            
            #適合性スコア算出
            self.func_low_c = self.func_trlib[0].T
            self.func_high_c = self.func_trlib[1].T
            self.func_hi=self.func_high_c.reshape(-1, 1)
            selected_high_c = self.output_tr - self.func_high_c.reshape(-1, 1)
            selected_low_c = self.func_low_c.reshape(-1, 1) - self.output_tr

            # high の場合は self.func_high_c、low の場合は self.func_low_c の値を記録
            selected_values = np.where(
                selected_high_c >= selected_low_c,
                self.func_high_c.reshape(-1, 1),  # high の場合
                self.func_low_c.reshape(-1, 1)   # low の場合
            )
            self.scores_c = np.maximum(selected_high_c, selected_low_c)
            print(self.alphat)
            
            #if i == 0:
            #print(self.output_tr.shape)
            cycle = len(self.output_tr)
            ro_low = np.zeros(cycle)
            ro_up = np.zeros(cycle)
            #print(cycle)
            
            for n in range (cycle):
                ro_up[n] = compute_rho(output=self.output_tr[n], kernel_weight=self.kernel_weight[0], kernel_vector=self.train_vector[:,n], alpha=self.alpha[0], loss=self.loss)
                ro_low[n] = compute_rho(output=self.output_tr[n], kernel_weight=self.kernel_weight[1], kernel_vector=self.train_vector[:,n], alpha=self.alpha[1], loss=self.loss)
                nu[n] = compute_new(kernel_vector=self.train_vector[:,n])
            rho = np.minimum(ro_low,ro_up)
            #else:
            #print('OO')
            #print(nu.shape)
            
            #print(self.input_tr.shape)
            #print(self.xinv)
            #print(self.xinv.shape)
                
            #テストセットのカーネルベクトル計算
            self.test_in = self.input_te[i]
            self.test_out = self.output_te[i]
            self.test_vector = ol_tr.kernel_vector(self.test_in.reshape(1,-1))
            self.func_test = np.zeros([len(self.alpha), 1, len(self.test_in)])
            #重みと掛ける
            for a in range(len(self.alpha)):
                self.func_test[a,:,:] = np.dot(self.kernel_weight[a].T, self.test_vector)
            self.func_low_t = self.func_test[0].T
            self.func_high_t = self.func_test[1].T
            #ここから適合性スコアチェック
            #rho_new = np.minimum(ro_low,ro_up)
            number = number+1
            print(i)
            ro_upn = compute_rho(output=self.test_out, kernel_weight=self.kernel_weight[0], kernel_vector=self.test_vector, alpha=self.alpha[0], loss=self.loss)
            ro_lown = compute_rho(output=self.test_out, kernel_weight=self.kernel_weight[1], kernel_vector=self.test_vector, alpha=self.alpha[1], loss=self.loss)
            rho_new = np.min([ro_lown, ro_upn])
            #rho = np.hstack((rho, rho_new))
            nu_new = compute_new(kernel_vector=self.test_vector)
            #nu = np.hstack((nu, nu_new))
            gamma_new = compute_gamma(scores_c=self.scores_c, z=selected_values)
            
            barrho = np.median(rho)
            barrhom = np.full([int(number-1), 1], barrho).reshape(-1)
            
            #print(rho.shape)
            tau = gamma_new*nu*(rho+barrhom)/(config.smooth*(number))
        
            #tau = gamma_new*rho*nu
            tau_new = 2.0*gamma_new*nu_new*(rho_new+barrho)/(config.smooth*(number))
            tau_new = abs(tau_new)
            #self.scores_cn = self.scores_c + tau
            self.scores_cn = self.scores_c - tau.reshape(-1,1)
            self.scores_cn = self.scores_cn.flatten()
        
            self.len = len(self.scores_cn)
            self.weights=self.rho2**(np.arange(self.len,0,-1))
            self.weights=self.weights.flatten()
            self.weights = self.weights / np.sum(self.weights)
            #self.sorted_pairs = sorted(zip(self.scores_cn, self.weights))
            #self.sorted_pairs = sorted(list(zip(self.scores_cn, self.weights)))
            #self.sorted_score, self.sorted_weight = zip(*self.sorted_pairs)
            sorted_indices = np.argsort(self.scores_cn)
            # scores_cn と weights を同じ順番に並べ替え    
            self.sorted_scores = self.scores_cn[sorted_indices]
            self.sorted_weight = self.weights[sorted_indices]
            self.weightcount = 0.0
            n = 0
            while self.weightcount < self.alphat:
                n = n + 1
                n = min(n, len(self.sorted_weight))
                self.weightcount += (self.sorted_weight[n-1])
            
            #if abs(self.sorted_score[n-1] - self.alphat) > abs(self.sorted_score[n-2] - self.alphat): 
             #   self.confQuantAdapt_c = self.sorted_score[n-2]
            #else: 
                #self.confQuantAdapt_c = self.sorted_score[n-1]
            #print(self.sorted_score[n-1])
            self.confQuantAdapt_c = self.sorted_scores[n-1]
            
            #if self.alphat <= 0:
             #   self.confQuantAdapt_c = np.min(self.scores_cn)
            #elif self.alphat >= 1:
             #   self.confQuantAdapt_c = np.max(self.scores_cn)
            #else:
            #    self.confQuantAdapt_c = np.percentile(self.scores_cn, self.alphat * 100)
            #print(self.confQuantAdapt_c)
            #print(tau[0])
            #print(tau[-1])
            #self.X_c = self.confQuantAdapt_c + tau_new
            print()
            self.X_c = self.confQuantAdapt_c - tau_new

            #if i % 100 == 0:
                #self.xinv = custom_pinv(self.train_vector)
                
                #self.fun = self.func_trlib[0,:,:]
                #self.ranumber = len(self.fun.reshape(-1,1))
                #self.XX_c = np.full([self.ranumber, 1], self.X_c)
                #self.w = np.dot(self.XX_c.T, self.xinv)
                #self.kernel_weight[0] = self.kernel_weight[0] - self.w.T
                #self.kernel_weight[1] = self.kernel_weight[1] + self.w.T
                
                #ここまで時刻tでの予測区間推定
                #ここからt+1のテストセットのデータがふくまれているかチェック
                #1ループ目はリプシッツ定数を求める
            
            #テストセットのデータが区間に含まれるかチェック          
            print(self.X_c)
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
            
            if i > 500:
            #if i != 0 and (self.times[i] + self.times[i-1] == 2 or self.times[i] + self.times[i-1] == 0):
                self.input_tr = np.delete(self.input_tr, 0, axis=0)
                #print('nui')
                #print(self.output_tr.shape)
                self.output_tr = np.delete(self.output_tr, 0, axis=0)
                #print(self.output_tr.shape)
                number = number - 1
            
            self.test_in = self.test_in.reshape(1, -1)
            self.test_out = self.test_out.reshape(1, -1)
            
            self.test_out_2 = self.output_te[i + 10]
            if self.lower_t[0] <= self.test_out_2 <= self.higher_t[0]:
                self.times2[i] = 1.0
                #self.alphat += config.step_ACI*(config.alpha_range - 1)
            if i >=10:
                self.alphat += config.step_ACI*(config.alpha_range - self.times2[i-10])
            #キャリブレーションセットで一番古いデータをトレーニングセットに移行
            #トレーニングセットでカーネルの係数更新
            for a in range(len(self.alpha)):
                #print('Garu')
                #print(self.kernel_weight.T)
                #print(self.new_vector)
                self.kernel_weight[a] = updating(output=self.test_out, kernel_vector=self.test_vector, step_size=config.step_size, alpha=self.alpha[a], kernel_weight=self.kernel_weight[a], loss=self.loss)

            #読み取ったテストセットをキャリブレーションセットに追加
            print('ray')
            self.input_tr = np.vstack((self.input_tr,self.test_in))
            self.output_tr = np.vstack((self.output_tr,self.test_out))
            #self.ray = np.median(self.scores_c)
            #self.roo = np.average(self.func_high_t)
            #print(self.ray)
            #print(self.roo)
            print(self.X_c)
            print(self.alphat)
            self.train_vector = ol_tr.kernel_vector(self.input_tr)
            nu = np.zeros(number)

        self.calib_vector = ol_tr.kernel_vector(self.input_tr)
        #キャリブレーションセットで区間構築
        self.func_trlib = np.zeros([len(self.alpha), 1, len(self.output_tr)])      
        for a in range(len(self.alpha)):
            self.func_trlib[a,:,:] = np.dot(self.kernel_weight[a].T, self.calib_vector)
        self.func_low_c = self.func_trlib[0].T
        self.func_high_c = self.func_trlib[1].T

        self.func_hi=self.func_high_c.reshape(-1, 1)
        self.scores_up = (self.output_tr - self.func_high_c.reshape(-1, 1))
        self.scores_low = (self.func_low_c.reshape(-1, 1) - self.output_tr)
        self.scores_c = np.maximum(self.output_tr - self.func_high_c.reshape(-1, 1), self.func_low_c.reshape(-1, 1) - self.output_tr)
        
        number = number+1
        ro_upn = compute_rho(output=self.test_out, kernel_weight=self.kernel_weight[0,:], kernel_vector=self.test_vector, alpha=self.alpha[0], loss=self.loss)
        ro_lown = compute_rho(output=self.test_out, kernel_weight=self.kernel_weight[1,:], kernel_vector=self.test_vector, alpha=self.alpha[1], loss=self.loss)
        rho_new = np.min([ro_lown, ro_upn])
        #rho = np.hstack((rho, rho_new))
        cycle = len(self.output_tr)
        
        ro_low = np.zeros(cycle)
        ro_up = np.zeros(cycle)
            
        for n in range (cycle):
            nu[n] = compute_new(kernel_vector=self.train_vector[:,n])
            ro_up[n] = compute_rho(output=self.output_tr[n], kernel_weight=self.kernel_weight[0], kernel_vector=self.calib_vector[:,n], alpha=self.alpha[0], loss=self.loss)
            ro_low[n] = compute_rho(output=self.output_tr[n], kernel_weight=self.kernel_weight[1], kernel_vector=self.calib_vector[:,n], alpha=self.alpha[1], loss=self.loss)
        rho = np.minimum(ro_low,ro_up)
        #rho = np.hstack([rho, rho_new])
        nu_new = compute_new(kernel_vector=self.test_vector)
        #nu = np.hstack((nu, nu_new))
        gamma_new = compute_gamma(scores_c=self.scores_c, z=self.func_high_c)
        barrho = np.median(rho)
        barrhom = np.full([int(number-1), 1], barrho)
        #numbers = np.arange(2, number+1)
        #print(gamma_new.shape)  # 例: (957,)
        #print(nu.shape)         # 例: (957,)
        #print(rho.shape)        # 例: (957, 956)
        #print(barrhom.shape)    # 例: (957, 956)
        #print(config.smooth)    # 例: スカラー値
        tau = gamma_new*nu*(rho+barrhom)/(config.smooth*number)
    
        #tau = gamma_new*rho*nu
        tau_new = gamma_new*nu_new*(rho_new+barrho)/(config.smooth*(number+1))
        self.scores_cn = self.scores_c + tau

        self.confQuantAdapt_c = np.percentile(self.scores_cn, self.alphat * 100)
        print(self.alphat)
        print(self.confQuantAdapt_c)
        self.X_c = self.confQuantAdapt_c
        self.final_vector = ol_tr.kernel_vector(self.input_train)
        for a in range(len(self.alpha)):
            print('Gara')
            print(self.kernel_weight.T)
            print(self.final_vector)
            self.func_est_fin[a,:,:] = np.dot(self.kernel_weight[a].T, self.final_vector)
        self.XX = np.full([len(self.input_train), 1], self.X_c)
        self.func_low_f = self.func_est_fin[0].T
        self.func_high_f = self.func_est_fin[1].T
        self.lower_f = self.func_low_f.reshape(-1, 1) - self.XX.reshape(-1, 1)
        self.higher_f = self.func_high_f.reshape(-1, 1) + self.XX.reshape(-1, 1)
        self.func_est_final = np.hstack((self.lower_f, self.higher_f)).T
        self.XXrange = self.func_est_final[1] - self.func_est_final[0]
        self.range[-1] = np.sum(self.XXrange)/len(self.input_train)
        self.func_est_c_data = {}
        self.func_est_c_data[f"time_{i}"] = self.func_est_final

    def save(self):
        data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma']) + '/step=' + str(config.step_ACI) + '/CQRNY' 
        mkdir(data_path, exist_ok=True) 
        data_path = data_path + '/' + str(self.method['save_name']) + '.npz'
        print(data_path)
        self.box[:,-1] = self.coverage_db.flatten()
        np.savez_compressed(data_path, coverage_all=self.times2, covX = self.cov_all, range_ave=self.range_func_est_ave, coverage_db=self.coverage_db, func_est=self.func_est_final, func_est_all=self.func_est_final, input_te = self.input_te, input_test = self.input_test, range=self.range, box = self.box)