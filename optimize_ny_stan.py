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
from sklearn.preprocessing import MinMaxScaler
import sys
import pandas as pd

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
    rho_C = getattr(ls, loss['loss'])(loss['gamma'])
    rho_C = abs(rho_C)
    return rho_C

def compute_new(kernel_vector):
    l2_norm = np.linalg.norm(kernel_vector)
    return l2_norm

def compute_gamma(scores_c, z):
    z = z.reshape(-1)
    if isinstance(scores_c, pd.Series):
        scores_c = scores_c.to_numpy().reshape(-1)
    else:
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

    # def __init__(self, observation, noise, data, alpha, method, trial, outlier_rate):
    #     # Data LOADING
    #     self.output_train = observation['output_train']
    #     self.output_test = observation['output_test']
    #     alpha_range = round(alpha[1] - alpha[0], 3)
    #     self.input_train = data['input_train']
    #     self.output_true_train = data['output_true_train']
        
    #     self.input_test = data['input_test']
    #     self.output_true_test = data['output_true_test']
        
    #     self.output_test_noise = observation['output_test_noise']

    #     self.noise_max = noise['noise_test']

    #     self.rho = 0.5
    #     self.alpha = alpha
    #     self.Iter = config.Iter
    #     self.method = method
        
    #     self.data_path_temp = 'result/text/dim=' + str(len(self.input_train[0])) + '/' + str(noise['noise_type']) + '/' + str(observation['outlier_type']) + '/outlier_rate=' + str(outlier_rate) + '/var_type=' + str(config.var_type) + '/Iter=' + str(self.Iter) + '/alpha=' + str(alpha_range) 
    #     self.data_path = self.data_path_temp + '/hal/trial=' + str(trial) + '/'
    #     mkdir(self.data_path, exist_ok=True)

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
        ol = eval(self.method['method'])(input=self.input_train, dict_band=self.method['dict_band'])
        ol.dict_define(self.method['variable'])
        self.kernel_vector = ol.kernel_vector(self.input_train)
        self.kernel_vector_eval = ol.kernel_vector(self.input_test)
        
        
    def learning(self, loss):
        self.loss = loss
        #dim = len(self.input_test[0])
        tinit = 500
        #tinit = 3000
        self.rho2 = config.rho

        self.last_sixth1 = self.input_test.iloc[tinit:,:]
        self.last_sixth2 = self.output_test.iloc[tinit:]

        # テストセット
        self.first_five_sixths_array1 = self.input_test.iloc[:tinit,:]
        self.first_five_sixths_array2 = self.output_test.iloc[:tinit]

        self.counter = len(self.first_five_sixths_array2)

        self.input_tr = self.first_five_sixths_array1
        self.output_tr = self.first_five_sixths_array2.values.reshape(-1, 1)
        self.input_te = self.last_sixth1
        self.output_te = self.last_sixth2
        self.Iter_tr = len(self.input_tr)
        self.Iter_te = len(self.input_te)
        nu = np.zeros(self.Iter_tr)
        number = self.Iter_tr

#        self.input_final = self.input_tr[:-1001]
 #       print('XXX')
  #      print(self.input_tr.shape)
   #     print(self.input_final.shape)
    #    sys.exit()

        #正規化
        self.input_tr = np.asarray(self.input_tr)
        self.input_te = np.asarray(self.input_te)
        #lat_lon_indices = [6, 7]
        lat_lon_indices = [5]
        other_indices = [i for i in range(self.input_tr.shape[1]) if i not in lat_lon_indices]
        # 緯度・経度だけをスケーリング
        scaler = MinMaxScaler()
        coords_tr = self.input_tr[:, lat_lon_indices]
        coords_te = self.input_te[:, lat_lon_indices]
        coords_tr_scaled = scaler.fit_transform(coords_tr)
        coords_te_scaled = scaler.transform(coords_te)
        # その他の特徴量をノルム1で正規化（必要なら）
        other_tr = self.input_tr[:, other_indices]
        other_te = self.input_te[:, other_indices]# ノルム正規化（例）
        norms = np.linalg.norm(other_tr, ord=2, axis=0, keepdims=True)
        other_tr_normed = other_tr / norms
        other_te_normed = other_te / norms
        
        #必要に応じて
        coords_tr_scaled = coords_tr / norms
        coords_te_scaled = coords_te / norms
        
        
        # 結合して再構築
        self.input_tr = np.concatenate([coords_tr_scaled, other_tr_normed], axis=1)
        self.input_te = np.concatenate([coords_te_scaled, other_te_normed], axis=1)

        #トレーニングセットのカーネルベクトルを定義
        #print(self.first_five_sixths_array1.shape)
        ol_tr = eval(self.method['method'])(input=self.input_tr, dict_band=self.method['dict_band'])
        ol_tr.dict_define(self.method['variable'])
        #print('piero')
        #print(self.input_tr.shape)
        self.train_vector = ol_tr.kernel_vector(self.input_tr)
        #トレーニングセットでカーネルの重み計算
        #print(self.train_vector.shape)
        gd = grad(alpha=self.alpha, loss=loss, Iter=self.Iter_tr, kernel_vector=self.train_vector, kernel_vector_eval=self.train_vector, output_train=self.output_tr)
        self.learned = gd.learning(step_size=config.step_size)
        self.func_est = self.learned[0]
        self.kernel_weight = self.learned[1]
        #print(self.kernel_weight.shape)
        self.times = np.zeros(self.Iter_te)
        self.range = np.zeros(self.Iter_te)
        self.alphat = config.alpha_range
        self.box = np.zeros((3,self.Iter_te))
        self.trliab = len(self.output_tr)
        
        self.epsilon = 0.1
        self.etas = np.array([1/(t**(1/2+self.epsilon)) for t in range(1, (self.Iter_te)+1)])

        for i in range(self.Iter_te):
            # --- 適合性スコア算出 ---
            func_low_c = (self.kernel_weight[0].T @ self.train_vector).ravel()
            func_high_c = (self.kernel_weight[1].T @ self.train_vector).ravel()

            selected_high_c = self.output_tr.ravel() - func_high_c
            selected_low_c = func_low_c - self.output_tr.ravel()
            selected_values = np.where(selected_high_c >= selected_low_c, func_high_c, func_low_c)

            self.scores_c = np.maximum(selected_high_c, selected_low_c)

            # --- rho計算をベクトル化 ---
            ro_up = np.array([
                compute_rho(output=o, kernel_weight=self.kernel_weight[0],
                            kernel_vector=self.train_vector[:,i], alpha=self.alpha[0], loss=self.loss)
                for i, o in enumerate(self.output_tr.ravel())
            ])
            ro_low = np.array([
                compute_rho(output=o, kernel_weight=self.kernel_weight[1],
                            kernel_vector=self.train_vector[:,i], alpha=self.alpha[1], loss=self.loss)
                for i, o in enumerate(self.output_tr.ravel())
            ])
            rho = np.minimum(ro_low, ro_up)

            # テストセットのカーネルベクトル計算
            self.test_in = self.input_te[i]
            self.test_out = self.output_te.iloc[i]
            self.test_vector = ol_tr.kernel_vector(self.test_in.reshape(1, -1))  # (d, 1)

            # kernel_weight を縦に積んで一括計算
            # 形状: (num_alpha, d)
            W = np.hstack([w for w in self.kernel_weight])  

            # (num_alpha, d) @ (d, 1) -> (num_alpha, 1)
            self.func_test = np.dot(W.T, self.test_vector)

            # low と high を抽出
            self.func_low_t, self.func_high_t = self.func_test[0], self.func_test[1]

            number += 1
            # nu もまとめて計算
            nu = np.array([compute_new(self.train_vector[:,i]) for i in range(self.train_vector.shape[1])])
            ro_upn = compute_rho(output=self.test_out, kernel_weight=self.kernel_weight[0], kernel_vector=self.test_vector, alpha=self.alpha[0], loss=self.loss)
            ro_lown = compute_rho(output=self.test_out, kernel_weight=self.kernel_weight[1], kernel_vector=self.test_vector, alpha=self.alpha[1], loss=self.loss)
            rho_new = np.min([ro_lown, ro_upn])
            nu_new = compute_new(kernel_vector=self.test_vector)

            # --- gamma の計算 ---
            gamma_new = compute_gamma(scores_c=self.scores_c, z=selected_values)

            barrho = np.median(rho)
            tau = gamma_new * nu * (rho + barrho) / (config.smooth * number)
            tau_new = 2.0*gamma_new*nu_new*(rho_new+barrho)/(config.smooth*(number))
            tau_new = abs(tau_new)

            # --- scores_cn 更新 ---
            self.scores_cn = self.scores_c - tau

            # --- 重み付き分位点を高速化 ---
            weights = self.rho2 ** np.arange(len(self.scores_cn), 0, -1)
            weights /= weights.sum()

            sorted_idx = np.argsort(self.scores_cn)
            sorted_scores = self.scores_cn[sorted_idx]
            sorted_weights = weights[sorted_idx]

            cumsum_w = np.cumsum(sorted_weights)
            n = np.searchsorted(cumsum_w, self.alphat)
            self.confQuantAdapt_c = sorted_scores[min(n, len(sorted_scores)-1)]

            self.X_c = self.confQuantAdapt_c - tau_new

            # 区間の下限・上限を算出
            self.lower_t = self.func_low_t - self.X_c
            self.higher_t = self.func_high_t + self.X_c

            # 適合性スコアに含まれるかチェック
            inside_interval = (self.lower_t[0] <= self.test_out <= self.higher_t[0])

            # alphat 更新
            if inside_interval:
                self.times[i] = 1.0
                self.alphat += config.step_ACI * (config.alpha_range - 1)
            else:
                self.alphat += config.step_ACI * config.alpha_range

            # 0～1の範囲にクリップ
            self.alphat = np.clip(self.alphat, 0.0, 1.0)

            # 古いデータを削除（500点を超えたら）
            if i > 500:
                self.input_tr = self.input_tr[1:, :]
                self.output_tr = self.output_tr[1:, :]
                number -= 1

            # test 入出力を reshape
            self.test_in = self.test_in.reshape(1, -1)
            self.test_out = np.array(self.test_out).reshape(1, -1)

            # --- カーネル重みの更新 ---
            for a in range(len(self.alpha)):
                self.kernel_weight[a] = updating(
                    output=self.test_out,
                    kernel_vector=self.test_vector,
                    step_size=config.step_size,
                    alpha=self.alpha[a],
                    kernel_weight=self.kernel_weight[a],
                    loss=self.loss
                )

            # --- キャリブレーションセットに追加 ---
            if self.output_tr.ndim == 1:
                self.output_tr = self.output_tr.reshape(-1, 1)

            self.input_tr = np.vstack((self.input_tr, self.test_in))
            self.output_tr = np.vstack((self.output_tr, self.test_out))

            # 学習用ベクトルの更新
            self.train_vector = ol_tr.kernel_vector(self.input_tr)
            nu = np.zeros(number)

            print(number)
            print('hochang')
            print(self.lower_t[0] < self.test_out < self.higher_t[0])
            print(self.alphat)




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
        nu = nu.reshape(-1,1)
        rho = rho.reshape(-1,1)
        tau = gamma_new*nu*(rho+barrhom)/(config.smooth*number)
        print('Shadow')
        print(nu.shape)
        print(rho.shape)
        print(barrhom.shape)
    
        #tau = gamma_new*rho*nu
        tau_new = gamma_new*nu_new*(rho_new+barrho)/(config.smooth*(number+1))
        self.scores_cn = self.scores_c + tau
        print('Shadow')
        print(self.scores_cn.shape)
        print(tau.shape)

        if self.alphat >= 1:
            self.confQuantAdapt_c = np.percentile(self.scores_cn, 100)
        elif self.alphat <= 0:
            self.confQuantAdapt_c = np.percentile(self.scores_cn, 0)
        else:
            self.confQuantAdapt_c = np.percentile(self.scores_cn, self.alphat * 100)
        print(self.alphat)
        print(self.confQuantAdapt_c)
        self.X_c = self.confQuantAdapt_c

        self.final_vector = ol_tr.kernel_vector(self.input_tr)
        self.func_est_fin = np.zeros([len(self.alpha), 1, len(self.output_tr)])
        for a in range(len(self.alpha)):
            print('Gara')
            print(self.kernel_weight.T)
            print(self.final_vector)
            self.func_est_fin[a,:,:] = np.dot(self.kernel_weight[a].T, self.final_vector)
        self.XX = np.full([len(self.input_tr), 1], self.X_c)
        self.func_low_f = self.func_est_fin[0].T
        self.func_high_f = self.func_est_fin[1].T
        self.lower_f = self.func_low_f.reshape(-1, 1) - self.XX.reshape(-1, 1)
        self.higher_f = self.func_high_f.reshape(-1, 1) + self.XX.reshape(-1, 1)
        self.func_est_final = np.hstack((self.lower_f, self.higher_f)).T
        self.XXrange = self.func_est_final[1] - self.func_est_final[0]
        self.range[-1] = np.sum(self.XXrange)/len(self.input_tr)
        self.func_est_c_data = {}
        self.func_est_c_data[f"time_{i}"] = self.func_est_final

    def save(self, filename):
        data_path = self.data_path + '/online/' + str(self.loss['loss']) + '/\u03b3=' + str(self.loss['gamma']) + '/step=' + str(config.step_ACI) + '/'  + str(filename)
        mkdir(data_path, exist_ok=True) 
        data_path = data_path + '/' + str(self.method['save_name']) + '.npz'
        print(data_path)
        self.box[:,-1] = self.coverage_db.flatten()
        np.savez_compressed(data_path, coverage_all=self.times, covX = self.cov_all, range_ave=self.range_func_est_ave, coverage_db=self.coverage_db, func_est=self.func_est_final, func_est_all=self.func_est_final, input_te = self.input_te, input_test = self.input_test, range=self.range, box = self.box)