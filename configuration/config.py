import numpy as np
### THIS IS THE CONFIG FILE ###

optimize_flag = 'custom'
data_flag = 'off'
onlyCOQKRflag = 'off'
onlyACIflag = 'off'
# num_divide = 3

start = 0
limit = 1

#---------- data ----------#
input_dim = 3
output_dim = 1
Iter = 3000
Iter_batch = 500
trial = 25
outlier_rate_temp = np.arange(6) * 0.02
#outlier_rate = outlier_rate_temp[:]
outlier_rate = 0.03

noise_type_all = ('normal', 'linear_expansion', 'exp_wave',)
#noise_types = ('linear_expansion',)
noise_types = ('exp_wave',)

outlier_type_all = ('nothing', 'sparse', 'impulse',)
outlier_types = ('sparse',)

#---------- type ------------#
## if you want to a training data, they are used.

#noise_type = 'linear_expansion'だとノイズが非線形にばらつくため，上限と下限が非線形関数の従来手法ACI+QRがうまくいかなくなります
#noise_type = 'linear_expansion'
noise_type = 'exp_wave'
outlier_type = 'sparse'
outlier_rate_single = 0.03

#--------- algorithms ---------#
num_estimator = 1000
max_depth = 10
#num_split = 5
num_split = 0

## Quantile Regression Neural Network
num_hidden_layer = 64
lr = 0.0003
dropout = 0.2
activation = 'relu'

epochs = 200
validation = 0.2

## Kernel Quantile Regression
regular = 1
sigma_rbf = 0.1

## Gradient methods
#smooth=0.01←sugoiyo!
smooth = 0.01
#カーネルの係数を更新するstep_size，恐らく0.001で１番うまくいくと考えられる，0.005では誤差が増大することを確認
step_size = 0.0010000817
#step_size = 0.1
#カバレッジレートを更新するstep_size，参考文献通りに0.005にした場合は外れ値の影響を受けやすいことがわかっている
#0.001の場合はカバレッジレートが低くなったため，トレードオフの関係にあることがわかる
step_ACI = 0.0050000008173

#step_ACI = 0.10000525
rho = 0.99
#コヒーレント
coherence = 0.9999999
#coherence = 1.0
num_rff = 50 # no meaning
### regular_pdm -> the larger it is, the more robust.
regular_pdm = np.array([0.0])

## Pinball Loss : Moreau Envelope
#gammaは従来手法ではgamma = 0.1で1番良く推定出来るため，gamma = 0.1でいいと思われる
#gamma = np.array([0.0000001])
gamma = 10.0 ** (np.arange(1) - 1)
gamma_default = 0.01

dict_band_single = np.array([0.1])
#トイデータの場合
#dict_band_multi = np.array([0.05, 0.1, 0.2, 0.5, 1.0, 0.01])
#dict_band_multi = np.array([0.1, 0.5, 0.01])
dict_band_multi = np.array([0.5, 1.0, 2.0, 5.0])


#dict_band_multi = np.array([0.05, 0.1, 0.5, 1.0, 0.01, 10.0, 100.0, 1000.0, 500.0])
#dict_band_multi = np.array([0.05, 0.1, 1.0, 0.01, 10.0, 100.0, 1000.0, 500.0, 10000.0])

#選挙率の場合
#dict_band_multi = np.array([0.1, 1.0, 0.01, 1000.0, 10000.0, 100000.0])

#住宅の場合
#dict_band_multi = np.array([0.05, 0.1, 0.5, 1.0, 10.0, 100.0, 1000.0])
#dict_band_multi = np.array([0.1, 0.25, 0.5, 1.0, 5.0, 10.0, 100, 500, 1000.0])

alpha_range_min = 0.05
alpha_base = (np.arange(int(1 / alpha_range_min) - 1) + 1) * alpha_range_min / 2
alpha_all = np.round(np.vstack((alpha_base, 1 - alpha_base)).T, 4)

range_alpha = np.round(alpha_all[:, 1] - alpha_all[:, 0], 3)

#alpha = np.array([[0.05, 0.95]])
alpha = np.array([[0.05, 0.95]])
alpha_ACI = np.array([0.05, 0.95])
alpha_range = 0.9

# methods
# 'NN', 'QRF', 'single_kernel', 'single_rff', 'multi_kernel', 'multi_rff'
#method_all = ('single_kernel', 'multi_kernel',)
method_all = ('multi_kernel',)
method = 'multi_kernel'
methods = ('single_kernel', 'multi_kernel')

var_type = 'type3'

# Loss function
# 本実験ではpinball_moreauしか使いません
loss_all = ('pinball_moreau')
loss = 'pinball_moreau'
losses = ('pinball_moreau',)

incident = np.array([2, 6000, 500, 2000, 0.3])