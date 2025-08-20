import numpy as np
from graph_package.tool_box.pdf2png import convert as cv
import matplotlib.pyplot as plt
from os import makedirs as mkdir
from configuration import config
import sys
sys.path.append('../')
from integrate import get_path
from configuration import graph_config as grp

def fighal4(data_path, trial , list=np.array([['same_range'],['ground_truth']]),  loss=False, gamma=float(config.gamma)):
    data_path = 'exp_data/dim=1/exp_wave/sparse/outlier_rate=0.03/var_type=type3/Iter=3000/trial=4/data.npz'
    data_path_temp = 'exp_data/dim=1/exp_wave/sparse/outlier_rate=0.03/var_type=type3/Iter=3000/trial=4/outlier.npz'
    #data_path = 'exp_data/dim=1/exp_wave/sparse/outlier_rate=0.03/var_type=type3/Iter=3500/trial=48/data.npz'
    #data_path_temp = 'exp_data/dim=1/exp_wave/sparse/outlier_rate=0.03/var_type=type3/Iter=3500/trial=48/outlier.npz'
    print(data_path)
    data = np.load(data_path)
    data2 = np.load(data_path_temp)
    observation_test = data2['output_train']
    input_test = data['input_test'].reshape(-1)
    print(input_test)
    
    input_test = input_test
    input_test2 = input_test[2400:]
    input_test_ord = np.argsort(input_test)
    
    input_test = input_test[input_test_ord].reshape(-1)
    print(input_test)
    print(len(input_test))
    
    #observation_test = observation_test[input_test_ord].values.reshape(-1)
    observation_test2 = observation_test[2400:]
    observation_test = observation_test[input_test_ord].reshape(-1)
    
    fig_size = np.array([20, 8])
    
    fig = plt.figure(figsize=fig_size)

    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['text.usetex'] = True

    ax1 = fig.add_subplot(1, 2, 1)

    # get the path
    #ACIと比較する場合はこちらのパスを使用
    #data_path_detail = 'result/text/dim=1/0.9/trial=47/online/var_type=type3/step0.003/ACI.npz'
    #data_path_detail = 'result/text/dim=1/0.9/trial=0/online/var_type=type3/step0.003/ACI.npz'
    #OQMKRと比較する場合はこちらのパスを使用
    #data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/var_type=type3/Iter=3500/alpha=0.9/hal/trial=47/online/pinball_moreau/γ=0.1/step=0.003/CQR/multi_kernel.npz'
    data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/var_type=type3/Iter=3000/alpha=0.9/hal/trial=4/online/pinball_moreau/γ=0.1/Ichinose/multi_kernel.npz'
    

    # load the data
    method = np.load(data_path_detail)
    method_func = (method['func_est'])[:, input_test_ord]
    
    ax1.scatter(input_test2, observation_test2, s=grp.dot_size, label='observation', color='green')
    #ax1.fill_between(input_test, method_func[0].reshape(-1), method_func[1].reshape(-1), label='ACI+QR', facecolor='red', alpha=0.4)
    #ax1.fill_between(input_test, method_func[0].reshape(-1), method_func[1].reshape(-1), label='OQKR', facecolor='red', alpha=0.4)
    ax1.fill_between(input_test, method_func[0].reshape(-1), method_func[1].reshape(-1), label='OQMKR', facecolor='red', alpha=0.4)
    ax1.set_xlabel('$x$', fontsize=grp.font_size)
    ax1.set_ylabel('$y$', fontsize=grp.font_size)
    ax1.set_ylim(-5, 10)
    ax1.set_xlim(0, 1)
    
    ax1.legend(fontsize=32)
    plt.tick_params(labelsize=32)
    ax1.grid()
   #OCQKR
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['text.usetex'] = True

    ax2 = fig.add_subplot(1, 2, 2)
    # get the path
    #data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/var_type=type3/Iter=3500/alpha=0.9/hal/trial=48/online/pinball_moreau/γ=0.1/step=0.003/CQR/multi_kernel.npz'
    data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/var_type=type3/Iter=3000/alpha=0.9/hal/trial=4/online/pinball_moreau/γ=0.1/step=0.003/CQR/multi_kernel.npz'
    #ACI+OQMKRではこちらを使用
    #data_path_detail = 'result/text/dim=1' + '/' + str(config.noise_type) + '/' + str(config.outlier_type) + '/outlier_rate=' + str(config.outlier_rate) + '/Iter=' + str(config.Iter) + '/alpha=' + str(config.alpha_range) + '/hal/trial=' + str(trial + 1) + '/online/pinball_moreau' + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/CQR/multi_kernel.npz'
    # load the data
    method = np.load(data_path_detail)
    method_func = (method['func_est'])[:, input_test_ord]    
    ax2.scatter(input_test2, observation_test2, s=grp.dot_size, label='observation', color='green')
    ax2.fill_between(input_test, method_func[0].reshape(-1), method_func[1].reshape(-1), label='Proposed', facecolor='red', alpha=0.4)
    ax2.set_xlabel('$x$', fontsize=grp.font_size)
    ax2.set_ylabel('$y$', fontsize=grp.font_size)
    
    #調整しよう
    ax2.set_ylim(-5, 10)
    ax2.set_xlim(0, 1)
    
    ax2.legend(fontsize=32)
    plt.tick_params(labelsize=32)
    ax2.grid()
    save_path = 'result/graph/dim=1' + '/' + str(config.noise_type) + '/' + str(config.outlier_type) + '/outlier_rate=' + str(config.outlier_rate) + '/Iter=' + str(config.Iter) + '/alpha=' + str(config.alpha_range) + '/hal/trial=' + str(trial + 1) + '/online/pinball_moreau' + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/CQR'

    mkdir(save_path, exist_ok=True)
    save_name = save_path + '/figCQR.pdf'
    plt.savefig(save_name, bbox_inches='tight')

    plt.clf()
    plt.close()

    image_name = save_name.replace('pdf', 'png')
    print(image_name)
    cv(save_name, image_name)