import numpy as np
import matplotlib.pyplot as plt
from os import makedirs as mkdir
from graph_package.tool_box.pdf2png import convert as cv
import sys
import matplotlib.font_manager as font_manager
sys.path.append('../')
from configuration import graph_config as grp
from configuration import config
from integrate import get_path

def time_coveragehal(data_path, loss_list, method='single_kernel', alpha=config.alpha_range):
    gamma = float(config.gamma)

    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(1, 1, 1)
    font_paths = [f.fname for f in font_manager.fontManager.ttflist]
    start = int(config.Iter*4/5) + 1
    stop = config.Iter + 1
    time = np.arange(start, stop).reshape(-1)
    alpha_all = np.full(int(config.Iter*1/5), alpha).reshape(-1)
    
    #time_count→ローカルカバレッジのs(論文参照)に相当
    time_count = 100
    time_range = stop - start - time_count
    times = np.arange(start + time_count, stop).reshape(-1)
    cov_cal = np.zeros((time_range)).reshape(-1)

    plt.tick_params(labelsize=grp.ticks)
    plt.rcParams['font.family'] = 'TimesNewRoman'    
    plt.rcParams['font.weight'] = 'normal'
    plt.rcParams['text.usetex'] = True

    import matplotlib.font_manager

    list_flatten = loss_list.flatten()
    
    # pinball loss
    data_path_alpha = data_path + '/alpha=' + str(alpha)
    
    x=10
    if x>0:
        data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=5000/alpha=0.95/hal/online/pinball_moreau/γ=0.1/step=0.003/CQR/multi_kernel.npz'
        
        print(data_path_detail)
        method_result = np.load(data_path_detail)
        coverage = (method_result['coverage_all'] - alpha).reshape(-1)
        ave_cov = method_result['coverage'] - alpha
        
        for i in range(0, time_range):
            cov_Z = coverage[i:i+time_count]
            cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))

        ax1.hlines(ave_cov, 4101.0, 5000.0, linewidth=4, color='red',linestyle='dashed')
        ax1.plot(times, cov_cal , linestyle='-' , label='Normal', color='red', linewidth=grp.linewidth)
    

        data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=5000/alpha=0.95/hal/online/pinball_moreau/γ=0.1/step=0.003/CQRNWD/multi_kernel.npz'
        
        print(data_path_detail)
        method_result = np.load(data_path_detail)
        coverage = (method_result['coverage_all'] - alpha).reshape(-1)
        ave_cov = method_result['coverage'] - alpha
        
        for i in range(0, time_range):
            cov_Z = coverage[i:i+time_count]
            cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))

        ax1.hlines(ave_cov, 4101.0, 5000.0, linewidth=4, color='orange',linestyle='dashed')
        ax1.plot(times, cov_cal , linestyle='-' , label='Dictonary', color='orange', linewidth=grp.linewidth)
    # proposed ACI+OQKR(Proposed)
        #data_path_detail = 'result/text/dim=1' + '/' + str(config.noise_type) + '/' + str(config.outlier_type) + '/outlier_rate=' + str(config.outlier_rate) + '/Iter=' + str(config.Iter) + '/alpha=' + str(config.alpha_range) + '/hal/online/pinball_moreau' + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/CQR/single_kernel.npz'
        data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=5000/alpha=0.95/hal/online/pinball_moreau/γ=0.1/step=0.003/CQRW/multi_kernel.npz'
        
        print(data_path_detail)
        method_result = np.load(data_path_detail)
        coverage = (method_result['coverage_all'] - alpha).reshape(-1)
        ave_cov = method_result['coverage'] - alpha
        
        for i in range(0, time_range):
            cov_Z = coverage[i:i+time_count]
            cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))

        ax1.hlines(ave_cov, 4101.0, 5000.0, linewidth=4, color='yellow',linestyle='dashed')
        ax1.plot(times, cov_cal , linestyle='-' , label='Weighted', color='yellow', linewidth=grp.linewidth)
        
    # proposed ACI+OQMKR(Proposed)               
#        data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=5000/alpha=0.95/hal/online/pinball_moreau/γ=0.1/step=0.003/0.9975/CQRD/multi_kernel.npz'
        
        print(data_path_detail)
        method_result = np.load(data_path_detail)
        coverage = (method_result['coverage_all'] - alpha).reshape(-1)
        ave_cov = method_result['coverage'] - alpha
        
        for i in range(0, time_range):
            cov_Z = coverage[i:i+time_count]
            cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))

 #       ax1.hlines(ave_cov, 4101.0, 5000.0, linewidth=4, color='green',linestyle='dashed')
  #      ax1.plot(times, cov_cal , linestyle='-' , label='Weighted+Dictionary(Proposed)', color='green', linewidth=grp.linewidth)

        data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=5000/alpha=0.95/hal/online/pinball_moreau/γ=0.1/step=0.003/gt/multi_kernel.npz'
        
        print(data_path_detail)
        method_result = np.load(data_path_detail)
        coverage = (method_result['coverage_all'] - alpha).reshape(-1)
        ave_cov = method_result['coverage'] - alpha
        
        for i in range(0, time_range):
            cov_Z = coverage[i:i+time_count]
            cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))
        
        orga = np.sum(cov_cal)/int(len(cov_cal))
        print(orga)

        ax1.hlines(ave_cov, 4101.0, 5000.0, linewidth=4, color='blue',linestyle='dashed')
        ax1.plot(times, cov_cal , linestyle='-' , label='DtACI', color='blue', linewidth=grp.linewidth)

    ax1.set_ylabel('Coverage rate error', fontsize=grp.font_size)
    ax1.set_xlabel('t', fontsize=grp.font_size)
    ax1.set_xlim(4101, 5000)
    
    ax1.grid()
    ax1.legend(fontsize=grp.font_sizel)
    ax1.hlines(0, 4101.0, 5000.0, linewidth=4, color='black',linestyle='dashed')

    save_path = data_path.replace('text', 'graph')
    mkdir(save_path, exist_ok=True)
    save_name = save_path + '/coverage_time2hal.pdf'
    plt.savefig(save_name, bbox_inches='tight')
    plt.clf()
    plt.close()
    image_name = save_name.replace('pdf', 'png')
    cv(save_name, image_name)
    
def time_rangehal(data_path, loss_list, method='single_kernel', alpha=config.alpha_range):
    gamma = float(config.gamma)
    
    list_flatten = loss_list.flatten()
    
    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(1, 1, 1)   

    start = int(config.Iter*4/5) + 1
    stop = config.Iter + 1
    time = np.arange(start, stop).reshape(-1)
    length = int(stop - start)

    plt.tick_params(labelsize=grp.ticks)
    plt.rcParams['font.family'] = 'TimesNewRoman'
    plt.rcParams['font.weight'] = 'normal'    
    plt.rcParams['text.usetex'] = True

    data_path_alpha = data_path + '/alpha=' + str(alpha)

    x=10
    if x>0:
# proposed ACI+OQKR(Proposed)
        #data_path_detail = 'result/text/dim=1' + '/' + str(config.noise_type) + '/' + str(config.outlier_type) + '/outlier_rate=' + str(config.outlier_rate) + '/Iter=' + str(config.Iter) + '/alpha=' + str(config.alpha_range) + '/hal/online/pinball_moreau' + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/CQR/single_kernel.npz'
        data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=5000/alpha=0.95/hal/online/pinball_moreau/γ=0.1/step=0.003/CQR/multi_kernel.npz'
            
        method_result = np.load(data_path_detail)
        coverage = method_result['range_ave'][-1000:]
            
        ax1.plot(time, coverage, linestyle='-' , label='Normal', color='red', linewidth=grp.linewidth)
# proposed ACI+OQKR(Proposed)
        data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=5000/alpha=0.95/hal/online/pinball_moreau/γ=0.1/step=0.003/CQRNWD/multi_kernel.npz'
        
        method_result = np.load(data_path_detail)
        coverage = method_result['range_ave'][-1000:]
            
        ax1.plot(time, coverage, linestyle='-' , label='Dictionary', color='orange', linewidth=grp.linewidth)

# proposed ACI+OQKR(Proposed)        
        data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=5000/alpha=0.95/hal/online/pinball_moreau/γ=0.1/step=0.003/CQRW/multi_kernel.npz'
        
        method_result = np.load(data_path_detail)
        coverage = method_result['range_ave'][-1000:]
            
        ax1.plot(time, coverage, linestyle='-' , label='Weighted', color='yellow', linewidth=grp.linewidth)

#        data_path_detail = '/home/thinw/SourceCode/result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=5000/alpha=0.95/hal/online/pinball_moreau/γ=0.1/step=0.003/0.9975/CQRD/multi_kernel.npz'
        
        method_result = np.load(data_path_detail)
        coverage = method_result['range_ave'][-1000:]
            
 #       ax1.plot(time, coverage, linestyle='-' , label='Weighted+Dictionary', color='green', linewidth=grp.linewidth)

        data_path_detail = '/home/thinw/SourceCode/result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=5000/alpha=0.95/hal/online/pinball_moreau/γ=0.1/step=0.003/gt/multi_kernel.npz'
        
        method_result = np.load(data_path_detail)
        coverage = method_result['range_ave'][-1000:]
            
        ax1.plot(time, coverage, linestyle='-' , label='DtACI', color='blue', linewidth=grp.linewidth)

        ax1.set_title('Range', fontsize=grp.font_size)
        ax1.set_ylabel('Range', fontsize=grp.font_size)
        ax1.set_xlabel('t', fontsize=grp.font_size)
        ax1.set_xlim(4001, 5000)
        ax1.grid()
        ax1.legend(fontsize=grp.font_sizel)
        
        save_path = data_path.replace('text', 'graph')
        mkdir(save_path, exist_ok=True)
        save_name = save_path + '/hal' + grp.title_coverage_db_gamma[0]
        save_name = save_name.replace('gamma', 'time')

        plt.savefig(save_name, bbox_inches='tight')
        plt.clf()
        plt.close()
        
        image_name = save_name.replace('pdf', 'png')
        cv(save_name, image_name)