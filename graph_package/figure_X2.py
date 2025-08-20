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

def time_coverageX2(data_path, loss_list, method='single_kernel', alpha=config.alpha_range):
    gamma = float(config.gamma)
    print(alpha)

    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(1, 1, 1)
    font_paths = [f.fname for f in font_manager.fontManager.ttflist]
    start = 501
    stop = 3099
    time = np.arange(start, stop).reshape(-1)
    alpha_all = np.full(int(config.Iter*1/5), alpha).reshape(-1)
    
    #time_count→ローカルカバレッジのs(論文参照)に相当
    time_count = 300
    time_range = stop - start - time_count
    times = np.arange(300, stop-start).reshape(-1)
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
        #data_path_detail = 'result/text/dim=3/exp_wave/sparse/outlier_rate=0.03/var_type=type2/Iter=3000/alpha=0.9/step=0.025/online/pinball_moreau/γ=0.1/multi_kernel.npz'
        data_path_detail = 'result/text/dim=1/hal/online/pinball_moreau/γ=0.1/step=0.1/CQR/multi_kernel.npz'

        print(data_path_detail)
        method_result = np.load(data_path_detail)
        #coverage = (method_result['coverage_all'] - alpha).reshape(-1)
        coverage = (method_result['coverage_all']).reshape(-1)
        print(len(coverage))
        #ave_cov = method_result['coverage'] - alpha
        #ave_cov = method_result['coverage'] - 0.05
        
        for i in range(0, time_range):
            x = i
            cov_Z = coverage[x:x+time_count]
            cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))

        print(x)

        cov_XX = np.zeros(1000)
        #cov_XX[0:1000] = cov_cal[1198:2198]
        #print(cov_cal[2198])
        avecov = np.sum(cov_cal)/int(len(cov_cal))
        
        print('ave')
        print(avecov)
        #ax1.hlines(avecov, 801.0, 3000.0, linewidth=4, color='blue',linestyle='dashed')
        ax1.hlines(avecov, 301.0, 2899.0, linewidth=4, color='red',linestyle='dashed')
        ax1.plot(times, cov_cal , linestyle='-' , label='step=0.1', color='red', linewidth=grp.linewidth)

        #data_path_detail = 'result/text/dim=3/exp_wave/sparse/outlier_rate=0.03/var_type=type2/Iter=3000/alpha=0.9/step=0.025/online/pinball_moreau/γ=0.1/multi_kernel.npz'
        data_path_detail = 'result/text/dim=1/hal/online/pinball_moreau/γ=0.1/step=0.05/CQR/multi_kernel.npz'

        print(data_path_detail)
        method_result = np.load(data_path_detail)
        #coverage = (method_result['coverage_all'] - alpha).reshape(-1)
        coverage = (method_result['coverage_all']).reshape(-1)
        print(len(coverage))
        #ave_cov = method_result['coverage'] - alpha
        #ave_cov = method_result['coverage'] - 0.05
        
        for i in range(0, time_range):
            x = i
            cov_Z = coverage[x:x+time_count]
            cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))

        print(x)

        cov_XX = np.zeros(1000)
        #cov_XX[0:1000] = cov_cal[1198:2198]
        #print(cov_cal[2198])
        avecov = np.sum(cov_cal)/int(len(cov_cal))
        
        print('ave')
        print(avecov)
        #ax1.hlines(avecov, 801.0, 3000.0, linewidth=4, color='blue',linestyle='dashed')
        ax1.hlines(avecov, 301.0, 2899.0, linewidth=4, color='orange',linestyle='dashed')
        ax1.plot(times, cov_cal , linestyle='-' , label='step=0.05', color='orange', linewidth=grp.linewidth)

                #data_path_detail = 'result/text/dim=3/exp_wave/sparse/outlier_rate=0.03/var_type=type2/Iter=3000/alpha=0.9/step=0.025/online/pinball_moreau/γ=0.1/multi_kernel.npz'
        data_path_detail = 'result/text/dim=1/hal/online/pinball_moreau/γ=0.1/step=0.025/CQR/multi_kernel.npz'

        print(data_path_detail)
        method_result = np.load(data_path_detail)
        #coverage = (method_result['coverage_all'] - alpha).reshape(-1)
        coverage = (method_result['coverage_all']).reshape(-1)
        print(len(coverage))
        #ave_cov = method_result['coverage'] - alpha
        #ave_cov = method_result['coverage'] - 0.05
        
        for i in range(0, time_range):
            x = i
            cov_Z = coverage[x:x+time_count]
            cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))

        print(x)

        cov_XX = np.zeros(1000)
        #cov_XX[0:1000] = cov_cal[1198:2198]
        #print(cov_cal[2198])
        avecov = np.sum(cov_cal)/int(len(cov_cal))
        
        print('ave')
        print(avecov)
        #ax1.hlines(avecov, 801.0, 3000.0, linewidth=4, color='blue',linestyle='dashed')
        ax1.hlines(avecov, 301.0, 2899.0, linewidth=4, color='yellow',linestyle='dashed')
        ax1.plot(times, cov_cal , linestyle='-' , label='step=0.025', color='yellow', linewidth=grp.linewidth)

                #data_path_detail = 'result/text/dim=3/exp_wave/sparse/outlier_rate=0.03/var_type=type2/Iter=3000/alpha=0.9/step=0.025/online/pinball_moreau/γ=0.1/multi_kernel.npz'
        data_path_detail = 'result/text/dim=1/hal/online/pinball_moreau/γ=0.1/step=0.010000525/CQR/multi_kernel.npz'

        print(data_path_detail)
        method_result = np.load(data_path_detail)
        #coverage = (method_result['coverage_all'] - alpha).reshape(-1)
        coverage = (method_result['coverage_all']).reshape(-1)
        print(len(coverage))
        #ave_cov = method_result['coverage'] - alpha
        #ave_cov = method_result['coverage'] - 0.05
        
        for i in range(0, time_range):
            x = i
            cov_Z = coverage[x:x+time_count]
            cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))

        print(x)

        cov_XX = np.zeros(1000)
        #cov_XX[0:1000] = cov_cal[1198:2198]
        #print(cov_cal[2198])
        avecov = np.sum(cov_cal)/int(len(cov_cal))
        
        print('ave')
        print(avecov)
        #ax1.hlines(avecov, 801.0, 3000.0, linewidth=4, color='blue',linestyle='dashed')
        ax1.hlines(avecov, 301.0, 2899.0, linewidth=4, color='green',linestyle='dashed')
        ax1.plot(times, cov_cal , linestyle='-' , label='step=0.01', color='green', linewidth=grp.linewidth)

                #data_path_detail = 'result/text/dim=3/exp_wave/sparse/outlier_rate=0.03/var_type=type2/Iter=3000/alpha=0.9/step=0.025/online/pinball_moreau/γ=0.1/multi_kernel.npz'
        data_path_detail = 'result/text/dim=1/hal/online/pinball_moreau/γ=0.1/step=0.005/CQR/multi_kernel.npz'

        print(data_path_detail)
        method_result = np.load(data_path_detail)
        #coverage = (method_result['coverage_all'] - alpha).reshape(-1)
        coverage = (method_result['coverage_all']).reshape(-1)
        print(len(coverage))
        #ave_cov = method_result['coverage'] - alpha
        #ave_cov = method_result['coverage'] - 0.05
        
        for i in range(0, time_range):
            x = i
            cov_Z = coverage[x:x+time_count]
            cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))

        print(x)

        cov_XX = np.zeros(1000)
        #cov_XX[0:1000] = cov_cal[1198:2198]
        #print(cov_cal[2198])
        avecov = np.sum(cov_cal)/int(len(cov_cal))
        
        print('ave')
        print(avecov)
        #ax1.hlines(avecov, 801.0, 3000.0, linewidth=4, color='blue',linestyle='dashed')
        ax1.hlines(avecov, 301.0, 2899.0, linewidth=4, color='blue',linestyle='dashed')
        ax1.plot(times, cov_cal , linestyle='-' , label='step=0.005', color='blue', linewidth=grp.linewidth)
        
    ax1.grid()
    ax1.legend(fontsize=grp.font_sizel)
    #ax1.hlines(0.9, 801.0, 3000.0, linewidth=4, color='black',linestyle='dashed')
    ax1.hlines(0.9, 301.0, 2899.0, linewidth=4, color='black')
    ax1.set(xlim=(300, 2600))
    ax1.set_ylabel('local COV', fontsize=grp.font_size)
    ax1.set_xlabel('t', fontsize=grp.font_size)

    save_path = data_path.replace('text', 'graph')
    save_path2 = save_path  + '/var_type=' + str(config.var_type) 
    mkdir(save_path2, exist_ok=True)
    save_name = save_path2 + '/coverage_timeX.pdf'
    plt.savefig(save_name, bbox_inches='tight')
    plt.clf()
    plt.close()
    image_name = save_name.replace('pdf', 'png')
    print(image_name)
    cv(save_name, image_name)

def time_rangeX8(data_path, loss_list, method='single_kernel', alpha=config.alpha_range):
    gamma = float(config.gamma)
    
    list_flatten = loss_list.flatten()
    
    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(1, 1, 1)   

    start = 500
    stop = 3000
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
    
        data_path_detail = 'result/text/dim=3/exp_wave/sparse/outlier_rate=0.03/var_type=type3/Iter=3000/alpha=0.9/online/pinball_moreau/γ=0.1/step=0.025/base/range.npz'
        #data_path_detail = 'result/text/dim=3/exp_wave/sparse/outlier_rate=0.03/var_type=type2/Iter=3000/alpha=0.9/step=0.025/online/pinball_moreau/γ=0.1/multi_kernel.npz'
        
        method_result = np.load(data_path_detail)
        cov = method_result['error_CQR']
        coverage = amplitude_to_db(cov)
            
        ax1.plot(time, coverage, linestyle='-' , label='proposed', color='red', linewidth=grp.linewidth)

        cov = method_result['error_Ich']
        coverage = amplitude_to_db(cov)

        ax1.plot(time, coverage, linestyle='-' , label='OQMkR', color='blue', linewidth=grp.linewidth)
        
        cov = method_result['error_ACI']
        coverage = amplitude_to_db(cov)
        
        #koko
        print(len(coverage))
        ax1.plot(time, coverage, linestyle='-' , label='ACI', color='green', linewidth=grp.linewidth)

        ax1.set_title('Range', fontsize=grp.font_size)
        ax1.set_ylabel('Range', fontsize=grp.font_size)
        ax1.set_xlabel('t', fontsize=grp.font_size)
        ax1.set_xlim(501, 3000)
        ax1.grid()
        ax1.legend(fontsize=grp.font_sizel)
        
        save_path = data_path.replace('text', 'graph')
        save_path2 = save_path  + '/var_type=' + str(config.var_type)
        mkdir(save_path2, exist_ok=True)
        save_name = save_path2 + '/hal' + grp.title_coverage_db_gamma[0]
        save_name = save_name.replace('gamma', 'timeX')

        plt.savefig(save_name, bbox_inches='tight')
        plt.clf()
        plt.close()
        
        image_name = save_name.replace('pdf', 'png')
        cv(save_name, image_name)
        print(image_name)


def amplitude_to_db(array):
    return 10 * np.log10(array) 