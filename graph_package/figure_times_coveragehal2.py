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

def time_coveragehal2(data_path, loss_list, method='single_kernel', alpha=config.alpha_range):
    gamma = float(config.gamma)
    print(alpha)

    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(1, 1, 1)
    font_paths = [f.fname for f in font_manager.fontManager.ttflist]
    start = 501
    stop = 3111
    time = np.arange(start, stop).reshape(-1)
    alpha_all = np.full(int(config.Iter*1/5), alpha).reshape(-1)
    
    #time_count→ローカルカバレッジのs(論文参照)に相当
    time_count = 300
    time_range = stop - start - time_count
    times = np.arange(start + 300, stop).reshape(-1)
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
        data_path_detail = 'result/text/dim=1/hal/online/pinball_moreau/γ=0.1/CQR/single_kernel.npz'
        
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

        avecov = np.sum(cov_cal)/int(len(cov_cal))

        ax1.hlines(avecov, 801.0, 3111.0, linewidth=4, color='blue',linestyle='dashed')
        ax1.plot(times, cov_cal , linestyle='-' , label='CQR', color='blue', linewidth=grp.linewidth)

#kokokara
        data_path_detail = 'result/text/dim=1/0.9/online/ACI.npz'
        
        print(data_path_detail)
        method_result = np.load(data_path_detail)
        #coverage = (method_result['coverage_all'] - alpha).reshape(-1)
        coverage = (1.0 - method_result['coverage_all']).reshape(-1)
        print(len(coverage))
        #ave_cov = method_result['coverage'] - alpha
        ave_cov = method_result['coverage'] - 0.05
        
        for i in range(0, time_range):
            x = i
            cov_Z = coverage[x:x+time_count]
            cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))

        print(x)

        avecov = np.sum(cov_cal)/int(len(cov_cal))

        ax1.hlines(avecov, 801.0, 3111.0, linewidth=4, color='red',linestyle='dashed')
        ax1.plot(times, cov_cal , linestyle='-' , label='ACI', color='red', linewidth=grp.linewidth)
        
    ax1.grid()
    ax1.legend(fontsize=grp.font_sizel)
    ax1.hlines(0.9, 801.0, 3111.0, linewidth=4, color='black',linestyle='dashed')

    save_path = data_path.replace('text', 'graph')
    mkdir(save_path, exist_ok=True)
    save_name = save_path + '/coverage_time2hal.pdf'
    plt.savefig(save_name, bbox_inches='tight')
    plt.clf()
    plt.close()
    image_name = save_name.replace('pdf', 'png')
    cv(save_name, image_name)
    

def time_rangehal2(data_path, loss_list, method='single_kernel', alpha=config.alpha_range):
    gamma = float(config.gamma)
    
    list_flatten = loss_list.flatten()
    
    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(1, 1, 1)   

    start = 501
    stop = 3100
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
    
        data_path_detail = 'result/text/dim=1/0.9/online/ACI.npz'
        
        method_result = np.load(data_path_detail)
        coverage = method_result['rangeA']
        print(len(coverage))
            
        ax1.plot(time, coverage, linestyle='-' , label='CQR', color='blue', linewidth=grp.linewidth)

        data_path_detail = 'result/text/dim=1/hal/online/pinball_moreau/γ=0.1/CQR/single_kernel.npz'
        
        method_result = np.load(data_path_detail)
        coverage = method_result['range']
            
        ax1.plot(time, coverage, linestyle='-' , label='ACI', color='red', linewidth=grp.linewidth)

        ax1.set_title('Range', fontsize=grp.font_size)
        ax1.set_ylabel('Range', fontsize=grp.font_size)
        ax1.set_xlabel('t', fontsize=grp.font_size)
        ax1.set_xlim(501, 3100)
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






def time_rangehal_q(data_path, loss_list, method='single_kernel', alpha=config.alpha_range):
    gamma = float(config.gamma)
    
    list_flatten = loss_list.flatten()
    
    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(1, 1, 1)   

    start = 501
    stop = 3100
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
    
        data_path_detail = 'result/text/dim=1/0.9/online/ACI.npz'
        
        method_result = np.load(data_path_detail)
        coverage = method_result['rangeA']
        print(len(coverage))
            
        ax1.plot(time, coverage, linestyle='-' , label='CQR', color='blue', linewidth=grp.linewidth)

        data_path_detail = 'result/text/dim=1/hal/online/pinball_moreau/γ=0.1/CQR/single_kernel.npz'
        
        method_result = np.load(data_path_detail)
        coverage = method_result['range']
            
        ax1.plot(time, coverage, linestyle='-' , label='ACI', color='red', linewidth=grp.linewidth)

        ax1.set_title('Range', fontsize=grp.font_size)
        ax1.set_ylabel('Range', fontsize=grp.font_size)
        ax1.set_xlabel('t', fontsize=grp.font_size)
        ax1.set_xlim(501, 3100)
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