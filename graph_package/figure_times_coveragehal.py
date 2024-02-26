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
from integrate import get_path_CQR


def time_coveragehal(data_path, loss_list, method='single_kernel', alpha=config.alpha_range):
    gamma = float(config.gamma)

    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(1, 1, 1)
    font_paths = [f.fname for f in font_manager.fontManager.ttflist]
    start = int(config.Iter*4/5) + 1
    stop = config.Iter + 1
    time = np.arange(start, stop).reshape(-1)
    alpha_all = np.full(int(config.Iter*1/5), alpha).reshape(-1)
    
    plt.tick_params(labelsize=grp.ticks)
    plt.rcParams['font.family'] = 'TimesNewRoman'    
    plt.rcParams['font.weight'] = 'normal'
    plt.rcParams['text.usetex'] = True

    import matplotlib.font_manager

    list_flatten = loss_list.flatten()
    
    # pinball loss
    data_path_alpha = data_path + '/alpha=' + str(alpha)
    
    for _, item in enumerate(list_flatten):
        if item == 'pinball':
            print('このメッセージは出ないはずだよ')
        else:
            # data load
            data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss=item, gamma=gamma)
            data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
            #if gamma == 1.0:
                #print('over')
            #else:
            print(data_path_detail)
            method_result = np.load(data_path_detail)
            coverage = (method_result['coverage_all'].reshape(-1) - alpha_all)
            ave_cov = method_result['covX'] - alpha
        
            ax1.hlines(ave_cov, 4001.0, 5000.0, linewidth=4, color='orange', linestyle='dashed')
            ax1.plot(time, coverage, linestyle='-' , label='OQKR', color='orange', linewidth=grp.linewidth)
            #ここから追加パッチ
#マルチカーネル
        method='multi_kernel'
        data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss=item, gamma=gamma)
        data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
        print(data_path_detail)
        #if gamma == 1.0:
            #print('over')
        #else:
        
        method_result = np.load(data_path_detail)
        coverage = (method_result['coverage_all'].reshape(-1) - alpha_all)
        method='single_kernel'
        ave_cov = method_result['covX'] - alpha
        
        ax1.hlines(ave_cov, 4001.0, 5000.0, linewidth=4, color='yellow',linestyle='dashed')
        ax1.plot(time, coverage , linestyle='-' , label='OQMKR', color='yellow', linewidth=grp.linewidth)
        
# comparative ACI 
        data_path_detail = 'result/text/dim=1/exp_wave/sparse/=0.03/Iter=5000/alpha=0.95/hal/online/pinball_moreau/step=0.003/ACI.npz'

        print(data_path_detail)
        method_result = np.load(data_path_detail)
        coverage = (method_result['coverage_all'].reshape(-1) - alpha_all)
        ave_cov = method_result['coverage'] - alpha
        
        ax1.hlines(ave_cov, 4001.0, 5000.0, linewidth=4, color='green',linestyle='dashed')
        ax1.plot(time, coverage , linestyle='-' , label='ACI+QR', color='green', linewidth=grp.linewidth)
        #oposed ACI+OQKR(Proposed)               
        # data load
        data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma) + '/step=0.003/CQRFN/single_kernel.npz'
        #'data_path_detail, _ = get_path_CQR(data_path=data_path_alpha, method=method, loss=item, gamma=gamma)'
        
        print(data_path_detail)
        method_result = np.load(data_path_detail)
        coverage = (method_result['coverage_all'] - alpha).reshape(-1)
        ave_cov = method_result['coverage'] - alpha
        
        ax1.hlines(ave_cov, 4001.0, 5000.0, linewidth=4, color='red',linestyle='dashed')
        ax1.plot(time, coverage , linestyle='-' , label='ACI+OQKR(Proposed)', color='red', linewidth=grp.linewidth)
        
    # proposed ACI+OQMKR(Proposed)               
            # data load
        data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma) + '/step=0.003/CQRFN/multi_kernel.npz'
        #'data_path_detail, _ = get_path_CQR(data_path=data_path_alpha, method=method, loss=item, gamma=gamma)'
        
        print(data_path_detail)
        method_result = np.load(data_path_detail)
        coverage = (method_result['coverage_all'] - alpha).reshape(-1)
        ave_cov = method_result['coverage'] - alpha
        
        ax1.hlines(ave_cov, 4001.0, 5000.0, linewidth=4, color='blue',linestyle='dashed')
        ax1.plot(time, coverage , linestyle='-' , label='ACI+OQMKR(Proposed)', color='blue', linewidth=grp.linewidth)
        
    #ここまで追加パッチ

    #ax1.set_title('Range of r = ' + str(alpha) + ' and coverage by \u03b3', fontsize=grp.font_size)
    #ax1.set_ylabel('Actual coverage rate', fontsize=grp.font_size)
    ax1.set_ylabel('Coverage rate error', fontsize=grp.font_size)
    ax1.set_xlabel('$time$', fontsize=grp.font_size)
    ##ax1.set_xscale('log')
    
    #ax1.set_xlim(0.1, 1000)
    ax1.set_xlim(4001, 5000)
    
    #ax1.set_ylim(0, 1)
    #ax1.set_xticks(gamma_base)
    ax1.grid()
    ax1.legend(fontsize=grp.font_sizel)
    #ax1.hlines(0.95, 0, 10000, linewidth=4, color='black',linestyle='dashed')
    ax1.hlines(0, 4001.0, 5000.0, linewidth=4, color='black',linestyle='dashed')

    save_path = data_path.replace('text', 'graph')
    mkdir(save_path, exist_ok=True)
    save_name = save_path + '/coverage_timehal.pdf'
    plt.savefig(save_name, bbox_inches='tight')
    plt.clf()
    plt.close()
    image_name = save_name.replace('pdf', 'png')
    cv(save_name, image_name)

def time_coveragehal2(data_path, loss_list, method='single_kernel', alpha=config.alpha_range):
    gamma = float(config.gamma)

    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(1, 1, 1)
    font_paths = [f.fname for f in font_manager.fontManager.ttflist]
    start = int(config.Iter*4/5) + 1
    stop = config.Iter + 1
    time = np.arange(start, stop).reshape(-1)
    alpha_all = np.full(int(config.Iter*1/5), alpha).reshape(-1)
    
    #ここからは他のパッケージで使う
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
    
    for _, item in enumerate(list_flatten):
        if item == 'pinball':
            print('このメッセージは出ないはずだよ')
        else:
            # data load
            data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss=item, gamma=gamma)
            data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
            #if gamma == 1.0:
                #print('over')
            #else:
            print(data_path_detail)
            method_result = np.load(data_path_detail)
            coverage = (method_result['coverage_all'].reshape(-1) - alpha_all)
            ave_cov = method_result['covX'] - alpha

            for i in range(0, time_range):
                cov_Z = coverage[i:i+time_count]
                cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))
        
            ax1.hlines(ave_cov, 4101.0, 5000.0, linewidth=4, color='orange', linestyle='dashed')
            ax1.plot(times, cov_cal, linestyle='-' , label='OQKR', color='orange', linewidth=grp.linewidth)
            #ここから追加パッチ
#マルチカーネル
        method='multi_kernel'
        data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss=item, gamma=gamma)
        data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
        print(data_path_detail)
        #if gamma == 1.0:
            #print('over')
        #else:
        
        method_result = np.load(data_path_detail)
        coverage = (method_result['coverage_all'].reshape(-1) - alpha_all)
        method='single_kernel'
        ave_cov = method_result['covX'] - alpha

        for i in range(0, time_range):
            cov_Z = coverage[i:i+time_count]
            cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))

        ax1.hlines(ave_cov, 4101.0, 5000.0, linewidth=4, color='yellow',linestyle='dashed')
        ax1.plot(times, cov_cal , linestyle='-' , label='OQMKR', color='yellow', linewidth=grp.linewidth)
        
# comparative ACI 
        data_path_detail = 'result/text/dim=1/exp_wave/sparse/=0.03/Iter=5000/alpha=0.95/hal/online/pinball_moreau/step=0.003/ACI.npz'

        print(data_path_detail)
        method_result = np.load(data_path_detail)
        coverage = (method_result['coverage_all'].reshape(-1) - alpha_all)
        ave_cov = method_result['coverage'] - alpha

        for i in range(0, time_range):
            cov_Z = coverage[i:i+time_count]
            cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))

        ax1.hlines(ave_cov, 4101.0, 5000.0, linewidth=4, color='green',linestyle='dashed')
        ax1.plot(times, cov_cal, linestyle='-' , label='ACI+QR', color='green', linewidth=grp.linewidth)
        #oposed ACI+OQKR(Proposed)               
        # data load
        data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma) + '/step=0.003/CQRFN/single_kernel.npz'
        #'data_path_detail, _ = get_path_CQR(data_path=data_path_alpha, method=method, loss=item, gamma=gamma)'
        
        print(data_path_detail)
        method_result = np.load(data_path_detail)
        coverage = (method_result['coverage_all'] - alpha).reshape(-1)
        ave_cov = method_result['coverage'] - alpha
        
        for i in range(0, time_range):
            cov_Z = coverage[i:i+time_count]
            cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))

        ax1.hlines(ave_cov, 4101.0, 5000.0, linewidth=4, color='red',linestyle='dashed')
        ax1.plot(times, cov_cal , linestyle='-' , label='ACI+OQKR(Proposed)', color='red', linewidth=grp.linewidth)
        
    # proposed ACI+OQMKR(Proposed)               
            # data load
        data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma) + '/step=0.003/CQRFN/multi_kernel.npz'
        #'data_path_detail, _ = get_path_CQR(data_path=data_path_alpha, method=method, loss=item, gamma=gamma)'
        
        print(data_path_detail)
        method_result = np.load(data_path_detail)
        coverage = (method_result['coverage_all'] - alpha).reshape(-1)
        ave_cov = method_result['coverage'] - alpha
        
        for i in range(0, time_range):
            cov_Z = coverage[i:i+time_count]
            cov_cal[i] = np.sum(cov_Z)/int(len(cov_Z))

        ax1.hlines(ave_cov, 4101.0, 5000.0, linewidth=4, color='blue',linestyle='dashed')
        ax1.plot(times, cov_cal , linestyle='-' , label='ACI+OQMKR(Proposed)', color='blue', linewidth=grp.linewidth)
        
    #ここまで追加パッチ

    #ax1.set_title('Range of r = ' + str(alpha) + ' and coverage by \u03b3', fontsize=grp.font_size)
    #ax1.set_ylabel('Actual coverage rate', fontsize=grp.font_size)
    ax1.set_ylabel('Coverage rate error', fontsize=grp.font_size)
    ax1.set_xlabel('t', fontsize=grp.font_size)
    ##ax1.set_xscale('log')
    
    #ax1.set_xlim(0.1, 1000)
    ax1.set_xlim(4101, 5000)
    
    #ax1.set_ylim(0, 1)
    #ax1.set_xticks(gamma_base)
    ax1.grid()
    ax1.legend(fontsize=grp.font_sizel)
    #ax1.hlines(0.95, 0, 10000, linewidth=4, color='black',linestyle='dashed')
    ax1.hlines(0, 4101.0, 5000.0, linewidth=4, color='black',linestyle='dashed')

    save_path = data_path.replace('text', 'graph')
    mkdir(save_path, exist_ok=True)
    save_name = save_path + '/coverage_time2hal.pdf'
    plt.savefig(save_name, bbox_inches='tight')
    plt.clf()
    plt.close()
    image_name = save_name.replace('pdf', 'png')
    cv(save_name, image_name)

    
def time_errorhal(data_path, loss_list, method='single_kernel', alpha=config.alpha_range):
    gamma = float(config.gamma)
    print(gamma)
    
    list_flatten = loss_list.flatten()
    
    # tem = int(np.amin(result_coverage_db))
    for i in range(1, 3):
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
    
        result_coverage = np.zeros(length)
        # pinball loss
        data_path_alpha = data_path + '/alpha=' + str(alpha)
        for _, item in enumerate(list_flatten):
            if item == 'pinball':
                data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss='pinball', gamma=0)
                data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
                method_result = np.load(data_path_detail)    
                coverage = method_result['coverage_db'][i:-1000]
                
                ax1.plot(time, coverage, linestyle='-' , label=eval('grp.' + 'pinball')['loss_name'], color=eval('grp.' + 'pinball')['color'], linewidth=grp.linewidth)

            else:
                # data load
                data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss=item, gamma=gamma)
                data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
                #if gamma == 1.0:
                    #print('over')
                #else:
                method_result = np.load(data_path_detail)
                
                coverage = method_result['coverage_db'][i,-1000:]
                
                ax1.plot(time, coverage, linestyle='-' , label='OQKR', color='orange', linewidth=grp.linewidth)
#ここから追加パッチ
# proposed ACI+OQMKR(Proposed)
            # data load
            method = 'multi_kernel'
            data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss=item, gamma=gamma)
            data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
            print(data_path_detail)
            #if gamma == 1.0:
                #print('over')
            #else:
            method_result = np.load(data_path_detail)
            coverage = method_result['coverage_db'][i,-1000:]
            
            ax1.plot(time, coverage, linestyle='-' , label='OQMKR', color='yellow', linewidth=grp.linewidth)
            method = 'single_kernel'
            

# comparative ACI
            # data load
            data_path_detail = 'result/text/dim=1/exp_wave/sparse/=0.03/Iter=5000/alpha=0.95/hal//online/pinball_moreau/step=0.003/ACI.npz'
            
            method_result = np.load(data_path_detail)
            coverage = method_result['coverage_db'][i,-1000:]
                
            ax1.plot(time, coverage, linestyle='-' , label='ACI+QR', color='green', linewidth=grp.linewidth)
        #ここまで追加パッチ
# proposed ACI+OQKR(Proposed)
                # data load
            data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma) + '/step=0.003/CQRFN/single_kernel.npz'
                
            method_result = np.load(data_path_detail)
            coverage = method_result['coverage_db'][i,-1000:]
                
            ax1.plot(time, coverage, linestyle='-' , label='ACI+OQKR(Proposed)', color='red', linewidth=grp.linewidth)
# proposed ACI+OQKR(Proposed)
            # data load
            data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma) + '/step=0.003/CQRFN/multi_kernel.npz'
            
            method_result = np.load(data_path_detail)
            coverage = method_result['coverage_db'][i,-1000:]
                
            ax1.plot(time, coverage, linestyle='-' , label='ACI+OQMKR(Proposed)', color='blue', linewidth=grp.linewidth)

        ax1.set_title('Error between ground truth and estimate result', fontsize=grp.font_size)
        ax1.set_ylabel('Error [dB]', fontsize=grp.font_size)
        ax1.set_xlabel('t', fontsize=grp.font_size)
        #ax1.set_xscale('log')
        #ax1.set_xticks(gamma_base)
        ax1.grid()
        ax1.legend(fontsize=grp.font_sizel)
        
        save_path = data_path.replace('text', 'graph')
        mkdir(save_path, exist_ok=True)
        save_name = save_path + '/hal' + grp.title_coverage_db_gamma[i]
        save_name = save_name.replace('gamma', 'times2')

        plt.savefig(save_name, bbox_inches='tight')
        plt.clf()
        plt.close()
        
        
        image_name = save_name.replace('pdf', 'png')
        cv(save_name, image_name)

def time_rangehal(data_path, loss_list, method='single_kernel', alpha=config.alpha_range):
    gamma = float(config.gamma)
    print(gamma)
    
    list_flatten = loss_list.flatten()
    
    # tem = int(np.amin(result_coverage_db))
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

    result_coverage = np.zeros(length)
    # pinball loss
    data_path_alpha = data_path + '/alpha=' + str(alpha)
    for _, item in enumerate(list_flatten):
        if item == 'pinball':
            data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss='pinball', gamma=0)
            data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
            method_result = np.load(data_path_detail)    
            coverage = method_result['coverage_db'][0:-1000]
            
            ax1.plot(time, coverage, linestyle='-' , label=eval('grp.' + 'pinball')['loss_name'], color=eval('grp.' + 'pinball')['color'], linewidth=grp.linewidth)

        else:
            # data load
            
            data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss=item, gamma=gamma)
            data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
            
            method_result = np.load(data_path_detail)
            
            coverage = method_result['range_ave'][-1000:]
            
            ax1.plot(time, coverage, linestyle='-' , label='OQKR', color='orange', linewidth=grp.linewidth)
#ここから追加パッチ
# proposed ACI+OQMKR(Proposed)
        # data load
        method = 'multi_kernel'
        data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss=item, gamma=gamma)
        data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
        print(data_path_detail)
        method_result = np.load(data_path_detail)
        coverage = method_result['range_ave'][-1000:]
        
        ax1.plot(time, coverage, linestyle='-' , label='OQMKR', color='yellow', linewidth=grp.linewidth)
        method = 'single_kernel'
        

# comparative ACI
        # data load
        data_path_detail = 'result/text/dim=1/exp_wave/sparse/=0.03/Iter=5000/alpha=0.95/hal//online/pinball_moreau/step=0.003/ACI.npz'
        
        method_result = np.load(data_path_detail)
        coverage = method_result['range_ave'][-1000:]
            
        ax1.plot(time, coverage, linestyle='-' , label='ACI+QR', color='green', linewidth=grp.linewidth)
    #ここまで追加パッチ
# proposed ACI+OQKR(Proposed)
            # data load
        data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma) + '/step=0.003/CQRFN/single_kernel.npz'
            
        method_result = np.load(data_path_detail)
        coverage = method_result['range_ave'][-1000:]
            
        ax1.plot(time, coverage, linestyle='-' , label='ACI+OQKR(Proposed)', color='red', linewidth=grp.linewidth)
# proposed ACI+OQKR(Proposed)
        # data load
        data_path_detail = 'result/text/dim=1/exp_wave/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma) + '/step=0.003/CQRFN/multi_kernel.npz'
        
        method_result = np.load(data_path_detail)
        coverage = method_result['range_ave'][-1000:]
            
        ax1.plot(time, coverage, linestyle='-' , label='ACI+OQMKR(Proposed)', color='blue', linewidth=grp.linewidth)

        ax1.set_title('Range', fontsize=grp.font_size)
        ax1.set_ylabel('Range', fontsize=grp.font_size)
        ax1.set_xlabel('t', fontsize=grp.font_size)
        ##ax1.set_xscale('log')
        #ax1.set_xticks(gamma_base)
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