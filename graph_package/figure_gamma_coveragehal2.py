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


def gamma_coveragehal2(data_path, loss_list, method='single_kernel', alpha=config.alpha_range):
    gamma = config.gamma

    # gamma_base = np.round((np.arange(11)) * 0.1, 2)
    gamma_base = gamma

    # tem = int(np.amin(result_coverage_db))
    
    #fig = plt.figure(figsize=(12, 8))

    #fig, ax1 = plt.subplots(figsize=(12, 8))
    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(1, 1, 1)
    font_paths = [f.fname for f in font_manager.fontManager.ttflist]

    plt.tick_params(labelsize=grp.ticks)
    plt.rcParams['font.family'] = 'TimesNewRoman'    
    plt.rcParams['font.weight'] = 'normal'
    plt.rcParams['text.usetex'] = True

    import matplotlib.font_manager

    list_flatten = loss_list.flatten()
    
    result_coverage = np.zeros(len(gamma))
    result_coverageX = np.zeros(len(gamma))
    result_coverage_interval = np.zeros([2, len(gamma)])
    # pinball loss
    data_path_alpha = data_path + '/alpha=' + str(alpha)
    
    for _, item in enumerate(list_flatten):
        if item == 'pinball':
            data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss='pinball', gamma=0)
            data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
            method_result = np.load(data_path_detail)    
            coverage = (method_result['coverage'][1] - method_result['coverage'][0] - alpha).reshape(-1)
            result_coverage_pinball = coverage[-1] * np.ones(len(gamma))
            
            ax1.plot(gamma, result_coverage_pinball , linestyle='-' , label=eval('grp.' + str(method))['fig_name'] + ', loss : ' + eval('grp.' + 'pinball')['loss_name'], color=eval('grp.' + 'pinball')['color'], linewidth=grp.linewidth, marker=eval('grp.' + 'pinball')['marker'], markersize=grp.marker_size)
        else:
            for index_gamma, gamma_temp in enumerate(gamma):
                # data load
                data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss=item, gamma=gamma_temp)
                data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
                #if gamma_temp == 1.0:
                    #print('over')
                #else:
                print(data_path_detail)
                method_result = np.load(data_path_detail)
                coverage = (method_result['coverage'] - alpha).reshape(-1)

                result_coverage[index_gamma] = coverage[-1]
                coverageX = (method_result['coverage']).reshape(-1)
                result_coverageX[index_gamma] = coverageX[-1]
                result_coverage_interval[:, index_gamma] = method_result['coverage_interval']
            #ax1.plot(gamma, result_coverage , linestyle='-' , label='OQKR', color=eval('grp.' + str(item))['color'][0], linewidth=grp.linewidth, marker=eval('grp.' + str(item))['marker'], markersize=grp.marker_size)
            result_coverage_interval = abs(result_coverage_interval - result_coverageX)
            ax1.errorbar(gamma, result_coverage, yerr=result_coverage_interval, capsize=24, fmt=eval('grp.' + str(item))['marker'] , linestyle='-' , label='OQKR', ecolor=eval('grp.' + str(item))['color'][0], elinewidth=6, markersize=grp.marker_size, color=eval('grp.' + str(item))['color'][0])
#ここから追加パッチ
#マルチカーネル
        for index_gamma, gamma_temp in enumerate(gamma):
            # data load
            method='multi_kernel'
            data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss=item, gamma=gamma_temp)
            data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
            print(data_path_detail)
            #if gamma_temp == 1.0:
                #print('over')
            #else:
            method_result = np.load(data_path_detail)
            coverage = (method_result['coverage'] - alpha).reshape(-1)
            
            result_coverage[index_gamma] = coverage[-1]
            result_coverage_interval[:, index_gamma] = method_result['coverage_interval']
            coverageX = (method_result['coverage']).reshape(-1)
            result_coverageX[index_gamma] = coverageX[-1]
            method='single_kernel'
        
        #ax1.plot(gamma, result_coverage , linestyle='-' , label='OQMKR', color='yellow', linewidth=grp.linewidth, marker='D', markersize=grp.marker_size)
        result_coverage_interval = abs(result_coverage_interval - result_coverageX)
        ax1.errorbar(gamma, result_coverage, yerr=result_coverage_interval, capsize=24, fmt='D' , linestyle='-' , label='OQMKR', ecolor='yellow', elinewidth=6, markersize=grp.marker_size, color='yellow')

# comparative ACI 
        for index_gamma, gamma_temp in enumerate(gamma):
            # data load
            data_path_detail = 'result/text/dim=1/linear_expansion/sparse/=0.03/Iter=5000/alpha=0.95/hal/online/pinball_moreau/ACI2.npz'

            print(data_path_detail)
            method_result = np.load(data_path_detail)
            coverage = (method_result['coverage'] - alpha).reshape(-1)
            
            result_coverage[index_gamma] = coverage[-1]
            result_coverage_interval[:, index_gamma] = method_result['coverage_interval']
            coverageX = (method_result['coverage']).reshape(-1)
            result_coverageX[index_gamma] = coverageX[-1]
            print(result_coverage[index_gamma])
        #ax1.plot(gamma, result_coverage , linestyle='-' , label='ACI', color='green', linewidth=grp.linewidth, marker='s', markersize=grp.marker_size)
        result_coverage_interval = abs(result_coverage_interval - result_coverageX)
        ax1.errorbar(gamma, result_coverage, yerr=result_coverage_interval, capsize=24, fmt='s' , linestyle='-' , label='ACI', ecolor='green', elinewidth=6, markersize=grp.marker_size, color='green')
    # proposed OCQKR               
        for index_gamma, gamma_temp in enumerate(gamma):
            # data load
            data_path_detail = 'result/text/dim=1/linear_expansion/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma_temp) + '/CQROX/single_kernel.npz'
            #'data_path_detail, _ = get_path_CQR(data_path=data_path_alpha, method=method, loss=item, gamma=gamma_temp)'
            
            print(data_path_detail)
            method_result = np.load(data_path_detail)
            coverage = (method_result['coverage'] - alpha).reshape(-1)
            
            result_coverage[index_gamma] = coverage[-1]
            result_coverage_interval[:, index_gamma] = method_result['coverage_interval']
            coverageX = (method_result['coverage']).reshape(-1)
            result_coverageX[index_gamma] = coverageX[-1]
            print(result_coverage[index_gamma])
        #ax1.plot(gamma, result_coverage , linestyle='-' , label='OCQKR', color='blue', linewidth=grp.linewidth, marker='o', markersize=grp.marker_size)
        result_coverage_interval = abs(result_coverage_interval - result_coverageX)
        ax1.errorbar(gamma, result_coverage, yerr=result_coverage_interval, capsize=24, fmt='o' , linestyle='-' , label='OCQKR', ecolor='blue', elinewidth=6, markersize=grp.marker_size, color='blue')
        
    # proposed OCQMKR               
        for index_gamma, gamma_temp in enumerate(gamma):
            # data load
            data_path_detail = 'result/text/dim=1/linear_expansion/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma_temp) + '/CQROX/multi_kernel.npz'
            #'data_path_detail, _ = get_path_CQR(data_path=data_path_alpha, method=method, loss=item, gamma=gamma_temp)'
            
            print(data_path_detail)
            method_result = np.load(data_path_detail)
            coverage = (method_result['coverage'] - alpha).reshape(-1)
            
            result_coverage[index_gamma] = coverage[-1]
            result_coverage_interval[:, index_gamma] = method_result['coverage_interval']
            coverageX = (method_result['coverage']).reshape(-1)
            result_coverageX[index_gamma] = coverageX[-1]
            print(result_coverage[index_gamma])
        #ax1.plot(gamma, result_coverage , linestyle='-' , label='OCQMKR', color='orange', linewidth=grp.linewidth, marker='x', markersize=grp.marker_size)
        result_coverage_interval = abs(result_coverage_interval - result_coverageX)
        ax1.errorbar(gamma, result_coverage, yerr=result_coverage_interval, capsize=24, fmt='x' , linestyle='-' , label='OCQMKR', ecolor='orange', elinewidth=6, markersize=grp.marker_size, color='orange')
            
        for index_gamma, gamma_temp in enumerate(gamma):
            # data load
            data_path_detail = 'result/text/dim=1/linear_expansion/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma_temp) + '/CQROX/single_kernel.npz'
            #'data_path_detail, _ = get_path_CQR(data_path=data_path_alpha, method=method, loss=item, gamma=gamma_temp)'
            
            print(data_path_detail)
            method_result = np.load(data_path_detail)
            coverage = (method_result['coverage'] - alpha).reshape(-1)
            
            result_coverage[index_gamma] = coverage[-1]
            print(result_coverage[index_gamma])
        #ax1.plot(gamma, result_coverage , linestyle='-' , label='OCQKR', color='magenta', linewidth=grp.linewidth, marker='o', markersize=grp.marker_size)
    # proposed OCQMKR               
        for index_gamma, gamma_temp in enumerate(gamma):
            # data load
            #data_path_detail = 'result/text/dim=1/linear_expansion/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma_temp) + '/CQROX/multi_kernel.npz'
            #'data_path_detail, _ = get_path_CQR(data_path=data_path_alpha, method=method, loss=item, gamma=gamma_temp)'
            
            print(data_path_detail)
            #method_result = np.load(data_path_detail)
            coverage = (method_result['coverage'] - alpha).reshape(-1)
            
            result_coverage[index_gamma] = coverage[-1]
            print(result_coverage[index_gamma])
        #ax1.plot(gamma, result_coverage , linestyle='-' , label='OCQMKR+OSSCP', color='cyan', linewidth=grp.linewidth, marker='x', markersize=grp.marker_size)
    
    #ここまで追加パッチ

    #ax1.set_title('Range of r = ' + str(alpha) + ' and coverage by \u03b3', fontsize=grp.font_size)
    #ax1.set_ylabel('Actual coverage rate', fontsize=grp.font_size)
    ax1.set_ylabel('Coverage rate error', fontsize=grp.font_size)
    ax1.set_xlabel(r'$\gamma$', fontsize=grp.font_size)
    ax1.set_xscale('log')
    
    #ax1.set_xlim(0.1, 1000)
    ax1.set_xlim(0.1, 10)
    
    #ax1.set_ylim(0, 1)
    #ax1.set_xticks(gamma_base)
    ax1.grid()
    ax1.legend(fontsize=grp.font_sizel)
    #ax1.hlines(0.95, 0, 10000, linewidth=4, color='black',linestyle='dashed')
    ax1.hlines(0, 0, 10.0, linewidth=4, color='black',linestyle='dashed')

    save_path = data_path.replace('text', 'graph')
    mkdir(save_path, exist_ok=True)
    save_name = save_path + '/coverage_gammahal.pdf'
    plt.savefig(save_name, bbox_inches='tight')
    plt.clf()
    plt.close()
    image_name = save_name.replace('pdf', 'png')
    cv(save_name, image_name)
    
    
def gamma_errorhal2(data_path, loss_list, method='single_kernel', alpha=config.alpha_range):
    gamma = config.gamma

    gamma_base = np.round((np.arange(11)) * 0.1, 2)
    
    list_flatten = loss_list.flatten()
    
    # tem = int(np.amin(result_coverage_db))
    for i in range(3):
        fig = plt.figure(figsize=(12, 8))
        ax1 = fig.add_subplot(1, 1, 1)    
        plt.tick_params(labelsize=grp.ticks)
        plt.rcParams['font.family'] = 'TimesNewRoman'
        plt.rcParams['font.weight'] = 'normal'    
        plt.rcParams['text.usetex'] = True
    
        result_coverage = np.zeros(len(gamma))
        # pinball loss
        data_path_alpha = data_path + '/alpha=' + str(alpha)
        
    
        for _, item in enumerate(list_flatten):
            if item == 'pinball':
                data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss='pinball', gamma=0)
                data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
                method_result = np.load(data_path_detail)    
                coverage = method_result['coverage_db'][i]
                result_coverage_pinball = coverage[-1] * np.ones(len(gamma))
                
                ax1.plot(gamma, result_coverage_pinball , linestyle='-' , label=eval('grp.' + 'pinball')['loss_name'], color=eval('grp.' + 'pinball')['color'], linewidth=grp.linewidth, marker=eval('grp.' + 'pinball')['marker'], markersize=grp.marker_size)

            else:
                for index_gamma, gamma_temp in enumerate(gamma):
                    # data load
                    data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss=item, gamma=gamma_temp)
                    data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
                    #if gamma_temp == 1.0:
                        #print('over')
                    #else:
                    method_result = np.load(data_path_detail)
                    coverage = method_result['coverage_db'][i]
                    print(coverage[-1])
                    
                    result_coverage[index_gamma] = coverage[-1]
                
                ax1.plot(gamma, result_coverage , linestyle='-' , label='OQKR', color=eval('grp.' + str(item))['color'][0], linewidth=grp.linewidth, marker=eval('grp.' + str(item))['marker'], markersize=grp.marker_size)
#ここから追加パッチ
# proposed OCQMKR
            for index_gamma, gamma_temp in enumerate(gamma):
                # data load
                method = 'multi_kernel'
                data_path_detail, _ = get_path(data_path=data_path_alpha, method=method, loss=item, gamma=gamma_temp)
                data_path_detail = data_path_detail.replace('0.95/', '0.95/hal/')
                #if gamma_temp == 1.0:
                    #print('over')
                #else:
                method_result = np.load(data_path_detail)
                coverage = method_result['coverage_db'][i]
                print(coverage[-1])
                
                result_coverage[index_gamma] = coverage[-1]
                method = 'single_kernel'
            
            ax1.plot(gamma, result_coverage , linestyle='-' , label='OQMKR', color='yellow', linewidth=grp.linewidth, marker='D', markersize=grp.marker_size)

# comparative ACI
            for index_gamma, gamma_temp in enumerate(gamma):
                # data load
                data_path_detail = 'result/text/dim=1/linear_expansion/sparse/=0.03/Iter=5000/alpha=0.95/hal//online/pinball_moreau/ACI2.npz'
                
                method_result = np.load(data_path_detail)
                coverage = method_result['coverage_db'][i] 
                result_coverage[index_gamma] = coverage[-1]
            ax1.plot(gamma, result_coverage , linestyle='-' , label='ACI', color='green', linewidth=grp.linewidth, marker='s', markersize=grp.marker_size)
        #ここまで追加パッチ
# proposed OCQKR
            for index_gamma, gamma_temp in enumerate(gamma):
                # data load
                data_path_detail = 'result/text/dim=1/linear_expansion/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma_temp) + '/CQROX/single_kernel.npz'
                
                method_result = np.load(data_path_detail)
                coverage = method_result['coverage_db'][i] 
                result_coverage[index_gamma] = coverage[-1]

            ax1.plot(gamma, result_coverage , linestyle='-' , label='OCQKR', color='blue', linewidth=grp.linewidth, marker='o', markersize=grp.marker_size)
# proposed OCQKR
            for index_gamma, gamma_temp in enumerate(gamma):
                # data load
                data_path_detail = 'result/text/dim=1/linear_expansion/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma_temp) + '/CQROX/multi_kernel.npz'
                
                method_result = np.load(data_path_detail)
                coverage = method_result['coverage_db'][i] 
                result_coverage[index_gamma] = coverage[-1]

            ax1.plot(gamma, result_coverage , linestyle='-' , label='OCQMKR', color='orange', linewidth=grp.linewidth, marker='x', markersize=grp.marker_size)

            for index_gamma, gamma_temp in enumerate(gamma):
                # data load
                data_path_detail = 'result/text/dim=1/linear_expansion/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma_temp) + '/CQROX/multi_kernel.npz'
                
                method_result = np.load(data_path_detail)
                coverage = method_result['coverage_db'][i] 
                result_coverage[index_gamma] = coverage[-1]

            for index_gamma, gamma_temp in enumerate(gamma):
                # data load
                data_path_detail = 'result/text/dim=1/linear_expansion/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma_temp) + '/CQROX/single_kernel.npz'
                
                method_result = np.load(data_path_detail)
                coverage = method_result['coverage_db'][i] 
                result_coverage[index_gamma] = coverage[-1]

            #ax1.plot(gamma, result_coverage , linestyle='-' , label='OCQKR', color='magenta', linewidth=grp.linewidth, marker='o', markersize=grp.marker_size)
# proposed OCQKR
            for index_gamma, gamma_temp in enumerate(gamma):
                # data load
                #data_path_detail = 'result/text/dim=1/linear_expansion/sparse/outlier_rate=0.03/Iter=1666/alpha=0.95/hal/online/pinball_moreau/' + '/\u03b3=' + str(gamma_temp) + '/CQROX/multi_kernel.npz'
                
                #method_result = np.load(data_path_detail)
                coverage = method_result['coverage_db'][i] 
                result_coverage[index_gamma] = coverage[-1]

            #ax1.plot(gamma, result_coverage , linestyle='-' , label='OCQMKR+OSSCP', color='cyan', linewidth=grp.linewidth, marker='x', markersize=grp.marker_size)

        ax1.set_title('Error between ground truth and estimate result', fontsize=grp.font_size)
        ax1.set_ylabel('Error [dB]', fontsize=grp.font_size)
        ax1.set_xlabel(r'$\gamma$', fontsize=grp.font_size)
        ax1.set_xscale('log')
        #ax1.set_xticks(gamma_base)
        ax1.grid()
        ax1.legend(fontsize=grp.font_sizel)
        
        save_path = data_path.replace('text', 'graph')
        mkdir(save_path, exist_ok=True)
        save_name = save_path + '/hal' + grp.title_coverage_db_gamma[i]
        plt.savefig(save_name, bbox_inches='tight')
        plt.clf()
        plt.close()

        image_name = save_name.replace('pdf', 'png')
        cv(save_name, image_name)