from configuration import config
from configuration import address
from configuration import graph_config as grp
import numpy as np
from os import makedirs as mkdir

import scipy as sp
import scipy.stats as st

def data_integratehal2(data_path, method, loss, gamma, trial=config.trial):
    cov_temp = np.zeros(trial)
    cov_db_temp = np.zeros([trial, 3])
    cov_db_interval = np.zeros([3, 2])

    #alpha_rel = 0.95
    alpha_rel = 0.9
    deg_free = trial - 1

    for i in range(trial):
        # get path
    
        data_path_temp = data_path + '/hal/trial=' + str(i + 1)
        data_path_detail = data_path_temp + '/' + str(eval('grp.' + str(method))['address']) + '/pinball_moreau/\u03b3=0.1/step=' + str(config.step_ACI) + '/QR/ACI.npz'
        
        result = np.load(data_path_detail)
        
        if i == 0:
            coverage = result['coverage'] / trial
            coverage_all = result['coverage_all'] / trial
            coverage_db = result['box'] / trial
            range_ave = result['rangeA'] / trial

        else:
            coverage += result['coverage'] / trial        
            coverage_all += result['coverage_all'] / trial
            coverage_db += result['box'] / trial
            range_ave += result['rangeA'] / trial
        
        cov_db_temp[i] = result['coverage_all'][-1].reshape(-1) 
        cov_temp[i] = ((result['coverage']).reshape(-1))[-1]

    ones = np.ones((int(len(coverage_all))))
    coverage_all = ones - coverage_all
    cov_ave = st.tmean(cov_temp)
    cov_scale = np.sqrt(st.tvar(cov_temp) / trial)

    for j in range(3):
        cov_ave_db = st.tmean(cov_db_temp[:, j])
        cov_scale_db = np.sqrt(st.tvar(cov_db_temp[:, j]) / trial)
        cov_db_interval[j] = st.t.interval(alpha_rel, deg_free, loc=cov_ave_db, scale=cov_scale_db)
    
    cov_interval = st.t.interval(alpha_rel, deg_free, loc=cov_ave, scale=cov_scale)
    # save
    data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/pinball_moreau/\u03b3=0.1/step=' + str(config.step_ACI) + '/QR'
    data_path_detail = data_path + data_path_add + '/ACI.npz'
    print(data_path_detail)
    mkdir(data_path+data_path_add, exist_ok=True)
    np.savez_compressed(data_path_detail, coverage=coverage, coverage_all=coverage_all, coverage_interval=cov_interval, coverage_db=10 * np.log10(coverage_db), coverage_db_interval=(10 * np.log10(cov_db_interval)), range_ave=range_ave)        





def data_integratehal(data_path, method, loss, gamma, trial=config.trial):
    cov_temp = np.zeros(trial)
    cov_db_temp = np.zeros([trial, 3])
    cov_db_interval = np.zeros([3, 2])

    alpha_rel = 0.9
    deg_free = trial - 1

    for i in range(trial):
        # get path
        data_path_temp = data_path + '/trial=' + str(i + 1)
        data_path_detail = data_path_temp + '/online/pinball_moreau/' + '\u03b3=0.1' + '/step=' + str(config.step_ACI) + '/QR/ACI.npz'
        
        result = np.load(data_path_detail)
        
        if i == 0:
            coverage = result['coverage'] / trial
            coverage_all = result['coverage_all'] / trial
            coverage_db = result['box'] / trial
            range_ave = result['rangeA'] / trial

        else:
            coverage += result['coverage'] / trial        
            coverage_all += result['coverage_all'] / trial
            coverage_db += result['box'] / trial
            range_ave += result['rangeA'] / trial
        
        cov_db_temp[i] = result['coverage_db'][:, -1].reshape(-1) 
        cov_temp[i] = ((result['coverage']).reshape(-1))[-1]

    ones = np.ones((int(len(coverage_all))))
    coverage_all = ones - coverage_all
    cov_ave = st.tmean(cov_temp)
    cov_scale = np.sqrt(st.tvar(cov_temp) / trial)

    for j in range(3):
        cov_ave_db = st.tmean(cov_db_temp[:, j])
        cov_scale_db = np.sqrt(st.tvar(cov_db_temp[:, j]) / trial)
        cov_db_interval[j] = st.t.interval(alpha_rel, deg_free, loc=cov_ave_db, scale=cov_scale_db)
    
    cov_interval = st.t.interval(alpha_rel, deg_free, loc=cov_ave, scale=cov_scale)
    # save
    save_path = data_path + '/hal' + '/step=' + str(config.step_ACI) + '/online/pinball_moreau/QR/ACI.npz'
    save_path_add = '/hal' + '/step=' + str(config.step_ACI) + '/online/pinball_moreau/QR/'
    print(save_path)
    mkdir(data_path+save_path_add, exist_ok=True)
    np.savez_compressed(save_path, coverage=coverage, coverage_all=coverage_all, coverage_interval=cov_interval, coverage_db=10 * np.log10(coverage_db), coverage_db_interval=(10 * np.log10(cov_db_interval)), range_ave=range_ave)       