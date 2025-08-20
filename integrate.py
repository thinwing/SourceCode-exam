from configuration import config
from configuration import address
from configuration import graph_config as grp
import numpy as np
from os import makedirs as mkdir

import scipy as sp
import scipy.stats as st

def get_path(data_path, method, loss=False, gamma=False):
    if eval('grp.' + str(method))['loss'] == 'None':
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) 
        data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'
        
    else: 
        if loss == False:    
            loss_dict = eval('grp.' + eval('grp.' + str(method))['loss'])
            gamma = loss_dict['gamma']
        else:
            loss_dict = eval('grp.' + str(loss))
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/'  + str(loss_dict['loss']) + '/\u03b3=' + str(gamma)
        data_path_detail = data_path + data_path_add + '/multi_kernel'  + '.npz'
    return data_path_detail, data_path_add

def get_path_CQRO(data_path, method, loss=False, gamma=False):
    if eval('grp.' + str(method))['loss'] == 'None':
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/step=' + str(config.step_ACI) + '/CQR'
        #data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'
        data_path_detail = data_path + data_path_add + '/multi_kernel.npz'
        
    else: 
        if loss == False:    
            loss_dict = eval('grp.' + eval('grp.' + str(method))['loss'])
            gamma = loss_dict['gamma']
        else:
            loss_dict = eval('grp.' + str(loss))
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/'  + str(loss_dict['loss']) + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/CQR'  
        #data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'
        data_path_detail = data_path + data_path_add + '/multi_kernel.npz'
    return data_path_detail, data_path_add

def get_path_CQRO2(data_path, method, loss=False, gamma=False):
    if eval('grp.' + str(method))['loss'] == 'None':
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/step=' + str(config.step_ACI) + '/CQRNY'
        #data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'
        data_path_detail = data_path + data_path_add + '/multi_kernel.npz'
        
    else: 
        if loss == False:    
            loss_dict = eval('grp.' + eval('grp.' + str(method))['loss'])
            gamma = loss_dict['gamma']
        else:
            loss_dict = eval('grp.' + str(loss))
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/'  + str(loss_dict['loss']) + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/CQRNY'  
        #data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'
        data_path_detail = data_path + data_path_add + '/multi_kernel.npz'
    return data_path_detail, data_path_add

def get_path_gt(data_path, method, loss=False, gamma=False):
    if eval('grp.' + str(method))['loss'] == 'None':
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/step=' + str(config.step_ACI) + '/gt'
        #data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'
        data_path_detail = data_path + data_path_add + '/multi_kernel.npz'
        
    else: 
        if loss == False:    
            loss_dict = eval('grp.' + eval('grp.' + str(method))['loss'])
            gamma = loss_dict['gamma']
        else:
            loss_dict = eval('grp.' + str(loss))
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/'  + str(loss_dict['loss']) + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/gt'  
        #data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'
        data_path_detail = data_path + data_path_add + '/multi_kernel.npz'
    return data_path_detail, data_path_add

def get_path_full(data_path, method, loss=False, gamma=False):
    if eval('grp.' + str(method))['loss'] == 'None':
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/step=' + str(config.step_ACI) + '/CQR/full'
        data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'
        
    else: 
        if loss == False:    
            loss_dict = eval('grp.' + eval('grp.' + str(method))['loss'])
            gamma = loss_dict['gamma']
        else:
            loss_dict = eval('grp.' + str(loss))
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/'  + str(loss_dict['loss']) + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/CQR/full'  
        data_path_detail = data_path + data_path_add + '/multi_kernel'  + '.npz'
    return data_path_detail, data_path_add

def get_path_CQRW(data_path, method, loss=False, gamma=False):
    if eval('grp.' + str(method))['loss'] == 'None':
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/step=' + str(config.step_ACI) + '/CQRW'
        data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'        
    else: 
        if loss == False:    
            loss_dict = eval('grp.' + eval('grp.' + str(method))['loss'])
            gamma = loss_dict['gamma']
        else:
            loss_dict = eval('grp.' + str(loss))
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/'  + str(loss_dict['loss']) + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/CQRW'  
        data_path_detail = data_path + data_path_add + '/multi_kernel' + '.npz'
    return data_path_detail, data_path_add

def get_path_CQRD(data_path, method, loss=False, gamma=False):
    if eval('grp.' + str(method))['loss'] == 'None':
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/step=' + str(config.step_ACI)  + '/' + str(config.rho) + '/CQRD'
        data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'        
    else: 
        if loss == False:    
            loss_dict = eval('grp.' + eval('grp.' + str(method))['loss'])
            gamma = loss_dict['gamma']
        else:
            loss_dict = eval('grp.' + str(loss))
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/'  + str(loss_dict['loss']) + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/' + str(config.rho)  + '/CQRD'
        #data_path_add = '/' + 'multi_kernel/'  + str(loss_dict['loss']) + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/CQRD'
        #data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'
        data_path_detail = data_path + data_path_add + '/multi_kernel' + '.npz'
    return data_path_detail, data_path_add

def get_path_nex(data_path, method, loss=False, gamma=False):
    if eval('grp.' + str(method))['loss'] == 'None':
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/step=' + str(config.step_ACI)  + '/' + str(config.rho) + '/CQRD'
        data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'        
    else: 
        if loss == False:    
            loss_dict = eval('grp.' + eval('grp.' + str(method))['loss'])
            gamma = loss_dict['gamma']
        else:
            loss_dict = eval('grp.' + str(loss))
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/'  + str(loss_dict['loss']) + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/' + str(config.rho)  + '/CQRD'
        #data_path_add = '/' + 'multi_kernel/'  + str(loss_dict['loss']) + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/CQRD'
        #data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'
        data_path_detail = data_path + data_path_add + '/multi_kernel' + '.npz'
    return data_path_detail, data_path_add

def get_path_ichi(data_path, method, loss=False, gamma=False):
    if eval('grp.' + str(method))['loss'] == 'None':
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/step=' + str(config.step_ACI)  + '/' + str(config.rho) + '/CQRD'
        data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'        
    else: 
        if loss == False:    
            loss_dict = eval('grp.' + eval('grp.' + str(method))['loss'])
            gamma = loss_dict['gamma']
        else:
            loss_dict = eval('grp.' + str(loss))
        #data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/'  + str(loss_dict['loss']) + '/\u03b3=' + str(gamma) + '/var_type=' + str(config.var_type)  + '/Ichinose'
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/'  + str(loss_dict['loss']) + '/\u03b3=' + str(gamma)  + '/Ichinose'
        #data_path = data_path.replace('/var_type=' + str(config.var_type) + '/Iter=3000', '/Iter=3000')
        #data_path = data_path.replace('alpha=0.9', 'alpha=0.9/hal')
        #data_path_add = '/' + 'multi_kernel/'  + str(loss_dict['loss']) + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/CQRD'
        #data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'
        data_path_detail = data_path + data_path_add + '/multi_kernel' + '.npz'
    return data_path_detail, data_path_add

def data_integrate(data_path, method, loss, gamma, trial=config.trial):
    cov_temp = np.zeros(trial)
    cov_db_temp = np.zeros([trial, 3])
    cov_db_interval = np.zeros([3, 2])

    alpha_rel = 0.95
    deg_free = trial - 1

    for i in range(trial):
        # get path
        data_path_temp = data_path + '/' + 'trial=' + str(i + 1)
        data_path_detail, _ = get_path(data_path=data_path_temp, method=method, loss=loss, gamma=gamma)
        
        result = np.load(data_path_detail)
        
        if i == 0:
            coverage = result['coverage'] / trial
            coverage_all = result['coverage_all'] / trial
            coverage_db = result['coverage_db'] / trial
            range_ave = result['range_ave'] / trial

        else:
            coverage += result['coverage'] / trial        
            coverage_all += result['coverage_all'] / trial
            coverage_db += result['coverage_db'] / trial
            range_ave += result['range_ave'] / trial
        
        cov_db_temp[i] = result['coverage_db'][:, -1].reshape(-1) 
        cov = result['coverage']
        if cov.ndim == 0:
            cov_temp[i] = (result['coverage']).reshape(-1)
        else:
            cov_temp[i] = (((result['coverage'])[1] - (result['coverage'])[0]).reshape(-1))[-1]

    cov_ave = st.tmean(cov_temp)
    cov_scale = np.sqrt(st.tvar(cov_temp) / trial)

    for j in range(3):
        cov_ave_db = st.tmean(cov_db_temp[:, j])
        cov_scale_db = np.sqrt(st.tvar(cov_db_temp[:, j]) / trial)
        cov_db_interval[j] = st.t.interval(alpha_rel, deg_free, loc=cov_ave_db, scale=cov_scale_db)
    
    cov_interval = st.t.interval(alpha_rel, deg_free, loc=cov_ave, scale=cov_scale)
    covX = np.sum(coverage_all)/int(len(coverage_all))
    # save
    save_path, save_path_add = get_path(data_path=data_path, method=method, loss=loss, gamma=gamma)
    print(save_path)
    mkdir(data_path+save_path_add, exist_ok=True)
    np.savez_compressed(save_path, coverage=covX, coverage_all=coverage_all, coverage_q=coverage, coverage_interval=cov_interval, coverage_db=10 * np.log10(coverage_db), coverage_db_interval=(10 * np.log10(cov_db_interval)), range_ave=range_ave)

def data_integrate_ichi(data_path, method, loss, gamma, trial=config.trial):
    cov_temp = np.zeros(trial)
    cov_db_temp = np.zeros([trial, 3])
    cov_db_interval = np.zeros([3, 2])

    alpha_rel = 0.9
    deg_free = trial - 1

    for i in range(trial):
        # get path
        data_path_temp = data_path + '/hal/' + 'trial=' + str(i + 1)
        data_path_detail, _ = get_path_ichi(data_path=data_path_temp, method=method, loss=loss, gamma=gamma)
        
        result = np.load(data_path_detail)
        
        if i == 0:
            coverage = result['coverage2'] / trial
            coverage_all = result['coverage_all'] / trial
            coverage_db = result['coverage_db'] / trial
            range_ave = result['range_ave'] / trial

        else:
            coverage += result['coverage2'] / trial        
            coverage_all += result['coverage_all'] / trial
            coverage_db += result['coverage_db'] / trial
            range_ave += result['range_ave'] / trial
        
        cov_db_temp[i] = result['coverage_db'][:, -1].reshape(-1) 
        cov = result['coverage']
        if cov.ndim == 0:
            cov_temp[i] = (result['coverage']).reshape(-1)
        else:
            cov_temp[i] = (((result['coverage'])[1] - (result['coverage'])[0]).reshape(-1))[-1]

    cov_ave = st.tmean(cov_temp)
    cov_scale = np.sqrt(st.tvar(cov_temp) / trial)

    for j in range(3):
        cov_ave_db = st.tmean(cov_db_temp[:, j])
        cov_scale_db = np.sqrt(st.tvar(cov_db_temp[:, j]) / trial)
        cov_db_interval[j] = st.t.interval(alpha_rel, deg_free, loc=cov_ave_db, scale=cov_scale_db)
    
    cov_interval = st.t.interval(alpha_rel, deg_free, loc=cov_ave, scale=cov_scale)
    covX = np.sum(coverage_all)/int(len(coverage_all))
    # save
    save_path, save_path_add = get_path_ichi(data_path=data_path, method=method, loss=loss, gamma=gamma)
    print(save_path)
    #save_path_add = save_path_add.replace('/online', '/hal/online')
    print(data_path+save_path_add)
    mkdir(data_path+save_path_add, exist_ok=True)
    np.savez_compressed(save_path, coverage=covX, coverage_all=coverage_all, coverage_q=coverage, coverage_interval=cov_interval, coverage_db=10 * np.log10(coverage_db), coverage_db_interval=(10 * np.log10(cov_db_interval)), range_ave=range_ave)

def data_integrate_X(data_path, method, loss, gamma, trial=config.trial):
    cov_temp = np.zeros(trial)
    cov_db_temp = np.zeros([trial, 3])
    cov_db_interval = np.zeros([3, 2])

    alpha_rel = 0.9
    deg_free = trial - 1

    for i in range(trial):
        # get path
        data_path_temp = data_path + '/hal/' + 'trial=' + str(i + 1)
        data_path_detail, _ = get_path_CQRO(data_path=data_path_temp, method=method, loss=loss, gamma=gamma)
        
        result = np.load(data_path_detail)
        
        if i == 0:
            coverage = result['covX'] / trial
            coverage_all = result['coverage_all'] / trial
            coverage_db = result['coverage_db'] / trial
            range_ave = result['range'] / trial

        else:
            coverage += result['covX'] / trial        
            coverage_all += result['coverage_all'] / trial
            coverage_db += result['coverage_db'] / trial
            range_ave += result['range'] / trial
            print(result['covX'])
        
        cov_db_temp[i] = result['coverage_db'][:, -1].reshape(-1) 
        cov = result['covX']
        if cov.ndim == 0:
            cov_temp[i] = (result['covX']).reshape(-1)
        else:
            cov_temp[i] = (((result['covX'])[1] - (result['covX'])[0]).reshape(-1))[-1]

    cov_ave = st.tmean(cov_temp)
    cov_scale = np.sqrt(st.tvar(cov_temp) / trial)

    for j in range(3):
        cov_ave_db = st.tmean(cov_db_temp[:, j])
        cov_scale_db = np.sqrt(st.tvar(cov_db_temp[:, j]) / trial)
        cov_db_interval[j] = st.t.interval(alpha_rel, deg_free, loc=cov_ave_db, scale=cov_scale_db)
    
    cov_interval = st.t.interval(alpha_rel, deg_free, loc=cov_ave, scale=cov_scale)
    covX = np.sum(coverage_all)/int(len(coverage_all))
    # save
    save_path, save_path_add = get_path(data_path=data_path, method=method, loss=loss, gamma=gamma)
    save_path_add = save_path_add.replace('γ=0.1', 'γ=0.1/step=' + str(config.step_ACI)+'/CQR')
    save_path = save_path.replace('γ=0.1/', 'γ=0.1/step=' + str(config.step_ACI) +'/CQR/')
    print('beta')
    print(save_path_add)
    mkdir(data_path+save_path_add, exist_ok=True)
    print(save_path)
    np.savez_compressed(save_path, coverage=covX, coverage_all=coverage_all, coverage_q=coverage, coverage_interval=cov_interval, coverage_db=10 * np.log10(coverage_db), coverage_db_interval=(10 * np.log10(cov_db_interval)), range_ave=range_ave)

def data_integrate_Z(data_path, method, loss, gamma, trial=config.trial):
    cov_temp = np.zeros(trial)
    cov_db_temp = np.zeros([trial, 3])
    cov_db_interval = np.zeros([3, 2])

    alpha_rel = 0.9
    deg_free = trial - 1

    for i in range(trial):
        # get path
        data_path_temp = data_path + '/hal/' + 'trial=' + str(i + 1)
        data_path_detail, _ = get_path_CQRO2(data_path=data_path_temp, method=method, loss=loss, gamma=gamma)
        print(data_path_detail)
        result = np.load(data_path_detail)
        
        if i == 0:
            coverage = result['covX'] / trial
            coverage_all = result['coverage_all'] / trial
            coverage_db = result['coverage_db'] / trial
            range_ave = result['range'] / trial

        else:
            coverage += result['covX'] / trial        
            coverage_all += result['coverage_all'] / trial
            coverage_db += result['coverage_db'] / trial
            range_ave += result['range'] / trial
            print(result['covX'])
        
        cov_db_temp[i] = result['coverage_db'][:, -1].reshape(-1) 
        cov = result['covX']
        if cov.ndim == 0:
            cov_temp[i] = (result['covX']).reshape(-1)
        else:
            cov_temp[i] = (((result['covX'])[1] - (result['covX'])[0]).reshape(-1))[-1]

    cov_ave = st.tmean(cov_temp)
    cov_scale = np.sqrt(st.tvar(cov_temp) / trial)

    for j in range(3):
        cov_ave_db = st.tmean(cov_db_temp[:, j])
        cov_scale_db = np.sqrt(st.tvar(cov_db_temp[:, j]) / trial)
        cov_db_interval[j] = st.t.interval(alpha_rel, deg_free, loc=cov_ave_db, scale=cov_scale_db)
    
    cov_interval = st.t.interval(alpha_rel, deg_free, loc=cov_ave, scale=cov_scale)
    covX = np.sum(coverage_all)/int(len(coverage_all)-10)
    # save
    save_path, save_path_add = get_path(data_path=data_path, method=method, loss=loss, gamma=gamma)
    save_path_add = save_path_add.replace('γ=0.1', 'γ=0.1/step=' + str(config.step_ACI)+'/CQRNY')
    save_path = save_path.replace('γ=0.1/', 'γ=0.1/step=' + str(config.step_ACI) +'/CQRNY/')
    print('beta')
    print(save_path_add)
    mkdir(data_path+save_path_add, exist_ok=True)
    print(save_path)
    np.savez_compressed(save_path, coverage=covX, coverage_all=coverage_all, coverage_q=coverage, coverage_interval=cov_interval, coverage_db=10 * np.log10(coverage_db), coverage_db_interval=(10 * np.log10(cov_db_interval)), range_ave=range_ave)


def data_integrate_hal(data_path, method, loss, gamma, trial=config.trial):
    cov_temp = np.zeros(trial)
    cov_db_temp = np.zeros([trial, 3])
    cov_db_interval = np.zeros([3, 2])

    alpha_rel = 0.95
    deg_free = trial - 1

    for i in range(trial):
        # get path
        data_path_temp = data_path + '/hal/' + 'trial=' + str(i + 1)
        data_path_detail, _ = get_path(data_path=data_path_temp, method=method, loss=loss, gamma=gamma)
        
        result = np.load(data_path_detail)
        
        if i == 0:
            coverage = result['coverage'] / trial
            coverage_all = result['coverage_all'] / trial
            coverage_db = result['coverage_db'] / trial
            range_ave = result['range_ave'] / trial

        else:
            coverage += result['coverage'] / trial        
            coverage_all += result['coverage_all'] / trial
            coverage_db += result['coverage_db'] / trial
            range_ave += result['range_ave'] / trial
        
        cov_db_temp[i] = result['coverage_db'][:, -1].reshape(-1) 
        cov = result['coverage']
        if cov.ndim == 0:
            cov_temp[i] = (result['coverage']).reshape(-1)
        else:
            cov_temp[i] = (((result['coverage'])[1] - (result['coverage'])[0]).reshape(-1))[-1]

    cov_ave = st.tmean(cov_temp)
    cov_scale = np.sqrt(st.tvar(cov_temp) / trial)

    for j in range(3):
        cov_ave_db = st.tmean(cov_db_temp[:, j])
        cov_scale_db = np.sqrt(st.tvar(cov_db_temp[:, j]) / trial)
        cov_db_interval[j] = st.t.interval(alpha_rel, deg_free, loc=cov_ave_db, scale=cov_scale_db)
    
    cov_interval = st.t.interval(alpha_rel, deg_free, loc=cov_ave, scale=cov_scale)
    covX = np.sum(coverage_all)/int(len(coverage_all))
    # save
    save_path, save_path_add = get_path(data_path=data_path, method=method, loss=loss, gamma=gamma)
    data_path = data_path.replace('alpha=0.95', 'alpha=0.95/hal')
    save_path = save_path.replace('alpha=0.95/', 'alpha=0.95/hal/')
    print(save_path)
    mkdir(data_path+save_path_add, exist_ok=True)
    np.savez_compressed(save_path, coverage=covX, coverage_all=coverage_all, coverage_q=coverage, coverage_interval=cov_interval, coverage_db=10 * np.log10(coverage_db), coverage_db_interval=(10 * np.log10(cov_db_interval)), range_ave=range_ave)

def data_integrate_CQR(data_path, method, loss, gamma, trial=config.trial):
    cov_temp = np.zeros(trial)
    cov_db_temp = np.zeros([trial, 3])
    cov_db_interval = np.zeros([3, 2])
    alpha_rel = 0.95
    deg_free = trial - 1

    for i in range(trial):
        # get path
        data_path_temp = data_path + '/' + 'trial=' + str(i + 1)
        data_path_detail, _ = get_path_CQRO(data_path=data_path_temp, method=method, loss=loss, gamma=gamma)

        result = np.load(data_path_detail)
        
        if i == 0:
            coverage = result['coverage'] / trial
            coverage_all = result['coverage_all'] / trial
            coverage_db = result['box'] / trial
            range_ave = result['range'] / trial
            
        else:
            coverage += result['coverage'] / trial        
            coverage_all += result['coverage_all'] / trial
            coverage_db += result['box'] / trial
            range_ave += result['range'] / trial
            
        cov_db_temp[i] = result['box'][:, -1].reshape(-1) 
        cov = result['coverage']
        if cov.ndim == 0:
            cov_temp[i] = (result['coverage']).reshape(-1)
        else:
            cov_temp[i] = (((result['coverage'])[1] - (result['coverage'])[0]).reshape(-1))[-1]

    cov_ave = st.tmean(cov_temp)
    cov_scale = np.sqrt(st.tvar(cov_temp) / trial)

    for j in range(3):
        cov_ave_db = st.tmean(cov_db_temp[:, j])
        cov_scale_db = np.sqrt(st.tvar(cov_db_temp[:, j]) / trial)
        cov_db_interval[j] = st.t.interval(alpha_rel, deg_free, loc=cov_ave_db, scale=cov_scale_db)
    
    cov_interval = st.t.interval(alpha_rel, deg_free, loc=cov_ave, scale=cov_scale)
    covX = np.sum(coverage_all)/int(len(coverage_all))
    # save
    save_path, save_path_add = get_path_CQRO(data_path=data_path, method=method, loss=loss, gamma=gamma)
    print(save_path)
    mkdir(data_path+save_path_add, exist_ok=True)
    np.savez_compressed(save_path, coverage=covX, coverage_all=coverage_all, coverage_q=coverage, coverage_interval=cov_interval, coverage_db=10 * np.log10(coverage_db), coverage_db_interval=(10 * np.log10(cov_db_interval)), range_ave=range_ave)

def data_integrate_CQRhal(data_path, method, loss, gamma, trial=config.trial):
    cov_temp = np.zeros(trial)
    cov_db_temp = np.zeros([trial, 3])
    cov_db_interval = np.zeros([3, 2])
    alpha_rel = 0.95
    deg_free = trial - 1

    for i in range(trial):
        # get path
        data_path_temp = data_path + '/hal/' + 'trial=' + str(i + 1)
        data_path_detail, _ = get_path_CQRO(data_path=data_path_temp, method=method, loss=loss, gamma=gamma)

        result = np.load(data_path_detail)
        
        if i == 0:
            coverage = result['coverage'] / trial
            coverage_all = result['coverage_all'] / trial
            coverage_db = result['box'] / trial
            range_ave = result['range'] / trial
            
        else:
            coverage += result['coverage'] / trial        
            coverage_all += result['coverage_all'] / trial
            coverage_db += result['box'] / trial
            range_ave += result['range'] / trial
            
        cov_db_temp[i] = result['box'][:, -1].reshape(-1) 
        cov = result['coverage']
        if cov.ndim == 0:
            cov_temp[i] = (result['coverage']).reshape(-1)
        else:
            cov_temp[i] = (((result['coverage'])[1] - (result['coverage'])[0]).reshape(-1))[-1]

    cov_ave = st.tmean(cov_temp)
    cov_scale = np.sqrt(st.tvar(cov_temp) / trial)

    for j in range(3):
        cov_ave_db = st.tmean(cov_db_temp[:, j])
        cov_scale_db = np.sqrt(st.tvar(cov_db_temp[:, j]) / trial)
        cov_db_interval[j] = st.t.interval(alpha_rel, deg_free, loc=cov_ave_db, scale=cov_scale_db)
    
    cov_interval = st.t.interval(alpha_rel, deg_free, loc=cov_ave, scale=cov_scale)
    covX = np.sum(coverage_all)/int(len(coverage_all))
    # save
    save_path, save_path_add = get_path_CQRO(data_path=data_path, method=method, loss=loss, gamma=gamma)
    data_path = data_path.replace('alpha=0.95', 'alpha=0.95/hal')
    save_path = save_path.replace('alpha=0.95/', 'alpha=0.95/hal/')
    print(save_path)
    mkdir(data_path+save_path_add, exist_ok=True)
    np.savez_compressed(save_path, coverage=covX, coverage_all=coverage_all, coverage_q=coverage, coverage_interval=cov_interval, coverage_db=10 * np.log10(coverage_db), coverage_db_interval=(10 * np.log10(cov_db_interval)), range_ave=range_ave)

def data_integrate_gt(data_path, method, loss, gamma, trial=config.trial):
    cov_temp = np.zeros(trial)
    cov_db_temp = np.zeros([trial, 3])
    cov_db_interval = np.zeros([3, 2])
    alpha_rel = 0.95
    deg_free = trial - 1

    for i in range(trial):
        # get path
        data_path_temp = data_path + '/hal/' + 'trial=' + str(i + 1)
        data_path_detail, _ = get_path_gt(data_path=data_path_temp, method=method, loss=loss, gamma=gamma)

        result = np.load(data_path_detail)
        
        if i == 0:
            coverage = result['coverage'] / trial
            coverage_all = result['coverage_all'] / trial
            coverage_db = result['box'] / trial
            range_ave = result['range'] / trial
            
        else:
            coverage += result['coverage'] / trial        
            coverage_all += result['coverage_all'] / trial
            coverage_db += result['box'] / trial
            range_ave += result['range'] / trial
            
        cov_db_temp[i] = result['box'][:, -1].reshape(-1) 
        cov = result['coverage']
        if cov.ndim == 0:
            cov_temp[i] = (result['coverage']).reshape(-1)
        else:
            cov_temp[i] = (((result['coverage'])[1] - (result['coverage'])[0]).reshape(-1))[-1]

    cov_ave = st.tmean(cov_temp)
    cov_scale = np.sqrt(st.tvar(cov_temp) / trial)

    for j in range(3):
        cov_ave_db = st.tmean(cov_db_temp[:, j])
        cov_scale_db = np.sqrt(st.tvar(cov_db_temp[:, j]) / trial)
        cov_db_interval[j] = st.t.interval(alpha_rel, deg_free, loc=cov_ave_db, scale=cov_scale_db)
    
    cov_interval = st.t.interval(alpha_rel, deg_free, loc=cov_ave, scale=cov_scale)
    covX = np.sum(coverage_all)/int(len(coverage_all))
    # save
    save_path, save_path_add = get_path_gt(data_path=data_path, method=method, loss=loss, gamma=gamma)
    data_path = data_path.replace('alpha=0.95', 'alpha=0.95/hal')
    save_path = save_path.replace('alpha=0.95/', 'alpha=0.95/hal/')
    print(save_path)
    mkdir(data_path+save_path_add, exist_ok=True)
    np.savez_compressed(save_path, coverage=covX, coverage_all=coverage_all, coverage_q=coverage, coverage_interval=cov_interval, coverage_db=10 * np.log10(coverage_db), coverage_db_interval=(10 * np.log10(cov_db_interval)), range_ave=range_ave)

def data_integrate_CQRWhal(data_path, method, loss, gamma, trial=config.trial):
    cov_temp = np.zeros(trial)
    cov_db_temp = np.zeros([trial, 3])
    cov_db_interval = np.zeros([3, 2])
    alpha_rel = 0.95
    deg_free = trial - 1

    for i in range(trial):
        # get path
        data_path_temp = data_path + '/hal/' + 'trial=' + str(i + 1)
        data_path_detail, _ = get_path_CQRW(data_path=data_path_temp, method=method, loss=loss, gamma=gamma)

        result = np.load(data_path_detail)
        
        if i == 0:
            coverage = result['coverage'] / trial
            coverage_all = result['coverage_all'] / trial
            coverage_db = result['box'] / trial
            range_ave = result['range'] / trial
            
        else:
            coverage += result['coverage'] / trial        
            coverage_all += result['coverage_all'] / trial
            coverage_db += result['box'] / trial
            range_ave += result['range'] / trial
            
        cov_db_temp[i] = result['box'][:, -1].reshape(-1) 
        cov = result['coverage']
        if cov.ndim == 0:
            cov_temp[i] = (result['coverage']).reshape(-1)
        else:
            cov_temp[i] = (((result['coverage'])[1] - (result['coverage'])[0]).reshape(-1))[-1]

    cov_ave = st.tmean(cov_temp)
    cov_scale = np.sqrt(st.tvar(cov_temp) / trial)

    for j in range(3):
        cov_ave_db = st.tmean(cov_db_temp[:, j])
        cov_scale_db = np.sqrt(st.tvar(cov_db_temp[:, j]) / trial)
        cov_db_interval[j] = st.t.interval(alpha_rel, deg_free, loc=cov_ave_db, scale=cov_scale_db)
    
    cov_interval = st.t.interval(alpha_rel, deg_free, loc=cov_ave, scale=cov_scale)
    covX = np.sum(coverage_all)/int(len(coverage_all))
    # save
    save_path, save_path_add = get_path_CQRW(data_path=data_path, method=method, loss=loss, gamma=gamma)
    data_path = data_path.replace('alpha=0.95', 'alpha=0.95/hal')
    save_path = save_path.replace('alpha=0.95/', 'alpha=0.95/hal/')
    print(save_path)
    mkdir(data_path+save_path_add, exist_ok=True)
    np.savez_compressed(save_path, coverage=covX, coverage_all=coverage_all, coverage_q=coverage, coverage_interval=cov_interval, coverage_db=10 * np.log10(coverage_db), coverage_db_interval=(10 * np.log10(cov_db_interval)), range_ave=range_ave)

def data_integrate_CQRDhal(data_path, method, loss, gamma, trial=config.trial):
    cov_temp = np.zeros(trial)
    cov_db_temp = np.zeros([trial, 3])
    cov_db_interval = np.zeros([3, 2])
    alpha_rel = 0.95
    deg_free = trial - 1

    for i in range(trial):
        # get path
        data_path_temp = data_path + '/hal/' + 'trial=' + str(i + 1)
        data_path_detail, _ = get_path_CQRD(data_path=data_path_temp, method=method, loss=loss, gamma=gamma)

        result = np.load(data_path_detail)
        
        if i == 0:
            coverage = result['coverage'] / trial
            coverage_all = result['coverage_all'] / trial
            coverage_db = result['box'] / trial
            range_ave = result['range'] / trial
            
        else:
            coverage += result['coverage'] / trial        
            coverage_all += result['coverage_all'] / trial
            coverage_db += result['box'] / trial
            range_ave += result['range'] / trial
            
        cov_db_temp[i] = result['box'][:, -1].reshape(-1) 
        cov = result['coverage']
        if cov.ndim == 0:
            cov_temp[i] = (result['coverage']).reshape(-1)
        else:
            cov_temp[i] = (((result['coverage'])[1] - (result['coverage'])[0]).reshape(-1))[-1]

    cov_ave = st.tmean(cov_temp)
    cov_scale = np.sqrt(st.tvar(cov_temp) / trial)

    for j in range(3):
        cov_ave_db = st.tmean(cov_db_temp[:, j])
        cov_scale_db = np.sqrt(st.tvar(cov_db_temp[:, j]) / trial)
        cov_db_interval[j] = st.t.interval(alpha_rel, deg_free, loc=cov_ave_db, scale=cov_scale_db)
    
    cov_interval = st.t.interval(alpha_rel, deg_free, loc=cov_ave, scale=cov_scale)
    covX = np.sum(coverage_all)/int(len(coverage_all))
    # save
    save_path, save_path_add = get_path_CQRD(data_path=data_path, method=method, loss=loss, gamma=gamma)
    data_path = data_path.replace('alpha=0.95', 'alpha=0.95/hal')
    save_path = save_path.replace('alpha=0.95/', 'alpha=0.95/hal/')
    print(save_path)
    mkdir(data_path+save_path_add, exist_ok=True)
    np.savez_compressed(save_path, coverage=covX, coverage_all=coverage_all, coverage_q=coverage, coverage_interval=cov_interval, coverage_db=10 * np.log10(coverage_db), coverage_db_interval=(10 * np.log10(cov_db_interval)), range_ave=range_ave)

def data_integrate_full(data_path, method, loss, gamma, trial=config.trial):
    cov_temp = np.zeros(trial)
    cov_db_temp = np.zeros([trial, 3])
    cov_db_interval = np.zeros([3, 2])
    alpha_rel = 0.95
    deg_free = trial - 1

    for i in range(trial):
        # get path
        data_path_temp = data_path + '/hal/' + 'trial=' + str(i + 1)
        data_path_detail, _ = get_path_full(data_path=data_path_temp, method=method, loss=loss, gamma=gamma)

        result = np.load(data_path_detail)
        
        if i == 0:
            coverage = result['coverage'] / trial
            coverage_all = result['coverage_all'] / trial
            range_ave = result['range'] / trial
            
        else:
            coverage += result['coverage'] / trial        
            coverage_all += result['coverage_all'] / trial
            range_ave += result['range'] / trial
            
        #cov_db_temp[i] = result['box'][:, -1].reshape(-1) 
        cov = result['coverage']
        if cov.ndim == 0:
            cov_temp[i] = (result['coverage']).reshape(-1)
        else:
            cov_temp[i] = (((result['coverage'])[1] - (result['coverage'])[0]).reshape(-1))[-1]

    cov_ave = st.tmean(cov_temp)
    cov_scale = np.sqrt(st.tvar(cov_temp) / trial)

    for j in range(3):
        cov_ave_db = st.tmean(cov_db_temp[:, j])
        cov_scale_db = np.sqrt(st.tvar(cov_db_temp[:, j]) / trial)
        cov_db_interval[j] = st.t.interval(alpha_rel, deg_free, loc=cov_ave_db, scale=cov_scale_db)
    
    cov_interval = st.t.interval(alpha_rel, deg_free, loc=cov_ave, scale=cov_scale)
    covX = np.sum(coverage_all)/int(len(coverage_all))
    # save
    save_path, save_path_add = get_path_CQRO(data_path=data_path, method=method, loss=loss, gamma=gamma)
    data_path = data_path.replace('alpha=0.95', 'alpha=0.95/hal')
    save_path = save_path.replace('alpha=0.95/', 'alpha=0.95/hal/')
    print(save_path)
    mkdir(data_path+save_path_add, exist_ok=True)
    np.savez_compressed(save_path, coverage=covX, coverage_all=coverage_all, coverage_q=coverage, coverage_interval=cov_interval, range_ave=range_ave)

def get_path_CQRNWD(data_path, method, loss=False, gamma=False):
    if eval('grp.' + str(method))['loss'] == 'None':
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/step=' + str(config.step_ACI) + '/CQRNWD'
        data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'        
    else: 
        if loss == False:    
            loss_dict = eval('grp.' + eval('grp.' + str(method))['loss'])
            gamma = loss_dict['gamma']
        else:
            loss_dict = eval('grp.' + str(loss))
        data_path_add = '/' + str(eval('grp.' + str(method))['address']) + '/'  + str(loss_dict['loss']) + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/' + str(config.rho) + '/CQRNWD'
        #data_path_add = '/' + 'multi_kernel/'  + str(loss_dict['loss']) + '/\u03b3=' + str(gamma) + '/step=' + str(config.step_ACI) + '/CQRNWD'
        #data_path_detail = data_path + data_path_add + '/' + str(eval('grp.' + str(method))['save_name']) + '.npz'
        data_path_detail = data_path + data_path_add + '/multi_kernel' + '.npz'
    return data_path_detail, data_path_add

def data_integrate_CQRNWDhal(data_path, method, loss, gamma, trial=config.trial):
    cov_temp = np.zeros(trial)
    cov_db_temp = np.zeros([trial, 3])
    cov_db_interval = np.zeros([3, 2])
    alpha_rel = 0.95
    deg_free = trial - 1

    for i in range(trial):
        # get path
        data_path_temp = data_path + '/hal/' + 'trial=' + str(i + 1)
        data_path_detail, _ = get_path_CQRNWD(data_path=data_path_temp, method=method, loss=loss, gamma=gamma)

        result = np.load(data_path_detail)
        
        if i == 0:
            coverage = result['coverage'] / trial
            coverage_all = result['coverage_all'] / trial
            coverage_db = result['box'] / trial
            range_ave = result['range'] / trial
            
        else:
            coverage += result['coverage'] / trial        
            coverage_all += result['coverage_all'] / trial
            coverage_db += result['box'] / trial
            range_ave += result['range'] / trial
            
        cov_db_temp[i] = result['box'][:, -1].reshape(-1) 
        cov = result['coverage']
        if cov.ndim == 0:
            cov_temp[i] = (result['coverage']).reshape(-1)
        else:
            cov_temp[i] = (((result['coverage'])[1] - (result['coverage'])[0]).reshape(-1))[-1]

    cov_ave = st.tmean(cov_temp)
    cov_scale = np.sqrt(st.tvar(cov_temp) / trial)

    for j in range(3):
        cov_ave_db = st.tmean(cov_db_temp[:, j])
        cov_scale_db = np.sqrt(st.tvar(cov_db_temp[:, j]) / trial)
        cov_db_interval[j] = st.t.interval(alpha_rel, deg_free, loc=cov_ave_db, scale=cov_scale_db)
    
    cov_interval = st.t.interval(alpha_rel, deg_free, loc=cov_ave, scale=cov_scale)
    covX = np.sum(coverage_all)/int(len(coverage_all))
    # save
    save_path, save_path_add = get_path_CQRNWD(data_path=data_path, method=method, loss=loss, gamma=gamma)
    data_path = data_path.replace('alpha=0.95', 'alpha=0.95/hal')
    save_path = save_path.replace('alpha=0.95/', 'alpha=0.95/hal/')
    print(save_path)
    mkdir(data_path+save_path_add, exist_ok=True)
    np.savez_compressed(save_path, coverage=covX, coverage_all=coverage_all, coverage_q=coverage, coverage_interval=cov_interval, coverage_db=10 * np.log10(coverage_db), coverage_db_interval=(10 * np.log10(cov_db_interval)), range_ave=range_ave)