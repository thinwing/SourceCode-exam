from integrate import data_integrate_hal as integratehal

from integrate import data_integrate_X as integrateX
from integrate import data_integrate_ichi as integrateY
from integrate import data_integrate_Z as integrateZ

from integrate import data_integrate_CQRhal as integrateCQRhal
from integrate import data_integrate_CQRWhal as integrateCQRWhal
from integrate import data_integrate_CQRDhal as integrateCQRDhal
from integrate import data_integrate_CQRNWDhal as integrateCQRNWDhal

from integrate import data_integrate_full as integratefull

from integrate_ACI import data_integratehal as integratehal_ACI
from integrate_ACI import data_integratehal2 as integratehal_ACI2

import datetime
import configuration.config as config
import configuration.graph_config as graph_config
import configuration.address as address

from os import makedirs as mkdir
import numpy as np

for method in config.methods:
    for loss_temp in config.losses:
        for gamma in config.gamma:
            data_path_temp = 'result/text/dim=' + str(config.input_dim) + '/' + str(config.noise_type) + '/' + str(config.outlier_type) + '/outlier_rate=' + str(config.outlier_rate) + '/var_type=' + str(config.var_type)  + '/Iter=' + str(config.Iter) + '/alpha=0.9'
            #data_path_temp = 'result/text/dim=' + str(config.input_dim) + '/' + str(config.noise_type) + '/' + str(config.outlier_type) + '/outlier_rate=' + str(config.outlier_rate) + '/Iter=' + str(config.Iter) + '/alpha=0.9'
            #integratehal_ACI2(data_path=data_path_temp, method=method, loss=config.loss, gamma=config.gamma_default, trial=config.trial)
            #integrateX(data_path=data_path_temp, method=str(method), loss=loss_temp, gamma=gamma, trial=config.trial)
            #integrateY(data_path=data_path_temp, method=str(method), loss=loss_temp, gamma=gamma, trial=config.trial)
            integrateZ(data_path=data_path_temp, method=str(method), loss=loss_temp, gamma=gamma, trial=config.trial)
            
            #data_path_temp = 'result/text/dim=' + str(config.input_dim) + '/' + str(config.noise_type) + '/var_type=' + str(config.var_type) + '/' + str(config.outlier_type) + '/outlier_rate=' + str(config.outlier_rate) + '/Iter=' + str(config.Iter) + '/alpha=' + str(config.alpha_range)
            #integratehal(data_path=data_path_temp, method=str(method), loss=loss_temp, gamma=gamma, trial=config.trial)
            #integratehi(data_path=data_path_temp, method=str(method), loss=loss_temp, gamma=gamma, trial=config.trial)
            #integratelo(data_path=data_path_temp, method=str(method), loss=loss_temp, gamma=gamma, trial=config.trial)
            #integrateCQRWhal(data_path=data_path_temp, method=str(method), loss=loss_temp, gamma=gamma, trial=config.trial)
            #integrateCQRNWDhal(data_path=data_path_temp, method=str(method), loss=loss_temp, gamma=gamma, trial=config.trial)
            #integrateCQRDhal(data_path=data_path_temp, method=str(method), loss=loss_temp, gamma=gamma, trial=config.trial)
            #integrateCQRhi(data_path=data_path_temp, method=str(method), loss=loss_temp, gamma=gamma, trial=config.trial)
            #integrateCQRlo(data_path=data_path_temp, method=str(method), loss=loss_temp, gamma=gamma, trial=config.trial)r
            
#data_path =  'result/text/dim=' + str(config.input_dim) + '/' + str(config.noise_type) + '/' + str(config.outlier_type) + '/outlier_rate=' + str(config.outlier_rate) + '/var_type=' + str(config.var_type)  + '/Iter=' + str(config.Iter) + '/alpha=0.9'

#for _, method in enumerate(config.methods):
    
    
    #integratehi_ACI(data_path=data_path, method=method, loss=config.loss, gamma=config.gamma_default, trial=config.trial)
    #integratelo_ACI(data_path=data_path, method=method, loss=config.loss, gamma=config.gamma_default, trial=config.trial)