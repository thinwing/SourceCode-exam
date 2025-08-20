from graph_package import *
import numpy as np
from configuration import config
from configuration import address
from configuration import graph_config as grp



class _graph():
    def __init__(self, input_dim=config.input_dim, noise_type=config.noise_type, outlier_type=config.outlier_type, outlier_rate=config.outlier_rate_single, Iter=config.Iter):
        self.data_path = 'result/text/dim=' + str(input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) +'/outlier_rate=' + str(outlier_rate) +  '/Iter=' + str(Iter)
        print(self.data_path) 

    def bo_figure(self, list, alpha, trial=config.trial):
        # batch and online
        # batch and onlineは一ノ瀬さんの名残で，今はオンライン処理の手法のみです
        #for trial_temp in range(trial):
        # config.trialでは画像の量が多すぎる，1まいだけでいいという時は↓のコードでtrialを指定しましょう
        trial = 0
        data_path = self.data_path + '/alpha=' + str(alpha) + '/trial=' + str(trial + 1)
        fighal4(data_path=data_path,trial = trial, list=list)
        #fighi(data_path=data_path, trial = trial_temp, list=list)
        #figlo(data_path=data_path, trial = trial_temp, list=list)
                    
    def o_time_coverage(self, loss_list, alpha, method='single_kernel'):
        #time_coveragehi(data_path=self.data_path, loss_list=loss_list, method='single_kernel', alpha=alpha)
        #time_rangehi(data_path=self.data_path, loss_list=loss_list, method='single_kernel', alpha=alpha)
        
        #time_coveragelo(data_path=self.data_path, loss_list=loss_list, method='single_kernel', alpha=alpha)
        #time_rangelo(data_path=self.data_path, loss_list=loss_list, method='single_kernel', alpha=alpha)

        #time_coveragehal2(data_path=self.data_path, loss_list=loss_list, method='single_kernel', alpha=alpha)
        #time_rangehal2(data_path=self.data_path, loss_list=loss_list, method='single_kernel', alpha=alpha)

        #time_coverageX(data_path=self.data_path, loss_list=loss_list, method='multi_kernel', alpha=alpha)
        #time_coverageX2(data_path=self.data_path, loss_list=loss_list, method='multi_kernel', alpha=alpha)
        time_coverageX3(data_path=self.data_path, loss_list=loss_list, method='multi_kernel', alpha=alpha)
        #time_coverageXlog(data_path=self.data_path, loss_list=loss_list, method='multi_kernel', alpha=alpha)
        #time_coveragehalX2(data_path=self.data_path, loss_list=loss_list, method='multi_kernel', alpha=alpha)
        #time_coveragehalX3(data_path=self.data_path, loss_list=loss_list, method='multi_kernel', alpha=alpha)
        #time_coveragehalX4(data_path=self.data_path, loss_list=loss_list, method='multi_kernel', alpha=alpha)
        #time_rangeX(data_path=self.data_path, loss_list=loss_list, method='multi_kernel', alpha=alpha)

if __name__ == '__main__':
    gr = _graph()
    
    #gr.bo_figure(list=grp.list_graph, alpha=0.9)

    gr.o_time_coverage(loss_list=grp.loss_list, alpha=config.alpha_range, method=grp.list_graph_online)