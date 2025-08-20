import optimize_f
import optimize
from integrate import data_integrate_hal as integrate

import datetime
import configuration.config as config
import configuration.address as address
import numpy as np

# data 

alpha_all = config.alpha_all[config.start:config.limit]

with open('log_hal.txt', 'a') as f:
    f.write('start')
    f.write('\n---------------------------------------------')


            
for noise_type in config.noise_types:
    for outlier_type in config.outlier_types:
        #for outlier_rate in config.outlier_rate:
            outlier_rate = config.outlier_rate
            with open('log_hal.txt', 'a') as f:
                f.write('\nhal')
                f.write('\n' + 'noise_type : ' + str(noise_type))
                f.write('\noutlier_type : ' + str(outlier_type))
                f.write('\noutlier_rate : ' + str(outlier_rate))
                f.write('\n---------------------------------------------')

            for index_method, method in enumerate(config.methods):
                #method = 'multi_kernel'
                with open('log_hal.txt', 'a') as f:
                    f.write('\nMethod : ' + str(method))

                for index_alpha, alpha in enumerate(alpha_all):
                    with open('log_hal.txt', 'a') as f:
                        f.write('\n---------------------------------------------')
                        f.write('\n' +  str(index_alpha + 1) + ' / ' + str(len(alpha_all)) + ' : ' + str(alpha))
                        f.write('\n---------------------------------------------')

                    for i in range(config.trial):
                        data_path = 'exp_data/' + 'dim=' + str(config.input_dim) + '/' + str(noise_type) + '/' + str(outlier_type) + '/outlier_rate=' + str(outlier_rate) + '/Iter=' + str(config.Iter) + '/trial=' + str(i+1) + '/hal/' 
                        observation = np.load(data_path + 'outlier.npz')
                        noise = np.load(data_path + 'noise.npz')
                        data = np.load(data_path + 'data.npz')
                        
                        if eval('address.' + str(method))['processing'] == 'batch':
                            learn = optimize_f.batch_learning(observation=observation, noise=noise, data=data, alpha=alpha, method=eval('address.' + str(method)), trial=i+1, outlier_rate=outlier_rate)
                            grd_truth = optimize_f.gt(data_path=learn.data_path, observation=observation, noise=noise, data=data, alpha=alpha)
                            learn.pre_learning()
                            learn.learning()
                            learn.eval(ground_truth=grd_truth)
                            learn.save()
                            
                        elif eval('address.' + str(method))['processing'] == 'online':
                            learn = optimize_f.online_learning_hal(observation=observation, noise=noise, data=data, alpha=alpha, method=eval('address.' + str(method)), trial=i+1, outlier_rate=outlier_rate)
                            grd_truth = optimize_f.gt(data_path=learn.data_path, observation=observation, noise=noise, data=data, alpha=alpha)
                            learn.pre_learning()
                            for loss_temp in config.losses:
                                if str(loss_temp) == 'pinball':
                                    loss = eval('address.' + str(loss_temp))
                                    loss['gamma'] = 0
                                    learn.learning(loss=loss)
                                    learn.eval(ground_truth=grd_truth)
                                    learn.save()
                                    
                                else:
                                    for gamma in config.gamma:
                                        loss = eval('address.' + str(loss_temp))
                                        loss['gamma'] = gamma
                                        learn.learning(loss=loss)
                                        learn.eval(ground_truth=grd_truth)
                                        learn.save()
                                        now = datetime.datetime.now()
                                        with open('log_hal.txt', 'a') as f:
                                            f.write('\n' +'gamma = ' + str(gamma))
                                            f.write('\n' + '\t' + str(i + 1) + ' / ' + str(config.trial) + ' : ' + str(now))
                                            #カバレッジレートが上限と下限で分かれていたころの名残です
                                            #基本は上の文が実行されます
                                            if isinstance(learn.coverage, float):
                                                f.write('\n' + '\t\tCoverage rate = ' + str((learn.coverage)))
                                            else:
                                                f.write('\n' + '\t\tCoverage rate = ' + str((learn.coverage[1] - learn.coverage[0])[-1]))
                        else:
                            print('ERROR: You should choose a method correctly.')
                        
                    if eval('address.' + str(method))['processing'] == 'batch':
                        integrate(data_path=learn.data_path_temp, method=str(method), loss=False, gamma=False, trial=config.trial)        
        
                    elif eval('address.' + str(method))['processing'] == 'online':
                        for loss_temp in config.losses:
                            if str(loss_temp) == 'pinball':
                                integrate(data_path=learn.data_path_temp, method=str(method), loss=loss_temp, gamma=0, trial=config.trial)
                            else:
                                for gamma in config.gamma:
                                    integrate(data_path=learn.data_path_temp, method=str(method), loss=loss_temp, gamma=gamma, trial=config.trial)

                with open('log_hal.txt', 'a') as f:
                    f.write('\n---------------------------------------------')
                    f.write('END')