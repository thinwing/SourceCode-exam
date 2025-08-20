import optimize_CQRNWD
from integrate import data_integrate as integrate
from integrate import data_integrate_CQRNWDhal as integrate_CQRNWD
import pandas as pd

import datetime
import configuration.config as config
import configuration.address as address

import numpy as np

# data 

alpha_all = config.alpha_all[config.start:config.limit]

with open('logCQR_hal.txt', 'a') as f:
    f.write('start')
    f.write('\n---------------------------------------------')
            
    with open('logCQR_hal.txt', 'a') as f:
        f.write('\nlo')
        f.write('\n---------------------------------------------')

            #for index_method, method in enumerate(config.methods):
                #'multi_kernel'のみで実験したい場合に使います
        method = 'multi_kernel'
        with open('logCQR_hal.txt', 'a') as f:
            f.write('\nMethod : ' + str(method))

        for index_alpha, alpha in enumerate(alpha_all):
            with open('logCQR_hal.txt', 'a') as f:
                f.write('\n---------------------------------------------')
                f.write('\n' +  str(index_alpha + 1) + ' / ' + str(len(alpha_all)) + ' : ' + str(alpha))
                f.write('\n---------------------------------------------')
                 
 
                file_path = 'path/to/your/file.parquet'

                # Parquetファイルを読み込み、SNRとRSRP列のみを選択
                df = pd.read_parquet(file_path, columns=['SNR', 'RSRP'])

                # 1000行間隔で3000行分のデータを抽出
                # 0行目からスタートして、1000行ごとに3000個の行を取り出す
                sampled_df = df.iloc[::1000].head(3000)

                # 結果を表示
                #print(sampled_df)

                # 必要に応じて、抽出したデータを新しいParquetファイルに保存する
                #sampled_df.to_parquet('path/to/save/sampled_data.parquet')

                
                learn = optimize_CQRNWD.online_learning_hal(observation=observation)
                
                for loss_temp in config.losses:
                    for gamma in config.gamma:
                        loss = eval('address.' + str(loss_temp))
                        loss['gamma'] = gamma
                        learn.learning(loss=loss)
                        #learn.eval(ground_truth=grd_truth)
                        learn.eval()
                        learn.save()
                        now = datetime.datetime.now()
                        with open('logCQR_hal.txt', 'a') as f:
                            f.write('\n' +'gamma = ' + str(gamma))
                            f.write('\n' + '\t' + str(i + 1) + ' / ' + str(config.trial) + ' : ' + str(now))
                            f.write('\n' + '\t\tCoverage rate = ' + str((learn.coverage[1] - learn.coverage[0])[-1]))

                now = datetime.datetime.now()
                with open('logCQR_hal.txt', 'a') as f:
                    f.write('\n' + '\t' + str(i + 1) + ' / ' + str(config.trial) + ' : ' + str(now))
                    f.write('\n' + '\t\tCoverage rate = ' + str((learn.coverage[1] - learn.coverage[0])[-1]))

            if eval('address.' + str(method))['processing'] == 'batch':
                integrate(data_path=learn.data_path_temp, method=str(method), loss=False, gamma=False, trial=config.trial)        

            elif eval('address.' + str(method))['processing'] == 'online':
                for loss_temp in config.losses:
                    if str(loss_temp) == 'pinball':
                        integrate(data_path=learn.data_path_temp, method=str(method), loss=loss_temp, gamma=0, trial=config.trial)
                    else:
                        for gamma in config.gamma:
                            integrate_CQRNWD(data_path=learn.data_path_temp, method=str(method), loss=loss_temp, gamma=gamma, trial=config.trial)
                
        with open('logCQR_hal.txt', 'a') as f:
            f.write('\n---------------------------------------------')
            f.write('END')