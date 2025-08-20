import numpy as np
from numpy import percentile
import rpy2.robjects as r2
import rpy2.robjects.numpy2ri as npr
import rpy2.robjects.packages as rpackages
from rpy2.robjects import pandas2ri
from algorithms import *
pandas2ri.activate()
import pandas as pd
import configuration.config as config

def runACI(Y, X, alpha, gamma, tinit, splitSize, data_path):
    T = len(Y)
    print('alpha')
    print(alpha)
    alphaTrajectory = np.zeros(T - tinit)
    adaptErrSeq = np.zeros(T - tinit)
    coverage = 0
    alpha = 1 - alpha
    alphat = alpha
    rangeA = np.zeros(T - tinit)
    box = np.zeros((3,T - tinit))
    func_est_c_data = {}

    # 多次元の場合のXのサイズ
    d = X.shape[1]  # Xの次元数
    if d == 1:
        for t in range(tinit, T):
            trainPoints = np.random.choice(np.arange(t - 1), size=int(round(splitSize * (t - 1))), replace=False)
            calpoints = np.delete(np.arange(t - 1), trainPoints)
            
                    
            Xtrain = X[trainPoints]
            Ytrain = Y[trainPoints]
            XCal = X[calpoints]
            YCal = Y[calpoints]
            Ytrain_flat = np.array(Ytrain).flatten()
            Xtrain_flat = np.array(Xtrain).flatten()

            # 1次元に変換したYtrainとXtrainを使用してDataFrameを作成する
            df = pd.DataFrame({'Ytrain': Ytrain_flat, 'Xtrain': Xtrain_flat})
            r_dataframe = pandas2ri.py2rpy(df)

            #トレーニングセットで線形の分位点回帰
            quantreg = rpackages.importr('quantreg')
            stats = rpackages.importr('stats')
            lqrfitUpper = quantreg.rq('Ytrain ~ Xtrain', data=r_dataframe, tau=1-alpha/2)
            lqrfitLower = quantreg.rq('Ytrain ~ Xtrain', data=r_dataframe, tau=alpha/2)

            #print('Yo')
            #print(lqrfitLower)
            #print(X[:t].shape[0])
            #print(np.concatenate([np.ones((X[:t].shape[0], 1)), X[:t]], axis=1))
            
            #predLowForCal = np.dot(np.concatenate([np.ones((XCal.shape[0], 1)), XCal], axis=1), stats.coef(lqrfitLower))
            #predUpForCal = np.dot(np.concatenate([np.ones((XCal.shape[0], 1)), XCal], axis=1), stats.coef(lqrfitUpper))
            
            predLowForCal = np.dot(np.concatenate([np.ones((X[:t].shape[0], 1)), X[:t]], axis=1), stats.coef(lqrfitLower))
            predUpForCal = np.dot(np.concatenate([np.ones((X[:t].shape[0], 1)), X[:t]], axis=1), stats.coef(lqrfitUpper))
            #print(predUpForCal)
            scores = np.array([max(YCal[i] - predUpForCal[i], predLowForCal[i] - YCal[i]) for i in range(len(YCal))])
            #キャリブレーションセット
            higher = predUpForCal[calpoints]
            lower = predLowForCal[calpoints]
            
            #higher = predUpForCal
            #lower = predLowForCal
            #適合性スコア計算
            scores = np.maximum(YCal - higher, lower - YCal)
            #次の時刻のデータを読み取る
            qUp = predUpForCal[-1]
            qLow = predLowForCal[-1]
            newScore = max(Y[t] - qUp, qLow - Y[t])

            #alpha_t更新
            if alphat >= 1:
                adaptErrSeq[t - tinit] = 1
            elif alphat <= 0:
                adaptErrSeq[t - tinit] = 0
            else:
                confQuantAdapt = percentile(scores, 100 * (1 - alphat))
                adaptErrSeq[t - tinit] = int(confQuantAdapt < newScore)

            alphaTrajectory[t - tinit] = alphat

            alphat = alphat + gamma * (alpha - adaptErrSeq[t - tinit])

            #区間幅を計算
            print(float(1-alphat))
            #print(confQuantAdapt)
            XX = np.full([len(predLowForCal), 1], confQuantAdapt)
            lower_all = predLowForCal.reshape(-1, 1) - XX
            higher_all = predUpForCal.reshape(-1, 1) + XX
            range_X = higher_all -lower_all
            rangeA[t - tinit] = np.sum(range_X)/int(len(range_X))

            func_est_c = np.hstack((lower_all, higher_all)).T
            func_est_c_data[f"time_{t}"] = func_est_c
            ACI = {'method':'Kernel', 'variable':config.coherence, 'dict_band':config.dict_band_multi, 'save_name':'multi_kernel', 'processing':'online'}
            coverage_db = np.zeros(1)
            #coverage_db = np.array(coverage_db)
            box[:,int(t - tinit)] = coverage_db.flatten() 
            
            print(f"Done {t} time steps")
        
        low = np.dot(np.concatenate([np.ones((X.shape[0], 1)), X], axis=1), stats.coef(lqrfitLower))
        high = np.dot(np.concatenate([np.ones((X.shape[0], 1)), X], axis=1), stats.coef(lqrfitUpper))
        XX = np.full([len(X), 1], confQuantAdapt)
        lower_n = low.reshape(-1, 1) - XX
        higher_n = high.reshape(-1, 1) + XX
        func_est_final = np.hstack((lower_n, higher_n)).T
        coverage = np.sum(adaptErrSeq)/len(adaptErrSeq)
        coverage = 1 - coverage
        print(coverage)
        return coverage, X, func_est_final, adaptErrSeq, rangeA, box, func_est_c_data
    
    else:
        for t in range(tinit, T):
            trainPoints = np.random.choice(np.arange(t - 1), size=int(round(splitSize * (t - 1))), replace=False)
            calpoints = np.delete(np.arange(t - 1), trainPoints)
            
            Xtrain = X[trainPoints]
            Ytrain = Y[trainPoints]
            XCal = X[calpoints]
            YCal = Y[calpoints]
            zak = len(XCal)
            Ytrain_flat = np.array(Ytrain).flatten()

            # Xtrainを2次元に変換 (trainPoints数, 変数数)にreshape
            Xtrain_flat = Xtrain.reshape(Xtrain.shape[0], -1)

            # 1次元に変換したYtrainとXtrainを使用してDataFrameを作成する
            df = pd.DataFrame({'Ytrain': Ytrain_flat, **{f'Xtrain_{i}': Xtrain_flat[:, i] for i in range(Xtrain_flat.shape[1])}})
            r_dataframe = pandas2ri.py2rpy(df)

            # トレーニングセットで線形の分位点回帰
            quantreg = rpackages.importr('quantreg')
            stats = rpackages.importr('stats')
            formula = 'Ytrain ~ ' + ' + '.join([f'Xtrain_{i}' for i in range(Xtrain_flat.shape[1])])
            lqrfitUpper = quantreg.rq(formula, data=r_dataframe, tau=1-alpha/2)
            lqrfitLower = quantreg.rq(formula, data=r_dataframe, tau=alpha/2)

            # X[:t]を2次元に変換 (t時点, 変数数)にreshape
            X_flat = X[:t].reshape(t, -1)
            #keisansyouryaku
            #zak = len(XCal)
            #X_flat = XCal.reshape(zak, -1)
            X_with_intercept = np.concatenate([np.ones((X_flat.shape[0], 1)), X_flat], axis=1)

            predLowForCal = np.dot(X_with_intercept, stats.coef(lqrfitLower))
            predUpForCal = np.dot(X_with_intercept, stats.coef(lqrfitUpper))

            higher = predUpForCal[calpoints]
            #higher = predUpForCal
            lower = predLowForCal[calpoints]
            #lower = predLowForCal
            scores = np.maximum(YCal - higher, lower - YCal)
            
            qUp = predUpForCal[-1]
            qLow = predLowForCal[-1]
            newScore = max(Y[t] - qUp, qLow - Y[t])

            if alphat >= 1:
                adaptErrSeq[t - tinit] = 0
                confQuantAdapt = np.max(scores)
            elif alphat <= 0:
                adaptErrSeq[t - tinit] = 1
                confQuantAdapt = np.min(scores)
            else:
                confQuantAdapt = np.percentile(scores, 100 * (1 - alphat))
                adaptErrSeq[t - tinit] = int(confQuantAdapt < newScore)

            alphaTrajectory[t - tinit] = alphat

            alphat = alphat + gamma * (alpha - adaptErrSeq[t - tinit])
            
            # 区間幅を計算
            XX = np.full([len(predLowForCal), 1], confQuantAdapt)
            lower_all = predLowForCal.reshape(-1, 1) - XX
            higher_all = predUpForCal.reshape(-1, 1) + XX
            range_X = higher_all - lower_all
            rangeA[t - tinit] = np.sum(range_X) / len(range_X)

            func_est_c = np.hstack((lower_all, higher_all)).T
            func_est_c_data[f"time_{t}"] = func_est_c
            
            ACI = {'method': 'Kernel', 'variable': config.coherence, 'dict_band': config.dict_band_multi, 'save_name': 'multi_kernel', 'processing': 'online'}
            coverage_db = np.zeros(1)
            box[:, int(t - tinit)] = np.array(coverage_db).flatten()

            print(f"Done {t} time steps")

        low = np.dot(np.concatenate([np.ones((X.shape[0], 1)), X.reshape(X.shape[0], -1)], axis=1), stats.coef(lqrfitLower))
        high = np.dot(np.concatenate([np.ones((X.shape[0], 1)), X.reshape(X.shape[0], -1)], axis=1), stats.coef(lqrfitUpper))
        XX = np.full([len(X), 1], confQuantAdapt)
        lower_n = low.reshape(-1, 1) - XX
        higher_n = high.reshape(-1, 1) + XX
        func_est_final = np.hstack((lower_n, higher_n)).T
        coverage = np.sum(adaptErrSeq)/len(adaptErrSeq)

        coverage = 1 - coverage
        return coverage, X, func_est_final, adaptErrSeq, rangeA, box, func_est_c_data
        #return coverage, X, func_est_final, adaptErrSeq, rangeA, box