import numpy as np
from numpy import percentile
import rpy2.robjects as r2
import rpy2.robjects.numpy2ri as npr
#from rpy2.robjects.packages import importr
import rpy2.robjects.packages as rpackages
from rpy2.robjects import pandas2ri
from algorithms import *
pandas2ri.activate()
import pandas as pd
import configuration.config as config


def runACI4(Y, X, alpha, gamma, tinit, splitSize, data_path):
    T = len(Y)

    #utils = rpackages.importr('utils')
    #if not r2.packages.isinstalled('quantreg'):
         #quantregパッケージをインストールする
        #utils.install_packages('quantreg')
    alphaTrajectory = np.zeros(T - tinit)
    adaptErrSeq = np.zeros(T - tinit)
    #noAdaptErrorSeq = np.zeros(T - tinit)
    coverage = 0
    alpha = 1 - alpha
    alphat = alpha
    rangeA = np.zeros(T - tinit)
    box = np.zeros((3,T - tinit))
    gt_path = data_path
    gt = np.load(gt_path)['func_est']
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

        quantreg = rpackages.importr('quantreg')
        stats = rpackages.importr('stats')
        
        formula = r2.Formula('Ytrain ~ qss(Xtrain, constraint="N")')
        lqrfitUpper = quantreg.rqss(formula, data=r_dataframe, tau=1-alpha/2)
        lqrfitLower = quantreg.rqss(formula, data=r_dataframe, tau=alpha/2)

        #coef_low = stats.coef(lqrfitLower)
        coef_up = stats.coef(lqrfitUpper)
        print(coef_up)
        print(coef_up.shape)
        #predLowForCal = np.dot(np.concatenate([np.ones((XCal.shape[0], 1)), XCal], axis=1), coef_low)
        #predUpForCal = np.dot(np.concatenate([np.ones((XCal.shape[0], 1)), XCal], axis=1), coef_up)
        predLowForCal = np.dot(np.concatenate([np.ones((X[:t].shape[0], 1)), X[:t]], axis=1), stats.coef(lqrfitLower))
        predUpForCal = np.dot(np.concatenate([np.ones((X[:t].shape[0], 1)), X[:t]], axis=1), stats.coef(lqrfitUpper))
        #scores = np.array([max(YCal[i] - predUpForCal[i], predLowForCal[i] - YCal[i]) for i in range(len(YCal))])
        higher = predUpForCal[calpoints]
        lower = predLowForCal[calpoints]
        scores = np.maximum(YCal - higher, lower - YCal)
        #qUp = np.dot(np.array([1] + list(X[t])), coef_up)
        qUp = predUpForCal[-1]
        #qLow = np.dot(np.array([1] + list(X[t])), coef_low)
        qLow = predLowForCal[-1]
        newScore = max(Y[t] - qUp, qLow - Y[t])

        
        if alphat >= 1:
            adaptErrSeq[t - tinit] = 1
        elif alphat <= 0:
            adaptErrSeq[t - tinit] = 0
        else:
            confQuantAdapt = percentile(scores, 100 * (1 - alphat))
            adaptErrSeq[t - tinit] = int(confQuantAdapt < newScore)

        alphaTrajectory[t - tinit] = alphat

        alphat = alphat + gamma * (alpha - adaptErrSeq[t - tinit])
        if t >= (T - 1000):
            print(adaptErrSeq[t - tinit])
            coverage = coverage + adaptErrSeq[t - tinit]/1000
        
        gt_c = gt[:,:t]
        XX = np.full([len(predLowForCal), 1], confQuantAdapt)
        lower_all = predLowForCal.reshape(-1, 1) - XX
        higher_all = predUpForCal.reshape(-1, 1) + XX
        range_X = higher_all -lower_all
        rangeA[t - tinit] = np.sum(range_X)/int(len(range_X))

        func_est_c = np.hstack((lower_all, higher_all)).T
        ACI = {'method':'Kernel', 'variable':config.coherence, 'dict_band':config.dict_band_multi, 'save_name':'multi_kernel', 'processing':'online'}
        range_func_est_ave, coverage_db = error(func_est=func_est_c, gt=gt_c, Iter=len(lower), method = ACI)
        coverage_db = np.array(coverage_db)
        box[:,int(t - tinit)] = coverage_db.flatten() 
        
        print(f"Done {t} time steps")
    
    low = np.dot(np.concatenate([np.ones((X.shape[0], 1)), X], axis=1), stats.coef(lqrfitLower))
    high = np.dot(np.concatenate([np.ones((X.shape[0], 1)), X], axis=1), stats.coef(lqrfitUpper))
    XX = np.full([len(X), 1], confQuantAdapt)
    lower_n = low.reshape(-1, 1) - XX
    higher_n = high.reshape(-1, 1) + XX
    func_est_final = np.hstack((lower_n, higher_n)).T
    coverage = 1 - coverage
    print(coverage)
    #return alphaTrajectory, adaptErrSeq, noAdaptErrorSeq
    return coverage, X, func_est_final, adaptErrSeq, rangeA, box