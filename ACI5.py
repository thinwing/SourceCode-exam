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
import statsmodels.api as sm

def runACI5(Y, X, alpha, gamma, tinit, splitSize, data_path):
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
        print(calpoints)
        Ytrain_flat = np.array(Ytrain).flatten()
        Xtrain_flat = np.array(Xtrain).flatten()

        print(t)
        XCal_t = X[:t]

        # 1次元に変換したYtrainとXtrainを使用してDataFrameを作成する
        formula = 'Ytrain ~ bs(Xtrain, df=4)'
        quant_mod = sm.QuantReg.from_formula(formula, data={'X': Xtrain, 'Y': Ytrain})
        
        quant_up = quant_mod.fit(q=0.975)
        quant_low = quant_mod.fit(q=0.025)
        
        #lqrfitUpper = quant_up.predict(exog=dict(X=XCal_t))
        lqrfitUpper = quant_up.predict(exog={'X': XCal_t})

        lqrfitLower = quant_low.predict(exog={'X': XCal_t})

        print(lqrfitUpper)
        print(lqrfitUpper.shape)
        
        higher = lqrfitUpper[calpoints]
        lower = lqrfitLower[calpoints]
        scores = np.maximum(YCal - higher, lower - YCal)
        #qUp = np.dot(np.array([1] + list(X[t])), coef_up)
        qUp = lqrfitUpper[-1]
        #qLow = np.dot(np.array([1] + list(X[t])), coef_low)
        qLow = lqrfitLower[-1]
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
        XX = np.full([len(lqrfitUpper), 1], confQuantAdapt)
        lower_all = lqrfitLower.reshape(-1, 1) - XX
        higher_all = lqrfitUpper.reshape(-1, 1) + XX
        range_X = higher_all -lower_all
        rangeA[t - tinit] = np.sum(range_X)/int(len(range_X))

        func_est_c = np.hstack((lower_all, higher_all)).T
        ACI = {'method':'Kernel', 'variable':config.coherence, 'dict_band':config.dict_band_multi, 'save_name':'multi_kernel', 'processing':'online'}
        range_func_est_ave, coverage_db = error(func_est=func_est_c, gt=gt_c, Iter=len(lower), method = ACI)
        coverage_db = np.array(coverage_db)
        box[:,int(t - tinit)] = coverage_db.flatten() 
        
        print(f"Done {t} time steps")
    
    high = quant_up.predict(exog=dict(X=X))
    low = quant_low.predict(exog=dict(X=X))
    XX = np.full([len(X), 1], confQuantAdapt)
    lower_n = low.reshape(-1, 1) - XX
    higher_n = high.reshape(-1, 1) + XX
    func_est_final = np.hstack((lower_n, higher_n)).T
    coverage = 1 - coverage
    print(coverage)
    #return alphaTrajectory, adaptErrSeq, noAdaptErrorSeq
    return coverage, X, func_est_final, adaptErrSeq, rangeA, box