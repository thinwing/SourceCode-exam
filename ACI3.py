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
from scipy.optimize import minimize


def runACI(Y, X, alpha, gamma, tinit, splitSize):
    T = len(Y)
    alphaTrajectory = np.zeros(T - tinit)
    adaptErrSeq = np.zeros(T - tinit)
    coverage = 0
    alpha = 1 - alpha
    alphat = alpha
    rangeA = np.zeros(T - tinit)
    box = np.zeros((3,T - tinit))
    for t in range(tinit, T):
        trainPoints = np.random.choice(np.arange(t - 1), size=int(round(splitSize * (t - 1))), replace=False)
        calpoints = np.delete(np.arange(t - 1), trainPoints)
        Xtrain = X.iloc[trainPoints,:]
        print(Xtrain)
        Ytrain = Y.iloc[trainPoints]
        XCal = X.iloc[calpoints,:]
        YCal = Y.iloc[calpoints]
        Ytrain_flat = np.array(Ytrain).flatten()
        Xtrain_flat = np.array(Xtrain).flatten()

        lqrfit_upper = minimize_quantile_loss(Xtrain, Ytrain, 1 - alpha / 2)
        lqrfit_lower = minimize_quantile_loss(Xtrain, Ytrain, alpha / 2)

        # Compute conformity score on calibration set and on new data example
        pred_low_for_cal = np.dot(np.hstack((np.ones((XCal.shape[0], 1)), XCal)), lqrfit_lower.x)
        pred_up_for_cal = np.dot(np.hstack((np.ones((XCal.shape[0], 1)), XCal)), lqrfit_upper.x)
        scores = np.maximum(YCal - pred_up_for_cal, pred_low_for_cal - YCal)
        q_up = np.sum(lqrfit_upper.x * np.hstack((1, X[t])))
        q_low = np.sum(lqrfit_lower.x * np.hstack((1, X[t])))        #scores = np.array([max(YCal[i] - predUpForCal[i], predLowForCal[i] - YCal[i]) for i in range(len(YCal))])
        #キャリブレーションセット
        higher = pred_up_for_cal[calpoints]
        lower = pred_low_for_cal[calpoints]
        #適合性スコア計算
        scores = np.maximum(YCal - higher, lower - YCal)
        #次の時刻のデータを読み取る
        qUp = pred_up_for_cal[-1]
        qLow = pred_low_for_cal[-1]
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
        if t >= (T - 1000):
            print(adaptErrSeq[t - tinit])
            coverage = coverage + adaptErrSeq[t - tinit]/1000
        
        #区間幅を計算
        print(float(1-alphat))
        print(confQuantAdapt)
        XX = np.full([len(pred_low_for_cal), 1], confQuantAdapt)
        lower_all = pred_low_for_cal.reshape(-1, 1) - XX
        higher_all = pred_up_for_cal.reshape(-1, 1) + XX
        range_X = higher_all -lower_all
        rangeA[t - tinit] = np.sum(range_X)/int(len(range_X))

        func_est_c = np.hstack((lower_all, higher_all)).T
        ACI = {'method':'Kernel', 'variable':config.coherence, 'dict_band':config.dict_band_multi, 'save_name':'multi_kernel', 'processing':'online'}
        range_func_est_ave, coverage_db = error(func_est=func_est_c, Iter=len(lower), method = ACI)
        coverage_db = np.array(coverage_db)
        box[:,int(t - tinit)] = coverage_db.flatten() 
        
        print(f"Done {t} time steps")
    
    low = np.dot(np.concatenate([np.ones((X.shape[0], 1)), X], axis=1), lqrfit_lower.x)
    high = np.dot(np.concatenate([np.ones((X.shape[0], 1)), X], axis=1), lqrfit_upper.x)
    XX = np.full([len(X), 1], confQuantAdapt)
    lower_n = low.reshape(-1, 1) - XX
    higher_n = high.reshape(-1, 1) + XX
    func_est_final = np.hstack((lower_n, higher_n)).T
    coverage = 1 - coverage
    print(coverage)
    return coverage, X, func_est_final, adaptErrSeq, rangeA, box

def minimize_quantile_loss(X, Y, tau):
    def quantile_loss(params):
        residuals = Y - np.dot(X, params)
        return np.mean(np.maximum(tau * residuals, (tau - 1) * residuals))
    
    result = minimize(quantile_loss, x0=np.zeros(X.shape[1]), method='Nelder-Mead')
    return result