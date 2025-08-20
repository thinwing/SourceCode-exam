import numpy as np
from numpy import percentile
import pandas as pd
import statsmodels.api as sm
from algorithms import *
import configuration.config as config

def runACI(Y, X, alpha, gamma, tinit, splitSize):
    T = len(Y)
    print(T)
    alphaTrajectory = np.zeros(T - tinit)
    adaptErrSeq = np.zeros(T - tinit)
    coverage = 0
    alpha = 1 - alpha
    alphat = alpha
    rangeA = np.zeros(T - tinit)
    box = np.zeros((3, T - tinit))
    func_est_c_data = {}

    # 多次元の場合のXのサイズ
    d = X.shape[1]  # Xの次元数
    
    X = sm.add_constant(X)

    for t in range(tinit, T):
        trainPoints = np.random.choice(np.arange(t - 1), size=int(round(splitSize * (t - 1))), replace=False)
        calpoints = np.delete(np.arange(t - 1), trainPoints)
        Xtrain = X.iloc[trainPoints]
        Ytrain = Y.iloc[trainPoints]
        XCal = X.iloc[calpoints]
        YCal = Y.iloc[calpoints]
        X_for_cal = X.iloc[:t]


        # 分位点回帰モデルをフィッティング
        #model_upper = sm.(Ytrain, Xtrain)
        model = sm.QuantReg(Ytrain, Xtrain)
        print(alpha)
        res_upper = model.fit(q=1-alpha/2, max_iter=10000)
        res_lower = model.fit(q=alpha/2, max_iter=10000)

        # 予測値を計算
        predUpForCal = res_upper.predict(X_for_cal)
        predLowForCal = res_lower.predict(X_for_cal)

        higher = predUpForCal[calpoints]
        lower = predLowForCal[calpoints]

        scores = np.maximum(YCal - higher, lower - YCal)
        qUp = predUpForCal.iloc[-1]
        qLow = predLowForCal.iloc[-1]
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

        if t >= (T - 500):
            coverage += adaptErrSeq[t - tinit] / 2500

        XX = np.full([len(predLowForCal), 1], confQuantAdapt)
        lower_all = predLowForCal.values.reshape(-1, 1) - XX
        higher_all = predUpForCal.values.reshape(-1, 1) + XX
        range_X = higher_all - lower_all
        rangeA[t - tinit] = np.sum(range_X) / int(len(range_X))

        func_est_c = np.hstack((lower_all, higher_all)).T
        func_est_c_data[f"time_{t}"] = func_est_c
        ACI = {'method': 'Kernel', 'variable': config.coherence, 'dict_band': config.dict_band_multi, 'save_name': 'multi_kernel', 'processing': 'online'}
        coverage_db = np.zeros(1)
        box[:, int(t - tinit)] = coverage_db.flatten()

        print(f"Done {t} time steps")

    low = res_lower.predict(sm.add_constant(X))
    high = res_upper.predict(sm.add_constant(X))
    XX = np.full([len(X), 1], confQuantAdapt)
    lower_n = low.values.reshape(-1, 1) - XX
    higher_n = high.values.reshape(-1, 1) + XX
    func_est_final = np.hstack((lower_n, higher_n)).T
    coverage = 1 - coverage
    print(coverage)

    return coverage, X, func_est_final, adaptErrSeq, rangeA, box, func_est_c_data
