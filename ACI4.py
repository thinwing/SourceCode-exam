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


def runACI(Y, X, alpha, gamma, tinit, splitSize):
    T = len(Y)
    alphaTrajectory = np.zeros(T - tinit)
    adaptErrSeq = np.zeros(T - tinit)
    coverage = 0
    alpha = 1 - alpha
    alphat = alpha
    rangeA = np.zeros(T - tinit)
    box = np.zeros((3, T - tinit))
    
    # 多次元の場合のXのサイズ
    d = X.shape[1]  # Xの次元数
    
    for t in range(tinit, T):
        trainPoints = np.random.choice(np.arange(t - 1), size=int(round(splitSize * (t - 1))), replace=False)
        calpoints = np.delete(np.arange(t - 1), trainPoints)
        Xtrain = X.iloc[trainPoints]
        Ytrain = Y.iloc[trainPoints]
        XCal = X.iloc[calpoints]
        YCal = Y.iloc[calpoints]
        Ytrain_flat = np.array(Ytrain).flatten()

        # DataFrameを作成
        df = pd.DataFrame(np.hstack([Ytrain_flat.reshape(-1, 1), Xtrain]), columns=['Ytrain'] + [f'Xtrain{i}' for i in range(d)])
        
        # 相関が高い列を除外する
        corr_matrix = df.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
        df = df.drop(columns=to_drop)
        
        # Rの式を更新
        remaining_columns = [col for col in df.columns if col != 'Ytrain']
        formula = 'Ytrain ~ ' + ' + '.join(remaining_columns)
        
        r_dataframe = pandas2ri.py2rpy(df)
        
        # トレーニングセットで線形の分位点回帰
        quantreg = rpackages.importr('quantreg')
        stats = rpackages.importr('stats')
        formula = 'Ytrain ~ ' + ' + '.join([f'Xtrain{i}' for i in range(d)])
        lqrfitUpper = quantreg.rq(formula, data=r_dataframe, tau=1-alpha/2)
        lqrfitLower = quantreg.rq(formula, data=r_dataframe, tau=alpha/2)
     
        X_concat = np.concatenate([np.ones((X[:t].shape[0], 1)), X[:t]], axis=1)
        predLowForCal = np.dot(X_concat, stats.coef(lqrfitLower))
        predUpForCal = np.dot(X_concat, stats.coef(lqrfitUpper))
        print(predUpForCal)

        higher = predUpForCal[calpoints]
        lower = predLowForCal[calpoints]
        
        scores = np.maximum(YCal - higher, lower - YCal)
        
        qUp = predUpForCal[-1]
        qLow = predLowForCal[-1]
        newScore = max(Y[t] - qUp, qLow - Y[t])

        # alpha_t更新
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
            coverage = coverage + adaptErrSeq[t - tinit] / 1000

        # 区間幅を計算
        print(float(1 - alphat))
        print(confQuantAdapt)
        XX = np.full([len(predLowForCal), 1], confQuantAdapt)
        lower_all = predLowForCal.reshape(-1, 1) - XX
        higher_all = predUpForCal.reshape(-1, 1) + XX
        range_X = higher_all - lower_all
        rangeA[t - tinit] = np.sum(range_X) / int(len(range_X))

        func_est_c = np.hstack((lower_all, higher_all)).T
        ACI = {'method': 'Kernel', 'variable': config.coherence, 'dict_band': config.dict_band_multi, 'save_name': 'multi_kernel', 'processing': 'online'}
        range_func_est_ave, coverage_db = error(func_est=func_est_c, Iter=len(lower), method=ACI)
        coverage_db = np.array(coverage_db)
        box[:, int(t - tinit)] = coverage_db.flatten()

        print(f"Done {t} time steps")

    low = np.dot(np.concatenate([np.ones((X.shape[0], 1)), X], axis=1), stats.coef(lqrfitLower))
    high = np.dot(np.concatenate([np.ones((X.shape[0], 1)), X], axis=1), stats.coef(lqrfitUpper))
    XX = np.full([len(X), 1], confQuantAdapt)
    lower_n = low.reshape(-1, 1) - XX
    higher_n = high.reshape(-1, 1) + XX
    func_est_final = np.hstack((lower_n, higher_n)).T
    coverage = 1 - coverage
    print(coverage)
    
    return coverage, X, func_est_final, adaptErrSeq, rangeA, box
