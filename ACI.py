import numpy as np
import algorithms.batch.QRNeuralNetwork
import configuration.config as config
import tensorflow as tf
import algorithms.evaluation.coverage
from algorithms.batch.QuantileRandomForest import QRF
from algorithms import *

def runACI(output, input, alpha, alpha_range, step, tinit, splitSize, data_path):
    T = len(output)    
    alpha = alpha.T
    alphaTrajectory = np.zeros(T - tinit)
    adaptErrSeq = np.zeros(T - tinit)
    rangeA = np.zeros(T - tinit)
    alphat = alpha_range
    coverage = 0.0
    box = np.zeros((3,T - tinit))
    data_path_gt = data_path
    gt = np.load(data_path_gt)['func_est']
    for t in range(tinit, T):
        print(f"Done {t} time steps")
        trainPoints = np.random.choice(np.arange(t - 1), size=int(splitSize * (t - 1)), replace=False)
        calpoints = np.delete(np.arange(t - 1), trainPoints)
        Xtrain = input[trainPoints, :]
        Ytrain = output[trainPoints]
        XCal = input[calpoints, :]
        YCal = output[calpoints]

        # Fit quantile regression on the training set
        
        #QR = algorithms.batch.QRNeuralNetwork.QRNN(alpha=alpha, input_train=Xtrain, output_train=Ytrain)
        #QR.__init__(alpha=alpha, input_train=Xtrain, output_train=Ytrain)
        #QR.pre_learning()
        #low = QR.predict(input_test=XCal)[0]
        #high = QR.predict(input_test=XCal)[1]
        XCal_t = np.vstack((XCal, input[t]))
        YCal_t = np.vstack((YCal, output[t]))
        QR = QRF(alpha=alpha, input_train=Xtrain, output_train=Ytrain)
        QR.pre_learning()
        QRcal = QR.predict(input_test=XCal_t, num_split=config.num_split, num_estimator=config.num_estimator, max_depth=config.max_depth)
        
        lowX = QRcal[0,-1]
        highX =  QRcal[1,-1]
        
        lowC = QRcal[0]
        low = np.delete(lowC, -1)
        highC = QRcal[1]
        high = np.delete(highC, -1)
        lower = low.reshape(-1, 1)
        higher = high.reshape(-1, 1)
        length = higher - lower    
        scores = np.maximum(YCal - higher, lower - YCal)
        #コンフォーマル予測
        if alphat >= 1:
            confQuantAdapt = max(scores)
        elif alphat <= 0:
            confQuantAdapt = min(scores)
        else:
            confQuantAdapt = np.percentile(scores, alphat * 100)
        X = np.full([len(scores), 1], confQuantAdapt)
        higher = higher + X.reshape(-1, 1)
        lower = lower - X.reshape(-1, 1)
        scores = np.maximum(YCal - higher, lower - YCal)

        #lqrfitUpper = model.fit(q=1 - alpa / 2)
        #lqrfitLower = model.fit(q=alpa / 2)
        #Up_Array=np.vstack((lqrfitUpper.params, lqrfitUpper.params))
        #Low_Array=np.vstack((lqrfitLower.params, lqrfitLower.params))
        #onesA = np.array(np.ones(XCal.shape[0]))
        #ones = onesA.reshape(-1, 1)

        # Compute conformity score on the calibration set
        #predLowForCal = np.dot(np.hstack((ones, XCal)), Up_Array)
        #predUpForCal = np.dot(np.hstack((ones, XCal)), Low_Array)
        #scores = np.maximum(YCal - higher, lower - YCal)

        lower_n = lowX.reshape(-1, 1) - confQuantAdapt
        higher_n = highX.reshape(-1, 1) + confQuantAdapt
        newScore = max(output[t] - higher_n, lower_n - output[t])
    
        if alphat >= 1:
            adaptErrSeq[t - tinit] = 0
        elif alphat <= 0:
            adaptErrSeq[t - tinit] = 1
        else:
            confQuantAdapt = np.percentile(scores, alphat * 100)
            adaptErrSeq[t - tinit] = int(confQuantAdapt < newScore)

        alphaTrajectory[t - tinit] = alphat
        
        rangeA[t - tinit] = np.sum(length)/len(length) + 2*confQuantAdapt
        alphat += step * (adaptErrSeq[t - tinit] - 1 + alpha_range)

        gt_c = gt[:,calpoints]
        func_est_c = np.hstack((lower, higher)).T
        ACI = {'method':'Kernel', 'variable':config.coherence, 'dict_band':config.dict_band_multi, 'save_name':'multi_kernel', 'processing':'online'}
        range_func_est_ave, coverage_db = error(func_est=func_est_c, gt=gt_c, Iter=len(lower), method = ACI)
        coverage_db = np.array(coverage_db)
        box[:,int(t - tinit)] = coverage_db.flatten()

        if t >= (T - 1000):
            print(adaptErrSeq[t - tinit])
            coverage = coverage + adaptErrSeq[t - tinit]/1000
        #covlen = (np.where((scores <= 0), 1, 0))
        #print(t)
        #print(covlen)
        #Covrate = (np.sum(covlen) + int(newScore <= 0))/(t - len(trainPoints))
    
    final = QR.predict(input_test=input, num_split=config.num_split, num_estimator=config.num_estimator, max_depth=config.max_depth)
    low = final[0]
    high = final[1]
    XX = np.full([len(input), 1], confQuantAdapt)
    lower_n = low.reshape(-1, 1) - XX
    higher_n = high.reshape(-1, 1) + XX
    func_est_final = np.hstack((lower_n, higher_n)).T
    coverage = 1 - coverage

    return coverage, X, func_est_final, adaptErrSeq, rangeA, box