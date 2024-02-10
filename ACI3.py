import numpy as np
from numpy import percentile
from numpy.linalg import lstsq

def runACI3(Y, X, alpha, gamma, tinit, splitSize, updateMethod="Simple", momentumBW=0.95):
    T = len(Y)
    alphaTrajectory = np.zeros(T - tinit)
    adaptErrSeq = np.zeros(T - tinit)
    #noAdaptErrorSeq = np.zeros(T - tinit)
    coverage = 0
    alpha = 1 - alpha
    alphat = alpha
    for t in range(tinit, T):
        trainPoints = np.random.choice(np.arange(t - 1), size=int(round(splitSize * (t - 1))), replace=False)
        calpoints = np.delete(np.arange(t - 1), trainPoints)
        Xtrain = X[trainPoints]
        Ytrain = Y[trainPoints]
        XCal = X[calpoints]
        YCal = Y[calpoints]

        lqrfitUpper = lstsq(np.concatenate([np.ones((Xtrain.shape[0], 1)), Xtrain], axis=1), Ytrain, rcond=None)[0]
        lqrfitLower = lstsq(np.concatenate([np.ones((Xtrain.shape[0], 1)), Xtrain], axis=1), Ytrain, rcond=None)[0]

        predLowForCal = np.dot(np.concatenate([np.ones((XCal.shape[0], 1)), XCal], axis=1), lqrfitLower)
        predUpForCal = np.dot(np.concatenate([np.ones((XCal.shape[0], 1)), XCal], axis=1), lqrfitUpper)
        scores = np.array([max(YCal[i] - predUpForCal[i], predLowForCal[i] - YCal[i]) for i in range(len(YCal))])
        qUp = np.dot(np.array([1] + list(X[t])), lqrfitUpper)
        qLow = np.dot(np.array([1] + list(X[t])), lqrfitLower)
        newScore = max(Y[t] - qUp, qLow - Y[t])

        confQuantNaive = percentile(scores, 100 * (1 - alpha))
        #noAdaptErrorSeq[t - tinit] = int(confQuantNaive < newScore)

        if alphat >= 1:
            adaptErrSeq[t - tinit] = 1
        elif alphat <= 0:
            adaptErrSeq[t - tinit] = 0
        else:
            confQuantAdapt = percentile(scores, 100 * (1 - alphat))
            adaptErrSeq[t - tinit] = int(confQuantAdapt < newScore)

        alphaTrajectory[t - tinit] = alphat

        if updateMethod == "Simple":
            alphat = alphat + gamma * (alpha - adaptErrSeq[t - tinit])
        elif updateMethod == "Momentum":
            w = np.flip(momentumBW ** np.arange(1, t - tinit + 1))
            w = w / np.sum(w)
            alphat = alphat + gamma * (alpha - np.sum(adaptErrSeq[:t - tinit + 1] * w))
        if t >= (T - 1000):
            print(adaptErrSeq[t - tinit])
            coverage = coverage + adaptErrSeq[t - tinit]/1000
        
        print(f"Done {t} time steps")
    low = np.dot(np.concatenate([np.ones((X.shape[0], 1)), X], axis=1), lqrfitLower)
    high = np.dot(np.concatenate([np.ones((X.shape[0], 1)), X], axis=1), lqrfitUpper)
    XX = np.full([len(X), 1], confQuantAdapt)
    lower_n = low.reshape(-1, 1) - XX
    higher_n = high.reshape(-1, 1) + XX
    func_est_final = np.hstack((lower_n, higher_n)).T
    coverage = 1 - coverage
    print(coverage)
    #return alphaTrajectory, adaptErrSeq, noAdaptErrorSeq
    return coverage, X, func_est_final, adaptErrSeq, rangeA