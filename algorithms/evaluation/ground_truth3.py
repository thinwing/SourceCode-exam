import numpy as np
import math 
from scipy.stats import norm

def groundsame(output_true_test, output_test, alpha):
    temp = norm.ppf(alpha[1])
    alpha_range = alpha[1] - alpha[0]
    base = 0.001
    clock = 0
    range = 0

    lower = output_true_test
    upper = output_true_test
    
    while clock < 10:
        range += base * 2
        upper = upper + base
        lower = lower - base

        coverage_temp = np.where((upper >= output_test) & (lower <= output_test), 1, 0)
        coverage = np.sum(coverage_temp) / len(coverage_temp)

        if coverage >= alpha_range:
            clock = 10000 

    same_range = np.ones([len(output_test)]) * range
     
    sr = np.vstack((lower.T, upper.T)) 

    return sr