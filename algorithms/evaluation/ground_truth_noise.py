import numpy as np
import math 
from scipy.stats import norm

def groundandsametoy(output_true_test, output_test, noise, tinit, alpha):
    start = tinit + 1
    end = len(output_true_test) + 1
    count_range = int(end - start)
    range_box = np.zeros((count_range))
    count = 0
    alpha_range = alpha[1] - alpha[0]
    for i in range(start, end):
        base = 0.001
        clock = 0
        funcrange = 0

        lower = output_true_test[i-300:i]
        upper = output_true_test[i-300:i]
        
        while clock < 10:
            funcrange += base * 2
            upper = upper + base
            lower = lower - base

            coverage_temp = np.where((upper >= output_test[i-300:i]) & (lower <= output_test[i-300:i]), 1, 0)
            coverage = np.sum(coverage_temp) / len(coverage_temp)

            if coverage >= alpha_range:
                clock = 10000 
        range_box[count] = funcrange   
        count += 1
            
    return range_box