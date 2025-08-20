import numpy as np
import math 
from scipy.stats import norm
import configuration.config as config

def groundandsame(output_true_test, output_test, noise, tinit, alpha):
    start = tinit + 1
    end = len(output_true_test) + 1
    count_range = int(end - start)
    range_box = np.zeros((count_range))
    z = norm.ppf(alpha[1])
    count = 0.0
    for i in range(start, end):
        if config.var_type == 'type1':
            #type1はドンドン増えていく
            std_dev = [0.5 + (i / (end  - 2)) * (1.5)]
            temp = std_dev * z

        elif config.var_type == 'type2':
            #type2はドンドン増えてそのあと減っていく
            first_num = len(input)//2
            second_num = len(input) - first_num
            if i < first_num + 1:
                std_dev = [0.5 + (i / (first_num  - 2)) * (1.5)]
                temp = std_dev * z
            else:
                std_dev = [2.0 + (i / (first_num  - 2)) * (-1.5)]
                temp = std_dev * z

        elif config.var_type == 'type3':
            #type3は次第に減っていく
                std_dev = [2.0 + (i / (first_num  - 2)) * (-1.5)]
                temp = std_dev * z

        elif config.var_type == 'type4':
            #type4は急に増える
            first_num = len(input)//2
            if i > first_num:
                std_dev = 2.0
                temp = std_dev * z

        elif config.var_type == 'type5':
            #type5は急に減る
            first_num = len(input)//2
            if i > first_num:
                std_dev = 0.5
                temp = std_dev * z

        range_gt = np.copy(noise) * 2 * temp
        range_gt_ave = np.average(range_gt)
        range_box[count] = range_gt_ave
        count += 1
    
    return range_box