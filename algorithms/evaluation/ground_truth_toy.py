import numpy as np
import math 
from scipy.stats import norm
import configuration.config as config

def groundandsametoy(output_true_test, noise, tinit, alpha):
    start = tinit + 1
    end = len(output_true_test) + 1
    count_range = int(end - start)
    range_box = np.zeros((count_range))
    z = norm.ppf(alpha[1])
    count = 0
    if config.var_type == 'type1':
        #type1はドンドン増えていく
        #std_dev = 0.5 + (i / (end  - 2)) * (1.5)
        std_dev = [0.5 + (t / (end  - 2)) * 1.5 for t in range(end-1)]
        std_dev = np.array(std_dev, dtype=float).reshape(-1,1)
        
    elif config.var_type == 'type2':
        #type2はドンドン増えてそのあと減っていく
        first_num = len(output_true_test)//2
        second_num = len(output_true_test) - first_num
        #std_dev = 0.5 + (i / (first_num  - 1)) * (1.5)
        std_dev1 = [0.5 + (t / (first_num  - 1)) * 1.5 for t in range(first_num)]
        std_dev2 = [2.0 + (t / (second_num  - 1)) * (-1.5) for t in range(second_num)]
        std_dev = np.concatenate((std_dev1, std_dev2))
        std_dev = np.array(std_dev, dtype=float).reshape(-1,1)

    elif config.var_type == 'type3':
        #type3は次第に減っていく
            std_dev = [2.0 + (t / (end - 2)) * (-1.5) for t in range(end-1)]
            std_dev = np.array(std_dev, dtype=float).reshape(-1,1)

    elif config.var_type == 'type4':
        #type4は急に増える
        first_num = len(output_true_test)//2
        second_num = len(output_true_test) - first_num
        std_dev1 = np.ones((first_num))
        std_dev2 = 2.0 * np.ones((second_num))
        std_dev = np.concatenate((std_dev1, std_dev2))
        std_dev = np.array(std_dev, dtype=float).reshape(-1,1)

    elif config.var_type == 'type5':
        #type5は急に減る
        first_num = 1500
        second_num = len(output_true_test) - first_num
        std_dev1 = np.ones((first_num))
        std_dev2 = 0.5 * np.ones((second_num))
        std_dev = np.concatenate((std_dev1, std_dev2))
        std_dev = np.array(std_dev, dtype=float).reshape(-1,1)

    temp = std_dev * z
    #print(z)
    print(len(std_dev))
    print(len(noise))
    for i in range(start, end):
        noise_gt = np.copy(noise)[i-300:i]
        range_gt = noise_gt* 2 * temp[i-300:i]
        #print(np.size(range_gt))
        range_gt_ave = np.average(range_gt)
        range_box[count] = range_gt_ave
        count += 1
    
    print(range_gt)
    return range_box

def groundandsametoy2(output_true_test, noise, tinit, alpha):
    start = tinit + 1
    end = len(output_true_test) + 1
    count_range = int(end - start)
    range_box = np.zeros((count_range))
    z = norm.ppf(alpha[1])
    count = 0
    print(noise)
    for i in range(start, end):
        if config.var_type == 'type1':
            #type1はドンドン増えていく
            std_dev = 0.5 + (i / (end  - 2)) * (1.5)
            temp = std_dev * z

        elif config.var_type == 'type2':
            #type2はドンドン増えてそのあと減っていく
            first_num = len(output_true_test)//2
            second_num = len(output_true_test) - first_num
            if i < first_num + 1:
                std_dev = 0.5 + (i / (first_num  - 1)) * (1.5)
                temp = std_dev * z
            else:
                std_dev = 2.0 + (i / (second_num  - 1)) * (-1.5)
                temp = std_dev * z

        elif config.var_type == 'type3':
            #type3は次第に減っていく
                std_dev = 2.0 + (i / (end  - 2)) * (-1.5)
                temp = std_dev * z

        elif config.var_type == 'type4':
            #type4は急に増える
            first_num = len(output_true_test)//2
            std_dev = 1.0
            if i > first_num:
                std_dev = 2.0
            temp = std_dev * z

        elif config.var_type == 'type5':
            #type5は急に減る
            first_num = len(output_true_test)//2
            std_dev = 1.0
            if i > first_num:
                std_dev = 0.5
            temp = std_dev * z

        noise_gt = np.copy(noise)[i-300:i]
        range_gt = noise_gt* 2 * temp
        #range_gt = np.copy(noise) * 2 * temp
        range_gt_ave = np.average(range_gt)
        range_box[count] = range_gt_ave
        count += 1
    
    return range_box






def groundandsamebotu(output_true_test, output_test,  tinit, alpha):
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