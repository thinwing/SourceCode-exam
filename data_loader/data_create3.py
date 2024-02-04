import numpy as np
import csv
from itertools import zip_longest

a = np.random.rand()
b = np.random.rand()

def toy_data(input, center):
    bandwidth = np.array([0.1, 0.3])
    output_true = 4 * (a + 0.1) * np.exp((-1) * np.sum((input - center[0]) ** 2, axis=1) / (2 * (bandwidth[0] ** 2))) + 2 * (b + 0.1) * np.exp((-1) * np.sum((input - center[1]) ** 2, axis=1) / (2 * (bandwidth[1] ** 2)))
    output_true = output_true.reshape(-1, 1) 
        
    return output_true

import random

def non_uniform_random():
    # 0から1の範囲でランダムな値を生成
    random_value = random.random()
    # 生成された値を2乗して範囲を広げる
    random_value = random_value ** 2
    return random_value

def generate_unique_data(n):
    data_set = set()
    while len(data_set) < n:
        data_set.add(non_uniform_random())
    return list(data_set)

def dt_create(Iter, input_dim):
    # input : dim 2
    t = 0
    # All point
    while t < 1:
        double = int(Iter/5)
        input_temp = np.random.rand(Iter, input_dim)
        input_temp[-1*double:] **= 2
        input_unique = np.unique(input_temp, axis=0)

        if len(input_temp) == len(input_unique):
            t = 10
            input_train = input_temp
            
        else:
            t = 0 

    if input_dim == 1:
        center = np.array([0.2, 0.6])
    else:
        center = np.random.rand(2, input_dim)

    # output
    output_train = toy_data(input_train, center)
    input_test = input_train

    output_test = output_train

    return input_train, output_train, input_test, output_test

if __name__ == '__main__':
    #for i in range(11, config.trial):
    XX = dt_create(Iter=5000, input_dim=1)[0]
    with open('SEED.csv', 'w') as f:
        writer = csv.writer(f, lineterminator='\n')
        for i in XX:
            writer.writerow([i])