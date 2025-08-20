import numpy as np

def toy_data(input, center):
    bandwidth = np.array([0.1, 0.3])
    output_true = 4 * (np.random.rand() + 0.1) * np.exp((-1) * np.sum((input - center[0]) ** 2, axis=1) / (2 * (bandwidth[0] ** 2))) + 2 * (np.random.rand() + 0.1) * np.exp((-1) * np.sum((input - center[1]) ** 2, axis=1) / (2 * (bandwidth[1] ** 2)))
    output_true = output_true.reshape(-1, 1) 
        
    return output_true

def dt_create(Iter, input_dim):
    # input : dim 2
    t = 0
    # All point
    while t < 1:
        input_temp = np.random.rand(Iter, input_dim)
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