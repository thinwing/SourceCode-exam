import numpy as np
import configuration.config as config

#負の外れ値のみが発生する条件です
def outlier_create_lo(input, output_true, noise_real, outlier_type):
    output = output_true + noise_real
    
    output_noise = output
    Iter = config.Iter
    size = int(config.outlier_rate*Iter)
        
    if outlier_type == 'sparse':
        arr = np.random.choice(Iter, size=size, replace=False)
        zero = np.zeros((Iter, 1))
        for s in arr:
            #半正規分布から生成された外れ値がoutlier_rateの確率ぶん発生します
            zero[s] = -1 * np.sqrt(1000) * np.abs(np.random.randn())
        print(zero[s])    
        output = output + zero

    #今回は outlier_type == 'sparse'のみで実験を行ったので，outlier_type == 'impulse'は先行研究者の一ノ瀬さんのプログラムから修正されていません
    #今後outlier_type == 'impulse'で実験を行う際に修正を行っていきたいと考えています
    elif outlier_type == 'impulse':
        sparse_vector = np.zeros([len(input), 1])
        for i in range(len(input)):
            if (i + 1) % 20 == 0:
                sparse_vector[i] = 1
        output = output + (np.sqrt(1000) * np.random.randn(len(input), 1) * sparse_vector)
        
    return output, output_noise

#正の外れ値のみが発生する条件です
def outlier_create_hi(input, output_true, noise_real, outlier_type):
    output = output_true + noise_real
    
    output_noise = output
    Iter = config.Iter
    size = int(config.outlier_rate*Iter)
        
    if outlier_type == 'sparse':
        arr = np.random.choice(Iter, size=size, replace=False)
        zero = np.zeros((Iter, 1))
        for s in arr:
            zero[s] = np.sqrt(1000) * np.abs(np.random.randn())
        print(zero[s])    
        output = output + zero
        
    elif outlier_type == 'impulse':
        sparse_vector = np.zeros([len(input), 1])
        for i in range(len(input)):
            if (i + 1) % 20 == 0:
                sparse_vector[i] = 1
        output = output + (np.sqrt(1000) * np.random.randn(len(input), 1) * sparse_vector)
        
    return output, output_noise

#負と正の外れ値がそれぞれ等角率で発生する条件です
#halはhi and lo
def outlier_create_hal(input, output_true, noise_real, outlier_type):
    output = output_true + noise_real
    
    output_noise = output
    Iter = config.Iter
    size = int(config.outlier_rate*Iter)
        
    if outlier_type == 'sparse':
        arr = np.random.choice(Iter, size=size, replace=False)
        arr1, arr2 = np.array_split(arr, 2, 0)
        zero = np.zeros((Iter, 1))
        print(len(arr1))
        for s in arr1:
            zero[s] =  np.sqrt(1000) * np.abs(np.random.randn())
        for t in arr2:
            zero[t] =  -1 * np.sqrt(1000) * np.abs(np.random.randn())
        print(zero[s])    
        output = output + zero
        
    elif outlier_type == 'impulse':
        sparse_vector = np.zeros([len(input), 1])
        for i in range(len(input)):
            if (i + 1) % 20 == 0:
                sparse_vector[i] = 1
        output = output + (np.sqrt(1000) * np.random.randn(len(input), 1) * sparse_vector)
        
    return output, output_noise