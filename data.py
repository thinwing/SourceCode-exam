import numpy as np
from data_loader import *
from os import makedirs as mkdir
import configuration.config as config

data_path = 'None'

def dtlo(data_path=data_path, Iter=config.Iter, input_dim=config.input_dim, noise_type=config.noise_type, outlier_type=config.outlier_type, outlier_rate=config.outlier_rate):
    data_path += '/lo'
    mkdir(data_path, exist_ok=True)
    data_path += '/'
    # data create > save as npz file
    input_train, output_true_train, input_test, output_true_test = dt_data(Iter=Iter, input_dim=input_dim)
    
    np.savez_compressed(data_path + 'data.npz', input_train=input_train, output_true_train=output_true_train, input_test=input_test, output_true_test=output_true_test)
     
    # noise create > save as npz file
    # outlier create > save as npz file
    
    noise_train, noise_real_train = dt_noise(input=input_train, noise_type=noise_type)
    # Frozen
    noise_test = noise_train
    noise_real_test = noise_real_train 
    
    np.savez_compressed(data_path + 'noise.npz', noise_train=noise_train, noise_real_train=noise_real_train, noise_test=noise_test, noise_real_test=noise_real_test, noise_type=noise_type)
 
    output_train, output_train_noise = dt_outlierlo(input=input_train, output_true=output_true_train, noise_real=noise_real_train, outlier_type=outlier_type)
    # Frozen
    output_test = output_train
    output_test_noise = output_train_noise
    
    np.savez_compressed(data_path + 'outlier.npz', output_train=output_train, output_test=output_test, output_train_noise=output_train_noise, output_test_noise=output_test_noise, outlier_type=outlier_type)

def dthi(data_path=data_path, Iter=config.Iter, input_dim=config.input_dim, noise_type=config.noise_type, outlier_type=config.outlier_type, outlier_rate=config.outlier_rate):
    data_path += '/hi'
    mkdir(data_path, exist_ok=True)
    data_path += '/'
    # data create > save as npz file
    input_train, output_true_train, input_test, output_true_test = dt_data(Iter=Iter, input_dim=input_dim)
    
    np.savez_compressed(data_path + 'data.npz', input_train=input_train, output_true_train=output_true_train, input_test=input_test, output_true_test=output_true_test)
     
    # noise create > save as npz file
    # outlier create > save as npz file
    
    noise_train, noise_real_train = dt_noise(input=input_train, noise_type=noise_type)
    # Frozen
    noise_test = noise_train
    noise_real_test = noise_real_train 
    
    np.savez_compressed(data_path + 'noise.npz', noise_train=noise_train, noise_real_train=noise_real_train, noise_test=noise_test, noise_real_test=noise_real_test, noise_type=noise_type)
 
    output_train, output_train_noise = dt_outlierhi(input=input_train, output_true=output_true_train, noise_real=noise_real_train, outlier_type=outlier_type)
    # Frozen
    output_test = output_train
    output_test_noise = output_train_noise
    
    np.savez_compressed(data_path + 'outlier.npz', output_train=output_train, output_test=output_test, output_train_noise=output_train_noise, output_test_noise=output_test_noise, outlier_type=outlier_type)

def dthal(data_path=data_path, Iter=config.Iter, input_dim=config.input_dim, noise_type=config.noise_type, outlier_type=config.outlier_type, outlier_rate=config.outlier_rate):
    data_path += '/hal'
    mkdir(data_path, exist_ok=True)
    data_path += '/'
    # data create > save as npz file
    input_train, output_true_train, input_test, output_true_test = dt_data(Iter=Iter, input_dim=input_dim)
    
    np.savez_compressed(data_path + 'data.npz', input_train=input_train, output_true_train=output_true_train, input_test=input_test, output_true_test=output_true_test)
     
    # noise create > save as npz file
    # outlier create > save as npz file
    
    noise_train, noise_real_train = dt_noise(input=input_train, noise_type=noise_type)
    # Frozen
    noise_test = noise_train
    noise_real_test = noise_real_train 
    
    np.savez_compressed(data_path + 'noise.npz', noise_train=noise_train, noise_real_train=noise_real_train, noise_test=noise_test, noise_real_test=noise_real_test, noise_type=noise_type)
 
    output_train, output_train_noise = dt_outlierhal(input=input_train, output_true=output_true_train, noise_real=noise_real_train, outlier_type=outlier_type)
    # Frozen
    output_test = output_train
    output_test_noise = output_train_noise
    
    np.savez_compressed(data_path + 'outlier.npz', output_train=output_train, output_test=output_test, output_train_noise=output_train_noise, output_test_noise=output_test_noise, outlier_type=outlier_type)