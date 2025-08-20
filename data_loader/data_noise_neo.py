import numpy as np
import math

def noise_create(input, noise_type, var_type):
    if len(input[0]) > 1:
        noise = np.sqrt(np.sum(input**2, axis=1)).reshape(-1, 1)
    else:
        noise = input


    if noise_type == 'linear_expansion':
        beta = 1
        # base self.noise + expansion
        noise = np.sqrt(0.3 + beta * noise)

    # elif noise_type == 'exp_expansion':
    #     beta = 1 
    #     delta = 1
    #     # base self.noise + expansion
    #     noise = np.sqrt(0.1 + delta * np.exp(beta * noise))

    # elif noise_type == 'exp_decay':
    #     beta = 10
    #     delta = 2
    #     # base self.noise + expansion
    #     noise = np.sqrt(0.1 + delta * (1 - np.exp(-1 * beta * noise)))

    elif noise_type == 'exp_wave':
        omega = 1
        omega = omega * 2 * math.pi
        delta = 1

        noise = np.sqrt(0.3 + delta * np.exp(np.sin(omega * noise)))
        
    # elif noise_type == 'rectangle':
    #     num_mount = 2
    #     delta = 2
        
    #     point_zero = num_mount * 2 
    #     delta = delta * 2
        
    #     noise = noise.reshape(-1)
        
    #     for i in range(point_zero):
    #         if i % 2 == 0:
    #             temp_flag = 100
    #         else:
    #             temp_flag = 0
            
    #         noise = np.where((((1 / point_zero) * i) <= noise) & (noise <= ((1 / point_zero) * (i + 1))), temp_flag, noise)
        
    #     noise = noise.reshape(-1, 1) / 100
    #     noise = np.sqrt(0.1 + (noise * delta))
    
    else:
        noise = np.sqrt(0.3) * np.ones([len(input), 1])
    
    if var_type == 'type1':
        #type1はドンドン増えていく
        std_devs = np.linspace(0.5, 2.0, num=len(input))
        data = [np.random.normal(0, std_dev) for std_dev in std_devs]
        data = np.array(data)
        data = data[:, np.newaxis]
        noise_real = noise * data

    elif var_type == 'type2':
        #type2はドンドン増えてそのあと減っていく
        first_num = len(input)//2
        second_num = len(input) - first_num

        increasing_std_devs = np.linspace(0.5, 2.0, num=first_num)
        # 減少する標準偏差
        decreasing_std_devs = np.linspace(2.0, 0.5, num=second_num)
        # 増加と減少を結合
        std_devs = np.concatenate((increasing_std_devs, decreasing_std_devs))
        # 平均0、標準偏差が次々に変化するデータを生成
        data = [np.random.normal(0, std_dev) for std_dev in std_devs]
        # 結果をNumPy配列として表示
        data = np.array(data)
        data = data[:, np.newaxis]
        noise_real = noise * data

    elif var_type == 'type3':
        #type3は次第に減っていく
        std_devs = np.linspace(2.0, 0.5, num=len(input))
        data = [np.random.normal(0, std_dev) for std_dev in std_devs]
        data = np.array(data)
        data = data[:, np.newaxis]
        noise_real = noise * data

    elif var_type == 'type4':
        #type4は急に増える
        first_num = len(input)//2
        second_num = len(input) - first_num
        first = np.random.normal(0, 1.0, first_num)
        second = np.random.normal(0, 2.0, second_num)
        data = np.concatenate((first, second))
        data = np.array(data)
        data = data[:, np.newaxis]

        noise_real = noise * data

    elif var_type == 'type5':
        #type5は急に減る
        first_num = 1500
        second_num = len(input) - first_num
        first = np.random.normal(0, 1.0, first_num)
        second = np.random.normal(0, 0.5, second_num)
        data = np.concatenate((first, second))
        data = np.array(data)
        data = data[:, np.newaxis]

        noise_real = noise * data

    else:
        noise_real = noise * np.random.randn(len(input), 1)
    
    return noise, noise_real