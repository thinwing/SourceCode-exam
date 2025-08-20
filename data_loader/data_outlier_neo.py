import numpy as np

def outlier_create_neo(input, output_true, noise_real, outlier_type, outlier_rate, incident=np.array([0])):
    if outlier_type == 'cauchy':
        output = output_true + np.random.standard_cauchy(len(input)).reshape(-1, 1)
    else:    
        output = output_true + noise_real
    
    output_noise = output
        
    if outlier_type == 'sparse':
        sparse_temp = np.random.rand(len(input), 1)
        sparse_vector = np.where(sparse_temp < outlier_rate, 1, 0)
        output = output + (np.sqrt(1000) * np.random.randn(len(input), 1)) * sparse_vector
        
    elif outlier_type == 'impulse':
        sparse_vector = np.zeros([len(input), 1])
        for i in range(len(input)):
            if (i + 1) % 20 == 0:
                sparse_vector[i] = 1
        output = output + (np.sqrt(1000) * np.random.randn(len(input), 1) * sparse_vector)

    if incident[0] > 0:
        # incident
        # incident[0]: True (1) or Any
        # incident[1]: Iteration (incident_1)
        # incident[2]: Period of each incident
        # incident[3]: Interval between postive and negative incident
        # incident[4]: Rate [0, 1]

        if incident[2] > incident[3]:
            print('error')
        
        else:
            outlier = output - output_true - noise_real
            noise_etc = noise_real
            rate = np.array([incident[4], 1 - incident[4]])
            for i in range(int(incident[0])):    

                temp = np.sort(np.random.choice(int(incident[2]), int(incident[2] * rate[i]), replace=False))
                incident_temp = np.ones(int(incident[2])).reshape(-1, 1)
                incident_temp[temp] = -1
        
                noise_etc[int(incident[1]) + (int(incident[3]) * i) : int(incident[1]) + (int(incident[3]) * i) + int(incident[2])] = np.abs(noise_etc[int(incident[1]) + (int(incident[3]) * i) : int(incident[1]) + (int(incident[3]) * i) + int(incident[2])]) * incident_temp
                # outlier[int(incident[1]) + (int(incident[3]) * i) : int(incident[1]) + (int(incident[3]) * i) + int(incident[2])] = np.abs(outlier[int(incident[1]) + (int(incident[3]) * i) : int(incident[1]) + (int(incident[3]) * i) + int(incident[2])]) * incident_temp
                
        output = output_true + outlier + noise_etc
        output_noise = output_true + noise_etc

    return output, output_noise