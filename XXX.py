import optimize
import optimize
from integrate import data_integrate_hal as integrate

import datetime
import configuration.config as config
import configuration.address as address
import numpy as np
import csv

# data 
data_path = 'result/text/dim=1/0.9/online/'
observation = np.load(data_path + 'ACI.npz')
with open('file.csv', 'wt') as f:
    writer = csv.writer(f)
    gai = observation['coverage_all'].reshape(1,-1)
    writer.writerows(gai)