import numpy as np
from algorithms import *
from os import makedirs as mkdir
from algorithms.online.loss_function import updating

def bound(arr):
    #境界条件
    arr[0, :, :] = 0
    arr[-1, :, :] = 0
    arr[:, 0, :] = 0
    arr[:, -1, :] = 0
    arr[:, :, 0] = 0
    arr[:, :, -1] = 0
    return arr

def laplacian(u,dx,dy,dz):
    #ラプラシアンの計算，中心差分
    lapx = (np.roll(u,1,axis=0) + np.roll(u,-1,axis=0) - 2*u)/dx**2
    lapy = (np.roll(u,1,axis=1) + np.roll(u,-1,axis=1) - 2*u)/dy**2
    lapz = (np.roll(u,1,axis=2) + np.roll(u,-1,axis=2) - 2*u)/dz**2
    lap = lapx + lapy + lapz
    lap = bound(lap)
    return lap

def runge(u,v,dt,dx,dy,dz):
    #4次のルンゲクッタ
    k1u = v
    k1v = laplacian(u,dx,dy,dz)
    k2u = v + k1v*dt/2
    k2v = laplacian(u + k1u*dt/2,dx,dy,dz)
    k3u = v + k2v*dt/2
    k3v = laplacian(u + k2u*dt/2,dy,dy,dz)
    k4u = v + k3v*dt
    k4v = laplacian(u + k3u*dt,dx,dy,dz)
    u = u + dt*(k1u+k2u*2+k3u*2+k4u)/6
    v = v + dt*(k1v+k2v*2+k3v*2+k4v)/6

    u = bound(u)
    v = bound(v)

    return u, v

#ここから本文
u = np.zeros((61,61,61))
v = np.zeros((61,61,61))
dx = 0.02
dy = 0.02
dz = 0.02
dt = dx/4
T = 3
for i in range(61):
    for j in range(61):
        for k in range(61):
            x = -0.6 + dx*(i)
            y = -0.6 + dy*(j)
            z = -0.6 + dz*(k)
            u[i,j,k] = np.exp(-(x**2+y**2+z**2)/(2*(0.1)**2))
u = bound(u)

data_path_temp = 'data/save'
mkdir(data_path_temp, exist_ok=True)

#初期条件 t = 0.0
t = 0.0
data_path = data_path_temp + '/uz1.npz'
np.savez(data_path,u,v,t)

#各時刻のu,zの値
time = np.arange(dt, T + dt, dt)
for t in time:
    u,v = runge(u,v,dt,dx,dy,dz)
    if np.isclose(t,0.01):
        data_path = data_path_temp + '/uz2.npz'
        np.savez(data_path,u,v,t)
    if np.isclose(t,0.05):
        data_path = data_path_temp + '/uz3.npz'
        np.savez(data_path,u,v,t)
    if np.isclose(t,0.1):
        data_path = data_path_temp + '/uz4.npz'
        np.savez(data_path,u,v,t)
    if np.isclose(t,0.15):
        data_path = data_path_temp + '/uz5.npz'
        np.savez(data_path,u,v,t)
    if np.isclose(t,0.2):
        data_path = data_path_temp + '/uz6.npz'
        np.savez(data_path,u,v,t)
    if np.isclose(t,0.4):
        data_path = data_path_temp + '/uz7.npz'
        np.savez(data_path,u,v,t)
    if np.isclose(t,0.6):
        data_path = data_path_temp + '/uz8.npz'
        np.savez(data_path,u,v,t)
    if np.isclose(t,0.8):
        data_path = data_path_temp + '/uz9.npz'
        np.savez(data_path,u,v,t)
    if np.isclose(t,1.0):
        data_path = data_path_temp + '/uz10.npz'
        np.savez(data_path,u,v,t)
    if np.isclose(t,1.5):
        data_path = data_path_temp + '/uz11.npz'
        np.savez(data_path,u,v,t)
    if np.isclose(t,2.0):
        data_path = data_path_temp + '/uz12.npz'
        np.savez(data_path,u,v,t)
    if np.isclose(t,2.5):
        data_path = data_path_temp + '/uz13.npz'
        np.savez(data_path,u,v,t)

#t=3.0のu,zの値
data_path = data_path_temp + '/uz14.npz'
np.savez(data_path,u,v,t)
