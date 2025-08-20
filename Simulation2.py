import numpy as np
from os import makedirs as mkdir

# パラメータの設定
L = 0.6
dx = dy = dz = 0.02
dt = dx / 4
nx = ny = nz = int(2 * L / dx) + 1
nt = 600  # 時間ステップ数の設定（必要に応じて変更）

# グリッドの生成
x = np.linspace(-L, L, nx)
y = np.linspace(-L, L, ny)
z = np.linspace(-L, L, nz)
X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

# 初期条件の設定
r2 = X**2 + Y**2 + Z**2
sigma = 0.1
u = np.exp(-r2 / (2 * sigma**2))
v = np.zeros_like(u)

# 境界条件の適用（六面すべての境界でu=0）
def apply_boundary_conditions(u):
    u[0, :, :] = 0
    u[-1, :, :] = 0
    u[:, 0, :] = 0
    u[:, -1, :] = 0
    u[:, :, 0] = 0
    u[:, :, -1] = 0
    return u

u = apply_boundary_conditions(u)

# ラプラシアンの計算（中心差分法）
def laplacian(u, dx):
    lap = (np.roll(u, 1, axis=0) + np.roll(u, -1, axis=0) + 
            np.roll(u, 1, axis=1) + np.roll(u, -1, axis=1) +
            np.roll(u, 1, axis=2) + np.roll(u, -1, axis=2) - 
            6 * u) / dx**2
    lap = apply_boundary_conditions(lap)
    return lap

# 4次のルンゲクッタ法
def runge_kutta_4(u, v, dt, dx):
    for _ in range(nt):
        u = apply_boundary_conditions(u)
        
        # k1
        du1 = v
        dv1 = laplacian(u, dx)
        
        # k2
        u2 = u + 0.5 * dt * du1
        v2 = v + 0.5 * dt * dv1
        du2 = v2
        dv2 = laplacian(u2, dx)
        
        # k3
        u3 = u + 0.5 * dt * du2
        v3 = v + 0.5 * dt * dv2
        du3 = v3
        dv3 = laplacian(u3, dx)
        
        # k4
        u4 = u + dt * du3
        v4 = v + dt * dv3
        du4 = v4
        dv4 = laplacian(u4, dx)
        
        # 合成
        u += dt / 6 * (du1 + 2 * du2 + 2 * du3 + du4)
        v += dt / 6 * (dv1 + 2 * dv2 + 2 * dv3 + dv4)
        
        u = apply_boundary_conditions(u)
        
    return u

# ルンゲクッタ法の適用
u = runge_kutta_4(u, v, dt, dx)

# 結果の出力
print(u)
data_path_temp = 'data/save'
mkdir(data_path_temp, exist_ok=True)
data_path = data_path_temp + '/uzn.npz'
np.savez(data_path,u,v)