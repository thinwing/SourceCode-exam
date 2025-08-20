import numpy as np
import matplotlib.pyplot as plt

#グリッド
x = np.linspace(-0.6, 0.6, 61)
y = np.linspace(-0.6, 0.6, 61)
z = np.linspace(-0.6, 0.6, 61)
X, Y, Z = np.meshgrid(x, y, z)

fig = plt.figure()

diax = np.sqrt(3)*x

#各時刻でプロット
for i in range(14):
    datapath = 'data/save/uz' + str(i+1) + '.npz'
    u = np.load(datapath)['arr_0']
    t = np.load(datapath)['arr_2']

    plt.plot(x, u[:, 30, 30], label='y=0,z=0')

    diagonal_values = np.zeros(61)
    for i in range(u.shape[0]):
        diagonal_values[i] = np.array([u[i, i, i]])
    plt.plot(diax, diagonal_values, label='diagonal')

    plt.xlabel('r')
    plt.ylabel('u')
    plt.legend()
    plt.xlim(-0.6,0.6)
    plt.title('t=' + str(t))
    plt.show()