import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-0.6, 0.6, 61)
y = np.linspace(-0.6, 0.6, 61)
z = np.linspace(-0.6, 0.6, 61)
X, Y, Z = np.meshgrid(x, y, z)

fig = plt.figure()

ax1 = fig.add_subplot(2, 1, 1)
ax2 = fig.add_subplot(2, 1, 2)
diax = np.sqrt(3)*x

for i in range(14):
    datapath = 'data/save/uz' + str(i+1) + '.npz'
    u = np.load(datapath)['arr_0']
    t = np.load(datapath)['arr_2']

    ax1.plot(x, u[:, 30, 30], label='t=' + str(t))

    diagonal_values = np.zeros(61)
    for i in range(u.shape[0]):
        diagonal_values[i] = np.array([u[i, i, i]])
    #print(diagonal_values)
    ax2.plot(diax, diagonal_values, label='t=' + str(t))

ax1.set_xlabel('r')
ax1.set_ylabel('u')
ax1.legend(bbox_to_anchor=(1.05, 1), loc='center left')
plt.xlim(-0.6,0.6)
plt.title('y=0,z=0')
plt.subplots_adjust(hspace=0.4)

ax2.set_xlabel('r')
ax2.set_ylabel('u')
ax2.legend(bbox_to_anchor=(1.05, 1),loc='upper left')
plt.xlim(-0.6,0.6)
plt.title('diagonal')
plt.show()