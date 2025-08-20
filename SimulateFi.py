import numpy as np
from algorithms import *
import matplotlib.pyplot as plt

def runge(S,I,R,t,dt):
    #4次のルンゲクッタ
    k1S = - beta*S[t-1]*I[t-1]
    k1I = beta*S[t-1]*I[t-1] - gamma*I[t-1]
    k1R = gamma*I[t-1]
    k2S = - beta*(S[t-1] + k1S*dt/2)*(I[t-1] + k1I*dt/2)
    k2I = beta*(S[t-1] + k1S*dt/2)*(I[t-1] + k1I*dt/2) - gamma*(I[t-1] + k1I*dt/2)
    k2R = gamma*(I[t-1] + k1I*dt/2)
    k3S = - beta*(S[t-1] + k2S*dt/2)*(I[t-1] + k2I*dt/2)
    k3I = beta*(S[t-1] + k2S*dt/2)*(I[t-1] + k2I*dt/2) - gamma*(I[t-1] + k2I*dt/2)
    k3R = gamma*(I[t-1] + k2I*dt/2)
    k4S = - beta*(S[t-1] + k3S*dt)*(I[t-1] + k3I*dt)
    k4I = beta*(S[t-1] + k3S*dt)*(I[t-1] + k3I*dt) - gamma*(I[t-1] + k3I*dt)
    k4R = gamma*(I[t-1] + k3I*dt)
    S[t] = S[t-1] + dt*(k1S+k2S*2+k3S*2+k4S)/6
    I[t] = I[t-1] + dt*(k1I+k2I*2+k3I*2+k4I)/6
    R[t] = R[t-1] + dt*(k1R+k2R*2+k3R*2+k4R)/6

    return S[t], I[t], R[t]

#ここから本文
#初期条件

#総人口
N = 3.77 * 10**6
#日数
T = 100
#感受性者数，感染者数，回復者数
S = np.zeros((T))
I = np.zeros((T))
R = np.zeros((T))
I[0] = 1.0
S[0] = N - I[0]
R[0] = 0.0
#感染率，回復率
beta = 6.6 * 10**-8
gamma = 0.13
#mesh
dt = 1

#ルンゲクッタ法を行い，S,I,Rを算出
for t in range(1, T):
    print(t)
    S[t],I[t],R[t] = runge(S,I,R,t,dt)

#各日におけるS,I,Rの人数をプロット
Day = list(range(1, 101))
fig, ax = plt.subplots()
ax.plot(Day, S, 'r', label="susceptible")
ax.plot(Day, I, 'b', label="infected")
ax.plot(Day, R, 'g', label="recovered")
ax.legend()
ax.set_yscale('log')
ax.set_xlim(1, 100)
ax.set_title('SIR Model')
ax.set_xlabel('Day')
ax.set_ylabel('Population')
#10週間経過したタイミングをグラフ上に図示
plt.vlines(70, 0, 10000000, linestyles='dotted')
plt.show()

#最後に7月8日から7月14日の新規感染者数を計測
newcases = S[63] - S[69]
print(newcases)