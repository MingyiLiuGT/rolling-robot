import numpy as np
import matplotlib.pyplot as plt

# Parameters
a = 0.2
r0 = 2.5
T = 2 * np.pi
N = 6

# Continuous trajectory
t = np.linspace(0, N * T, 5000)

r = 1 + (r0 - 1) * np.exp(-a * t)
theta = t

x = r * np.cos(theta)
y = r * np.sin(theta)

# Poincare section points
k = np.arange(N + 1)
rk = 1 + (r0 - 1) * np.exp(-a * k * T)

# Figure 1: Continuous trajectory
plt.figure(figsize=(6, 6))

plt.plot(x, y, 'b', label='Trajectory')
plt.plot(rk, np.zeros_like(rk), 'ro',
         label='Poincare points')

theta_ref = np.linspace(0, 2*np.pi, 500)

plt.plot(np.cos(theta_ref), np.sin(theta_ref),
         'g--', label='Periodic orbit')

plt.plot([0, 3], [0, 0], 'r--',
         label='Poincare section')

plt.axis('equal')
plt.xlabel('x')
plt.ylabel('y')
plt.legend(frameon=False)
plt.grid()

# Figure 2: Discrete state evolution
plt.figure(figsize=(6, 3))

plt.plot(k, rk, 'bo-')
plt.axhline(1, color='g', linestyle='--')

plt.xlabel('Cycle number')
plt.ylabel('Radius')
plt.grid()

# Figure 3: Poincare return map
plt.figure(figsize=(5, 5))

r_input = np.linspace(0, 3, 500)
r_output = 1 + (r_input - 1) * np.exp(-a*T)

plt.plot(r_input, r_output, 'b', label='Return map')
plt.plot(r_input, r_input, 'k--', label='Identity')
plt.plot(1, 1, 'ro', label='Fixed point')

plt.xlabel('r_k')
plt.ylabel('r_(k+1)')
plt.axis('equal')
plt.legend(frameon=False)
plt.grid()

plt.show()