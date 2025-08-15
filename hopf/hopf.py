import numpy as np
import matplotlib.pyplot as plt

# Parâmetros do oscilador de Hopf
mu = 0.5
omega = 1.0

# Configurações de simulação
dt = 0.01
total_time = 30.0
num_steps = int(total_time / dt)

# Condições iniciais
x = 0.1
y = 0.1

# Listas para armazenar os valores
x_values = [x]
y_values = [y]
t_values = [0]

# Simulação usando o método de Euler
for i in range(num_steps):
    dxdt = mu * x - omega * y - x * (x**2 + y**2)
    dydt = omega * x + mu * y - y * (x**2 + y**2)

    x = x + dxdt * dt
    y = y + dydt * dt

    t_values.append(t_values[-1] + dt)
    x_values.append(x)
    y_values.append(y)

# --- Subamostragem para plotar apenas alguns pontos ---
k = 20  # plota 1 a cada 20 pontos
t_plot = t_values[::k]
x_plot = x_values[::k]

# --- Gerando o plot discreto ---
plt.figure(figsize=(10, 6))
plt.plot(
    t_plot, x_plot,
    marker='o',
    linestyle='',   # garante que não há linha conectando pontos
    markersize=5,
    color='blue'
)
plt.title('Evolução Temporal do Oscilador de Hopf')
plt.xlabel('Tempo')
plt.ylabel('x')
plt.grid(True)
plt.savefig('hopf_euler_discrete_only_points.png', dpi=300)
plt.show()
