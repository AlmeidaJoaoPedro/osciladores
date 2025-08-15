import numpy as np
import matplotlib.pyplot as plt

def simular_cpg_completo(marcha_nome, target_phase_diff_matrix):

    # Parâmetros de Amplitude
    alpha = 5.0                       # <--- MUDANÇA: Novo ganho da dinâmica de amplitude (substitui 'a')
    mu = np.ones(4) * 1.0             # Amplitudes alvo (continua igual)

    # Parâmetros de Fase
    omega = 2 * np.pi * 0.5           # Frequência natural dos osciladores
    w = np.ones((4, 4)) - np.eye(4)   # Matriz de acoplamento (todos com todos)

    # Parâmetros da Simulação
    dt = 0.01                         # Passo de tempo
    total_time = 5                    # Tempo total de simulação
    num_steps = int(total_time / dt)

    # === Inicialização ===
    # Fases randômicas (entre 0 e 2*pi)
    phases = 2 * np.pi * np.random.rand(4)
    # Amplitudes randômicas (entre 0.1 e 1.1)
    amplitudes = np.random.rand(4) + 0.1
    # <--- MUDANÇA: A variável 'amplitude_velocities' não é mais necessária e foi removida.

    # === Histórico para plotagem ===
    phase_history = [phases.copy()]
    amplitude_history = [amplitudes.copy()]

    # === Loop de Simulação ===
    for _ in range(num_steps):
        # 1. Calcular a dinâmica da Amplitude (Equação do Artigo)
        # dot{r_i} = alpha * (mu^2 - r_i^2) * r_i
        # Nota: Usamos mu**2 conforme a equação do artigo. Como mu=1.0, o resultado é o mesmo.
        dot_amplitudes = alpha * (mu**2 - amplitudes**2) * amplitudes # <--- MUDANÇA
        amplitudes += dot_amplitudes * dt                              # <--- MUDANÇA
        
        # 2. Calcular a dinâmica da Fase (Equação 2 - Sem alterações)
        # dot{theta_i} = omega_i + sum(r_j * w_ij * sin(theta_j - theta_i - phi_ij))
        dphi = np.zeros(4)
        for i in range(4):
            # Termo de acoplamento
            acoplamento = np.sum(amplitudes * w[i, :] * np.sin((phases - phases[i]) - target_phase_diff_matrix[i, :]))
            dphi[i] = omega + acoplamento
        
        phases += dphi * dt
        
        # Armazenar histórico
        phase_history.append(phases.copy())
        amplitude_history.append(amplitudes.copy())

    # === Visualização (Sem alterações) ===
    phase_history = np.array(phase_history)
    amplitude_history = np.array(amplitude_history)

    # Plotar o movimento (sinal do oscilador)
    X = amplitude_history * np.sin(phase_history)
    
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 1, 1)
    plt.plot(X[:, 0], label='FL')
    plt.plot(X[:, 1], label='RL')
    plt.plot(X[:, 2], label='FR')
    plt.plot(X[:, 3], label='RR')
    plt.title(f"Marcha {marcha_nome} - Sinal do Oscilador") # Mudei o título para ser mais preciso
    plt.xlabel("Passo de Simulação")
    plt.ylabel("Sinal Normalizado")
    plt.legend()
    plt.grid(True)
    
    # Plotar a amplitude convergindo para 1.0
    plt.subplot(2, 1, 2)
    plt.plot(amplitude_history[:, 0], label='FL Amplitude')
    plt.plot(amplitude_history[:, 1], label='RL Amplitude')
    plt.plot(amplitude_history[:, 2], label='FR Amplitude')
    plt.plot(amplitude_history[:, 3], label='RR Amplitude')
    plt.title(f"Amplitude dos Osciladores ($r_i$)")
    plt.xlabel("Passo de Simulação")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

# === Configurações para cada marcha (Sem alterações) ===

# Marcha 1: Crawl
print("Simulando marcha Crawl...")
target_crawl = np.array([
    [0, np.pi/2, np.pi, 3*np.pi/2], # FL
    [-np.pi/2, 0, np.pi/2, np.pi],  # RL
    [-np.pi, -np.pi/2, 0, np.pi/2], # FR
    [-3*np.pi/2, -np.pi, -np.pi/2, 0] # RR
])
simular_cpg_completo("Crawl", target_crawl)

# Marcha 2: Trot (Trote)
print("Simulando marcha Trot...")
target_trot = np.array([
    [0, np.pi, np.pi, 0],
    [np.pi, 0, 0, np.pi],
    [np.pi, 0, 0, np.pi],
    [0, np.pi, np.pi, 0]
])
simular_cpg_completo("Trot", target_trot)

# Marcha 3: Pace (Passo)
print("Simulando marcha Pace...")
target_pace = np.array([
    [0, 0, np.pi, np.pi],
    [0, 0, np.pi, np.pi],
    [np.pi, np.pi, 0, 0],
    [np.pi, np.pi, 0, 0]
])
simular_cpg_completo("Pace", target_pace)