import numpy as np
import matplotlib.pyplot as plt

# Função de trajetória baseada no artigo
def mapear_trajetoria_pe(r_i, theta_i, x_offset, d_step, h, g_c, g_p):
    """
    Mapeia os estados do oscilador para a trajetória do pé (X, Z)
    baseado nas Equações (4) e (5) do artigo.
    """
    pos_x = x_offset - d_step * r_i * np.cos(theta_i)
    if np.sin(theta_i) > 0:
        pos_z = -h + g_c * np.sin(theta_i)
    else:
        pos_z = -h + g_p * np.sin(theta_i)
    return pos_x, pos_z

def simular_cpg_e_trajetoria(marcha_nome, target_phase_diff_matrix):
    """
    Função principal que simula o CPG e a trajetória do pé para uma dada marcha.
    """
    print(f"--- Simulando a marcha: {marcha_nome} ---")

    # Parâmetros de Amplitude e Trajetória
    alpha = 5.0
    mu = np.ones(4) * 1.0
    d_step = 0.05
    h = 0.3
    g_c = 0.08
    g_p = 0.01
    
    # --- MUDANÇA AQUI: Offsets de X distintos para pernas dianteiras e traseiras ---
    x_offset_front = -0.02 # Valor para as pernas da frente
    x_offset_hind = -0.04  # Valor para as pernas de trás
    
    # Ordem das pernas: FL, RL, FR, RR
    x_offsets = np.array([x_offset_front, x_offset_hind, x_offset_front, x_offset_hind])
    
    # Parâmetros de Fase e Simulação
    omega = 2 * np.pi * 0.5
    w = np.ones((4, 4)) - np.eye(4)
    dt = 0.01
    total_time = 5
    num_steps = int(total_time / dt)

    # Inicialização
    phases = 2 * np.pi * np.random.rand(4)
    amplitudes = np.random.rand(4) + 0.1

    # Históricos
    phase_history = [phases.copy()]
    amplitude_history = [amplitudes.copy()]
    foot_pos_history = [[], [], [], []]

    # Loop de Simulação
    for _ in range(num_steps):
        # 1. Dinâmica da Amplitude
        dot_amplitudes = alpha * (mu**2 - amplitudes**2) * amplitudes
        amplitudes += dot_amplitudes * dt
        
        # 2. Dinâmica da Fase
        dphi = np.zeros(4)
        for i in range(4):
            acoplamento = np.sum(amplitudes * w[i, :] * np.sin((phases - phases[i]) - target_phase_diff_matrix[i, :]))
            dphi[i] = omega + acoplamento
        phases += dphi * dt
        
        phase_history.append(phases.copy())
        amplitude_history.append(amplitudes.copy())

        # Calcular e armazenar a trajetória
        for i in range(4):
            pos_x, pos_z = mapear_trajetoria_pe(
                r_i=amplitudes[i], theta_i=phases[i], x_offset=x_offsets[i],
                d_step=d_step, h=h, g_c=g_c, g_p=g_p
            )
            foot_pos_history[i].append((pos_x, pos_z))

    # === Visualização ===
    phase_history = np.array(phase_history)
    amplitude_history = np.array(amplitude_history)
    labels_pernas = ['FL', 'RL', 'FR', 'RR']
    
    plt.figure(figsize=(12, 20))
    plt.suptitle(f"Análise da Marcha: {marcha_nome}", fontsize=16)

    # Gráfico 1: Sinal do CPG
    plt.subplot(5, 1, 1)
    # ... (código de plotagem idêntico ao anterior)
    X_signal = amplitude_history * np.sin(phase_history)
    for i in range(4):
        plt.plot(X_signal[:, i], label=labels_pernas[i])
    plt.title("Sinal dos Osciladores")
    plt.ylabel("Sinal Normalizado")
    plt.legend()
    plt.grid(True)
    
    # Gráfico 2: Amplitudes
    plt.subplot(5, 1, 2)
    # ... (código de plotagem idêntico ao anterior)
    for i in range(4):
        plt.plot(amplitude_history[:, i], label=f'{labels_pernas[i]} Amplitude')
    plt.title("Convergência das Amplitudes ($r_i$)")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True)

    # Gráficos de trajetória para as 4 patas
    time_steps = np.arange(len(foot_pos_history[0])) * dt

    # Gráfico 3: Posição X vs. Tempo
    plt.subplot(5, 1, 3)
    # ... (código de plotagem idêntico ao anterior)
    for i in range(4):
        foot_history = np.array(foot_pos_history[i])
        plt.plot(time_steps, foot_history[:, 0], label=labels_pernas[i])
    plt.title("Posição X dos Pés vs. Tempo")
    plt.ylabel("Posição X [m]")
    plt.legend()
    plt.grid(True)
    
    # Gráfico 4: Posição Z vs. Tempo
    plt.subplot(5, 1, 4)
    # ... (código de plotagem idêntico ao anterior)
    for i in range(4):
        foot_history = np.array(foot_pos_history[i])
        plt.plot(time_steps, foot_history[:, 1], label=labels_pernas[i])
    plt.title("Posição Z dos Pés vs. Tempo")
    plt.ylabel("Posição Z [m]")
    plt.legend()
    plt.grid(True)

    # Gráfico 5: Trajetória X-Z
    plt.subplot(5, 1, 5)
    # ... (código de plotagem idêntico ao anterior)
    start_index = num_steps // 2 
    for i in range(4):
        foot_history = np.array(foot_pos_history[i])
        plt.plot(foot_history[start_index:, 0], foot_history[start_index:, 1], label=labels_pernas[i])
    plt.title("Trajetória dos Pés no Espaço (X-Z)")
    plt.xlabel("Posição X [m]")
    plt.ylabel("Posição Z [m]")
    plt.legend()
    plt.grid(True)
    plt.axis('equal')

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.show()


# === DEFINIÇÃO DAS MATRIZES DE FASE E EXECUÇÃO ===

# Ordem das pernas na matriz: FL, RL, FR, RR
target_trot = np.array([
    [0, np.pi, np.pi, 0], [np.pi, 0, 0, np.pi],
    [np.pi, 0, 0, np.pi], [0, np.pi, np.pi, 0]
])
target_crawl = np.array([
    [0, np.pi/2, np.pi, -np.pi/2], [-np.pi/2, 0, np.pi/2, -np.pi],
    [-np.pi, -np.pi/2, 0, np.pi/2], [np.pi/2, np.pi, -np.pi/2, 0]
])
target_pace = np.array([
    [0, 0, np.pi, np.pi], [0, 0, np.pi, np.pi],
    [np.pi, np.pi, 0, 0], [np.pi, np.pi, 0, 0]
])

# Executando as simulações
simular_cpg_e_trajetoria("Trot", target_trot)
simular_cpg_e_trajetoria("Crawl", target_crawl)
simular_cpg_e_trajetoria("Pace", target_pace)