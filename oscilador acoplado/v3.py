import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D # Import para plotagem 3D

# --- PARÂMETROS DE MORFOLOGIA DO ROBÔ (ATUALIZADOS COM SEUS DADOS) ---
COMPRIMENTO_CORPO = 0.2291
LARGURA_CORPO = 0.140

# =============================================================================
# FUNÇÃO DE MAPEAMENTO DA TRAJETÓRIA
# =============================================================================
def mapear_trajetoria_pe(r_i, theta_i, x_offset, d_step, h, g_c, g_p):
    pos_x = x_offset - d_step * r_i * np.cos(theta_i)
    if np.sin(theta_i) > 0:
        pos_z = -h + g_c * np.sin(theta_i)
    else:
        pos_z = -h + g_p * np.sin(theta_i)
    return pos_x, pos_z

# =============================================================================
# FUNÇÃO DE SIMULAÇÃO
# =============================================================================
def simular_cpg(target_phase_diff_matrix):
    # Parâmetros
    alpha = 5.0
    mu = np.ones(4) * 1.0
    d_step = 0.05
    h = 0.3
    g_c = 0.08
    g_p = 0.01
    x_offset_front = -0.02
    x_offset_hind = -0.04
    x_offsets = np.array([x_offset_front, x_offset_hind, x_offset_front, x_offset_hind])
    omega = 2 * np.pi * 0.5
    w = np.ones((4, 4)) - np.eye(4)
    dt = 0.01
    total_time = 5
    num_steps = int(total_time / dt)

    # Inicialização e Históricos
    phases = 2 * np.pi * np.random.rand(4)
    amplitudes = np.random.rand(4) + 0.1
    phase_history = [phases.copy()]
    amplitude_history = [amplitudes.copy()]
    foot_pos_history = [[], [], [], []]

    # Loop de Simulação
    for _ in range(num_steps):
        dot_amplitudes = alpha * (mu**2 - amplitudes**2) * amplitudes
        amplitudes += dot_amplitudes * dt
        
        dphi = np.zeros(4)
        for i in range(4):
            acoplamento = np.sum(amplitudes * w[i, :] * np.sin((phases - phases[i]) - target_phase_diff_matrix[i, :]))
            dphi[i] = omega + acoplamento
        phases += dphi * dt
        
        phase_history.append(phases.copy())
        amplitude_history.append(amplitudes.copy())

        for i in range(4):
            pos_x, pos_z = mapear_trajetoria_pe(
                r_i=amplitudes[i], theta_i=phases[i], x_offset=x_offsets[i],
                d_step=d_step, h=h, g_c=g_c, g_p=g_p
            )
            foot_pos_history[i].append((pos_x, pos_z))

    return np.array(phase_history), np.array(amplitude_history), foot_pos_history

# =============================================================================
# FUNÇÃO DE PLOTAGEM 3D E 2D
# =============================================================================
def plotar_analise_completa_3d(marcha_nome, phase_history, amplitude_history, foot_pos_history):
    print(f"--- Gerando gráficos para a marcha: {marcha_nome} ---")
    
    # --- GRÁFICO 3D DAS TRAJETÓRIAS GLOBAIS ---
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    meio_comp = COMPRIMENTO_CORPO / 2
    meio_larg = LARGURA_CORPO / 2
    
    posicoes_montagem = {
        'FL': np.array([meio_comp, meio_larg, 0]),
        'RL': np.array([-meio_comp, meio_larg, 0]),
        'FR': np.array([meio_comp, -meio_larg, 0]),
        'RR': np.array([-meio_comp, -meio_larg, 0])
    }
    
    labels_pernas = ['FL', 'RL', 'FR', 'RR']
    start_index = len(foot_pos_history[0]) // 2

    for i, nome_perna in enumerate(labels_pernas):
        trajetoria_local = np.array(foot_pos_history[i])[start_index:]
        pos_montagem = posicoes_montagem[nome_perna]
        
        x_global = pos_montagem[0] + trajetoria_local[:, 0]
        # --- CORREÇÃO APLICADA AQUI ---
        y_global = pos_montagem[1] * np.ones_like(trajetoria_local[:, 0])
        z_global = pos_montagem[2] + trajetoria_local[:, 1]
        
        ax.plot(x_global, y_global, z_global, label=nome_perna)

    ax.set_title(f'Trajetórias 3D das Patas - Marcha {marcha_nome}')
    ax.set_xlabel('X: Comprimento [m]')
    ax.set_ylabel('Y: Largura [m]')
    ax.set_zlabel('Z: Altura [m]')
    ax.legend()
    ax.auto_scale_xyz([-0.4, 0.4], [-0.4, 0.4], [-0.4, 0.1])
    plt.show()

    # --- Gráficos 2D ---
    plt.figure(figsize=(12, 12))
    plt.suptitle(f"Análise 2D da Marcha: {marcha_nome}", fontsize=16)

    plt.subplot(3, 1, 1)
    X_signal = amplitude_history * np.sin(phase_history)
    for i in range(4):
        plt.plot(X_signal[:, i], label=labels_pernas[i])
    plt.title("Sinal dos Osciladores")
    plt.grid(True)
    plt.legend()
    
    plt.subplot(3, 1, 2)
    time_steps = np.arange(len(foot_pos_history[0])) * 0.01
    for i in range(4):
        foot_history = np.array(foot_pos_history[i])
        plt.plot(time_steps, foot_history[:, 1], label=labels_pernas[i])
    plt.title("Posição Z dos Pés vs. Tempo")
    plt.grid(True)
    plt.legend()
    
    plt.subplot(3, 1, 3)
    for i in range(4):
        foot_history = np.array(foot_pos_history[i])
        plt.plot(time_steps, foot_history[:, 0], label=labels_pernas[i])
    plt.title("Posição X dos Pés (Local) vs. Tempo")
    plt.grid(True)
    plt.legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()
    

# =============================================================================
# EXECUÇÃO PRINCIPAL
# =============================================================================
target_trot = np.array([
    [0, np.pi, np.pi, 0], [np.pi, 0, 0, np.pi],
    [np.pi, 0, 0, np.pi], [0, np.pi, np.pi, 0]
])

phase_hist, amp_hist, foot_pos_hist = simular_cpg(target_trot)
plotar_analise_completa_3d("Trot", phase_hist, amp_hist, foot_pos_hist)