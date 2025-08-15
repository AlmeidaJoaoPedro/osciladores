import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FFMpegWriter

# --- PARÂMETROS DE MORFOLOGIA DO ROBÔ ---
COMPRIMENTO_CORPO = 0.2291
LARGURA_CORPO = 0.140

# =============================================================================
# FUNÇÃO DE MAPEAMENTO DA TRAJETÓRIA
# =============================================================================
def mapear_trajetoria_pe(r_i, theta_i, x_offset, d_step, h, g_c, g_p):
    """Mapeia os estados do oscilador para a trajetória do pé (X, Z)."""
    pos_x = x_offset - d_step * r_i * np.cos(theta_i)
    if np.sin(theta_i) > 0:
        pos_z = -h + g_c * np.sin(theta_i)
    else:
        pos_z = -h + g_p * np.sin(theta_i)
    return pos_x, pos_z

# =============================================================================
# FUNÇÃO DE SIMULAÇÃO
# =============================================================================
def simular_cpg(target_phase_diff_matrix, total_time=4):
    """Simula o CPG para uma dada matriz de fase e retorna a trajetória dos pés."""
    print(f"--- Simulando CPG por {total_time} segundos... ---")
    
    # Parâmetros de estabilização e cinemática
    alpha = 20.0 
    forca_acoplamento = 10.0
    mu = np.ones(4) * 1.0
    d_step = 0.05
    h = 0.3
    g_c = 0.08
    g_p = 0.01
    x_offset_front = -0.02
    x_offset_hind = -0.04
    x_offsets = np.array([x_offset_front, x_offset_hind, x_offset_front, x_offset_hind])
    
    # Frequências separadas para swing e stance
    frequencia_swing_hz = 3.0
    frequencia_stance_hz = 2.0
    omega_swing = 2 * np.pi * frequencia_swing_hz
    omega_stance = 2 * np.pi * frequencia_stance_hz
    
    w = forca_acoplamento * (np.ones((4, 4)) - np.eye(4))
    dt = 0.01
    num_steps = int(total_time / dt)

    # Inicialização dos estados dos osciladores
    phases = 2 * np.pi * np.random.rand(4)
    amplitudes = np.random.rand(4) + 0.1
    foot_pos_history = [[], [], [], []]

    # Loop de Simulação
    for t in range(num_steps):
        dot_amplitudes = alpha * (mu**2 - amplitudes**2) * amplitudes
        amplitudes += dot_amplitudes * dt
        
        dphi = np.zeros(4)
        for i in range(4):
            # Lógica para frequência variável (swing/stance)
            if np.sin(phases[i]) > 0:
                omega_i = omega_swing
            else:
                omega_i = omega_stance
            
            acoplamento = np.sum(amplitudes * w[i, :] * np.sin((phases - phases[i]) - target_phase_diff_matrix[i, :]))
            dphi[i] = omega_i + acoplamento
            
        phases += dphi * dt

        # Mapeia a saída do CPG para a trajetória do pé
        for i in range(4):
            pos_x, pos_z = mapear_trajetoria_pe(
                r_i=amplitudes[i], theta_i=phases[i], x_offset=x_offsets[i],
                d_step=d_step, h=h, g_c=g_c, g_p=g_p
            )
            foot_pos_history[i].append((pos_x, pos_z))

    return foot_pos_history

# =============================================================================
# FUNÇÃO DE ANIMAÇÃO 3D
# =============================================================================
def animar_trajetorias_3d(marcha_nome, foot_pos_history):
    """Gera e salva uma animação 3D para uma única marcha."""
    print(f"--- Gerando animação para a marcha: {marcha_nome} ---")
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    meio_comp = COMPRIMENTO_CORPO / 2
    meio_larg = LARGURA_CORPO / 2
    
    posicoes_montagem = {
        'FL': np.array([meio_comp, meio_larg, 0]), 'RL': np.array([-meio_comp, meio_larg, 0]),
        'FR': np.array([meio_comp, -meio_larg, 0]), 'RR': np.array([-meio_comp, -meio_larg, 0])
    }
    labels_pernas = ['FL', 'RL', 'FR', 'RR']
    
    # Processa as trajetórias para coordenadas globais
    trajetorias_globais = []
    for i, nome_perna in enumerate(labels_pernas):
        trajetoria_local = np.array(foot_pos_history[i])
        pos_montagem = posicoes_montagem[nome_perna]
        x_global = pos_montagem[0] + trajetoria_local[:, 0]
        y_global = pos_montagem[1] * np.ones_like(trajetoria_local[:, 0])
        z_global = pos_montagem[2] + trajetoria_local[:, 1]
        trajetorias_globais.append(np.vstack([x_global, y_global, z_global]).T)
        # Desenha o caminho completo de forma suave
        ax.plot(x_global, y_global, z_global, alpha=0.3, label=f'_{nome_perna} path')

    # Configuração do gráfico
    ax.set_title(f'Animação 3D da Marcha {marcha_nome}')
    ax.set_xlabel('X: Comprimento [m]'); ax.set_ylabel('Y: Largura [m]'); ax.set_zlabel('Z: Altura [m]')
    ax.auto_scale_xyz([-0.4, 0.4], [-0.4, 0.4], [-0.4, 0.1])
    pontos = [ax.plot([], [], [], 'o', markersize=8, label=labels_pernas[i])[0] for i in range(4)]
    ax.legend()

    # Configuração do gravador de vídeo
    nome_arquivo = f'animacao_marcha_{marcha_nome.lower()}.mp4'
    writer = FFMpegWriter(fps=30)
    num_frames = len(foot_pos_history[0])
    
    print(f"Salvando animação em '{nome_arquivo}'. Isso pode levar alguns minutos...")
    with writer.saving(fig, nome_arquivo, dpi=150):
        for frame in range(num_frames):
            for i, ponto in enumerate(pontos):
                pos = trajetorias_globais[i][frame]
                ponto.set_data([pos[0]], [pos[1]])
                ponto.set_3d_properties([pos[2]])
            
            writer.grab_frame()
            
            if frame % 40 == 0:
                print(f"Progresso: {frame}/{num_frames} quadros renderizados...", end='\r')

    print(f"\nAnimação '{nome_arquivo}' salva com sucesso!")
    plt.close(fig)

# =============================================================================
# EXECUÇÃO PRINCIPAL
# =============================================================================

# Matriz de fase para a marcha TROT
# Ordem das pernas: FL, RL, FR, RR
target_trot = np.array([
    [0, np.pi, np.pi, 0], 
    [np.pi, 0, 0, np.pi],
    [np.pi, 0, 0, np.pi], 
    [0, np.pi, np.pi, 0]
])

# 1. Roda a simulação para a marcha Trot
foot_pos_hist_trot = simular_cpg(target_trot)

# 2. Gera a animação para a marcha Trot
animar_trajetorias_3d("Trot", foot_pos_hist_trot)