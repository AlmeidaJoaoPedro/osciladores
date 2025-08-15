import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FFMpegWriter, FuncAnimation

# --- PARÂMETROS DE MORFOLOGIA DO ROBÔ ---
COMPRIMENTO_CORPO = 0.2291
LARGURA_CORPO = 0.140

# =============================================================================
# FUNÇÃO DE MAPEAMENTO DA TRAJETÓRIA (sem alterações)
# =============================================================================
def mapear_trajetoria_pe(r_i, theta_i, x_offset, d_step, h, g_c, g_p):
    pos_x = x_offset - d_step * r_i * np.cos(theta_i)
    if np.sin(theta_i) > 0:
        pos_z = -h + g_c * np.sin(theta_i)
    else:
        pos_z = -h + g_p * np.sin(theta_i)
    return pos_x, pos_z

# =============================================================================
# FUNÇÃO DE SIMULAÇÃO (modificada para aceitar tempo total)
# =============================================================================
def simular_cpg(target_phase_diff_matrix, total_time=4):
    print(f"--- Simulando CPG por {total_time} segundos... ---")
    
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
    frequencia_hz = 1.5 
    omega = 2 * np.pi * frequencia_hz
    w = forca_acoplamento * (np.ones((4, 4)) - np.eye(4))
    dt = 0.01
    num_steps = int(total_time / dt)

    phases = 2 * np.pi * np.random.rand(4)
    amplitudes = np.random.rand(4) + 0.1
    foot_pos_history = [[], [], [], []]

    for t in range(num_steps):
        dot_amplitudes = alpha * (mu**2 - amplitudes**2) * amplitudes
        amplitudes += dot_amplitudes * dt
        
        dphi = np.zeros(4)
        for i in range(4):
            acoplamento = np.sum(amplitudes * w[i, :] * np.sin((phases - phases[i]) - target_phase_diff_matrix[i, :]))
            dphi[i] = omega + acoplamento
        phases += dphi * dt

        for i in range(4):
            pos_x, pos_z = mapear_trajetoria_pe(
                r_i=amplitudes[i], theta_i=phases[i], x_offset=x_offsets[i],
                d_step=d_step, h=h, g_c=g_c, g_p=g_p
            )
            foot_pos_history[i].append((pos_x, pos_z))

    return foot_pos_history

# =============================================================================
# FUNÇÃO DE ANIMAÇÃO (modificada para múltiplos segmentos)
# =============================================================================
def animar_marchas_combinadas(segmentos_de_marcha):
    print("--- Gerando animação combinada ---")
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    meio_comp = COMPRIMENTO_CORPO / 2
    meio_larg = LARGURA_CORPO / 2
    
    posicoes_montagem = {
        'FL': np.array([meio_comp, meio_larg, 0]), 'RL': np.array([-meio_comp, meio_larg, 0]),
        'FR': np.array([meio_comp, -meio_larg, 0]), 'RR': np.array([-meio_comp, -meio_larg, 0])
    }
    labels_pernas = ['FL', 'RL', 'FR', 'RR']
    
    # Processa e desenha todas as trajetórias de uma vez
    trajetorias_globais_concatenadas = [[] for _ in range(4)]
    info_segmentos = []
    frame_atual = 0

    for nome_marcha, foot_pos_history in segmentos_de_marcha:
        num_frames_segmento = len(foot_pos_history[0])
        info_segmentos.append({'nome': nome_marcha, 'start': frame_atual, 'end': frame_atual + num_frames_segmento})
        frame_atual += num_frames_segmento

        for i in range(4):
            trajetoria_local = np.array(foot_pos_history[i])
            pos_montagem = posicoes_montagem[labels_pernas[i]]
            x_global = pos_montagem[0] + trajetoria_local[:, 0]
            y_global = pos_montagem[1] * np.ones_like(trajetoria_local[:, 0])
            z_global = pos_montagem[2] + trajetoria_local[:, 1]
            
            ax.plot(x_global, y_global, z_global, alpha=0.2)
            trajetorias_globais_concatenadas[i].extend(np.vstack([x_global, y_global, z_global]).T)

    trajetorias_globais_concatenadas = [np.array(p) for p in trajetorias_globais_concatenadas]

    # Configuração do gráfico
    ax.set_title('Animação 3D de Marchas')
    ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_zlabel('Z [m]')
    ax.auto_scale_xyz([-0.4, 0.4], [-0.4, 0.4], [-0.4, 0.1])
    pontos = [ax.plot([], [], [], 'o', markersize=8, label=labels_pernas[i])[0] for i in range(4)]
    texto_marcha = ax.text2D(0.05, 0.95, '', transform=ax.transAxes, fontsize=16)
    ax.legend()

    # Função de atualização da animação
    def update(frame):
        # Atualiza a posição dos pontos
        for i, ponto in enumerate(pontos):
            pos = trajetorias_globais_concatenadas[i][frame]
            ponto.set_data([pos[0]], [pos[1]])
            ponto.set_3d_properties([pos[2]])
        
        # Atualiza o texto da marcha atual
        for info in info_segmentos:
            if info['start'] <= frame < info['end']:
                texto_marcha.set_text(f'Marcha: {info["nome"]}')
                break
        return pontos + [texto_marcha]

    # Salva a animação
    num_total_frames = len(trajetorias_globais_concatenadas[0])
    nome_arquivo = 'animacao_todas_as_marchas.mp4'
    writer = FFMpegWriter(fps=30)
    
    print(f"Salvando animação em '{nome_arquivo}'. Total de quadros: {num_total_frames}. Isso pode demorar bastante...")
    
    ani = FuncAnimation(fig, update, frames=num_total_frames, blit=False, interval=20)
    ani.save(nome_arquivo, writer=writer, dpi=150, progress_callback = lambda i, n: print(f'Progresso: {i}/{n} quadros', end='\r'))

    print(f"\nAnimação '{nome_arquivo}' salva com sucesso!")

# =============================================================================
# EXECUÇÃO PRINCIPAL
# =============================================================================

# Dicionário com as definições das marchas (Nome e Matriz de Fase)
marchas = {
    'Trot': np.array([
        [0, np.pi, np.pi, 0], [np.pi, 0, 0, np.pi],
        [np.pi, 0, 0, np.pi], [0, np.pi, np.pi, 0]
    ]),
    'Crawl': np.array([
        [0, np.pi/2, np.pi, -np.pi/2], [-np.pi/2, 0, np.pi/2, -np.pi],
        [-np.pi, -np.pi/2, 0, np.pi/2], [np.pi/2, np.pi, -np.pi/2, 0]
    ]),
    'Pace': np.array([
        [0, 0, np.pi, np.pi], [0, 0, np.pi, np.pi],
        [np.pi, np.pi, 0, 0], [np.pi, np.pi, 0, 0]
    ]),
    'Walk': np.array([ # Sequência: FL, RR, FR, RL
        [0, 3*np.pi/2, np.pi, np.pi/2], [-3*np.pi/2, 0, -np.pi/2, -np.pi],
        [-np.pi, np.pi/2, 0, -np.pi/2], [-np.pi/2, np.pi, np.pi/2, 0]
    ]),
    'Bound': np.array([ # Patas dianteiras juntas, traseiras juntas
        [0, np.pi, 0, np.pi], [np.pi, 0, np.pi, 0],
        [0, np.pi, 0, np.pi], [np.pi, 0, np.pi, 0]
    ]),
    'Gallop': np.array([ # Galope transverso
        [0, np.pi, np.pi/6, -np.pi/6], [-np.pi, 0, -5*np.pi/6, -7*np.pi/6],
        [-np.pi/6, 5*np.pi/6, 0, -np.pi/3], [np.pi/6, 7*np.pi/6, np.pi/3, 0]
    ])
}

# Simula cada marcha e armazena os resultados
dados_das_marchas = []
duracao_marcha = 3 # segundos por marcha
duracao_pausa = 1  # segundos de pausa

# Posição neutra para a pausa
pos_neutra = mapear_trajetoria_pe(0,0,0,0,h=0.3,g_c=0, g_p=0)
hist_pausa = [[pos_neutra] * int(duracao_pausa / 0.01) for _ in range(4)]

for nome, matriz in marchas.items():
    # Simula a marcha
    historia_marcha = simular_cpg(matriz, total_time=duracao_marcha)
    dados_das_marchas.append((nome, historia_marcha))
    # Adiciona uma pausa depois
    dados_das_marchas.append(('Pausa', hist_pausa))
    
# Gera a animação combinada com todos os dados
animar_marchas_combinadas(dados_das_marchas)