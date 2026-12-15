import os
import sys
import pygame
import pennylane as qml
from pennylane import numpy as np
import matplotlib.pyplot as plt

# Δημιουργία φακέλου assets αν δεν υπάρχει
os.makedirs("assets", exist_ok=True)

# --- 1. ΚΒΑΝΤΙΚΟΣ ΠΡΑΚΤΟΡΑΣ (PENNYLANE - 4 ΠΑΡΑΜΕΤΡΟΙ) ---
dev = qml.device("default.qubit", wires=2)

@qml.qnode(dev)
def quantum_policy(state, weights):
    qml.RY(state[0] * np.pi, wires=0)  # dx
    qml.RY(state[1] * np.pi, wires=1)  # dy
    qml.CNOT(wires=[0, 1])
    qml.RY(weights[0], wires=0)
    qml.RY(weights[1], wires=1)
    qml.CNOT(wires=[1, 0])
    qml.RZ(weights[2], wires=0)
    qml.RZ(weights[3], wires=1)
    return qml.probs(wires=[0, 1])

q_weights = np.array(np.random.uniform(-0.4, 0.4, 4), requires_grad=True)
q_opt = qml.GradientDescentOptimizer(stepsize=0.25)

# --- 2. ΚΛΑΣΙΚΟΣ ΠΡΑΚΤΟΡΑΣ (SOFTMAX LINEAR - 8 ΠΑΡΑΜΕΤΡΟΙ) ---
c_weights = np.array(np.random.uniform(-0.4, 0.4, (2, 4)), requires_grad=True)
c_opt = qml.GradientDescentOptimizer(stepsize=0.18)

def classical_policy(state, weights):
    logits = np.dot(state, weights)
    exp_l = np.exp(logits - np.max(logits))
    return exp_l / np.sum(exp_l)

# --- 3. ΠΕΡΙΒΑΛΛΟΝ & ΕΜΠΟΔΙΟ (PYGAME) ---
pygame.init()
WIDTH, HEIGHT = 830, 500
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Quantum (Cyan) vs Classical (Orange) NPC - Live Benchmark")
font = pygame.font.SysFont("Consolas", 17)
clock = pygame.time.Clock()

start_pos = np.array([80.0, 400.0])
target_pos = np.array([400.0, 90.0])
obstacle_rect = pygame.Rect(210, 220, 85, 28)


q_pos, c_pos = start_pos.copy(), start_pos.copy()
q_traj, c_traj = [], []
q_wins, c_wins = 0, 0
episode, step, max_steps = 1, 0, 110

# Ιστορικό για το γράφημα σύγκλισης
q_rewards_history, c_rewards_history = [], []
q_ep_reward, c_ep_reward = 0.0, 0.0
max_episodes_to_plot = 30
plot_saved = False

def get_state(pos):
    return np.array([(target_pos[0] - pos[0]) / 500.0, (target_pos[1] - pos[1]) / 500.0], requires_grad=False)

def move_agent(pos, action):
    speed = 14.0
    new_pos = pos.copy()
    if action == 0: new_pos[1] -= speed
    elif action == 1: new_pos[1] += speed
    elif action == 2: new_pos[0] -= speed
    elif action == 3: new_pos[0] += speed
    new_pos[0] = np.clip(new_pos[0], 20, 480)
    new_pos[1] = np.clip(new_pos[1], 20, 480)
    
    if obstacle_rect.collidepoint(int(new_pos[0]), int(new_pos[1])):
        return pos, -1.5
    
    old_d = np.linalg.norm(target_pos - pos)
    new_d = np.linalg.norm(target_pos - new_pos)
    reward = (old_d - new_d) / speed
    if new_d < 34.0:
        reward += 6.0
    return new_pos, reward

def classical_policy(state, weights):
    logits = qml.math.dot(state, weights)
    exp_l = qml.math.exp(logits - qml.math.max(logits))
    return exp_l / qml.math.sum(exp_l)

def update_weights(weights, traj, policy_fn, opt):
    if not traj:
        return weights
    def cost(w):
        loss = 0.0
        for s, a, r in traj:
            probs = policy_fn(s, w)
            loss = loss - float(r) * qml.math.log(probs[int(a)] + 1e-8)
        return loss / len(traj)
    try:
        return opt.step(cost, weights)
    except Exception as e:
        print("Update error:", e)
        return weights


# --- 4. ΚΥΡΙΟΣ ΒΡΟΧΟΣ ---
running = True
q_done, c_done = False, False

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    if not q_done:
        qs = get_state(q_pos)
        qp = [float(p) for p in quantum_policy(qs, q_weights)]
        qa = int(np.random.choice([0, 1, 2, 3], p=qp))
        q_pos, qr = move_agent(q_pos, qa)
        q_ep_reward += qr
        q_traj.append((qs, qa, qr))
        if np.linalg.norm(target_pos - q_pos) < 25.0:
            q_done = True
            q_wins += 1

    if not c_done:
        cs = get_state(c_pos)
        cp = [float(p) for p in classical_policy(cs, c_weights)]
        ca = int(np.random.choice([0, 1, 2, 3], p=cp))
        c_pos, cr = move_agent(c_pos, ca)
        c_ep_reward += cr
        c_traj.append((cs, ca, cr))
        if np.linalg.norm(target_pos - c_pos) < 25.0:
            c_done = True
            c_wins += 1

    step += 1
    if step >= max_steps or (q_done and c_done):
        q_weights = update_weights(q_weights, q_traj, quantum_policy, q_opt)
        c_weights = update_weights(c_weights, c_traj, classical_policy, c_opt)
        
        q_rewards_history.append(q_ep_reward)
        c_rewards_history.append(c_ep_reward)
        q_ep_reward, c_ep_reward = 0.0, 0.0
        
        if episode == max_episodes_to_plot and not plot_saved:
            np.save("assets/quantum_weights.npy", q_weights)
            plt.figure(figsize=(8, 4.5), dpi=150)
            plt.plot(range(1, max_episodes_to_plot + 1), q_rewards_history, 
                     label="Quantum RL NPC (2 Qubits, 4 Params)", color="#3498db", linewidth=2.5)
            plt.plot(range(1, max_episodes_to_plot + 1), c_rewards_history, 
                     label="Classical Policy NPC (Linear, 8 Params)", color="#e67e22", linewidth=2, linestyle="--")
            plt.title("Convergence Speed: Quantum vs. Classical NPC Navigation", fontsize=12, fontweight="bold")
            plt.xlabel("Episode", fontsize=10)
            plt.ylabel("Cumulative Episode Reward", fontsize=10)
            plt.grid(True, linestyle=":", alpha=0.6)
            plt.legend(loc="lower right")
            plt.tight_layout()
            plt.savefig("assets/learning_curve.png")
            plot_saved = True
            print("Saved assets/learning_curve.png and assets/quantum_weights.npy!")

        q_traj, c_traj = [], []
        q_pos, c_pos = start_pos.copy(), start_pos.copy()
        q_done, c_done = False, False
        step = 0
        episode += 1

    # --- ΣΧΕΔΙΑΣΗ ---
    screen.fill((18, 20, 28))
    pygame.draw.line(screen, (60, 65, 85), (500, 0), (500, HEIGHT), 2)
    pygame.draw.rect(screen, (231, 76, 60), obstacle_rect, border_radius=6)
    pygame.draw.circle(screen, (46, 204, 113), (int(target_pos[0]), int(target_pos[1])), 16)
    
    pygame.draw.circle(screen, (230, 126, 34), (int(c_pos[0]), int(c_pos[1])), 11)
    pygame.draw.circle(screen, (52, 152, 219), (int(q_pos[0]), int(q_pos[1])), 11)

    status_msg = "PLOT & WEIGHTS SAVED!" if plot_saved else f"Recording data ({episode}/{max_episodes_to_plot})..."
    info = [
        f"EPISODE: {episode} | STEP: {step}/{max_steps}",
        "---------------------------",
        "BENCHMARK (GOALS REACHED):",
        f"QUANTUM (Cyan):   {q_wins} wins",
        f"CLASSICAL (Org):  {c_wins} wins",
        "---------------------------",
        "Quantum Params: 4 (2 Qubits)",
        "Classical Params: 8 (Linear)",
        "Obstacle Penalty: -1.5",
        "---------------------------",
        status_msg
    ]
    for i, line in enumerate(info):
        color = (46, 204, 113) if (plot_saved and i == len(info) - 1) else (225, 232, 240)
        screen.blit(font.render(line, True, color), (515, 25 + i * 32))

    pygame.display.flip()
    clock.tick(35)

pygame.quit()
sys.exit()

