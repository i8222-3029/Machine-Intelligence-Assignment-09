import numpy as np
import matplotlib.pyplot as plt
from warehouse_env_rl import WarehouseEnv

def epsilon_greedy(Q, state, epsilon, n_actions):
    """Select action using epsilon-greedy policy."""
    if np.random.random() < epsilon:
        return np.random.randint(n_actions)
    q_vals = [Q.get((state, a), 0.0) for a in range(n_actions)]
    return int(np.argmax(q_vals))


def q_learning(env, n_episodes=1000, alpha=0.1, gamma=0.99,
               epsilon_start=1.0, epsilon_decay=0.995,
               epsilon_min=0.01):
    """Train Q-learning on the warehouse grid.
    Returns the Q-table and per-episode rewards.
    """
    Q = {}
    epsilon = epsilon_start
    rewards = []
    for _ in range(n_episodes):
        state = env.reset()
        done = False
        total_reward = 0
        while not done:
            action = epsilon_greedy(Q, state, epsilon, env.N_ACTIONS)
            next_state, reward, done = env.step(action)
            total_reward += reward
            # Terminal states: Q(s', a') = 0 for all a'
            if done:
                target = reward
            else:
                max_q = max(Q.get((next_state, a), 0.0)
                            for a in range(env.N_ACTIONS))
                target = reward + gamma * max_q
            old_q = Q.get((state, action), 0.0)
            Q[(state, action)] = old_q + alpha * (target - old_q)
            state = next_state
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards.append(total_reward)
    return Q, rewards


def sarsa(env, n_episodes=1000, alpha=0.1, gamma=0.99,
          epsilon_start=1.0, epsilon_decay=0.995,
          epsilon_min=0.01):
    """Train SARSA on the warehouse grid."""
    Q = {}
    epsilon = epsilon_start
    rewards = []
    for _ in range(n_episodes):
        state = env.reset()
        action = epsilon_greedy(Q, state, epsilon, env.N_ACTIONS)
        done = False
        total_reward = 0
        while not done:
            next_state, reward, done = env.step(action)
            total_reward += reward
            if done:
                target = reward
            else:
                next_action = epsilon_greedy(
                    Q, next_state, epsilon, env.N_ACTIONS)
                target = reward + gamma * Q.get(
                    (next_state, next_action), 0.0)
            old_q = Q.get((state, action), 0.0)
            Q[(state, action)] = old_q + alpha * (target - old_q)
            if not done:
                state = next_state
                action = next_action
            else:
                state = next_state
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards.append(total_reward)
    return Q, rewards


def extract_policy(Q, states, n_actions):
    policy = {}
    for s in states:
        q_vals = [Q.get((s, a), 0.0) for a in range(n_actions)]
        policy[s] = int(np.argmax(q_vals))
    return policy


def plot_policy(ax, policy, title):
    arrow_map = {0: (0, 0.3), 1: (0, -0.3), 2: (-0.3, 0), 3: (0.3, 0)}
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-0.5, 3.5)
    for x in range(5):
        ax.axvline(x - 0.5, color='gray', linewidth=0.5)
    for y in range(5):
        ax.axhline(y - 0.5, color='gray', linewidth=0.5)
    # Goal and hazard
    ax.add_patch(plt.Rectangle((2.5, 2.5), 1, 1, color='green', alpha=0.3))
    ax.text(3, 3, '+1', ha='center', va='center', fontsize=12,
            fontweight='bold', color='green')
    ax.add_patch(plt.Rectangle((2.5, 1.5), 1, 1, color='red', alpha=0.3))
    ax.text(3, 2, '-1', ha='center', va='center', fontsize=12,
            fontweight='bold', color='red')
    for state, action in policy.items():
        dx, dy = arrow_map[action]
        ax.annotate('', xy=(state[0]+dx, state[1]+dy),
                    xytext=(state[0], state[1]),
                    arrowprops=dict(arrowstyle='->', lw=1.5,
                                    color='#333333'))
    ax.set_xticks(range(4))
    ax.set_xticklabels([f'x={i+1}' for i in range(4)])
    ax.set_yticks(range(4))
    ax.set_yticklabels([f'y={i+1}' for i in range(4)])
    ax.set_title(title)
    ax.set_aspect('equal')


def rolling_avg(data, window=50):
    return np.convolve(data, np.ones(window)/window, mode='valid')


## (불필요한 빈 함수 정의 제거)
def plot_learning_curves(rewards_ql, rewards_sarsa):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(rolling_avg(rewards_ql), label='Q-Learning', alpha=0.8)
    ax.plot(rolling_avg(rewards_sarsa), label='SARSA', alpha=0.8)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward (rolling avg)')
    ax.set_title('Q-Learning vs. SARSA Learning Curves')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('learning_curves.svg', bbox_inches='tight')
    plt.show()

def hyperparameter_sweep(env, n_episodes=1000, alphas=[0.01, 0.1, 0.5], rhos=[0.99, 0.995, 0.999]):
    fig, axes = plt.subplots(len(alphas), len(rhos), figsize=(14, 10), sharex=True, sharey=True)
    for i, alpha in enumerate(alphas):
        for j, rho in enumerate(rhos):
            np.random.seed(42)
            _, rewards = q_learning(env, n_episodes=n_episodes, alpha=alpha, epsilon_decay=rho)
            ax = axes[i, j]
            ax.plot(rolling_avg(rewards, 50), color='#1f77b4', alpha=0.8)
            ax.set_title(f'$\\alpha={alpha}$, $\\rho={rho}$', fontsize=10)
            ax.grid(True, alpha=0.3)
            if i == len(alphas) - 1:
                ax.set_xlabel('Episode')
            if j == 0:
                ax.set_ylabel('Reward')
    fig.suptitle('Q-Learning: Hyperparameter Sensitivity', fontsize=13)
    plt.tight_layout()
    plt.savefig('hyperparameter_sensitivity.svg', bbox_inches='tight')
    plt.show()


def value_iteration(env, gamma=0.99, theta=1e-5):
    V = {s: 0.0 for s in env.get_all_states()}
    policy = {s: 0 for s in env.get_all_states()}
    while True:
        delta = 0
        for s in env.get_all_states():
            v = V[s]
            q_sa = []
            for a in range(env.N_ACTIONS):
                # 80% intended, 10% left, 10% right
                probs = [0.0, 0.0, 0.0, 0.0]
                probs[a] = 0.8
                probs[(a + 1) % 4] = 0.1
                probs[(a - 1) % 4] = 0.1
                q = 0.0
                for real_a, p in enumerate(probs):
                    # simulate move
                    intended = env.ACTIONS[real_a]
                    nx = max(0, min(env.GRID_W - 1, s[0] + intended[0]))
                    ny = max(0, min(env.GRID_H - 1, s[1] + intended[1]))
                    next_s = (nx, ny)
                    if next_s == env.GOAL:
                        reward, done = 1.0, True
                    elif next_s == env.HAZARD:
                        reward, done = -1.0, True
                    else:
                        reward, done = env.LIVING_REWARD, False
                    q += p * (reward + gamma * (0 if done else V.get(next_s, 0.0)))
                q_sa.append(q)
            V[s] = max(q_sa)
            policy[s] = int(np.argmax(q_sa))
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break
    return V, policy

def compare_policies(policy1, policy2, states):
    match = 0
    total = 0
    for s in states:
        if policy1[s] == policy2[s]:
            match += 1
        total += 1
    return match, total

def print_policy_table(policy, title, env):
    arrows = ['↑', '↓', '←', '→']
    grid = [['' for _ in range(env.GRID_W)] for _ in range(env.GRID_H)]
    for (x, y), a in policy.items():
        grid[y][x] = arrows[a]
    print(f"{title} (arrow table):")
    for row in reversed(grid):
        print(' '.join(row))
    print()

if __name__ == "__main__":
    np.random.seed(42)
    env = WarehouseEnv()
    all_states = env.get_all_states()
    Q_ql, rewards_ql = q_learning(env, n_episodes=1000)
    Q_sarsa, rewards_sarsa = sarsa(env, n_episodes=1000)

    policy_ql = extract_policy(Q_ql, all_states, env.N_ACTIONS)
    policy_sarsa = extract_policy(Q_sarsa, all_states, env.N_ACTIONS)

    # Value Iteration (최적 정책)
    V_opt, policy_opt = value_iteration(env)

    # 정책 시각화 (Arrow plot)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    plot_policy(axes[0], policy_opt, 'Value Iteration')
    plot_policy(axes[1], policy_ql, 'Q-Learning')
    plot_policy(axes[2], policy_sarsa, 'SARSA')
    plt.tight_layout()
    plt.savefig('policy_comparison.svg', bbox_inches='tight')
    plt.show()

    # 정책 일치 상태 수 및 차이점
    matches_ql = sum(1 for s in all_states if policy_ql[s] == policy_opt[s])
    matches_sarsa = sum(1 for s in all_states if policy_sarsa[s] == policy_opt[s])
    print(f"Q-Learning:  {matches_ql}/{len(all_states)} states match optimal")
    print(f"SARSA:       {matches_sarsa}/{len(all_states)} states match optimal")
    print("\nDifferences:")
    for s in sorted(all_states):
        opt = policy_opt[s]
        ql = policy_ql[s]
        sa = policy_sarsa[s]
        if ql != opt or sa != opt:
            names = env.ACTION_NAMES
            label = f"({s[0]+1},{s[1]+1})"
            print(f"  {label}: VI={names[opt]}, Q-L={names[ql]}, "
                  f"SARSA={names[sa]}")

    # 학습 곡선
    plot_learning_curves(rewards_ql, rewards_sarsa)

    # 하이퍼파라미터 sweep
    hyperparameter_sweep(env)
