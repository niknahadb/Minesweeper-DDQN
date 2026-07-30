"""Train the Minesweeper DDQN agent.

Long-running: the released checkpoint is the product of days of wall-clock
training. Progress is appended to a CSV and the online network is checkpointed
periodically so an interrupted run is recoverable.
"""

import csv
import numpy as np
import os
from DDQN import DoubleDQNAgent
from datetime import datetime
from minesweeper import DIFFICULTIES, Minesweeper
from network import build_network

ENV_NAME = 'Minesweeper'
ROWDIM, COLDIM, MINE_COUNT = DIFFICULTIES['expert']

# Hyperparameters
LR_STAGES = [0.001, 0.0005, 0.00025, 0.000125, 0.0000625, 0.000025]
LR_MILESTONES = [0, 1e6, 3e6, 6e6, 10e6, 15e6]
GAMMA = 0.99
EPSILON_START, EPSILON_DECAY, EPSILON_MIN = 1.0, 0.99, 0.0
TAU = 1.0
BATCH_SIZE = 1024
MEMORY_CAP = BATCH_SIZE * 100
HOLDOUT_STATES = BATCH_SIZE
PER_ALPHA, PER_BETA_MIN, PER_BETA_MAX, PER_BETA_ANNEAL = 0.6, 0.4, 1.0, 50e6
PER_EPSILON = 0.01

# Training configuration
MAX_EPISODES = 1_000_000
STEPS_PER_EP = ROWDIM * COLDIM - MINE_COUNT
SOLVE_CONDITION = 365
MOVING_AVE_WINDOW = 100
TRAIN_INTERVAL = BATCH_SIZE // 2  # 2:1 gameplay-to-update ratio
MIN_MEM_REQ = 2 * BATCH_SIZE
TARGET_UPDATE_INTERVAL = 80 * TRAIN_INTERVAL
HOLDOUT_UPDATE_INTERVAL = 200 * TRAIN_INTERVAL
CHECKPOINT_INTERVAL = 5000  # Episodes between checkpoints

AGENT_PARAMS = {
    'ROWDIM': ROWDIM, 'COLDIM': COLDIM,
    'LR_PIECEWISE': LR_STAGES, 'LR_DECAY_STEPS': LR_MILESTONES,
    'GAMMA': GAMMA, 'EPSILON_INITIAL': EPSILON_START,
    'EPSILON_DECAY': EPSILON_DECAY, 'EPSILON_MIN': EPSILON_MIN,
    'TAU': TAU, 'EXPERIENCE_REPLAY_BATCH_SIZE': BATCH_SIZE,
    'AGENT_MEMORY_LIMIT': MEMORY_CAP, 'NUM_HOLDOUT_STATES': HOLDOUT_STATES,
    'PER_ALPHA': PER_ALPHA, 'PER_BETA_MIN': PER_BETA_MIN,
    'PER_BETA_MAX': PER_BETA_MAX, 'PER_BETA_ANNEAL_STEPS': PER_BETA_ANNEAL,
    'PER_EPSILON': PER_EPSILON,
}


def format_timestamp():
    return datetime.now().strftime('%d-%b-%Y(%H:%M:%S)')


def get_avg_q_value(states, agent):
    """Mean max-Q over a fixed holdout set: the standard DQN convergence signal."""
    return float(np.mean(np.amax(agent.online_network.predict(states, verbose=0), axis=1)))


def train():
    env = Minesweeper(ROWDIM, COLDIM, MINE_COUNT, seed=1)
    agent = DoubleDQNAgent(build_network(ROWDIM, COLDIM, LR_STAGES[0]),
                           build_network(ROWDIM, COLDIM, LR_STAGES[0]),
                           **AGENT_PARAMS)

    os.makedirs('model', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    log_path = f'logs/train_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    scores, holdout_q_values = [], []

    with open(log_path, 'w', newline='') as log_file:
        writer = csv.writer(log_file)
        writer.writerow(['episode', 'score', 'won', 'moving_avg', 'holdout_q', 'epsilon', 'lrate', 'steps'])

        for episode in range(1, MAX_EPISODES + 1):
            state = env.reset()
            for _ in range(STEPS_PER_EP):
                action, net_input, _ = agent.act(state)
                next_state, reward, done = env.step(action)
                agent.remember(state, action, reward, next_state, done, net_input)
                state = next_state
                agent.steps += 1

                if agent.memory_length >= MIN_MEM_REQ:
                    if agent.steps % TRAIN_INTERVAL == 0:
                        agent.experience_replay()
                    if agent.steps % TARGET_UPDATE_INTERVAL == 0:
                        agent.update_target_network()
                    if agent.steps % HOLDOUT_UPDATE_INTERVAL == 0:
                        holdout_q_values.append(
                            get_avg_q_value(np.concatenate(agent.holdout_states, axis=0), agent))
                    agent.update_beta()

                if done:
                    break

            scores.append(env.score)
            if agent.memory_length >= MIN_MEM_REQ:
                agent.update_epsilon()

            avg_recent = float(np.mean(scores[-MOVING_AVE_WINDOW:]))
            latest_q = holdout_q_values[-1] if holdout_q_values else float('nan')
            outcome = 'loss' if env.explosion else 'win'
            print(f'Ep {episode} Score {env.score} ({outcome}) | Avg: {avg_recent:.2f}, '
                  f'Q: {latest_q:.2f}, Epsilon: {agent.epsilon:.3f}, LR: {agent.lrate:.3E}')
            writer.writerow([episode, env.score, int(not env.explosion), f'{avg_recent:.3f}',
                             f'{latest_q:.4f}', f'{agent.epsilon:.5f}', f'{agent.lrate:.6E}',
                             agent.steps])
            log_file.flush()

            if episode % CHECKPOINT_INTERVAL == 0:
                agent.save_model_to_disk(ENV_NAME, str(episode), format_timestamp())

            if len(scores) >= MOVING_AVE_WINDOW and avg_recent >= SOLVE_CONDITION:
                print(f'Solved in {episode} episodes')
                break

    agent.save_model_to_disk(ENV_NAME, str(episode), format_timestamp())
    print(f'Training log written to {log_path}')
    return np.array(scores), holdout_q_values


if __name__ == '__main__':
    train()
