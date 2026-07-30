"""Plot the learning-rate schedule and, if available, a training run's curves.

    python plot_training.py --schedule
    python plot_training.py --log logs/train_20260729_145238.csv

The schedule plot is derived purely from the hyperparameters in
train_minesweeper.py, so it is reproducible without retraining. The curve plots
require a CSV written by an actual training run.
"""

import argparse
import csv
import matplotlib.pyplot as plt
import numpy as np
from DDQN import DoubleDQNAgent
from train_minesweeper import AGENT_PARAMS, MOVING_AVE_WINDOW


def plot_lr_schedule(ax):
    # Networks are unused by the schedule logic, and a tiny buffer keeps setup cheap
    agent = DoubleDQNAgent(None, None, **dict(AGENT_PARAMS, AGENT_MEMORY_LIMIT=2))
    steps, rates = agent.preview_lrate_schedule()
    ax.plot(steps / 1e6, rates)
    ax.set_xlabel('Training steps (millions)')
    ax.set_ylabel('Learning rate')
    ax.set_yscale('log')
    ax.set_title('Piecewise-linear learning rate schedule')
    ax.grid(alpha=0.3)


def read_log(path):
    with open(path, newline='') as handle:
        rows = list(csv.DictReader(handle))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def moving_average(values, window):
    if len(values) < window:
        return np.array([]), np.array([])
    cumsum = np.cumsum(values, dtype=float)
    cumsum[window:] -= cumsum[:-window]
    return np.arange(window, len(values) + 1), cumsum[window - 1:] / window


def plot_scores(ax, log):
    ax.plot(log['episode'], log['score'], alpha=0.25, linewidth=0.6, label='Episode score')
    x, y = moving_average(log['score'], MOVING_AVE_WINDOW)
    if len(x):
        ax.plot(x, y, label=f'{MOVING_AVE_WINDOW}-episode moving average')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Tiles revealed')
    ax.set_title('Training progress')
    ax.legend()
    ax.grid(alpha=0.3)


def plot_win_rate(ax, log):
    x, y = moving_average(log['won'], MOVING_AVE_WINDOW)
    if len(x):
        ax.plot(x, y * 100)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Win rate (%)')
    ax.set_title(f'Win rate ({MOVING_AVE_WINDOW}-episode window)')
    ax.grid(alpha=0.3)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--log', help='training CSV written by train_minesweeper.py')
    parser.add_argument('--schedule', action='store_true', help='plot the learning rate schedule')
    parser.add_argument('--save', help='write the figure to this path instead of showing it')
    args = parser.parse_args()

    if not args.log and not args.schedule:
        parser.error('pass --schedule and/or --log')

    panels = (['schedule'] if args.schedule else []) + (['scores', 'winrate'] if args.log else [])
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4.5), squeeze=False)

    log = read_log(args.log) if args.log else None
    for ax, panel in zip(axes[0], panels):
        if panel == 'schedule':
            plot_lr_schedule(ax)
        elif panel == 'scores':
            plot_scores(ax, log)
        else:
            plot_win_rate(ax, log)

    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=150)
        print(f'Wrote {args.save}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
