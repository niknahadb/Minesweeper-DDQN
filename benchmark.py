"""Headless win-rate benchmark for the Minesweeper DDQN agent.

Runs many boards concurrently and batches the forward passes, so a statistically
meaningful sample of expert games finishes in minutes rather than an hour.

    python benchmark.py --agent trained --games 1000
    python benchmark.py --agent untrained --games 1000
"""

import argparse
import keras
import numpy as np
import time
from minesweeper import DIFFICULTIES, HIDDEN, Minesweeper
from network import DEFAULT_MODEL, build_network, encode_boards, load_network


def wilson_interval(wins, total, z=1.96):
    """95% confidence interval for a win rate. Accurate for small counts, unlike a normal approximation."""
    if total == 0:
        return 0.0, 0.0
    p = wins / total
    denominator = 1 + z ** 2 / total
    center = (p + z ** 2 / (2 * total)) / denominator
    margin = z * np.sqrt(p * (1 - p) / total + z ** 2 / (4 * total ** 2)) / denominator
    return center - margin, center + margin


def greedy_actions(net, boards):
    """Batched greedy action selection with revealed tiles masked out."""
    hidden = boards.reshape(len(boards), -1) == HIDDEN
    if net is None:  # Uniform-random baseline over legal moves
        return np.array([np.random.choice(np.flatnonzero(row)) for row in hidden])
    q_values = np.asarray(net(encode_boards(boards), training=False))
    return np.argmax(np.where(hidden, q_values, -np.inf), axis=1)


def evaluate(net, num_games, rowdim, coldim, mine_count, concurrency, seed, report_every):
    """Play num_games to completion, keeping `concurrency` boards in flight at once."""
    concurrency = min(concurrency, num_games)
    next_seed = seed
    active = []  # (env, seed) so won games can be replayed in the live demo
    for _ in range(concurrency):
        env = Minesweeper(rowdim, coldim, mine_count, seed=next_seed)
        env.reset()
        active.append((env, next_seed))
        next_seed += 1

    started = concurrency
    wins = 0
    finished = 0
    scores = []
    moves = []
    winning_seeds = []
    start_time = time.time()

    while active:
        boards = np.array([env.playerfield for env, _ in active])
        actions = greedy_actions(net, boards)

        still_active = []
        for (env, env_seed), action in zip(active, actions):
            _, _, done = env.step(int(action))
            if not done:
                still_active.append((env, env_seed))
                continue

            finished += 1
            scores.append(env.score)
            moves.append(env.move_num)
            if not env.explosion:
                wins += 1
                winning_seeds.append(env_seed)
            if report_every and finished % report_every == 0:
                rate = finished / (time.time() - start_time)
                print(f'  {finished}/{num_games} games | win rate {wins / finished * 100:5.2f}% '
                      f'| {rate:.1f} games/s')
            if started < num_games:
                env = Minesweeper(rowdim, coldim, mine_count, seed=next_seed)
                env.reset()
                still_active.append((env, next_seed))
                next_seed += 1
                started += 1
        active = still_active

    return {
        'games': finished,
        'wins': wins,
        'win_rate': wins / finished * 100,
        'interval': tuple(bound * 100 for bound in wilson_interval(wins, finished)),
        'mean_score': float(np.mean(scores)),
        'mean_moves': float(np.mean(moves)),
        'winning_seeds': sorted(winning_seeds),
        'elapsed': time.time() - start_time,
    }


def build_agent_network(agent, model_path, rowdim, coldim, seed):
    if agent == 'random':
        return None
    if agent == 'trained':
        return load_network(model_path, rowdim, coldim)
    keras.utils.set_random_seed(seed)  # Reproducible random initialization
    return build_network(rowdim, coldim)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--agent', choices=['trained', 'untrained', 'random'], default='trained',
                        help='trained checkpoint, an identically-shaped random-init CNN, or uniform random moves')
    parser.add_argument('--games', type=int, default=1000)
    parser.add_argument('--difficulty', choices=sorted(DIFFICULTIES), default='expert')
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--concurrency', type=int, default=256,
                        help='boards in flight per batched forward pass')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--report-every', type=int, default=100, help='0 disables progress output')
    parser.add_argument('--show-winning-seeds', type=int, default=0, metavar='N',
                        help='print N seeds the agent won on, to replay in play_minesweeper.py')
    args = parser.parse_args()

    rowdim, coldim, mine_count = DIFFICULTIES[args.difficulty]
    np.random.seed(args.seed)
    net = build_agent_network(args.agent, args.model, rowdim, coldim, args.seed)

    print(f'\n{args.agent.upper()} agent | {args.difficulty} '
          f'({rowdim}x{coldim}, {mine_count} mines) | {args.games} games')
    if net is not None:
        print(f'Network parameters: {net.count_params():,}')
    print('-' * 68)

    results = evaluate(net, args.games, rowdim, coldim, mine_count,
                       args.concurrency, args.seed, args.report_every)

    low, high = results['interval']
    print('-' * 68)
    print(f"Win rate      : {results['win_rate']:.2f}%  ({results['wins']}/{results['games']})")
    print(f"95% CI        : [{low:.2f}%, {high:.2f}%]")
    print(f"Mean score    : {results['mean_score']:.1f} tiles revealed")
    print(f"Mean moves    : {results['mean_moves']:.1f}")
    print(f"Elapsed       : {results['elapsed']:.1f}s "
          f"({results['games'] / results['elapsed']:.1f} games/s)")

    if args.show_winning_seeds and results['winning_seeds']:
        seeds = results['winning_seeds'][:args.show_winning_seeds]
        print(f"\nSeeds the agent won on (replay with "
              f"`python play_minesweeper.py --seed <n> --games 1`):")
        print('  ' + ', '.join(str(s) for s in seeds))


if __name__ == '__main__':
    main()
