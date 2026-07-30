"""Live Minesweeper demo: watch an untrained and a trained DDQN play expert boards.

Both agents draw the same board sequence, so game 1 is an identical minefield for
each. They restart independently, which is the point of the side-by-side: the
untrained network piles up losses while the trained one is still clearing its
first board.

    python play_minesweeper.py                      # untrained vs trained
    python play_minesweeper.py --mode trained       # trained only
    python play_minesweeper.py --no-heatmap         # hide the Q-value overlay

Keys: Esc or Q to quit.
"""

import argparse
import keras
import numpy as np
import time
from minesweeper import DIFFICULTIES, HIDDEN, Minesweeper
from network import DEFAULT_MODEL, build_network, encode_boards, load_network
from renderer import BoardRenderer


class AgentRunner:
    """Drives one Q-network through a sequence of seeded boards."""

    def __init__(self, label, net, rowdim, coldim, mine_count, base_seed):
        self.label = label
        self.net = net
        self.base_seed = base_seed
        self.env = Minesweeper(rowdim, coldim, mine_count)
        self.wins = 0
        self.games_played = 0
        self.q_values = None
        self.hold_until = 0.0
        self.new_game()

    def new_game(self):
        self.env.seed(self.base_seed + self.games_played)
        self.env.reset()
        self.q_values = None

    def step(self):
        board = self.env.playerfield
        hidden = board.flatten() == HIDDEN
        if self.net is None:
            action = int(np.random.choice(np.flatnonzero(hidden)))
            self.q_values = None
        else:
            q_values = np.asarray(self.net(encode_boards(board), training=False))[0]
            self.q_values = np.ma.masked_array(q_values, mask=~hidden)
            action = int(np.argmax(self.q_values))

        self.env.step(action)
        if self.env.done:
            self.games_played += 1
            self.wins += not self.env.explosion
            self.q_values = None

    def tick(self, now, hold_seconds, target_games):
        """Advance one move, or restart after pausing on a finished board."""
        if not self.env.done:
            self.step()
            if self.env.done:
                self.hold_until = now + hold_seconds
        elif now >= self.hold_until and self.games_played < target_games:
            self.new_game()

    def panel(self, show_heatmap):
        win_rate = self.wins / self.games_played * 100 if self.games_played else 0.0
        status = None if not self.env.done else ('loss' if self.env.explosion else 'win')
        return {
            'board': self.env.playerfield,
            'q_values': self.q_values if show_heatmap else None,
            'status': status,
            'stats': (f'{self.wins}/{self.games_played} wins  ({win_rate:.1f}%)'
                      f'   ·   {self.env.score} tiles revealed'),
        }


def make_network(kind, model_path, rowdim, coldim, seed):
    if kind == 'random':
        return None
    if kind == 'trained':
        return load_network(model_path, rowdim, coldim)
    keras.utils.set_random_seed(seed)  # Reproducible random initialization
    return build_network(rowdim, coldim)


def build_runners(mode, model_path, rowdim, coldim, mine_count, seed):
    specs = {
        'versus': [('Untrained  ·  random init', 'untrained'),
                   ('Trained  ·  25k episodes', 'trained')],
        'trained': [('Trained  ·  25k episodes', 'trained')],
        'untrained': [('Untrained  ·  random init', 'untrained')],
        'random': [('Random moves', 'random')],
    }[mode]
    return [AgentRunner(label, make_network(kind, model_path, rowdim, coldim, seed),
                        rowdim, coldim, mine_count, seed)
            for label, kind in specs]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=['versus', 'trained', 'untrained', 'random'],
                        default='versus')
    parser.add_argument('--games', type=int, default=5, help='games for the rightmost agent to finish')
    parser.add_argument('--difficulty', choices=sorted(DIFFICULTIES), default='expert')
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--delay', type=float, default=0.12, help='seconds between moves')
    parser.add_argument('--hold', type=float, default=1.6, help='seconds to pause on a finished board')
    parser.add_argument('--tile-size', type=int, default=None, help='pixels per tile (default: fit screen)')
    parser.add_argument('--no-heatmap', dest='heatmap', action='store_false',
                        help='hide the per-tile Q-value overlay')
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()

    rowdim, coldim, mine_count = DIFFICULTIES[args.difficulty]
    np.random.seed(args.seed)
    runners = build_runners(args.mode, args.model, rowdim, coldim, mine_count, args.seed)

    renderer = BoardRenderer([r.label for r in runners], rowdim, coldim, args.tile_size,
                             caption=f'Minesweeper DDQN  ·  {args.difficulty}')
    primary = runners[-1]
    running = True

    while running and primary.games_played < args.games:
        running = renderer.pump()
        now = time.time()
        for runner in runners:
            runner.tick(now, args.hold, args.games)
        renderer.draw([r.panel(args.heatmap) for r in runners])
        time.sleep(args.delay)

    if running:
        time.sleep(args.hold)
    renderer.close()

    print()
    for runner in runners:
        rate = runner.wins / runner.games_played * 100 if runner.games_played else 0.0
        print(f'{runner.label:32s} {runner.wins:3d}/{runner.games_played:<3d} wins  ({rate:.1f}%)')


if __name__ == '__main__':
    main()
