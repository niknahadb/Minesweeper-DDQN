import numpy as np
from collections import deque

# Tile encodings shared by the environment and the renderer.
HIDDEN = 9
MINE = -1
EXPLODED = -2
FLAG = -3

# Standard Minesweeper board presets as (rows, columns, mines).
DIFFICULTIES = {
    'beginner': (9, 9, 10),
    'intermediate': (16, 16, 40),
    'expert': (16, 30, 99),
}


class Minesweeper:
    """Gym-style Minesweeper environment.

    Holds no agent logic and no rendering: step/reset/seed return plain NumPy
    state so the same environment drives both training and the live demo.
    """

    def __init__(self, rowdim, coldim, mine_count, seed=None):
        self.rowdim = rowdim
        self.coldim = coldim
        self.mine_count = mine_count
        self.minefield = np.zeros((rowdim, coldim), dtype='int')
        self.playerfield = np.ones((rowdim, coldim), dtype='int') * HIDDEN
        self.explosion = False
        self.done = False
        self.score = 0
        self.move_num = 0
        self.np_random = np.random.RandomState(seed)

    def seed(self, seed=None):
        """Reseed mine placement so runs are reproducible across agents."""
        self.np_random = np.random.RandomState(seed)
        return [seed]

    def generate_field(self, first_action):
        """
        Place mines randomly except for the first revealed tile.
        first_action is a flattened index where the user clicked first.
        """
        first_row, first_col = divmod(first_action, self.coldim)
        # Create a list of all possible tile indices except the first click
        all_positions = [(r, c) for r in range(self.rowdim) for c in range(self.coldim)
                         if not (r == first_row and c == first_col)]
        # Randomly choose positions for mines
        mine_positions = self.np_random.choice(len(all_positions), self.mine_count, replace=False)
        # Set mines
        for pos_index in mine_positions:
            r, c = all_positions[pos_index]
            self.minefield[r, c] = MINE
        # Calculate adjacent mine counts
        for r in range(self.rowdim):
            for c in range(self.coldim):
                if self.minefield[r, c] == MINE:
                    continue
                self.minefield[r, c] = self.count_adjacent_mines(r, c)

    def count_adjacent_mines(self, row, col):
        """
        Return the number of mines surrounding the tile at (row, col).
        """
        count = 0
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                rr = row + dr
                cc = col + dc
                if 0 <= rr < self.rowdim and 0 <= cc < self.coldim:
                    if self.minefield[rr, cc] == MINE:
                        count += 1
        return count

    def auto_reveal_tiles(self, action):
        """
        Perform a flood fill from the clicked tile if it is 0 (i.e., no adjacent mines).
        Reveals all connected zero tiles and their non-zero neighbors.
        """
        stack = deque([action])
        revealed_count = 0
        while stack:
            current = stack.pop()
            row, col = divmod(current, self.coldim)
            if self.playerfield[row, col] == HIDDEN:  # If hidden, reveal now
                self.playerfield[row, col] = self.minefield[row, col]
                revealed_count += 1
                # If this tile is also 0, reveal neighbors
                if self.minefield[row, col] == 0:
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            rr = row + dr
                            cc = col + dc
                            if 0 <= rr < self.rowdim and 0 <= cc < self.coldim:
                                if self.playerfield[rr, cc] == HIDDEN:  # Still hidden
                                    stack.append(rr * self.coldim + cc)
        # Flatten the updated self.playerfield for uniform handling in step
        flattened = self.playerfield.flatten()
        return flattened, revealed_count

    def step(self, action):
        # If this is the first move, generate a new board with mines placed
        if self.move_num == 0:
            self.generate_field(action)

        # Flatten current playerfield and actual minefield for indexing
        state = self.playerfield.flatten()
        minefield_state = self.minefield.flatten()

        # Reveal the clicked tile
        state[action] = minefield_state[action]

        # Count how many remain hidden
        num_hidden_tiles = np.count_nonzero(state == HIDDEN)

        # If this tile was a mine, game over
        if state[action] == MINE:
            self.done = True
            self.explosion = True
            reward = -1
            score = 0
            # Reveal all mines and mark the exploded one
            state = self.minefield.flatten()
            state[action] = EXPLODED

        # If all non-mine tiles revealed, game is won
        elif num_hidden_tiles == self.mine_count:
            self.done = True
            reward = 1.0
            score = 1

        # If tile is 0, auto reveal
        elif state[action] == 0:
            state, revealed_count = self.auto_reveal_tiles(action)
            num_hidden_tiles = np.count_nonzero(state == HIDDEN)
            self.done = (num_hidden_tiles == self.mine_count)
            reward = 1.0 if self.done else 0.1
            score = revealed_count  # or some weighting if preferred

        # Otherwise, just a normal reveal
        else:
            self.done = False
            reward = 0.1
            score = 1

        self.playerfield = state.reshape(self.rowdim, self.coldim)
        if self.done and not self.explosion:
            # Every tile still hidden on a win is a mine, so flag them for display
            self.playerfield[self.playerfield == HIDDEN] = FLAG

        self.score += score
        self.move_num += 1
        return self.playerfield, reward, self.done

    def reset(self):
        self.score = 0
        self.move_num = 0
        self.explosion = False
        self.done = False
        self.minefield = np.zeros((self.rowdim, self.coldim), dtype='int')
        self.playerfield = np.ones((self.rowdim, self.coldim), dtype='int') * HIDDEN
        return self.playerfield
