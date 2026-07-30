import numpy as np
import pygame
from minesweeper import EXPLODED, FLAG, HIDDEN, MINE

TILE_ASSET_SIZE = 32
TITLE_HEIGHT = 38
STATS_HEIGHT = 34
PANEL_GAP = 22
MARGIN = 18

BACKGROUND = (14, 16, 22)
PANEL_BACKGROUND = (24, 27, 36)
TITLE_COLOR = (236, 239, 244)
MUTED_COLOR = (138, 148, 168)
WIN_COLOR = (64, 208, 128)
LOSS_COLOR = (232, 78, 78)


def _tile_asset_paths():
    paths = {value: f'img/{value}.jpg' for value in range(9)}
    paths[HIDDEN] = 'img/hidden.jpg'
    paths[MINE] = 'img/mine.jpg'
    paths[EXPLODED] = 'img/explode.jpg'
    paths[FLAG] = 'img/flag.jpg'
    return paths


def q_heat_color(fraction):
    """Map a normalized Q-value to red (agent expects a mine) through green (safe)."""
    stops = [(0.0, (206, 52, 52)), (0.5, (208, 168, 52)), (1.0, (52, 200, 104))]
    for (low, low_color), (high, high_color) in zip(stops, stops[1:]):
        if fraction <= high:
            span = (fraction - low) / (high - low)
            return tuple(int(a + (b - a) * span) for a, b in zip(low_color, high_color))
    return stops[-1][1]


class BoardRenderer:
    """Draws one or more Minesweeper boards side by side in a single window."""

    def __init__(self, panel_titles, rowdim, coldim, tile_size=None, caption='Minesweeper DDQN'):
        pygame.init()
        pygame.mixer.quit()
        self.panel_titles = panel_titles
        self.rowdim = rowdim
        self.coldim = coldim
        self.tile_size = tile_size or self._fit_tile_size(len(panel_titles))

        self.board_width = self.coldim * self.tile_size
        self.board_height = self.rowdim * self.tile_size
        self.panel_height = TITLE_HEIGHT + self.board_height + STATS_HEIGHT
        width = MARGIN * 2 + len(panel_titles) * self.board_width + PANEL_GAP * (len(panel_titles) - 1)
        height = MARGIN * 2 + self.panel_height

        self.display = pygame.display.set_mode((width, height))
        pygame.display.set_caption(caption)

        self.title_font = pygame.font.SysFont('Helvetica Neue,Helvetica,Arial', 21, bold=True)
        self.stats_font = pygame.font.SysFont('Helvetica Neue,Helvetica,Arial', 17)
        self.tiles = {
            value: pygame.transform.smoothscale(
                pygame.image.load(path).convert(), (self.tile_size, self.tile_size))
            for value, path in _tile_asset_paths().items()
        }

    def _fit_tile_size(self, num_panels):
        """Pick the largest tile size that keeps the window on screen."""
        info = pygame.display.Info()
        usable_width = info.current_w * 0.92 - MARGIN * 2 - PANEL_GAP * (num_panels - 1)
        usable_height = info.current_h * 0.82 - MARGIN * 2 - TITLE_HEIGHT - STATS_HEIGHT
        by_width = usable_width / (num_panels * self.coldim)
        by_height = usable_height / self.rowdim
        return max(12, min(TILE_ASSET_SIZE, int(min(by_width, by_height))))

    def panel_origin(self, index):
        x = MARGIN + index * (self.board_width + PANEL_GAP)
        return x, MARGIN

    def draw(self, panels):
        """Render every panel. Each panel is a dict with board/title/stats/q_values/status."""
        self.display.fill(BACKGROUND)
        for index, panel in enumerate(panels):
            self._draw_panel(index, panel)
        pygame.display.update()

    def _draw_panel(self, index, panel):
        origin_x, origin_y = self.panel_origin(index)
        pygame.draw.rect(
            self.display, PANEL_BACKGROUND,
            pygame.Rect(origin_x - 8, origin_y - 8, self.board_width + 16, self.panel_height + 16),
            border_radius=10)

        title = self.title_font.render(self.panel_titles[index], True, TITLE_COLOR)
        self.display.blit(title, (origin_x, origin_y + 6))

        board_y = origin_y + TITLE_HEIGHT
        board = panel['board']
        for row in range(self.rowdim):
            for col in range(self.coldim):
                self.display.blit(self.tiles[int(board[row, col])],
                                  (origin_x + col * self.tile_size, board_y + row * self.tile_size))

        if panel.get('q_values') is not None:
            self._draw_q_overlay(panel['q_values'], origin_x, board_y)

        self._draw_stats(panel, origin_x, board_y + self.board_height)

    def _draw_q_overlay(self, q_values, origin_x, board_y):
        """Tint each hidden tile by how safe the network believes it is."""
        valid = np.ma.compressed(q_values)
        if valid.size == 0:
            return
        low, high = float(valid.min()), float(valid.max())
        span = high - low or 1.0
        best_action = int(np.argmax(q_values))

        overlay = pygame.Surface((self.tile_size, self.tile_size), pygame.SRCALPHA)
        for action in np.ma.nonzero(~np.ma.getmaskarray(q_values))[0]:
            row, col = divmod(int(action), self.coldim)
            x, y = origin_x + col * self.tile_size, board_y + row * self.tile_size
            overlay.fill((*q_heat_color((float(q_values[action]) - low) / span), 165))
            self.display.blit(overlay, (x, y))

        row, col = divmod(best_action, self.coldim)
        pygame.draw.rect(
            self.display, (255, 255, 255),
            pygame.Rect(origin_x + col * self.tile_size, board_y + row * self.tile_size,
                        self.tile_size, self.tile_size), width=2)

    def _draw_stats(self, panel, origin_x, stats_y):
        stats = self.stats_font.render(panel.get('stats', ''), True, MUTED_COLOR)
        self.display.blit(stats, (origin_x, stats_y + 8))

        status = panel.get('status')
        if status:
            color = WIN_COLOR if status == 'win' else LOSS_COLOR
            label = self.stats_font.render('VICTORY' if status == 'win' else 'DEFEAT', True, color)
            self.display.blit(label, (origin_x + self.board_width - label.get_width(), stats_y + 8))

    def pump(self):
        """Drain the event queue. Returns False once the user closes the window."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                return False
        return True

    def close(self):
        pygame.quit()
