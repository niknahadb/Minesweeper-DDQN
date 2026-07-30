import keras
import numpy as np
from keras.layers import Conv2D, Flatten, Input
from keras.optimizers import Adam

CONV_LAYERS = 7
CONV_FILTERS = 64
NUM_CHANNELS = 9  # One-hot planes for tile values 0-8
DEFAULT_MODEL = 'model/Minesweeper_model_online_386924.h5'


def build_network(rowdim, coldim, learning_rate=None):
    """All-convolutional Q-network mapping a one-hot board to one Q-value per tile.

    There are no fully connected layers: with 3x3 'same' convolutions throughout,
    a tile's Q-value depends only on its local neighbourhood, which is what makes
    the 480-action output tractable.
    """
    net = keras.Sequential(
        [Input(shape=(rowdim, coldim, NUM_CHANNELS))]
        + [Conv2D(CONV_FILTERS, (3, 3), padding='same', activation='relu')
           for _ in range(CONV_LAYERS)]
        + [Conv2D(1, (1, 1), padding='same', activation='linear'), Flatten()]
    )
    if learning_rate is not None:
        net.compile(optimizer=Adam(learning_rate=learning_rate), loss='mse')
    return net


def load_network(path, rowdim, coldim, learning_rate=None):
    """Restore a checkpoint into a freshly built graph.

    The released checkpoint was written by Keras 2, whose stored `batch_input_shape`
    Keras 3 cannot deserialize. Rebuilding the architecture and loading weights
    topologically sidesteps that without touching the saved weights.
    """
    net = build_network(rowdim, coldim, learning_rate)
    net.load_weights(path)
    return net


def encode_boards(states):
    """One-hot encode a batch of integer boards into (batch, rows, cols, 9).

    Hidden tiles, mines and flags encode as all-zero vectors so the network is
    never told that "hidden" sits numerically next to "8 adjacent mines".
    """
    states = np.asarray(states)
    if states.ndim == 2:
        states = states[np.newaxis, ...]
    batch, rowdim, coldim = states.shape
    encoded = np.zeros((batch, rowdim, coldim, NUM_CHANNELS), dtype=np.float32)
    for tile_num in range(NUM_CHANNELS):
        idx0, idx1, idx2 = np.where(states == tile_num)
        encoded[idx0, idx1, idx2, tile_num] = 1
    return encoded
