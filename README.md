# Training an AI agent using a Double Deep Q-Network to Play Minesweeper at Expert Difficulty

![Agent playing Minesweeper](img/Minesweeper_Agent_Playing.gif "Winning at Minesweeper!")

## Overview

I trained an AI agent using a Double Deep Q-Network (DDQN) to play Minesweeper at expert-level (16×30 grid with 99 mines). Over 25,000 games, the agent achieved a win rate of 23.6%, significantly surpassing the average human win rate of around 3%. The implementation primarily uses Python, Keras, and Tensorflow. The agent employs prioritized experience replay, precise state representations, and a specialized convolutional neural network architecture designed to preserve spatial locality, demonstrating  the feasibility and technical intricacies of applying reinforcement learning to a highly combinatorial game environment.

## Results

Every number below is reproducible with `benchmark.py` on the checkpoint in `model/`. Intervals are Wilson 95% confidence intervals.

| Difficulty | Board | Mines | Agent | Games | Win rate | 95% CI |
|---|---|---|---|---|---|---|
| Expert | 16×30 | 99 | **Trained** | 1000 | **24.9%** | [22.3%, 27.7%] |
| Expert | 16×30 | 99 | Untrained CNN (same shape) | 1000 | 0.0% | [0.0%, 0.4%] |
| Expert | 16×30 | 99 | Uniform-random legal moves | 1000 | 0.0% | [0.0%, 0.4%] |
| Intermediate | 16×16 | 40 | Trained, zero-shot | 1000 | 66.7% | [63.7%, 69.6%] |
| Beginner | 9×9 | 10 | Trained, zero-shot | 1000 | 80.9% | [78.4%, 83.2%] |

The untrained network is architecturally identical and randomly initialized; it survives an average of 4.2 moves. The trained agent averages 120 moves and 220 revealed tiles per game.

The intermediate and beginner rows are **zero-shot**: the network was only ever trained on 16×30 boards. Because the architecture is fully convolutional, the same 226,881 weights apply to any board size without retraining or reshaping.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python play_minesweeper.py                  # untrained vs trained, side by side
python benchmark.py --agent trained         # reproduce the expert win rate
```

| Script | Purpose |
|---|---|
| `play_minesweeper.py` | Live pygame demo with a per-tile Q-value heatmap |
| `benchmark.py` | Headless win-rate measurement with confidence intervals |
| `train_minesweeper.py` | Training loop; logs to CSV and checkpoints periodically |
| `plot_training.py` | Learning-rate schedule and training curves |
| `minesweeper.py` | Gym-style environment (no agent logic, no rendering) |
| `network.py` | Q-network definition, checkpoint loading, one-hot encoding |
| `DDQN.py` | Agent: epsilon-greedy policy, prioritized replay, target updates |
| `renderer.py` | pygame renderer that draws several boards in one window |

The released checkpoint was written by Keras 2. `network.load_network()` rebuilds the graph and restores the weights topologically, because Keras 3 cannot deserialize the `batch_input_shape` field that Keras 2 stored.

## Reinforcement Learning with DDQN

Rather than storing every possible state–action pair in a table, deep Q-learning uses a neural network to approximate Q-values. In Minesweeper, there are far too many combinations to handle tabularly. The agent interacts with an environment that follows the OpenAI Gym philosophy — `step()`, `reset()`, and `seed()` provide states and rewards, without embedding any agent-specific logic or rendering.

Standard Q-learning suffers from "maximization bias," where stochastic rewards can mislead a single network into favoring suboptimal actions. To address this, I used two networks:

- **Online network** selects the action with the highest estimated Q-value.
- **Target network** evaluates the chosen action's Q-value in the next state.

By updating only the online network's weights during training and periodically copying them to the target network, the DDQN setup reduces bias and improves stability.

## Prioritized Experience Replay

Experience replay breaks up correlations in sequential data by sampling past transitions uniformly, but this can underweight rare, high-impact experiences — namely, the final winning or losing moves. To remedy this, I adopted proportional prioritized replay, which ranks transitions by their temporal-difference error and samples accordingly, backed by a sum tree for O(log n) sampling and updates. I also applied importance-sampling weights to correct for the introduced bias. This approach:

- Speeds up learning past early plateaus
- Ensures that terminal transitions receive sufficient training attention

After switching from uniform to prioritized replay, the agent escaped a stubborn 5–10% win-rate plateau within the first day of training.

## State and Action Representation

Instead of converting the Minesweeper board into images, I represent the grid as a NumPy integer array where values 0–8 correspond to revealed tile counts, 9 denotes an unrevealed tile, and −1 represents a mine (which immediately terminates the episode). For neural network input, each tile's value is one-hot encoded into nine channels; unrevealed tiles are all zeros. This avoids implying that "unrevealed" sits numerically adjacent to "8 adjacent mines." To improve efficiency, both the raw integer state and its one-hot encoding are stored in each replay entry, so the encoding step is not repeated on every sample.

Actions correspond to selecting one of 480 grid positions. Already-revealed tiles are masked out using NumPy's masked arrays, ensuring that the agent only considers valid moves under an ε-greedy policy.

## Neural Network Architecture

My initial design included convolutional layers followed by fully connected (FC) layers, mirroring classic image classifiers like VGG or AlexNet. However, the FC layers introduced spurious connections between distant tiles, which hindered learning. The final architecture consists exclusively of convolutional layers:

1. Seven Conv2D layers with 64 filters of size 3×3, each followed by ReLU activation and "same" padding.
2. A final Conv2D layer with a single 1×1 filter and linear activation, producing a 16×30×1 output.
3. A flattening step converts this output to a 480-element Q-value vector.

This design preserves locality while keeping the total parameter count to **226,881**. Two things are worth stating precisely:

- **Receptive field.** Seven stacked 3×3 convolutions give each output a **15×15** receptive field, not 3×3: every 3×3 layer extends the radius by one tile, so radius 7 → 15×15 (verified empirically by gradient tracing). That is wide enough for real constraint propagation across a cluster of revealed numbers, while still far short of the whole board.
- **What the FC layers cost.** A `Dense(480)` on the final 16×30×64 feature map would add **14,746,080** parameters — 65× the entire all-convolutional network — and would wire every tile to every other tile, inviting spurious long-range correlations that the model then has to spend capacity suppressing.

Removing the FC layers is also what makes the zero-shot transfer in the results table possible: with no dense layer, no input size is baked into the weights.

## Hyperparameter Tuning

Optimizing every parameter over a multi-day training cycle is impractical, so I focused on those with the greatest impact:

- **Epsilon decay**: A decay rate of 0.99 per episode allowed enough exploration early on, helping the agent break through an average score plateau around 130 points.
- **Play-to-train ratio**: Instead of training every four steps (as in Atari), I increased batch size to 1024 and updated once every 512 gameplay steps, a 2:1 ratio of samples trained to steps played, which accelerated convergence.
- **Learning rate schedule**: Constant rates outperformed very small ones, but the highest rates caused score "dropouts." The shipped schedule decays piecewise-linearly from 1e-3 to 2.5e-5 across 15M steps (`plot_training.py --schedule`).

## Mine Generation Bug

Early in development, I used two different `randint` conventions: one inclusive on both ends and one exclusive on the upper bound. This mistake prevented mines from ever appearing in the bottom row or right column. The agent quickly learned this quirk, inflating its initial performance. After correcting the bug, the win rate settled at its real value — a more sober but honest result.

## Results and Future Work

Compared to heuristic solvers that achieve 37–40% win rates on expert difficulty, the DDQN agent underperforms. Possible improvements include:

- Providing the agent with the total mine count, mimicking the information available to human players.
- Allowing the network to learn its own first move rather than starting from a fixed policy.
- Incorporating advanced techniques such as multi-step returns or distributional Q-learning, which have proven effective in Atari benchmarks.

Despite the challenges, this project demonstrates the feasibility of applying deep reinforcement learning to a highly stochastic, combinatorial task — and highlights the importance of careful environment design, bug checking, and targeted hyperparameter exploration.
