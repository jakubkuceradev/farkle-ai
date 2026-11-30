# Farkle AI

The dice game Farkle as a multi-agent reinforcement learning environment. The
project implements the full rules, wraps them in a
[PettingZoo](https://pettingzoo.farama.org/) environment, trains a PPO agent
through self-play with Ray RLlib, and pits rule-based and learned agents
against each other or against a human in a pygame interface.

| Player vs AI | AI vs AI |
|---|---|
| ![A human turn: the player has selected a 1 and a 5 worth 150 points and can bank or roll again](docs/images/player-vs-ai.png) | ![The naive agent keeps a 1 and four 3s, highlighted in green, and rolls again](docs/images/ai-vs-ai.png) |

On the left, a human has selected a 1 and a 5 for 150 points and can bank them
or roll the remaining dice. On the right, the naive agent keeps the
highest-scoring dice, highlighted in green, and rolls again.

## Results

`match.py` plays agents against each other through the PettingZoo environment
and swaps the seating order halfway through, so neither agent always moves
first. Over 1,000 games per pairing to 5,000 points:

| Matchup | Win rate |
|---|---:|
| Naive vs Bank | 69.2% vs 30.8% |
| Naive vs Random | 96.5% vs 3.5% |
| Bank vs Random | 90.2% vs 9.8% |

Pushing your luck pays off. The naive agent keeps rolling while it has more
than three dice left and beats the agent that always banks immediately in more
than two games out of three. Both rule-based agents beat random play by a wide
margin.

## Making Farkle learnable

After each roll, a player chooses which scoring dice to keep and whether to
bank or roll again. A roll of 1, 1, 2, 5, 5, 6 alone allows eight different
scoring selections, so the raw action space is large and changes from roll to
roll. Three design decisions make the game tractable for reinforcement
learning:

- **Reduced action space.** The agent picks how many dice to keep and whether
  to continue or bank: `Continue_k` or `Bank_k` for k from 1 to 6, plus
  `Pass_Turn`. The environment then keeps the highest-scoring combination of
  k dice. Keeping fewer than the best k dice never helps, so this loses no
  useful strategy, and an action mask hides the invalid choices.
- **Fixed-size observation.** The agent sees its own and the leading
  opponent's remaining score to win, its current turn score, the number of
  dice rolled, and the best score available for each number of kept dice.
- **Sparse reward.** +1 for winning, -1 for losing and 0 otherwise, so the
  agent optimizes for winning games rather than for points.

## Agents

All agents live in `farkle_ai/agents/`:

- **`NaiveAgent`:** keeps the highest-scoring dice, then rolls again while more
  than three dice remain or all six dice scored, and banks otherwise.
- **`BankHighestAgent`:** keeps the highest-scoring dice and always banks.
- **`RandomAgent`:** picks any valid action.
- **`NeuralNetworkAgent`:** plays with a PPO policy that `train.py` trains
  through self-play with Ray RLlib. The trained checkpoint is not included in
  the repository, so this agent is not part of the results above.

## Project structure

- `farkle_ai/game/`: the rules, scoring pattern detection, game and turn state,
  and the engine that applies actions.
- `farkle_ai/environment/`: the PettingZoo AEC environment, its reduced action
  space and action masks.
- `farkle_ai/agents/`: the agents listed above.
- `main.py`: the pygame interface for player vs player, player vs AI, and AI
  vs AI games.
- `match.py`: plays agents against each other and reports win rates.
- `train.py`: trains the PPO agent.
- `czech_documentation.pdf`: the original project report, in Czech.

## Development timeline

The project was built in May 2025 as a semester project for the BI-ZUM
artificial intelligence course at FIT CTU:

- **6 to 8 May 2025:** rules, scoring, game state, the engine and a first GUI.
- **13 May 2025:** the rules and engine reworked for reinforcement learning,
  with memoized scoring pattern detection and seeded dice.
- **15 May 2025:** the PettingZoo environment, the agents, the PPO training
  script, and the pygame interface for all three game modes.
- **16 May 2025:** the English README, adapted from the Czech report.

## Run it

The pinned dependencies in `requirements.txt` were installed with Python 3.12
and include PyTorch and Ray RLlib.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

To play, run `python main.py` and answer the prompts for the game mode, the AI
opponents and the target score. The game opens in a pygame window. Choose
Naive, Bank or Random as opponents; Neural Network needs a checkpoint.

To compare agents, pass their names to `match.py`:

```sh
python match.py naive bank -n 1000
```

The available names are `naive`, `bank`, `random` and `neural`.

To use `NeuralNetworkAgent`, first set `CHECKPOINT_DIR` in both `train.py` and
`farkle_ai/agents/neural.py` to a directory on your machine. Both files
currently hold an absolute path from the original development machine. Then
train a policy with `python train.py`.

## License

[MIT](LICENSE)
