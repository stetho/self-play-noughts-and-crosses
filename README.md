# Self-Learning Noughts and Crosses

A noughts and crosses (tic-tac-toe) agent that teaches itself to play through self-play, using Temporal Difference (TD) reinforcement learning. After 50,000 games against itself, it plays close to perfectly — the majority of games against a competent human end in a draw.

## Background

About ten years this was one of the tests given to potential engineers at DeepMind. Along with other questions about continuous time Hamilton-Jacobi-Bellman equations there was one in particular that I never cracked at the time - *write a program that teaches itself to play noughts and crosses, then plays a human*. To be clear, I was at DeepMind as the IT guy. There was no reason for me to do this test but I'd learned a lot about machine learning by osmosis so I wanted some way of measuring how much I'd learned. I had the right instinct — encode each board position as a number, store the chains of moves, use the outcomes to inform future play — but I couldn't get a working solution.

Building it properly now gave me a much clearer understanding of what I was reaching for back then, and what was missing.

## How it works

### Board encoding

Each board position is encoded as a base-3 integer. Each of the 9 cells is a digit: `0` = empty, `1` = X, `2` = O. This gives a unique integer for every possible board state (3⁹ = 19,683 possible states).

```
Board:          Digits:     Decimal:
. . .
. X .    →    0 0 0 0 1 0 0 0 0  →  81
. . .
```

### Temporal Difference learning

The agent maintains a **value table** — a dictionary mapping board states to scores between 0.0 and 1.0, representing how likely that position is to lead to a win:

- `1.0` — reliably leads to a win
- `0.5` — unknown (default for unseen states)  
- `0.0` — reliably leads to a loss

After each game, the agent walks **backwards** through every state it visited, nudging each value toward the outcome that followed it:

```
V(s) ← V(s) + α × (V(s_next) − V(s))
```

Over thousands of games, winning and losing information propagates backwards through the state space until the value table reflects reality.

This is what I was missing ten years ago. I was storing outcome chains, but I had no mechanism to propagate the result backwards — so early moves never learned anything useful.

### Exploration vs exploitation

If the agent always picks the highest-value move, it never discovers better ones it hasn't tried. So during training, a proportion of moves are chosen randomly (exploration), controlled by a parameter called **epsilon (ε)**. Epsilon starts high (80% random) and decays to near-zero by the end of training, so the agent explores broadly early on and then refines what it has learned.

### Training output

```
Episode  10,000 | X wins: 58.7% | O wins: 28.8% | Draws: 12.5% | States learned: 5,435 | ε=0.640
Episode  20,000 | X wins: 56.7% | O wins: 27.5% | Draws: 15.8% | States learned: 5,465 | ε=0.480
Episode  30,000 | X wins: 53.6% | O wins: 23.9% | Draws: 22.5% | States learned: 5,469 | ε=0.320
Episode  40,000 | X wins: 40.6% | O wins: 15.7% | Draws: 43.7% | States learned: 5,472 | ε=0.160
Episode  50,000 | X wins: 16.4% | O wins:  6.6% | Draws: 77.0% | States learned: 5,472 | ε=0.010
```

Draws climb from 12% to 77% as epsilon decays — consistent with the known result that perfect noughts and crosses always ends in a draw.

X wins more than O throughout because X moves first, which is a genuine advantage.

## Usage

No dependencies beyond the Python standard library.

```bash
python ttt.py
```

The script trains for 50,000 episodes (takes a few seconds), then drops you into a game. You play as O; the AI plays as X and goes first.

```
  1 | 2 | 3
  ---------
  4 | X | 6
  ---------
  7 | 8 | 9

  Your move [1, 2, 3, 4, 6, 7, 8, 9]:
```

## What I learned (or re-learned)

The core encoding idea was right ten years ago. What was missing:

- **The backwards update** — storing outcome chains isn't enough; you have to propagate the result back through the states that led to it
- **Exploration** — an agent that only exploits what it knows never discovers better moves
- **Perspective** — each agent should only record states it created itself, not the full game history, otherwise it learns noise it can't act on

## License

MIT
