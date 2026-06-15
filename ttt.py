
"""
ttt.py — Self-learning Noughts and Crosses using Temporal Difference learning

The agent encodes each board position as a base-3 integer (0=empty, 1=X, 2=O)
and maintains a value table mapping states to win probabilities. After each
self-play game it walks backwards through the states it visited, nudging each
value toward the outcome. Over thousands of games the values converge so that
the agent reliably plays toward draws against a competent opponent.

Usage:
    python ttt.py

Author: Steve (with Claude)
"""

import random


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMPTY = 0
X     = 1
O     = 2

SYMBOLS = {EMPTY: ".", X: "X", O: "O"}

# All winning lines (indices into the 9-cell board list)
WIN_LINES = [
    [0, 1, 2], [3, 4, 5], [6, 7, 8],   # rows
    [0, 3, 6], [1, 4, 7], [2, 5, 8],   # columns
    [0, 4, 8], [2, 4, 6],               # diagonals
]


# ---------------------------------------------------------------------------
# Board utilities
# ---------------------------------------------------------------------------

def encode(board: list[int]) -> int:
    """
    Convert a 9-element board list into a base-3 integer.

    Each cell is a base-3 digit: 0=empty, 1=X, 2=O.
    board[0] is the most significant digit (top-left).

    Example:
        [0,0,0, 0,1,0, 0,0,0]  ->  81   (X in centre)
        [0,0,2, 0,1,0, 0,0,0]  ->  1539 (X centre, O top-right)
    """
    state = 0
    for cell in board:
        state = state * 3 + cell
    return state


def decode(state: int) -> list[int]:
    """Convert a base-3 integer back into a 9-element board list."""
    board = []
    for _ in range(9):
        board.append(state % 3)
        state //= 3
    return board[::-1]


def display(board: list[int]) -> None:
    """Print the board. Empty cells show their position number (1-9)."""
    print()
    for row in range(3):
        row_str = ""
        for col in range(3):
            idx  = row * 3 + col
            cell = board[idx]
            row_str += str(idx + 1) if cell == EMPTY else SYMBOLS[cell]
            if col < 2:
                row_str += " | "
        print(f"  {row_str}")
        if row < 2:
            print("  ---------")
    print()


def get_winner(board: list[int]) -> int | None:
    """
    Return the winner or game status.

    Returns:
        X (1)  — X has won
        O (2)  — O has won
        0      — draw (board full, no winner)
        None   — game still in progress
    """
    for line in WIN_LINES:
        values = [board[i] for i in line]
        if values[0] != EMPTY and values[0] == values[1] == values[2]:
            return values[0]
    if EMPTY not in board:
        return 0
    return None


def available_moves(board: list[int]) -> list[int]:
    """Return indices (0-8) of empty cells."""
    return [i for i, cell in enumerate(board) if cell == EMPTY]


# ---------------------------------------------------------------------------
# Temporal Difference agent
# ---------------------------------------------------------------------------

class TDAgent:
    """
    A Temporal Difference (TD) learning agent for noughts and crosses.

    The agent maintains a value table: a dictionary mapping board states
    (base-3 integers) to scores in [0.0, 1.0]:

        1.0  likely win
        0.5  unknown / neutral (default for unseen states)
        0.0  likely loss

    After each game it walks backwards through the states it visited,
    nudging each value toward the outcome that followed it. This is the
    TD(0) backup rule:

        V(s) <- V(s) + alpha * (V(s_next) - V(s))

    Over many games the values propagate so that early states reflect
    the quality of the positions they tend to lead to.

    Parameters:
        player:   X (1) or O (2)
        alpha:    learning rate — size of each value update (0.0–1.0)
        epsilon:  exploration rate — probability of a random move (0.0–1.0)
    """

    def __init__(self, player: int, alpha: float = 0.3, epsilon: float = 0.2):
        self.player  = player
        self.alpha   = alpha
        self.epsilon = epsilon
        self.values  = {}   # state (int) -> learned value (float)
        self.history = []   # states visited this game, in order

    def _get_value(self, state: int) -> float:
        """Return the learned value for a state, defaulting to 0.5."""
        return self.values.get(state, 0.5)

    def choose_move(self, board: list[int]) -> int:
        """
        Pick a move using an epsilon-greedy policy.

        With probability epsilon: pick randomly (exploration).
        Otherwise: pick the move leading to the highest-value next state
        (exploitation).
        """
        moves = available_moves(board)

        if random.random() < self.epsilon:
            return random.choice(moves)

        best_move  = None
        best_value = -1.0

        for move in moves:
            next_board       = board[:]
            next_board[move] = self.player
            value            = self._get_value(encode(next_board))

            if value > best_value:
                best_value = value
                best_move  = move

        return best_move

    def record_state(self, board: list[int]) -> None:
        """Record the current board state to this game's history."""
        self.history.append(encode(board))

    def update_values(self, reward: float) -> None:
        """
        Propagate the game outcome backwards through visited states.

        Starting from the reward, each state's value is nudged toward
        the value of the state that followed it.
        """
        next_value = reward

        for state in reversed(self.history):
            current              = self._get_value(state)
            updated              = current + self.alpha * (next_value - current)
            self.values[state]   = updated
            next_value           = updated

        self.history = []

    def set_epsilon(self, epsilon: float) -> None:
        """Update the exploration rate (used to decay epsilon during training)."""
        self.epsilon = epsilon


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def play_game(x_agent: TDAgent, o_agent: TDAgent) -> int:
    """
    Play one complete game between two agents and update their value tables.

    States are recorded after each move (not before) so each agent only
    learns about board positions it created, from its own perspective.

    Returns the winner (X or O) or 0 for a draw.
    """
    board   = [EMPTY] * 9
    agents  = {X: x_agent, O: o_agent}
    current = X

    while True:
        agent        = agents[current]
        move         = agent.choose_move(board)
        board[move]  = current

        agent.record_state(board)   # record after the move

        result = get_winner(board)

        if result is not None:
            if result == X:
                x_agent.update_values(1.0)
                o_agent.update_values(0.0)
            elif result == O:
                x_agent.update_values(0.0)
                o_agent.update_values(1.0)
            else:
                x_agent.update_values(0.5)
                o_agent.update_values(0.5)
            return result

        current = O if current == X else X


def train(episodes: int = 50_000) -> tuple[TDAgent, TDAgent]:
    """
    Train two agents by self-play.

    Epsilon starts high (lots of exploration) and decays to near-zero
    (mostly exploitation) so the agents discover a wide range of positions
    early and then learn to play them well.
    """
    x_agent = TDAgent(player=X, alpha=0.3, epsilon=0.8)
    o_agent = TDAgent(player=O, alpha=0.3, epsilon=0.8)
    results = {X: 0, O: 0, 0: 0}

    print(f"Training for {episodes:,} episodes...\n")

    for episode in range(1, episodes + 1):
        epsilon = max(0.01, 0.8 * (1 - episode / episodes))
        x_agent.set_epsilon(epsilon)
        o_agent.set_epsilon(epsilon)

        winner           = play_game(x_agent, o_agent)
        results[winner] += 1

        if episode % 10_000 == 0:
            total = sum(results.values())
            print(
                f"Episode {episode:>6,} | "
                f"X wins: {results[X]/total:>5.1%} | "
                f"O wins: {results[O]/total:>5.1%} | "
                f"Draws: {results[0]/total:>5.1%} | "
                f"States learned: {len(x_agent.values) + len(o_agent.values):,} | "
                f"ε={epsilon:.3f}"
            )
            results = {X: 0, O: 0, 0: 0}

    x_agent.set_epsilon(0)
    o_agent.set_epsilon(0)

    print("\nTraining complete.")
    return x_agent, o_agent


# ---------------------------------------------------------------------------
# Human vs AI
# ---------------------------------------------------------------------------

def play_vs_human(agent: TDAgent, human_is: int = O) -> None:
    """
    Play a game against the trained agent.

    Args:
        agent:    the trained TDAgent to play against
        human_is: which piece the human plays — X (1) or O (2)
    """
    ai      = X if human_is == O else O
    board   = [EMPTY] * 9
    current = X

    print(f"\nYou are {'X' if human_is == X else 'O'}. "
          f"{'You go first!' if human_is == X else 'AI goes first.'}")

    while True:
        display(board)

        if current == human_is:
            moves = available_moves(board)
            valid = [m + 1 for m in moves]

            while True:
                try:
                    choice = int(input(f"  Your move {valid}: ")) - 1
                    if choice in moves:
                        break
                    print(f"  Invalid — pick from {valid}")
                except ValueError:
                    print("  Please enter a number.")

            board[choice] = human_is

        else:
            move        = agent.choose_move(board)
            board[move] = ai
            print(f"  AI plays: {move + 1}")

        result = get_winner(board)

        if result is not None:
            display(board)
            if result == human_is:
                print("  You win!\n")
            elif result == ai:
                print("  AI wins!\n")
            else:
                print("  It's a draw — perfect play!\n")
            return

        current = O if current == X else X


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    x_agent, o_agent = train(episodes=50_000)

    print("\nLet's play! You are O (AI goes first as X).")
    print("Enter the number of the square you want to play (1-9).\n")

    while True:
        play_vs_human(x_agent, human_is=O)
        again = input("Play again? (y/n): ").strip().lower()
        if again != "y":
            print("Thanks for playing.")
            break
