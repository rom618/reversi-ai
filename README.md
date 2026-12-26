# reversi-ai

An AI that plays Reversi (Othello) on boards from 6x6 to 12x12, with about two seconds per move.
It combines a search tree, Monte Carlo sampling and a hand-tuned evaluation function.

Made by rom618 and Murad Ismayilov for COMP 424 (Artificial Intelligence) at McGill
University, Fall 2024. The course provided the game engine, the simulator and the
random, human and greedy players. Parts of the agent code were generated with ChatGPT and then adapted; they are
marked in the source.

## How the agent chooses a move

1. **Build a tree** of the possible moves, breadth first, for 0.5 s.
2. **Sample it** for 1.45 s: follow random paths down the tree, score the position reached, and
   add that score to every move on the path.
3. **Play** the move with the best average score.

Unlike textbook Monte Carlo tree search, it picks paths at random (no UCT) and scores positions
with a formula instead of playing games to the end.

## How it scores a position

| Factor | Idea |
|---|---|
| Corners | A corner disc can never be flipped |
| Danger zones | Squares next to a corner give it to the opponent |
| Mobility | Having more legal moves than the opponent |
| Frontier | Discs next to empty squares are easy to flip |
| Disc count | Matters more and more as the board fills up |

The weights of the frontier and the disc count change during the game.

## Agents

| Name | Description |
|---|---|
| `student_agent` | The agent described above |
| `mcts_agent` | Same idea, with search times that depend on the phase of the game |
| `second_agent` | Minimax with alpha-beta pruning |
| `gpt_greedy_corners_agent` | Greedy baseline that likes corners |
| `random_agent` | Plays at random |
| `human_agent` | You |

## Run

```sh
pip install numpy matplotlib click
python simulator.py --player_1 student_agent --player_2 random_agent --display
```

Play against it:

```sh
python simulator.py --player_1 human_agent --player_2 student_agent --display
```

Compare two agents over many games, on random board sizes:

```sh
python simulator.py --player_1 student_agent --player_2 second_agent --autoplay --autoplay_runs 20
```

`python simulator.py -h` lists every option.

## License

[MIT](LICENSE)
