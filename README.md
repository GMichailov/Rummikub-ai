# Rummikub AI

A compact, fully type-annotated implementation of [Rummikub](https://en.wikipedia.org/wiki/Rummikub):
the rules, a combinatorial table solver, and autonomous AI players — plus a
runner that simulates games and tournaments between AIs. Pure standard library,
no third-party runtime dependencies.

## Files
| File | Responsibility |
|------|----------------|
| `tiles.py` | Tile / color types, deck, meld validation & candidate generation. |
| `game.py` | Table solver, game state, turn loop, scoring, rules enforcement. |
| `ai.py` | AI strategies and move selection. |
| `main.py` | Run a game or a tournament between AIs; logging & stats. |

See [`plan.md`](plan.md) for the full design and [`ProgrammingRules.md`](ProgrammingRules.md)
for the coding conventions.

## Quick start
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# POSIX
source .venv/bin/activate

pip install -r requirements-dev.txt   # optional: pytest, ruff

# Run a single 4-player game with a move log
python main.py game
python main.py game --lineup greedy,greedy,hoarder,opportunist --seed 7 -v

# Run a tournament and print aggregate standings
python main.py tournament --games 100

# Self-tests for meld / solver / AI correctness
python -m tiles
python -m game
python -m ai
```

## Strategies (`ai.py`)
- **greedy** — always unloads as many tiles as the solver can find. Strong baseline.
- **hoarder** — like greedy but conserves jokers while the rack is large (jokers
  are worth 30 and decide endgames).
- **opportunist** — briefly waits for a stronger opening meld, otherwise greedy.

Pick seats with `--lineup`; default cycles through all three.

## Performance
The table solver is a bounded backtracking search (NP-hard in general), so games
are CPU-bound — roughly 0.5–1 game/s depending on hardware. Lower the per-move
node budget to go faster at the cost of slightly looser play:
`python main.py tournament --games 200 --nodes 8000`. Results are reproducible
for a given `--seed`.

## Rules summary
- 106 tiles: 1–13 in four colors (red, blue, black, orange), two of each, plus
  2 jokers. 2–4 players each start with 14 tiles.
- A play rearranges the table using your rack tiles into valid melds; every
  table tile must stay covered and ≥1 rack tile must be played, else you draw.
- Melds are **groups** (same number, distinct colors, 3–4 tiles) and **runs**
  (same color, consecutive numbers, ≥3). Jokers are wild.
- Your **first** play must score ≥30 using only your own tiles.
- First to empty their rack wins; others keep the sum of their remaining tiles
  as a penalty.

### Simplification
Jokers are wild within a meld. Joker *retrieval* (replacing a board joker with
the concrete tile) is not modeled.
