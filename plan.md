# Rummikub AI — Implementation Plan

> **Status: complete.** All phases implemented, self-tests pass, validated across
> 2–4 players (zero-sum scoring, 106-tile conservation, all board states legal),
> reproducible per seed. See `git log` for the per-phase commits.

## Goal
A compact, fully-typed Python implementation of Rummikub: the game rules, a
combinatorial table solver, and autonomous AI players, plus a runner that
simulates games / tournaments between AIs. No third-party runtime dependencies.

## Rules implemented
- 106 tiles: numbers 1–13 in 4 colors (red, blue, black, orange), two of each,
  plus 2 jokers.
- 2–4 players, each dealt a 14-tile rack.
- A *play* rearranges the table using tiles from your rack into a set of valid
  melds. Every table tile must stay covered, and at least one rack tile must be
  used; otherwise you draw 1 tile.
- Melds: **groups** (same number, distinct colors, 3–4 tiles) and **runs**
  (same color, consecutive numbers, ≥3 tiles). Jokers are wild (fill any slot).
- **Initial meld**: a player's first play must score ≥30 points using only their
  own tiles (no reuse of table tiles).
- First to empty their rack wins. Others are penalized the sum of remaining tile
  values (joker = 30). A cumulative scoreboard tracks results across games.

## Architecture (4 code files)
1. `tiles.py` — `Color`, `Tile`, deck, meld validation (group/run with jokers),
   and candidate-meld generation over a tile-count pool.
2. `game.py` — table solver (`find_best_play`), `GameState`, turn loop, scoring,
   rules enforcement (initial 30, draw, win, deadlock detection).
3. `ai.py` — AI strategies (greedy-max + variants), move selection, hidden-info
   handling, optional pruning knobs.
4. `main.py` — run a single game or a tournament between AIs, move logging,
   aggregate stats.

## Phases
- **Phase 0 — Environment:** `.venv`, `.gitignore`, requirements, `README`,
  `pyproject`, this plan. Commit + push.
- **Phase 1 — Core (`tiles.py`):** types, deck, meld rules, candidate
  generation, self-test. Commit.
- **Phase 2 — Engine (`game.py`):** solver, game state, turn loop, scoring.
  Commit.
- **Phase 3 — AI (`ai.py`):** strategies + selection. Commit.
- **Phase 4 — Runner (`main.py`):** game + tournament, logging. Commit + push.
- **Phase 5 — Validation:** self-tests + sample runs, fixes, final commit + push.

## Known simplifications
- Jokers are wild *within* a meld (filling a missing color/number). Joker
  retrieval — swapping a board joker out by replacing it with the concrete tile
  it represents — is intentionally not modeled.
