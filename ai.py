"""Rummikub AI strategies.

Each strategy is a `Decide` callable: given the public game state, the player's
seat, and a node budget, it returns a `Play` (the full resulting table) or None
to draw. All strategies build on the engine's max-tiles solver `best_play_for`
and differ in how (and whether) they choose to commit those plays.
"""

from __future__ import annotations

from collections import Counter

from game import Decide, GameState, Play, best_play_for, find_best_play
from tiles import JOKER


def greedy(state: GameState, i: int, n: int) -> Play | None:
    """Always unload as many tiles as the solver can find. The strong baseline."""
    return best_play_for(state, i, n)


def hoarder(state: GameState, i: int, n: int) -> Play | None:
    """Like greedy, but holds jokers back while the rack is still large: if the
    best play spends a joker and more than a couple tiles would remain, prefer a
    joker-free play if one exists. Jokers are worth 30 and win endgames."""
    play = best_play_for(state, i, n)
    if play is None:
        return None
    played = play.tiles - state.board_pool
    rack_after = state.rack_size(i) - sum(played.values())
    if played[JOKER] > 0 and rack_after > 2:
        joker_free = Counter(state.racks[i])
        joker_free.pop(JOKER, None)
        alt = find_best_play(
            state.board_pool,
            joker_free,
            state.board,
            initial=not state.initial_done[i],
            max_nodes=n,
        )
        if alt is not None:
            return alt
    return play


def opportunist(state: GameState, i: int, n: int) -> Play | None:
    """Greedy after the opening, but bides its time on a weak initial meld: it
    draws rather than committing a tiny opening, but only while the rack is still
    small (so it can't stall a game forever). Waiting can set up a bigger play."""
    play = best_play_for(state, i, n)
    if play is None:
        return None
    if not state.initial_done[i]:
        played = play.tiles - state.board_pool
        tiles_played = sum(played.values())
        if tiles_played < 4 and state.rack_size(i) < 18:
            return None  # hold for a stronger opening, but only briefly
    return play


STRATEGIES: dict[str, Decide] = {
    "greedy": greedy,
    "hoarder": hoarder,
    "opportunist": opportunist,
}


def make_lineup(spec: list[str]) -> list[Decide]:
    """Turn a list of strategy names into the per-seat decide callables."""
    unknown = [s for s in spec if s not in STRATEGIES]
    if unknown:
        raise ValueError(f"unknown strategy(ies): {unknown}; choose from {list(STRATEGIES)}")
    return [STRATEGIES[s] for s in spec]


def _selftest() -> None:
    from game import Game

    spec = ["greedy", "hoarder", "opportunist", "greedy"]
    decides = make_lineup(spec)
    wins = {name: 0 for name in spec}
    totals = {name: 0 for name in spec}
    games = 12
    for seed in range(games):
        res = Game(n_players=len(spec), seed=seed, max_nodes=12_000).run(decides)
        wins[spec[res.winner]] += 1
        for seat, delta in res.scores.items():
            totals[spec[seat]] += delta
    order = sorted(wins, key=lambda k: wins[k], reverse=True)
    print(f"ai self-test over {games} games (lineup seats = {spec}):")
    for name in order:
        print(f"  {name:<11} wins={wins[name]:>2}  cumulative score={totals[name]:>+5d}")
    assert sum(wins.values()) == games


if __name__ == "__main__":
    _selftest()
