"""Command-line runner: play a single Rummikub game or run a tournament of AIs.

Examples:
    python main.py game                                 # one 4-player game, move log
    python main.py game --lineup greedy,greedy,hoarder,opportunist --seed 7
    python main.py tournament --games 100               # 100 games, standings
    python main.py tournament --games 200 --nodes 8000  # faster, looser solver
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter

from ai import STRATEGIES, make_lineup
from game import Game


def resolve_lineup(players: int, spec: str | None) -> list[str]:
    if spec:
        names = [s.strip() for s in spec.split(",")]
    else:  # default: cycle through the available strategies
        cycle = list(STRATEGIES)
        names = [cycle[i % len(cycle)] for i in range(players)]
    if len(names) != players:
        sys.exit(f"--lineup must list exactly {players} strategies, got {len(names)}")
    return names


def cmd_game(args: argparse.Namespace) -> None:
    names = resolve_lineup(args.players, args.lineup)
    decides = make_lineup(names)
    g = Game(n_players=args.players, seed=args.seed, max_nodes=args.nodes)
    res = g.run(decides)
    print(f"Rummikub -- lineup: {', '.join(f'P{i}={n}' for i, n in enumerate(names))}")
    if args.verbose:
        for line in g.state.log:
            print(" ", line)
    else:
        print(f"({len(g.state.log)} turns; use --verbose for the full move log)")
    print(f"Winner: P{res.winner} ({names[res.winner]}) in {res.rounds} turns")
    print("Final rack values / score deltas:")
    for i in range(args.players):
        print(f"  P{i} {names[i]:<11} rack={res.rack_values[i]:>3}  score={res.scores[i]:+d}")


def cmd_tournament(args: argparse.Namespace) -> None:
    names = resolve_lineup(args.players, args.lineup)
    decides = make_lineup(names)
    wins: Counter[str] = Counter()
    scores: Counter[str] = Counter()
    played: Counter[str] = Counter()
    total_rounds = 0

    t0 = time.perf_counter()
    for g_num in range(args.games):
        seed = args.seed + g_num if args.seed is not None else None
        res = Game(n_players=args.players, seed=seed, max_nodes=args.nodes).run(decides)
        wins[names[res.winner]] += 1
        total_rounds += res.rounds
        for seat, delta in res.scores.items():
            scores[names[seat]] += delta
            played[names[seat]] += 1
        if (g_num + 1) % max(1, args.games // 20) == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"  ...{g_num + 1}/{args.games} games ({(g_num + 1) / elapsed:.1f} game/s)",
                file=sys.stderr,
            )

    elapsed = time.perf_counter() - t0
    print(
        f"\nTournament: {args.games} games, {args.players} players, "
        f"{elapsed:.1f}s ({args.games / elapsed:.1f} game/s)"
    )
    print(f"Lineup: {', '.join(f'P{i}={n}' for i, n in enumerate(names))}")
    print(f"{'Strategy':<12} {'Wins':>5} {'Win%':>7} {'AvgScore':>9} {'CumScore':>9}")
    for name in sorted(played, key=lambda n: (wins[n], scores[n]), reverse=True):
        p = played[name]
        print(
            f"{name:<12} {wins[name]:>5} {100 * wins[name] / p:>6.1f}% "
            f"{scores[name] / p:>+9.1f} {scores[name]:>+9d}"
        )
    print(f"Average game length: {total_rounds / args.games:.1f} turns")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--nodes",
        type=int,
        default=15_000,
        help="solver node budget per move (lower = faster, looser play)",
    )
    common.add_argument("--players", type=int, default=4, help="number of players (2-4)")
    common.add_argument(
        "--lineup",
        default=None,
        help=f"comma-separated strategies, one per seat (from: {', '.join(STRATEGIES)})",
    )
    common.add_argument("--seed", type=int, default=None, help="base random seed")

    p = argparse.ArgumentParser(description="Rummikub AI game runner and tournament.")
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("game", parents=[common], help="play a single game and print its result")
    g.add_argument("-v", "--verbose", action="store_true", help="print the full move log")
    g.set_defaults(func=cmd_game)

    t = sub.add_parser("tournament", parents=[common], help="play many games and print standings")
    t.add_argument("--games", type=int, default=50, help="number of games to play")
    t.set_defaults(func=cmd_tournament)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if not (2 <= args.players <= 4):
        sys.exit("Rummikub is for 2-4 players")
    args.func(args)


if __name__ == "__main__":
    main()
