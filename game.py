"""Rummikub game engine: table solver, game state, turn loop, and scoring.

The solver finds a player's best legal play by searching meld partitions of the
table+rack pool. It always covers the existing table (full rearrangement is
allowed) and maximizes the number of rack tiles used; the initial meld is the
special case where only the player's own tiles may be used and must total >= 30.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

from tiles import Meld, Pool, Tile, candidate_melds, is_valid_meld, make_deck, meld_value

Decide = Callable[["GameState", int, int], "Play | None"]
MAX_ROUNDS = 1000  # safety cap on turns before forcing an end


# --------------------------------------------------------------------------- #
#  A resolved move: the full resulting table after the play.
# --------------------------------------------------------------------------- #
@dataclass
class Play:
    melds: list[Meld]

    @cached_property
    def tiles(self) -> Pool:
        return Counter(t for m in self.melds for t in m)


# --------------------------------------------------------------------------- #
#  Table solver
# --------------------------------------------------------------------------- #
def find_best_play(
    board: Pool,
    rack: Pool,
    board_melds: list[Meld],
    *,
    initial: bool = False,
    max_nodes: int = 200_000,
) -> Play | None:
    """Best legal play as a full resulting table, or None if no play exists.

    A `Play` is the entire table after the move. Non-initial plays may rearrange
    the table freely (the returned melds cover every board tile and use as many
    rack tiles as the search can find within `max_nodes`). The initial meld uses
    only rack tiles scoring >= 30 and carries the existing table through intact.
    """
    cands = candidate_melds(board + rack)
    indexed = [(c, Counter(c), meld_value(c)) for c in cands]
    by_tile: dict[Tile, list[tuple[Meld, Pool, int]]] = defaultdict(list)
    for item in indexed:
        for t in item[1]:
            by_tile[t].append(item)

    nodes = [0]
    board_count = sum(board.values())

    def pack(pool: Pool, min_value: int) -> tuple[int, list[Meld]] | None:
        """Maximize tiles using disjoint melds drawn from `pool` with total
        value >= min_value. Index-branching DFS with an optimistic bound."""
        avail = [(c, cm, v) for (c, cm, v) in indexed if cm <= pool]
        avail.sort(key=lambda x: x[2], reverse=True)
        best: list[tuple[int, list[Meld]] | None] = [None]

        def rec(
            i: int, pool: Pool, tiles: int, value: int, chosen: list[Meld], pool_tiles: int
        ) -> None:
            if nodes[0] > max_nodes:
                return
            nodes[0] += 1
            if best[0] is not None and tiles + pool_tiles <= best[0][0]:
                return
            if value >= min_value and (best[0] is None or tiles > best[0][0]):
                best[0] = (tiles, chosen)
            if i == len(avail):
                return
            c, cm, v = avail[i]
            if cm <= pool:
                rec(i + 1, pool - cm, tiles + len(c), value + v, chosen + [c], pool_tiles - len(c))
            rec(i + 1, pool, tiles, value, chosen, pool_tiles)

        rec(0, Counter(pool), 0, 0, [], sum(pool.values()))
        return best[0]

    if initial:
        sol = pack(Counter(rack), 30)
        return None if sol is None else Play(list(board_melds) + sol[1])

    must = Counter(board)
    if not must:  # empty table: just play melds from the rack
        sol = pack(Counter(rack), 0)
        return Play(list(sol[1])) if (sol and sol[0] >= 1) else None

    best: list[tuple[int, list[Meld]] | None] = [
        _greedy_cover(Counter(board + rack), must, by_tile, board_count)
    ]

    def dfs(pool: Pool, must: Pool, chosen_tiles: int, chosen: list[Meld]) -> None:
        if nodes[0] > max_nodes:
            return
        nodes[0] += 1
        if not must:
            extra = pack(pool, 0)
            total = chosen_tiles + (extra[0] if extra else 0)
            if total - board_count >= 1 and (best[0] is None or total > best[0][0]):
                best[0] = (total, chosen + (extra[1] if extra else []))
            return
        target, tcount = _mrv(must, pool, by_tile)
        if target is None:
            return  # some board tile can't be covered -> dead branch
        for c, cm, _v in by_tile[target]:
            if cm <= pool:
                dfs(pool - cm, must - (cm & must), chosen_tiles + len(c), chosen + [c])

    dfs(Counter(board + rack), must, 0, [])
    return Play(best[0][1]) if best[0] else None


def _mrv(must: Pool, pool: Pool, by_tile: dict[Tile, list]) -> tuple[Tile | None, int]:
    """Minimum-remaining-values: the board tile with the fewest still-fitting
    covering melds. Returns (None, 0) if any board tile has no fit (dead)."""
    target, tcount = None, None
    for t in must:
        cnt = sum(1 for item in by_tile[t] if item[1] <= pool)
        if cnt == 0:
            return None, 0
        if tcount is None or cnt < tcount:
            target, tcount = t, cnt
    return target, tcount


def _greedy_cover(
    pool: Pool, must: Pool, by_tile: dict[Tile, list], board_count: int
) -> tuple[int, list[Meld]] | None:
    """Cheap non-backtracking cover of `must` (largest meld first), used as a
    baseline so the solver returns a play whenever one is easy to find. Uses the
    full board+rack pool, so it may spend rack tiles to cover the table."""
    pool = Counter(pool)
    chosen: list[Meld] = []
    work = Counter(must)
    while work:
        target, _ = _mrv(work, pool, by_tile)
        if target is None:
            return None
        fits = [item for item in by_tile[target] if item[1] <= pool]
        if not fits:
            return None
        c, cm, _v = max(fits, key=lambda it: len(it[0]))
        pool -= cm
        work -= cm & work
        chosen.append(c)
    total = sum(len(m) for m in chosen)
    return (total, chosen) if total - board_count >= 1 else None


def best_play_for(state: GameState, i: int, max_nodes: int = 200_000) -> Play | None:
    return find_best_play(
        state.board_pool,
        state.racks[i],
        state.board,
        initial=not state.initial_done[i],
        max_nodes=max_nodes,
    )


# --------------------------------------------------------------------------- #
#  Game state and loop
# --------------------------------------------------------------------------- #
@dataclass
class GameState:
    racks: list[Pool]
    board: list[Meld]
    bag: Pool
    initial_done: list[bool]
    turn: int = 0
    log: list[str] = field(default_factory=list)

    @property
    def board_pool(self) -> Pool:
        return Counter(t for m in self.board for t in m)

    def rack_size(self, i: int) -> int:
        return sum(self.racks[i].values())


def pop_random(bag: Pool, rng: random.Random) -> Tile | None:
    if not bag:
        return None
    keys = list(bag)
    t = rng.choices(keys, weights=[bag[k] for k in keys])[0]
    bag[t] -= 1
    if bag[t] == 0:
        del bag[t]
    return t


@dataclass
class GameResult:
    winner: int
    rounds: int
    scores: dict[int, int]  # per-player score delta for this game
    rack_values: dict[int, int]

    def __repr__(self) -> str:
        return f"GameResult(winner=P{self.winner}, rounds={self.rounds}, scores={self.scores})"


class Game:
    def __init__(self, n_players: int = 4, *, seed: int | None = None, max_nodes: int = 200_000):
        self.n = n_players
        self.rng = random.Random(seed)
        self.max_nodes = max_nodes
        self.state: GameState | None = None

    def setup(self) -> None:
        deck = make_deck()
        self.rng.shuffle(deck)
        racks = [Counter(deck[i * 14 : (i + 1) * 14]) for i in range(self.n)]
        bag = Counter(deck[self.n * 14 :])
        self.state = GameState(racks, [], bag, [False] * self.n)

    def run(self, decides: list[Decide]) -> GameResult:
        self.setup()
        s = self.state
        assert s is not None
        stuck = 0
        rnd = 0
        while rnd < MAX_ROUNDS:
            rnd += 1
            i = s.turn
            play = decides[i](s, i, self.max_nodes)
            if play is not None and self._legal(s, i, play):
                played = sum((play.tiles - s.board_pool).values())
                self._apply(s, i, play)
                stuck = 0
                s.log.append(
                    f"t{rnd} P{i}: play {len(play.melds)} melds, +{played} tiles "
                    f"(rack {s.rack_size(i)})"
                )
                if s.rack_size(i) == 0:
                    return self._finish(i, rnd)
            else:
                drew = self._draw(s, i)
                if drew:
                    stuck = 0
                    s.log.append(f"t{rnd} P{i}: draw (rack {s.rack_size(i)})")
                else:
                    stuck += 1
                    s.log.append(f"t{rnd} P{i}: stuck")
                if stuck >= self.n:  # everyone blocked and bag empty
                    return self._finish(self._lowest(), rnd)
            s.turn = (i + 1) % self.n
        return self._finish(self._lowest(), rnd)

    def _legal(self, s: GameState, i: int, play: Play) -> bool:
        if not play.melds or not all(is_valid_meld(m) for m in play.melds):
            return False
        tiles = play.tiles
        rack, board_pool = s.racks[i], s.board_pool
        if not (tiles <= board_pool + rack):
            return False
        added = tiles - board_pool
        if not s.initial_done[i]:
            value = sum(t.value for t in added.elements())
            return bool(added) and added <= rack and value >= 30
        return board_pool <= tiles and bool(added)

    def _apply(self, s: GameState, i: int, play: Play) -> None:
        added = play.tiles - s.board_pool
        s.racks[i] -= added
        s.board = list(play.melds)
        s.initial_done[i] = True

    def _draw(self, s: GameState, i: int) -> bool:
        t = pop_random(s.bag, self.rng)
        if t is None:
            return False
        s.racks[i][t] += 1
        return True

    def _lowest(self) -> int:
        vals = [sum(t.value for t in self.state.racks[i].elements()) for i in range(self.n)]
        return min(range(self.n), key=lambda i: (vals[i], self.state.rack_size(i), i))

    def _finish(self, winner: int, rounds: int) -> GameResult:
        s = self.state
        assert s is not None
        rack_vals = {i: sum(t.value for t in s.racks[i].elements()) for i in range(self.n)}
        scores = {i: -rack_vals[i] for i in range(self.n)}
        scores[winner] += sum(v for j, v in rack_vals.items() if j != winner)
        return GameResult(winner, rounds, scores, rack_vals)


# --------------------------------------------------------------------------- #
#  Self-test
# --------------------------------------------------------------------------- #
def _selftest() -> None:
    def greedy(s: GameState, i: int, n: int) -> Play | None:
        return best_play_for(s, i, n)

    g = Game(n_players=4, seed=1, max_nodes=60_000)
    res = g.run([greedy] * 4)
    print(res)
    for line in g.state.log[:8]:
        print("  ", line)
    assert res.winner in range(4)
    assert sum(res.scores.values()) == 0, "scores must sum to zero"

    # forced initial meld: a 30+ hand must yield a play
    from tiles import Color
    from tiles import Tile as T

    rack: Pool = Counter(
        [
            T(Color.RED, 10),
            T(Color.RED, 11),
            T(Color.RED, 12),
            T(Color.BLUE, 5),
            T(Color.BLACK, 5),
            T(Color.ORANGE, 5),
        ]
    )
    play = find_best_play(Counter(), rack, [], initial=True, max_nodes=50_000)
    assert play is not None and len(play.melds) >= 1
    assert all(is_valid_meld(m) for m in play.melds)
    print("game self-test OK")


if __name__ == "__main__":
    _selftest()
