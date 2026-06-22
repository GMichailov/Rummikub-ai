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
    max_nodes: int = 15_000,
) -> Play | None:
    """Best legal play as a full resulting table, or None if no play exists.

    A `Play` is the entire table after the move. Non-initial plays may rearrange
    the table freely (the returned melds cover every board tile and use as many
    rack tiles as the search can find within `max_nodes`). The initial meld uses
    only rack tiles scoring >= 30 and carries the existing table through intact.

    Tiles are encoded to small ints for the hot search (cheap hashing); melds are
    decoded back to tiles only for the returned play.
    """
    full = board + rack
    tid: dict[Tile, int] = {}
    cands: list[tuple[tuple[tuple[int, int], ...], int, int, Meld]] = []
    for meld in candidate_melds(full):
        pairs = tuple((tid.setdefault(t, len(tid)), c) for t, c in Counter(meld).items())
        cands.append((pairs, len(meld), meld_value(meld), meld))
    by_size = sorted(cands, key=lambda x: x[1], reverse=True)
    by_tile: dict[int, list] = defaultdict(list)
    for cand in cands:
        for i, _ in cand[0]:
            by_tile[i].append(cand)

    full_pool = {tid.setdefault(t, len(tid)): c for t, c in full.items()}
    board_count = sum(board.values())
    nodes = [0]

    if initial:
        rack_pool = {tid[t]: c for t, c in rack.items()}
        sol = _pack_value(cands, rack_pool, 30, max_nodes, nodes)
        return None if sol is None else Play(list(board_melds) + sol[1])

    must = {tid[t]: c for t, c in board.items()}
    if not must:  # empty table: play melds from the rack
        rack_pool = {tid[t]: c for t, c in rack.items()}
        tiles, melds = _greedy_pack(by_size, rack_pool)
        return Play(melds) if tiles >= 1 else None

    best = list(_greedy_cover(by_tile, dict(full_pool), must))  # [cover_tiles, melds|None]

    def finish() -> Play | None:
        cover_tiles, cover_melds = best
        if cover_melds is None:
            return None
        remaining = dict(full_pool)
        for m in cover_melds:
            for t in m:
                remaining[tid[t]] -= 1
        rem_tiles, rem_melds = _greedy_pack(by_size, remaining)
        if cover_tiles + rem_tiles - board_count < 1:
            return None
        return Play(list(cover_melds) + rem_melds)

    if any(i not in by_tile for i in must):  # a board tile in no meld: uncoverable
        return finish()

    pool = dict(full_pool)
    work = dict(must)
    chosen: list[Meld] = []

    def dfs(chosen_tiles: int) -> None:
        if nodes[0] > max_nodes:
            return
        nodes[0] += 1
        if not work:
            if chosen_tiles > best[0]:
                best[0] = chosen_tiles
                best[1] = list(chosen)
            return
        target = min(work, key=lambda i: len(by_tile[i]))
        for pairs, length, _v, meld in by_tile[target]:
            if any(pool.get(i, 0) < c for i, c in pairs):
                continue
            pool_undo: list[tuple[int, int]] = []
            work_undo: list[tuple[int, int]] = []
            for i, c in pairs:
                pv = pool.get(i, 0)
                pool[i] = pv - c
                pool_undo.append((i, pv))
                if pool[i] == 0:
                    del pool[i]
                wv = work.get(i)
                if wv is not None:
                    work[i] = wv - c
                    work_undo.append((i, wv))
                    if work[i] <= 0:
                        del work[i]
            chosen.append(meld)
            dfs(chosen_tiles + length)
            chosen.pop()
            for i, pv in pool_undo:
                pool[i] = pv
            for i, wv in work_undo:
                work[i] = wv

    dfs(0)
    return finish()


def _greedy_pack(by_size: list, pool: dict[int, int]) -> tuple[int, list[Meld]]:
    """Maximal disjoint packing of `pool` taking largest melds first. Fast and
    good enough for leftover rack tiles; returns (tiles, melds)."""
    pool = dict(pool)
    tiles = 0
    melds: list[Meld] = []
    for pairs, length, _v, meld in by_size:
        if all(pool.get(i, 0) >= c for i, c in pairs):
            for i, c in pairs:
                pool[i] -= c
            tiles += length
            melds.append(meld)
    return tiles, melds


def _pack_value(
    cands: list,
    pool: dict[int, int],
    min_value: int,
    max_nodes: int,
    nodes: list[int],
) -> tuple[int, list[Meld]] | None:
    """Maximize tiles using disjoint melds from `pool` with total value >=
    min_value (used for the >=30 initial meld). Index-branching DFS, bounded;
    pool mutated in place with undo."""
    avail = [cand for cand in cands if all(pool.get(i, 0) >= c for i, c in cand[0])]
    avail.sort(key=lambda x: x[2], reverse=True)
    best: list[tuple[int, list[Meld]] | None] = [None]

    def rec(
        i: int, pool: dict[int, int], tiles: int, value: int, chosen: list[Meld], pool_count: int
    ) -> None:
        if nodes[0] > max_nodes:
            return
        nodes[0] += 1
        if best[0] is not None and tiles + pool_count <= best[0][0]:
            return
        if value >= min_value and (best[0] is None or tiles > best[0][0]):
            best[0] = (tiles, chosen)
        if i == len(avail):
            return
        pairs, length, v, meld = avail[i]
        if all(pool.get(j, 0) >= c for j, c in pairs):
            for j, c in pairs:
                pool[j] -= c
            rec(i + 1, pool, tiles + length, value + v, chosen + [meld], pool_count - length)
            for j, c in pairs:
                pool[j] += c
        rec(i + 1, pool, tiles, value, chosen, pool_count)

    rec(0, dict(pool), 0, 0, [], sum(pool.values()))
    return best[0]


def _greedy_cover(
    by_tile: dict[int, list],
    pool: dict[int, int],
    must: dict[int, int],
) -> tuple[int, list[Meld] | None]:
    """Cheap non-backtracking cover of `must` (largest meld per constrained
    tile). Baseline so a play is found when one is easy; returns (cover_tiles,
    melds), or (-1, None) if the cover fails."""
    pool = dict(pool)
    work = dict(must)
    chosen: list[Meld] = []
    while work:
        target = min(work, key=lambda i: len(by_tile[i]))
        fits = [cand for cand in by_tile[target] if all(pool.get(j, 0) >= c for j, c in cand[0])]
        if not fits:
            return -1, None
        pairs, _length, _v, meld = max(fits, key=lambda x: x[1])
        for j, c in pairs:
            pool[j] = pool.get(j, 0) - c
            if pool[j] == 0:
                del pool[j]
            if work.get(j, 0) > 0:
                work[j] -= c
                if work[j] <= 0:
                    del work[j]
        chosen.append(meld)
    return sum(len(m) for m in chosen), chosen


def best_play_for(state: GameState, i: int, max_nodes: int = 15_000) -> Play | None:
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
    def __init__(self, n_players: int = 4, *, seed: int | None = None, max_nodes: int = 15_000):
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

    g = Game(n_players=4, seed=1, max_nodes=20_000)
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
