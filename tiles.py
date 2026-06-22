"""Rummikub tiles, colors, deck, meld rules, and candidate-meld generation.

Tiles are modeled as immutable values; racks, the table, and the draw bag are
multisets (collections.Counter) of tiles. Two physical copies of a numbered
tile are simply count 2 at that key, and there are two jokers. Identity of
individual physical tiles never matters for rules or search, so this count model
is exact and keeps the table solver combinatorial rather than enumerative.
"""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum


class Color(StrEnum):
    RED = "red"
    BLUE = "blue"
    BLACK = "black"
    ORANGE = "orange"


COLORS: tuple[Color, ...] = (Color.RED, Color.BLUE, Color.BLACK, Color.ORANGE)
NUMBERS: range = range(1, 14)
JOKER_VALUE = 30
_SHORT: dict[Color, str] = {Color.RED: "R", Color.BLUE: "B", Color.BLACK: "K", Color.ORANGE: "O"}
_COLOR_ORDER: dict[Color, int] = {c: i for i, c in enumerate(COLORS)}


@dataclass(frozen=True)
class Tile:
    color: Color | None
    number: int

    @property
    def is_joker(self) -> bool:
        return self.color is None

    @property
    def value(self) -> int:
        return JOKER_VALUE if self.is_joker else self.number

    def __str__(self) -> str:
        return "JK" if self.is_joker else f"{_SHORT[self.color]}{self.number}"


JOKER = Tile(None, 0)
Pool = Counter  # Pool[Tile] -> count; racks, table, bag are all Pools
Meld = tuple[Tile, ...]


def meld_sort_key(t: Tile) -> tuple[int, int]:
    """Canonical order so any multiset of tiles has one stable sorted form."""
    return (1, 0) if t.is_joker else (0, _COLOR_ORDER[t.color] * 100 + t.number)


def make_deck() -> list[Tile]:
    """A full 106-tile deck: two of each (color, number) plus two jokers."""
    return [Tile(c, n) for c in COLORS for n in NUMBERS] * 2 + [JOKER, JOKER]


def meld_value(meld: Meld) -> int:
    return sum(t.value for t in meld)


def is_valid_meld(meld: Meld) -> bool:
    """A meld is a group (same number, distinct colors, 3-4) or a run
    (same color, consecutive, 3-13). Jokers fill any missing slot."""
    n = len(meld)
    if n < 3:
        return False
    concretes = [t for t in meld if not t.is_joker]
    same_number = len({t.number for t in concretes}) == 1
    distinct_colors = len({t.color for t in concretes}) == len(concretes)
    if same_number and distinct_colors:
        return 3 <= n <= 4  # group
    same_color = len({t.color for t in concretes}) == 1
    distinct_numbers = len({t.number for t in concretes}) == len(concretes)
    if same_color and distinct_numbers and concretes:
        lo, hi = min(t.number for t in concretes), max(t.number for t in concretes)
        return 3 <= n <= 13 and hi - lo + 1 <= n  # run: jokers can bridge the span
    return False


def _canonical(tiles: list[Tile]) -> Meld:
    return tuple(sorted(tiles, key=meld_sort_key))


def candidate_melds(pool: Pool) -> list[Meld]:
    """Every valid meld whose tiles are available in `pool` (jokers bounded by the
    pool's total joker count). Canonicalized, so each tile-multiset appears once."""
    jokers = pool[JOKER]
    out: set[Meld] = set()

    for number in NUMBERS:  # groups
        present = [c for c in COLORS if pool[Tile(c, number)] > 0]
        for r in range(1, len(present) + 1):
            for colors in itertools.combinations(present, r):
                base = [Tile(c, number) for c in colors]
                for j in range(min(jokers, 4 - r) + 1):
                    if (r + j) in (3, 4):
                        out.add(_canonical(base + [JOKER] * j))

    for color in COLORS:  # runs
        have = {p for p in NUMBERS if pool[Tile(color, p)] > 0}
        for start in NUMBERS:
            for end in range(start + 2, 14):  # inclusive end, length >= 3
                concretes = [Tile(color, p) for p in range(start, end + 1) if p in have]
                gaps = (end - start + 1) - len(concretes)
                if concretes and gaps <= jokers:
                    out.add(_canonical(concretes + [JOKER] * gaps))

    return sorted(out, key=lambda m: (len(m), tuple(meld_sort_key(t) for t in m)))


def _selftest() -> None:
    assert len(make_deck()) == 106
    assert make_deck().count(JOKER) == 2

    def m(*tiles: Tile) -> Meld:
        return _canonical(list(tiles))

    R, B, K, OR = Color.RED, Color.BLUE, Color.BLACK, Color.ORANGE
    assert is_valid_meld(m(Tile(R, 5), Tile(B, 5), Tile(K, 5)))  # group of 3
    assert is_valid_meld(m(Tile(R, 5), Tile(B, 5), Tile(K, 5), Tile(OR, 5)))  # group of 4
    assert not is_valid_meld(m(Tile(R, 5), Tile(R, 5), Tile(K, 5)))  # dup color
    assert not is_valid_meld(m(Tile(R, 5), Tile(B, 5)))  # too short
    assert is_valid_meld(m(Tile(R, 3), Tile(R, 4), Tile(R, 5)))  # run
    assert is_valid_meld(m(Tile(R, 3), Tile(R, 5), JOKER))  # run, joker fills 4
    assert not is_valid_meld(m(Tile(R, 3), Tile(R, 6), JOKER))  # span too wide
    assert is_valid_meld(m(Tile(R, 5), JOKER, JOKER))  # group, 2 jokers
    assert not is_valid_meld(m(JOKER, JOKER, JOKER))  # jokers only

    pool: Pool = Counter([Tile(R, 3), Tile(R, 4), Tile(R, 5), Tile(B, 5), Tile(K, 5), JOKER])
    cands = candidate_melds(pool)
    assert _canonical([Tile(R, 3), Tile(R, 4), Tile(R, 5)]) in cands
    assert _canonical([Tile(B, 5), Tile(K, 5), Tile(R, 5)]) in cands
    assert all(is_valid_meld(c) for c in cands)
    print(f"tiles self-test OK ({len(cands)} candidate melds for sample pool)")


if __name__ == "__main__":
    _selftest()
