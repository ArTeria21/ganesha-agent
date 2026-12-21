"""Окно одного маршрута. Адаптация Ouroboros 6c21473, см. prompts/LICENSE-Ouroboros."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

TARGETS = {"low": 250_000, "nano": 85_000}
MAIN = 65_536
NANO = 8_192


def minimum(*values: int | None) -> int | None:
    return min((v for v in values if v is not None), default=None)


def schemas(
    names: Iterable[str],
    mode: str,
    *,
    nano: frozenset[str],
    standard: frozenset[str] = frozenset(),
    requested: Iterable[str] = (),
    pins: Iterable[str] = (),
) -> tuple[str, ...]:
    """Сохранить порядок уже разрешённых схем. Без шлюза Max и Low показывают все."""
    available = tuple(names)
    if mode == "nano":
        resident = nano.union(requested)
        if "call_tool" not in available:
            resident = resident.union({"call_mcp_tool"})
    elif "call_tool" in available:
        resident = standard.union(pins, requested, (n for n in available if n.startswith("mcp_")))
    else:
        return available
    return tuple(n for n in available if n in resident)


@dataclass(frozen=True)
class Bounds:
    margin: int | None = None
    physical: int | None = None
    window: int | None = None
    budget: int | None = None
    padding: int = 0


@dataclass(frozen=True)
class Window:
    total: int | None = None
    input: int | None = None
    output: int | None = None
    proven: bool = False
    ratio: float = 1.0
    calibrated: bool = False

    def frame(
        self,
        mode: str,
        preferred: str,
        cap: int,
        *,
        working: int = 0,
        guide: bool = False,
        first: bool = False,
    ) -> Frame:
        # Большой ответ допустим лишь при известном окне и подтверждённом потолке.
        cap = min(cap, self.output or cap)
        grow = (
            self.total
            and self.output
            and not guide
            and not first
            and (mode != "nano" or self.calibrated)
        )
        ceiling = min(cap, 131_072 if grow else MAIN)
        return Frame(self, mode, preferred, ceiling, working)


@dataclass(frozen=True)
class Frame:
    window: Window
    mode: str
    preferred: str
    ceiling: int
    working: int = 0

    @property
    def target(self) -> int | None:
        return TARGETS.get(self.mode) if self.mode == self.preferred else None

    @property
    def reserve(self) -> int:
        return max(self.working, min(self.ceiling, NANO if self.mode == "nano" else MAIN))

    def room(self, *, active: bool = False, reply: int = 0) -> int | None:
        total = self.window.total
        if total is None:
            return self.window.input
        held = self.reserve
        if active and not self.window.proven:
            held = min(held, NANO, self.ceiling)
        return minimum(self.window.input, max(0, total - held) - max(0, reply - self.reserve))

    def bounds(self, fixed: int, *, active: bool = False, queued: bool = False) -> Bounds:
        room = self.room(active=active)
        ratio = self.window.ratio
        physical = max(0, math.floor(room / ratio) - fixed) if room is not None else None
        if active:
            return Bounds(physical=physical)
        equivalent = room + self.reserve if room is not None else None
        boundary = minimum(self.window.total, self.window.input)

        def start(limit: int | None) -> tuple[int | None, int]:
            if limit is None:
                return None, 0
            padding = math.ceil(min(limit, boundary or limit) / 8) * (2 if queued else 1)
            return max(0, math.floor((limit - self.reserve - padding) / ratio) - fixed), padding

        window, _ = start(equivalent)
        margin, padding = start(minimum(equivalent, self.target))
        soft = margin is not None and (window is None or margin < window)
        return Bounds(margin, physical, window, margin if soft else None, padding)

    def reply(self, raw: int, *, exact: bool = False, cold: bool = False) -> int:
        estimated = math.ceil(raw * self.window.ratio)
        floor = min(self.ceiling, NANO if self.mode == "nano" else MAIN)
        if self.window.total:
            if cold and self.mode != "nano" and self.ceiling > MAIN:
                raw = math.ceil(raw * 1.65)
            needed = estimated if exact else max(raw, estimated) + math.ceil(self.window.total / 8)
            free = self.window.total - needed
        elif not self.window.input and self.preferred == "nano":
            free = TARGETS["nano"] - estimated
        else:
            return self.ceiling
        return min(self.ceiling, max(floor, free))
