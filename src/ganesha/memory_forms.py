"""Выбор адресных форм на одном неизменном снимке.

Адаптация memory_forms и memory_floor из Ouroboros 6c21473, MIT,
© 2026 Anton Razzhigaev. См. prompts/LICENSE-Ouroboros и ADR 002.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby

from .window import Bounds, minimum

LADDER = [
    "F1",
    "F6w",
    "F6g",
    "F3",
    "F2",
    "F4",
    "F7p",
    "F5l",
    "F5",
    "F5a",
    "F7",
    "F7a",
    "F8",
    "F8a",
    "F6a",
]
STAGES = [
    "remote_events",
    "remote_told",
    "remote_unread",
    "remote_gists",
    "task_facts",
    "work_progress",
    "remote_mine",
    "remote_people",
    "remote_all",
    "work_final",
    "remote_last",
    "story_ordinary",
    "story_openings",
    "room_emergency",
    "task_only",
    "protected_replies",
    "remote_count",
    "story_count",
    "unread_count",
    "physical_rows",
    "room_ranges",
    "owner",
]
TELLING = frozenset(STAGES[: STAGES.index("story_openings")])
ORDINARY = frozenset(STAGES[:6] + ["work_final", "story_ordinary"])
ROOM = frozenset(["F1", "F2", "F4", "F7p", "F7a", "F8", "F8a"])
LISTS = {"F7a": ("F2", "F7p", "F7"), "F5a": ("F5",), "F8a": ("F8",)}
type Pair = tuple[str, str]


@dataclass(frozen=True)
class Form:
    step: str
    key: str
    stage: str
    whole: int
    short: int
    physical: bool = False
    parent: str = ""
    unread: int = 0

    @property
    def pair(self) -> Pair:
        return self.step, self.key

    def replaces(self) -> tuple[Pair, ...]:
        s, k = self.pair
        if s in ("F2", "F6w", "F7p") and k.startswith("bare:"):
            return ((s, k[5:]),)
        if s == "F2" and k.startswith("work:") and k.endswith(":final"):
            return ((s, k.removesuffix(":final") + ":progress"),)
        if s == "F5":
            return (("F5l", k),)
        if s == "F6g":
            group = group_key(k)
            names = ("events:" + group, group, "all:" + group, "last:" + group)
            return tuple((s, name) for name in names[: names.index(k)])
        return ()


def group_key(key: str) -> str:
    return key.split(":", 1)[1] if key.startswith(("events:", "all:", "last:")) else key


@dataclass(frozen=True)
class Level:
    selected: frozenset[Pair] = frozenset()
    by_budget: int = 0


def fit(
    forms: Iterable[Form],
    bounds: Bounds,
    measure: Callable[[Level], int],
    *,
    kept: Level = Level(),
    saving: int = 0,
    floor: frozenset[str] | None = None,
    floor_bound: int | None = None,
    keeps: frozenset[str] = frozenset(),
) -> Level:
    """Сначала уступают старшие записи ступени, возврат идёт с ближайших.

    Цена отдельной записи лишь ускоряет поиск. При переходе через границу и
    при каждом возврате сверяем стоимость целого представления с указателями.
    """
    price = lru_cache(maxsize=24)(measure)
    current = price(kept)
    bound = minimum(bounds.margin, bounds.budget, bounds.physical)
    target = minimum(bound, current - saving) if saving else bound
    if target is None or current <= target:
        return kept
    budget = bound is not None and bounds.budget == bound
    steps = sorted(forms, key=lambda x: (STAGES.index(x.stage), LADDER.index(x.step)))
    table = {f.pair: f for f in steps}
    replaced = {f.pair: below for f in steps if (below := f.replaces())}
    covering: dict[Pair, set[Pair]] = {}
    for pair, below in replaced.items():
        for other in below:
            covering.setdefault(other, set()).add(pair)
    old = kept.selected.intersection(table)
    taken = set(old)
    forced: set[Pair] = set()

    def hidden(f: Form) -> bool:
        if f.pair in covering and not covering[f.pair].isdisjoint(taken):
            return True
        if f.step not in ("F6w", "F6g"):
            return False
        key = f.parent if f.step == "F6w" else group_key(f.key)
        return ("F6a", key) in taken or (
            f.step == "F6w" and any(("F6g", n) in taken for n in (key, "all:" + key, "last:" + key))
        )

    def level(pairs: set[Pair]) -> Level:
        visible = pairs.copy()
        for p in pairs:
            if p in replaced:
                visible.difference_update(replaced[p])
        present = {s for s, _ in visible}
        for s, names in LISTS.items():
            if s in present and present.isdisjoint(names):
                visible.difference_update([p for p in visible if p[0] == s])
        extra = len(visible - old - forced) if budget else 0
        return Level(frozenset(visible), kept.by_budget + extra)

    def cost() -> int:
        return price(level(taken))

    clean = price(level(taken.union(f.pair for f in steps if f.stage in ORDINARY))) <= target
    counted = any(s == "F6a" and i != "unread" for s, i in old)
    added: list[tuple[Form, int]] = []
    for form in steps:
        if current <= target:
            current = cost()
            if current <= target:
                break
        s, k = pair = form.pair
        if pair in taken or form.physical or (clean and form.stage not in ORDINARY) or hidden(form):
            continue
        held = floor is not None and (s in keeps or form.stage not in floor)
        if held and (floor_bound is None or (current := cost()) <= floor_bound):
            continue
        if s in LISTS or s == "F8" or s == "F6a" and (k == "unread" or not counted):
            extra = {pair}
            if s == "F8a":
                extra.update(p for p in table if p[0] == "F8" and p not in taken)
            before = cost()
            taken.update(extra)
            actual = cost()
            # Первая общая строка с числом бесед оплачивает и общий заголовок.
            if actual >= before and not (s == "F6a" and k != "unread" and not counted):
                taken.difference_update(extra)
                continue
            delta, current = before - actual, actual
            if held:
                forced.update(extra)
        else:
            whole = form.whole
            if s in ("F6g", "F6a"):
                group = group_key(k)
                for name in ("last:" + group, "all:" + group, group, "events:" + group):
                    if ("F6g", name) in taken:
                        whole = table["F6g", name].short
                        break
            if s == "F5" and ("F5l", k) in taken:
                whole = table["F5l", k].short
            if s == "F2" and k.startswith("work:") and k.endswith(":final"):
                prior = form.replaces()[0]
                if prior in taken:
                    whole -= table[prior].whole - table[prior].short
            delta = whole - form.short
            if delta <= 0:
                continue
            current -= delta
            taken.add(pair)
            if held:
                forced.add(pair)
        added.append((form, delta))
        counted |= s == "F6a" and k != "unread"

    current = restore(added, taken, cost, hidden, target)
    # Нерассказанные слова владельца могут занять весь рабочий запас.
    if bounds.physical is not None and (floor is None or floor_bound is not None):
        ranges = next((p for p in table if p[0] == "F7a"), None)
        for form in steps:
            if current <= bounds.physical:
                break
            if form.physical and form.pair not in taken:
                taken.add(form.pair)
                if floor is not None:
                    forced.add(form.pair)
                current = cost()
                if current > bounds.physical and ranges and ranges not in taken:
                    taken.add(ranges)
                    if floor is not None:
                        forced.add(ranges)
                    after = cost()
                    if after < current:
                        current = after
                    else:
                        taken.remove(ranges)
                        forced.discard(ranges)
    return level(taken)


def restore(
    added: list[tuple[Form, int]],
    taken: set[Pair],
    cost: Callable[[], int],
    hidden: Callable[[Form], bool],
    target: int,
) -> int:
    current = cost()
    for stage, group in groupby(reversed(added), lambda x: x[0].stage):
        counted = stage == "remote_count" and ("F6a", "unread") in taken
        pending = list(reversed(list(group)))
        while pending:
            batch: list[tuple[Pair, int]] = []
            estimate = current
            while pending:
                form, delta = pending[-1]
                if hidden(form):
                    pending.pop()
                    continue
                if counted:
                    delta += form.unread
                # Даже для одной дорогой строки проверить фактическую цену с заголовками.
                if batch and estimate + delta > target:
                    break
                pending.pop()
                taken.remove(form.pair)
                batch.append((form.pair, delta))
                estimate += delta
                if estimate > target:
                    break
            if not batch:
                break
            actual = cost()
            if actual <= target:
                current = actual
                continue
            taken.update(p for p, _ in batch)
            if len(batch) > 1:
                for p, delta in batch:
                    if not counted and current + delta > target:
                        break
                    taken.remove(p)
                    actual = cost()
                    if actual > target:
                        taken.add(p)
                        break
                    current = actual
            break
    return current
