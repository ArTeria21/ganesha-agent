"""Один запрос модели с ограниченным восстановлением после отказа по размеру."""

import asyncio
import json
import math
import sqlite3
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from functools import partial

from pydantic_ai.messages import ModelRequest, SystemPromptPart
from pydantic_ai.tools import ToolDefinition

from . import fold, tracing
from .config import ModelLimits, Settings
from .context import Snapshot
from .costs import Unavailable
from .direct import Direct, Refusal, Request, refused
from .memory_forms import ROOM, TELLING, Level, fit
from .projection import Presented, Projection
from .recall import Data, text
from .request_size import Meter, Size, meter
from .routing import selected
from .tools import Context, Tool
from .turns import record
from .window import Bounds, Frame, Window, minimum, schemas
from .work import active

NANO_TOOLS = frozenset(
    {
        "read_memory",
        "search_memory",
        "enable_tools",
        "compact_context",
        "open_media",
        "remember_voice",
        "open_source",
        "background_result",
        "read_file",
        "write_file",
        "shell",
    }
)
MODES = (("max", False), ("low", False), ("low", True), ("nano", True))
PASSES = ("reserve", "bodies", "floor", "maps", "memory_rest", "renew", "rescue")


def limits(settings: Settings, model: str, snap: Snapshot) -> Window:
    owner = settings.windows.get(model, ModelLimits())
    known = snap.catalog.get("context")
    total = owner.total
    incoming = owner.input
    if model.startswith("openrouter:"):
        total = total or known
    else:
        incoming = incoming or known
    if rate := settings.tariffs.get(model):
        incoming = minimum(incoming, rate.context)
    limit = snap.measured["limit"] or {}
    total = minimum(total, limit.get("total"))
    incoming = minimum(incoming, limit.get("input"))
    return Window(
        total,
        incoming,
        owner.output or snap.catalog.get("output_limit"),
        bool(owner.total or limit.get("total")),
        4 / 2.7 if "claude" in model.lower() else 1.0,
    )


@dataclass(frozen=True)
class Candidate:
    frame: Frame
    outline: bool
    level: Level
    reply: int
    tools: list[ToolDefinition]
    content: Presented
    size: Size
    reason: str
    padding: int = 0
    rescue: bool = False

    @property
    def estimated(self) -> int:
        return math.ceil(self.size.raw * self.frame.window.ratio)

    def excess(self, active: bool) -> int:
        room = self.frame.room(active=active, reply=self.reply)
        return max(0, self.estimated - room) if room is not None else 0

    def metrics(self) -> Data:
        return {
            **asdict(self.size),
            **asdict(self.frame.window),
            "target": self.frame.target,
            "reserve": self.frame.reserve,
            "reply": self.reply,
            "estimate": self.estimated,
            "margin": self.padding,
            "outline": self.outline,
            "by_budget": self.level.by_budget,
            "rescue": self.rescue,
        }


class Round:
    def __init__(
        self,
        settings: Settings,
        model: str,
        tools: dict[str, type[Tool]],
        view: Projection,
        measure: Meter,
        *,
        runs: Sequence[fold.Run] = (),
        background: bool = False,
    ):
        self.runs = list(runs)
        self.background = background
        self.tell = not model.startswith(fold.HIDDEN)
        self.snap = view.snap
        self.window = limits(settings, model, self.snap)
        self.active = bool(self.snap.previous)
        self.cap = settings.max_tokens
        self.working = settings.windows.get(model, ModelLimits()).working
        self.measure = measure
        self.view = view
        # Старые результаты уступают и без нехватки места, формой F2.
        old = {("F2", f"group:{turn}") for turn in fold.batched(self.snap)}
        view.kept = replace(view.kept, selected=view.kept.selected | (old & view.changes.keys()))
        self.definitions = {n: t.definition() for n, t in tools.items()}
        self.pending = iter(PASSES)
        self.apply_notes = True
        self.calibrated = False
        self.rescued = bool(json.loads(self.snap.previous.get("metrics", "{}")).get("rescue"))

    def frame(self, mode: str) -> Frame:
        return self.window.frame(
            mode,
            self.snap.preferred,
            self.cap,
            working=self.working,
            guide=bool(self.snap.memory.d),
            first=self.snap.memory.first,
        )

    async def present(
        self,
        frame: Frame,
        outline: bool,
        level: Level,
        reason: str,
        *,
        max_reply: int | None = None,
        guide: bool = True,
        rescue: bool = False,
    ) -> Candidate:
        names = schemas(self.definitions, frame.mode, nano=NANO_TOOLS, requested=self.snap.enabled)
        tools = [self.definitions[n] for n in names]
        hidden = [n for n in self.definitions if n not in names]
        catalog = (
            ("Другие доступные инструменты через enable_tools · " + ", ".join(hidden))
            if hidden
            else ""
        )
        rescue = rescue or self.rescued
        content = await asyncio.to_thread(
            self.view.render,
            level,
            outline=outline,
            guide=guide,
            catalog=catalog,
            rescue=rescue,
            apply_notes=self.apply_notes,
        )
        reserve = min(max_reply or frame.ceiling, frame.reserve)
        size = await self.measure.size(content.messages, tools, reserve)
        if not self.calibrated:
            self.calibrated = True
            for raw, used in self.snap.measured["samples"]:
                if not size.media and size.raw / 2 <= raw <= size.raw * 2:
                    self.window = replace(self.window, ratio=used / raw, calibrated=True)
                    frame = self.frame(frame.mode)
                    break
        reply = min(
            max_reply or frame.ceiling, frame.reply(size.raw, cold=not self.window.calibrated)
        )
        if reply != reserve:
            size = await self.measure.size(content.messages, tools, reply)
        if self.snap.proposed and self.apply_notes:
            # Вторая проверка включает всю цепочку и адрес восстановления в оформлении
            # того же SDK. Не менять уже показанную группу, если замена оказалась хуже.
            original = await asyncio.to_thread(
                self.view.render,
                level,
                outline=outline,
                guide=guide,
                catalog=catalog,
                rescue=rescue,
                apply_notes=False,
            )
            before = await self.measure.size(original.messages, tools, reply)
            if size.wire >= before.wire or size.raw > before.raw:
                self.apply_notes = False
                size, content = before, original
        return Candidate(frame, outline, level, reply, tools, content, size, reason, rescue=rescue)

    async def noted(self, chosen: Candidate) -> Candidate:
        """Строка о цене добавляется к уже выбранному запросу и сама ничего не меняет.

        Если с ней запрос не помещается, а без неё помещается, она не отправляется.
        """
        line = self.tell and fold.note(
            self.snap,
            chosen.content.groups,
            chosen.estimated,
            self.runs,
            background=self.background,
        )
        if not line:
            return chosen
        said = ModelRequest([SystemPromptPart(line)])
        content = replace(chosen.content, messages=[*chosen.content.messages, said])
        size = await self.measure.size(content.messages, chosen.tools, chosen.reply)
        sent = replace(chosen, content=content, size=size)
        return chosen if sent.excess(self.active) and not chosen.excess(self.active) else sent

    async def compose(self, mode: str, outline: bool, reason: str) -> Candidate:
        frame = self.frame(mode)
        level = self.view.kept
        candidate = await self.present(frame, outline, level, reason, guide=False)
        frame = candidate.frame
        fixed = max(0, candidate.size.raw - self.view.measure(level))
        bounds = frame.bounds(fixed, active=self.active)
        binds = not self.active and mode == "low" and bounds.budget is not None
        # Max и первый вариант Low оставляют авторский пересказ. При давлении
        # окна сначала уступит подробная карта, после неё — открывающие фразы.
        protect = not outline and (not self.active or mode == "max")
        if candidate.excess(self.active) or bounds.margin is not None:
            chosen = await asyncio.to_thread(
                fit,
                self.view.forms,
                bounds,
                self.view.measure,
                kept=level,
                floor=TELLING if protect or binds else None,
                floor_bound=bounds.window if binds and outline else None,
                keeps=ROOM if binds else frozenset(),
            )
            if chosen != level:
                candidate = await self.present(frame, outline, chosen, reason, guide=False)
        # При переходе между формами меняется служебное оформление SDK.
        if outline and (extra := candidate.excess(self.active)):
            chosen = await asyncio.to_thread(
                fit,
                self.view.forms,
                Bounds(
                    physical=max(
                        0, self.view.measure(candidate.level) - math.ceil(extra / self.window.ratio)
                    )
                ),
                self.view.measure,
                kept=candidate.level,
            )
            if chosen != candidate.level:
                candidate = await self.present(frame, outline, chosen, reason, guide=False)
        return replace(candidate, padding=bounds.padding)

    async def restore_owner(self, best: Candidate) -> Candidate:
        """Экономия от совместной сериализации может вернуть реплики владельца."""
        # На продолжении сохраняем уже показанную ступень сжатия.
        shortened = best.level.selected - self.view.kept.selected
        keys = [f.pair for f in self.view.forms if f.physical and f.pair in shortened]
        if not keys or best.excess(self.active):
            return best
        # Возвращаем с конца. Сначала пробуем всё. При дефиците ищем границу
        # по реальному телу SDK, без отдельной сериализации на каждую реплику.
        level = best.level
        low, high = 0, len(keys)
        n = high
        while low < high:
            proposed = replace(level, selected=level.selected.difference(keys[-n:]))
            attempt = await self.present(
                best.frame, best.outline, proposed, best.reason, guide=False, max_reply=best.reply
            )
            if attempt.excess(self.active):
                high = n - 1
            else:
                best = replace(attempt, padding=best.padding)
                low = n
            n = (high + low + 1) // 2
        return best

    async def start(self) -> Candidate:
        snap = self.snap
        preferred = snap.preferred
        start = next(i for i, (mode, _) in enumerate(MODES) if mode == preferred)
        last = snap.previous
        if last and last["preferred"] == preferred:
            start = MODES.index((last["mode"], json.loads(last["metrics"])["outline"]))
        best: Candidate | None = None
        for mode, outline in MODES[start:]:
            reason = ("owner_" if mode == preferred else "task_local_") + mode
            choice = await self.compose(mode, outline, reason)
            if (
                best is None
                or not self.active
                or choice.size.wire < best.size.wire
                or (
                    choice.frame.reserve < best.frame.reserve
                    and choice.excess(True) < best.excess(True)
                )
            ):
                best = choice
            if best.excess(self.active):
                continue
            if not self.active and mode == "max":
                room = best.frame.room()
                if room is not None and best.estimated + best.padding > room:
                    continue
            if mode == "low" and not outline:
                room = best.frame.room(active=self.active)
                if room is not None and best.estimated + best.padding > room:
                    continue
            break
        assert best
        best = await self.restore_owner(best)
        if snap.memory.d:
            # D никогда не оплачивается удалением ещё одной записи.
            book = await self.present(
                best.frame, best.outline, best.level, best.reason, max_reply=best.reply
            )
            return replace(book, padding=best.padding)
        if best.excess(self.active) and preferred == "nano":
            smaller = await self.rescue(best)
            if smaller:
                return smaller
        return best

    async def rescue(self, old: Candidate) -> Candidate | None:
        if self.snap.preferred != "nano" or self.snap.memory.d or self.active or old.size.media:
            return None
        if "read_memory" not in self.definitions:
            return None
        candidate = await self.present(
            old.frame, True, old.level, "rescue", max_reply=old.reply, rescue=True
        )
        return candidate if candidate.size.wire < old.size.wire else None

    async def retry(self, old: Candidate, error: Refusal) -> Candidate | None:
        """Один отказ разрешает одну отправку. Бесполезные проходы остаются локальными."""
        self.tell = False
        if error.limit:
            if error.kind == "total":
                self.window = replace(
                    self.window, total=minimum(self.window.total, error.limit), proven=True
                )
            else:
                self.window = replace(self.window, input=minimum(self.window.input, error.limit))
        frame = self.frame(old.frame.mode)
        room = frame.room(active=True)
        extra = max(0, old.estimated - (room if room is not None else old.estimated))
        if self.snap.memory.d and error.limit and extra:
            # При первом известном пределе действует то же правило для D, что при старте.
            base = await self.present(
                frame, old.outline, old.level, old.reason, max_reply=frame.reserve, guide=False
            )
            if not base.excess(self.active):
                return replace(old, frame=frame)  # ask запишет unfit без повторной отправки
        margin = math.ceil((self.window.total or self.window.input or old.estimated) / 8)
        saving = math.ceil((extra + margin) / self.window.ratio)
        level, outline = old.level, old.outline
        ceiling = old.reply
        for name in self.pending:
            if name == "reserve":
                if old.reply <= frame.reserve:
                    continue
                ceiling = frame.reserve
                candidate = await self.present(
                    frame, outline, level, name, max_reply=ceiling, rescue=old.rescue
                )
                if (
                    candidate.reply < old.reply
                    and candidate.size.wire <= old.size.wire
                    and candidate.size.digest != old.size.digest
                    and not candidate.excess(self.active)
                ):
                    return candidate
                continue
            if name == "bodies":
                forms = [f for f in self.view.forms if f.key.startswith("group:")]
                selected = await asyncio.to_thread(
                    fit, forms, Bounds(), self.view.measure, kept=level, saving=saving
                )
                level = Level(level.selected | selected.selected, level.by_budget)
            elif name == "floor":
                level = await asyncio.to_thread(
                    fit,
                    self.view.forms,
                    Bounds(),
                    self.view.measure,
                    kept=level,
                    saving=saving,
                    floor=TELLING if not error.limit else None,
                )
            elif name == "maps":
                if outline:
                    continue
                outline = True
                if frame.mode == "max":
                    frame = self.frame("low")
            elif name == "memory_rest":
                level = await asyncio.to_thread(
                    fit,
                    self.view.forms,
                    Bounds(physical=0),
                    self.view.measure,
                    kept=level,
                    saving=self.view.total + 1,
                )
            elif name == "renew":
                frame = self.frame("nano")
            elif name == "rescue":
                return await self.rescue(old)
            if level == old.level and outline == old.outline and frame.mode == old.frame.mode:
                continue
            candidate = await self.present(
                frame, outline, level, name, max_reply=ceiling, rescue=old.rescue
            )
            if candidate.size.wire < old.size.wire and not candidate.excess(self.active):
                return candidate
        return None


def save_view(
    db: sqlite3.Connection,
    ctx: Context,
    model: Direct | Request,
    candidate: Candidate,
    allowed: list[str],
    state: str,
) -> int | None:
    if not active(db, ctx.job):
        return None
    if isinstance(model, Request) and selected(db, ctx.settings, model.profile) != model.name:
        return None
    return db.execute(
        """INSERT INTO context_views(job,model,preferred,mode,reason,metrics,forms,groups_json,tools,state)
           VALUES(?,?,?,?,?,?,?,?,?,?)""",
        (
            ctx.job,
            model.name,
            candidate.frame.preferred,
            candidate.frame.mode,
            candidate.reason,
            text(candidate.metrics()),
            text(sorted(candidate.level.selected)),
            text(candidate.content.groups),
            text(
                {
                    "allowed": allowed,
                    "sent": [t.name for t in candidate.tools],
                    "shell": ctx.settings.shell_mode,
                }
            ),
            state,
        ),
    ).lastrowid


def with_reply(model: Direct | Request, reply: int) -> Direct | Request:
    if isinstance(model, Request):
        return replace(model, direct=replace(model.direct, max_tokens=reply))
    return replace(model, max_tokens=reply)


async def ask(
    ctx: Context,
    model: Direct | Request,
    snap: Snapshot,
    tools: dict[str, type[Tool]],
    heard: tuple[int, ...],
) -> None:
    projection = await asyncio.to_thread(Projection, snap)
    runs = await ctx.store.run(partial(fold.ranges, job=ctx.job))
    async with meter(model) as measure:
        round_ = Round(
            ctx.settings,
            model.name,
            tools,
            projection,
            measure,
            runs=runs,
            background=ctx.message.actor == "background",
        )
        chosen = await round_.start()
        while True:
            candidate = await round_.noted(chosen)
            excess = candidate.excess(round_.active)
            state = "unfit" if excess else "sending"
            view = await ctx.store.run(
                partial(
                    save_view,
                    ctx=ctx,
                    model=model,
                    candidate=candidate,
                    allowed=list(tools),
                    state=state,
                )
            )
            if not view:
                return
            if excess:
                cause = " с обязательным руководством" if snap.memory.d else ""
                raise Unavailable(
                    f"Запрос{cause} не помещается в окно, не хватает около {excess} токенов. "
                    "Выберите модель с большим окном или начните новую беседу."
                )
            async with tracing.generation(
                model.name,
                candidate.content.messages,
                candidate.tools,
                contextMode=candidate.frame.mode,
                contextReason=candidate.reason,
                contextView=view,
                contextWindow=candidate.metrics(),
            ) as step:
                try:
                    reply = await with_reply(model, candidate.reply).request(
                        candidate.content.messages, candidate.tools
                    )
                    step.response = reply
                except (Exception, asyncio.CancelledError) as exc:
                    error = refused(exc) if isinstance(exc, Exception) else None
                    if not error:
                        state = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
                        await ctx.store.execute(
                            "UPDATE context_views SET state=? WHERE id=?", state, view
                        )
                        raise
                    step.status(error.kind)
                    details = candidate.metrics() | {"refusal": error.kind}
                    if error.limit:
                        details["limit"] = {error.kind: error.limit}
                    await ctx.store.execute(
                        "UPDATE context_views SET state='size',metrics=? WHERE id=?",
                        text(details),
                        view,
                    )
                else:
                    await ctx.store.run(
                        partial(
                            record,
                            job=ctx.job,
                            model=model.name,
                            response=reply,
                            tools={t.name: tools[t.name] for t in candidate.tools},
                            consumed=candidate.content.consumed,
                            heard=heard,
                            view=view,
                        )
                    )
                    return
            retry = await round_.retry(chosen, error)
            if not retry:
                raise Unavailable(
                    "Модель отклонила размер. Сократить запрос дальше без потери "
                    "обязательных данных нельзя. Выберите большее окно или новую беседу."
                ) from None
            chosen = retry
