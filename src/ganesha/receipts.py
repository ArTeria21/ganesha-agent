"""Какую часть ответа можно считать показанной владельцу."""

import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class Incomplete:
    job: int
    confirmed: int
    total: int
    part: int
    state: str

    def status(self, *, prompt: bool = False) -> str:
        detail = {
            "unknown": (
                f"Получили часть {self.part}?"
                if prompt
                else f"Неизвестно, доставлена ли часть {self.part}."
            ),
            "failed": f"Часть {self.part} отклонена.",
            "cancelled": "Доставка остановлена.",
        }.get(self.state, "Доставка ещё идёт.")
        return f"Подтверждена доставка {self.confirmed} из {self.total}. {detail}"

    def visible(self, db: sqlite3.Connection) -> str:
        rows = db.execute(
            """SELECT body FROM outbox WHERE job=? AND part>=0
               AND kind IN ('text','plain','answer') AND state IN ('sent','verified')
               ORDER BY part""",
            (self.job,),
        )
        return "".join(r[0] for r in rows)

    def history(self, db: sqlite3.Connection) -> str:
        note = f"[Telegram · {self.status()} Остальное не считать показанным. Оригинал event:{self.job}]"
        return (note + "\n" + self.visible(db)).rstrip()


def incomplete(db: sqlite3.Connection, job: int) -> Incomplete | None:
    """Служебные сообщения, в том числе расшифровка с part<0, не входят в ответ."""
    row = db.execute(
        """SELECT part,state FROM outbox WHERE job=? AND part>=0 AND route LIKE 'telegram:%'
           AND state NOT IN ('sent','verified') ORDER BY part LIMIT 1""",
        (job,),
    ).fetchone()
    if not row:
        return None
    confirmed, total = db.execute(
        """SELECT sum(state IN ('sent','verified')),count(*) FROM outbox WHERE job=? AND part>=0""",
        (job,),
    ).fetchone()
    return Incomplete(job, confirmed, total, row["part"] + 1, row["state"])
