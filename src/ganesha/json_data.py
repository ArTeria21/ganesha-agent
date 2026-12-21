"""Строгий разбор данных от внешних сервисов и моделей."""

import json
from typing import Any, NoReturn


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Повторяющийся ключ JSON")
    return values


def _nonfinite(_: str) -> NoReturn:
    raise ValueError("Недопустимое число JSON")


def json_object(raw: str) -> dict[str, Any]:
    value = json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_nonfinite)
    if not isinstance(value, dict):
        raise TypeError("Ожидался объект JSON")
    return value
