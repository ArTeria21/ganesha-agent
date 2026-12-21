#!/bin/sh
set -eu
umask 077
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
    echo "Нужен uv. Установите его по инструкции https://docs.astral.sh/uv/ и повторите запуск." >&2
    exit 1
fi
if [ "${1-}" = "--home" ] && [ "$#" -ge 2 ]; then
    root=$2
    shift 2
    exec uv run --locked --no-dev ganesha --home "$root" setup "$@"
fi
exec uv run --locked --no-dev ganesha setup "$@"
