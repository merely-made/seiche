#!/bin/sh
set -eu

FEATURES="${SEICHE_REMOTE_FEATURES:-serde}"

cargo check -p seiche --no-default-features --features "$FEATURES"

cargo test -p seiche --no-default-features --features "$FEATURES" --test engine_free_boundary
cargo test -p seiche --no-default-features --features "$FEATURES" --lib

tree=$(cargo tree -p seiche --no-default-features --features "$FEATURES" -e normal --prefix none)
if printf '%s\n' "$tree" | grep -E '^(rapier2d|rapier|parry2d|parry|nalgebra|simba|glamx) '; then
    echo "engine-free seiche still links the engine" >&2
    exit 1
fi
echo "engine-free seiche: no rapier, parry or nalgebra in the normal dependency tree"
