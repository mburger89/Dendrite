#!/bin/bash
# Our speed beside llama.cpp's, in turns, one process at a time, each with the whole model. Writing and checking are one
# hold each, turns ours, llama.cpp's, llama.cpp's, ours. Reading is four holds of two turns for each size: that order and
# then the reverse, llama.cpp's, ours, ours, llama.cpp's. `pause`, what a rest costs, is one hold like writing. Every
# hold is timed and ends within 10 minutes.
#
# Usage: scripts/speed-compare.sh RAW [write|check|read-512|read-2000|read-8000|pause ...]   (without a part, all of them)
#   RAW gets every line; running a part again appends, and the summary takes the latest run of each hold.
#   RAW names its model, and is refused for another.
#   DENDRITE_MODEL   names the model file; RAW says which of the tried files it is by its short name
#   DENDRITE_GPU_SH  another gpu.sh than this folder's
#   SPEED_REST       seconds of rest before every timed reading (default 5)
#   SPEED_QUICK=1    a short untimed run to see that everything works; its figures mean nothing
# Build first: swift build -c release, here and in Tools/Check.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OURS="$ROOT/.build/release/dendrite-proof"
LLAMA="$ROOT/Tools/Check/.build/release/dendrite-check"

# The model file as records know it: its short name and its size.
model_id() { echo "$("$LLAMA" name --model "$DENDRITE_MODEL" || echo unknown) $(wc -c <"$DENDRITE_MODEL" | tr -d ' ') bytes"; }

# Waits up to a minute for the memory the last process held. The model must not be loaded without it.
room() {
    local level free
    for _ in $(seq 30); do
        level=$(sysctl -n kern.memorystatus_vm_pressure_level)
        free=$(memory_pressure -Q | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p')
        if [ "$level" = 1 ] && [ "${free:-0}" -ge 60 ]; then return 0; fi
        sleep 2
    done
    echo "speed-compare: STOPPED: no room for the model (pressure level $level, ${free:-?} % free)"
    return 1
}

# Inside the hold: the part, then the turns as number:engine.
if [ "${1:-}" = "--hold" ]; then
    PART=$2
    shift 2
    QUICK=${SPEED_QUICK:-}
    # So that the first load reads from the file cache like all the others.
    cat "$DENDRITE_MODEL" >/dev/null
    # Into the records, which name no path or file.
    echo "speed-compare: model $(model_id)"
    for each in "$@"; do
        turn=${each%:*}
        engine=${each#*:}
        room
        echo "speed-compare: $PART, turn $turn, $engine" >&2
        status=0
        if [ "$engine" = ours ]; then
            "$OURS" speed --model "$DENDRITE_MODEL" --part "$PART" --turn "$turn" --rest "$SPEED_REST" \
                ${QUICK:+--quick} || status=$?
        else
            "$LLAMA" speed --model "$DENDRITE_MODEL" --part "$PART" --turn "$turn" --rest "$SPEED_REST" \
                ${QUICK:+--quick yes} || status=$?
        fi
        if [ "$status" != 0 ]; then
            echo "speed-compare: STOPPED: turn $turn $engine status $status"
            exit "$status"
        fi
    done
    exit 0
fi

PARTS="write check read-512 read-2000 read-8000 pause"
[ $# -ge 1 ] || { echo "usage: $0 RAW [${PARTS// /|} ...]" >&2; exit 2; }
RAW=$1
shift
[ $# -gt 0 ] || set -- $PARTS
: "${DENDRITE_MODEL:?set DENDRITE_MODEL to the model file}"
for program in "$OURS" "$LLAMA"; do
    [ -x "$program" ] || { echo "speed-compare: build first: $program is missing" >&2; exit 2; }
done
for part in "$@"; do
    case " $PARTS " in *" $part "*) ;; *) echo "speed-compare: no part '$part'" >&2; exit 2 ;; esac
done
RAW=$(cd "$(dirname "$RAW")" && pwd)/$(basename "$RAW")
# RAW holds one model file's figures: the summary takes the latest run of each hold and would mix two files' silently.
MODEL_ID=$(model_id)
if [ -s "$RAW" ] && [ "$(grep '^## model ' "$RAW" | sort -u)" != "## model $MODEL_ID" ]; then
    echo "speed-compare: $RAW is of another model, or names none (this one: $MODEL_ID); give another RAW" >&2
    exit 2
fi
[ -s "$RAW" ] || echo "## model $MODEL_ID" >>"$RAW"
cd "$ROOT"  # gpu.sh finds its locks from the folder it is started in.
TIMING=--timed
export SPEED_REST=${SPEED_REST:-5}
[ -z "${SPEED_QUICK:-}" ] || TIMING=""
STATUS=0
# One hold: the part, the hold's letter, the turns.
hold() {
    local part=$1 name=$2
    shift 2
    echo "## part $part hold $name $(date -u +%Y-%m-%dT%H:%M:%SZ)" >>"$RAW"
    "${DENDRITE_GPU_SH:-$ROOT/scripts/gpu.sh}" $TIMING --limit 10 "$ROOT/scripts/speed-compare.sh" --hold "$part" "$@" 2>&1 \
        | tee -a "$RAW" | { grep -v '^{' || true; } || STATUS=1
}
for part in "$@"; do
    case "$part" in
        write | check | pause) hold "$part" a 1:ours 2:llama 3:llama 4:ours ;;
        *)
            hold "$part" a 1:ours 2:llama
            hold "$part" b 3:llama 4:ours
            hold "$part" c 5:llama 6:ours
            hold "$part" d 7:ours 8:llama
            ;;
    esac
done
"$OURS" speed-summary --file "$RAW"
exit $STATUS
