#!/bin/bash
# Whole replies with guessing, ours beside llama.cpp's with its MTP layer and Bismuth's planner, one process at a time,
# each with the whole model. Both engines follow the same replies, which llama.cpp writes plainly beforehand.
#
# Usage: scripts/guess-compare.sh RAW [--quick] [guess|plain|four ...]   (without a part: guess and plain)
#   guess  both guess, at most 7 ahead: for each mode and each half of the prompts two holds, ours then llama.cpp, and
#          later llama.cpp then ours
#   plain  neither guesses, prompts 0, 3 and 7: one hold for each mode, ours, llama.cpp's, llama.cpp's, ours
#   four   as guess, with llama.cpp asking for at most 4 guesses, as Bismuth did; only when asked for
#   --quick  one hold with 2 prompts of 40 tokens, to see that everything works; its figures mean nothing. Its replies
#          are kept as RAW.quick.texts-*, so that a full run with the same RAW does not follow them
#   RAW gets every line, and the followed replies are kept beside it (RAW.texts-greedy.json, -sampled.json), written
#   first if they are not there. RAW and the replies name the model that made them, and are
#   refused for another. Running a part again appends, and the summary takes the latest run of each hold.
#   DENDRITE_MODEL   names the model file; RAW says which of the tried files it is by its short name
#   GUESS_HOLD       what every hold is run with (default: this folder's scripts/gpu.sh --timed --limit 8)
#   GUESS_HEAD       quick (default) or full: what our guesses are scored with
#   GUESS_ONLY       names of holds, as the "## hold" lines of RAW give them: only these are run, to repeat some
# A hold that fails ends the series: what stopped it may be short memory, and the next hold must not run into it.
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
    echo "guess-compare: STOPPED: no room for the model (pressure level $level, ${free:-?} % free)"
    return 1
}

# Inside a hold: the raw file, then one process each as turn:engine:arm:mode:prompts, or texts:mode.
if [ "${1:-}" = "--hold" ]; then
    RAW=$2
    shift 2
    QUICK=${GUESS_QUICK:-}
    # Where the replies to follow are: a quick run's are short, so they have names of their own.
    REPLIES=$RAW${QUICK:+.quick}.texts
    # So that the first load reads from the file cache like all the others.
    cat "$DENDRITE_MODEL" >/dev/null
    # Into the records, which name no path or file.
    echo "guess-compare: model $(model_id)"
    for each in "$@"; do
        IFS=: read -r turn engine arm mode prompts <<<"$each"
        room
        status=0
        if [ "$turn" = texts ]; then
            echo "guess-compare: writing the $engine replies to follow" >&2
            "$LLAMA" guess-texts --model "$DENDRITE_MODEL" --out "$REPLIES-$engine.json" --mode "$engine" \
                ${QUICK:+--quick yes} || status=$?
            [ "$status" != 0 ] || model_id >"$REPLIES-$engine.json.model"
        else
            echo "guess-compare: $arm $mode, turn $turn, $engine, prompts $prompts" >&2
            options=(--model "$DENDRITE_MODEL" --texts "$REPLIES-$mode.json" --arm "$arm" --mode "$mode"
                --turn "$turn" --prompts "$prompts")
            if [ "$engine" = ours ]; then
                "$OURS" guess-speed "${options[@]}" --head "${GUESS_HEAD:-quick}" ${QUICK:+--quick} || status=$?
            else
                "$LLAMA" guess-speed "${options[@]}" ${QUICK:+--quick yes} || status=$?
            fi
        fi
        if [ "$status" != 0 ]; then
            echo "guess-compare: STOPPED: $each status $status"
            exit "$status"
        fi
    done
    exit 0
fi

usage() { echo "usage: $0 RAW [--quick] [guess|plain|four ...]" >&2; exit 2; }
[ $# -ge 1 ] || usage
RAW=$1
shift
QUICK=""
PARTS=()
for word in "$@"; do
    case "$word" in
        --quick) QUICK=1 ;;
        guess | plain | four) PARTS+=("$word") ;;
        *) usage ;;
    esac
done
[ ${#PARTS[@]} -gt 0 ] || PARTS=(guess plain)
: "${DENDRITE_MODEL:?set DENDRITE_MODEL to the model file}"
for program in "$OURS" "$LLAMA"; do
    [ -x "$program" ] || { echo "guess-compare: build first: $program is missing" >&2; exit 2; }
done
RAW=$(cd "$(dirname "$RAW")" && pwd)/$(basename "$RAW")
# RAW holds one model file's figures: the summary takes the latest run of each hold and would mix two files' silently.
MODEL_ID=$(model_id)
if [ -s "$RAW" ] && [ "$(grep '^## model ' "$RAW" | sort -u)" != "## model $MODEL_ID" ]; then
    echo "guess-compare: $RAW is of another model, or names none (this one: $MODEL_ID); give another RAW" >&2
    exit 2
fi
# The followed replies too: another file's would be followed without an error, as the prompts are the same tokens.
for mode in greedy sampled; do
    texts=$RAW.texts-$mode.json
    if [ -z "$QUICK" ] && [ -f "$texts" ] && [ "$(cat "$texts.model" 2>/dev/null)" != "$MODEL_ID" ]; then
        echo "guess-compare: $texts was written by another model, or names none; remove it or give another RAW" >&2
        exit 2
    fi
done
[ -s "$RAW" ] || echo "## model $MODEL_ID" >>"$RAW"
cd "$ROOT"  # gpu.sh finds its locks from the folder it is started in.
export GUESS_QUICK=$QUICK
read -r -a RUNNER <<<"${GUESS_HOLD:-$ROOT/scripts/gpu.sh --timed --limit 8}"
# One hold: its name, then its processes.
hold() {
    local name=$1
    shift
    case " ${GUESS_ONLY:-$name} " in *" $name "*) ;; *) return 0 ;; esac
    echo "## hold $name $(date -u +%Y-%m-%dT%H:%M:%SZ)" >>"$RAW"
    "${RUNNER[@]}" "$ROOT/scripts/guess-compare.sh" --hold "$RAW" "$@" 2>&1 \
        | tee -a "$RAW" | { grep -v '^{' || true; } || {
        echo "guess-compare: STOPPED: hold $name failed; the series ends here" >&2
        "$OURS" guess-summary --file "$RAW"
        exit 1
    }
}

if [ -n "$QUICK" ]; then
    # Everything in one hold: the replies to follow, all four turns of guessing greedily, one of each engine otherwise.
    P=0,7
    hold quick texts:greedy texts:sampled \
        "1:ours:guess:greedy:$P" "2:llama:guess:greedy:$P" "3:llama:guess:greedy:$P" "4:ours:guess:greedy:$P" \
        "1:ours:guess:sampled:$P" "2:llama:guess:sampled:$P" \
        "1:ours:plain:greedy:$P" "2:llama:plain:greedy:$P"
else
    for mode in greedy sampled; do
        [ -f "$RAW.texts-$mode.json" ] || hold "texts-$mode" "texts:$mode"
        if [ ! -f "$RAW.texts-$mode.json" ] && [ -z "${GUESS_ONLY:-}" ]; then
            echo "guess-compare: no $mode replies to follow" >&2
            exit 1
        fi
    done
    for part in "${PARTS[@]}"; do
        for mode in greedy sampled; do
            if [ "$part" = plain ]; then
                P=0,3,7
                hold "plain-$mode" "1:ours:plain:$mode:$P" "2:llama:plain:$mode:$P" "3:llama:plain:$mode:$P" \
                    "4:ours:plain:$mode:$P"
                continue
            fi
            for half in first:0,1,2,3,4,5 second:6,7,8,9,10; do
                P=${half#*:}
                hold "$part-$mode-${half%:*}-a" "1:ours:$part:$mode:$P" "2:llama:$part:$mode:$P"
                hold "$part-$mode-${half%:*}-b" "3:llama:$part:$mode:$P" "4:ours:$part:$mode:$P"
            done
        done
    done
fi
"$OURS" guess-summary --file "$RAW"
