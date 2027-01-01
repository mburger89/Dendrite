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
#
# The files with one kind of layer have no guessing layer and copy instead, over several files in units that are marked
# (see compare-lib.sh). Their replies are greedy.
# Usage: scripts/guess-compare.sh [--dry-run] [--quick] [--files A,B,...] DIR texts|tune|tune-llama|copy|onoff ...
#   texts       llama.cpp writes each file's ordinary replies, to be followed by onoff
#   tune        ours copying with each of TUNE_SETTINGS on the four tuning prompts, one process a setting
#   tune-llama  llama.cpp with each of LLAMA_SETTINGS on the same
#   copy        the eight copying replies, ours (COPY_SETTING) beside llama.cpp (LLAMA_BEST), four pairs of turns
#   onoff       our ordinary replies with copying off and with COPY_SETTING, a raw file each
#   TUNE_SETTINGS   ours, comma separated: planned, planned:NEAR:ROWS or fixed:MATCH:GUESSES (default: the rule, the
#                   rule without the look near the last copy, with 16 rows and without both, and fixed 2 and 3 with 15)
#   LLAMA_SETTINGS  llama.cpp's methods, comma separated (default: the eighteen below, most with short matches)
#   TUNE_TURNS      the turns to run of tune and tune-llama (default 1; "2 3" for the best of the first)
#   COPY_SETTING    what ours copies with in copy and onoff (default planned)
#   LLAMA_BEST      llama.cpp's method for each file in copy, as "NAME=METHOD NAME=METHOD"
#   COPY_PAIRS      how many of copy's four pairs of turns to run (default 4; 1 for llama.cpp's runner-up)
#   ONOFF_TURNS     default "1 2 3 4 5 6"
#   COPY_REPLIES    the folder of the reference-NAME folders with copy-replies.json (default Tests/Fixtures)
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

# The copying comparison of the files with one kind of layer.
copying_comparison() {
    SELF=$ROOT/scripts/guess-compare.sh
    LABEL=guess-compare
    . "$ROOT/scripts/compare-lib.sh"
    FILES=coder7b-q4,llama8b-q4,qwen3-8b-q4,devstral-q4
    COPY_REPLIES=${COPY_REPLIES:-$ROOT/Tests/Fixtures}
    COPY_SETTING=${COPY_SETTING:-planned}
    TUNE_TURNS=${TUNE_TURNS:-1}
    ONOFF_TURNS=${ONOFF_TURNS:-1 2 3 4 5 6}
    TUNE_SETTINGS=${TUNE_SETTINGS:-planned,planned:0:64,planned:16:16,planned:0:16,fixed:2:15,fixed:3:15}
    # llama.cpp did best with short matches and at most 7 or 15 guesses. What a longer round costs it is the file's: much
    # more at 17 rows than at 8 on Qwen2.5 Coder 7B, little more at 16 on Llama 3.1 8B.
    LLAMA_SETTINGS=${LLAMA_SETTINGS:-simple:2:7,simple:3:7,simple:4:7,simple:2:15,simple:3:12,simple:4:12,simple:3:15,simple:12:48,map-k:2:7,map-k:2:15,map-k:3:7,map-k:4:7,map-k:3:12,map-k:4:12,map-k:3:15,map-k:12:48,map-k4v:12:48,mod:24:64:48}
    export TUNE_SETTINGS LLAMA_SETTINGS TUNE_TURNS ONOFF_TURNS COPY_SETTING COPY_REPLIES LLAMA_BEST=${LLAMA_BEST:-}

    if [ "${1:-}" = "--hold" ]; then
        DIR=$3
        # The files of the call that this hold is of.
        FILES=${COMPARE_FILES:-$FILES}
        inside_hold "$2" "$4"
        exit
    fi
    local dry="" part
    while :; do
        case "${1:-}" in
            --dry-run) dry=1; shift ;;
            --quick) QUICK=1 ONOFF_TURNS=1; export COMPARE_QUICK=1 ONOFF_TURNS; shift ;;
            --files) FILES=${2:?}; shift 2 ;;
            *) break ;;
        esac
    done
    [ $# -ge 2 ] || die "usage: $0 [--dry-run] [--quick] [--files A,B] DIR texts|tune|tune-llama|copy|onoff ..."
    export COMPARE_FILES=$FILES
    open_run "$1"
    shift
    for part in "$@"; do
        case $part in
            texts | tune | tune-llama | copy | onoff) ;;
            *) die "no part '$part'" ;;
        esac
    done
    for part in "$@"; do
        case $part in
            texts) texts_units ;;
            tune) tune_units ours tune "$TUNE_SETTINGS" ;;
            tune-llama) tune_units llama tune-llama "$LLAMA_SETTINGS" ;;
            copy) copy_units ;;
            onoff) onoff_units ;;
        esac
    done
    if [ -n "$dry" ]; then dry_run; exit; fi
    run_units
    for part in "$@"; do summarise "$part"; done
}

# What a process of an arm takes: the load, a warm-up, then each reply after its rest. A copying reply is taken for 220
# one-token steps, a plain one is 200 tokens.
reply_seconds() {
    local name=$1 replies=$2 rest=$3 steps=$4
    figures "$name"
    echo $((LOAD + 4 + replies * (rest + steps * STEP / 1000 + 1)))
}

texts_units() {
    local name
    for name in ${FILES//,/ }; do
        figures "$name"
        unit "texts.$name.t0" 0 "hold texts.$name" "$name" \
            "$((LOAD + 11 * 200 * STEP / 1000));$name.texts.raw;llama;texts"
    done
}

# ENGINE PART SETTINGS: a process for each setting and file; even turns take the settings the other way round.
tune_units() {
    local engine=$1 part=$2 settings=${3//,/ } turn name setting order seconds
    for turn in $TUNE_TURNS; do
        order=$settings
        [ $((turn % 2)) = 1 ] || order=$(printf '%s\n' $settings | sed '1!G;h;$!d')
        for name in ${FILES//,/ }; do
            seconds=$(reply_seconds "$name" 4 2 220)
            for setting in $order; do
                unit "$part.$name.$setting.t$turn" "$turn" "hold $part.$name.$setting.t$turn" "$name" \
                    "$seconds;tune/$name.${setting//:/-}.raw;$engine;copy;$setting;8,9,10,11;$turn;2"
            done
        done
    done
}

# llama.cpp's method for a file.
llama_best() {
    local pair
    for pair in $LLAMA_BEST; do
        [ "${pair%%=*}" != "$1" ] || { echo "${pair#*=}"; return; }
    done
    [ -z "$dry$QUICK" ] || { echo "simple:12:24"; return; }
    die "LLAMA_BEST names no method for $1"
}

# The pairs of turns as speed-compare.sh has them: ours' turn, llama.cpp's, who is first. Eight prompts in two halves.
copy_units() {
    local turn=0 pair ours theirs first name half one two swap seconds method
    local pairs="1:2:ours 4:3:llama 6:5:llama 7:8:ours"
    [ -z "$QUICK" ] || pairs="1:2:ours"
    for pair in $pairs; do
        IFS=: read -r ours theirs first <<<"$pair"
        turn=$((turn + 1))
        [ "$turn" -le "${COPY_PAIRS:-4}" ] || break
        for name in ${FILES//,/ }; do
            method=$(llama_best "$name")
            seconds=$(reply_seconds "$name" 4 5 220)
            for half in 0,1,2,3 4,5,6,7; do
                one="$seconds;$name.copy.raw;ours;copy;$COPY_SETTING;$half;$ours;5"
                two="$seconds;$name.copy.raw;llama;copy;$method;$half;$theirs;5"
                if [ "$first" != ours ]; then swap=$one one=$two two=$swap; fi
                unit "copy.$name.p${half%%,*}.t$turn" "$turn" "hold copy.$name.p${half%%,*}.t$turn" "$name" "$one" "$two"
            done
        done
    done
}

# Off and on in one unit, so that the two of a turn are as close in time as they can be; in turn about who is first.
onoff_units() {
    local turn name groups prompts one two swap seconds count
    for turn in $ONOFF_TURNS; do
        for name in ${FILES//,/ }; do
            groups="0,1,2,3,4,5 6,7,8,9,10"
            [ "$name" != devstral-q4 ] || groups="0,1,2 3,4,5 6,7,8 9,10"
            [ -z "$QUICK" ] || groups="0 7" # the only replies that texts --quick writes
            for prompts in $groups; do
                count=$(echo "$prompts" | tr ',' '\n' | wc -l | tr -d ' ')
                seconds=$(reply_seconds "$name" "$count" 2 200)
                one="$seconds;$name.off.raw;ours;plain;off;$prompts;$turn;2"
                two="$seconds;$name.on.raw;ours;plain;$COPY_SETTING;$prompts;$turn;2"
                if [ $((turn % 2)) = 0 ]; then swap=$one one=$two two=$swap; fi
                unit "onoff.$name.p${prompts%%,*}.t$turn" "$turn" "hold onoff.$name.p${prompts%%,*}.t$turn" "$name" \
                    "$one" "$two"
            done
        done
    done
}

# The replies that copying follows are a file outside the run's folder.
own_settings() {
    local name replies
    for name in ${FILES//,/ }; do
        replies=$COPY_REPLIES/reference-$name/copy-replies.json
        [ ! -f "$replies" ] || printf 'replies.%s\t%s\n' "$name" "$(shasum -a 256 <"$replies" | cut -c1-16)"
    done
}

run_one() {
    local name=$1 engine=$2 kind=$3 model
    shift 3
    model=$(model_path "$name")
    if [ "$kind" = texts ]; then
        "$LLAMA" guess-texts --model "$model" --out "$DIR/$name.texts-greedy.json" --mode greedy ${QUICK:+--quick yes}
        return
    fi
    # copy or plain: the setting, the prompts, the turn, the rest.
    local arm=$kind texts=$DIR/$name.texts-greedy.json
    [ "$arm" != copy ] || texts=$COPY_REPLIES/reference-$name/copy-replies.json
    [ -s "$texts" ] || { echo "guess-compare: no replies to follow: $texts"; return 1; }
    # Ours takes a fixed setting as MATCH,GUESSES; a comma parts the settings of a list, so it is given as fixed:M:G.
    local copy=$1
    if [[ $engine = ours && $copy = fixed:* ]]; then
        copy=${copy#fixed:}
        copy=${copy/:/,}
    fi
    local options=(--model "$model" --texts "$texts" --arm "$arm" --mode greedy --copy "$copy" --prompts "$2" --turn "$3"
        --rest "$4")
    if [ "$engine" = ours ]; then
        "$OURS" guess-speed "${options[@]}" ${QUICK:+--quick}
    else
        "$LLAMA" guess-speed "${options[@]}" ${QUICK:+--quick yes}
    fi
}

summarise() {
    local name files
    case $1 in
        tune | tune-llama)
            files=$(ls "$DIR"/tune/*.raw | tr '\n' ',')
            "$OURS" settings-summary --files "${files%,}" ;;
        copy)
            for name in ${FILES//,/ }; do
                echo "== $name"
                "$OURS" guess-summary --file "$DIR/$name.copy.raw"
            done ;;
        onoff)
            for name in ${FILES//,/ }; do
                echo "== $name"
                "$OURS" on-off-summary --off "$DIR/$name.off.raw" --on "$DIR/$name.on.raw"
            done ;;
    esac
}

for word in "$@"; do
    case "$word" in
        texts | tune | tune-llama | copy | onoff)
            copying_comparison "$@"
            exit ;;
    esac
done
if [ "${1:-}" = "--hold" ] && [ $# = 4 ] && [ -d "$3" ]; then
    copying_comparison "$@"
    exit
fi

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

usage() {
    echo "usage: $0 RAW [--quick] [guess|plain|four ...]" >&2
    echo "   or: $0 [--dry-run] [--quick] [--files A,B] DIR texts|tune|tune-llama|copy|onoff ..." >&2
    exit 2
}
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
