#!/bin/bash
# Our speed beside llama.cpp's on writing and reading, in turns, one process at a time, each with the whole model. Four
# turns of each engine, each pair in a hold of its own: ours then llama.cpp's, twice the other way round, ours first
# again. A process takes several parts, so that one load serves them.
#
# Usage: scripts/speed-compare.sh [--dry-run] [--quick] [--files A,B,...] DIR [part ...]
#   part: write check read-512 read-2000 read-8000 pause   the comparison's (default: write and the three readings)
#         write-2000 write-6000   writing after a longer prompt, both engines
#         session-6000   ours only: write-6000 through a session, in a process of its own in the same hold, before ours'
#                     writing in two of the four turns and after it in the other two
#         weights27   a step of writing of the 27B, ours only, to put the files' weights read per second beside
#         load        what opening the vocabulary costs, with and without the table of whole words (llama-bpe, tekken)
#         rows        the one-row kernel at the widths never timed, with several splits of a row
#   --files    the short names (default: the four files with one kind of layer)
#   --quick    short untimed runs of one pair, into DIR/quick (also COMPARE_QUICK=1)
#   ROWS_TURNS   the holds to time a split, or a load, in (default 1; "2 3" for two further ones)
#   ROWS_ORDER   the splits of a row in the order a process tries them (default 3,2,6,8,8,6,2,3)
#   ROWS_ONLY    of rows only these, comma separated, as NAME:TENSOR
#   --dry-run  prints the holds with their estimates and runs nothing
#   DIR gets a raw file for each model and kind, and the marks; see compare-lib.sh, which also has the settings.
#   SPEED_REST  seconds of rest before every timed reading (default 5)
# Build first: swift build -c release, here and in Tools/Check.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SELF=$ROOT/scripts/speed-compare.sh
LABEL=speed-compare
. "$ROOT/scripts/compare-lib.sh"
SPEED_REST=${SPEED_REST:-5}
FILES=coder7b-q4,llama8b-q4,qwen3-8b-q4,devstral-q4

run_one() {
    local name=$1 engine=$2 kind=$3 model
    shift 3
    model=$(model_path "$name")
    case $kind in
        speed)  # the parts, the turn
            if [ "$engine" = ours ]; then
                "$OURS" speed --model "$model" --part "$1" --turn "$2" --rest "$SPEED_REST" ${QUICK:+--quick}
            else
                "$LLAMA" speed --model "$model" --part "$1" --turn "$2" --rest "$SPEED_REST" ${QUICK:+--quick yes}
            fi ;;
        load) "$OURS" load-time --model "$model" ${1:-} ;;
        # The tensor, and the order of the splits.
        rows) "$OURS" matmul --model "$model" --tensor "$1" --path row --simdgroups "$2" ;;
    esac
}

# The weights a step of writing reads, for the summary.
new_raw() {
    case $1 in
        *.speed.raw) echo "## weights $("$OURS" weight-bytes --model "$(model_path "$2")")" >>"$1" ;;
    esac
}

# Seconds of one process that runs these parts.
process_seconds() {
    local part sum=$((LOAD + 3))
    for part in ${1//,/ }; do
        case $part in
            write) sum=$((sum + 2 + 210 * STEP / 1000)) ;;
            write-2000) sum=$((sum + 2 + 2000 / READ + 210 * STEP / 1000)) ;;
            write-6000 | session-6000) sum=$((sum + 2 + 6000 / READ + 210 * STEP / 1000)) ;;
            # A warm-up, then the runs, each after its rest.
            read-512) sum=$((sum + 3 * (SPEED_REST + 512 / READ + 1))) ;;
            read-2000) sum=$((sum + 3 * (SPEED_REST + 2000 / READ + 1))) ;;
            read-8000) sum=$((sum + 2 * (SPEED_REST + 8000 / READ + 1))) ;;
            check) sum=$((sum + 8 + 100 * STEP / 1000)) ;;
            pause) sum=$((sum + 80)) ;;
        esac
    done
    echo "$sum"
}

# The tensors whose widths the row kernel was never timed at: the feed-forward's two packings, the Coder's narrow
# matrices, and the output tables.
tensors() {
    case $1 in
        coder7b-q4) echo blk.0.ffn_down.weight blk.3.ffn_down.weight blk.0.attn_v.weight blk.0.attn_q.weight output.weight ;;
        llama8b-q4) echo blk.0.ffn_down.weight blk.4.ffn_down.weight output.weight ;;
        qwen3-8b-q4) echo blk.0.ffn_down.weight blk.4.ffn_down.weight ;;
        devstral-q4) echo blk.0.ffn_down.weight blk.5.ffn_down.weight output.weight ;;
        # Q4_K at 2560, whose split step 1 chose with no order recorded.
        4b-q4) echo blk.0.ffn_up.weight ;;
    esac
}

# The rest before a reading is not part of a unit's runs.
own_settings() { printf 'SPEED_REST\t%s\n' "$SPEED_REST"; }

# The four pairs of turns, as the summary numbers them: the pair's letter, ours' turn, llama.cpp's, who is first.
PAIRS="a:1:2:ours b:4:3:llama c:6:5:llama d:7:8:ours"

build_units() {
    # A quick run is to see that everything works: one pair is enough.
    [ -z "$QUICK" ] || PAIRS="a:1:2:ours"
    local name group part chosen session runs turn=0 pair letter ours theirs first one two swap seconds tensor
    for pair in $PAIRS; do
        IFS=: read -r letter ours theirs first <<<"$pair"
        turn=$((turn + 1))
        for name in ${FILES//,/ }; do
            figures "$name"
            for group in "write read-512 pause write-2000 write-6000" check read-2000 read-8000; do
                chosen=""
                for part in $group; do
                    case " $PARTS " in *" $part "*) chosen="${chosen:+$chosen,}$part" ;; esac
                done
                session=""
                case "$group" in write*)
                    case " $PARTS " in *" session-6000 "*)
                        session="$(process_seconds session-6000);$name.speed.raw;ours;speed;session-6000;$ours" ;;
                    esac ;;
                esac
                [ -n "$chosen$session" ] || continue
                runs=()
                if [ -n "$chosen" ]; then
                    seconds=$(process_seconds "$chosen")
                    one="$seconds;$name.speed.raw;ours;speed;$chosen;$ours"
                    two="$seconds;$name.speed.raw;llama;speed;$chosen;$theirs"
                    if [ "$first" != ours ]; then swap=$one one=$two two=$swap; fi
                    runs=("$one" "$two")
                fi
                if [ -n "$session" ]; then
                    # Beside ours' run of the parts, so that each comes first in two turns.
                    case "$letter${chosen:+with}" in
                        awith | bwith) runs=("$one" "$session" "$two") ;;
                        cwith) runs=("$one" "$two" "$session") ;;
                        dwith) runs=("$session" "$one" "$two") ;;
                        *) runs=("$session") ;;
                    esac
                    chosen="${chosen:+$chosen,}session-6000"
                fi
                unit "speed.$name.${chosen//,/+}.t$turn" "$turn" "part ${chosen//,/+} hold $letter" "$name" "${runs[@]}"
            done
        done
        case " $PARTS " in
            *" weights27 "*)
                figures 27b-q4
                unit "speed.27b-q4.write.t$turn" "$turn" "part write hold $letter" 27b-q4 \
                    "$(process_seconds write);27b-q4.speed.raw;ours;speed;write;$ours" ;;
        esac
    done
    for name in ${FILES//,/ }; do
        case " $PARTS " in
            *" load "*)
                case $name in
                    llama8b-q4 | devstral-q4)
                        # Three of each, in turn about, a process each.
                        for turn in ${ROWS_TURNS:-1}; do
                            unit "load.$name.t$turn" "$turn" "hold load-$name t$turn" "$name" \
                                "5;$name.load.raw;ours;load" "5;$name.load.raw;ours;load;--no-whole-words" \
                                "5;$name.load.raw;ours;load;--no-whole-words" "5;$name.load.raw;ours;load" \
                                "5;$name.load.raw;ours;load" "5;$name.load.raw;ours;load;--no-whole-words"
                        done ;;
                esac ;;
        esac
        case " $PARTS " in
            *" rows "*)
                for tensor in $(tensors "$name"); do
                    case ",${ROWS_ONLY:-$name:$tensor}," in *",$name:$tensor,"*) ;; *) continue ;; esac
                    for turn in ${ROWS_TURNS:-1}; do
                        unit "rows.$name.$tensor.t$turn" "$turn" "hold rows-$tensor t$turn" "$name" \
                            "30;$name.rows.raw;ours;rows;$tensor;${ROWS_ORDER:-3,2,6,8,8,6,2,3}"
                    done
                done ;;
        esac
    done
}

if [ "${1:-}" = "--hold" ]; then
    DIR=$3
    inside_hold "$2" "$4"
    exit
fi
DRY=""
while :; do
    case "${1:-}" in
        --dry-run) DRY=1; shift ;;
        --quick) QUICK=1; export COMPARE_QUICK=1; shift ;;
        --files) FILES=${2:?}; shift 2 ;;
        *) break ;;
    esac
done
ALL="write write-2000 write-6000 session-6000 check read-512 read-2000 read-8000 pause weights27 load rows"
[ $# -ge 1 ] || die "usage: $0 [--dry-run] [--files A,B] DIR [${ALL// /|} ...]"
open_run "$1"
shift
PARTS="${*:-write read-512 read-2000 read-8000}"
for part in $PARTS; do
    case " $ALL " in *" $part "*) ;; *) die "no part '$part'" ;; esac
done
export SPEED_REST
build_units
if [ -n "$DRY" ]; then dry_run; exit; fi
run_units
for raw in "$DIR"/*.speed.raw; do
    [ -f "$raw" ] || continue
    echo "== $(basename "$raw")"
    "$OURS" speed-summary --file "$raw"
done
