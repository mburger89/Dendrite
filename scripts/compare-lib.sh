# What `speed-compare.sh` and `guess-compare.sh` share for runs over several model files: the work is cut into units, the
# units are packed into holds of a few minutes, and each finished unit is marked, so that a run can be stopped at any
# time and gone on with. To be sourced by a script that has set ROOT, SELF and LABEL and has a `run_one` function.
#
# A unit is what has to share a hold: usually one process of each engine, one after the other. Turns of a comparison are
# different units, and units of different turns never share a hold, so that each turn meets the Mac at another time.
#
#   DENDRITE_MODELS  a folder with a file for each model, named by its short name, that holds the model file's path
#   COMPARE_HOLD     what every hold is run with (default: this folder's gpu.sh --timed --limit 6)
#   COMPARE_BUDGET   the seconds of a hold the runs may fill (default 270); a unit that would pass it waits for the next
#   COMPARE_WAIT   the seconds to wait after a hold was refused for memory (status 75), before it is tried again (600);
#                  six refusals in a row end the series
#   COMPARE_QUICK=1  short untimed runs to see that everything works; their figures mean nothing
#   COMPARE_OURS, COMPARE_LLAMA, COMPARE_ROOM   other programs and another memory check, for compare-test.sh
#   COMPARE_REPEAT  units to run again though they are marked, comma separated (those that stayed noisy are named)
#
# A folder's figures are of one build and one set of settings: `settings` in it records them, and a run with others is
# refused. `.lock` is there while a run works in the folder.
#
# In the run's folder: `marks` has a line for each finished unit (its name, `ok` or `noisy`, and the seconds it took),
# and the raw files get the records. A unit is run again after a noisy run, once; its latest records count. `.work`
# holds what each hold wrote before it was sorted into the raw files; nothing is deleted from it, so that what a stopped
# hold had measured can still be looked at. It goes with the run's folder.

# The holds are run from the checkout, so what was given relative to where we are now is made absolute first. A program
# named without a folder is left to the PATH.
absolute() {
    local name
    for name in DENDRITE_MODELS COPY_REPLIES; do
        case ${!name:-} in "" | /*) ;; *) export "$name=$PWD/${!name}" ;; esac
    done
    for name in COMPARE_OURS COMPARE_LLAMA COMPARE_ROOM; do
        case ${!name:-} in /*) ;; */*) export "$name=$PWD/${!name}" ;; esac
    done
    # A command line, not a path: only its first word can be a program of ours.
    name=${COMPARE_HOLD:-}
    case ${name%% *} in /*) ;; */*) export COMPARE_HOLD="$PWD/$name" ;; esac
}
absolute

OURS=${COMPARE_OURS:-$ROOT/.build/release/dendrite-proof}
LLAMA=${COMPARE_LLAMA:-$ROOT/Tools/Check/.build/release/dendrite-check}
BUDGET=${COMPARE_BUDGET:-270}
QUICK=${COMPARE_QUICK:-}
TAB=$(printf '\t')

die() { echo "$LABEL: $*" >&2; exit 2; }

# The model file of a short name.
model_path() {
    local list=${DENDRITE_MODELS:?set DENDRITE_MODELS to the folder of model names}
    [ -s "$list/$1" ] || die "no model '$1' in DENDRITE_MODELS"
    cat "$list/$1"
}

# Waits up to a minute for the memory the last process held. A model must not be loaded without it.
room() {
    if [ -n "${COMPARE_ROOM:-}" ]; then "$COMPARE_ROOM"; return; fi
    local level free
    for _ in $(seq 30); do
        level=$(sysctl -n kern.memorystatus_vm_pressure_level)
        free=$(memory_pressure -Q | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p')
        if [ "$level" = 1 ] && [ "${free:-0}" -ge 60 ]; then return 0; fi
        sleep 2
    done
    echo "$LABEL: STOPPED: no room for the model (pressure level $level, ${free:-?} % free)"
    return 1
}

# Seconds to load a model and take its first step, of a step of one token in ms, and tokens read a second. Estimates
# from the files' sizes, for packing the holds; a unit's own measured time replaces the sum once it has run.
figures() {
    case $1 in
        coder7b-q4) LOAD=5 STEP=30 READ=1000 ;;
        llama8b-q4 | qwen3-8b-q4) LOAD=5 STEP=32 READ=950 ;;
        devstral-q4) LOAD=10 STEP=92 READ=330 ;;
        27b-*) LOAD=12 STEP=110 READ=290 ;;
        4b-*) LOAD=4 STEP=20 READ=1500 ;;
        *) LOAD=8 STEP=60 READ=600 ;;
    esac
}

# Appends a unit to $UNITS: name, turn, header, model, then a run each as "seconds;raw;engine;kind;arguments...".
unit() {
    local line="$1$TAB$2$TAB$3$TAB$4"
    shift 4
    local run
    for run in "$@"; do line="$line$TAB$run"; done
    printf '%s\n' "$line" >>"$UNITS"
}

# A unit's estimate: what it last took, or the most its units of other turns took, or the sum of its runs.
estimate() {
    local name=$1 measured="" sum=0 run
    shift
    [ ! -f "$DIR/marks" ] || measured=$(awk -v name="$name" -v kind="${name%.t*}." \
        '$2 == "repeat" { next } $1 == name { own = $3 } index($1, kind) == 1 && $3 > most { most = $3 } END { print own ? own : most }' "$DIR/marks")
    if [ -n "$measured" ]; then echo "$measured"; return; fi
    for run in "$@"; do sum=$((sum + ${run%%;*})); done
    echo "$sum"
}

# Done: marked ok, or noisy twice, since it was last asked for again.
done_already() {
    [ -f "$DIR/marks" ] || return 1
    awk -v name="$1" '$1 == name { if ($2 == "repeat") { ok = 0; noisy = 0 } else if ($2 == "ok") ok = 1; else noisy++ } END { exit !(ok || noisy >= 2) }' "$DIR/marks"
}

# The turns that have units, lowest first.
turns() { awk -F '\t' '{ print $2 }' "$UNITS" | sort -n -u; }

# The units of one turn that are still to run, into $2. Fails when there is none.
left_of() {
    local line
    : >"$2"
    while IFS= read -r line; do
        done_already "${line%%"$TAB"*}" || printf '%s\n' "$line" >>"$2"
    done < <(awk -F '\t' -v turn="$1" '$2 == turn' "$UNITS")
    [ -s "$2" ]
}

# What the holds would hold, without running anything: the same first fit as `inside_hold`.
dry_run() {
    local turn fields est used names hold=0 total=0 count=0 left=$WORK/left next=$WORK/next
    for turn in $(turns); do
        left_of "$turn" "$left" || continue
        while [ -s "$left" ]; do
            used=0 names=""
            : >"$next"
            while IFS=$TAB read -r -a fields; do
                est=$(estimate "${fields[0]}" "${fields[@]:4}")
                if [ "$used" = 0 ] || [ $((used + est)) -le "$BUDGET" ]; then
                    used=$((used + est))
                    names="$names ${fields[0]}(${est}s)"
                    count=$((count + 1))
                else
                    (IFS=$TAB; printf '%s\n' "${fields[*]}") >>"$next"
                fi
            done <"$left"
            cp "$next" "$left"
            hold=$((hold + 1))
            total=$((total + used))
            echo "hold $hold, turn $turn, about ${used}s:$names"
        done
    done
    echo "$LABEL: $hold holds, $count units, about $total seconds ($((total / 60)) minutes) inside them"
}

# What else the machine is doing, to explain a noisy unit later: a line in the folder's load.log.
note_load() {
    local load top
    load=$(sysctl -n vm.loadavg | awk '{ print $2 }')
    top=$(ps -Ao pcpu=,comm= -r | awk 'NR <= 3 { cpu = $1; sub(/^ *[0-9.]+ +/, ""); sub(/.*\//, "")
        printf "%s%s %s%%", (NR > 1 ? ", " : ""), $0, cpu }')
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $1 load $load; top: $top" >>"$DIR/load.log"
}

# Inside a hold: the units of $1 in order, each only while its estimate still fits, and each run only likewise; their
# output goes to the folder $2. A unit that is skipped or cut short has no `done` file and is run again in a later hold.
inside_hold() {
    local list=$1 into=$2 fields name est run parts index first=1 status begun
    SECONDS=0
    # The hold may have been waited for: what was true at the start of the series has to be true still.
    UNITS=$list
    settings_now >"$into/settings"
    refuse_others "$into/settings"
    local held
    held=$(awk -F '\t' '{ printf "%s%s", (NR > 1 ? "," : ""), $1 }' "$list")
    note_load "start $held"
    trap "note_load 'end $held'" EXIT
    while IFS=$TAB read -r -a fields; do
        name=${fields[0]}
        est=$(estimate "$name" "${fields[@]:4}")
        if [ "$first" != 1 ] && [ $((SECONDS + est)) -gt "$BUDGET" ]; then continue; fi
        begun=$SECONDS
        # So that the first load reads from the file cache like all the others.
        cat "$(model_path "${fields[3]}")" >/dev/null
        index=0
        for run in "${fields[@]:4}"; do
            IFS=';' read -r -a parts <<<"$run"
            if [ "$first" != 1 ] && [ $((SECONDS + parts[0])) -gt $((BUDGET + 30)) ]; then
                echo "$LABEL: no time left for the rest of $name"
                return 0
            fi
            index=$((index + 1))
            room
            echo "$LABEL: $name, run $index: ${parts[*]:2}" >&2
            status=0
            run_one "${fields[3]}" "${parts[@]:2}" >"$into/$name.$index.out" 2>&1 || status=$?
            grep -v '^{' "$into/$name.$index.out" >&2 || true
            if [ "$status" != 0 ]; then
                echo "$LABEL: STOPPED: $name, run $index, status $status"
                return "$status"
            fi
        done
        echo $((SECONDS - begun)) >"$into/$name.done"
        first=0
    done <"$list"
}

# After a hold: the records of its finished units, from the folder $2, go to their raw files, and the units are marked.
# How many there were is left in COLLECTED.
collect() {
    local list=$1 from=$2 noisy=$3 fields name run parts index mark headed
    COLLECTED=0
    while IFS=$TAB read -r -a fields; do
        name=${fields[0]}
        [ -f "$from/$name.done" ] || continue
        mark=ok
        [ -z "$noisy" ] || mark=noisy
        index=0
        for run in "${fields[@]:4}"; do
            index=$((index + 1))
            ! grep -q '"noisy":true' "$from/$name.$index.out" || mark=noisy
        done
        index=0 headed=" "
        for run in "${fields[@]:4}"; do
            IFS=';' read -r -a parts <<<"$run"
            index=$((index + 1))
            raw_file "$DIR/${parts[1]}" "${fields[3]}"
            # One header for a unit's runs into one file.
            case "$headed" in
                *" ${parts[1]} "*) ;;
                *) echo "## ${fields[2]} $(date -u +%Y-%m-%dT%H:%M:%SZ)" >>"$DIR/${parts[1]}"
                    headed="$headed${parts[1]} " ;;
            esac
            cat "$from/$name.$index.out" >>"$DIR/${parts[1]}"
        done
        if [ -n "$noisy" ]; then
            for run in $headed; do echo "$noisy" >>"$DIR/$run"; done
        fi
        echo "$name $mark $(cat "$from/$name.done")" >>"$DIR/marks"
        COLLECTED=$((COLLECTED + 1))
    done <"$list"
}

# A raw file names the model that made it, and is refused for another.
raw_file() {
    local raw=$1 path id
    path=$(model_path "$2")
    id="$2 $(wc -c <"$path" | tr -d ' ') bytes"
    mkdir -p "$(dirname "$raw")"
    if [ -s "$raw" ]; then
        [ "$(grep '^## model ' "$raw" | sort -u)" = "## model $id" ] || die "$raw is of another model, or names none"
    else
        echo "## model $id" >>"$raw"
        new_raw "$raw" "$2"
    fi
}

# What a script adds to a raw file when it is made.
new_raw() { :; }

# One run at a time works in a folder.
lock_run() {
    mkdir "$DIR/.lock" 2>/dev/null || die "another run is in this folder: its lock is $DIR/.lock (if none runs, remove that empty folder)"
    trap 'rmdir "$DIR/.lock"' EXIT
}

# What a folder's figures depend on, a line each: a name, a tab, its value.
settings_now() {
    local fields run runs
    printf 'program.ours\t%s\n' "$(shasum -a 256 <"$OURS" | cut -c1-16)"
    printf 'program.llama\t%s\n' "$(shasum -a 256 <"$LLAMA" | cut -c1-16)"
    # llama.cpp itself is a library beside its program, which is linked to it as it starts.
    local library
    library=$(dirname "$LLAMA")/llama.framework/Versions/A/llama
    [ ! -f "$library" ] || printf 'program.llama.framework\t%s\n' "$(shasum -a 256 <"$library" | cut -c1-16)"
    # The kernels are compiled at run time from files beside the program: a change to one does not change the program.
    printf 'kernels\t%s\n' "$(find "$(dirname "$OURS")/" -name '*.metal' -exec shasum -a 256 {} + | awk '{ print $1 }' |
        sort | shasum -a 256 | cut -c1-16)"
    own_settings
    while IFS=$TAB read -r -a fields; do
        runs=""
        # A run without its estimate.
        for run in "${fields[@]:4}"; do runs="$runs ${run#*;}"; done
        printf 'unit.%s\t%s\n' "${fields[0]}" "${runs# }"
    done <"$UNITS"
}

# What a script adds to them: settings that are not part of a unit's runs. It may be defined before this file is read.
declare -F own_settings >/dev/null || own_settings() { :; }

# Stops the run if what is noted in the folder is not so now, as written into the file $1.
refuse_others() {
    local differs
    differs=$(awk -F '\t' 'FILENAME == ARGV[1] { was[$1] = $2; next }
        ($1 in was) && was[$1] != $2 { print "  " $1 ": was " was[$1] ", now " $2 }' "$DIR/settings" "$1")
    [ -z "$differs" ] || die "this folder has figures of other settings; use a new folder. What differs:
$differs"
}

# Refuses a folder whose figures are of something else, and notes what is new.
same_settings() {
    local now=$WORK/settings kept=$DIR/settings
    [ -f "$kept" ] || [ ! -s "$DIR/marks" ] || die "$DIR has marks but no settings: its figures are of an unknown build; use a new folder"
    settings_now >"$now"
    [ -f "$kept" ] || : >"$kept"
    refuse_others "$now"
    awk -F '\t' 'FILENAME == ARGV[1] { was[$1] = 1; next } !($1 in was)' "$kept" "$now" >"$WORK/new"
    cat "$WORK/new" >>"$kept"
}

# The units that were noisy twice: they count as done, and their figures are tagged or left out.
name_noisy() {
    local name names=""
    while IFS=$TAB read -r name _; do
        awk -v name="$name" '$1 == name { if ($2 == "repeat") { ok = 0; noisy = 0 } else if ($2 == "ok") ok = 1; else noisy++ }
            END { exit !(!ok && noisy >= 2) }' "$DIR/marks" && names="$names,$name"
    done <"$UNITS"
    [ -z "$names" ] || echo "$LABEL: stayed noisy: ${names#,} (COMPARE_REPEAT=${names#,} runs them again; give the same" \
        "parts, and for tuning units the same TUNE_SETTINGS and TUNE_TURNS)"
}

# A short name stands in DENDRITE_MODELS for whatever path was written there: the file's own header has to say the same,
# or one model's figures are reported under another's name.
check_names() {
    local name path said
    for name in $(awk -F '\t' '{ print $4 }' "$UNITS" | sort -u); do
        path=$(model_path "$name")
        said=$("$LLAMA" name --model "$path") || die "cannot read which model '$name' in DENDRITE_MODELS is"
        [ "$said" = "$name" ] || die "DENDRITE_MODELS: '$name' names a file that is $said by its header"
    done
}

# Holds until every unit is done. A run that fails ends the series: what stopped it may be short memory.
run_units() {
    local turn list into noisy status runner program number=0 refused=0 COMPARE_REPEAT=${COMPARE_REPEAT:-}
    for program in "$OURS" "$LLAMA"; do [ -x "$program" ] || die "build first: $program is missing"; done
    if [ -n "${COMPARE_HOLD:-}" ]; then read -r -a runner <<<"$COMPARE_HOLD"
    elif [ -n "$QUICK" ]; then runner=("$ROOT/scripts/gpu.sh" --limit 6)
    else runner=("$ROOT/scripts/gpu.sh" --timed --limit 6); fi
    lock_run
    same_settings
    check_names
    for program in ${COMPARE_REPEAT//,/ }; do
        awk -F '\t' -v name="$program" '$1 == name { found = 1 } END { exit !found }' "$UNITS" ||
            die "COMPARE_REPEAT: no unit '$program' in this call; give the part it belongs to, and for a tuning unit the" \
                "same TUNE_SETTINGS and TUNE_TURNS"
    done
    for program in ${COMPARE_REPEAT//,/ }; do echo "$program repeat 0" >>"$DIR/marks"; done
    export DENDRITE_MODELS
    cd "$ROOT"  # gpu.sh finds its locks from the folder it is started in.
    for turn in $(turns); do
        while :; do
            number=$((number + 1))
            into=$WORK/hold-$number
            mkdir "$into"
            list=$into/units
            left_of "$turn" "$list" || break
            status=0
            "${runner[@]}" "$SELF" --hold "$list" "$DIR" "$into" 2>&1 | tee "$into/hold.log" || status=$?
            noisy=$(grep -m1 'gpu.sh: NOISY' "$into/hold.log" || true)
            # Stopped for memory: what the hold had finished ran while memory was already getting short.
            [ "$status" != 137 ] || noisy="gpu.sh: NOISY: this hold was stopped for memory"
            collect "$list" "$into" "$noisy"
            [ "$COLLECTED" = 0 ] || refused=0
            # Refused for memory: another program may have loaded a model, and is likely to let it go again.
            if [ "$status" = 75 ]; then
                refused=$((refused + 1))
                if [ "$refused" -lt 6 ]; then
                    echo "$LABEL: the hold was refused ($refused in a row); trying again in ${COMPARE_WAIT:-600} s" >&2
                    sleep "${COMPARE_WAIT:-600}"
                    continue
                fi
                echo "$LABEL: gave up after 6 tries in a row" >&2
            fi
            if [ "$status" != 0 ]; then
                echo "$LABEL: STOPPED with status $status; what was finished is marked, and the same command goes on" >&2
                exit "$status"
            fi
            [ "$COLLECTED" -gt 0 ] || die "a hold finished no unit; see $into/hold.log"
        done
    done
    echo "$LABEL: every unit is done"
    name_noisy
}

# The folder of a run, a new work folder in it for this call, and the units' list. A quick run has a folder of its
# own in it: its marks and figures must not stand for a real one's.
open_run() {
    local folder=$1${QUICK:+/quick}
    mkdir -p "$folder/.work"
    DIR=$(cd "$folder" && pwd)
    WORK=$(mktemp -d "$DIR/.work/XXXXXX")
    UNITS=$WORK/units
    : >"$UNITS"
}
