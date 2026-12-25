#!/bin/bash
# Runs a command while holding the GPU, so timings and tests from several worktrees and other projects never overlap.
# Usage: scripts/gpu.sh [--small | --timed] [--limit MINUTES] <command> [arguments...]
#   --small  a correctness test that uses the GPU for a few seconds and under 1 GB: runs beside another project's work, but one
#            at a time, never during our own longer runs, and not while the folder `<shared lock>.quiet` exists
#   --timed  also waits until no Swift build is running, and says afterwards if one started meanwhile
#   --limit  how long the command may run, in whole minutes up to 15. Without it: 6 minutes, or 2 with --small. A command
#            still running then is stopped with everything it started, the locks are released, and the status is 124. The time
#            spent waiting for the lock does not count.
# Memory guard, in every mode: running out has crashed the Mac. A command is stopped like that, with status 137 and a line
# starting `gpu.sh: STOPPED FOR MEMORY:`, when under 12 % of memory is free on two looks, a second apart; when the pressure
# level is 4; or when swap in use has grown by more than 4 GB since the start. Without --small, a run starts only with
# 30 % free: it waits up to a minute for that, then gives up with status 75. For stricter values only (gpu-test.sh):
#   DENDRITE_GPU_MIN_FREE (12, %), DENDRITE_GPU_SWAP_MB (4096), DENDRITE_GPU_START_FREE (30, %),
#   DENDRITE_GPU_START_WAIT (60, seconds), DENDRITE_GPU_FOLLOW_SECONDS (120, below)
# To find out who has the memory, snapshots go to `memory-shortage.log` in the git common folder (kept under 1 MB): when
# under 25 % is free for the first time, when swap has first grown by 1 GB, and at a stop. After a stop a process of its
# own, which holds no lock, adds one every 5 seconds until over 50 % is free, for at most 2 minutes.
# Build first: the lock is for GPU work only, at most about 5 minutes at a time. Put several runs into one hold: between two
# holds there are 30 seconds whenever others may be waiting, so that they get their turn.
#
# The lock shared with other projects is a folder made with mkdir. Its path is not committed: it is the content of the file
# `shared-gpu-lock` in the git folder. Without that file only Dendrite's own lock is used.
set -euo pipefail

# The process and everything it has started, one process ID to a line.
tree() {
    local child
    echo "$1"
    for child in $(pgrep -P "$1" || true); do tree "$child"; done
}
# Stops the command and everything it started: TERM, and KILL for what is still there 5 seconds later. The command leads
# a process group of its own, which keeps what it started findable when the parent has gone. Its tree is signalled too,
# for a child that made a group of its own.
stop_command() {
    local group=$1 pids pid left
    pids=$(tree "$group")
    kill -TERM -- "-$group" $pids 2>/dev/null || true
    for _ in $(seq 50); do
        left=""
        for pid in $pids; do ! kill -0 "$pid" 2>/dev/null || left="$left $pid"; done
        [ -n "$left" ] || kill -0 -- "-$group" 2>/dev/null || return 0
        sleep 0.1
    done
    for pid in $left; do kill -KILL $(tree "$pid") 2>/dev/null || true; done
    kill -KILL -- "-$group" 2>/dev/null || true
}
# One `sysctl` for all three figures, as timings run beside it: sets FREE (percent), PRESSURE (level) and SWAP (MB in use).
look() {
    local out
    out=$(sysctl -n kern.memorystatus_level kern.memorystatus_vm_pressure_level vm.swapusage 2>/dev/null) || return 1
    # The third answer reads: total = 0.00M  used = 0.00M  free = 0.00M
    set -- $out
    [ $# -ge 8 ] || return 1
    FREE=$1
    PRESSURE=$2
    SWAP=${8%M}
    SWAP=${SWAP%%[.,]*}
    case "$FREE/$PRESSURE/$SWAP" in *[!0-9/]* | /* | */ | *//*) return 1 ;; esac
}
# Adds who has the memory to the log, with the figures of the last look.
snapshot() {
    local text size new
    text=$(echo "== $(date '+%Y-%m-%d %H:%M:%S') run $$: $1: free $FREE %, pressure level $PRESSURE, swap in use $SWAP MB ($START_SWAP MB at the start)"
           vm_stat | grep -E 'page size|wired down|compressor|File-backed'
           top -l 1 -o mem -n 15 -stats pid,ppid,mem,cmprs,command | sed -n '/^PID/,$p')
    size=$(stat -f %z "$MEMORY_LOG" 2>/dev/null || echo 0)
    if [ "$size" -gt 900000 ]; then
        new=$(mktemp "$MEMORY_LOG.XXXXXX") && tail -c 500000 "$MEMORY_LOG" >"$new" && mv "$new" "$MEMORY_LOG"
    fi
    printf '%s\n' "$text" >>"$MEMORY_LOG"
}
# Swap has gone on growing after our processes were gone, so a stop is followed for a while.
follow() {
    local end=$((SECONDS + FOLLOW_SECONDS))
    while [ $((SECONDS + 5)) -le "$end" ]; do
        sleep 5
        look || continue
        snapshot "after the stop"
        [ "$FREE" -le 50 ] || break
    done
}
# Takes a snapshot, and with a second argument follows it, without making anyone wait: `top` can be slow when memory is
# short. The process has a group of its own, so it outlives the watcher. It closes the descriptors it inherited, which
# hold the locks, and the caller's output, so that a pipe from this script ends with the run.
record() {
    [ -n "$MEMORY_LOG" ] || return 0
    set +m
    set -m
    ( set +e
      for fd in 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19; do eval "exec $fd>&-"; done
      trap '' HUP
      snapshot "$1"
      [ -z "${2:-}" ] || follow ) </dev/null >/dev/null 2>&1 &
    set +m
}
# Looks every second and tells this script, by USR2, when the command has to be stopped.
watch_memory() {
    local low=0 why note was_low="" had_grown=""
    START_SWAP=$SWAP
    set +e  # A look or a sleep that fails when memory is short must not end the watch.
    # `kill -0`: if the script is killed outright, nobody else ends this loop, and it holds the locks.
    while kill -0 $$ 2>/dev/null; do
        if look; then
            why=""
            if [ "$FREE" -lt "$MIN_FREE" ]; then low=$((low + 1)); else low=0; fi
            [ "$low" -lt 2 ] || why="under $MIN_FREE % free twice in a row"
            [ "$PRESSURE" -lt 4 ] || why="memory pressure is critical"
            [ $((SWAP - START_SWAP)) -le "$SWAP_GROWTH" ] || why="swap grew by more than $SWAP_GROWTH MB"
            if [ -n "$why" ]; then
                echo "gpu.sh: STOPPED FOR MEMORY: $why: free $FREE %, pressure level $PRESSURE, swap in use $SWAP MB ($START_SWAP MB at the start). Stopping the command and its children; its results are incomplete. Who had the memory: memory-shortage.log in the git common folder." >&2
                kill -USR2 $$  # Before the snapshot, which must not delay the stop.
                record "stopped: $why" follow
                return
            fi
            note=""
            if [ -z "$was_low" ] && [ "$FREE" -lt 25 ]; then was_low=1 note="under 25 % free"; fi
            if [ -z "$had_grown" ] && [ $((SWAP - START_SWAP)) -ge 1024 ]; then
                had_grown=1 note="${note:+$note, }swap grew by 1 GB"
            fi
            [ -z "$note" ] || record "$note"
        fi
        sleep 1
    done
}
# Ends the watcher and its sleep, which would hold on to the locks. They are a process group of their own, so one signal
# gets both, and until the watcher is waited for no other process can have its number.
end_watcher() {
    [ -n "$WATCHER" ] || return 0
    kill -KILL -- "-$WATCHER" 2>/dev/null || true
    wait "$WATCHER" 2>/dev/null || true
    WATCHER=""
}
# The last step of this script, reached once every lock is held: runs the command for at most the given seconds.
if [ "${1:-}" = "--run-limited" ]; then
    SECONDS_ALLOWED=$2
    shift 2
    TIMED_OUT=0
    NO_MEMORY=0
    WATCHER=""
    trap 'TIMED_OUT=1' USR1
    trap 'NO_MEMORY=1' USR2
    # The limits can be made stricter through the environment, never looser.
    MIN_FREE=12 SWAP_GROWTH=4096 START_FREE=30 START_WAIT=60
    if [ "${DENDRITE_GPU_MIN_FREE:-0}" -gt "$MIN_FREE" ] 2>/dev/null; then MIN_FREE=$DENDRITE_GPU_MIN_FREE; fi
    if [ "${DENDRITE_GPU_SWAP_MB:-$SWAP_GROWTH}" -lt "$SWAP_GROWTH" ] 2>/dev/null; then SWAP_GROWTH=$DENDRITE_GPU_SWAP_MB; fi
    if [ "${DENDRITE_GPU_START_FREE:-0}" -gt "$START_FREE" ] 2>/dev/null; then START_FREE=$DENDRITE_GPU_START_FREE; fi
    if [ "${DENDRITE_GPU_START_WAIT:-$START_WAIT}" -lt "$START_WAIT" ] 2>/dev/null; then START_WAIT=$DENDRITE_GPU_START_WAIT; fi
    FOLLOW_SECONDS=120
    if [ "${DENDRITE_GPU_FOLLOW_SECONDS:-120}" -lt 120 ] 2>/dev/null; then FOLLOW_SECONDS=$DENDRITE_GPU_FOLLOW_SECONDS; fi
    MEMORY_LOG=$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)/memory-shortage.log || MEMORY_LOG=""
    # Also where swap stood at the start. A guard that cannot read its figures is none, so then nothing starts.
    look || { echo "gpu.sh: cannot read the memory figures from sysctl; not starting" >&2; exit 75; }
    if [ "${DENDRITE_GPU:-}" != small ]; then
        WAIT_UNTIL=$((SECONDS + START_WAIT))
        while [ "$FREE" -lt "$START_FREE" ]; do
            if [ "$SECONDS" -ge "$WAIT_UNTIL" ]; then
                echo "gpu.sh: not starting: only $FREE % of memory is free after waiting $START_WAIT seconds, and $START_FREE % is needed; try again later" >&2
                exit 75
            fi
            sleep 2
            look || { echo "gpu.sh: cannot read the memory figures from sysctl; not starting" >&2; exit 75; }
        done
    fi
    # In a process group of its own it could not read from a terminal: the read would suspend it.
    [ ! -t 0 ] || exec </dev/null
    set -m
    "$@" <&0 &
    CHILD=$!
    set +m
    # An alarm instead of looking every second, so that nothing runs beside a timing.
    # `$!` is set the moment the sleep exists. KILL, because a TERM sent before the new process has become `sleep` is
    # swallowed by the shell's own handler, and the sleep would live on, holding the lock.
    ( set +u
      # Before the sleep exists, `$!` is still the one inherited from above: the command's, which must not be killed here.
      trap '[ "$!" = "$CHILD" ] || kill -KILL $! 2>/dev/null; exit' TERM
      sleep "$SECONDS_ALLOWED" & wait $! && kill -USR1 $$ ) </dev/null >/dev/null 2>&1 &
    ALARM=$!
    trap 'end_watcher; stop_command "$CHILD"; kill "$ALARM" 2>/dev/null; exit 130' INT TERM HUP
    trap end_watcher EXIT
    # After the alarm, whose guard against the inherited `$!` expects the command's.
    set -m
    watch_memory </dev/null >/dev/null &
    WATCHER=$!
    set +m
    STATUS=0
    while :; do
        STATUS=0
        wait "$CHILD" || STATUS=$?
        [ "$TIMED_OUT$NO_MEMORY" = 00 ] && kill -0 "$CHILD" 2>/dev/null || break
    done
    # A watcher that has called for a stop is left to start its record, and ends by itself.
    [ "$NO_MEMORY" = 1 ] || end_watcher
    if [ "$NO_MEMORY" = 1 ]; then
        kill "$ALARM" 2>/dev/null || true
        stop_command "$CHILD"
        [ -z "$WATCHER" ] || wait "$WATCHER" 2>/dev/null || true
        WATCHER=""
        exit 137
    fi
    if [ "$TIMED_OUT" = 1 ]; then
        echo "gpu.sh: STOPPED FOR TIME: the command was still running after $SECONDS_ALLOWED seconds. Stopping it and its children." >&2
        stop_command "$CHILD"
        echo "gpu.sh: STOPPED FOR TIME: its results are incomplete. See --limit." >&2
        exit 124
    fi
    kill "$ALARM" 2>/dev/null || true
    wait "$ALARM" 2>/dev/null || true
    exit "$STATUS"
fi

TIMED=${DENDRITE_GPU_TIMED:-0}
SMALL=${DENDRITE_GPU_SMALL:-0}
LIMIT=${DENDRITE_GPU_LIMIT:-}
usage() { echo "usage: $0 [--small | --timed] [--limit MINUTES (1 to 15)] <command> [arguments...]" >&2; exit 2; }
while :; do
    case "${1:-}" in
        --timed) TIMED=1; shift ;;
        --small) SMALL=1; shift ;;
        --limit) [ $# -ge 2 ] || usage; LIMIT=$2; shift 2 ;;
        *) break ;;
    esac
done
[ $# -gt 0 ] || usage
case "$LIMIT" in ""|[1-9]|1[0-5]) ;; *) usage ;; esac
export DENDRITE_GPU_LIMIT=$LIMIT
if [ -n "$LIMIT" ]; then ALLOWED=$((LIMIT * 60)); elif [ "$SMALL" = 1 ]; then ALLOWED=120; else ALLOWED=360; fi
# For gpu-test.sh, which cannot wait for minutes. It can only shorten the time.
if [ -n "${DENDRITE_GPU_LIMIT_SECONDS:-}" ] && [ "$DENDRITE_GPU_LIMIT_SECONDS" -lt "$ALLOWED" ]; then
    ALLOWED=$DENDRITE_GPU_LIMIT_SECONDS
fi
GIT=$(git rev-parse --path-format=absolute --git-common-dir)
SHARED=""
[ ! -s "$GIT/shared-gpu-lock" ] || SHARED=$(cat "$GIT/shared-gpu-lock")
if [ "$SMALL" = 1 ]; then
    if [ -z "${DENDRITE_GPU_HELD:-}" ]; then
        DENDRITE_GPU_HELD=1 DENDRITE_GPU_SMALL=1 exec /usr/bin/lockf -k "$GIT/dendrite-gpu.small" "$0" "$@"
    fi
    while [ -n "$SHARED" ] && [ -d "$SHARED.quiet" ]; do sleep 2; done
    export DENDRITE_GPU=small
    exec "$0" --run-limited "$ALLOWED" "$@"
fi
if [ -z "${DENDRITE_GPU_HELD:-}" ]; then
    # One Dendrite run at a time; the system drops this lock if we are killed.
    DENDRITE_GPU_HELD=1 DENDRITE_GPU_TIMED=$TIMED exec /usr/bin/lockf -k "$GIT/dendrite-gpu.lock" "$0" "$@"
fi
LAST="$GIT/dendrite-gpu.released"
building() { pgrep -x 'swift-build|swift-frontend' >/dev/null; }
if [ -n "$SHARED" ]; then
    [ -d "$(dirname "$SHARED")" ] || { echo "gpu.sh: the shared lock's folder is gone; tell the main session" >&2; exit 75; }
    # The pause gives others their turn. It is dropped only while nobody waits and the file `no-gpu-pause` in the git folder says so.
    if [ -f "$LAST" ] && { [ ! -e "$GIT/no-gpu-pause" ] || compgen -G "$SHARED.wait-*" >/dev/null; }; then
        GAP=$(( $(date +%s) - $(stat -f %m "$LAST") ))
        [ "$GAP" -ge 30 ] || sleep $((30 - GAP))
    fi
    until mkdir "$SHARED" 2>/dev/null; do sleep 5; done
    # Only after mkdir worked: never remove a lock somebody else made. Nor can others remove ours: `rmdir` refuses a folder
    # with a file in it, also when a script that knows nothing of owners calls it.
    trap 'rm -f "$SHARED/owner-$$"; rmdir "$SHARED" 2>/dev/null; touch "$LAST"' EXIT
    touch "$SHARED/owner-$$"
    trap 'exit 130' INT TERM HUP
fi
[ "$(sysctl -n kern.memorystatus_vm_pressure_level)" -lt 4 ] || { echo "gpu.sh: memory pressure is critical; try again later" >&2; exit 75; }
if [ "$TIMED" = 1 ]; then
    for _ in $(seq 60); do building || break; sleep 2; done
    ! building || echo "gpu.sh: NOISY: a Swift build is still running" >&2
fi
STATUS=0
# Tells the command how it was started: dendrite-proof only measures speed under `timed` or `normal`.
export DENDRITE_GPU=normal
[ "$TIMED" != 1 ] || DENDRITE_GPU=timed
# The second lock keeps our own small tests out meanwhile.
/usr/bin/lockf -k "$GIT/dendrite-gpu.small" "$0" --run-limited "$ALLOWED" "$@" || STATUS=$?
if [ "$TIMED" = 1 ] && building; then echo "gpu.sh: NOISY: a Swift build ran during this timing" >&2; fi
exit $STATUS
