#!/bin/bash
# Tests the time limit and the memory guard of gpu.sh. It runs in a throwaway git repository with a pretend shared lock
# folder and a pretend `sysctl` and `top`, so neither the real locks nor the GPU are touched and no memory has to be filled.
# Run it as: scripts/gpu-test.sh
set -u
GPU="$(cd "$(dirname "$0")" && pwd)/gpu.sh"
dir=$(mktemp -d "${TMPDIR:-/tmp}/gpu-test.XXXXXX") || exit 1
bystander=""
trap '[ -z "$bystander" ] || { kill "$bystander" && wait "$bystander"; } 2>/dev/null; rm -rf "${dir:?}"' EXIT
cd "$dir" && git init -q . || exit 1
echo "$dir/shared.lock" > .git/shared-gpu-lock
touch .git/no-gpu-pause
# The pretend `sysctl` answers from files in mem/ and notes each call. A file mem/next is the free percentage for one
# answer only.
mkdir bin mem
cat > bin/sysctl <<INNER
#!/bin/bash
cd "$dir/mem" || exit 1
echo >> calls
shift
for name in "\$@"; do
    case \$name in
        kern.memorystatus_level) if [ -f next ]; then cat next; rm next; else cat level; fi ;;
        kern.memorystatus_vm_pressure_level) cat pressure ;;
        vm.swapusage) echo "total = 20480.00M  used = \$(cat swap).25M  free = 1.00M  (encrypted)" ;;
    esac
done
INNER
# The pretend `top` notes each call, and takes long while mem/slow is there.
cat > bin/top <<INNER
#!/bin/bash
echo >> "$dir/mem/tops"
[ ! -e "$dir/mem/slow" ] || sleep 8
printf 'Processes: 2 total\n\nPID PPID MEM CMPRS COMMAND\n42 1 9999M 0B pretend-hog\n'
INNER
chmod +x bin/sysctl bin/top
PATH="$dir/bin:$PATH"
export DENDRITE_GPU_FOLLOW_SECONDS=6  # So that no record outlives this script by long.
healthy() { echo 60 > mem/level; echo 1 > mem/pressure; echo 3000 > mem/swap; rm -f mem/next; }
healthy
FAILED=0
check() { if eval "$2"; then echo "ok    $1"; else echo "FAIL  $1"; FAILED=1; fi; }
# Runs gpu.sh and keeps what it printed, its exit status and the seconds it took.
gpu() { local start=$SECONDS; "$GPU" "$@" >out 2>err; status=$?; took=$((SECONDS - start)); }
free() { [ ! -e shared.lock ] && lockf -k -t 0 .git/dendrite-gpu.lock true && lockf -k -t 0 .git/dendrite-gpu.small true; }
alive() { local n=0 pid; for pid in $(cat pids); do ! kill -0 "$pid" 2>/dev/null || n=$((n + 1)); done; echo $n; }

sleep 300 & bystander=$!

gpu sh -c 'echo hello; exit 7'
check "a short command keeps its output and exit status" '[ $status = 7 ] && grep -qx hello out && [ $took -le 3 ]'
echo from-stdin | "$GPU" cat >out 2>err
check "standard input reaches the command" 'grep -qx from-stdin out'

DENDRITE_GPU_LIMIT_SECONDS=2 gpu sleep 60
check "a sleep is stopped for time" '[ $status = 124 ] && grep -q "STOPPED FOR TIME" err && [ $took -le 6 ]'
check "and the locks are released" 'free'

# A script with children and a grandchild, one of which ignores TERM.
cat > tree.sh <<'INNER'
sleep 61 & echo $! >> pids
bash -c 'trap "" TERM; sleep 62 & echo $! >> pids; echo $$ >> pids; wait' & echo $! >> pids
bash -c 'sleep 63 & echo $! >> pids; wait' & echo $! >> pids
[ -z "${TRIGGER:-}" ] || { while [ "$(grep -c . pids)" != 6 ]; do sleep 0.1; done; eval "$TRIGGER"; }
wait
INNER
for option in "" --small; do
    : > pids
    DENDRITE_GPU_LIMIT_SECONDS=2 gpu $option bash tree.sh
    check "${option:-a hold}: a command with children is stopped" '[ $status = 124 ] && grep -q "STOPPED FOR TIME" err && [ $took -le 12 ]'
    check "${option:-a hold}: none of its $(grep -c . pids) processes is left" '[ $(grep -c . pids) = 6 ] && [ $(alive) = 0 ]'
    check "${option:-a hold}: the locks are released" 'free'
done
# A child whose parent has already exited, and one that a TERM handler starts: neither is below the command any more.
cat > orphan.sh <<'INNER'
(sleep 64 & echo $! >> pids)
sleep 65 & echo $! >> pids
wait
INNER
cat > handler.sh <<'INNER'
trap 'sleep 66 & echo $! >> pids; exit' TERM
sleep 67 & echo $! >> pids
wait
INNER
for script in orphan.sh handler.sh; do
    : > pids
    DENDRITE_GPU_LIMIT_SECONDS=2 gpu bash $script
    check "$script: stopped for time" '[ $status = 124 ] && [ $took -le 12 ]'
    check "$script: none of its $(grep -c . pids) processes is left" '[ $(grep -c . pids) = 2 ] && [ $(alive) = 0 ]'
    check "$script: the locks are released" 'free'
    for pid in $(cat pids); do kill "$pid" 2>/dev/null; done  # Only after a failure is anything left.
done
# The command has a group of its own, so stopping gpu.sh's group, as an impatient caller does, must still reach it.
: > pids
set -m
"$GPU" bash orphan.sh >out 2>err &
caller=$!
set +m
for _ in $(seq 100); do [ "$(grep -c . pids)" = 2 ] && break; sleep 0.1; done
kill -TERM -- "-$caller"
wait "$caller" 2>/dev/null
sleep 1
check "stopping gpu.sh stops the command and what it started" '[ $(grep -c . pids) = 2 ] && [ $(alive) = 0 ] && free'
for pid in $(cat pids); do kill "$pid" 2>/dev/null; done

check "a process that is not its child is left alone" 'kill -0 $bystander'

mkdir shared.lock
( sleep 4; rmdir shared.lock ) &
DENDRITE_GPU_LIMIT_SECONDS=3 gpu sleep 1
check "waiting for the lock does not count" '[ $status = 0 ] && [ $took -ge 3 ]'
# A script that removes the lock without having made it must not let a second one in.
"$GPU" bash -c 'rmdir shared.lock 2>/dev/null; [ -d shared.lock ]' >out 2>err
status=$?
check "nobody else can remove the lock while it is held" '[ $status = 0 ] && free'

# The alarm that enforces the limit must not outlive a command that ends at once: it would hold on to the lock.
for _ in $(seq 40); do "$GPU" --limit 14 --small true; done
sleep 1
check "no alarm is left after 40 short commands" '! pgrep -f "^sleep 840$" >/dev/null && free'

gpu --limit 15 --small true
check "--limit 15 is allowed" '[ $status = 0 ]'
for bad in 16 0 abc; do
    gpu --limit $bad true
    check "--limit $bad is refused" '[ $status = 2 ]'
done
DENDRITE_GPU_LIMIT=60 gpu true
check "the limit cannot be raised past 15 through the environment" '[ $status = 2 ]'

# The memory guard: each reason stops the command with everything it started.
for trigger in "echo 11 > mem/level" "echo 4 > mem/pressure" "echo 7100 > mem/swap"; do
    for option in "" --small; do
        healthy
        : > pids
        TRIGGER=$trigger gpu $option bash tree.sh
        name="${option:-a hold}, $trigger"
        check "$name: stopped for memory" '[ $status = 137 ] && [ $(grep -c "^gpu.sh: STOPPED FOR MEMORY:" err) = 1 ] && [ $took -le 15 ]'
        check "$name: none of its $(grep -c . pids) processes is left" '[ $(grep -c . pids) = 6 ] && [ $(alive) = 0 ]'
        check "$name: the locks are released" 'free'
        for pid in $(cat pids); do kill "$pid" 2>/dev/null; done  # Only after a failure is anything left.
    done
done
healthy
gpu sh -c 'echo 5 > mem/level; sleep 8'
check "the line gives the figures" 'grep -q "free 5 %, pressure level 1, swap in use 3000 MB (3000 MB at the start)" err'
healthy
gpu sh -c 'echo 5 > mem/next; sleep 3; [ ! -e mem/next ] && echo 5 > mem/next && sleep 3 && [ ! -e mem/next ]'
check "single dips, each followed by a good look, do not stop it" '[ $status = 0 ] && ! grep -q STOPPED err'
healthy
gpu sh -c 'echo 12 > mem/level; echo 2 > mem/pressure; echo 7096 > mem/swap; sleep 3'
check "12 % free, pressure level 2 and 4 GB more swap do not stop it" '[ $status = 0 ] && ! grep -q STOPPED err'
healthy
DENDRITE_GPU_MIN_FREE=50 gpu sh -c 'echo 49 > mem/level; sleep 8'
check "the floor can be raised through the environment" '[ $status = 137 ]'
healthy
DENDRITE_GPU_SWAP_MB=100 gpu sh -c 'echo 3101 > mem/swap; sleep 8'
check "the swap allowance can be lowered" '[ $status = 137 ]'
healthy
DENDRITE_GPU_MIN_FREE=1 DENDRITE_GPU_SWAP_MB=999999 gpu sh -c 'echo 7100 > mem/swap; sleep 8'
check "but the swap allowance cannot be raised" '[ $status = 137 ]'
healthy
DENDRITE_GPU_MIN_FREE=1 gpu sh -c 'echo 11 > mem/level; sleep 8'
check "nor the floor lowered" '[ $status = 137 ]'

# Before a run that is not small, there has to be room.
healthy
echo 29 > mem/level
rm -f ran
DENDRITE_GPU_START_WAIT=3 DENDRITE_GPU_START_FREE=1 gpu touch ran
check "under 30 % free a hold is refused after waiting" '[ $status = 75 ] && [ ! -e ran ] && [ $took -ge 3 ] && grep -q "not starting" err && free'
gpu --small touch ran
check "a small test starts all the same" '[ $status = 0 ] && [ -e ran ]'
rm -f ran
( sleep 3; echo 30 > mem/level ) &
gpu touch ran
wait $!
check "a hold starts once there is room, at 30 % free" '[ $status = 0 ] && [ -e ran ] && [ $took -ge 2 ]'
healthy
rm -f ran
echo garbage > mem/swap
gpu --small touch ran
check "nothing starts if the figures cannot be read" '[ $status = 75 ] && [ ! -e ran ] && free'

# The watcher must be gone when the run is: no process left with the run's arguments, and nobody asks `sysctl` any more.
quiet() { local before; sleep 0.5; before=$(wc -l < mem/calls); sleep 2.5; [ "$(wc -l < mem/calls)" = "$before" ]; }
gone() { ! pgrep -f "marker-$$" >/dev/null && quiet && free; }
healthy
gpu sh -c 'sleep 2' "marker-$$"
check "a normal end leaves no watcher" '[ $status = 0 ] && gone'
DENDRITE_GPU_LIMIT_SECONDS=2 gpu sh -c 'sleep 60' "marker-$$"
check "the time limit still works, and leaves no watcher" '[ $status = 124 ] && ! grep -q MEMORY err && gone'
for signal in INT TERM HUP KILL; do
    : > pids
    set -m
    "$GPU" sh -c 'echo $$ > pids; exec sleep 30' "marker-$$" >out 2>err &
    caller=$!
    set +m
    for _ in $(seq 100); do [ -s pids ] && break; sleep 0.1; done
    sleep 1
    kill -$signal -- "-$caller"
    wait "$caller" 2>/dev/null
    sleep 1.5
    # After KILL nothing can stop the command, which has a group of its own, or remove the shared lock. The watcher has to
    # notice by itself.
    if [ $signal = KILL ]; then kill $(cat pids) 2>/dev/null; rm -r shared.lock; sleep 0.5; fi
    check "$signal leaves no watcher" '[ $(alive) = 0 ] && gone'
done
# Who has the memory is recorded in the git common folder.
LOG=.git/memory-shortage.log
# No process of an earlier run is left, records included.
settle() { for _ in $(seq 300); do pgrep -f "$GPU --run-limited" >/dev/null || return 0; sleep 0.1; done; }
# Only our own processes count: other runs of gpu.sh may be going on.
recording() { pgrep -f "$GPU --run-limited .*marker-$$" >/dev/null; }
entries() { local n; n=$(grep -c "^== .*$1" $LOG 2>/dev/null); echo "${n:-0}"; }
fresh() { settle; healthy; rm -f $LOG mem/tops mem/slow; }

fresh
gpu sh -c 'sleep 3' "marker-$$"
check "while memory is fine nothing is recorded and top is not run" '[ $status = 0 ] && [ ! -e $LOG ] && [ ! -e mem/tops ]'
fresh
gpu sh -c 'echo 25 > mem/level; echo 4023 > mem/swap; sleep 3'
check "nor at 25 % free and just under 1 GB more swap" '[ $status = 0 ] && [ ! -e $LOG ]'
fresh
gpu sh -c 'echo 24 > mem/level; sleep 3; echo 60 > mem/level; sleep 2; echo 24 > mem/level; sleep 3'
check "the first time under 25 % free is recorded, once" '[ $status = 0 ] && [ $(entries .) = 1 ] && [ $(entries "under 25 % free") = 1 ]'
check "with the figures, the memory lines and the largest processes" 'grep -q "free 24 %, pressure level 1, swap in use 3000 MB (3000 MB at the start)" $LOG && grep -q "wired down" $LOG && grep -q "compressor" $LOG && grep -q "File-backed" $LOG && grep -q "^PID PPID" $LOG && grep -q pretend-hog $LOG && ! grep -q Processes $LOG'
fresh
gpu sh -c 'echo 4024 > mem/swap; sleep 4'
check "1 GB more swap is recorded, once" '[ $status = 0 ] && [ $(entries .) = 1 ] && [ $(entries "swap grew by 1 GB") = 1 ]'

fresh
DENDRITE_GPU_FOLLOW_SECONDS=60 gpu sh -c 'echo 5 > mem/level; sleep 30' "marker-$$"
check "a stop does not wait for the record that follows it" '[ $status = 137 ] && [ $took -le 8 ] && recording'
check "which holds no lock" 'free'
check "the line names the log" 'grep -q "STOPPED FOR MEMORY:.*memory-shortage.log" err'
sleep 6
check "the stop is recorded, and then what follows" '[ $(entries "stopped: under 12 %") = 1 ] && [ $(entries "after the stop") -ge 1 ]'
echo 51 > mem/level
sleep 7
check "the record ends once over 50 % is free" '! recording && grep -q "after the stop: free 51 %" $LOG'

fresh
DENDRITE_GPU_FOLLOW_SECONDS=11 gpu sh -c 'echo 50 > mem/level; echo 4 > mem/pressure; sleep 30' "marker-$$"
sleep 14
check "the record ends by itself when memory stays short" '[ $status = 137 ] && ! recording && [ $(entries "after the stop") = 2 ]'

fresh
start=$SECONDS
DENDRITE_GPU_FOLLOW_SECONDS=1 "$GPU" sh -c 'echo 5 > mem/level; sleep 30' 2>&1 | cat > out
check "a pipe from a stopped run ends with the run, however slow top is" '[ $((SECONDS - start)) -le 7 ]'
fresh
touch mem/slow
: > pids
gpu sh -c 'echo $$ > pids; echo 24 > mem/level; sleep 2; echo 5 > mem/level; exec sleep 30'
check "a slow top delays neither the stop nor the run" '[ $status = 137 ] && [ $took -le 7 ] && [ $(alive) = 0 ] && free'

fresh
: > pids
set -m
"$GPU" sh -c 'echo $$ > pids; echo 24 > mem/level; exec sleep 3' >out 2>err &
caller=$!
set +m
for _ in $(seq 100); do [ -s pids ] && break; sleep 0.1; done
rm -f mem/slow
wait "$caller"
kill -TERM -- "-$caller" 2>/dev/null
check "a record is not part of the run that took it" '[ $(entries .) = 1 ]'

fresh
for _ in $(seq 20000); do echo "an old line of the log, to be dropped in time ......"; done > $LOG
gpu sh -c 'echo 24 > mem/level; sleep 3'
settle
check "the log is kept under 1 MB, newest last" '[ $(stat -f %z $LOG) -lt 1048576 ] && [ $(entries "under 25 %") = 1 ] && tail -1 $LOG | grep -q pretend-hog'
settle
check "no process of this test is left" '! pgrep -f "$GPU --run-limited" >/dev/null'
check "the bystander is still there" 'kill -0 $bystander'

exit $FAILED
