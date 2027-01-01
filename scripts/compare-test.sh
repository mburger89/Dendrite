#!/bin/bash
# Tests how speed-compare.sh and guess-compare.sh cut runs into holds, mark what is done and go on after a stop. The
# engines and the lock's script are stand-ins, so nothing loads a model or touches the GPU.
# Run it as: scripts/compare-test.sh
# Its files stay in a new folder under .build/compare-test, and go when .build does.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/.build/compare-test"
dir=$(mktemp -d "$ROOT/.build/compare-test/XXXXXX") || exit 1
mkdir "$dir/models" "$dir/bin" "$dir/flags"
for name in coder7b-q4 llama8b-q4; do
    echo "$name weights" >"$dir/$name.gguf"
    echo "$dir/$name.gguf" >"$dir/models/$name"
done
# The library that llama.cpp's program loads at run time.
mkdir -p "$dir/bin/llama.framework/Versions/A"
echo one >"$dir/bin/llama.framework/Versions/A/llama"
# Both engines: they note each call, and a flag can make one fail or say that it was noisy.
cat >"$dir/bin/engine" <<INNER
#!/bin/bash
me=\$(basename "\$0")
# The short name that the file says, which the scripts ask before the first hold.
if [ "\$1" = name ]; then
    echo "\$3" >>"$dir/flags/names"
    if [ -f "$dir/flags/wrongname" ]; then echo llama8b-q4; else basename "\$3" .gguf; fi
    exit
fi
echo "\$me \$*" >>"$dir/flags/calls"
case \$1 in
    weight-bytes) echo 100; exit ;;
    *-summary) echo "summary of \$*"; exit ;;
    guess-texts) while [ \$# -gt 1 ]; do [ "\$1" != --out ] || echo "{}" >"\$2"; shift; done; set -- guess-texts ;;
esac
if [ -f "$dir/flags/fail" ] && echo "\$me \$*" | grep -qF -f "$dir/flags/fail"; then exit 3; fi
noisy=false
if [ -f "$dir/flags/noisy" ] && echo "\$me \$*" | grep -qF -f "$dir/flags/noisy"; then noisy=true; fi
echo "{\"engine\":\"\$me\",\"noisy\":\$noisy}"
INNER
cp "$dir/bin/engine" "$dir/bin/ours"
cp "$dir/bin/engine" "$dir/bin/llama"
cat >"$dir/bin/hold" <<INNER
#!/bin/bash
echo >>"$dir/flags/holds"
# Refused for memory, as many times as the flag busy says.
busy=\$(cat "$dir/flags/busy" 2>/dev/null || echo 0)
if [ "\$busy" -gt 0 ]; then
    echo \$((busy - 1)) >"$dir/flags/busy"
    echo "gpu.sh: not starting: only 11 % of memory is free"
    exit 75
fi
[ ! -f "$dir/flags/rebuild" ] || echo "# built while the hold was waited for" >>"$dir/bin/llama"
"\$@"
status=\$?
if [ -f "$dir/flags/memory" ]; then
    echo "gpu.sh: STOPPED FOR MEMORY: a stand-in's stop"
    exit 137
fi
[ ! -f "$dir/flags/building" ] || echo "gpu.sh: NOISY: a Swift build ran during this timing"
exit \$status
INNER
chmod +x "$dir"/bin/*

export DENDRITE_MODELS=$dir/models COMPARE_OURS=$dir/bin/ours COMPARE_LLAMA=$dir/bin/llama COMPARE_ROOM=true
export COMPARE_HOLD=$dir/bin/hold
failed=0
check() {  # what, expected, found
    if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: expected '$2', found '$3'"; failed=1; fi
}
count() { grep -c "$1" "$2" 2>/dev/null; true; }
reset_flags() { : >"$dir/flags/calls"; : >"$dir/flags/holds"; }
speed() { "$ROOT/scripts/speed-compare.sh" --files coder7b-q4,llama8b-q4 "$@"; }

# Two files, writing and one reading: two units a file and turn.
reset_flags
out=$(speed --dry-run "$dir/a" write read-2000 2>&1)
check "a dry run names the holds" "speed-compare: 4 holds, 16 units" "$(echo "$out" | tail -1 | cut -d, -f1,2)"
check "a dry run calls nothing" "0" "$(wc -l <"$dir/flags/calls" | tr -d ' ')"
check "turns never share a hold" "0" "$(echo "$out" | grep -c 't1(.*t2(')"

speed "$dir/a" write read-2000 >"$dir/a.log" 2>&1
check "a whole run ends well" "0" "$?"
check "every unit is marked" "16" "$(count ' ok ' "$dir/a/marks")"
check "four headers for writing" "4" "$(count '^## part write hold ' "$dir/a/coder7b-q4.speed.raw")"
check "the raw file names its model" "1" "$(count '^## model coder7b-q4 ' "$dir/a/coder7b-q4.speed.raw")"
check "and the weights of a step" "1" "$(count '^## weights 100' "$dir/a/coder7b-q4.speed.raw")"
check "both engines in each unit" "8" "$(count '"engine":"llama"' "$dir/a/llama8b-q4.speed.raw")"
reset_flags
speed "$dir/a" write read-2000 >"$dir/a.log" 2>&1
check "run again, it has nothing to do" "0" "$(wc -l <"$dir/flags/holds" | tr -d ' ')"

# A run fails in the second turn: the series ends there, and goes on from there.
reset_flags
echo "llama speed --model $dir/llama8b-q4.gguf --part write --turn 3" >"$dir/flags/fail"
speed "$dir/b" write >"$dir/b.log" 2>&1
check "a failing run ends with its status" "3" "$?"
check "what was done before is marked" "3" "$(count ' ok ' "$dir/b/marks")"
echo "nothing matches this" >"$dir/flags/fail"
speed "$dir/b" write >"$dir/b.log" 2>&1
check "the same command goes on" "0" "$?"
check "until all are marked" "8" "$(count ' ok ' "$dir/b/marks")"
check "no unit twice" "8" "$(awk '{ print $1 }' "$dir/b/marks" | sort -u | wc -l | tr -d ' ')"

# A record that says noisy: its unit runs once more, and only once.
echo "ours speed --model $dir/coder7b-q4.gguf --part write --turn 1 " >"$dir/flags/noisy"
speed "$dir/c" write >"$dir/c.log" 2>&1
check "a noisy unit is run again" "2" "$(count '^speed.coder7b-q4.write.t1 noisy ' "$dir/c/marks")"
check "the others once" "1" "$(count '^speed.llama8b-q4.write.t1 ok ' "$dir/c/marks")"
echo "nothing matches this" >"$dir/flags/noisy"

# A Swift build beside a hold marks all of its units.
: >"$dir/flags/building"
speed "$dir/d" write >"$dir/d.log" 2>&1
check "a build beside a hold repeats its units" "16" "$(count ' noisy ' "$dir/d/marks")"
check "and its line is in the raw file" "8" "$(count 'gpu.sh: NOISY' "$dir/d/coder7b-q4.speed.raw")"
mv "$dir/flags/building" "$dir/flags/built"

# A small budget: one unit a hold.
reset_flags
COMPARE_BUDGET=-1 speed "$dir/e" write >"$dir/e.log" 2>&1
check "a unit that does not fit waits for the next hold" "8" "$(wc -l <"$dir/flags/holds" | tr -d ' ')"

# The copying comparison: its own parts.
copying() { "$ROOT/scripts/guess-compare.sh" --files coder7b-q4,llama8b-q4 "$@"; }
mkdir -p "$dir/replies/reference-coder7b-q4" "$dir/replies/reference-llama8b-q4"
echo x >"$dir/replies/reference-coder7b-q4/copy-replies.json"
echo x >"$dir/replies/reference-llama8b-q4/copy-replies.json"
export COPY_REPLIES=$dir/replies
out=$(TUNE_SETTINGS=planned:0:16,planned:16:64 copying --dry-run "$dir/f" tune 2>&1)
check "a process a setting and file" "4 units" "$(echo "$out" | tail -1 | grep -o '[0-9]* units')"
TUNE_SETTINGS=planned:0:16,planned:16:64 copying "$dir/f" tune >"$dir/f.log" 2>&1
check "tuning runs" "0" "$?"
check "a raw file a setting and model" "4" "$(ls "$dir/f/tune" | wc -l | tr -d ' ')"
copying "$dir/g" copy >"$dir/g.log" 2>&1
check "copy needs llama.cpp's method" "1" "$(count 'LLAMA_BEST names no method' "$dir/g.log")"
reset_flags
LLAMA_BEST="coder7b-q4=mod:24:24:8 llama8b-q4=simple:12:24" copying "$dir/g" copy >"$dir/g.log" 2>&1
check "the eight replies run" "0" "$?"
check "each file with its own method" "8" "$(grep -c 'llama guess-speed.*coder7b.*--copy mod:24:24:8' "$dir/flags/calls")"
reset_flags
ONOFF_TURNS="1 2" copying "$dir/h" texts onoff >"$dir/h.log" 2>&1
check "on and off run" "0" "$?"
check "off and on in files of their own" "4 4" \
    "$(count '"engine"' "$dir/h/coder7b-q4.off.raw") $(count '"engine"' "$dir/h/coder7b-q4.on.raw")"
check "the replies are written first" "guess-texts" "$(grep -m1 guess- "$dir/flags/calls" | awk '{ print $2 }')"

# A folder goes on only with the same programs and settings.
export LLAMA_BEST="coder7b-q4=mod:24:24:8 llama8b-q4=simple:12:24"
reset_flags
COPY_SETTING=planned:16:16 copying "$dir/g" copy >"$dir/i.log" 2>&1
check "another copy setting is refused" "2 1" "$? $(count 'other settings' "$dir/i.log")"
LLAMA_BEST="coder7b-q4=simple:8:16 llama8b-q4=simple:12:24" copying "$dir/g" copy >"$dir/i.log" 2>&1
check "so is another method of llama.cpp" "2 1" "$? $(count 'simple:8:16' "$dir/i.log" | awk '{ print ($1 > 0) }')"
SPEED_REST=9 speed "$dir/a" write read-2000 >"$dir/i.log" 2>&1
check "and another rest" "2 1" "$? $(count 'SPEED_REST' "$dir/i.log" | awk '{ print ($1 > 0) }')"
check "a refusal runs nothing" "0" "$(wc -l <"$dir/flags/holds" | tr -d ' ')"
copying "$dir/g" copy >"$dir/i.log" 2>&1
check "the same settings go on" "0" "$?"
echo "# built again" >>"$dir/bin/ours"
speed "$dir/a" write read-2000 >"$dir/i.log" 2>&1
check "a rebuilt program is refused" "2 1" "$? $(count 'ours' "$dir/i.log" | awk '{ print ($1 > 0) }')"

# A unit that stays noisy is named at the end, and can be asked for again.
echo "ours speed --model $dir/coder7b-q4.gguf --part write --turn 1 " >"$dir/flags/noisy"
speed "$dir/j" write >"$dir/j.log" 2>&1
check "a unit that stays noisy is named" "1" "$(count 'stayed noisy: speed.coder7b-q4.write.t1' "$dir/j.log")"
echo "nothing matches this" >"$dir/flags/noisy"
reset_flags
COMPARE_REPEAT=speed.coder7b-q4.write.t1 speed "$dir/j" write >"$dir/j.log" 2>&1
check "and runs again when asked" "1 1" \
    "$(wc -l <"$dir/flags/holds" | tr -d ' ') $(count '^speed.coder7b-q4.write.t1 ok ' "$dir/j/marks")"

# Two runs into one folder.
mkdir "$dir/a/.lock"
speed "$dir/a" write >"$dir/k.log" 2>&1
check "a second run into a folder is refused, naming the lock" "2 1" "$? $(count '/a/.lock' "$dir/k.log")"
rmdir "$dir/a/.lock"
check "a run takes its lock away" "0" "$([ -e "$dir/j/.lock" ]; echo $((1 - $?)))"

# The check of snapshots is a process of its own.
reset_flags
speed "$dir/l" write check read-512 pause >"$dir/l.log" 2>&1
check "check runs alone" "0" "$(grep -c -E -e '--part ([a-z0-9-]+,)+check|--part check,' "$dir/flags/calls")"
check "beside the other parts" "1" "$(grep -c 'llama speed.*coder7b.*--part write,read-512,pause --turn 2 ' "$dir/flags/calls")"

# Long writing: each engine's in one process, and the session, ours only, in a process of its own in the same hold, which
# comes before ours' writing in two of the four turns and after it in the other two.
reset_flags
speed "$dir/long" write write-2000 write-6000 session-6000 >"$dir/long.log" 2>&1
check "long writing runs" "0" "$?"
one=$(grep -E 'coder7b' "$dir/flags/calls" | grep "speed --model" | awk '{ sub(/.*--part /, ""); print $1 "@" $3 }' | tr '\n' ' ')
check "the session is a process of its own, first in two turns" "\
write,write-2000,write-6000@1 session-6000@1 write,write-2000,write-6000@2 \
write,write-2000,write-6000@3 session-6000@4 write,write-2000,write-6000@4 \
write,write-2000,write-6000@5 write,write-2000,write-6000@6 session-6000@6 \
session-6000@7 write,write-2000,write-6000@7 write,write-2000,write-6000@8 " "$one"
check "llama.cpp has no session" "0" "$(grep -c 'llama speed.*session' "$dir/flags/calls")"
check "all in one header of the hold" "4" \
    "$(count '^## part write+write-2000+write-6000+session-6000 hold ' "$dir/long/coder7b-q4.speed.raw")"
reset_flags
speed "$dir/alone" session-6000 >"$dir/alone.log" 2>&1
check "the session runs alone too" "0 4" "$? $(grep -c 'ours speed.*coder7b.*--part session-6000 ' "$dir/flags/calls")"

# Row widths again, in further turns and one tensor alone.
out=$(ROWS_TURNS="2 3" ROWS_ONLY=coder7b-q4:blk.0.ffn_down.weight speed --dry-run "$dir/m" rows 2>&1)
check "a split is repeated in two further holds" "speed-compare: 2 holds, 2 units" \
    "$(echo "$out" | tail -1 | cut -d, -f1,2)"

# Quick runs.
out=$(speed --quick --dry-run "$dir/n" write 2>&1)
check "speed-compare takes --quick" "speed-compare: 1 holds, 2 units" "$(echo "$out" | tail -1 | cut -d, -f1,2)"
unset LLAMA_BEST
copying --quick "$dir/o" copy >"$dir/o.log" 2>&1
check "a quick copy run needs no chosen method" "0" "$?"

# The replies that copying follows.
export LLAMA_BEST="coder7b-q4=mod:24:24:8 llama8b-q4=simple:12:24"
copying "$dir/q" copy >"$dir/q.log" 2>&1
echo changed >"$dir/replies/reference-coder7b-q4/copy-replies.json"
copying "$dir/q" copy >"$dir/q.log" 2>&1
check "other replies to follow are refused" "2 1" "$? $(count 'replies.coder7b-q4' "$dir/q.log" | awk '{ print ($1 > 0) }')"

# A name to run again that is no unit of the call.
TUNE_SETTINGS=planned:0:16 copying "$dir/w" tune >"$dir/r.log" 2>&1
reset_flags
TUNE_SETTINGS=planned:0:16 COMPARE_REPEAT=tune.coder7b-q4.planned:0:16:1.t1 copying "$dir/w" tune >"$dir/r.log" 2>&1
check "an unknown name to run again is an error" "2 1" \
    "$? $(count 'TUNE_SETTINGS' "$dir/r.log" | awk '{ print ($1 > 0) }')"
check "and nothing runs" "0" "$(wc -l <"$dir/flags/holds" | tr -d ' ')"

# Marks without settings are of an unknown build.
mkdir -p "$dir/s"
cp "$dir/j/marks" "$dir/s/marks"
speed "$dir/s" write >"$dir/s.log" 2>&1
check "marks without settings are refused" "2 1" "$? $(count 'no settings' "$dir/s.log")"

# llama.cpp's library counts as part of its program, and a change while a hold is waited for is seen inside it.
speed "$dir/t" write >"$dir/t.log" 2>&1
echo two >"$dir/bin/llama.framework/Versions/A/llama"
speed "$dir/t" write >"$dir/t.log" 2>&1
check "another llama library is refused" "2 1" \
    "$? $(count 'program.llama.framework' "$dir/t.log" | awk '{ print ($1 > 0) }')"
: >"$dir/flags/rebuild"
reset_flags
speed "$dir/u" write >"$dir/u.log" 2>&1
check "a build between the start and a hold stops the series" "2 0" \
    "$? $(grep -c ' speed --model' "$dir/flags/calls")"
mv "$dir/flags/rebuild" "$dir/flags/rebuilt"

# Loading again, in further holds.
out=$(ROWS_TURNS="2 3" speed --dry-run "$dir/v" load 2>&1)
check "load is repeated in further holds" "speed-compare: 2 holds, 2 units" \
    "$(echo "$out" | tail -1 | cut -d, -f1,2)"

# The order a rows run tries its splits in can be given, and is part of what a folder's figures are of.
reset_flags
ROWS_ORDER=3,8,6,2,3,3,2,6,8 speed "$dir/r1" rows >"$dir/r1.log" 2>&1
check "the splits are tried in the given order" "8" "$(grep -c -e '--simdgroups 3,8,6,2,3,3,2,6,8' "$dir/flags/calls")"
speed "$dir/r1" rows >"$dir/r1.log" 2>&1
check "another order is refused" "2" "$?"

# The files of a call are those of its holds too: another model's changed replies are none of its business.
copying "$dir/x" copy >"$dir/x.log" 2>&1
echo changed again >"$dir/replies/reference-coder7b-q4/copy-replies.json"
COMPARE_REPEAT=copy.llama8b-q4.p0.t1 "$ROOT/scripts/guess-compare.sh" --files llama8b-q4 "$dir/x" copy >"$dir/x.log" 2>&1
check "a hold looks at the chosen files only" "0" "$?"

# A hold refused for memory is tried again after a wait, six times in a row at most.
export COMPARE_WAIT=0
reset_flags
echo 2 >"$dir/flags/busy"
speed "$dir/y" write >"$dir/y.log" 2>&1
check "a refused hold is tried again" "0 8" "$? $(count ' ok ' "$dir/y/marks")"
check "after each refusal" "6" "$(wc -l <"$dir/flags/holds" | tr -d ' ')"
reset_flags
echo 99 >"$dir/flags/busy"
speed "$dir/z" write >"$dir/z.log" 2>&1
check "six refusals in a row end the series" "75 6 1" \
    "$? $(wc -l <"$dir/flags/holds" | tr -d ' ') $(count 'gave up after 6 tries' "$dir/z.log")"
echo 0 >"$dir/flags/busy"

# What else the machine was doing, at the start and the end of every hold.
speed "$dir/ld" write >"$dir/ld.log" 2>&1
line=' load [0-9.]*; top: .*%'
check "each hold notes the load as it starts and ends" "4 4" \
    "$(grep -c " start speed\..*$line" "$dir/ld/load.log" 2>/dev/null) $(grep -c " end speed\..*$line" "$dir/ld/load.log" 2>/dev/null)"

# The tuning settings and llama.cpp's methods, without any named.
out=$(copying --dry-run "$dir/gr" tune 2>&1)
check "ours tries six settings" "12 units" "$(echo "$out" | tail -1 | grep -o '[0-9]* units')"
check "the rule without the look near the last copy" "2" "$(echo "$out" | grep -o 'planned:0:64.t1' | wc -l | tr -d ' ')"
check "and both fixed ones" "4" "$(echo "$out" | grep -o 'fixed:[23]:15.t1' | wc -l | tr -d ' ')"
out=$(copying --dry-run "$dir/gr" tune-llama 2>&1)
check "llama.cpp tries eighteen methods" "36 units" "$(echo "$out" | tail -1 | grep -o '[0-9]* units')"
check "short matches with 7 guesses among them" "2" "$(echo "$out" | grep -o 'map-k:2:7.t1' | wc -l | tr -d ' ')"

# Step 1's one width whose order was not recorded.
out=$(ROWS_ONLY=4b-q4:blk.0.ffn_up.weight "$ROOT/scripts/speed-compare.sh" --files 4b-q4 --dry-run "$dir/fb" rows 2>&1)
check "the 4B's tensor of Q4_K at 2560 can be timed" "speed-compare: 1 holds, 1 units" \
    "$(echo "$out" | tail -1 | cut -d, -f1,2)"

# A quick run writes the replies of prompts 0 and 7 only, so those are what on and off follow.
reset_flags
copying --quick "$dir/qo" texts onoff >"$dir/qo.log" 2>&1
check "a quick on and off runs" "0" "$?"
check "a quick on and off follows only the replies a quick run writes" "4 0,4 7" \
    "$(grep -o 'ours guess-speed.*--prompts [0-9,]*' "$dir/flags/calls" | awk '{ print $NF }' | sort | uniq -c |
        awk '{ print $1 " " $2 }' | paste -sd, -)"

# Ours takes a match and the most guesses as MATCH,GUESSES; a comma parts the settings, so tune is given fixed:M:G.
reset_flags
TUNE_SETTINGS=fixed:2:15,planned:16:16 copying "$dir/fx" tune >"$dir/fx.log" 2>&1
check "a fixed setting tunes" "0" "$?"
check "ours is given it as it takes it" "2 2" \
    "$(grep -c 'ours guess-speed.*--copy 2,15 ' "$dir/flags/calls") $(grep -c 'ours guess-speed.*--copy planned:16:16 ' "$dir/flags/calls")"
check "and the unit keeps its name" "2" "$(count ' ok ' <(grep '\.fixed:2:15\.t1 ' "$dir/fx/marks"))"

# The short name in DENDRITE_MODELS has to be the one the file says.
: >"$dir/flags/names"
speed "$dir/na" write >"$dir/na.log" 2>&1
check "each file's name is asked once" "0 2" "$? $(wc -l <"$dir/flags/names" | tr -d ' ')"
: >"$dir/flags/wrongname"
reset_flags
speed "$dir/nb" write >"$dir/nb.log" 2>&1
check "a short name of another model stops the series" "2 0" "$? $(wc -l <"$dir/flags/holds" | tr -d ' ')"
check "and says which" "1" "$(count "'coder7b-q4' .*llama8b-q4" "$dir/nb.log")"
mv "$dir/flags/wrongname" "$dir/flags/named"

# A hold that was stopped for memory: what it finished was timed when memory was getting short.
: >"$dir/flags/memory"
speed "$dir/me" write >"$dir/me.log" 2>&1
check "a stop for memory ends the series" "137" "$?"
check "and marks the hold's units noisy" "2 0" "$(count ' noisy ' "$dir/me/marks") $(count ' ok ' "$dir/me/marks")"
check "with a line in the raw file" "1" "$(count 'gpu.sh: NOISY' "$dir/me/coder7b-q4.speed.raw")"
mv "$dir/flags/memory" "$dir/flags/remembered"

# Relative paths, though the holds are run from the script's own checkout.
(cd "$dir" && DENDRITE_MODELS=models COMPARE_OURS=bin/ours COMPARE_LLAMA=bin/llama COMPARE_HOLD=bin/hold \
    speed rel write) >"$dir/rel.log" 2>&1
check "relative paths of the engines, the models and the hold are taken" "0" "$?"
(cd "$dir" && COPY_REPLIES=replies copying relc copy) >"$dir/relc.log" 2>&1
check "and of the replies" "0" "$?"

# A mistyped part falls into the other form, whose usage has to name both.
out=$(copying "$dir/mm" tunes 2>&1)
check "the usage names both forms and --quick" "2 1 2" \
    "$? $(echo "$out" | grep -c 'tune-llama') $(echo "$out" | grep -c -- '--quick')"

# The runner-up of llama.cpp's methods gets one turn of the eight replies, not all four.
out=$(COPY_PAIRS=1 LLAMA_BEST="coder7b-q4=simple:3:7 llama8b-q4=simple:3:7" copying --dry-run "$dir/cp" copy 2>&1)
check "one pair of copy can be asked for" "4 units" "$(echo "$out" | tail -1 | grep -o '[0-9]* units')"

[ "$failed" = 0 ] && echo "all passed" || echo "FAILED; the files are in $dir"
exit "$failed"
