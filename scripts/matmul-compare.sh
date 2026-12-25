#!/bin/bash
# Times matrices with llama.cpp and with Dendrite in turns, so that both meet the same state of the machine, and prints
# the two medians side by side. Build both tools first, then run the whole thing in one hold of the GPU:
#
#   DENDRITE_MODEL=<model> scripts/gpu.sh --timed scripts/matmul-compare.sh blk.0.ffn_up.weight,output.weight 1,5,512
#
# Arguments: matrices (comma-separated), rows (comma-separated, default 1,5,512), turns (at least 3, the default).
# CHECK and PROOF name the two tools when they are not this checkout's release builds; PROOF_ARGS is added to
# `dendrite-proof matmul` (for example "--path row"). A line is marked NOISY when one run's own spread, or the spread
# between one engine's turns, is over 5 %.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
CHECK=${CHECK:-$root/Tools/Check/.build/release/dendrite-check}
PROOF=${PROOF:-$root/.build/release/dendrite-proof}
tensors=${1:?matrices, comma-separated}
rows=${2:-1,5,512}
turns=${3:-3}
[ "$turns" -ge 3 ] || { echo "at least 3 turns" >&2; exit 2; }
: "${DENDRITE_MODEL:?the model file}"
for tool in "$CHECK" "$PROOF"; do [ -x "$tool" ] || { echo "not built: $tool" >&2; exit 2; }; done

lines=$(mktemp)
trap 'rm -f "$lines"' EXIT
# Writes "engine matrix rows JSON" for one run.
note() { local json; json=$(grep '^{' <<<"$4" | tail -1) || { echo "$4" >&2; exit 1; }; echo "$1 $2 $3 $json" >>"$lines"; }

for tensor in ${tensors//,/ }; do
  for n in ${rows//,/ }; do
    for _ in $(seq "$turns"); do
      note llama "$tensor" "$n" "$("$CHECK" time --model "$DENDRITE_MODEL" --piece "matmul:$tensor" --rows "$n")"
      # shellcheck disable=SC2086
      note dendrite "$tensor" "$n" "$("$PROOF" matmul --tensor "$tensor" --rows "$n" ${PROOF_ARGS:-})"
    done
  done
done

python3 -I - "$lines" <<'PY'
import json, statistics, sys

cells = {}
for line in open(sys.argv[1]):
    engine, tensor, rows, text = line.split(" ", 3)
    cells.setdefault((tensor, int(rows)), {}).setdefault(engine, []).append(json.loads(text))

print(f"{'matrix':34} {'rows':>4} {'llama.cpp ms':>12} {'Dendrite ms':>11} {'ratio':>6}  turns spread")
for (tensor, rows), engines in cells.items():
    medians, spreads, noisy = {}, [], False
    for engine, runs in engines.items():
        times = [run["medianMs"] for run in runs]
        medians[engine] = statistics.median(times)
        spreads.append((max(times) - min(times)) / medians[engine])
        noisy |= spreads[-1] > 0.05 or any(run.get("spread", 0) > 0.05 for run in runs)
    llama, dendrite = medians["llama"], medians["dendrite"]
    print(f"{tensor:34} {rows:4d} {llama:12.4f} {dendrite:11.4f} {dendrite / llama:6.2f}"
          f"  {spreads[0]:.1%} / {spreads[1]:.1%}{'  NOISY' if noisy else ''}")
PY
