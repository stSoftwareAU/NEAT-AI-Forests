#!/usr/bin/env bash
# Hermetic tests for scripts/report-experiments.sh's per-arm table (Issue #147)
# per-factor table (Issue #177) and per-prior-strength table (Issue #202).
#
# The `report` subcommand is replaced through FORESTS_BIN by a stub that prints
# a prepared report for each journal, so no case needs cargo or a real run.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source-path=SCRIPTDIR
# shellcheck source=test-lib.sh
. "${SCRIPT_DIR}/test-lib.sh"

REPORT="${SCRIPT_DIR}/report-experiments.sh"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

# Stub binary: `report <journal>` prints <journal minus .jsonl>.fixture.json.
STUB="${WORK_DIR}/neat_ai_forests"
cat >"${STUB}" <<'SH'
#!/usr/bin/env bash
[[ "$1" == "report" ]] || exit 9
cat "${2%.jsonl}.fixture.json"
SH
chmod +x "${STUB}"

# One run: name, arms tag, acceptances, cumulative gain, wall ms, full calls,
# accepted strategies (space separated), and optionally the run's quantise
# factor, its source, and the accepted patches' own factors (space separated).
run() {
  local name="$1" arms="$2" acc="$3" gain="$4" wall="$5" calls="$6" strategies="$7"
  local factor="${8:-}" source="${9:-drawn}" patch_factors="${10:-}"
  local accepted="" s i=0 pf quantise=""
  # shellcheck disable=SC2206
  local pfs=(${patch_factors})
  for s in ${strategies}; do
    pf="${pfs[$i]:-}"
    accepted+="${accepted:+,}{\"iteration\":1,\"id\":\"x\",\"strategy\":\"${s}\",\"depth\":1,\"improvement\":0.0,\"affectedFraction\":0.5,\"atWallMs\":1${pf:+,\"quantiseFactor\":${pf}}}"
    i=$((i + 1))
  done
  if [[ -n "${factor}" ]]; then
    quantise=",\"quantise\":{\"factor\":${factor},\"scheme\":\"grid-v1\",\"source\":\"${source}\",\"runSeed\":1,\"corpus\":\"c\"}"
  fi
  : >"${WORK_DIR}/${name}.jsonl"
  cat >"${WORK_DIR}/${name}.fixture.json" <<JSON
{"iterations":3,"acceptances":${acc},"cumulativeImprovement":${gain},
 "improvementPerWallHour":null,"wallMs":${wall},"candidatesFullScored":${calls},
 "accepted":[${accepted}],"stopReason":"timeout","arms":"${arms}"${quantise}}
JSON
}

H=3600000
run a "hidden-features=0:drawn,linear-leaf-conditions=0:set,refine-leaves=8:drawn,refit-every=0:forced" \
  2 0.004 "${H}" 10 "refine-stump histogram-stump"
run b "hidden-features=256:drawn,linear-leaf-conditions=0:set,refine-leaves=0:drawn,refit-every=0:forced" \
  1 0.001 "${H}" 10 "histogram-stump+hidden"
run c "hidden-features=256:drawn,linear-leaf-conditions=16:set,refine-leaves=8:drawn,refit-every=0:forced" \
  1 0.002 "${H}" 20 "refine-tree-depth2"
# A journal from an older build: no arms, so it is left out of the table.
run d "" 5 0.5 "${H}" 10 "histogram-stump"

out="$(FORESTS_BIN="${STUB}" "${REPORT}" "${WORK_DIR}"/{a,b,c,d}.jsonl)"
# The "on" row of an arm in the per-arm table, without its first two columns.
row() { printf '%s\n' "${out}" | awk -v a="$1" -v l="$2" '
  /^per-arm/ { t = 1; next }
  t && $1 == a && $2 == l { $1 = ""; $2 = ""; sub(/^ +/, ""); print; exit }'; }

echo "Test 1: refine-leaves on (a, c) vs off (b)"
assert_eq "refine on" "2 3 3.000e-03 2.000e-04 2/3" "$(row refine-leaves on | tr -s ' ')"
off_after_refine="$(printf '%s\n' "${out}" | awk '/^refine-leaves/ { getline; $1 = ""; sub(/^ +/, ""); print; exit }' | tr -s ' ')"
assert_eq "refine off" "1 1 1.000e-03 1.000e-04 -" "${off_after_refine}"

echo "Test 2: hidden-features on (b, c) counts +hidden wins only"
assert_eq "hidden on" "2 2 1.500e-03 1.000e-04 1/2" "$(row hidden-features on | tr -s ' ')"

echo "Test 3: set and forced arms are not compared"
assert_eq "linear (set) has no drawn runs" "0 0 n/a n/a 0/0" "$(row linear-leaf-conditions on | tr -s ' ')"
assert_eq "refit (forced) has no drawn runs" "0 0 n/a n/a 0/0" "$(row refit-every on | tr -s ' ')"

echo "Test 4: a journal without arms is still summarised, but not tabled"
assert_eq "older journal in the summary" "1" "$(printf '%s\n' "${out}" | grep -c '/d.jsonl')"

echo "Test 5: no arms at all prints no per-arm table"
out_old="$(FORESTS_BIN="${STUB}" "${REPORT}" "${WORK_DIR}/d.jsonl")"
assert_eq "no table" "0" "$(printf '%s\n' "${out_old}" | grep -c '^per-arm' || true)"

echo "Test 6: runs and accepted patches grouped by factor"
run q1 "" 2 0.002 "${H}" 10 "histogram-stump histogram-stump" 0.05 drawn "0.05 0.05"
run q2 "" 1 0.004 "${H}" 20 "histogram-stump" 0.01 drawn "0.01"
# A set factor is not compared, but its patches still count at their factor;
# a replayed patch counts at its origin's factor.
run q3 "" 2 0.5 "${H}" 10 "histogram-stump replay" 0.05 set "0.05 0.01"
out_q="$(FORESTS_BIN="${STUB}" "${REPORT}" "${WORK_DIR}"/{q1,q2,q3,d}.jsonl)"
frow() { printf '%s\n' "${out_q}" | awk -v f="$1" '
  /^per-factor/ { t = 1; next }
  t && $1 == f { $1 = ""; sub(/^ +/, ""); print; exit }'; }
assert_eq "factor 0.05" "1 2 2.000e-03 2.000e-04 3" "$(frow 0.05 | tr -s ' ')"
assert_eq "factor 0.01" "1 1 4.000e-03 2.000e-04 2" "$(frow 0.01 | tr -s ' ')"

echo "Test 7: no factor at all prints no per-factor table"
assert_eq "no factor table" "0" "$(printf '%s\n' "${out}" | grep -c '^per-factor' || true)"

echo "Test 8: runs and accepted patches grouped by leaf prior strength"
# name, K, mode source, acceptances, gain, full calls, contributed, own wins,
# accepted patches' own K (space separated, "-" for an unshrunken patch).
shrunk() {
  local name="$1" k="$2" source="$3" acc="$4" gain="$5" calls="$6" accepted="" p
  for p in $9; do
    [[ "${p}" == "-" ]] && p="null"
    accepted+="${accepted:+,}{\"iteration\":1,\"id\":\"x\",\"strategy\":\"histogram-stump\",\"leafPriorStrength\":${p}}"
  done
  : >"${WORK_DIR}/${name}.jsonl"
  cat >"${WORK_DIR}/${name}.fixture.json" <<JSON
{"iterations":3,"acceptances":${acc},"cumulativeImprovement":${gain},
 "improvementPerWallHour":null,"wallMs":${H},"candidatesFullScored":${calls},
 "accepted":[${accepted}],"stopReason":"timeout",
 "arms":"leaf-shrinkage=${k}:${source},refine-leaves=8:drawn",
 "leafShrinkage":{"priorStrength":${k},"modeSource":"${source}"},
 "leafShrinkageOutcome":{"enabled":true,"contributed":$7,"verifiedWins":$8}}
JSON
}
# The control accepted a replay fitted elsewhere at 100: that is no win of its own.
shrunk s1 0.0 drawn 2 0.002 10 0 0 "- 100.0"
shrunk s2 100.0 drawn 1 0.004 20 7 1 "100.0"
shrunk s3 100.0 drawn 0 0.0 20 5 0 ""
# A strength someone set is not compared, but its patch still counts at its own.
shrunk s4 2.5 set 1 0.5 10 9 1 "2.5"
out_s="$(FORESTS_BIN="${STUB}" "${REPORT}" "${WORK_DIR}"/{s1,s2,s3,s4,d}.jsonl)"
krow() { printf '%s\n' "${out_s}" | awk -v k="$1" '
  /^per-prior-strength/ { t = 1; next }
  t && $1 == k { $1 = ""; sub(/^ +/, ""); print; exit }'; }
assert_eq "control" "1 2 2.000e-03 2.000e-04 0 0 0" "$(krow 0 | tr -s ' ')"
assert_eq "K = 100" "2 1 2.000e-03 1.000e-04 12 1 2" "$(krow 100 | tr -s ' ')"
assert_eq "K = 2.5 (set)" "0 0 n/a n/a 0 0 1" "$(krow 2.5 | tr -s ' ')"
assert_eq "a fractional arm does not break the per-arm table" "1" \
  "$(printf '%s\n' "${out_s}" | grep -c '^per-arm')"

echo "Test 9: no experiment at all prints no per-prior-strength table"
assert_eq "no strength table" "0" "$(printf '%s\n' "${out}" | grep -c '^per-prior-strength' || true)"

report_summary
