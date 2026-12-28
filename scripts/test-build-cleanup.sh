#!/usr/bin/env bash
# Exercise quality.sh's build lifetime without compiling or contacting registries.
#
# COPY CONTRACT (Issue #1001): this file has one home —
# `scripts/test-build-cleanup.sh` on NEAT-AI-core `Develop`. NEAT-AI-Forests and
# NEAT-AI-Lamarck copy it byte-for-byte into their own `scripts/`; behaviour
# changes are made *here* and re-copied outward, never edited downstream. It
# exercises the *sibling's* `quality.sh` and `scripts/report-experiments.sh`
# against `scripts/cargo-build-cleanup.sh`, so it runs in the sibling, not here.
set -euo pipefail
# Isolate fixture ownership from an enclosing managed quality run.
unset CARGO_TARGET_DIR CARGO_BUILD_TARGET_DIR NEAT_CARGO_CLEANUP_ROOT
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/bin" "$WORK/home"
for tool in shellcheck cargo-deny markdownlint-cli2 actionlint; do
  printf '#!/usr/bin/env bash\nexit 0\n' > "$WORK/bin/$tool"
done
cat > "$WORK/bin/cargo" <<'SH'
#!/usr/bin/env bash
set -eu
if [ "$1" = metadata ]; then
  printf '{"target_directory":"%s"}\n' "${CONFIGURED_TARGET:-$PWD/target}"
  exit 0
fi
case "$1" in
  clippy|test|doc|build|run)
    target="${CARGO_TARGET_DIR:-$PWD/target}"
    mkdir -p "$target"
    printf output > "$target/object"
    mkdir -p "$target/release/examples"
    printf '#!/usr/bin/env bash\nexit 0\n' > "$target/release/examples/scorer_call_cost_bench"
    chmod +x "$target/release/examples/scorer_call_cost_bench"
    printf '%s\n' "$target" >> "$TARGET_LOG"
    exit "${FAKE_CARGO_EXIT:-0}"
    ;;
esac
SH
chmod +x "$WORK/bin/"*
entries=(quality.sh)
for entry in scripts/run-benchmark.sh scripts/ts-parity.sh scripts/measure-scorer-call-cost.sh; do
  [ ! -f "$ROOT/$entry" ] || entries+=("$entry")
done
for entry in "${entries[@]}"; do
for outcome in success failure shared; do
  repo="$WORK/$(basename "$entry")-$outcome"
  mkdir -p "$repo/scripts" "$repo/target" "$repo/data"
  cp "$ROOT/quality.sh" "$repo/quality.sh"
  # Stub independent quality gates; only the real Cargo lifecycle runs here.
  for script in "$ROOT"/scripts/*.sh; do
    printf '#!/usr/bin/env bash\nexit 0\n' > "$repo/scripts/$(basename "$script")"
  done
  # A sibling may run Python gates as well (Lamarck's CI gating check).
  for script in "$ROOT"/scripts/*.py; do
    [ ! -f "$script" ] || printf '# Stub.\n' > "$repo/scripts/$(basename "$script")"
  done
  if [ -f "$ROOT/scripts/cargo-build-cleanup.sh" ]; then
    cp "$ROOT/scripts/cargo-build-cleanup.sh" "$repo/scripts/"
  fi
  if [ "$entry" != quality.sh ]; then cp "$ROOT/$entry" "$repo/$entry"; fi
  chmod +x "$repo/scripts/"*
  printf creature > "$repo/creature.json"
  args=()
  if [ "$entry" = scripts/measure-scorer-call-cost.sh ]; then
    args=("$repo/creature.json" "$repo/data" "$WORK/bin/cargo" "$repo/reports")
  fi
  printf preexisting > "$repo/target/keep"
  printf checkpoint > "$repo/data/keep"
  expected=0
  [ "$outcome" != failure ] || expected=27
  shared=""
  [ "$outcome" != shared ] || shared="$repo/shared-target"
  rc=0
  (cd "$repo" && HOME="$WORK/home" PATH="$WORK/bin:$PATH" \
    CARGO_TARGET_DIR="$shared" FAKE_CARGO_EXIT="$expected" TARGET_LOG="$repo/targets" \
    NEAT_AI_TS_ROOT="$repo" bash "$entry" ${args[@]+"${args[@]}"}) > "$repo/log" 2>&1 || rc=$?
  if [ "$rc" -ne "$expected" ]; then cat "$repo/log"; echo "wrong status: $rc"; exit 1; fi
  test -s "$repo/targets"
  while IFS= read -r target; do
    if [ "$outcome" = shared ]; then
      test -f "$target/object"
    elif [ -e "$target/object" ]; then
      echo "FAIL: build output remains after $outcome: $target"; exit 1
    fi
  done < "$repo/targets"
  test "$(cat "$repo/target/keep")" = preexisting
  test "$(cat "$repo/data/keep")" = checkpoint
  echo "PASS: $entry $outcome cleanup and preserved unrelated output"
done
done

# Reports consume a durable installed executable, not disposable build output.
repo="$WORK/report"
mkdir -p "$repo/scripts" "$repo/installed"
cp "$ROOT/scripts/report-experiments.sh" "$repo/scripts/"
cat > "$repo/scripts/runlib.sh" <<'SH'
#!/usr/bin/env bash
printf '%s/installed/report-bin\n' "$PWD"
SH
cat > "$repo/installed/report-bin" <<'SH'
#!/usr/bin/env bash
[ "$1" = report ] && [ -f "$2" ] || exit 18
printf '{"iterations":1,"acceptances":0,"cumulativeImprovement":0,"improvementPerWallHour":0}\n'
SH
chmod +x "$repo/scripts/runlib.sh" "$repo/installed/report-bin"
printf journal > "$repo/input.jsonl"
PATH="$WORK/bin:$PATH" bash "$repo/scripts/report-experiments.sh" "$repo/input.jsonl" > "$repo/log"
test "$(cat "$repo/input.jsonl")" = journal
test -x "$repo/installed/report-bin"
echo "PASS: reports use installed executable and preserve journal"
