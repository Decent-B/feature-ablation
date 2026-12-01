#!/usr/bin/env bash
# run_v3_extend.sh: the post-freeze v3 extension in one command (documents/pilot-v3-extension.md).
# MLP neurons as a fourth basis, D8 (units from any depth), and D3 with answerability and toxicity (no entry check).
#
#   export HF_TOKEN=hf_...            once per shell: google/gemma-2-2b is gated
#   bash run_v3_extend.sh             start; it continues in the background, so you can close the terminal
#   bash run_v3_extend.sh --smoke-only   only step 1 (checks that everything works; no results)
#   bash run_v3_extend.sh --status    where it is, and the summary once it has finished or stopped
#   bash run_v3_extend.sh --stop      stop it (finished work is kept)
#   bash run_v3_extend.sh --foreground   like the default, but stays attached to this terminal
#
# Steps (GB10):
#   1. smoke extension on the latest finished v3 smoke run (real models, tiny data; ~10 min): every new code path,
#      the machinery checks (MLP edits, gradients, several layers in one pass) and the analysis
#   2. full extension on the latest finished v3 confirmatory run (~1 h): only the new cells
# Each step builds on its base run without editing it (runs/v3/extend/<id>/). Override the bases with
# BASE_SMOKE=<dir> / BASE_CONFIRM=<dir>. It stops at the first error and says why; running it again continues
# from where it stopped. RUN_V3_DEV_TINY=1: plumbing test with tiny random models on CPU (step 1 only).
#
# Log: runs/v3/extend/pipeline/run_v3_extend.log    Summary: runs/v3/extend/pipeline/SUMMARY.txt

set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")" || exit 1

STATE=runs/v3/extend/pipeline
LOG=$STATE/run_v3_extend.log
LOCK=$STATE/lock
SUMMARY=$STATE/SUMMARY.txt
mkdir -p "$STATE"

TINY=()
[[ "${RUN_V3_DEV_TINY:-0}" == 1 ]] && TINY=(--dev-tiny)

ts() { date '+%F %T'; }
say() { echo "[$(ts)] $*"; }
mark() { echo "$(ts) ${2:-}" > "$STATE/$1"; }
has() { [[ -f "$STATE/$1" ]]; }
is_running() { ! flock -n "$LOCK" true 2>/dev/null; }
stop_requested() { [[ -f "$STATE/stop.request" ]]; }
AGAIN="After fixing the cause, run 'bash run_v3_extend.sh' again: it continues from this step."

latest_base() {   # latest finished run of a phase (dev-tiny runs only in the plumbing test)
  local phase=$1 d best=""
  for d in runs/v3/"$phase"/*/; do
    d=${d%/}
    [[ -f "$d/ablate/DONE" && -f "$d/analyze/DONE" ]] || continue
    if [[ ${#TINY[@]} -gt 0 ]]; then [[ "$d" == *-devtiny ]] || continue; else [[ "$d" == *-devtiny ]] && continue; fi
    best=$d
  done
  echo "$best"
}

ext_dir() { [[ -f "runs/v3/extend/.last_$(basename "$1")" ]] && tr -d '\n' < "runs/v3/extend/.last_$(basename "$1")"; }

preflight() {
  local bad=0
  if [[ ${#TINY[@]} -eq 0 && -z "${HF_TOKEN:-}" ]]; then
    echo "STOP: HF_TOKEN is not set. google/gemma-2-2b is gated: export HF_TOKEN=hf_...   (never stored by this script)"
    bad=1
  fi
  if [[ ${#TINY[@]} -eq 0 ]] && ! nvidia-smi -L >/dev/null 2>&1; then
    echo "STOP: no NVIDIA GPU visible (nvidia-smi failed)."; bad=1
  fi
  return $bad
}

summary() {
  local note=${1:-} b e
  {
    echo "v3 extension summary ($(ts))"
    [[ -n "$note" ]] && echo "STATUS: $note"
    for step in smoke confirm; do
      b=$(cat "$STATE/$step.base" 2>/dev/null || true)
      e=""; [[ -n "$b" ]] && e=$(ext_dir "$b")
      if [[ -n "$e" && -f "$e/report_v3_extend.md" ]]; then
        echo "  $step extension: $e/report_v3_extend.md"
        grep -m1 '^Label if' "$e/report_v3_extend.md" | sed 's/\*//g; s/^/    /'
      elif [[ -n "$e" ]]; then
        echo "  $step extension: unfinished ($e/log.txt)"
      else
        echo "  $step extension: not started"
      fi
    done
  } | tee "$SUMMARY"
}

halt() { say "STOPPED: $1"; summary "stopped: $1"; return 1; }

run_step() {   # run_step <step> <label> <base dir>
  local step=$1 label=$2 base=$3 args rc
  args=(--v3 --extend --base "$base" "${TINY[@]}")
  if has "$step.started"; then args+=(--resume); fi
  mark "$step.started"
  echo "$base" > "$STATE/$step.base"
  say "$label (base: $base)"
  bash run_pilot.sh "${args[@]}"; rc=$?
  if stop_requested; then halt "stopped on request during: $label. Run 'bash run_v3_extend.sh' again to continue"; return 1; fi
  if (( rc != 0 )); then
    halt "$label failed (exit $rc). Details: $(ext_dir "$base")/log.txt (and HARNESS_ERROR.txt / checks/checks.json there). $AGAIN"
    return 1
  fi
  mark "$step.done"
}

main() {
  rm -f "$STATE/stop.request"
  trap ':' INT
  say "run_v3_extend.sh started (pid $$)${TINY:+ [dev-tiny plumbing test]}"
  local bs bc
  bs=${BASE_SMOKE:-$(cat "$STATE/smoke.base" 2>/dev/null || latest_base smoke)}
  [[ -n "$bs" ]] || { halt "no finished v3 smoke run under runs/v3/smoke (run 'bash run_v3.sh' first)"; return 1; }
  has smoke.done || run_step smoke "step 1/2: smoke extension" "$bs" || return 1
  if [[ "${SMOKE_ONLY:-0}" == 1 || ${#TINY[@]} -gt 0 ]]; then
    say "smoke extension finished (full run not requested)"; summary "smoke extension finished"; return 0
  fi
  bc=${BASE_CONFIRM:-$(cat "$STATE/confirm.base" 2>/dev/null || latest_base confirm)}
  [[ -n "$bc" ]] || { halt "no finished v3 confirmatory run under runs/v3/confirm"; return 1; }
  has confirm.done || run_step confirm "step 2/2: full extension" "$bc" || return 1
  say "all steps finished"
  summary "finished"
}

case "${1:-}" in
  ""|--smoke-only)
    [[ "${1:-}" == --smoke-only ]] && export SMOKE_ONLY=1
    exec 9> "$LOCK"
    flock -n 9 || { echo "run_v3_extend.sh is already running. Progress: bash run_v3_extend.sh --status"; exit 1; }
    preflight || exit 1
    setsid -f nohup bash "$0" --child >> "$LOG" 2>&1 < /dev/null
    echo "Started in the background. You can close this terminal."
    echo "  progress:  bash run_v3_extend.sh --status     (or: tail -f $LOG)"
    echo "  stop:      bash run_v3_extend.sh --stop"
    ;;
  --child)
    flock -n 9 || { say "another run_v3_extend.sh is already running"; exit 1; }
    echo $$ > "$STATE/pid"
    main
    ;;
  --foreground)
    if is_running; then echo "run_v3_extend.sh is already running. Progress: bash run_v3_extend.sh --status"; exit 1; fi
    preflight || exit 1
    exec 9> "$LOCK"
    flock -n 9 || { echo "another run_v3_extend.sh is already running"; exit 1; }
    echo $$ > "$STATE/pid"
    main 2>&1 | tee -a "$LOG"
    exit "${PIPESTATUS[0]}"
    ;;
  --status)
    if is_running; then echo "run_v3_extend.sh is RUNNING (pid $(cat "$STATE/pid" 2>/dev/null))."; else echo "run_v3_extend.sh is not running."; fi
    for s in smoke confirm; do
      if has "$s.done"; then printf '  %-8s done      %s\n' "$s" "$(cat "$STATE/$s.done")"
      elif has "$s.started"; then printf '  %-8s started   %s\n' "$s" "$(cat "$STATE/$s.started")"
      else printf '  %-8s pending\n' "$s"; fi
    done
    if [[ -f "$SUMMARY" ]] && ! is_running; then echo; cat "$SUMMARY"; fi
    echo; echo "Last log lines ($LOG):"; tail -n 5 "$LOG" 2>/dev/null | cut -c1-200
    ;;
  --stop)
    if ! is_running; then echo "run_v3_extend.sh is not running."; exit 0; fi
    touch "$STATE/stop.request"
    pid=$(cat "$STATE/pid")
    kill -INT -- "-$pid" 2>/dev/null || kill -INT "$pid"
    echo "Stop requested. Finished work is kept; run 'bash run_v3_extend.sh' again to continue."
    ;;
  *)
    sed -n '2,10p' "$0"; exit 2
    ;;
esac
