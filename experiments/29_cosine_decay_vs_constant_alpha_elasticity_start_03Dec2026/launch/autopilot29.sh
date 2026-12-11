#!/usr/bin/env bash
# Experiment 29 idempotent autopilot on skampere1.
# Usage:
#   bash launch/autopilot29.sh <cuda_visible_devices_csv> <card_hour_cap> [--max-stage prep|smoke|pilot|all]
# Example (gated run across GPUs 4,5,6,7 with hard 12.0 GPU-card-hour cap):
#   bash launch/autopilot29.sh 4,5,6,7 12
# Example (foreground smoke or pilot on GPU 4):
#   bash launch/autopilot29.sh 4 12 --max-stage smoke
#   bash launch/autopilot29.sh 4 12 --max-stage pilot
#
# Fixes over autopilot26.sh:
# 1. Parent-shell reaping: wait_slot NEVER runs inside $(...) command substitution; it sets SLOT_RESULT in the parent
#    shell and reaps finished child PIDs via wait + unset PID_GPU[$p] so wait_all can never stall on recycled PIDs.
# 2. Separate physical GPU-card-hours (state/ACCUM_CARD_SECONDS, charged ONLY while >=1 worker is active on its active
#    GPU card count, zero during idle pauses between stages) and job-slot hours (logs/status.tsv column 7).
# 3. Pre-launch nvidia-smi guard: refuses GPUs 0 and 1 unconditionally and requires < 2000 MiB used before claiming an
#    idle GPU; hard-clamps budget cap to <= 12.0 GPU-card-hours (43,200 card-seconds, no raise).
set -uo pipefail
unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY CUDA_VISIBLE_DEVICES

if [[ $# -lt 2 ]]; then
  echo "usage: bash $0 <gpu_csv e.g. 4,5,6,7> <card_hour_cap e.g. 12> [--max-stage prep|smoke|pilot|all]" >&2
  exit 2
fi
GPU_CSV=$1
CAP_HOURS_ARG=$2
shift 2
MAX_STAGE=all
while [[ $# -gt 0 ]]; do
  case $1 in
    --max-stage) MAX_STAGE=${2:?missing stage}; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

REPO=/lfs/skampere1/0/brando9/at3790/dc
EXP=$REPO/experiments/29_cosine_decay_vs_constant_alpha_elasticity_start_03Dec2026
CODE=$EXP/expt_v1
OUT=$EXP/runs
STATE=$EXP/state
LOGDIR=$EXP/logs
LOG=$LOGDIR/autopilot29.log
PY=/usr/bin/python3

IFS=',' read -r -a ALLOWED_GPUS <<<"$GPU_CSV"
NGPUS=${#ALLOWED_GPUS[@]}

JOBS_PER_GPU_DEFAULT=4
MAX_JOBS_DEFAULT=$((NGPUS * 4))
MIN_FREE_MB_DEFAULT=16000
MAX_NEW_CLAIM_USED_MB=2000
MAX_UTIL_DEFAULT=100
HARD_MAX_CAP_SECONDS=43200  # 12.0 GPU-card-hours HARD CAP, NO RAISE

CAP_SECONDS_REQ=$(awk -v h="$CAP_HOURS_ARG" 'BEGIN {printf "%d", h * 3600}')
if ((CAP_SECONDS_REQ <= 0 || CAP_SECONDS_REQ > HARD_MAX_CAP_SECONDS)); then
  echo "ERROR: card_hour_cap ($CAP_HOURS_ARG -> ${CAP_SECONDS_REQ}s) must be in (0, 12.0] hours (hard cap, no raise)" >&2
  exit 2
fi

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  MPLCONFIGDIR=$EXP/cache/mpl XDG_CACHE_HOME=$EXP/cache
mkdir -p "$STATE" "$LOGDIR" "$OUT/shards" "$OUT/claims" "$OUT/smoke" "$OUT/pilot/claims" "$EXP/cache/mpl"

say() { echo "$(date '+%m-%d-%Y %H:%M:%S') $*" | tee -a "$LOG"; }
cleanup_children() {
  local p
  for p in "${!PID_GPU[@]}"; do
    kill "$p" 2>/dev/null || true
    wait "$p" 2>/dev/null || true
    unset "PID_GPU[$p]"
  done
}
halt() { cleanup_children; say "HALT: $*"; echo "$(date '+%m-%d-%Y %H:%M:%S') $*" >"$STATE/HALT"; exit 1; }
trap 'cleanup_children; say "SIGNAL received; cleaned up active workers"; exit 130' INT TERM

[[ $(hostname -s) == skampere1 ]] || halt "run on skampere1 only"
[[ ! -f $STATE/HALT ]] || { say "HALT present: $(cat "$STATE/HALT")"; exit 1; }

# Hard forbid GPUs 0 and 1
for g in "${ALLOWED_GPUS[@]}"; do
  [[ $g =~ ^[2-7]$ ]] || halt "forbidden or invalid GPU '$g' in '$GPU_CSV' (only skampere1 GPUs 2..7 allowed; 0,1 forbidden)"
done

[[ -s $STATE/PROTOCOL_SHA256 ]] || halt "missing state/PROTOCOL_SHA256"
[[ -s $STATE/PREDICTIONS_SHA256 ]] || halt "missing state/PREDICTIONS_SHA256"
[[ $(sha256sum "$EXP/PROTOCOL.md" | awk '{print $1}') == $(cat "$STATE/PROTOCOL_SHA256") ]] || halt "PROTOCOL.md modified after freeze"
[[ $(sha256sum "$EXP/PREDICTIONS.md" | awk '{print $1}') == $(cat "$STATE/PREDICTIONS_SHA256") ]] || halt "PREDICTIONS.md modified after freeze"

# Seed default state knobs without overwriting operator-tuned values (except clamping BUDGET_CAP_SECONDS <= 43200)
[[ -f $STATE/JOBS_PER_GPU ]] || echo "$JOBS_PER_GPU_DEFAULT" >"$STATE/JOBS_PER_GPU"
echo "$CAP_SECONDS_REQ" >"$STATE/BUDGET_CAP_SECONDS"
[[ -f $STATE/MIN_FREE_MB ]] || echo "$MIN_FREE_MB_DEFAULT" >"$STATE/MIN_FREE_MB"
[[ -f $STATE/MAX_UTIL ]] || echo "$MAX_UTIL_DEFAULT" >"$STATE/MAX_UTIL"
[[ -f $STATE/SKIP_GPUS ]] || echo "0 1" >"$STATE/SKIP_GPUS"
[[ -f $STATE/ACCUM_CARD_SECONDS ]] || echo "0" >"$STATE/ACCUM_CARD_SECONDS"

echo "$$" >"$STATE/AUTOPILOT_PID"
echo "$GPU_CSV" >"$STATE/LAST_ALLOWED_GPUS"

declare -A PID_GPU=()
LAST_TICK=$(date +%s)

knob() {
  local v
  v=$(tr -d ' \n' 2>/dev/null <"$STATE/$1")
  [[ $v =~ ^[0-9]+$ ]] && echo "$v" || echo "$2"
}

active_card_count() {
  local -A seen_g=()
  local g
  for g in "${PID_GPU[@]}"; do seen_g[$g]=1; done
  echo "${#seen_g[@]}"
}

# Reap finished workers IN THE PARENT SHELL and credit elapsed physical GPU-card-seconds ONLY on active cards.
reap() {
  local now dt nc prev acc p
  now=$(date +%s)
  dt=$((now - LAST_TICK))
  if ((dt > 0)); then
    nc=$(active_card_count)
    if ((nc > 0)); then
      prev=$(knob ACCUM_CARD_SECONDS 0)
      acc=$((prev + dt * nc))
      echo "$acc" >"$STATE/ACCUM_CARD_SECONDS"
    fi
    LAST_TICK=$now
  fi
  for p in "${!PID_GPU[@]}"; do
    if ! kill -0 "$p" 2>/dev/null; then
      wait "$p" 2>/dev/null || true
      unset "PID_GPU[$p]"
    fi
  done
}

spent_card_seconds() {
  knob ACCUM_CARD_SECONDS 0
}

spent_job_seconds() {
  if [[ -f $LOGDIR/status.tsv ]]; then
    awk -F'\t' '{s += $7} END {print int(s + 0)}' "$LOGDIR/status.tsv"
  else
    echo 0
  fi
}

fmt_hours() {
  awk -v s="$1" 'BEGIN {printf "%.3f", s / 3600.0}'
}

# Sets FREE_GPU in parent shell (empty if none available). Never touches GPUs outside ALLOWED_GPUS or with >=2GB used on first claim.
FREE_GPU=""
find_free_gpu() {
  FREE_GPU=""
  local skip per minf maxu line idx used free util g x ours
  skip=" 0 1 $(tr '\n' ' ' 2>/dev/null <"$STATE/SKIP_GPUS") "
  per=$(knob JOBS_PER_GPU "$JOBS_PER_GPU_DEFAULT")
  minf=$(knob MIN_FREE_MB "$MIN_FREE_MB_DEFAULT")
  maxu=$(knob MAX_UTIL "$MAX_UTIL_DEFAULT")

  declare -A g_used=() g_free=() g_util=()
  while IFS=',' read -r idx used free util; do
    idx=${idx// /}; used=${used// /}; free=${free// /}; util=${util// /}
    g_used[$idx]=$used; g_free[$idx]=$free; g_util[$idx]=$util
  done < <(nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits)

  local best_g="" best_ours=999999 best_util=999999
  for g in "${ALLOWED_GPUS[@]}"; do
    [[ $skip == *" $g "* ]] && continue
    [[ -n ${g_free[$g]:-} ]] || continue
    ours=0
    for x in "${PID_GPU[@]}"; do [[ $x == "$g" ]] && ours=$((ours + 1)); done
    if ((ours == 0 && g_used[$g] >= MAX_NEW_CLAIM_USED_MB)); then
      continue
    fi
    if ((g_free[$g] >= minf && ours < per && (ours > 0 || g_util[$g] <= maxu))); then
      if ((ours < best_ours || (ours == best_ours && g_util[$g] < best_util))); then
        best_g=$g; best_ours=$ours; best_util=${g_util[$g]}
      fi
    fi
  done
  FREE_GPU=$best_g
}

launch_on_gpu() {
  local g=$1 lg=$2
  shift 2
  local ok=0 a
  for a in "${ALLOWED_GPUS[@]}"; do [[ $a == "$g" ]] && ok=1; done
  ((ok == 1)) || halt "attempted launch on non-allowed GPU $g"
  [[ $g != 0 && $g != 1 ]] || halt "attempted launch on forbidden GPU $g"
  (unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY; export CUDA_VISIBLE_DEVICES=$g; "$@" >>"$lg" 2>&1) &
  PID_GPU[$!]=$g
}

# Parent-shell slot waiter (NEVER call via $(wait_slot)! Reads/writes PID_GPU and sets SLOT_RESULT in parent shell.)
SLOT_RESULT=""
wait_slot() {
  local cap spent per maxj
  while true; do
    reap
    if [[ -f $STATE/STOP ]]; then SLOT_RESULT=STOP; return; fi
    cap=$(knob BUDGET_CAP_SECONDS "$CAP_SECONDS_REQ")
    ((cap > HARD_MAX_CAP_SECONDS)) && cap=$HARD_MAX_CAP_SECONDS
    spent=$(spent_card_seconds)
    if ((spent >= cap)); then SLOT_RESULT=CAP; return; fi
    per=$(knob JOBS_PER_GPU "$JOBS_PER_GPU_DEFAULT")
    maxj=$((NGPUS * per))
    if [[ -f $STATE/MAX_JOBS ]]; then
      local mj
      mj=$(knob MAX_JOBS "$maxj")
      ((mj < maxj)) && maxj=$mj
    fi
    if ((${#PID_GPU[@]} < maxj)); then
      find_free_gpu
      if [[ -n $FREE_GPU ]]; then SLOT_RESULT=$FREE_GPU; return; fi
    fi
    sleep 2
  done
}

wait_all() {
  while true; do
    reap
    ((${#PID_GPU[@]} == 0)) && return
    sleep 2
  done
}

job_script() {
  local kind=$1 id=$2 pad
  pad=$(printf '%05d' "$id")
  cat <<EOF
cd "$REPO"; s=\$(date +%s)
unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY
case $kind in
  smoke) "$PY" -u "$CODE/run29.py" --smoke $id --output "$OUT" >>"$LOGDIR/smoke_$pad.log" 2>&1 ;;
  pilot) "$PY" -u "$CODE/run29.py" --pilot-job $id --output "$OUT" >>"$LOGDIR/pilot_$pad.log" 2>&1 ;;
  shard) "$PY" -u "$CODE/run29.py" --shard $id --output "$OUT" >>"$LOGDIR/shard_$pad.log" 2>&1 ;;
esac
rc=\$?; vrc=-
if [[ \$rc == 0 ]]; then
  case $kind in
    smoke) "$PY" -u "$CODE/verify29.py" --smoke $id --output "$OUT" >>"$LOGDIR/smoke_verify_$pad.log" 2>&1; vrc=\$? ;;
    pilot) "$PY" -u "$CODE/verify29.py" --pilot-job $id --output "$OUT" >>"$LOGDIR/pilot_verify_$pad.log" 2>&1; vrc=\$? ;;
    shard) "$PY" -u "$CODE/verify29.py" --shard $id --output "$OUT" >>"$LOGDIR/shard_verify_$pad.log" 2>&1; vrc=\$? ;;
  esac
fi
printf '%s\t%s\t%s\tgpu%s\t%s\t%s\t%s\n' "\$(date '+%m-%d-%Y %H:%M:%S')" $kind $pad "\$CUDA_VISIBLE_DEVICES" \$rc \$vrc \$((\$(date +%s) - s)) >>"$LOGDIR/status.tsv"
EOF
}

say "autopilot29 start: GPUs=[$GPU_CSV] ($NGPUS cards), cap=$(fmt_hours "$CAP_SECONDS_REQ")h (${CAP_SECONDS_REQ}s), max_stage=$MAX_STAGE, prior_card_h=$(fmt_hours "$(spent_card_seconds)")h, prior_slot_h=$(fmt_hours "$(spent_job_seconds)")h"

# ---- Stage 0: unit tests & check-only (CPU) -------------------------------------------------------------------
if [[ ! -f $STATE/PREP_DONE ]]; then
  say "Stage 0: pytest + run29.py --check-only (CPU)"
  (cd "$CODE" && CUDA_VISIBLE_DEVICES= "$PY" -m pytest -q test_exp29.py >"$LOGDIR/pytest29.log" 2>&1) || halt "pytest29 failed"
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 "$PY" -u "$CODE/run29.py" --check-only --workers 8 >"$LOGDIR/check29.log" 2>&1 || halt "check-only failed"
  touch "$STATE/PREP_DONE"
  say "Stage 0 PASS: $(tail -n 1 "$LOGDIR/pytest29.log")"
fi
[[ $MAX_STAGE == prep ]] && { say "reached --max-stage prep"; exit 0; }

# ---- Stage 1: GPU smoke (2 jobs to 2^19) ----------------------------------------------------------------------
if [[ ! -f $STATE/SMOKE_DONE ]]; then
  say "Stage 1: GPU smoke (2 jobs on [$GPU_CSV])"
  LAST_TICK=$(date +%s)
  for id in 0 1; do
    pad=$(printf '%05d' "$id")
    [[ -f $OUT/smoke/shards/$pad/VERIFIED ]] && continue
    wait_slot
    g=$SLOT_RESULT
    [[ $g == STOP || $g == CAP ]] && halt "smoke stopped ($g)"
    say "smoke $id on gpu$g"
    launch_on_gpu "$g" "$LOGDIR/worker.log" bash -c "$(job_script smoke "$id")"
  done
  wait_all
  for id in 0 1; do
    [[ -f $OUT/smoke/shards/$(printf '%05d' "$id")/VERIFIED ]] || halt "smoke $id failed"
  done
  touch "$STATE/SMOKE_DONE"
  say "Stage 1 PASS: 2/2 smoke runs VERIFIED (card_h=$(fmt_hours "$(spent_card_seconds)")h, slot_h=$(fmt_hours "$(spent_job_seconds)")h)"
fi
[[ $MAX_STAGE == smoke ]] && { say "reached --max-stage smoke"; exit 0; }

# ---- Stage 2: Disclosed calibration pilot (32 jobs to 2^23, seed 29919, hmm_n032_p1) --------------------------
if [[ ! -f $STATE/PILOT_DONE ]]; then
  NPILOT=$(CUDA_VISIBLE_DEVICES= "$PY" -c "import sys; sys.path.insert(0, '$CODE'); import concepts29 as C, run29 as R; print(R.n_pilot_jobs(C.load_config()))")
  say "Stage 2: disclosed calibration pilot ($NPILOT jobs on seed 29919 across [$GPU_CSV])"
  LAST_TICK=$(date +%s)
  for id in $(seq 0 $((NPILOT - 1))); do
    pad=$(printf '%05d' "$id")
    [[ -f $OUT/pilot/shards/$pad/VERIFIED ]] && continue
    mkdir "$OUT/pilot/claims/$pad" 2>/dev/null || continue
    wait_slot
    g=$SLOT_RESULT
    if [[ $g == STOP || $g == CAP ]]; then rmdir "$OUT/pilot/claims/$pad"; wait_all; halt "pilot stopped ($g)"; fi
    echo "skampere1 gpu$g $(date '+%m-%d-%Y %H:%M:%S')" >"$OUT/pilot/claims/$pad/owner"
    launch_on_gpu "$g" "$LOGDIR/worker.log" bash -c "$(job_script pilot "$id")"
    say "pilot $id/$NPILOT on gpu$g (card_h=$(fmt_hours "$(spent_card_seconds)")h, slot_h=$(fmt_hours "$(spent_job_seconds)")h)"
  done
  wait_all
  nv=$(ls "$OUT"/pilot/shards/*/VERIFIED 2>/dev/null | wc -l)
  ((nv == NPILOT)) || halt "pilot finished with $nv/$NPILOT VERIFIED"
  CUDA_VISIBLE_DEVICES= "$PY" -u "$CODE/run29.py" --pilot-select --output "$OUT" >>"$LOG" 2>&1 || halt "pilot-select failed"
  touch "$STATE/PILOT_DONE"
  say "Stage 2 PASS: $nv/$NPILOT pilot runs VERIFIED (card_h=$(fmt_hours "$(spent_card_seconds)")h, slot_h=$(fmt_hours "$(spent_job_seconds)")h); $(grep 'pilot_selection:' "$LOG" | tail -n 1)"
fi
[[ $MAX_STAGE == pilot ]] && { say "reached --max-stage pilot"; exit 0; }

# ---- Stage 3: Gated shards (360 shards, longest M T=2^26 first) -----------------------------------------------
NSHARD=$(CUDA_VISIBLE_DEVICES= "$PY" -c "import json; print(json.load(open('$OUT/pilot/pilot_selection.json'))['n_gated_shards'])")
if [[ ! -f $STATE/SHARDS_DONE ]]; then
  say "Stage 3: launching $NSHARD gated shards across GPUs [$GPU_CSV] (cap=$(fmt_hours "$CAP_SECONDS_REQ")h physical card-hours)"
  LAST_TICK=$(date +%s)
  for id in $(seq 0 $((NSHARD - 1))); do
    pad=$(printf '%05d' "$id")
    [[ -f $OUT/shards/$pad/VERIFIED ]] && continue
    [[ -f $OUT/shards/$pad/DONE ]] && continue
    mkdir "$OUT/claims/$pad" 2>/dev/null || continue
    wait_slot
    g=$SLOT_RESULT
    if [[ $g == STOP || $g == CAP ]]; then
      rmdir "$OUT/claims/$pad"
      say "stopping new launches ($g); waiting for active workers to finish cleanly"
      break
    fi
    echo "skampere1 gpu$g $(date '+%m-%d-%Y %H:%M:%S')" >"$OUT/claims/$pad/owner"
    launch_on_gpu "$g" "$LOGDIR/worker.log" bash -c "$(job_script shard "$id")"
    nv=$(ls "$OUT"/shards/*/VERIFIED 2>/dev/null | wc -l)
    say "shard $id/$NSHARD on gpu$g ($nv VERIFIED; card_h=$(fmt_hours "$(spent_card_seconds)")h [$(spent_card_seconds)s], slot_h=$(fmt_hours "$(spent_job_seconds)")h)"
  done
  wait_all
  nv=$(ls "$OUT"/shards/*/VERIFIED 2>/dev/null | wc -l)
  say "Stage 3 finished: $nv of $NSHARD gated shards VERIFIED (card_h=$(fmt_hours "$(spent_card_seconds)")h, slot_h=$(fmt_hours "$(spent_job_seconds)")h)"
  ((nv == NSHARD)) || halt "$nv of $NSHARD gated shards VERIFIED"
  touch "$STATE/SHARDS_DONE"
fi

# ---- Stage 4: Merge, analyze, verify, report (CPU) ------------------------------------------------------------
RES=$CODE/results
if [[ ! -f $RES/manifest.json ]]; then
  CUDA_VISIBLE_DEVICES= "$PY" -u "$CODE/run29.py" --merge "$OUT" --dest "$RES" >>"$LOG" 2>&1 || halt "merge failed"
fi
cd "$CODE" || halt "no code dir"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 "$PY" -u analyze29.py --results "$RES" --workers 8 >"$LOGDIR/analyze29.log" 2>&1 || halt "analyze29 failed"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 "$PY" -u verify29.py --results "$RES" --workers 8 >"$LOGDIR/verify29_merged.log" 2>&1 || halt "verify29 merged failed"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 "$PY" -u report29.py --results "$RES" >"$LOGDIR/report29.log" 2>&1 || halt "report29 failed"
touch "$STATE/ALL_DONE"
say "ALL_DONE: $(tr -d '\n' <"$RES/gates.json" | grep -o '"verdicts": {[^}]*}') (card_h=$(fmt_hours "$(spent_card_seconds)")h, slot_h=$(fmt_hours "$(spent_job_seconds)")h)"
