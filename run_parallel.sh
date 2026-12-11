#!/usr/bin/env bash
# Run many run_methods_on_causal_benchmarks.py jobs in parallel.
#
#   JOBS=12 ./run_parallel.sh jobs.txt [overrides added to every job]
#
# jobs.txt: one job per line, the Hydra overrides of one run (no spaces inside an
# override); empty lines and lines starting with # are skipped, e.g.
#   method=var dataset=lorenz96
#   method=pcmciplus dataset=prior +dataset_kwargs.path=/data/prior/test/standard_gauss
#
# JOBS jobs run at a time (default 4), each single-threaded and niced, so the run
# takes at most JOBS cores. Results are stored as by a single run; with
# skip_existing=true a stopped run can be started again. Logs: $LOG (default
# logs/parallel/<time>), one job_<n>.log per line and summary.txt.
set -euo pipefail
cd "$(dirname "$0")"
[ $# -ge 1 ] || { sed -n 2,13p "$0"; exit 1; }
jobs_file=$(realpath "$1"); shift

export LOG=$(realpath -m "${LOG:-logs/parallel/$(date +%Y%m%d-%H%M%S)}")
export COMMON="$*"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p "$LOG"

run_job() {
  set -f                                   # no globbing of overrides such as [interpolate]
  local n=$1; shift
  local log=$LOG/job_$n.log t0=$SECONDS
  echo "$* $COMMON" > "$log"
  if nice -n 10 uv run --no-sync python run_methods_on_causal_benchmarks.py "$@" $COMMON \
       hydra.run.dir="$LOG/hydra/$n" hydra.output_subdir=null >> "$log" 2>&1; then
    echo "ok   $n $((SECONDS - t0))s  $*"
  else
    echo "FAIL $n $((SECONDS - t0))s  $*   ($log)"
  fi
}
export -f run_job

n=$(grep -cvE '^\s*(#|$)' "$jobs_file" || true)
echo "$n jobs, ${JOBS:-4} at a time, logs in $LOG"
# trailing blanks would make xargs -L join a line with the next one
grep -vE '^\s*(#|$)' "$jobs_file" | sed 's/[[:space:]]*$//' | nl -n rz -w 4 -s ' ' \
  | xargs -P "${JOBS:-4}" -L 1 bash -c 'run_job "$@"' _ | tee "$LOG/summary.txt"
echo "done: $(grep -c '^ok' "$LOG/summary.txt" || true) ok, $(grep -c '^FAIL' "$LOG/summary.txt" || true) failed"
