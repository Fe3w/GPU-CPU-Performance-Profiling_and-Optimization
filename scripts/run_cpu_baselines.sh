#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# run_cpu_baselines.sh — CPU S1 baselines at -O0, -O2 and -O3 -march=native
#
#   bash scripts/run_cpu_baselines.sh             full run (no GPU or nvcc needed)
#   bash scripts/run_cpu_baselines.sh --smoke     tiny sizes: checks that every command
#                                                 works; not a measurement
#   bash scripts/run_cpu_baselines.sh --only w03  a subset of workloads
#
# Why: the recorded W01-W03 CPU S1 stages are -O0 builds, so speedups over them
# include what the compiler does by itself. This measures the same S1 sources at
# three levels, and S2 and S3 in the same session, so every ratio is paired.
#
# Protocol, sizes and threads are those of scripts/run_all.sh: 2 warm-ups, 20 timed
# iterations, 5 repetitions, one run per stage, cool-down to START_C before each.
#
# Output: results/raw/CPU_BASELINES/<YYYYMMDD-HHMMSS>[-smoke]/ in the run_all.sh layout
#   csv/<KEY>.csv, logs/<KEY>.log, runs.csv, run_info.txt, commands.log
# then tools/cpu_baseline_summary.py adds
#   final_results.csv  (the columns of docs/results/final_results.csv) and BASELINES.md
#
# Overrides: START_C (70), WAIT_S (120), RESULTS_ROOT, ALLOW_DIRTY=1
# -----------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/.."

SMOKE=0; ONLY="w01,w02,w03,w04"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --smoke) SMOKE=1 ;;
        --only) ONLY="${2:?--only needs a list, e.g. w01,w03}"; shift ;;
        -h|--help) sed -n '3,25p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1 (see --help)"; exit 2 ;;
    esac
    shift
done
START_C=${START_C:-70}; WAIT_S=${WAIT_S:-120}
RESULTS_ROOT=${RESULTS_ROOT:-results/raw/CPU_BASELINES}

I=20; R=5; W=2
N_VEC=33554432; N_GEMM=1024; W04_NS=(1024 2048); W04_SHAPE=(--bh 8 --d 64)
T_VEC=6; T_W03=8; T_W04=20
if [[ $SMOKE == 1 ]]; then
    I=1; R=2; W=1; N_VEC=1048576; N_GEMM=256; W04_NS=(256); W04_SHAPE=(--bh 2 --d 64); START_C=200
fi

RUN="$RESULTS_ROOT/$(date +%Y%m%d-%H%M%S)$([[ $SMOKE == 1 ]] && echo -smoke)"
[[ -e "$RUN" ]] && { echo "output folder exists: $RUN"; exit 1; }
want() { [[ ",$ONLY," == *",$1,"* ]]; }

echo "== build (make cpu cpu-baselines)"
make --no-print-directory cpu cpu-baselines > /dev/null || { echo "build failed"; exit 1; }
SHA=$(git rev-parse --short=12 HEAD 2>/dev/null || echo nogit)
[[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]] && SHA="$SHA-dirty"
if [[ "$SHA" == nogit || "$SHA" == *-dirty ]] && [[ "${ALLOW_DIRTY:-0}" != 1 && $SMOKE != 1 ]]; then
    echo "refusing to record results from tree '$SHA': commit first, or set ALLOW_DIRTY=1"; exit 1
fi
mkdir -p "$RUN/csv" "$RUN/logs"

PKG_ZONE=""
for z in /sys/class/thermal/thermal_zone*; do
    [[ "$(cat "$z/type" 2>/dev/null)" == x86_pkg_temp ]] && PKG_ZONE="$z/temp"
done
pkg_c() { [[ -n "$PKG_ZONE" ]] && echo $(( $(cat "$PKG_ZONE") / 1000 )) || echo -1; }
CPU0=/sys/devices/system/cpu/cpu0/cpufreq
{
    echo "date        : $(date -Iseconds)"
    echo "command     : scripts/run_cpu_baselines.sh$([[ $SMOKE == 1 ]] && echo ' --smoke') --only $ONLY"
    echo "tree sha    : $SHA"
    echo "protocol    : warmup=$W iters=$I reps=$R cool-down<=${START_C}C (max ${WAIT_S}s)"
    echo "sizes       : W01/W02 N=$N_VEC  W03 N=$N_GEMM  W04 N=${W04_NS[*]} ${W04_SHAPE[*]}"
    echo "threads     : S1 1  W01 $T_VEC  W02 $T_VEC  W03 $T_W03  W04 $T_W04  (OMP_PROC_BIND=close OMP_PLACES=cores)"
    echo "compiler    : $(g++ --version | head -n 1)"
    echo "march=native: $(g++ -march=native -Q --help=target 2>/dev/null | awk '$1 == "-march=" {print $2}')"
    echo "cpu         : $(lscpu | sed -n 's/^Model name: *//p')"
    echo "kernel      : $(uname -r)"
    echo "ac online   : $(cat /sys/class/power_supply/A*/online 2>/dev/null | head -n 1)"
    echo "governor    : $(cat $CPU0/scaling_governor 2>/dev/null || echo n/a)"
    echo "epp         : $(cat $CPU0/energy_performance_preference 2>/dev/null || echo n/a)"
    echo "no_turbo    : $(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || echo n/a)"
    echo "pkg temp    : $(pkg_c) C"
} > "$RUN/run_info.txt"
echo "run folder: $RUN"

# "<temp mC> <mean P-core kHz> <mean E-core kHz>" every 0.2 s (CPUs 0-11 are P-cores on the i7-13650HX)
sampler() {
    local f t p e c np ne ncpu; ncpu=$(nproc --all)
    while :; do
        p=0; e=0; np=0; ne=0; t=0
        for ((c = 0; c < ncpu; c++)); do
            [[ -r /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq ]] || continue
            read -r f < /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq || continue
            if (( c < 12 )); then p=$((p + f)); np=$((np + 1)); else e=$((e + f)); ne=$((ne + 1)); fi
        done
        [[ -n "$PKG_ZONE" ]] && read -r t < "$PKG_ZONE"
        echo "$t $((np ? p / np : 0)) $((ne ? e / ne : 0))"
        sleep 0.2
    done
}

echo "order,round,key,device,threads,start_c,waited_s,mean_c,max_c,mean_p_mhz,mean_e_mhz,exit_code,wall_s,correct_line,csv,log,t_start,t_end,primed" > "$RUN/runs.csv"
ORDER=0; FAILS=0
# run_one <KEY> <threads> <binary> <args...>   ("CSV" in the arguments becomes the output path)
run_one() {
    local key=$1 thr=$2; shift 2
    local csv="$RUN/csv/$key.csv" log="$RUN/logs/$key.log" waited=0 start t0 t1 rc spid st wall cl
    local cmd=("${@/#CSV/$csv}")
    while (( $(pkg_c) > START_C && waited < WAIT_S )); do sleep 2; waited=$((waited + 2)); done
    start=$(pkg_c)
    local envs=(OMP_PROC_BIND=close OMP_PLACES=cores OMP_NUM_THREADS="$thr")
    echo "[$(date +%FT%T.%3N)] ${envs[*]} ${cmd[*]}" >> "$RUN/commands.log"
    sampler > "$RUN/.samp" & spid=$!
    t0=$(date +%s.%N); env "${envs[@]}" "${cmd[@]}" > "$log" 2>&1; rc=$?; t1=$(date +%s.%N)
    kill "$spid" 2>/dev/null; wait "$spid" 2>/dev/null
    st=$(awk '{t+=$1; if ($1>m) m=$1; p+=$2; e+=$3; n++} END {if (n) printf "%.1f,%.1f,%.0f,%.0f", t/n/1000, m/1000, p/n/1000, e/n/1000; else printf ",,,"}' "$RUN/.samp")
    rm -f "$RUN/.samp"
    cl=$(grep -E '^ *Correct *: ' "$log" | tail -n 1 | sed 's/^ *//; s/  */ /g; s/,/;/g')
    wall=$(awk -v a="$t0" -v b="$t1" 'BEGIN {printf "%.1f", b - a}')
    echo "$((++ORDER)),1,$key,CPU,$thr,$start,$waited,$st,$rc,$wall,$cl,$csv,$log,$t0,$t1,0" >> "$RUN/runs.csv"
    (( rc != 0 )) && FAILS=$((FAILS + 1))
    printf '  %-4s %-26s %6ss  %s\n' "$( (( rc == 0 )) && echo ok || echo FAIL)" "$key" "$wall" "$cl"
}

B=build; BL=build/cpu_baselines; TAGS=(O0 O2 O3native)
if want w01; then
    a=(--size $N_VEC --iterations $I --repetitions $R --warmup $W --output CSV)
    for t in "${TAGS[@]}"; do run_one "W01_CPU_S1_$t" 1 $BL/W01_VECTOR_ADD_CPU_S1_BASE.$t "${a[@]}"; done
    run_one W01_CPU_S2 $T_VEC $B/W01_VECTOR_ADD_CPU_S2_SWOPT_OMP "${a[@]}"
    run_one W01_CPU_S3 $T_VEC $B/W01_VECTOR_ADD_CPU_S3_HWACC_AVX2 "${a[@]}"
fi
if want w02; then
    for t in "${TAGS[@]}"; do run_one "W02_CPU_S1_$t" 1 $BL/W02_DOT_PRODUCT_CPU_S1_BASE.$t $N_VEC $I $R $W CSV; done
    run_one W02_CPU_S2 $T_VEC $B/W02_DOT_PRODUCT_CPU_S2_SWOPT_OMP $N_VEC $I $R $W $T_VEC CSV
    run_one W02_CPU_S3 $T_VEC $B/W02_DOT_PRODUCT_CPU_S3_HWACC_AVX2_FMA $N_VEC $I $R $W $T_VEC CSV
fi
if want w03; then
    for t in "${TAGS[@]}"; do run_one "W03_CPU_S1_$t" 1 $BL/W03_GEMM_CPU_S1_BASE.$t $N_GEMM $I $R $W CSV; done
    run_one W03_CPU_S2 $T_W03 $B/W03_GEMM_CPU_S2_SWOPT_CACHE_BLOCK $N_GEMM $I $R $W CSV
    run_one W03_CPU_S3 $T_W03 $B/W03_GEMM_CPU_S3_HWACC_AVX2_FMA $N_GEMM $I $R $W CSV
fi
if want w04; then
    for n in "${W04_NS[@]}"; do
        a=(--n "$n" "${W04_SHAPE[@]}" --iters $I --reps $R --warmup $W --out CSV)
        for t in O2 O3native; do run_one "W04_CPU_S1_${t}_N$n" 1 $BL/W04_ATTENTION_CPU_S1_BASE.$t "${a[@]}"; done
        run_one "W04_CPU_S2_N$n" $T_W04 $B/W04_ATTENTION_CPU_S2_SWOPT_BLOCKED_OMP "${a[@]}"
        run_one "W04_CPU_S3_N$n" $T_W04 $B/W04_ATTENTION_CPU_S3_HWACC_AVX2 "${a[@]}"
    done
fi

echo "== done: $ORDER runs, $FAILS with a non-zero exit"
python3 tools/cpu_baseline_summary.py "$RUN" || exit 1
(( ORDER > 0 && FAILS == 0 ))
