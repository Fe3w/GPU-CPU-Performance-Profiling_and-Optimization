#!/usr/bin/env bash
# CPU-only correctness check: every CPU stage of W01-W04 at small sizes, plus the
# W04 harness and AVX2 exp self-tests. Needs g++, OpenMP and AVX2/FMA; no GPU.
# It checks results against the double-precision references, not speed.
#
#   make cpu && bash tests/test_cpu.sh        (or: make cpu-test)
set -uo pipefail
cd "$(dirname "$0")/.."

OUT=$(mktemp -d); trap 'rm -rf "$OUT"' EXIT
B=build; PASS=0; FAIL=0
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

# Requires exit code 0 and that the last "Correct : ..." line says YES.
check() {
    local label=$1; shift
    if "$@" > "$OUT/log" 2>&1 && grep -E '^ *Correct *: ' "$OUT/log" | tail -n 1 | grep -qE ': YES$'; then
        echo "  PASS  $label"; PASS=$((PASS + 1))
    else
        echo "  FAIL  $label"; tail -n 10 "$OUT/log" | sed 's/^/        /'; FAIL=$((FAIL + 1))
    fi
}

check "W04 harness self-test" $B/W04_ATTENTION_SELFTEST "$OUT/selftest"
check "AVX2 exp accuracy"     $B/W04_EXP_AVX2_TEST

for n in 100003 1048576; do
    for s in S1_BASE S2_SWOPT_OMP S3_HWACC_AVX2; do
        check "W01 $s N=$n" $B/W01_VECTOR_ADD_CPU_$s --size $n --iterations 1 --repetitions 1 --warmup 0 --output "$OUT/r.csv"
    done
    check "W02 S1_BASE N=$n" $B/W02_DOT_PRODUCT_CPU_S1_BASE $n 1 1 0 "$OUT/r.csv"
    for s in S2_SWOPT_OMP S3_HWACC_AVX2_FMA; do
        check "W02 $s N=$n" $B/W02_DOT_PRODUCT_CPU_$s $n 1 1 0 "$OMP_NUM_THREADS" "$OUT/r.csv"
    done
done
for n in 256 300; do      # 300: not a multiple of the 128 block or of 8
    for s in S1_BASE S2_SWOPT_CACHE_BLOCK S3_HWACC_AVX2_FMA; do
        check "W03 $s N=$n" $B/W03_GEMM_CPU_$s $n 1 1 0 "$OUT/r.csv"
    done
done
for shape in "--n 256 --d 64" "--n 203 --d 40"; do
    for input in normal large_logits; do
        for s in S1_BASE S2_SWOPT_BLOCKED_OMP S3_HWACC_AVX2; do
            # shellcheck disable=SC2086
            check "W04 $s $shape $input" $B/W04_ATTENTION_CPU_$s $shape --bh 2 --iters 1 --reps 1 --warmup 0 \
                --input $input --out "$OUT/w04_$s.csv"
        done
    done
done

echo "cpu tests: $PASS passed, $FAIL failed"
(( FAIL == 0 ))
