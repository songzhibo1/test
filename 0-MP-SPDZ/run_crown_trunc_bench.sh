#!/bin/bash
set -e

# ============================================================
# Semi2k truncation micro-benchmark (online only)
#
# Program: Programs/Source/crown/crown_trunc_bench.mpc
# Measures N fixed-point truncations in isolation, N = the number of
# probabilistic truncations the compiler reports for each CROWN program
# (crown_elemwise / crown_elemwise_prof: 2x[256] 605,726; 6x[256] 6,933,538).
#   Timer 1  multiplication only   Timer 2  truncation only   Timer 3  full sfix mul
# Two batch modes per model: "full" = one vectorized call with all N values,
# "256" = N/256 sequential calls of 256 values (one hidden layer, like CROWN).
#
# Output:
#   crown-results-breakdown/semi2k-online_2pc/trunc_bench/<model>/<network>/
#       log_<batch>.txt   trunc.csv   config.txt
#
# Usage (from the MP-SPDZ root):
#   NETWORKS="LAN" ./run_crown_trunc_bench.sh
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

RING=192
N_PARTIES=2
FAKE_PREP_SIZE="${FAKE_PREP_SIZE:-1000000}"
BATCHES="${BATCHES:-full 256}"
OUT_ROOT="crown-results-breakdown/semi2k-online_2pc/trunc_bench"
TMPD="crown-results-breakdown/.tmp"; mkdir -p "$TMPD"

# model -> truncation count of its CROWN program (compile output of crown_elemwise_prof)
declare -A TRUNC_COUNT
TRUNC_COUNT["mnist_3layer_256"]=605726     # 2x[256]
TRUNC_COUNT["mnist_7layer_256"]=6933538    # 6x[256]
MODELS="${MODELS:-mnist_3layer_256 mnist_7layer_256}"

declare -A NETWORK_CONFIGS
NETWORK_CONFIGS["LAN"]="0.05ms 10Gbit"
NETWORK_CONFIGS["WAN_1ms_1Gbps"]="1ms 1Gbit"
NETWORK_CONFIGS["WAN_10ms_500Mbps"]="10ms 500Mbit"
NETWORK_CONFIGS["WAN_40ms_600Mbps"]="20ms 600Mbit"
NETWORKS="${NETWORKS:-LAN}"

if [ "$(id -u)" = 0 ]; then SUDO=""; else SUDO="sudo"; fi
command -v tc > /dev/null || { echo "ERROR: 'tc' not found (install iproute2)"; exit 1; }
setup_network() {
    local p=(${NETWORK_CONFIGS[$1]})
    $SUDO tc qdisc del dev lo root 2>/dev/null || true
    $SUDO tc qdisc add dev lo root netem delay "${p[0]}" rate "${p[1]}" \
        || { echo "ERROR: tc netem failed (needs root / NET_ADMIN)"; exit 1; }
    echo "  network $1: delay ${p[0]} (one-way), rate ${p[1]}"
}
cleanup_network() { $SUDO tc qdisc del dev lo root 2>/dev/null || true; }
trap cleanup_network EXIT

for MODEL in $MODELS; do
    N=${TRUNC_COUNT[$MODEL]}
    [ -n "$N" ] || { echo "ERROR: unknown model '$MODEL'"; exit 1; }
    echo "========================================"
    echo "Model: $MODEL, truncations N = $N"
    echo "========================================"
    for BATCH in $BATCHES; do
        if [ "$BATCH" = full ]; then CARGS="$N"; PROGRAM_NAME="crown_trunc_bench-$N"
        else CARGS="$N $BATCH"; PROGRAM_NAME="crown_trunc_bench-$N-$BATCH"; fi

        echo "[compile] crown/crown_trunc_bench $CARGS"
        python3 compile.py -R $RING crown/crown_trunc_bench $CARGS > "$TMPD/compile_trunc.txt" 2>&1 \
            || { cat "$TMPD/compile_trunc.txt"; exit 1; }
        grep -E "trunc bench|truncations" "$TMPD/compile_trunc.txt" | sed 's/^/  /'
        echo "[fake preprocessing] Fake-Offline.x (not timed)"
        ./Fake-Offline.x "$N_PARTIES" --default "$FAKE_PREP_SIZE" --program "$PROGRAM_NAME" \
            > "$TMPD/fake_offline_trunc.txt" 2>&1 \
            || { echo "ERROR: Fake-Offline.x failed"; tail -5 "$TMPD/fake_offline_trunc.txt"; exit 1; }

        for NET in $NETWORKS; do
            OUT="$OUT_ROOT/$MODEL/$NET"; mkdir -p "$OUT"
            echo "--- $MODEL / $NET / batch $BATCH"
            setup_network "$NET"
            bash Scripts/semi2k.sh "$PROGRAM_NAME" -F -v > "$OUT/log_$BATCH.txt" 2>&1
            cleanup_network
            grep -E "^Time[123] =|check:|truncations" "$OUT/log_$BATCH.txt" | sed 's/^/  /'
        done
    done

    for NET in $NETWORKS; do
        OUT="$OUT_ROOT/$MODEL/$NET"
        {
            echo "batch,op,time_s,MB_p0,rounds,truncations"
            for BATCH in $BATCHES; do
                awk -v b="$BATCH" -v n="$N" '
                    BEGIN { op[1]="multiplication_only"; op[2]="truncation_only"; op[3]="sfix_mul_full" }
                    /trunc bench:/ { if (match($0, /per timer: [0-9]+/)) n = substr($0, RSTART + 11, RLENGTH - 11) }
                    /^Time[123] = / { id = substr($1, 5) + 0; if (id in t) next
                                      t[id] = $3; mb[id] = substr($5, 2); r[id] = $7 }
                    END { for (i = 1; i <= 3; i++) printf "%s,%s,%s,%s,%s,%s\n", b, op[i], t[i], mb[i], r[i], n }
                ' "$OUT/log_$BATCH.txt"
            done
        } > "$OUT/trunc.csv"
        NP=(${NETWORK_CONFIGS[$NET]})
        cat > "$OUT/config.txt" <<EOF2
date:      $(date '+%Y-%m-%d %H:%M:%S')
protocol:  Semi2k (semi-honest, 2 parties), online only (-F, fake preprocessing)
program:   crown_trunc_bench.mpc, -R $RING, sfix(24,56), use_trunc_pr, edaBits (same as crown_elemwise)
model:     $MODEL, N = $N truncations (count of its CROWN program)
batches:   $BATCHES  (full = one vectorized call; 256 = N/256 sequential calls)
network:   $NET (tc netem on lo: delay ${NP[0]} one-way, rate ${NP[1]})
timers:    1 multiplication only, 2 truncation only, 3 full sfix mul (= 1 + 2)
EOF2
        echo "  $OUT/trunc.csv:"; sed "s/,/\t/g; s/^/    /" "$OUT/trunc.csv"
    done
done
echo "Done. Results in $OUT_ROOT/"
