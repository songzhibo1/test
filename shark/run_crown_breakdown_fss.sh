#!/bin/bash
set -e

# ============================================================
# CROWN online cost breakdown, FSS (SHARK), 2PC + dealer
#
# Program: benchmarks/crown/crowntest_breakdown.cpp  (same computation as
#          crowntest.cpp; build target benchmark-crown-breakdown)
# Categories: Comparison (drelu), Selection (select), Reciprocal, Truncation (ars), Linear (rest)
#
# For each model: the dealer generates keys once (not timed); for each network
# the server and client run the online phase with that network on lo (tc netem).
#
# Output layout (same as the Semi2k breakdown):
#   crown-results/breakdown/fss_2pc/signdecomp/<model>/<network>/
#       server.txt  client.txt   full logs of the two parties
#       breakdown.csv            category,time_s,MB_sent_recv,share_pct  (server side)
#       config.txt               model, input, network, threads, binary
#   crown-results/breakdown/fss_2pc/signdecomp/<model>/dealer.txt
#
# Usage (from the SHARK root, where shark_crown_ml/ is):
#   ./run_crown_breakdown_fss.sh
#   NETWORKS="LAN" ./run_crown_breakdown_fss.sh
#   MODELS="vnncomp_mnist_3layer_relu_256_best" NETWORKS="LAN" ./run_crown_breakdown_fss.sh
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

BIN="./build/benchmark-crown-breakdown"
EPS="${CROWN_EPS:-0.015}"
THREADS="${THREADS:-4}"                    # OMP_NUM_THREADS for server/client
IP_ADDRESS="127.0.0.1"
DATA_BASE="shark_crown_ml/crown_mpc_data"  # crowntest reads data from here (fixed)
OUT_ROOT="crown-results/breakdown/fss_2pc/signdecomp"

# ==================== Models ====================
# Format: "num_layers hidden_dim input_dim output_dim short_name"
declare -A MODEL_CONFIGS
MODEL_CONFIGS["vnncomp_mnist_3layer_relu_256_best"]="3 256 784 10 mnist_3layer_256"   # 2x[256]
MODEL_CONFIGS["vnncomp_mnist_5layer_relu_256_best"]="5 256 784 10 mnist_5layer_256"   # 4x[256]
MODEL_CONFIGS["vnncomp_mnist_7layer_relu_256_best"]="7 256 784 10 mnist_7layer_256"   # 6x[256]
MODELS="${MODELS:-vnncomp_mnist_3layer_relu_256_best vnncomp_mnist_7layer_relu_256_best}"

# ==================== Networks (one-way delay, rate) ====================
declare -A NETWORK_CONFIGS
NETWORK_CONFIGS["LAN"]="0.05ms 10Gbit"
NETWORK_CONFIGS["WAN_1ms_1Gbps"]="1ms 1Gbit"
NETWORK_CONFIGS["WAN_10ms_500Mbps"]="10ms 500Mbit"
NETWORK_CONFIGS["WAN_40ms_600Mbps"]="20ms 600Mbit"
NETWORKS="${NETWORKS:-LAN WAN_1ms_1Gbps}"

if [ "$(id -u)" = 0 ]; then SUDO=""; else SUDO="sudo"; fi
command -v tc > /dev/null || { echo "ERROR: 'tc' not found (install iproute2)"; exit 1; }
[ -x "$BIN" ] || { echo "ERROR: $BIN not found. Build it: cd build && cmake .. && make benchmark-crown-breakdown"; exit 1; }

setup_network() {
    local p=(${NETWORK_CONFIGS[$1]})
    $SUDO tc qdisc del dev lo root 2>/dev/null || true
    $SUDO tc qdisc add dev lo root netem delay "${p[0]}" rate "${p[1]}" \
        || { echo "ERROR: tc netem failed (needs root / NET_ADMIN)"; exit 1; }
    echo "  network $1: delay ${p[0]} (one-way), rate ${p[1]}"
}
cleanup_network() { $SUDO tc qdisc del dev lo root 2>/dev/null || true; }
cleanup() { cleanup_network; pkill -f "benchmark-crown-breakdown" 2>/dev/null || true; }
trap cleanup EXIT

for net in $NETWORKS; do [ -n "${NETWORK_CONFIGS[$net]}" ] || { echo "ERROR: unknown network '$net'"; exit 1; }; done
for m in $MODELS; do [ -n "${MODEL_CONFIGS[$m]}" ] || { echo "ERROR: unknown model '$m'"; exit 1; }; done

for MODEL in $MODELS; do
    c=(${MODEL_CONFIGS[$MODEL]})
    NUM_LAYERS=${c[0]}; HIDDEN=${c[1]}; IN_DIM=${c[2]}; OUT_DIM=${c[3]}; SHORT=${c[4]}

    # one fixed input per model: first data line of its batch_config.txt (CRLF-safe)
    QUERY="$(tr -d '\r' < "$DATA_BASE/$MODEL/batch_config.txt" | grep -v '^#' | grep -m1 ',')"
    IFS=, read -r IMAGE_ID TRUE_LABEL TARGET_LABEL <<< "$QUERY"
    ARGS="--model=$MODEL --num_layers=$NUM_LAYERS --hidden_dim=$HIDDEN --input_dim=$IN_DIM --output_dim=$OUT_DIM --eps=$EPS --true_label=$TRUE_LABEL --target_label=$TARGET_LABEL --image_id=$IMAGE_ID"

    MDIR="$OUT_ROOT/$SHORT"
    mkdir -p "$MDIR"
    echo "========================================"
    echo "Model: $MODEL ($SHORT), input: image $IMAGE_ID, true $TRUE_LABEL, target $TARGET_LABEL, eps $EPS"
    echo "========================================"

    # ---- dealer: key generation (offline, not timed here) ----
    cleanup_network
    echo "[dealer] generating keys (server.dat / client.dat) ..."
    SECONDS=0
    $BIN 2 $ARGS > "$MDIR/dealer.txt" 2>&1 || { echo "ERROR: dealer failed"; tail -5 "$MDIR/dealer.txt"; exit 1; }
    echo "[dealer] done in ${SECONDS}s, keys: $(du -ch server.dat client.dat | tail -1 | cut -f1)"

    for NET in $NETWORKS; do
        OUT="$MDIR/$NET"
        mkdir -p "$OUT"
        echo "--- $SHORT / $NET -> $OUT"
        setup_network "$NET"
        SECONDS=0
        OMP_NUM_THREADS=$THREADS $BIN 0 $IP_ADDRESS $ARGS > "$OUT/server.txt" 2>&1 &
        SP=$!
        sleep 2
        OMP_NUM_THREADS=$THREADS $BIN 1 $IP_ADDRESS $ARGS > "$OUT/client.txt" 2>&1
        wait $SP
        cleanup_network
        echo "  [online run] done in ${SECONDS}s"

        # ---- breakdown.csv from "BREAKDOWN,<category>,<seconds>,<MB>" (server) ----
        awk -F, '
            /^BREAKDOWN,/ { n++; cat[n] = $2; t[n] = $3; mb[n] = $4; if ($2 == "Total") tot = $3 }
            END {
                print "category,time_s,MB_sent_recv,share_pct"
                for (i = 1; i <= n; i++)
                    printf "%s,%s,%s,%.1f\n", cat[i], t[i], mb[i], (tot > 0 ? 100 * t[i] / tot : 0)
            }' "$OUT/server.txt" > "$OUT/breakdown.csv"

        NP=(${NETWORK_CONFIGS[$NET]})
        cat > "$OUT/config.txt" <<EOF
date:          $(date '+%Y-%m-%d %H:%M:%S')
protocol:      FSS (SHARK), 2PC + dealer; online phase only (keys from dealer)
strategy:      SignDecomp-style CROWN (crowntest.cpp), profiled: crowntest_breakdown.cpp
model:         $MODEL ($SHORT), layers $NUM_LAYERS, hidden $HIDDEN
input:         image $IMAGE_ID, true label $TRUE_LABEL, target label $TARGET_LABEL, eps $EPS
network:       $NET (tc netem on lo: delay ${NP[0]} one-way, rate ${NP[1]})
threads:       OMP_NUM_THREADS=$THREADS
binary:        $BIN
categories:    Comparison = drelu, Selection = select, Reciprocal = LUT + 3 Newton + num*inv (incl. its ars),
               Truncation = ars outside the reciprocal,
               Linear = Total - others; MB = bytes sent + received by the server
EOF
        grep -E "RAW LB|MPC LB|MPC UB" "$OUT/server.txt" | sed 's/^/  /'
        sed "s/,/\t/g; s/^/  /" "$OUT/breakdown.csv"
    done
done
echo "Done. Results in $OUT_ROOT/"
