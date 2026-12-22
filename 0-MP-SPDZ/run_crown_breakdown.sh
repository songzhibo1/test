#!/bin/bash
set -e

# ============================================================
# CROWN online cost breakdown (Semi2k, OblivSelect = crown_elemwise)
#
# For each model x network: one fixed input, online phase only (-F),
# per-category time / MB / rounds from crown_elemwise_prof.mpc timers.
#
# Output layout (parallel to crown-results/):
#   crown-results-breakdown/<protocol>/<strategy>/<model>/<network>/
#       log.txt         full MP-SPDZ -v output (party 0)
#       breakdown.csv   category,time_s,MB_p0,rounds,share_pct
#       config.txt      model, input, network, compile command, version
#
# Usage:
#   ./run_crown_breakdown.sh                       # default models x networks
#   MODELS="mnist_3layer_256" NETWORKS="LAN" ./run_crown_breakdown.sh
#   CROWN_EPS=0.015 CROWN_DATA_BASE=/path/to/crown_mpc_data ./run_crown_breakdown.sh
#
# Needs: semi2k-party.x and Fake-Offline.x built with RING_SIZE >= 192,
#        sudo for tc netem on loopback.
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# ==================== Fixed settings ====================
PROTOCOL_DIR="semi2k-online_2pc"          # protocol (Semi2k, online only, 2 parties)
# Program variant (run_crown_breakdown_absvec.sh sets these):
#   crown_elemwise_prof   -> results under .../crown_elemwise/
#   crown_elemwise_absvec -> results under .../crown_elemwise_absvec/
PROGRAM_BASE="${PROGRAM_BASE:-crown_elemwise_prof}"
STRATEGY="${STRATEGY:-crown_elemwise}"    # strategy folder (OblivSelect)
MPC_SOURCE="crown/${PROGRAM_BASE}"
RING="${RING:-192}"
N_PARTIES=2
EPS="${CROWN_EPS:-0.015}"
CROWN_DATA_BASE="${CROWN_DATA_BASE:-/usr/src/crown/shark_sh/shark_crown_ml/crown_mpc_data}"
FAKE_PREP_SIZE="${FAKE_PREP_SIZE:-1000000}"   # small is fine: -F reuses data, online timing unaffected
OUT_ROOT="crown-results-breakdown/${PROTOCOL_DIR}/${STRATEGY}"
TMPD="crown-results-breakdown/.tmp"; mkdir -p "$TMPD"   # compile / Fake-Offline logs

# ==================== Models ====================
# Format: num_layers hidden_dim input_dim output_dim data_folder
declare -A CONFIGS
CONFIGS["mnist_3layer_256"]="3 256 784 10 vnncomp_mnist_3layer_relu_256_best"   # 2x[256]
CONFIGS["mnist_5layer_256"]="5 256 784 10 vnncomp_mnist_5layer_relu_256_best"   # 4x[256]
CONFIGS["mnist_7layer_256"]="7 256 784 10 vnncomp_mnist_7layer_relu_256_best"   # 6x[256]
MODELS="${MODELS:-mnist_3layer_256 mnist_7layer_256}"

# ==================== Networks (one-way delay, rate) ====================
declare -A NETWORK_CONFIGS
NETWORK_CONFIGS["LAN"]="0.05ms 10Gbit"
NETWORK_CONFIGS["WAN_1ms_1Gbps"]="1ms 1Gbit"
NETWORK_CONFIGS["WAN_10ms_500Mbps"]="10ms 500Mbit"
NETWORK_CONFIGS["WAN_40ms_600Mbps"]="20ms 600Mbit"
NETWORKS="${NETWORKS:-LAN WAN_1ms_1Gbps}"

# sudo only if needed (root in Docker usually has no sudo)
if [ "$(id -u)" = 0 ]; then SUDO=""; else SUDO="sudo"; fi
command -v tc > /dev/null || { echo "ERROR: 'tc' not found (install iproute2); netem is needed for LAN/WAN"; exit 1; }

setup_network() {
    local p=(${NETWORK_CONFIGS[$1]})
    $SUDO tc qdisc del dev lo root 2>/dev/null || true
    $SUDO tc qdisc add dev lo root netem delay "${p[0]}" rate "${p[1]}" \
        || { echo "ERROR: tc netem failed (needs root / NET_ADMIN, e.g. docker run --cap-add=NET_ADMIN)"; exit 1; }
    echo "  network $1: delay ${p[0]} (one-way), rate ${p[1]}"
}
cleanup_network() { $SUDO tc qdisc del dev lo root 2>/dev/null || true; }
trap cleanup_network EXIT

for net in $NETWORKS; do
    [ -n "${NETWORK_CONFIGS[$net]}" ] || { echo "ERROR: unknown network '$net'"; exit 1; }
done
for m in $MODELS; do
    [ -n "${CONFIGS[$m]}" ] || { echo "ERROR: unknown model '$m'"; exit 1; }
done

SPDZ_VERSION="$(grep -m1 '^## ' CHANGELOG.md 2>/dev/null | sed 's/^## //')"

for MODEL in $MODELS; do
    c=(${CONFIGS[$MODEL]})
    NUM_LAYERS=${c[0]}; HIDDEN=${c[1]}; IN_DIM=${c[2]}; OUT_DIM=${c[3]}; DATA_FOLDER=${c[4]}
    LAYER_DIMS="$IN_DIM"
    for ((i=0; i<NUM_LAYERS-1; i++)); do LAYER_DIMS="$LAYER_DIMS $HIDDEN"; done
    LAYER_DIMS="$LAYER_DIMS $OUT_DIM"

    # ---- one fixed input per model: first data line of its batch_config.txt ----
    BATCH_CFG="${CROWN_DATA_BASE}/${DATA_FOLDER}/batch_config.txt"
    QUERY="$(tr -d '\r' < "$BATCH_CFG" | grep -v '^#' | grep -m1 ',')"   # tolerate CRLF files
    IFS=, read -r IMAGE_ID TRUE_LABEL TARGET_LABEL <<< "$QUERY"
    WEIGHTS_FILE="${CROWN_DATA_BASE}/${DATA_FOLDER}/weights/weights.dat"
    INPUT_FILE="${CROWN_DATA_BASE}/${DATA_FOLDER}/images/${IMAGE_ID}.bin"

    echo "========================================"
    echo "Model: $MODEL ($DATA_FOLDER), dims: $LAYER_DIMS"
    echo "Input: image $IMAGE_ID, true $TRUE_LABEL, target $TARGET_LABEL, eps $EPS"
    echo "========================================"

    # ---- prepare data, compile, fake preprocessing (once per model) ----
    python3 Programs/Source/crown/crown_prepare_data.py \
        --weights-file "$WEIGHTS_FILE" --input-file "$INPUT_FILE" \
        --layer-dims $LAYER_DIMS --eps "$EPS" \
        --true-label "$TRUE_LABEL" --target-label "$TARGET_LABEL" \
        --num-parties "$N_PARTIES" --output-dir Player-Data

    COMPILE_CMD="./compile.py -R $RING $MPC_SOURCE $NUM_LAYERS $LAYER_DIMS"
    echo "[compile] $COMPILE_CMD  (may take a few minutes)"
    SECONDS=0
    python3 $COMPILE_CMD > "$TMPD/compile.txt" 2>&1 || { cat "$TMPD/compile.txt"; exit 1; }
    PROGRAM_NAME="${PROGRAM_BASE}-${NUM_LAYERS}"
    for d in $LAYER_DIMS; do PROGRAM_NAME="${PROGRAM_NAME}-${d}"; done

    echo "[compile] done in ${SECONDS}s"
    echo "[fake preprocessing] Fake-Offline.x -> Player-Data/ (not timed; can take minutes and several GB)"
    SECONDS=0
    df -h . | tail -1 | awk '{print "  disk free: " $4}'
    ./Fake-Offline.x "$N_PARTIES" --default "$FAKE_PREP_SIZE" --program "$PROGRAM_NAME" \
        > "$TMPD/fake_offline.txt" 2>&1 \
        || { echo "ERROR: Fake-Offline.x failed (disk full?):"; tail -5 "$TMPD/fake_offline.txt"; exit 1; }
    echo "[fake preprocessing] done in ${SECONDS}s, $(du -sh Player-Data | cut -f1) in Player-Data/"

    for NET in $NETWORKS; do
        OUT="${OUT_ROOT}/${MODEL}/${NET}"
        mkdir -p "$OUT"
        echo "--- $MODEL / $NET -> $OUT"
        setup_network "$NET"

        echo "  [online run] semi2k -F -v ... (log: $OUT/log.txt)"
        SECONDS=0
        bash Scripts/semi2k.sh "$PROGRAM_NAME" -F -v > "$OUT/log.txt" 2>&1
        echo "  [online run] done in ${SECONDS}s"
        cleanup_network

        # ---- breakdown.csv from "TimeN = s seconds (MB MB, R rounds)" ----
        awk '
            BEGIN { n[1]="Linear"; n[2]="Comparison"; n[3]="Reciprocal"; n[4]="Selection"; n[5]="Abs"; n[6]="  Abs: comparison"; n[7]="  Abs: selection"; n[9]="Total" }
            /^Time[0-9]+ = / {
                id = substr($1, 5) + 0
                if (!(id in n) || (id in t)) next
                t[id] = $3; mb[id] = substr($5, 2); r[id] = $7
            }
            END {
                print "category,time_s,MB_p0,rounds,share_pct"
                for (i = 1; i <= 5; i++) sum += t[i]
                for (i = 1; i <= 5; i++)
                    printf "%s,%s,%s,%s,%.1f\n", n[i], t[i], mb[i], r[i], 100 * t[i] / sum
                for (i = 6; i <= 7; i++) if (i in t)    # sub-items of Abs (not added to Total)
                    printf "%s,%s,%s,%s,%.1f\n", n[i], t[i], mb[i], r[i], 100 * t[i] / sum
                printf "%s,%s,%s,%s,100.0\n", n[9], t[9], mb[9], r[9]
            }' "$OUT/log.txt" > "$OUT/breakdown.csv"

        NP=(${NETWORK_CONFIGS[$NET]})
        cat > "$OUT/config.txt" <<EOF
date:          $(date '+%Y-%m-%d %H:%M:%S')
protocol:      Semi2k (semi-honest, 2 parties), online only (-F, fake preprocessing)
strategy:      OblivSelect ($STRATEGY), program: ${PROGRAM_BASE}.mpc
model:         $MODEL ($DATA_FOLDER), dims: $LAYER_DIMS
input:         image $IMAGE_ID, true label $TRUE_LABEL, target label $TARGET_LABEL, eps $EPS
network:       $NET (tc netem on lo: delay ${NP[0]} one-way, rate ${NP[1]})
compile:       $COMPILE_CMD
program:       $PROGRAM_NAME
mp-spdz:       ${SPDZ_VERSION:-unknown}
timers:        1 Linear, 2 Comparison, 3 Reciprocal, 4 Selection, 5 Abs (6 abs-cmp, 7 abs-sel inside 5), 9 Total
EOF
        grep -E "MPC LB|MPC UB|Spent .* online phase|Global data sent" "$OUT/log.txt" | sed 's/^/  /'
        sed "s/,/\t/g; s/^/  /" "$OUT/breakdown.csv"
    done
done

python3 crown-results-breakdown/crown_breakdown_summary.py "$OUT_ROOT" || true
echo "Done. Results in $OUT_ROOT/"
