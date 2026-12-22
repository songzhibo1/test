#!/bin/bash
# ============================================================
# Same as run_crown_breakdown.sh, but with the dual-norm absolute value
# vectorized (Programs/Source/crown/crown_elemwise_absvec.mpc).
#
# Results:
#   crown-results-breakdown/semi2k-online_2pc/crown_elemwise_absvec/<model>/<network>/
#
# All options of run_crown_breakdown.sh work here, e.g.
#   NETWORKS="LAN" ./run_crown_breakdown_absvec.sh
# ============================================================
cd "$(dirname "$0")"
PROGRAM_BASE=crown_elemwise_absvec STRATEGY=crown_elemwise_absvec exec ./run_crown_breakdown.sh "$@"
