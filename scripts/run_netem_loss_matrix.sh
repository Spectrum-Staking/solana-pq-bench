#!/usr/bin/env bash
# Packet-Loss & Slot-Slippage Matrix for solana-pq-bench
# Run on a Linux VM (requires root / CAP_NET_ADMIN for tc netem).
#
# Key methodology controls:
#   1. UDP-only scoping (UDP_ONLY=1, default): attaches a 3-band `prio` qdisc and routes ONLY
#      UDP/QUIC traffic (IP protocol 17, excluding DNS port 53) through `netem`, keeping TCP
#      JSON-RPC observation (`getSlot`, `getLatestBlockhash`, `getSignatureStatuses`) fast and
#      preventing artificial blockhash-expiry artifacts.
#   2. Explicit directionality (NETEM_MODE=egress|symmetric):
#      - egress (default): impairs client->TPU uploads (+DELAY_MS added to RTT, upload loss).
#      - symmetric: also mirrors UDP impairment onto `ifb0` ingress (+2*DELAY_MS added to RTT,
#        impairing both client->TPU uploads and TPU->client QUIC ACKs).
#   3. Interleaved counterbalanced waves (SCHEDULE=interleaved, default): submits ed25519-v1,
#      pq1-v2, and pq2-v2 round-robin in blockhash-bounded sub-waves (MAX_WAVE_TXS=180).
#
# Full 24,000-tx 8-cell matrix (0/55ms x 0/1/2/5% loss, N=1,000/profile/cell):
#   sudo IFACE=eth0 \
#     TREASURY=./bench-treasury.json \
#     STAKED_ID=./validator-identity.json \
#     ./scripts/run_netem_loss_matrix.sh
#
# Quick smoke sweep at a single delay (e.g. 55ms, 30 txs/profile):
#   sudo IFACE=eth0 COUNT=30 DELAY_MS=55 LOSS_LEVELS="0 1 2 5" \
#     TREASURY=./bench-treasury.json \
#     ./scripts/run_netem_loss_matrix.sh

set -euo pipefail

BIN="${BIN:-./target/release/solana-pq-bench}"
IFACE="${IFACE:-eth0}"
IFB_DEV="${IFB_DEV:-ifb0}"
RPC="${RPC:-http://45.152.160.7:8899/}"
TREASURY="${TREASURY:-}"
STAKED_ID="${STAKED_ID:-}"
TPU_ADDR="${TPU_ADDR:-}"
WAIT_PINNED="${WAIT_PINNED:-0}"
COUNT="${COUNT:-1000}"
WORKERS="${WORKERS:-4}"
INTERVAL_MS="${INTERVAL_MS:-50}"
SCHEDULE="${SCHEDULE:-interleaved}"
MAX_WAVE_TXS="${MAX_WAVE_TXS:-180}"
PREWARM_QUIC="${PREWARM_QUIC:-true}"
QUIC_STREAM_TIMEOUT_MS="${QUIC_STREAM_TIMEOUT_MS:-2500}"
BASE_RTT_SPLIT_MS="${BASE_RTT_SPLIT_MS:-50}"

# Directionality & protocol scoping
UDP_ONLY="${UDP_ONLY:-1}"
NETEM_MODE="${NETEM_MODE:-egress}" # "egress" or "symmetric"

if [[ -n "${DELAY_MS:-}" ]]; then
  DELAY_LEVELS="${DELAY_LEVELS:-$DELAY_MS}"
else
  DELAY_LEVELS="${DELAY_LEVELS:-0 55}"
fi
LOSS_LEVELS="${LOSS_LEVELS:-0 1 2 5}"
OUT_DIR="${OUT_DIR:-results/netem_$(date +%Y%m%d_%H%M%S)}"

# Fixed worker seed so all matrix cells reuse the same pre-funded worker accounts
WORKER_SEED_HEX="${WORKER_SEED_HEX:-$(openssl rand -hex 32)}"

if [[ ! -x "$BIN" ]]; then
  echo "ERROR: binary not found or not executable at $BIN (run: cargo build --release)" >&2
  exit 1
fi

if [[ -z "$TREASURY" ]]; then
  echo "ERROR: set TREASURY=/path/to/bench-treasury-ed25519.json (funded from your validator account)" >&2
  exit 1
fi

if [[ "$NETEM_MODE" != "egress" && "$NETEM_MODE" != "symmetric" ]]; then
  echo "ERROR: NETEM_MODE must be 'egress' or 'symmetric' (got '$NETEM_MODE')" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

clear_netem() {
  tc qdisc del dev "$IFACE" root 2>/dev/null || true
  tc qdisc del dev "$IFACE" ingress 2>/dev/null || true
  if ip link show "$IFB_DEV" >/dev/null 2>&1; then
    tc qdisc del dev "$IFB_DEV" root 2>/dev/null || true
  fi
}

cleanup() {
  echo "Cleaning up tc netem qdiscs on ${IFACE} (and ${IFB_DEV} if active)..."
  clear_netem
  if [[ "$NETEM_MODE" == "symmetric" ]] && ip link show "$IFB_DEV" >/dev/null 2>&1; then
    ip link set dev "$IFB_DEV" down 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

attach_dev_netem() {
  local dev="$1"
  local delay="$2"
  local loss="$3"

  local netem_args=()
  if [[ "$delay" != "0" && "$delay" != "0.0" ]]; then
    netem_args+=(delay "${delay}ms")
  fi
  if [[ "$loss" != "0" && "$loss" != "0.0" ]]; then
    netem_args+=(loss "${loss}%")
  fi

  # No impairment needed at 0ms / 0% loss
  if [[ ${#netem_args[@]} -eq 0 ]]; then
    return 0
  fi

  if [[ "$UDP_ONLY" == "1" ]]; then
    tc qdisc add dev "$dev" root handle 1: prio bands 3
    tc qdisc add dev "$dev" parent 1:3 handle 30: netem "${netem_args[@]}"
    # Keep DNS (UDP 53) unimpaired in band 1:1
    tc filter add dev "$dev" protocol ip parent 1:0 prio 1 u32 \
      match ip protocol 17 0xff match ip dport 53 0xffff flowid 1:1
    tc filter add dev "$dev" protocol ip parent 1:0 prio 2 u32 \
      match ip protocol 17 0xff match ip sport 53 0xffff flowid 1:1
    # Route all other IPv4 & IPv6 UDP (100% of QUIC TPU traffic) through band 1:3 netem
    tc filter add dev "$dev" protocol ip parent 1:0 prio 10 u32 \
      match ip protocol 17 0xff flowid 1:3
    tc filter add dev "$dev" protocol ipv6 parent 1:0 prio 11 u32 \
      match ip6 nxt 17 0xff flowid 1:3 2>/dev/null || true
  else
    tc qdisc add dev "$dev" root netem "${netem_args[@]}"
  fi
}

apply_cell_netem() {
  local delay="$1"
  local loss="$2"
  clear_netem

  if [[ "$delay" == "0" || "$delay" == "0.0" ]] && [[ "$loss" == "0" || "$loss" == "0.0" ]]; then
    return 0
  fi

  attach_dev_netem "$IFACE" "$delay" "$loss"

  if [[ "$NETEM_MODE" == "symmetric" ]]; then
    modprobe ifb numifbs=1 2>/dev/null || true
    if ! ip link show "$IFB_DEV" >/dev/null 2>&1; then
      ip link add "$IFB_DEV" type ifb
    fi
    ip link set dev "$IFB_DEV" up

    tc qdisc add dev "$IFACE" handle ffff: ingress
    if [[ "$UDP_ONLY" == "1" ]]; then
      tc filter add dev "$IFACE" parent ffff: protocol ip prio 10 u32 \
        match ip protocol 17 0xff action mirred egress redirect dev "$IFB_DEV"
      tc filter add dev "$IFACE" parent ffff: protocol ipv6 prio 11 u32 \
        match ip6 nxt 17 0xff action mirred egress redirect dev "$IFB_DEV" 2>/dev/null || true
    else
      tc filter add dev "$IFACE" parent ffff: protocol all prio 10 u32 \
        match u32 0 0 action mirred egress redirect dev "$IFB_DEV"
    fi
    attach_dev_netem "$IFB_DEV" "$delay" "$loss"
  fi
}

echo "=== solana-pq-bench Linux netem Loss Matrix ==="
echo "Interface:    $IFACE (UDP_ONLY=${UDP_ONLY}, NETEM_MODE=${NETEM_MODE})"
echo "Delay sweep:  $DELAY_LEVELS ms (${NETEM_MODE}: egress=+1x RTT, symmetric=+2x RTT)"
echo "Loss sweep:   $LOSS_LEVELS %"
echo "Schedule:     $SCHEDULE (count=${COUNT}/profile, max_wave_txs=${MAX_WAVE_TXS}, interval=${INTERVAL_MS}ms)"
echo "Prewarm QUIC: $PREWARM_QUIC (stream timeout ${QUIC_STREAM_TIMEOUT_MS}ms)"
echo "RPC:          $RPC"
echo "TPU Addr:     ${TPU_ADDR:-dynamic leader schedule}"
echo "SWQoS ID:     ${STAKED_ID:-unstaked ephemeral}"
echo "Output Dir:   $OUT_DIR"
echo "Worker Seed:  $WORKER_SEED_HEX"

# Ensure clean interface before initial funding & topology discovery
clear_netem

for delay in $DELAY_LEVELS; do
  if [[ "$NETEM_MODE" == "symmetric" ]]; then
    added_rtt=$((delay * 2))
  else
    added_rtt=$((delay))
  fi
  rtt_split=$((BASE_RTT_SPLIT_MS + added_rtt))

  for loss in $LOSS_LEVELS; do
    tag="mode-${NETEM_MODE}-delay-${delay}ms-rttplus-${added_rtt}ms-loss-${loss}pct"
    echo ""
    echo ">>> Cell [${tag}]: applying netem on ${IFACE} (added RTT ~+${added_rtt}ms, loss ${loss}%, RTT split ${rtt_split}ms)"
    apply_cell_netem "$delay" "$loss"

    cmd=(
      "$BIN" bench-net
      --rpc "$RPC"
      --transport quic
      --treasury "$TREASURY"
      --worker-seed-hex "$WORKER_SEED_HEX"
      --count "$COUNT"
      --workers "$WORKERS"
      --interval-ms "$INTERVAL_MS"
      --schedule "$SCHEDULE"
      --max-wave-txs "$MAX_WAVE_TXS"
      --prewarm-quic "$PREWARM_QUIC"
      --quic-stream-timeout-ms "$QUIC_STREAM_TIMEOUT_MS"
      --rtt-split-ms "$rtt_split"
      --tag "$tag"
      --json "${OUT_DIR}/${tag}.json"
      --csv "${OUT_DIR}/${tag}.csv"
    )

    if [[ -n "$STAKED_ID" ]]; then
      cmd+=(--staked-identity "$STAKED_ID")
    fi
    if [[ -n "$TPU_ADDR" ]]; then
      cmd+=(--tpu-addr "$TPU_ADDR")
      if [[ "$WAIT_PINNED" == "1" ]]; then
        cmd+=(--wait-for-pinned-leader)
      fi
    fi

    "${cmd[@]}"
  done
done

# Combine all per-tx CSV files into a single master CSV for charting
first_csv="$(ls "${OUT_DIR}"/mode-*.csv | head -n 1)"
head -n 1 "$first_csv" > "${OUT_DIR}/combined.csv"
for f in "${OUT_DIR}"/mode-*.csv; do
  tail -n +2 "$f" >> "${OUT_DIR}/combined.csv"
done

echo ""
echo "Matrix complete! Combined CSV: ${OUT_DIR}/combined.csv"
