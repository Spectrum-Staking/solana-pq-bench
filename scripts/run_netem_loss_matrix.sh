#!/usr/bin/env bash
# Transatlantic Packet-Loss & Slot-Slippage Matrix for solana-pq-bench
# Run on a Linux VM (requires root / CAP_NET_ADMIN for tc netem).
#
# Example:
#   sudo IFACE=eth0 \
#     TREASURY=./bench-treasury.json \
#     STAKED_ID=./validator-identity.json \
#     TPU_ADDR=151.123.187.52:8002 \
#     ./scripts/run_netem_loss_matrix.sh

set -euo pipefail

BIN="${BIN:-./target/release/solana-pq-bench}"
IFACE="${IFACE:-eth0}"
RPC="${RPC:-http://45.152.160.7:8899/}"
TREASURY="${TREASURY:-}"
STAKED_ID="${STAKED_ID:-}"
TPU_ADDR="${TPU_ADDR:-}"
WAIT_PINNED="${WAIT_PINNED:-0}"
COUNT="${COUNT:-30}"
WORKERS="${WORKERS:-4}"
INTERVAL_MS="${INTERVAL_MS:-150}"
DELAY_MS="${DELAY_MS:-55}"
LOSS_LEVELS="${LOSS_LEVELS:-0 0.5 1 2}"
OUT_DIR="${OUT_DIR:-results/netem_$(date +%Y%m%d_%H%M%S)}"

# Fixed worker seed so all 4 loss runs reuse the same pre-funded worker accounts
WORKER_SEED_HEX="${WORKER_SEED_HEX:-$(openssl rand -hex 32)}"

if [[ ! -x "$BIN" ]]; then
  echo "ERROR: binary not found or not executable at $BIN (run: cargo build --release)" >&2
  exit 1
fi

if [[ -z "$TREASURY" ]]; then
  echo "ERROR: set TREASURY=/path/to/bench-treasury-ed25519.json (funded from your validator account)" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

cleanup() {
  echo "Cleaning up tc netem qdisc on ${IFACE}..."
  tc qdisc del dev "$IFACE" root 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "=== solana-pq-bench Linux netem Loss Matrix ==="
echo "Interface:   $IFACE (delay ${DELAY_MS}ms one-way / ~$((DELAY_MS * 2))ms RTT)"
echo "Loss sweep:  $LOSS_LEVELS %"
echo "RPC:         $RPC"
echo "TPU Addr:    ${TPU_ADDR:-dynamic leader schedule}"
echo "SWQoS ID:    ${STAKED_ID:-unstaked ephemeral}"
echo "Output Dir:  $OUT_DIR"
echo "Worker Seed: $WORKER_SEED_HEX"

# Pre-fund workers cleanly at 0% loss before applying netem impairment
tc qdisc del dev "$IFACE" root 2>/dev/null || true

for loss in $LOSS_LEVELS; do
  tag="delay-${DELAY_MS}ms-loss-${loss}pct"
  echo ""
  echo ">>> Applying netem on ${IFACE}: delay ${DELAY_MS}ms loss ${loss}% (tag=${tag})"
  tc qdisc del dev "$IFACE" root 2>/dev/null || true
  if [[ "$loss" == "0" || "$loss" == "0.0" ]]; then
    tc qdisc add dev "$IFACE" root netem delay "${DELAY_MS}ms"
  else
    tc qdisc add dev "$IFACE" root netem delay "${DELAY_MS}ms" loss "${loss}%"
  fi

  cmd=(
    "$BIN" bench-net
    --rpc "$RPC"
    --transport quic
    --treasury "$TREASURY"
    --worker-seed-hex "$WORKER_SEED_HEX"
    --count "$COUNT"
    --workers "$WORKERS"
    --interval-ms "$INTERVAL_MS"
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

# Combine all per-tx CSV files into a single master CSV for charting
head -n 1 "$(ls "${OUT_DIR}"/*.csv | head -n 1)" > "${OUT_DIR}/combined.csv"
for f in "${OUT_DIR}"/delay-*.csv; do
  tail -n +2 "$f" >> "${OUT_DIR}/combined.csv"
done

echo ""
echo "Matrix complete! Combined CSV: ${OUT_DIR}/combined.csv"
