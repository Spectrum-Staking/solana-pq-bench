# `solana-pq-bench`

Standalone Rust CLI & validator/transport benchmark suite for **Solana Post-Quantum Transaction V2 (`SIMD-0759` `ML-DSA-44` + `SIMD-0742` `8,192 B` limits)** on **Alpenglow `5.0.0-alpha.2`**.

> **Scope Boundary:** Benchmarks **Track 1** (`SIMD-0759` V2 typed-signature transactions + `SIMD-0742` 8 KiB wire limits + 32 KiB FEC-set packing). Does **not** include `SIMD-0772` / Quantumglow consensus finality votes.

## Build (macOS or Linux VM)

Requires Rust `>= 1.98.1` (pinned in `rust-toolchain.toml`, uses pure-Rust `rustls` — no system OpenSSL needed):

```bash
cargo test
cargo build --release
```

## Subcommands

### 1. `keygen` — Seed-Derived `ML-DSA-44` Keypair (JS SDK Interoperable)
```bash
./target/release/solana-pq-bench keygen --out pq-payer.json
# Deterministic seed (matches @solana/web3.js@experimental MlDsa44Keypair.fromSeed):
./target/release/solana-pq-bench keygen --seed-hex 000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f
```

### 2. `inspect-tx` — Zero-Copy Wire Decode & Off-Chain PDA/Sig Verification
Zero setup — inspects the live Community Cluster `ML-DSA-44` V2 transaction (`56c26f7b...`) and checks cluster health:
```bash
./target/release/solana-pq-bench inspect-tx --demo
```

### 3. `bench-cpu` — Offline Agave-Native `SigVerify`, Cost-Model & FEC-Set Benchmark
```bash
./target/release/solana-pq-bench bench-cpu --iterations 10000 --json results/cpu_bench.json --csv results/cpu_bench.csv
```

### 4. `fund` & `transfer-v2` — Live V2 Transactions (`pure-pq`, `mixed`, `dual-pq`)
**Validator Key Safety:** Transfer a small budget (e.g., `1–2 SOL`) from your validator account to a dedicated ephemeral `bench-treasury.json` Ed25519 keypair, and use that treasury for all funding/benchmark commands:
```bash
# Fund PQ accounts from your bench treasury (Community Cluster)
./target/release/solana-pq-bench fund \
  --rpc http://45.152.160.7:8899/ \
  --from-ed25519 ./bench-treasury.json \
  --to ./pq-payer.json --to ./pq-sender.json \
  --sol 0.05

# Send a 1-signer ML-DSA-44 V2 tx (~3.9 KiB)
./target/release/solana-pq-bench transfer-v2 \
  --rpc http://45.152.160.7:8899/ \
  --mode pure-pq --payer ./pq-payer.json

# Send a 2-signer ML-DSA-44 V2 tx (~7.7 KiB — max under SIMD-0742)
./target/release/solana-pq-bench transfer-v2 \
  --rpc http://45.152.160.7:8899/ \
  --mode dual-pq --payer ./pq-payer.json --sender ./pq-sender.json
```

### 5. `bench-net` — Direct TPU QUIC (with SWQoS) & RPC Benchmark
By default, `bench-net` interleaves `ed25519-v1`, `pq1-v2`, and `pq2-v2` round-robin (with Latin-square order rotation) inside blockhash-bounded sub-waves (`--schedule interleaved --max-wave-txs 180`), pre-warms upcoming scheduled leader QUIC connections (`--prewarm-quic true`), enforces a `2,500 ms` per-stream write timeout (`--quic-stream-timeout-ms 2500`), and reports raw vs. warm-connection drop rates, unconditional 4-slot window misses, and RTT-stratified breakdowns (`--rtt-split-ms 50`).

**Community Cluster — Direct TPU QUIC with Staked Validator SWQoS:**
```bash
./target/release/solana-pq-bench bench-net \
  --rpc http://45.152.160.7:8899/ \
  --transport quic \
  --staked-identity /path/to/staked-identity.json \
  --treasury ./bench-treasury.json \
  --count 200 --workers 4 --interval-ms 50 \
  --schedule interleaved --max-wave-txs 180 \
  --json results/community_quic_swqos.json \
  --csv results/community_quic_swqos.csv
```

**Pin to Spectrum Staking's TPU QUIC (`151.123.187.52:8002`) during its leader slots:**
```bash
./target/release/solana-pq-bench bench-net \
  --rpc http://45.152.160.7:8899/ \
  --transport quic \
  --tpu-addr 151.123.187.52:8002 \
  --wait-for-pinned-leader \
  --staked-identity /path/to/staked-identity.json \
  --treasury ./bench-treasury.json \
  --count 20 --json results/spectrum_pinned.json
```

**EdgeNet Comparison (Zero-Setup Airdrop over RPC):**
```bash
./target/release/solana-pq-bench bench-net \
  --rpc https://edgenet.solana.com \
  --transport rpc \
  --count 15 --workers 2 \
  --json results/edgenet_rpc.json
```

### Linux VM `tc netem` Packet-Loss Matrix (UDP-Scoped Egress or Symmetric Two-Way)
On your Linux test VM (`UDP_ONLY=1` scopes `netem` strictly to UDP/QUIC while keeping TCP RPC `getSlot` unimpaired):
```bash
# Full 24,000-tx 8-cell matrix (0/55ms x 0/1/2/5% loss, egress-only +55ms added RTT):
sudo IFACE=eth0 \
  TREASURY=./bench-treasury.json \
  STAKED_ID=/path/to/staked-identity.json \
  ./scripts/run_netem_loss_matrix.sh

# Symmetric two-way UDP impairment via ifb0 (+110ms RTT at DELAY_MS=55, upload + ACK loss):
sudo IFACE=eth0 NETEM_MODE=symmetric \
  TREASURY=./bench-treasury.json \
  STAKED_ID=/path/to/staked-identity.json \
  ./scripts/run_netem_loss_matrix.sh
```
