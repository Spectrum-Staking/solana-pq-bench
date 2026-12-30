use {
    crate::{
        crypto::{
            derive_indexed_seed, estimated_quic_packets, load_ed25519_keypair, parse_seed_hex,
            txs_per_fec_set,
        },
        quic::{TpuQuicClient, DEFAULT_QUIC_STREAM_TIMEOUT_MS},
        rpc::{classify_client, ClusterNodeInfo, RpcClient, COMMUNITY_RPC_DEFAULT},
        tx::{
            build_batch_fund_legacy_tx, build_dual_pq_v2_transfer, build_pure_pq_v2_transfer,
            build_v1_ed25519_transfer, BuiltTransaction,
        },
    },
    anyhow::{bail, Context, Result},
    clap::{Args, ValueEnum},
    serde::Serialize,
    solana_keypair::Keypair,
    solana_ml_dsa_keypair::{MlDsa44Keypair, SEED_BYTES},
    solana_pubkey::Pubkey,
    solana_signer::Signer,
    std::{
        collections::HashMap,
        net::SocketAddr,
        path::{Path, PathBuf},
        str::FromStr,
        sync::Arc,
        time::{Duration, Instant},
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum TransportMode {
    /// Submit via JSON-RPC sendTransaction (EdgeNet vs. Community Cluster comparison)
    Rpc,
    /// Open Quinn unidirectional QUIC streams directly to leader tpuQuic ports (supports SWQoS)
    Quic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum WaveSchedule {
    /// Interleave all selected profiles round-robin (with Latin-square order rotation) inside each wave
    /// so every profile faces identical scheduled leaders and network paths simultaneously.
    Interleaved,
    /// Run each profile sequentially in separate waves (legacy behavior).
    Sequential,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum NetProfile {
    /// V1 Ed25519 transfer (~215-250 B, 1 QUIC packet)
    Ed25519V1,
    /// V2 1 x ML-DSA-44 transfer (~3.9 KiB, ~4 QUIC packets)
    Pq1V2,
    /// V2 2 x ML-DSA-44 transfer (~7.7 KiB, ~7 QUIC packets)
    Pq2V2,
}

impl NetProfile {
    fn label(self) -> &'static str {
        match self {
            Self::Ed25519V1 => "ed25519-v1",
            Self::Pq1V2 => "pq1-v2",
            Self::Pq2V2 => "pq2-v2",
        }
    }
}

#[derive(Debug, Args)]
pub struct BenchNetArgs {
    /// Target RPC endpoint (used for blockhashes, status polling, leader schedule, and --transport rpc)
    #[arg(long, env = "SOLANA_PQ_RPC", default_value = COMMUNITY_RPC_DEFAULT)]
    pub rpc: String,

    /// Submission transport: direct leader TPU QUIC or JSON-RPC
    #[arg(long, value_enum, default_value_t = TransportMode::Rpc)]
    pub transport: TransportMode,

    /// Optional explicit TPU QUIC SocketAddr (e.g. 151.123.187.52:8002 for Spectrum Staking).
    /// When omitted in --transport quic mode, routes dynamically via getLeaderSchedule + getClusterNodes.
    #[arg(long)]
    pub tpu_addr: Option<SocketAddr>,

    /// Number of upcoming leaders to fan out to in dynamic QUIC routing mode
    #[arg(long, default_value_t = 2)]
    pub fanout: usize,

    /// Optional Ed25519 staked validator identity keypair ([u8; 64] JSON) for TPU QUIC SWQoS client cert
    #[arg(long)]
    pub staked_identity: Option<PathBuf>,

    /// Funded Ed25519 treasury keypair ([u8; 64] JSON) to fund benchmark worker accounts.
    /// If omitted, falls back to requestAirdrop (works on EdgeNet).
    #[arg(long)]
    pub treasury: Option<PathBuf>,

    /// Optional deterministic 32-byte hex seed for worker keypairs so repeated netem matrix runs reuse funded accounts
    #[arg(long)]
    pub worker_seed_hex: Option<String>,

    /// Transaction profiles to benchmark (comma-separated or repeated)
    #[arg(
        long,
        value_enum,
        value_delimiter = ',',
        default_values_t = [NetProfile::Ed25519V1, NetProfile::Pq1V2, NetProfile::Pq2V2]
    )]
    pub profiles: Vec<NetProfile>,

    /// Number of transactions to submit per profile wave
    #[arg(long, default_value_t = 20)]
    pub count: usize,

    /// Independent worker keypair sets to rotate across (reduces account write-lock contention)
    #[arg(long, default_value_t = 4)]
    pub workers: usize,

    /// Pacing interval between consecutive transaction submissions (ms)
    #[arg(long, default_value_t = 150)]
    pub interval_ms: u64,

    /// Inline V1/V2 priority fee in lamports
    #[arg(long, default_value_t = 1_000)]
    pub priority_fee: u64,

    /// Per-transaction confirmation timeout in seconds
    #[arg(long, default_value_t = 15)]
    pub confirm_timeout_secs: u64,

    /// Wave scheduling mode across profiles (interleaved eliminates leader-rotation & order confounding)
    #[arg(long, value_enum, default_value_t = WaveSchedule::Interleaved)]
    pub schedule: WaveSchedule,

    /// Maximum total transactions signed under a single recent_blockhash sub-wave (~9s at 50ms pacing,
    /// staying safely within Alpenglow's 150-slot / 30s blockhash lifetime even for --count 1000)
    #[arg(long, default_value_t = 180)]
    pub max_wave_txs: usize,

    /// Pre-warm pooled TPU QUIC connections to upcoming scheduled leaders before each timed sub-wave
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub prewarm_quic: bool,

    /// Per-stream QUIC open_uni + write_all timeout in milliseconds before evicting a stalled connection
    #[arg(long, default_value_t = DEFAULT_QUIC_STREAM_TIMEOUT_MS)]
    pub quic_stream_timeout_ms: u64,

    /// Measured QUIC RTT threshold (ms) used to stratify Regional (< threshold) vs Remote (>= threshold) leaders
    #[arg(long, default_value_t = 50.0)]
    pub rtt_split_ms: f64,

    /// Skip RPC preflight simulation when --transport rpc is used
    #[arg(long, default_value_t = true)]
    pub skip_preflight: bool,

    /// When --tpu-addr is pinned to a cluster node, wait until one of its leader slots is <= 4 slots away before each wave
    #[arg(long)]
    pub wait_for_pinned_leader: bool,

    /// Optional experiment tag (e.g. "loss-1.0pct-delay-55ms") stored in JSON/CSV outputs
    #[arg(long)]
    pub tag: Option<String>,

    /// Write full per-tx and summary JSON report
    #[arg(long)]
    pub json: Option<PathBuf>,

    /// Write per-tx telemetry CSV
    #[arg(long)]
    pub csv: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TxTelemetryRow {
    pub tag: String,
    pub transport: TransportMode,
    pub swqos_staked: bool,
    pub wave_idx: usize,
    pub profile: String,
    pub seq: usize,
    pub tx_id: String,
    pub wire_bytes: usize,
    pub est_quic_packets: usize,
    pub send_slot: u64,
    pub landed_slot: Option<u64>,
    pub slot_slippage: Option<i64>,
    pub target_tpu: Option<String>,
    pub leader_pubkey: Option<String>,
    pub leader_client_id: Option<String>,
    pub cold_connect: bool,
    pub send_ms: f64,
    pub quic_rtt_ms: Option<f64>,
    pub confirm_ms: Option<f64>,
    pub landed: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfileNetSummary {
    pub profile: String,
    pub submitted: usize,
    pub landed: usize,
    pub drop_rate_pct: f64,
    pub warm_submitted: usize,
    pub warm_landed: usize,
    pub warm_drop_rate_pct: Option<f64>,
    pub cold_connect_count: usize,
    pub wire_bytes: usize,
    pub est_quic_packets: usize,
    pub txs_per_32k_fec_set: f64,
    pub median_quic_rtt_ms: Option<f64>,
    pub confirm_p50_ms: Option<f64>,
    pub confirm_p95_ms: Option<f64>,
    pub confirm_p99_ms: Option<f64>,
    pub slot_slippage_p50: Option<f64>,
    pub slot_slippage_p95: Option<f64>,
    pub slot_slippage_p99: Option<f64>,
    pub slot_slippage_mean: Option<f64>,
    pub landed_within_1_slot_pct: Option<f64>,
    pub landed_within_2_slots_pct: Option<f64>,
    pub spilled_4plus_slots_pct: Option<f64>,
    pub unconditional_4slot_miss_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RttBandSummary {
    pub band: String,
    pub profile: String,
    pub submitted: usize,
    pub landed: usize,
    pub drop_rate_pct: f64,
    pub slot_slippage_mean: Option<f64>,
    pub spilled_4plus_slots_pct: Option<f64>,
    pub unconditional_4slot_miss_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct NetBenchReport {
    pub scope_note: String,
    pub tag: String,
    pub rpc: String,
    pub transport: TransportMode,
    pub schedule: WaveSchedule,
    pub swqos_staked: bool,
    pub swqos_identity: Option<String>,
    pub pinned_tpu_addr: Option<String>,
    pub rtt_split_ms: f64,
    pub summaries: Vec<ProfileNetSummary>,
    pub rtt_band_summaries: Vec<RttBandSummary>,
    pub client_breakdown: HashMap<String, ClientBreakdown>,
    pub transactions: Vec<TxTelemetryRow>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ClientBreakdown {
    pub landed_txs: usize,
    pub mean_slot_slippage: f64,
    pub mean_confirm_ms: f64,
}

struct WorkerSet {
    ed_workers: Vec<Keypair>,
    pq_payers: Vec<MlDsa44Keypair>,
    pq_senders: Vec<MlDsa44Keypair>,
    recipient: Pubkey,
}

struct ClusterTopology {
    nodes_by_pubkey: HashMap<String, ClusterNodeInfo>,
    slot_to_leader: HashMap<u64, String>,
    epoch_start_slot: u64,
}

impl ClusterTopology {
    async fn fetch(rpc: &RpcClient) -> Result<Self> {
        let nodes = rpc.get_cluster_nodes().await.unwrap_or_default();
        let mut nodes_by_pubkey = HashMap::with_capacity(nodes.len());
        for n in nodes {
            nodes_by_pubkey.insert(n.pubkey.clone(), n);
        }

        let epoch_info = rpc.get_epoch_info("processed").await?;
        let epoch_start_slot = epoch_info.absolute_slot.saturating_sub(epoch_info.slot_index);
        let schedule = rpc.get_leader_schedule(None).await.unwrap_or_default();

        let mut slot_to_leader = HashMap::new();
        for (leader, rel_slots) in schedule {
            for rel in rel_slots {
                slot_to_leader.insert(epoch_start_slot + rel, leader.clone());
            }
        }

        Ok(Self {
            nodes_by_pubkey,
            slot_to_leader,
            epoch_start_slot,
        })
    }

    fn leader_for_slot(&self, slot: u64) -> Option<(&str, Option<&ClusterNodeInfo>)> {
        let pk = self.slot_to_leader.get(&slot)?;
        Some((pk.as_str(), self.nodes_by_pubkey.get(pk)))
    }

    fn pubkey_for_tpu_addr(&self, addr: SocketAddr) -> Option<String> {
        let s = addr.to_string();
        self.nodes_by_pubkey
            .values()
            .find(|n| n.tpu_quic.as_deref() == Some(s.as_str()))
            .map(|n| n.pubkey.clone())
    }

    /// Return deduplicated `(tpuQuic SocketAddr, leader_pubkey)` targets for `[slot, slot + 24)`.
    fn upcoming_tpu_targets(&self, current_slot: u64, max_leaders: usize) -> Vec<(SocketAddr, String)> {
        self.upcoming_tpu_targets_window(current_slot, 24, max_leaders)
    }

    /// Return deduplicated `(tpuQuic SocketAddr, leader_pubkey)` targets across `[slot, slot + lookahead_slots)`.
    fn upcoming_tpu_targets_window(
        &self,
        current_slot: u64,
        lookahead_slots: u64,
        max_leaders: usize,
    ) -> Vec<(SocketAddr, String)> {
        let mut targets = Vec::new();
        let mut seen = Vec::new();
        for offset in 0..lookahead_slots {
            if let Some((pk, Some(node))) = self.leader_for_slot(current_slot + offset) {
                if seen.iter().any(|p: &String| p == pk) {
                    continue;
                }
                if let Some(ref tpu_str) = node.tpu_quic {
                    if let Ok(addr) = SocketAddr::from_str(tpu_str) {
                        seen.push(pk.to_string());
                        targets.push((addr, pk.to_string()));
                        if targets.len() >= max_leaders {
                            break;
                        }
                    }
                }
            }
        }
        targets
    }

    fn next_leader_slot_for(&self, leader_pubkey: &str, from_slot: u64) -> Option<u64> {
        let mut best: Option<u64> = None;
        for (&slot, pk) in &self.slot_to_leader {
            if pk == leader_pubkey && slot >= from_slot {
                best = Some(match best {
                    Some(b) => b.min(slot),
                    None => slot,
                });
            }
        }
        best
    }
}

fn build_workers(master_seed: &[u8; SEED_BYTES], n: usize) -> WorkerSet {
    let mut ed_workers = Vec::with_capacity(n);
    let mut pq_payers = Vec::with_capacity(n);
    let mut pq_senders = Vec::with_capacity(n);

    for i in 0..n as u32 {
        let ed_seed = derive_indexed_seed(master_seed, b"solana-pq-bench-ed-worker", i);
        ed_workers.push(Keypair::new_from_array(ed_seed));

        let pq1_seed = derive_indexed_seed(master_seed, b"solana-pq-bench-pq-payer", i);
        pq_payers.push(MlDsa44Keypair::from_seed(&pq1_seed));

        let pq2_seed = derive_indexed_seed(master_seed, b"solana-pq-bench-pq-sender", i);
        pq_senders.push(MlDsa44Keypair::from_seed(&pq2_seed));
    }

    let recip_seed = derive_indexed_seed(master_seed, b"solana-pq-bench-recipient", 0);
    let recipient = Keypair::new_from_array(recip_seed).pubkey();

    WorkerSet {
        ed_workers,
        pq_payers,
        pq_senders,
        recipient,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlannedSend {
    pub profile: NetProfile,
    pub seq: usize,
    pub worker_idx: usize,
    pub unique_lamports: u64,
}

pub(crate) fn dedup_profiles(profiles: &[NetProfile]) -> Vec<NetProfile> {
    let mut out = Vec::with_capacity(profiles.len());
    for &p in profiles {
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// Plan blockhash-bounded sub-waves across `profiles`.
///
/// - `WaveSchedule::Interleaved`: rotates profiles round-robin in every round `seq` using a
///   Latin-square starting offset `(seq + step) % P` so no profile systematically runs first or
///   last inside a slot, and offsets `worker_idx = (seq + p_idx) % worker_count` so adjacent
///   `pq1-v2` and `pq2-v2` sends do not contend on the same `pq_payer` account when `workers >= 2`.
/// - `WaveSchedule::Sequential`: emits separate blockhash-bounded sub-waves per profile.
pub(crate) fn plan_subwaves(
    profiles: &[NetProfile],
    count_per_profile: usize,
    max_wave_txs: usize,
    schedule: WaveSchedule,
    worker_count: usize,
) -> Vec<Vec<PlannedSend>> {
    let unique_profiles = dedup_profiles(profiles);
    let p_len = unique_profiles.len();
    if p_len == 0 || count_per_profile == 0 {
        return Vec::new();
    }
    let w_count = worker_count.max(1);
    let mut waves = Vec::new();

    match schedule {
        WaveSchedule::Interleaved => {
            let rounds_per_wave = (max_wave_txs.max(p_len) / p_len).max(1);
            let mut round_start = 0usize;
            while round_start < count_per_profile {
                let round_end = (round_start + rounds_per_wave).min(count_per_profile);
                let mut wave = Vec::with_capacity((round_end - round_start) * p_len);
                for seq in round_start..round_end {
                    for step in 0..p_len {
                        let p_idx = (seq + step) % p_len;
                        let profile = unique_profiles[p_idx];
                        let worker_idx = (seq + p_idx) % w_count;
                        let unique_lamports = 1_000 + (seq * p_len + p_idx) as u64;
                        wave.push(PlannedSend {
                            profile,
                            seq,
                            worker_idx,
                            unique_lamports,
                        });
                    }
                }
                waves.push(wave);
                round_start = round_end;
            }
        }
        WaveSchedule::Sequential => {
            let chunk_len = max_wave_txs.max(1);
            for (p_idx, &profile) in unique_profiles.iter().enumerate() {
                let mut start = 0usize;
                while start < count_per_profile {
                    let end = (start + chunk_len).min(count_per_profile);
                    let mut wave = Vec::with_capacity(end - start);
                    for seq in start..end {
                        let worker_idx = seq % w_count;
                        let unique_lamports = 1_000 + (seq * p_len + p_idx) as u64;
                        wave.push(PlannedSend {
                            profile,
                            seq,
                            worker_idx,
                            unique_lamports,
                        });
                    }
                    waves.push(wave);
                    start = end;
                }
            }
        }
    }

    waves
}

async fn ensure_workers_funded(
    rpc: &RpcClient,
    workers: &WorkerSet,
    treasury_path: Option<&Path>,
    profiles: &[NetProfile],
    count_per_profile: usize,
    priority_fee: u64,
) -> Result<()> {
    // Rent-exempt safety cushion (~0.0025 SOL) + per-tx base fee (10k) + priority fee + transfer lamports
    let txs_per_worker = count_per_profile.div_ceil(workers.ed_workers.len()).max(1) as u64;
    let per_tx_budget = 15_000 + priority_fee + 10_000;
    let base_min_lamports = 2_500_000u64 + txs_per_worker * per_tx_budget;

    let has_ed = profiles.contains(&NetProfile::Ed25519V1);
    let has_pq1 = profiles.contains(&NetProfile::Pq1V2);
    let has_pq2 = profiles.contains(&NetProfile::Pq2V2);
    let pq_payer_uses = u64::from(has_pq1) + u64::from(has_pq2);

    let mut check_list: Vec<(Pubkey, u64)> = Vec::new();
    if has_ed {
        for kp in &workers.ed_workers {
            check_list.push((kp.pubkey(), base_min_lamports));
        }
    }
    if pq_payer_uses > 0 {
        let pq_payer_min = 2_500_000u64 + (txs_per_worker * pq_payer_uses) * per_tx_budget;
        for kp in &workers.pq_payers {
            check_list.push((kp.address(), pq_payer_min));
        }
    }
    if has_pq2 {
        for kp in &workers.pq_senders {
            check_list.push((kp.address(), base_min_lamports));
        }
    }
    // Ensure recipient exists as rent-exempt so small lamport transfers never fail InsufficientFundsForRent
    check_list.push((workers.recipient, 2_500_000u64));

    let mut targets_needed: Vec<(Pubkey, u64)> = Vec::new();
    for (pk, min_req) in check_list {
        let bal = rpc.get_balance(&pk).await.unwrap_or(0);
        if bal < min_req {
            targets_needed.push((pk, min_req.saturating_mul(2)));
        }
    }

    if targets_needed.is_empty() {
        println!(
            "All benchmark worker accounts already funded (>= {base_min_lamports} lamports base)."
        );
        return Ok(());
    }

    let total_needed: u64 = targets_needed.iter().map(|(_, amt)| *amt).sum();
    println!(
        "Funding {} worker/recipient account(s) ({:.5} SOL total)...",
        targets_needed.len(),
        total_needed as f64 / 1e9
    );

    if let Some(tpath) = treasury_path {
        let treasury = load_ed25519_keypair(tpath)?;
        let bal = rpc.get_balance(&treasury.pubkey()).await?;
        if bal < total_needed + 20_000 {
            bail!(
                "treasury {} has {} lamports, needs at least {} lamports",
                treasury.pubkey(),
                bal,
                total_needed
            );
        }
        for chunk in targets_needed.chunks(10) {
            let (bh, _) = rpc.get_latest_blockhash("confirmed").await?;
            let built = build_batch_fund_legacy_tx(&treasury, chunk, bh)?;
            let sig = rpc.send_transaction(&built.wire_bytes, false).await?;
            let conf = rpc
                .confirm_transaction(&sig, "confirmed", Duration::from_secs(30))
                .await?;
            if let Some(err) = conf.err {
                bail!("worker funding tx failed: {err}");
            }
        }
    } else {
        println!("No --treasury supplied; attempting requestAirdrop (EdgeNet mode)...");
        for (pk, amt) in &targets_needed {
            let sig = rpc
                .request_airdrop(pk, (*amt).max(50_000_000))
                .await
                .with_context(|| format!("requestAirdrop failed for {pk} — pass --treasury <ed25519.json> on Community Cluster"))?;
            let _ = rpc
                .confirm_transaction(&sig, "confirmed", Duration::from_secs(30))
                .await?;
        }
    }

    Ok(())
}

pub async fn run(args: BenchNetArgs) -> Result<()> {
    if args.count == 0 {
        bail!("--count must be >= 1");
    }
    let active_profiles = dedup_profiles(&args.profiles);
    if active_profiles.is_empty() {
        bail!("--profiles must specify at least one profile");
    }
    let worker_count = args.workers.max(1);
    let tag = args.tag.clone().unwrap_or_else(|| "default".to_string());
    let rpc = Arc::new(RpcClient::new(&args.rpc)?);

    // Master seed for workers (deterministic if --worker-seed-hex supplied)
    let master_seed: [u8; SEED_BYTES] = match args.worker_seed_hex {
        Some(ref hex_str) => parse_seed_hex(hex_str)?,
        None => {
            let mut s = [0u8; SEED_BYTES];
            rand::RngCore::fill_bytes(&mut rand::thread_rng(), &mut s);
            s
        }
    };
    let workers = build_workers(&master_seed, worker_count);

    // Initialize QUIC client if needed (with optional SWQoS staked identity cert & stream write timeout)
    let quic_client = if args.transport == TransportMode::Quic {
        let staked_kp = match args.staked_identity {
            Some(ref p) => Some(load_ed25519_keypair(p)?),
            None => None,
        };
        let client = TpuQuicClient::new_with_timeout(
            staked_kp.as_ref(),
            Duration::from_millis(args.quic_stream_timeout_ms),
        )?;
        println!(
            "TPU QUIC client ready: identity={} (SWQoS={}, stream_timeout={}ms)",
            client.identity_pubkey(),
            if client.is_staked_mode() {
                "STAKED"
            } else {
                "UNSTAKED"
            },
            client.stream_timeout().as_millis()
        );
        Some(Arc::new(client))
    } else {
        None
    };

    // Fetch live cluster topology (nodes + leader schedule)
    println!("Fetching cluster topology & leader schedule from {}...", args.rpc);
    let mut topology = ClusterTopology::fetch(&rpc).await?;
    println!(
        "Topology loaded: {} gossip nodes, epoch start slot {}",
        topology.nodes_by_pubkey.len(),
        topology.epoch_start_slot
    );

    // Fund worker accounts once before starting timed waves
    ensure_workers_funded(
        &rpc,
        &workers,
        args.treasury.as_deref(),
        &active_profiles,
        args.count,
        args.priority_fee,
    )
    .await?;

    let pinned_leader_pk = args
        .tpu_addr
        .and_then(|addr| topology.pubkey_for_tpu_addr(addr));

    let subwaves = plan_subwaves(
        &active_profiles,
        args.count,
        args.max_wave_txs,
        args.schedule,
        worker_count,
    );
    let total_waves = subwaves.len();
    println!(
        "Planned {} sub-wave(s) (schedule={:?}, count={}/profile, max_wave_txs={}, prewarm_quic={})",
        total_waves, args.schedule, args.count, args.max_wave_txs, args.prewarm_quic
    );

    let mut all_rows: Vec<TxTelemetryRow> =
        Vec::with_capacity(args.count * active_profiles.len());
    let confirm_timeout = Duration::from_secs(args.confirm_timeout_secs);

    for (wave_idx, planned_wave) in subwaves.into_iter().enumerate() {
        // Optional: wait until pinned validator's leader slot is imminent
        if args.wait_for_pinned_leader {
            if let Some(ref pk) = pinned_leader_pk {
                loop {
                    let cur = rpc.get_slot("processed").await.unwrap_or(0);
                    if let Some(next_slot) = topology.next_leader_slot_for(pk, cur) {
                        let diff = next_slot.saturating_sub(cur);
                        if diff <= 4 {
                            println!(
                                "Pinned leader {pk} upcoming at slot {next_slot} (in {diff} slots) — launching sub-wave {}/{}!",
                                wave_idx + 1,
                                total_waves
                            );
                            break;
                        }
                        if diff > 200 {
                            println!(
                                "Pinned leader {pk} next slot is {next_slot} ({diff} slots / ~{:.1}s away); waiting...",
                                diff as f64 * 0.2
                            );
                        }
                    } else {
                        // Refresh schedule if we crossed an epoch boundary
                        topology = ClusterTopology::fetch(&rpc).await?;
                    }
                    tokio::time::sleep(Duration::from_millis(300)).await;
                }
            }
        }

        // Optional QUIC connection pre-warming before fetching fresh blockhash & starting timed sends
        if args.prewarm_quic {
            if let Some(ref client) = quic_client {
                let prewarm_addrs: Vec<SocketAddr> = if let Some(pinned) = args.tpu_addr {
                    vec![pinned]
                } else {
                    let cur_slot = rpc.get_slot("processed").await.unwrap_or(0);
                    // Cover expected sub-wave send window (at ~200 ms/slot) + 28-slot lookahead buffer
                    let est_wave_slots =
                        ((planned_wave.len() as u64).saturating_mul(args.interval_ms) / 200)
                            .saturating_add(28);
                    topology
                        .upcoming_tpu_targets_window(cur_slot, est_wave_slots, 16)
                        .into_iter()
                        .map(|(addr, _)| addr)
                        .collect()
                };
                if !prewarm_addrs.is_empty() {
                    let newly_warmed = client.prewarm_targets(&prewarm_addrs).await;
                    if newly_warmed > 0 {
                        println!(
                            "  Pre-warmed {newly_warmed} new TPU QUIC leader connection(s) ({} target(s) checked)",
                            prewarm_addrs.len()
                        );
                    }
                }
            }
        }

        // Fetch fresh blockhash for this sub-wave
        let (bh, _) = rpc.get_latest_blockhash("confirmed").await?;

        // Pre-sign the entire sub-wave upfront so client-side ML-DSA signing never skews send pacing or RTT
        let mut built_wave: Vec<(PlannedSend, BuiltTransaction)> =
            Vec::with_capacity(planned_wave.len());
        for item in planned_wave {
            let w_idx = item.worker_idx;
            let built = match item.profile {
                NetProfile::Ed25519V1 => build_v1_ed25519_transfer(
                    &workers.ed_workers[w_idx],
                    &workers.recipient,
                    item.unique_lamports,
                    bh.clone(),
                    Some(args.priority_fee),
                )?,
                NetProfile::Pq1V2 => build_pure_pq_v2_transfer(
                    &workers.pq_payers[w_idx],
                    &workers.recipient,
                    item.unique_lamports,
                    bh.clone(),
                    Some(args.priority_fee),
                )?,
                NetProfile::Pq2V2 => build_dual_pq_v2_transfer(
                    &workers.pq_payers[w_idx],
                    &workers.pq_senders[w_idx],
                    &workers.recipient,
                    item.unique_lamports,
                    bh.clone(),
                    Some(args.priority_fee),
                )?,
            };
            built_wave.push((item, built));
        }

        let wave_len = built_wave.len();
        println!(
            "\n--- Sub-wave {}/{} | txs={} | schedule={:?} | transport={:?} ---",
            wave_idx + 1,
            total_waves,
            wave_len,
            args.schedule,
            args.transport
        );

        struct PendingTx {
            item_idx: usize,
            plan: PlannedSend,
            tx: BuiltTransaction,
            send_slot: u64,
            started: Instant,
            send_ms: f64,
            cold_connect: bool,
            target_tpu: Option<String>,
            quic_rtt_ms: Option<f64>,
            submit_err: Option<String>,
        }

        let mut pending: Vec<PendingTx> = Vec::with_capacity(wave_len);

        for (item_idx, (plan, built)) in built_wave.into_iter().enumerate() {
            let send_slot = rpc.get_slot("processed").await.unwrap_or(0);
            let submit_instant = Instant::now();
            let mut target_tpu_str = None;
            let mut quic_rtt_ms = None;
            let mut cold_connect = false;
            let mut submit_err = None;
            let mut rpc_track_id = built.rpc_id().to_string();

            match args.transport {
                TransportMode::Rpc => {
                    match rpc
                        .send_transaction(&built.wire_bytes, args.skip_preflight)
                        .await
                    {
                        Ok(returned_id) => {
                            rpc_track_id = returned_id;
                        }
                        Err(e) => {
                            submit_err = Some(e.to_string());
                        }
                    }
                }
                TransportMode::Quic => {
                    let client = quic_client.as_ref().expect("quic client initialized");
                    let targets: Vec<SocketAddr> = if let Some(pinned) = args.tpu_addr {
                        vec![pinned]
                    } else {
                        topology
                            .upcoming_tpu_targets(send_slot, args.fanout.max(1))
                            .into_iter()
                            .map(|(addr, _)| addr)
                            .collect()
                    };

                    if targets.is_empty() {
                        submit_err =
                            Some("no tpuQuic target resolved from leader schedule".to_string());
                    } else {
                        target_tpu_str = Some(
                            targets
                                .iter()
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                                .join(";"),
                        );
                        let mut any_ok = false;
                        let mut last_err = None;
                        for addr in targets {
                            match client.send_wire_tx(addr, &built.wire_bytes).await {
                                Ok(outcome) => {
                                    any_ok = true;
                                    if outcome.cold_connect {
                                        cold_connect = true;
                                    }
                                    if quic_rtt_ms.is_none() {
                                        quic_rtt_ms = Some(outcome.rtt_ms);
                                    }
                                }
                                Err(e) => {
                                    last_err = Some(e.to_string());
                                }
                            }
                        }
                        if !any_ok {
                            submit_err = last_err;
                        }
                    }
                }
            }

            let send_ms = submit_instant.elapsed().as_secs_f64() * 1000.0;
            let mut tracked = built;
            tracked.hex_txid = rpc_track_id;
            pending.push(PendingTx {
                item_idx,
                plan,
                tx: tracked,
                send_slot,
                started: submit_instant,
                send_ms,
                cold_connect,
                target_tpu: target_tpu_str,
                quic_rtt_ms,
                submit_err,
            });

            if args.interval_ms > 0 && item_idx + 1 < wave_len {
                tokio::time::sleep(Duration::from_millis(args.interval_ms)).await;
            }
        }

        // Batch-poll confirmation statuses for the entire sub-wave concurrently until all confirm or timeout
        let mut landed_map: HashMap<usize, (u64, f64, Option<String>)> = HashMap::new();
        let poll_deadline = Instant::now() + confirm_timeout;

        loop {
            let unresolved: Vec<(usize, String, Instant)> = pending
                .iter()
                .filter(|p| p.submit_err.is_none() && !landed_map.contains_key(&p.item_idx))
                .map(|p| (p.item_idx, p.tx.hex_txid.clone(), p.started))
                .collect();

            if unresolved.is_empty() || Instant::now() >= poll_deadline {
                break;
            }

            for chunk in unresolved.chunks(100) {
                let ids: Vec<String> = chunk.iter().map(|(_, id, _)| id.clone()).collect();
                if let Ok(statuses) = rpc.get_signature_statuses(&ids, false).await {
                    for ((idx, _, started), st_opt) in chunk.iter().zip(statuses.into_iter()) {
                        if let Some(st) = st_opt {
                            let status_str =
                                st.confirmation_status.as_deref().unwrap_or("processed");
                            if st.err.is_some()
                                || status_str == "confirmed"
                                || status_str == "finalized"
                            {
                                landed_map.insert(
                                    *idx,
                                    (
                                        st.slot,
                                        started.elapsed().as_secs_f64() * 1000.0,
                                        st.err.map(|e| e.to_string()),
                                    ),
                                );
                            }
                        }
                    }
                }
            }

            tokio::time::sleep(Duration::from_millis(150)).await;
        }

        let mut subwave_landed = 0usize;
        for p in pending {
            let (landed_slot, confirm_ms, onchain_err) = match landed_map.remove(&p.item_idx) {
                Some((slot, cms, err)) => (Some(slot), Some(cms), err),
                None => (None, None, None),
            };
            let final_err = p.submit_err.or(onchain_err);
            let landed = landed_slot.is_some() && final_err.is_none();
            if landed {
                subwave_landed += 1;
            }

            let slot_slippage = landed_slot.map(|ls| ls as i64 - p.send_slot as i64);
            let (leader_pubkey, leader_client_id) = landed_slot
                .and_then(|ls| topology.leader_for_slot(ls))
                .map(|(pk, node)| {
                    (
                        Some(pk.to_string()),
                        Some(classify_client(node.and_then(|n| n.version.as_deref()))),
                    )
                })
                .unwrap_or((None, None));

            all_rows.push(TxTelemetryRow {
                tag: tag.clone(),
                transport: args.transport,
                swqos_staked: quic_client.as_ref().is_some_and(|c| c.is_staked_mode()),
                wave_idx,
                profile: p.plan.profile.label().to_string(),
                seq: p.plan.seq,
                tx_id: p.tx.hex_txid,
                wire_bytes: p.tx.wire_bytes.len(),
                est_quic_packets: estimated_quic_packets(p.tx.wire_bytes.len()),
                send_slot: p.send_slot,
                landed_slot,
                slot_slippage,
                target_tpu: p.target_tpu,
                leader_pubkey,
                leader_client_id,
                cold_connect: p.cold_connect,
                send_ms: p.send_ms,
                quic_rtt_ms: p.quic_rtt_ms,
                confirm_ms,
                landed,
                error: final_err,
            });
        }

        println!(
            "  Sub-wave {}/{} landed {}/{} ({:.2}% drop)",
            wave_idx + 1,
            total_waves,
            subwave_landed,
            wave_len,
            ((wave_len - subwave_landed) as f64 / wave_len.max(1) as f64) * 100.0
        );
    }

    if let Some(ref client) = quic_client {
        client.close().await;
    }

    let summaries: Vec<ProfileNetSummary> = active_profiles
        .iter()
        .map(|&profile| summarize_profile(profile, &all_rows))
        .collect();

    let rtt_band_summaries = summarize_rtt_bands(&active_profiles, &all_rows, args.rtt_split_ms);

    // Aggregate multi-client breakdown (Agave / Firedancer / Vexor)
    let mut client_acc: HashMap<String, (usize, f64, f64)> = HashMap::new();
    for row in &all_rows {
        if row.landed {
            let client_name = row
                .leader_client_id
                .clone()
                .unwrap_or_else(|| "Unknown".to_string());
            let entry = client_acc.entry(client_name).or_insert((0, 0.0, 0.0));
            entry.0 += 1;
            entry.1 += row.slot_slippage.unwrap_or(0) as f64;
            entry.2 += row.confirm_ms.unwrap_or(0.0);
        }
    }
    let client_breakdown: HashMap<String, ClientBreakdown> = client_acc
        .into_iter()
        .map(|(k, (n, slip_sum, ms_sum))| {
            (
                k,
                ClientBreakdown {
                    landed_txs: n,
                    mean_slot_slippage: slip_sum / n.max(1) as f64,
                    mean_confirm_ms: ms_sum / n.max(1) as f64,
                },
            )
        })
        .collect();

    let report = NetBenchReport {
        scope_note: "Track 1 (SIMD-0759 V2 Typed-Signature Transactions + SIMD-0742 8 KiB limits). Excludes SIMD-0772 / Quantumglow consensus votes.".to_string(),
        tag,
        rpc: args.rpc,
        transport: args.transport,
        schedule: args.schedule,
        swqos_staked: quic_client.as_ref().is_some_and(|c| c.is_staked_mode()),
        swqos_identity: quic_client.as_ref().map(|c| c.identity_pubkey().to_string()),
        pinned_tpu_addr: args.tpu_addr.map(|a| a.to_string()),
        rtt_split_ms: args.rtt_split_ms,
        summaries,
        rtt_band_summaries,
        client_breakdown,
        transactions: all_rows,
    };

    print_net_summary(&report);

    if let Some(ref json_path) = args.json {
        if let Some(parent) = json_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(json_path, format!("{}\n", serde_json::to_string_pretty(&report)?))?;
        println!("\nWrote JSON telemetry: {}", json_path.display());
    }
    if let Some(ref csv_path) = args.csv {
        write_net_csv(csv_path, &report.transactions)?;
        println!("Wrote CSV telemetry:  {}", csv_path.display());
    }

    Ok(())
}

pub(crate) fn summarize_profile(profile: NetProfile, rows: &[TxTelemetryRow]) -> ProfileNetSummary {
    let label = profile.label();
    let prof_rows: Vec<&TxTelemetryRow> = rows.iter().filter(|r| r.profile == label).collect();
    let submitted = prof_rows.len();
    let landed = prof_rows.iter().filter(|r| r.landed).count();
    let drop_rate_pct = if submitted == 0 {
        0.0
    } else {
        ((submitted - landed) as f64 / submitted as f64) * 100.0
    };

    let warm_submitted = prof_rows.iter().filter(|r| !r.cold_connect).count();
    let warm_landed = prof_rows
        .iter()
        .filter(|r| !r.cold_connect && r.landed)
        .count();
    let warm_drop_rate_pct = if warm_submitted == 0 {
        None
    } else {
        Some(((warm_submitted - warm_landed) as f64 / warm_submitted as f64) * 100.0)
    };
    let cold_connect_count = submitted.saturating_sub(warm_submitted);

    let wire_bytes = prof_rows.first().map(|r| r.wire_bytes).unwrap_or(0);
    let mut rtts: Vec<f64> = prof_rows.iter().filter_map(|r| r.quic_rtt_ms).collect();
    let mut confirms: Vec<f64> = prof_rows
        .iter()
        .filter(|r| r.landed)
        .filter_map(|r| r.confirm_ms)
        .collect();
    let mut slippages: Vec<f64> = prof_rows
        .iter()
        .filter(|r| r.landed)
        .filter_map(|r| r.slot_slippage.map(|s| s as f64))
        .collect();

    let landed_le_1 = prof_rows
        .iter()
        .filter(|r| r.landed && r.slot_slippage.is_some_and(|s| s <= 1))
        .count();
    let landed_le_2 = prof_rows
        .iter()
        .filter(|r| r.landed && r.slot_slippage.is_some_and(|s| s <= 2))
        .count();
    let spilled_ge_4 = prof_rows
        .iter()
        .filter(|r| r.landed && r.slot_slippage.is_some_and(|s| s >= 4))
        .count();

    let (landed_within_1_slot_pct, landed_within_2_slots_pct, spilled_4plus_slots_pct) =
        if landed == 0 {
            (None, None, None)
        } else {
            let denom = landed as f64;
            (
                Some((landed_le_1 as f64 / denom) * 100.0),
                Some((landed_le_2 as f64 / denom) * 100.0),
                Some((spilled_ge_4 as f64 / denom) * 100.0),
            )
        };

    // Unconditional 4-slot leader-window miss rate: (dropped + landed >= +4 slots) / submitted
    let unconditional_4slot_miss_pct = if submitted == 0 {
        0.0
    } else {
        (((submitted - landed) + spilled_ge_4) as f64 / submitted as f64) * 100.0
    };

    let slot_slippage_mean = if slippages.is_empty() {
        None
    } else {
        Some(slippages.iter().sum::<f64>() / slippages.len() as f64)
    };

    ProfileNetSummary {
        profile: label.to_string(),
        submitted,
        landed,
        drop_rate_pct,
        warm_submitted,
        warm_landed,
        warm_drop_rate_pct,
        cold_connect_count,
        wire_bytes,
        est_quic_packets: estimated_quic_packets(wire_bytes),
        txs_per_32k_fec_set: if wire_bytes > 0 {
            txs_per_fec_set(wire_bytes)
        } else {
            0.0
        },
        median_quic_rtt_ms: percentile(&mut rtts, 0.50),
        confirm_p50_ms: percentile(&mut confirms, 0.50),
        confirm_p95_ms: percentile(&mut confirms, 0.95),
        confirm_p99_ms: percentile(&mut confirms, 0.99),
        slot_slippage_p50: percentile(&mut slippages, 0.50),
        slot_slippage_p95: percentile(&mut slippages, 0.95),
        slot_slippage_p99: percentile(&mut slippages, 0.99),
        slot_slippage_mean,
        landed_within_1_slot_pct,
        landed_within_2_slots_pct,
        spilled_4plus_slots_pct,
        unconditional_4slot_miss_pct,
    }
}

pub(crate) fn summarize_rtt_bands(
    profiles: &[NetProfile],
    rows: &[TxTelemetryRow],
    rtt_split_ms: f64,
) -> Vec<RttBandSummary> {
    let mut out = Vec::new();
    let bands = [
        (format!("RTT < {rtt_split_ms:.0} ms"), false),
        (format!("RTT >= {rtt_split_ms:.0} ms"), true),
    ];

    for (band_label, is_high) in bands {
        for &profile in profiles {
            let label = profile.label();
            let band_rows: Vec<&TxTelemetryRow> = rows
                .iter()
                .filter(|r| {
                    r.profile == label
                        && r.quic_rtt_ms.is_some_and(|rtt| {
                            if is_high {
                                rtt >= rtt_split_ms
                            } else {
                                rtt < rtt_split_ms
                            }
                        })
                })
                .collect();
            if band_rows.is_empty() {
                continue;
            }
            let submitted = band_rows.len();
            let landed = band_rows.iter().filter(|r| r.landed).count();
            let drop_rate_pct = ((submitted - landed) as f64 / submitted as f64) * 100.0;
            let slippages: Vec<f64> = band_rows
                .iter()
                .filter(|r| r.landed)
                .filter_map(|r| r.slot_slippage.map(|s| s as f64))
                .collect();
            let spilled_ge_4 = band_rows
                .iter()
                .filter(|r| r.landed && r.slot_slippage.is_some_and(|s| s >= 4))
                .count();
            let slot_slippage_mean = if slippages.is_empty() {
                None
            } else {
                Some(slippages.iter().sum::<f64>() / slippages.len() as f64)
            };
            let spilled_4plus_slots_pct = if landed == 0 {
                None
            } else {
                Some((spilled_ge_4 as f64 / landed as f64) * 100.0)
            };
            let unconditional_4slot_miss_pct =
                (((submitted - landed) + spilled_ge_4) as f64 / submitted as f64) * 100.0;

            out.push(RttBandSummary {
                band: band_label.clone(),
                profile: label.to_string(),
                submitted,
                landed,
                drop_rate_pct,
                slot_slippage_mean,
                spilled_4plus_slots_pct,
                unconditional_4slot_miss_pct,
            });
        }
    }
    out
}

fn percentile(vals: &mut [f64], p: f64) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = ((p * (vals.len() as f64 - 1.0)).round() as usize).min(vals.len() - 1);
    Some(vals[idx])
}

fn fmt_opt(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{x:.2}"),
        None => "n/a".to_string(),
    }
}

fn print_net_summary(report: &NetBenchReport) {
    println!();
    println!(
        "### Network Benchmark Summary (tag=`{}`, transport=`{:?}`, schedule=`{:?}`, SWQoS={})",
        report.tag,
        report.transport,
        report.schedule,
        if report.swqos_staked { "STAKED" } else { "UNSTAKED" }
    );
    println!("| Profile | Wire (B) | Pkts | Landed | Raw Drop % | Warm Drop % | Slip Mean | Slip p50/p95/p99 | <=+2 Slots | Spilled >=+4 | Effective >=+4/Drop | Med RTT |");
    println!("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    for s in &report.summaries {
        let warm_str = s
            .warm_drop_rate_pct
            .map(|v| format!("{v:.2}% ({}/{})", s.warm_submitted - s.warm_landed, s.warm_submitted))
            .unwrap_or_else(|| "n/a".to_string());
        let p_str = format!(
            "{}/{}/{}",
            s.slot_slippage_p50.map(|v| format!("{v:.0}")).unwrap_or_else(|| "-".into()),
            s.slot_slippage_p95.map(|v| format!("{v:.0}")).unwrap_or_else(|| "-".into()),
            s.slot_slippage_p99.map(|v| format!("{v:.0}")).unwrap_or_else(|| "-".into()),
        );
        println!(
            "| {} | {} | {} | {}/{} | {:.2}% | {} | {} | {} | {}% | {}% | {:.2}% | {} ms |",
            s.profile,
            s.wire_bytes,
            s.est_quic_packets,
            s.landed,
            s.submitted,
            s.drop_rate_pct,
            warm_str,
            fmt_opt(s.slot_slippage_mean),
            p_str,
            fmt_opt(s.landed_within_2_slots_pct),
            fmt_opt(s.spilled_4plus_slots_pct),
            s.unconditional_4slot_miss_pct,
            fmt_opt(s.median_quic_rtt_ms),
        );
    }

    if !report.rtt_band_summaries.is_empty() {
        println!();
        println!(
            "### QUIC RTT-Stratified Breakdown (split = {:.0} ms)",
            report.rtt_split_ms
        );
        println!("| RTT Band | Profile | Landed | Raw Drop % | Mean Slip | Spilled >=+4 | Effective >=+4/Drop |");
        println!("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |");
        for b in &report.rtt_band_summaries {
            println!(
                "| {} | {} | {}/{} | {:.2}% | {} | {}% | {:.2}% |",
                b.band,
                b.profile,
                b.landed,
                b.submitted,
                b.drop_rate_pct,
                fmt_opt(b.slot_slippage_mean),
                fmt_opt(b.spilled_4plus_slots_pct),
                b.unconditional_4slot_miss_pct,
            );
        }
    }

    if !report.client_breakdown.is_empty() {
        println!();
        println!("### Multi-Client Leader Inclusion Breakdown");
        println!("| Leader Client | Landed Txs | Mean Slot Slippage | Mean Confirm (ms) |");
        println!("| :--- | ---: | ---: | ---: |");
        for (client, stats) in &report.client_breakdown {
            println!(
                "| {} | {} | {:.2} | {:.1} |",
                client, stats.landed_txs, stats.mean_slot_slippage, stats.mean_confirm_ms
            );
        }
    }
}

fn write_net_csv(path: &Path, rows: &[TxTelemetryRow]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut out = String::from(
        "tag,transport,swqos_staked,profile,seq,tx_id,wire_bytes,est_quic_packets,send_slot,landed_slot,slot_slippage,target_tpu,leader_pubkey,leader_client_id,send_ms,quic_rtt_ms,confirm_ms,landed,error,wave_idx,cold_connect\n",
    );
    for r in rows {
        let err_clean = r
            .error
            .as_deref()
            .unwrap_or("")
            .replace('"', "'")
            .replace('\n', " ");
        out.push_str(&format!(
            "\"{}\",{:?},{},{},{},{},{},{},{},{},{},\"{}\",\"{}\",\"{}\",{:.2},{},{},{},\"{}\",{},{}\n",
            r.tag,
            r.transport,
            r.swqos_staked,
            r.profile,
            r.seq,
            r.tx_id,
            r.wire_bytes,
            r.est_quic_packets,
            r.send_slot,
            r.landed_slot.map(|v| v.to_string()).unwrap_or_default(),
            r.slot_slippage.map(|v| v.to_string()).unwrap_or_default(),
            r.target_tpu.as_deref().unwrap_or(""),
            r.leader_pubkey.as_deref().unwrap_or(""),
            r.leader_client_id.as_deref().unwrap_or(""),
            r.send_ms,
            r.quic_rtt_ms.map(|v| format!("{v:.2}")).unwrap_or_default(),
            r.confirm_ms.map(|v| format!("{v:.2}")).unwrap_or_default(),
            r.landed,
            err_clean,
            r.wave_idx,
            r.cold_connect,
        ));
    }
    std::fs::write(path, out)?;
    Ok(())
}
