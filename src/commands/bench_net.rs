use {
    crate::{
        crypto::{
            derive_indexed_seed, estimated_quic_packets, load_ed25519_keypair, parse_seed_hex,
            txs_per_fec_set,
        },
        quic::TpuQuicClient,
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
    pub wire_bytes: usize,
    pub est_quic_packets: usize,
    pub txs_per_32k_fec_set: f64,
    pub confirm_p50_ms: Option<f64>,
    pub confirm_p95_ms: Option<f64>,
    pub confirm_p99_ms: Option<f64>,
    pub slot_slippage_p50: Option<f64>,
    pub slot_slippage_p95: Option<f64>,
    pub slot_slippage_mean: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct NetBenchReport {
    pub scope_note: String,
    pub tag: String,
    pub rpc: String,
    pub transport: TransportMode,
    pub swqos_staked: bool,
    pub swqos_identity: Option<String>,
    pub pinned_tpu_addr: Option<String>,
    pub summaries: Vec<ProfileNetSummary>,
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

    /// Return deduplicated `(tpuQuic SocketAddr, leader_pubkey)` targets for `[slot, slot + lookahead]`.
    fn upcoming_tpu_targets(&self, current_slot: u64, max_leaders: usize) -> Vec<(SocketAddr, String)> {
        let mut targets = Vec::new();
        let mut seen = Vec::new();
        for offset in 0..24u64 {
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

async fn ensure_workers_funded(
    rpc: &RpcClient,
    workers: &WorkerSet,
    treasury_path: Option<&Path>,
    profiles: &[NetProfile],
    count_per_profile: usize,
    priority_fee: u64,
) -> Result<()> {
    // Rent-exempt safety cushion (~0.002 SOL) + per-tx base fee (10k) + priority fee + transfer lamports
    let txs_per_worker = count_per_profile.div_ceil(workers.ed_workers.len()).max(1) as u64;
    let min_lamports = 2_500_000u64 + txs_per_worker * (15_000 + priority_fee + 5_000);
    let topup_lamports = min_lamports.saturating_mul(2);

    let mut targets_needed: Vec<Pubkey> = Vec::new();
    let need_ed = profiles.contains(&NetProfile::Ed25519V1);
    let need_pq1 = profiles.contains(&NetProfile::Pq1V2) || profiles.contains(&NetProfile::Pq2V2);
    let need_pq2 = profiles.contains(&NetProfile::Pq2V2);

    let mut check_list = Vec::new();
    if need_ed {
        for kp in &workers.ed_workers {
            check_list.push(kp.pubkey());
        }
    }
    if need_pq1 {
        for kp in &workers.pq_payers {
            check_list.push(kp.address());
        }
    }
    if need_pq2 {
        for kp in &workers.pq_senders {
            check_list.push(kp.address());
        }
    }
    // Also ensure recipient exists as rent-exempt so small lamport transfers never fail InsufficientFundsForRent
    check_list.push(workers.recipient);

    for pk in check_list {
        let bal = rpc.get_balance(&pk).await.unwrap_or(0);
        if bal < min_lamports {
            targets_needed.push(pk);
        }
    }

    if targets_needed.is_empty() {
        println!("All benchmark worker accounts already funded (>= {min_lamports} lamports each).");
        return Ok(());
    }

    println!(
        "Funding {} worker/recipient account(s) to {} lamports ({:.5} SOL) each...",
        targets_needed.len(),
        topup_lamports,
        topup_lamports as f64 / 1e9
    );

    if let Some(tpath) = treasury_path {
        let treasury = load_ed25519_keypair(tpath)?;
        let bal = rpc.get_balance(&treasury.pubkey()).await?;
        let total_needed = topup_lamports.saturating_mul(targets_needed.len() as u64);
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
            let transfers: Vec<(Pubkey, u64)> = chunk.iter().map(|pk| (*pk, topup_lamports)).collect();
            let built = build_batch_fund_legacy_tx(&treasury, &transfers, bh)?;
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
        for pk in &targets_needed {
            let sig = rpc
                .request_airdrop(pk, topup_lamports.max(50_000_000))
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

    // Initialize QUIC client if needed (with optional SWQoS staked identity cert)
    let quic_client = if args.transport == TransportMode::Quic {
        let staked_kp = match args.staked_identity {
            Some(ref p) => Some(load_ed25519_keypair(p)?),
            None => None,
        };
        let client = TpuQuicClient::new(staked_kp.as_ref())?;
        println!(
            "TPU QUIC client ready: identity={} (SWQoS={})",
            client.identity_pubkey(),
            if client.is_staked_mode() {
                "STAKED"
            } else {
                "UNSTAKED"
            }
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
        &args.profiles,
        args.count,
        args.priority_fee,
    )
    .await?;

    let pinned_leader_pk = args
        .tpu_addr
        .and_then(|addr| topology.pubkey_for_tpu_addr(addr));

    let mut all_rows: Vec<TxTelemetryRow> = Vec::new();
    let mut summaries: Vec<ProfileNetSummary> = Vec::new();
    let confirm_timeout = Duration::from_secs(args.confirm_timeout_secs);

    for &profile in &args.profiles {
        // Optional: wait until pinned validator's leader slot is imminent
        if args.wait_for_pinned_leader {
            if let Some(ref pk) = pinned_leader_pk {
                loop {
                    let cur = rpc.get_slot("processed").await.unwrap_or(0);
                    if let Some(next_slot) = topology.next_leader_slot_for(pk, cur) {
                        let diff = next_slot.saturating_sub(cur);
                        if diff <= 4 {
                            println!(
                                "Pinned leader {pk} upcoming at slot {next_slot} (in {diff} slots) — launching wave!"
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

        // Fetch fresh blockhash for this wave
        let (bh, _) = rpc.get_latest_blockhash("confirmed").await?;

        // Pre-sign the entire wave before sending so client-side ML-DSA signing never skews pacing or RTT!
        let mut built_wave: Vec<BuiltTransaction> = Vec::with_capacity(args.count);
        for seq in 0..args.count {
            let w_idx = seq % worker_count;
            let unique_lamports = 1_000 + seq as u64;
            let built = match profile {
                NetProfile::Ed25519V1 => build_v1_ed25519_transfer(
                    &workers.ed_workers[w_idx],
                    &workers.recipient,
                    unique_lamports,
                    bh.clone(),
                    Some(args.priority_fee),
                )?,
                NetProfile::Pq1V2 => build_pure_pq_v2_transfer(
                    &workers.pq_payers[w_idx],
                    &workers.recipient,
                    unique_lamports,
                    bh.clone(),
                    Some(args.priority_fee),
                )?,
                NetProfile::Pq2V2 => build_dual_pq_v2_transfer(
                    &workers.pq_payers[w_idx],
                    &workers.pq_senders[w_idx],
                    &workers.recipient,
                    unique_lamports,
                    bh.clone(),
                    Some(args.priority_fee),
                )?,
            };
            built_wave.push(built);
        }

        let wire_bytes_sample = built_wave[0].wire_bytes.len();
        println!(
            "\n--- Wave: {} | count={} | wire={} B (~{} QUIC pkts) | transport={:?} ---",
            profile.label(),
            args.count,
            wire_bytes_sample,
            estimated_quic_packets(wire_bytes_sample),
            args.transport
        );

        let mut pending: Vec<(usize, BuiltTransaction, u64, Instant, f64, Option<String>, Option<f64>, Option<String>)> =
            Vec::with_capacity(args.count);

        for (seq, built) in built_wave.into_iter().enumerate() {
            let send_slot = rpc.get_slot("processed").await.unwrap_or(0);
            let submit_instant = Instant::now();
            let mut target_tpu_str = None;
            let mut quic_rtt_ms = None;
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
                        submit_err = Some("no tpuQuic target resolved from leader schedule".to_string());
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
            // Store RPC tracking ID in a fresh BuiltTransaction wrapper or pass tuple
            let mut tracked = built;
            tracked.hex_txid = rpc_track_id;
            pending.push((
                seq,
                tracked,
                send_slot,
                submit_instant,
                send_ms,
                target_tpu_str,
                quic_rtt_ms,
                submit_err,
            ));

            if args.interval_ms > 0 && seq + 1 < args.count {
                tokio::time::sleep(Duration::from_millis(args.interval_ms)).await;
            }
        }

        // Batch-poll confirmation statuses for the entire wave concurrently until all confirm or timeout
        let mut landed_map: HashMap<usize, (u64, f64, Option<String>)> = HashMap::new();
        let poll_deadline = Instant::now() + confirm_timeout;

        loop {
            let unresolved: Vec<(usize, String, Instant)> = pending
                .iter()
                .filter(|(seq, _, _, _, _, _, _, err)| err.is_none() && !landed_map.contains_key(seq))
                .map(|(seq, built, _, started, _, _, _, _)| (*seq, built.hex_txid.clone(), *started))
                .collect();

            if unresolved.is_empty() || Instant::now() >= poll_deadline {
                break;
            }

            // Query in chunks of 100 IDs per getSignatureStatuses call
            for chunk in unresolved.chunks(100) {
                let ids: Vec<String> = chunk.iter().map(|(_, id, _)| id.clone()).collect();
                if let Ok(statuses) = rpc.get_signature_statuses(&ids, false).await {
                    for ((seq, _, started), st_opt) in chunk.iter().zip(statuses.into_iter()) {
                        if let Some(st) = st_opt {
                            let status_str = st.confirmation_status.as_deref().unwrap_or("processed");
                            if st.err.is_some() || status_str == "confirmed" || status_str == "finalized" {
                                landed_map.insert(
                                    *seq,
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

        // Build per-tx telemetry rows & wave summary
        let mut wave_confirms = Vec::new();
        let mut wave_slippages = Vec::new();
        let mut landed_count = 0usize;

        for (seq, built, send_slot, _, send_ms, target_tpu, quic_rtt_ms, submit_err) in pending {
            let (landed_slot, confirm_ms, onchain_err) = match landed_map.remove(&seq) {
                Some((slot, cms, err)) => (Some(slot), Some(cms), err),
                None => (None, None, None),
            };
            let final_err = submit_err.or(onchain_err);
            let landed = landed_slot.is_some() && final_err.is_none();

            let slot_slippage = landed_slot.map(|ls| ls as i64 - send_slot as i64);
            let (leader_pubkey, leader_client_id) = landed_slot
                .and_then(|ls| topology.leader_for_slot(ls))
                .map(|(pk, node)| {
                    (
                        Some(pk.to_string()),
                        Some(classify_client(node.and_then(|n| n.version.as_deref()))),
                    )
                })
                .unwrap_or((None, None));

            if landed {
                landed_count += 1;
                if let Some(cms) = confirm_ms {
                    wave_confirms.push(cms);
                }
                if let Some(slip) = slot_slippage {
                    wave_slippages.push(slip as f64);
                }
            }

            all_rows.push(TxTelemetryRow {
                tag: tag.clone(),
                transport: args.transport,
                swqos_staked: quic_client.as_ref().is_some_and(|c| c.is_staked_mode()),
                profile: profile.label().to_string(),
                seq,
                tx_id: built.hex_txid,
                wire_bytes: built.wire_bytes.len(),
                est_quic_packets: estimated_quic_packets(built.wire_bytes.len()),
                send_slot,
                landed_slot,
                slot_slippage,
                target_tpu,
                leader_pubkey,
                leader_client_id,
                send_ms,
                quic_rtt_ms,
                confirm_ms,
                landed,
                error: final_err,
            });
        }

        let drop_rate_pct = ((args.count - landed_count) as f64 / args.count as f64) * 100.0;
        let summary = ProfileNetSummary {
            profile: profile.label().to_string(),
            submitted: args.count,
            landed: landed_count,
            drop_rate_pct,
            wire_bytes: wire_bytes_sample,
            est_quic_packets: estimated_quic_packets(wire_bytes_sample),
            txs_per_32k_fec_set: txs_per_fec_set(wire_bytes_sample),
            confirm_p50_ms: percentile(&mut wave_confirms, 0.50),
            confirm_p95_ms: percentile(&mut wave_confirms, 0.95),
            confirm_p99_ms: percentile(&mut wave_confirms, 0.99),
            slot_slippage_p50: percentile(&mut wave_slippages, 0.50),
            slot_slippage_p95: percentile(&mut wave_slippages, 0.95),
            slot_slippage_mean: if wave_slippages.is_empty() {
                None
            } else {
                Some(wave_slippages.iter().sum::<f64>() / wave_slippages.len() as f64)
            },
        };

        println!(
            "  Landed {}/{} (drop {:.1}%) | confirm p50={} ms, p95={} ms | slot slippage p50={}, mean={}",
            summary.landed,
            summary.submitted,
            summary.drop_rate_pct,
            fmt_opt(summary.confirm_p50_ms),
            fmt_opt(summary.confirm_p95_ms),
            fmt_opt(summary.slot_slippage_p50),
            fmt_opt(summary.slot_slippage_mean)
        );
        summaries.push(summary);
    }

    if let Some(ref client) = quic_client {
        client.close().await;
    }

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
        swqos_staked: quic_client.as_ref().is_some_and(|c| c.is_staked_mode()),
        swqos_identity: quic_client.as_ref().map(|c| c.identity_pubkey().to_string()),
        pinned_tpu_addr: args.tpu_addr.map(|a| a.to_string()),
        summaries,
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
        Some(x) => format!("{x:.1}"),
        None => "n/a".to_string(),
    }
}

fn print_net_summary(report: &NetBenchReport) {
    println!();
    println!(
        "### Network Benchmark Summary (tag=`{}`, transport=`{:?}`, SWQoS={})",
        report.tag,
        report.transport,
        if report.swqos_staked { "STAKED" } else { "UNSTAKED" }
    );
    println!("| Profile | Wire (B) | QUIC Pkts | Landed | Drop % | Confirm p50 (ms) | Confirm p95 (ms) | Slot Slip p50 | Slot Slip Mean |");
    println!("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    for s in &report.summaries {
        println!(
            "| {} | {} | {} | {}/{} | {:.1}% | {} | {} | {} | {} |",
            s.profile,
            s.wire_bytes,
            s.est_quic_packets,
            s.landed,
            s.submitted,
            s.drop_rate_pct,
            fmt_opt(s.confirm_p50_ms),
            fmt_opt(s.confirm_p95_ms),
            fmt_opt(s.slot_slippage_p50),
            fmt_opt(s.slot_slippage_mean),
        );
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
        "tag,transport,swqos_staked,profile,seq,tx_id,wire_bytes,est_quic_packets,send_slot,landed_slot,slot_slippage,target_tpu,leader_pubkey,leader_client_id,send_ms,quic_rtt_ms,confirm_ms,landed,error\n",
    );
    for r in rows {
        let err_clean = r
            .error
            .as_deref()
            .unwrap_or("")
            .replace('"', "'")
            .replace('\n', " ");
        out.push_str(&format!(
            "\"{}\",{:?},{},{},{},{},{},{},{},{},{},\"{}\",\"{}\",\"{}\",{:.2},{},{},{},\"{}\"\n",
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
            err_clean
        ));
    }
    std::fs::write(path, out)?;
    Ok(())
}
