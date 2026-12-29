use {
    crate::{
        crypto::{estimated_quic_packets, txs_per_fec_set, FEC_SET_BYTES},
        tx::{
            build_dual_pq_v2_transfer, build_pure_pq_v2_transfer, build_v1_ed25519_transfer,
            build_v2_ed25519_transfer,
        },
    },
    agave_transaction_view::transaction_view::SanitizedTransactionView,
    anyhow::{anyhow, Context, Result},
    clap::Args,
    rayon::prelude::*,
    serde::Serialize,
    solana_hash::Hash,
    solana_keypair::Keypair,
    solana_ml_dsa_keypair::MlDsa44Keypair,
    solana_pubkey::Pubkey,
    std::{
        path::{Path, PathBuf},
        time::Instant,
    },
};

const AGAVE_SIGNATURE_COST_CU: u64 = 720;
const BASE_FEE_LAMPORTS_PER_SIG: u64 = 5_000;

#[derive(Debug, Args)]
pub struct BenchCpuArgs {
    /// Number of verify iterations for full-node Rayon throughput (and capped sample for 1-thread latency)
    #[arg(long, default_value_t = 5_000)]
    pub iterations: usize,

    /// Iterations for KeyGen and Sign latency microbenchmarks
    #[arg(long, default_value_t = 200)]
    pub sign_iterations: usize,

    /// Distinct pre-signed transactions in the verify pool (avoids single-buffer L1 cache bias)
    #[arg(long, default_value_t = 256)]
    pub pool_size: usize,

    /// Override Rayon thread count (defaults to all available logical CPUs)
    #[arg(long)]
    pub threads: Option<usize>,

    /// Write full structured results to a JSON file
    #[arg(long)]
    pub json: Option<PathBuf>,

    /// Write summary rows to a CSV file
    #[arg(long)]
    pub csv: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LatencyStatsUs {
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub mean: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct KeygenBenchRow {
    pub scheme: String,
    pub iterations: usize,
    pub latency_us: LatencyStatsUs,
    pub keygens_per_sec_1t: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfileBenchRow {
    pub profile: String,
    pub num_signatures: usize,
    pub wire_bytes: usize,
    pub sig_bytes: usize,
    pub est_quic_packets: usize,
    pub txs_per_32k_fec_set: f64,
    pub sign_latency_us: LatencyStatsUs,
    pub verify_1t_latency_us: LatencyStatsUs,
    pub verify_1t_tx_per_sec: f64,
    pub verify_mt_threads: usize,
    pub verify_mt_tx_per_sec: f64,
    pub verify_mt_wall_ms: f64,
    pub agave_sig_cu_charged: u64,
    pub agave_fee_lamports_charged: u64,
    pub cpu_ratio_vs_ed25519: f64,
    pub sig_bytes_ratio_vs_ed25519: f64,
    pub wire_bytes_ratio_vs_ed25519: f64,
    pub implied_fair_sig_cu: f64,
    pub mbps_at_5k_tps: f64,
    pub mbps_at_10k_tps: f64,
    pub mbps_at_20k_tps: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CpuBenchReport {
    pub scope_note: String,
    pub arch: String,
    pub os: String,
    pub rayon_threads: usize,
    pub verify_iterations: usize,
    pub sign_iterations: usize,
    pub keygen: Vec<KeygenBenchRow>,
    pub profiles: Vec<ProfileBenchRow>,
}

fn compute_stats_us(samples: &mut [f64]) -> LatencyStatsUs {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len().max(1);
    let idx = |pct: f64| -> usize { ((pct * (n as f64 - 1.0)).round() as usize).min(n - 1) };
    let mean = samples.iter().sum::<f64>() / n as f64;
    LatencyStatsUs {
        p50: samples[idx(0.50)],
        p95: samples[idx(0.95)],
        p99: samples[idx(0.99)],
        mean,
    }
}

/// Zero-copy Agave `SanitizedTransactionView` parse + full signature verification.
#[inline]
fn verify_wire_tx(wire_bytes: &[u8]) -> Result<()> {
    let view = SanitizedTransactionView::try_new_sanitized(wire_bytes)
        .map_err(|e| anyhow!("sanitize failed: {e:?}"))?;
    let keys = view.static_account_keys();
    let msg = view.message_data();
    for (idx, sig) in view.signatures().enumerate() {
        let addr = keys.get(idx).ok_or_else(|| anyhow!("missing signer {idx}"))?;
        if !sig.verify(addr, msg) {
            return Err(anyhow!("signature {idx} failed verification"));
        }
    }
    Ok(())
}

fn bench_keygen(iterations: usize) -> Vec<KeygenBenchRow> {
    let mut ed_samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t0 = Instant::now();
        let kp = Keypair::new();
        std::hint::black_box(&kp);
        ed_samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let ed_stats = compute_stats_us(&mut ed_samples);

    let mut pq_samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t0 = Instant::now();
        let kp = MlDsa44Keypair::new();
        std::hint::black_box(&kp);
        pq_samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let pq_stats = compute_stats_us(&mut pq_samples);

    vec![
        KeygenBenchRow {
            scheme: "Ed25519".to_string(),
            iterations,
            keygens_per_sec_1t: 1e6 / ed_stats.mean.max(0.001),
            latency_us: ed_stats,
        },
        KeygenBenchRow {
            scheme: "ML-DSA-44 (seed -> FIPS 204 -> off-curve PDA)".to_string(),
            iterations,
            keygens_per_sec_1t: 1e6 / pq_stats.mean.max(0.001),
            latency_us: pq_stats,
        },
    ]
}

fn bench_profile(
    profile_name: &str,
    num_signatures: usize,
    sig_bytes: usize,
    sign_iters: usize,
    verify_iters: usize,
    pool: &[Vec<u8>],
    pool_build_fn: impl Fn(u64) -> Result<Vec<u8>>,
    thread_pool: &rayon::ThreadPool,
) -> Result<ProfileBenchRow> {
    // 1. Sign benchmark (1-thread)
    let mut sign_samples = Vec::with_capacity(sign_iters);
    for i in 0..sign_iters {
        let t0 = Instant::now();
        let wire = pool_build_fn(i as u64 + 1)?;
        std::hint::black_box(wire.len());
        sign_samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let sign_latency_us = compute_stats_us(&mut sign_samples);

    // 2. Single-thread verify latency benchmark (cap at 2,000 samples for fast turnaround while staying statistically solid)
    let st_iters = verify_iters.min(2_000).max(100);
    // Warmup
    for i in 0..16 {
        verify_wire_tx(&pool[i % pool.len()])?;
    }
    let mut st_samples = Vec::with_capacity(st_iters);
    let st_wall_start = Instant::now();
    for i in 0..st_iters {
        let wire = &pool[i % pool.len()];
        let t0 = Instant::now();
        verify_wire_tx(wire)?;
        st_samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let st_wall_secs = st_wall_start.elapsed().as_secs_f64();
    let verify_1t_latency_us = compute_stats_us(&mut st_samples);
    let verify_1t_tx_per_sec = st_iters as f64 / st_wall_secs.max(1e-9);

    // 3. Full-node Rayon multi-thread throughput benchmark
    let mt_threads = thread_pool.current_num_threads();
    let mt_start = Instant::now();
    let ok_count: usize = thread_pool.install(|| {
        (0..verify_iters)
            .into_par_iter()
            .map(|i| {
                verify_wire_tx(&pool[i % pool.len()]).expect("valid pre-signed tx");
                1usize
            })
            .sum()
    });
    assert_eq!(ok_count, verify_iters);
    let mt_wall_secs = mt_start.elapsed().as_secs_f64();
    let verify_mt_tx_per_sec = verify_iters as f64 / mt_wall_secs.max(1e-9);

    let wire_bytes = pool[0].len();
    let mbps = |tps: f64| (wire_bytes as f64 * tps * 8.0) / 1_000_000.0;

    Ok(ProfileBenchRow {
        profile: profile_name.to_string(),
        num_signatures,
        wire_bytes,
        sig_bytes,
        est_quic_packets: estimated_quic_packets(wire_bytes),
        txs_per_32k_fec_set: txs_per_fec_set(wire_bytes),
        sign_latency_us,
        verify_1t_latency_us,
        verify_1t_tx_per_sec,
        verify_mt_threads: mt_threads,
        verify_mt_tx_per_sec,
        verify_mt_wall_ms: mt_wall_secs * 1000.0,
        agave_sig_cu_charged: AGAVE_SIGNATURE_COST_CU * num_signatures as u64,
        agave_fee_lamports_charged: BASE_FEE_LAMPORTS_PER_SIG * num_signatures as u64,
        cpu_ratio_vs_ed25519: 1.0,
        sig_bytes_ratio_vs_ed25519: sig_bytes as f64 / 64.0,
        wire_bytes_ratio_vs_ed25519: 1.0,
        implied_fair_sig_cu: (AGAVE_SIGNATURE_COST_CU * num_signatures as u64) as f64,
        mbps_at_5k_tps: mbps(5_000.0),
        mbps_at_10k_tps: mbps(10_000.0),
        mbps_at_20k_tps: mbps(20_000.0),
    })
}

pub fn run(args: BenchCpuArgs) -> Result<()> {
    let num_threads = args.threads.unwrap_or_else(rayon::current_num_threads);
    let thread_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .context("creating Rayon thread pool")?;

    println!(
        "Running offline Agave-native SigVerify & Cost-Model benchmark ({} Rayon threads, {} verify iters, {} sign iters)...",
        num_threads, args.iterations, args.sign_iterations
    );

    let keygen = bench_keygen(args.sign_iterations);

    let ed_payer = Keypair::new();
    let pq_payer = MlDsa44Keypair::new();
    let pq_sender = MlDsa44Keypair::new();
    let recipient = Pubkey::new_unique();
    let bh = Hash::new_from_array([0x42; 32]);
    let pool_n = args.pool_size.max(16);

    // Pre-build distinct wire pools for all 4 profiles
    let v1_ed_pool: Vec<Vec<u8>> = (0..pool_n)
        .map(|i| build_v1_ed25519_transfer(&ed_payer, &recipient, i as u64 + 1, bh.clone(), None).map(|b| b.wire_bytes))
        .collect::<Result<_>>()?;
    let v2_ed_pool: Vec<Vec<u8>> = (0..pool_n)
        .map(|i| build_v2_ed25519_transfer(&ed_payer, &recipient, i as u64 + 1, bh.clone(), None).map(|b| b.wire_bytes))
        .collect::<Result<_>>()?;
    let v2_pq1_pool: Vec<Vec<u8>> = (0..pool_n)
        .map(|i| build_pure_pq_v2_transfer(&pq_payer, &recipient, i as u64 + 1, bh.clone(), None).map(|b| b.wire_bytes))
        .collect::<Result<_>>()?;
    let v2_pq2_pool: Vec<Vec<u8>> = (0..pool_n)
        .map(|i| build_dual_pq_v2_transfer(&pq_payer, &pq_sender, &recipient, i as u64 + 1, bh.clone(), None).map(|b| b.wire_bytes))
        .collect::<Result<_>>()?;

    let mut profiles = vec![
        bench_profile(
            "V1 Ed25519 (1 sig)",
            1,
            64,
            args.sign_iterations,
            args.iterations,
            &v1_ed_pool,
            |amt| build_v1_ed25519_transfer(&ed_payer, &recipient, amt, bh.clone(), None).map(|b| b.wire_bytes),
            &thread_pool,
        )?,
        bench_profile(
            "V2 Ed25519 (1 typed sig)",
            1,
            65,
            args.sign_iterations,
            args.iterations,
            &v2_ed_pool,
            |amt| build_v2_ed25519_transfer(&ed_payer, &recipient, amt, bh.clone(), None).map(|b| b.wire_bytes),
            &thread_pool,
        )?,
        bench_profile(
            "V2 ML-DSA-44 (1 PQ sig)",
            1,
            3_734,
            args.sign_iterations,
            args.iterations,
            &v2_pq1_pool,
            |amt| build_pure_pq_v2_transfer(&pq_payer, &recipient, amt, bh.clone(), None).map(|b| b.wire_bytes),
            &thread_pool,
        )?,
        bench_profile(
            "V2 ML-DSA-44 (2 PQ sigs)",
            2,
            7_468,
            args.sign_iterations,
            args.iterations,
            &v2_pq2_pool,
            |amt| build_dual_pq_v2_transfer(&pq_payer, &pq_sender, &recipient, amt, bh.clone(), None).map(|b| b.wire_bytes),
            &thread_pool,
        )?,
    ];

    // Normalize asymmetry ratios against V1 Ed25519 baseline
    let base_verify_us = profiles[0].verify_1t_latency_us.mean.max(0.001);
    let base_wire = profiles[0].wire_bytes as f64;
    for row in &mut profiles {
        row.cpu_ratio_vs_ed25519 = row.verify_1t_latency_us.mean / base_verify_us;
        row.wire_bytes_ratio_vs_ed25519 = row.wire_bytes as f64 / base_wire;
        row.implied_fair_sig_cu = AGAVE_SIGNATURE_COST_CU as f64 * row.cpu_ratio_vs_ed25519;
    }

    let report = CpuBenchReport {
        scope_note: "Track 1 (SIMD-0759 V2 Typed-Signature Transactions + SIMD-0742 8 KiB limits). Excludes SIMD-0772 / Quantumglow consensus votes.".to_string(),
        arch: std::env::consts::ARCH.to_string(),
        os: std::env::consts::OS.to_string(),
        rayon_threads: num_threads,
        verify_iterations: args.iterations,
        sign_iterations: args.sign_iterations,
        keygen,
        profiles,
    };

    print_markdown_report(&report);

    if let Some(ref json_path) = args.json {
        write_json(json_path, &report)?;
        println!("\nWrote JSON report: {}", json_path.display());
    }
    if let Some(ref csv_path) = args.csv {
        write_csv(csv_path, &report)?;
        println!("Wrote CSV report:  {}", csv_path.display());
    }

    Ok(())
}

fn print_markdown_report(report: &CpuBenchReport) {
    println!();
    println!("### KeyGen Latency (1-Thread, {}/{})", report.os, report.arch);
    println!("| Scheme | p50 (µs) | p95 (µs) | p99 (µs) | Mean (µs) | KeyGens/s |");
    println!("| :--- | ---: | ---: | ---: | ---: | ---: |");
    for k in &report.keygen {
        println!(
            "| {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.0} |",
            k.scheme, k.latency_us.p50, k.latency_us.p95, k.latency_us.p99, k.latency_us.mean, k.keygens_per_sec_1t
        );
    }

    println!();
    println!(
        "### Agave-Native `SanitizedTransactionView` + `TypedSignature::verify` ({} Rayon Threads)",
        report.rayon_threads
    );
    println!("| Profile | Wire (B) | Sig (B) | Sign p50 (µs) | Verify p50 (µs) | Verify p95 (µs) | Verify p99 (µs) | 1T tx/s | {}T tx/s |", report.rayon_threads);
    println!("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    for p in &report.profiles {
        println!(
            "| {} | {} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.0} | {:.0} |",
            p.profile,
            p.wire_bytes,
            p.sig_bytes,
            p.sign_latency_us.p50,
            p.verify_1t_latency_us.p50,
            p.verify_1t_latency_us.p95,
            p.verify_1t_latency_us.p99,
            p.verify_1t_tx_per_sec,
            p.verify_mt_tx_per_sec
        );
    }

    println!();
    println!("### Cost-Model Mispricing Asymmetry & 32 KiB FEC-Set Shred Saturation");
    println!(
        "| Profile | CPU Ratio | Sig Wire Ratio | Agave CU Charged | Implied CPU-Fair CU | Fee (lamports) | QUIC Pkts | Txs / {}B FEC | Mbps @ 5k TPS | Mbps @ 10k TPS | Mbps @ 20k TPS |",
        FEC_SET_BYTES
    );
    println!("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    for p in &report.profiles {
        println!(
            "| {} | {:.2}x | {:.2}x | {} | {:.0} | {} | {} | {:.2} | {:.1} | {:.1} | {:.1} |",
            p.profile,
            p.cpu_ratio_vs_ed25519,
            p.sig_bytes_ratio_vs_ed25519,
            p.agave_sig_cu_charged,
            p.implied_fair_sig_cu,
            p.agave_fee_lamports_charged,
            p.est_quic_packets,
            p.txs_per_32k_fec_set,
            p.mbps_at_5k_tps,
            p.mbps_at_10k_tps,
            p.mbps_at_20k_tps
        );
    }
}

fn write_json(path: &Path, report: &CpuBenchReport) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let body = serde_json::to_string_pretty(report)?;
    std::fs::write(path, format!("{body}\n"))?;
    Ok(())
}

fn write_csv(path: &Path, report: &CpuBenchReport) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut out = String::from(
        "profile,num_signatures,wire_bytes,sig_bytes,est_quic_packets,txs_per_32k_fec_set,sign_p50_us,verify_1t_p50_us,verify_1t_p95_us,verify_1t_p99_us,verify_1t_tx_per_sec,verify_mt_threads,verify_mt_tx_per_sec,agave_sig_cu_charged,implied_fair_sig_cu,agave_fee_lamports,cpu_ratio_vs_ed25519,sig_bytes_ratio_vs_ed25519,mbps_at_5k_tps,mbps_at_10k_tps,mbps_at_20k_tps\n",
    );
    for p in &report.profiles {
        out.push_str(&format!(
            "\"{}\",{},{},{},{},{:.4},{:.2},{:.2},{:.2},{:.2},{:.2},{},{:.2},{},{:.1},{},{:.4},{:.4},{:.2},{:.2},{:.2}\n",
            p.profile,
            p.num_signatures,
            p.wire_bytes,
            p.sig_bytes,
            p.est_quic_packets,
            p.txs_per_32k_fec_set,
            p.sign_latency_us.p50,
            p.verify_1t_latency_us.p50,
            p.verify_1t_latency_us.p95,
            p.verify_1t_latency_us.p99,
            p.verify_1t_tx_per_sec,
            p.verify_mt_threads,
            p.verify_mt_tx_per_sec,
            p.agave_sig_cu_charged,
            p.implied_fair_sig_cu,
            p.agave_fee_lamports_charged,
            p.cpu_ratio_vs_ed25519,
            p.sig_bytes_ratio_vs_ed25519,
            p.mbps_at_5k_tps,
            p.mbps_at_10k_tps,
            p.mbps_at_20k_tps
        ));
    }
    std::fs::write(path, out)?;
    Ok(())
}
