mod commands;
mod crypto;
mod quic;
mod rpc;
mod tx;

use {
    anyhow::Result,
    clap::{Parser, Subcommand},
    commands::{
        bench_cpu::BenchCpuArgs,
        bench_net::BenchNetArgs,
        fund_transfer::{FundArgs, TransferV2Args},
        inspect::InspectTxArgs,
        keygen::KeygenArgs,
    },
};

/// Validator, TPU QUIC transport & protocol benchmark suite for Solana SIMD-0759
/// Post-Quantum V2 (ML-DSA-44) transactions + SIMD-0742 8 KiB limits (Track 1).
#[derive(Debug, Parser)]
#[command(name = "solana-pq-bench", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Generate a seed-derived ML-DSA-44 keypair (interoperable with @solana/web3.js@experimental)
    Keygen(KeygenArgs),

    /// Fund one or more ML-DSA-44 (or Ed25519) addresses from an Ed25519 keypair or faucet airdrop
    Fund(FundArgs),

    /// Craft, simulate, and submit a live SIMD-0759 V2 transaction (pure-pq, mixed, or dual-pq)
    TransferV2(TransferV2Args),

    /// Fetch and cryptographically inspect any transaction (with --demo for the live PQ V2 tx)
    InspectTx(InspectTxArgs),

    /// Offline Agave-native SigVerify, Cost-Model asymmetry & 32 KiB FEC-set benchmark
    BenchCpu(BenchCpuArgs),

    /// Live network benchmark (Direct TPU QUIC w/ SWQoS or RPC) across Ed25519 vs 1-PQ vs 2-PQ V2
    BenchNet(BenchNetArgs),
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Keygen(args) => commands::keygen::run(args),
        Commands::Fund(args) => commands::fund_transfer::run_fund(args).await,
        Commands::TransferV2(args) => commands::fund_transfer::run_transfer_v2(args).await,
        Commands::InspectTx(args) => commands::inspect::run(args).await,
        Commands::BenchCpu(args) => commands::bench_cpu::run(args),
        Commands::BenchNet(args) => commands::bench_net::run(args).await,
    }
}

#[cfg(test)]
mod tests {
    use {
        crate::{
            crypto::{
                MlDsaKeyfile, MAX_TX_V2_WIRE_BYTES, ML_DSA_44_TYPED_SIG_WIRE_BYTES,
            },
            quic::build_solana_tls_client_cert,
            tx::{
                build_dual_pq_v2_transfer, build_mixed_v2_transfer, build_pure_pq_v2_transfer,
                build_v1_ed25519_transfer, build_v2_ed25519_transfer,
            },
        },
        agave_transaction_view::{
            transaction_version::TransactionVersion, transaction_view::SanitizedTransactionView,
        },
        solana_hash::Hash,
        solana_keypair::Keypair,
        solana_ml_dsa_keypair::MlDsa44Keypair,
        solana_pubkey::Pubkey,
        solana_typed_signature::SignatureScheme,
    };

    #[test]
    fn milestone1_js_seed_interop_vector() {
        // Fixed vector from solana-ml-dsa-keypair / @solana/web3.js@experimental MlDsa44Keypair.fromSeed
        let seed: [u8; 32] = core::array::from_fn(|i| i as u8);
        let kp = MlDsa44Keypair::from_seed(&seed);
        assert_eq!(
            kp.address().to_string(),
            "ANs5WiVVQwFjf89gEkMyDbSHCfKm2UznpRjMCkhfaRGz"
        );
        assert_eq!(kp.bump(), 253);

        let kf = MlDsaKeyfile::from_keypair(&kp);
        let roundtrip = kf.to_keypair().expect("keyfile round-trip");
        assert_eq!(roundtrip.address(), kp.address());
        assert_eq!(roundtrip.bump(), kp.bump());
    }

    #[test]
    fn milestone1_v2_pure_pq_wincode_view_verify_txid() {
        let seed: [u8; 32] = core::array::from_fn(|i| i as u8);
        let payer = MlDsa44Keypair::from_seed(&seed);
        let recipient = Pubkey::new_unique();
        let bh = Hash::new_from_array([0x11; 32]);

        let built = build_pure_pq_v2_transfer(&payer, &recipient, 1_000, bh, Some(500))
            .expect("build pure-pq v2 tx");

        assert_eq!(built.hex_txid.len(), 64, "V2 hex txid must be 64 lowercase hex chars");
        assert!(built.hex_txid.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f')));
        assert!(built.wire_bytes.len() > ML_DSA_44_TYPED_SIG_WIRE_BYTES);
        assert!(built.wire_bytes.len() <= MAX_TX_V2_WIRE_BYTES);

        let view = SanitizedTransactionView::try_new_sanitized(built.wire_bytes.as_slice())
            .expect("SanitizedTransactionView parse");
        assert!(matches!(view.version(), TransactionVersion::V2));
        assert_eq!(view.num_signatures(), 1);

        let keys = view.static_account_keys();
        let msg = view.message_data();
        let sig = view.signatures().next().expect("1 signature");
        assert_eq!(sig.scheme(), SignatureScheme::MlDsa44);
        assert_eq!(sig.prefixed_len(), ML_DSA_44_TYPED_SIG_WIRE_BYTES);
        assert!(sig.verify(&keys[0], msg));
    }

    #[test]
    fn milestone1_mixed_and_dual_pq_within_simd0742_cap() {
        let pq1 = MlDsa44Keypair::new();
        let pq2 = MlDsa44Keypair::new();
        let ed = Keypair::new();
        let recipient = Pubkey::new_unique();
        let bh = Hash::new_from_array([0x22; 32]);

        let mixed = build_mixed_v2_transfer(&pq1, &ed, &recipient, 2_000, bh.clone(), Some(1_000))
            .expect("build mixed v2 tx");
        assert!(mixed.wire_bytes.len() <= MAX_TX_V2_WIRE_BYTES);
        let mixed_view = SanitizedTransactionView::try_new_sanitized(mixed.wire_bytes.as_slice())
            .expect("sanitize mixed v2");
        assert_eq!(mixed_view.num_signatures(), 2);
        for (i, sig) in mixed_view.signatures().enumerate() {
            assert!(sig.verify(&mixed_view.static_account_keys()[i], mixed_view.message_data()));
        }

        let dual = build_dual_pq_v2_transfer(&pq1, &pq2, &recipient, 3_000, bh.clone(), Some(1_000))
            .expect("build dual-pq v2 tx");
        assert!(dual.wire_bytes.len() <= MAX_TX_V2_WIRE_BYTES);
        assert!(dual.wire_bytes.len() > 7_500, "dual-pq wire size should be ~7.7 KiB");
        let dual_view = SanitizedTransactionView::try_new_sanitized(dual.wire_bytes.as_slice())
            .expect("sanitize dual-pq v2");
        assert_eq!(dual_view.num_signatures(), 2);
        for (i, sig) in dual_view.signatures().enumerate() {
            assert_eq!(sig.scheme(), SignatureScheme::MlDsa44);
            assert!(sig.verify(&dual_view.static_account_keys()[i], dual_view.message_data()));
        }

        // Also confirm V1 & V2 Ed25519 sanitize cleanly
        let v1_ed = build_v1_ed25519_transfer(&ed, &recipient, 1_000, bh.clone(), None).unwrap();
        let v2_ed = build_v2_ed25519_transfer(&ed, &recipient, 1_000, bh, None).unwrap();
        assert!(SanitizedTransactionView::try_new_sanitized(v1_ed.wire_bytes.as_slice()).is_ok());
        assert!(SanitizedTransactionView::try_new_sanitized(v2_ed.wire_bytes.as_slice()).is_ok());
    }

    #[tokio::test]
    async fn swqos_ed25519_client_cert_builds_cleanly() {
        let identity = Keypair::new();
        let (cert, _key) = build_solana_tls_client_cert(&identity)
            .expect("build SWQoS Ed25519 TLS client cert");
        assert!(!cert.as_ref().is_empty());

        let client = crate::quic::TpuQuicClient::new_with_timeout(
            Some(&identity),
            std::time::Duration::from_millis(2_500),
        )
        .expect("build staked TpuQuicClient with custom stream timeout");
        assert!(client.is_staked_mode());
        assert_eq!(client.stream_timeout().as_millis(), 2_500);
    }

    #[test]
    fn interleaved_subwave_schedule_is_balanced_and_collision_free() {
        use crate::commands::bench_net::{plan_subwaves, NetProfile, WaveSchedule};
        use std::collections::HashSet;

        let profiles = [NetProfile::Ed25519V1, NetProfile::Pq1V2, NetProfile::Pq2V2];
        // 99 rounds * 3 profiles = 297 txs, chunked at max_wave_txs = 180 -> waves of 180 (60 rounds) + 117 (39 rounds)
        let waves = plan_subwaves(&profiles, 99, 180, WaveSchedule::Interleaved, 4);
        assert_eq!(waves.len(), 2);
        assert_eq!(waves[0].len(), 180);
        assert_eq!(waves[1].len(), 117);

        let all: Vec<_> = waves.into_iter().flatten().collect();
        assert_eq!(all.len(), 297);

        // Exact count per profile & unique lamport amounts across the entire run
        for &p in &profiles {
            assert_eq!(all.iter().filter(|x| x.profile == p).count(), 99);
        }
        let unique_amounts: HashSet<u64> = all.iter().map(|x| x.unique_lamports).collect();
        assert_eq!(unique_amounts.len(), 297);

        // Latin-square order balance & disjoint pq_payer workers within every 3-tx round
        let mut first_slot_counts = [0usize; 3];
        for round in all.chunks_exact(3) {
            match round[0].profile {
                NetProfile::Ed25519V1 => first_slot_counts[0] += 1,
                NetProfile::Pq1V2 => first_slot_counts[1] += 1,
                NetProfile::Pq2V2 => first_slot_counts[2] += 1,
            }
            let pq1_worker = round
                .iter()
                .find(|x| x.profile == NetProfile::Pq1V2)
                .unwrap()
                .worker_idx;
            let pq2_worker = round
                .iter()
                .find(|x| x.profile == NetProfile::Pq2V2)
                .unwrap()
                .worker_idx;
            assert_ne!(
                pq1_worker, pq2_worker,
                "pq1-v2 and pq2-v2 must not lock the same pq_payer within an interleaved round"
            );
        }
        assert_eq!(first_slot_counts, [33, 33, 33]);
    }

    #[test]
    fn telemetry_summary_separates_warm_drops_censoring_and_rtt_bands() {
        use crate::commands::bench_net::{
            summarize_profile, summarize_rtt_bands, NetProfile, TransportMode, TxTelemetryRow,
        };

        let mk_row = |seq: usize,
                      cold: bool,
                      rtt: f64,
                      landed: bool,
                      slip: Option<i64>|
         -> TxTelemetryRow {
            TxTelemetryRow {
                tag: "test".to_string(),
                transport: TransportMode::Quic,
                swqos_staked: false,
                wave_idx: 0,
                profile: "pq2-v2".to_string(),
                seq,
                tx_id: format!("tx-{seq}"),
                wire_bytes: 7672,
                est_quic_packets: 7,
                send_slot: 100,
                landed_slot: slip.map(|s| (100 + s) as u64),
                slot_slippage: slip,
                target_tpu: Some("127.0.0.1:8002".to_string()),
                leader_pubkey: Some("Leader111".to_string()),
                leader_client_id: Some("Agave".to_string()),
                cold_connect: cold,
                send_ms: if cold { 25.0 } else { 0.06 },
                quic_rtt_ms: Some(rtt),
                confirm_ms: landed.then_some(220.0),
                landed,
                error: (!landed).then_some("timeout".to_string()),
            }
        };

        // 5 sends:
        // - 1 cold drop (RTT 20ms)
        // - 2 warm landed within <=2 slots (RTT 20ms, slip 1 and 2)
        // - 1 warm landed spilled >=4 slots (RTT 80ms, slip 5)
        // - 1 warm drop (RTT 85ms)
        let rows = vec![
            mk_row(0, true, 20.0, false, None),
            mk_row(1, false, 20.0, true, Some(1)),
            mk_row(2, false, 20.0, true, Some(2)),
            mk_row(3, false, 80.0, true, Some(5)),
            mk_row(4, false, 85.0, false, None),
        ];

        let s = summarize_profile(NetProfile::Pq2V2, &rows);
        assert_eq!(s.submitted, 5);
        assert_eq!(s.landed, 3);
        assert!((s.drop_rate_pct - 40.0).abs() < 1e-6); // 2/5 raw drops
        assert_eq!(s.cold_connect_count, 1);
        assert_eq!(s.warm_submitted, 4);
        assert_eq!(s.warm_landed, 3);
        assert!((s.warm_drop_rate_pct.unwrap() - 25.0).abs() < 1e-6); // 1/4 warm drop
        // Conditional spilled >=4 slots: 1 of 3 landed = 33.333%
        assert!((s.spilled_4plus_slots_pct.unwrap() - (100.0 / 3.0)).abs() < 1e-5);
        // Unconditional 4-slot miss: (2 dropped + 1 spilled >=4) / 5 = 60.0%
        assert!((s.unconditional_4slot_miss_pct - 60.0).abs() < 1e-6);

        let bands = summarize_rtt_bands(&[NetProfile::Pq2V2], &rows, 50.0);
        assert_eq!(bands.len(), 2);
        assert_eq!(bands[0].band, "RTT < 50 ms");
        assert_eq!(bands[0].submitted, 3);
        assert_eq!(bands[0].landed, 2);
        assert_eq!(bands[1].band, "RTT >= 50 ms");
        assert_eq!(bands[1].submitted, 2);
        assert_eq!(bands[1].landed, 1);
        assert!((bands[1].unconditional_4slot_miss_pct - 100.0).abs() < 1e-6);
    }
}
