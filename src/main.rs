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

    #[test]
    fn swqos_ed25519_client_cert_builds_cleanly() {
        let identity = Keypair::new();
        let (cert, _key) = build_solana_tls_client_cert(&identity)
            .expect("build SWQoS Ed25519 TLS client cert");
        assert!(!cert.as_ref().is_empty());
    }
}
