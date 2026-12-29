use {
    crate::{
        crypto::{
            estimated_quic_packets, load_ed25519_keypair, load_ml_dsa_keypair,
            txs_per_fec_set, MlDsaKeyfile, MAX_TX_V2_WIRE_BYTES,
        },
        rpc::{RpcClient, COMMUNITY_RPC_DEFAULT},
        tx::{
            build_batch_fund_legacy_tx, build_dual_pq_v2_transfer, build_mixed_v2_transfer,
            build_pure_pq_v2_transfer,
        },
    },
    anyhow::{anyhow, bail, Context, Result},
    clap::{Args, ValueEnum},
    solana_pubkey::Pubkey,
    solana_signer::Signer,
    std::{
        path::{Path, PathBuf},
        str::FromStr,
        time::Duration,
    },
};

const LAMPORTS_PER_SOL: f64 = 1_000_000_000.0;

#[derive(Debug, Args)]
pub struct FundArgs {
    /// RPC endpoint URL
    #[arg(long, env = "SOLANA_PQ_RPC", default_value = COMMUNITY_RPC_DEFAULT)]
    pub rpc: String,

    /// Funded Ed25519 keypair file ([u8; 64] JSON). If omitted, tries requestAirdrop (EdgeNet).
    #[arg(long)]
    pub from_ed25519: Option<PathBuf>,

    /// Target address(es) or keyfile path(s) (.json PQ or Ed25519 keypair) to fund
    #[arg(long = "to", required = true)]
    pub targets: Vec<String>,

    /// Amount in SOL to send to each target
    #[arg(long, default_value_t = 0.05)]
    pub sol: f64,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum TransferMode {
    /// 1 x ML-DSA-44 signer (~3.9 KiB)
    PurePq,
    /// 1 x ML-DSA-44 fee payer + 1 x Ed25519 sender (~4.0 KiB)
    Mixed,
    /// 2 x ML-DSA-44 signers (~7.7 KiB, max under SIMD-0742 8 KiB cap)
    DualPq,
}

#[derive(Debug, Args)]
pub struct TransferV2Args {
    /// RPC endpoint URL
    #[arg(long, env = "SOLANA_PQ_RPC", default_value = COMMUNITY_RPC_DEFAULT)]
    pub rpc: String,

    /// V2 signing mode
    #[arg(long, value_enum, default_value_t = TransferMode::PurePq)]
    pub mode: TransferMode,

    /// ML-DSA-44 fee payer keyfile JSON
    #[arg(long)]
    pub payer: PathBuf,

    /// Co-signer keyfile: Ed25519 keypair.json (for --mode mixed) or second ML-DSA-44 keyfile (for --mode dual-pq)
    #[arg(long)]
    pub sender: Option<PathBuf>,

    /// Recipient Solana address or keyfile path (defaults to payer address)
    #[arg(long)]
    pub to: Option<String>,

    /// Transfer amount in lamports
    #[arg(long, default_value_t = 1_000)]
    pub lamports: u64,

    /// Optional inline V2 priority fee in lamports (TransactionConfig.priority_fee)
    #[arg(long)]
    pub priority_fee: Option<u64>,

    /// Run simulateTransaction only and exit without submitting
    #[arg(long)]
    pub simulate_only: bool,

    /// Skip RPC preflight simulation on sendTransaction
    #[arg(long)]
    pub skip_preflight: bool,
}

/// Resolve either a base58 Pubkey string, an ML-DSA keyfile JSON, or a Solana Ed25519 keypair JSON.
pub fn resolve_address(spec: &str) -> Result<Pubkey> {
    if let Ok(pk) = Pubkey::from_str(spec) {
        return Ok(pk);
    }
    let path = Path::new(spec);
    if path.exists() {
        if let Ok(kf) = MlDsaKeyfile::read_from_file(path) {
            return Pubkey::from_str(&kf.address)
                .map_err(|e| anyhow!("invalid address in {}: {e}", path.display()));
        }
        if let Ok(kp) = load_ed25519_keypair(path) {
            return Ok(kp.pubkey());
        }
    }
    bail!("could not parse '{spec}' as a base58 Solana address or existing keyfile path")
}

pub async fn run_fund(args: FundArgs) -> Result<()> {
    if args.sol <= 0.0 {
        bail!("--sol must be > 0");
    }
    let lamports = (args.sol * LAMPORTS_PER_SOL).round() as u64;
    let client = RpcClient::new(&args.rpc)?;

    let mut recipients = Vec::with_capacity(args.targets.len());
    for t in &args.targets {
        recipients.push(resolve_address(t)?);
    }

    if let Some(ref from_path) = args.from_ed25519 {
        let payer = load_ed25519_keypair(from_path)?;
        let balance = client.get_balance(&payer.pubkey()).await?;
        let needed = lamports.saturating_mul(recipients.len() as u64);
        println!(
            "Funding {} recipient(s) with {:.6} SOL ({lamports} lamports) each from {} (balance: {:.6} SOL)",
            recipients.len(),
            args.sol,
            payer.pubkey(),
            balance as f64 / LAMPORTS_PER_SOL
        );
        if balance < needed + 10_000 {
            bail!(
                "insufficient balance on {}: have {} lamports, need at least {} lamports + fees",
                payer.pubkey(),
                balance,
                needed
            );
        }

        // Batch up to 12 System::transfer instructions per legacy transaction
        for (chunk_idx, chunk) in recipients.chunks(12).enumerate() {
            let (bh, _) = client.get_latest_blockhash("confirmed").await?;
            let transfers: Vec<(Pubkey, u64)> = chunk.iter().map(|pk| (*pk, lamports)).collect();
            let built = build_batch_fund_legacy_tx(&payer, &transfers, bh)?;
            let tx_sig = client.send_transaction(&built.wire_bytes, false).await?;
            let conf = client
                .confirm_transaction(&tx_sig, "confirmed", Duration::from_secs(30))
                .await?;
            if let Some(err) = conf.err {
                bail!("funding batch {} failed on-chain: {err}", chunk_idx + 1);
            }
            println!(
                "  Batch {}: confirmed in {:.1} ms at slot {} (id: {})",
                chunk_idx + 1,
                conf.confirm_ms,
                conf.landed_slot,
                tx_sig
            );
        }
    } else {
        println!(
            "No --from-ed25519 supplied; requesting {:.6} SOL airdrop via {}",
            args.sol, args.rpc
        );
        for pk in &recipients {
            let sig = client
                .request_airdrop(pk, lamports)
                .await
                .with_context(|| format!("requestAirdrop failed for {pk} (Community Cluster has no faucet; pass --from-ed25519)"))?;
            let conf = client
                .confirm_transaction(&sig, "confirmed", Duration::from_secs(30))
                .await?;
            println!(
                "  Airdropped {pk}: confirmed in {:.1} ms at slot {} (id: {sig})",
                conf.confirm_ms, conf.landed_slot
            );
        }
    }

    println!("Updated balances:");
    for pk in &recipients {
        let bal = client.get_balance(pk).await.unwrap_or(0);
        println!("  {pk} -> {:.6} SOL ({bal} lamports)", bal as f64 / LAMPORTS_PER_SOL);
    }

    Ok(())
}

pub async fn run_transfer_v2(args: TransferV2Args) -> Result<()> {
    let client = RpcClient::new(&args.rpc)?;
    let pq_payer = load_ml_dsa_keypair(&args.payer)?;
    let recipient = match args.to {
        Some(ref spec) => resolve_address(spec)?,
        None => pq_payer.address(),
    };

    let (bh, _) = client.get_latest_blockhash("confirmed").await?;

    let built = match args.mode {
        TransferMode::PurePq => build_pure_pq_v2_transfer(
            &pq_payer,
            &recipient,
            args.lamports,
            bh,
            args.priority_fee,
        )?,
        TransferMode::Mixed => {
            let sender_path = args
                .sender
                .as_ref()
                .ok_or_else(|| anyhow!("--sender <ed25519-keypair.json> is required for --mode mixed"))?;
            let ed_sender = load_ed25519_keypair(sender_path)?;
            build_mixed_v2_transfer(
                &pq_payer,
                &ed_sender,
                &recipient,
                args.lamports,
                bh,
                args.priority_fee,
            )?
        }
        TransferMode::DualPq => {
            let sender_path = args
                .sender
                .as_ref()
                .ok_or_else(|| anyhow!("--sender <pq-keyfile.json> is required for --mode dual-pq"))?;
            let pq_sender = load_ml_dsa_keypair(sender_path)?;
            build_dual_pq_v2_transfer(
                &pq_payer,
                &pq_sender,
                &recipient,
                args.lamports,
                bh,
                args.priority_fee,
            )?
        }
    };

    let wire_len = built.wire_bytes.len();
    let quic_pkts = estimated_quic_packets(wire_len);
    println!("=== V2 Post-Quantum Transaction ({:?}) ===", args.mode);
    println!("Payer (ML-DSA-44):    {}", pq_payer.address());
    println!("Recipient:            {recipient}");
    println!("Amount:               {} lamports", args.lamports);
    println!(
        "Wire Size:            {wire_len} B / {MAX_TX_V2_WIRE_BYTES} B ({:.1}%)",
        (wire_len as f64 / MAX_TX_V2_WIRE_BYTES as f64) * 100.0
    );
    println!("Est. QUIC Datagrams:  ~{quic_pkts} UDP packets");
    println!("32 KiB FEC Packing:   {:.2} txs / FEC set", txs_per_fec_set(wire_len));
    println!("Expected Hex TxID:    {}", built.hex_txid);

    // Always simulate first unless skipping preflight (or when --simulate-only)
    if args.simulate_only || !args.skip_preflight {
        let sim = client.simulate_transaction(&built.wire_bytes).await?;
        println!(
            "Simulation:           err={:?}, units_consumed={:?}",
            sim.err, sim.units_consumed
        );
        if let Some(err) = sim.err {
            for log in &sim.logs {
                eprintln!("  log: {log}");
            }
            bail!("simulateTransaction failed: {err}");
        }
        if args.simulate_only {
            return Ok(());
        }
    }

    let send_slot = client.get_slot("processed").await.unwrap_or(0);
    let rpc_returned_id = client
        .send_transaction(&built.wire_bytes, args.skip_preflight)
        .await?;
    println!("Submitted at Slot:    {send_slot}");
    println!("RPC Returned TxID:    {rpc_returned_id}");

    let conf = client
        .confirm_transaction(&rpc_returned_id, "confirmed", Duration::from_secs(30))
        .await?;
    let slot_delta = conf.landed_slot as i64 - send_slot as i64;
    println!("Status:               {}", conf.confirmation_status);
    println!("Landed Slot:          {} (delta: {:+} slots)", conf.landed_slot, slot_delta);
    println!("Confirmation Latency: {:.1} ms", conf.confirm_ms);
    if let Some(err) = conf.err {
        bail!("transaction landed with execution error: {err}");
    }

    Ok(())
}
