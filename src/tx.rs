use {
    anyhow::{Context, Result},
    solana_hash::Hash,
    solana_keypair::Keypair,
    solana_message::{v1, Message as LegacyMessage, VersionedMessage},
    solana_ml_dsa_keypair::MlDsa44Keypair,
    solana_pubkey::Pubkey,
    solana_signer::Signer,
    solana_system_interface::instruction as system_instruction,
    solana_transaction::{txid, versioned::VersionedTransaction},
    solana_typed_signature::TypedSigner,
};

/// Result of constructing and wincode-serializing a transaction.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct BuiltTransaction {
    pub tx: VersionedTransaction,
    pub wire_bytes: Vec<u8>,
    /// 64-char lowercase hex BLAKE3 message hash (universal V2 transactionId).
    pub hex_txid: String,
    /// Base58 first Ed25519 signature for legacy/V0/V1 transactions, or `None` for V2.
    pub base58_sig: Option<String>,
}

impl BuiltTransaction {
    /// Identifier accepted by `getSignatureStatuses` / `getTransaction` on both
    /// EdgeNet (4a6dd2f873) and Community Cluster (6f54b247b0):
    /// - V2 transactions: 64-char lowercase hex BLAKE3 message hash
    /// - Legacy/V0/V1 Ed25519 transactions: base58 signature
    pub fn rpc_id(&self) -> &str {
        self.base58_sig.as_deref().unwrap_or(&self.hex_txid)
    }
}

/// Default inline V1/V2 TransactionConfig (no ComputeBudget program instruction needed).
pub fn default_v2_config(priority_fee_lamports: Option<u64>, cu_limit: u32) -> v1::TransactionConfig {
    let cfg = v1::TransactionConfig::empty()
        .with_compute_unit_limit(cu_limit)
        .with_loaded_accounts_data_size_limit(32 * 1024);
    match priority_fee_lamports {
        Some(fee) if fee > 0 => cfg.with_priority_fee(fee),
        _ => cfg,
    }
}

/// Build & sign a Legacy Ed25519 System transfer (compatible with all clusters).
#[allow(dead_code)]
pub fn build_legacy_ed25519_transfer(
    payer: &Keypair,
    recipient: &Pubkey,
    lamports: u64,
    recent_blockhash: Hash,
) -> Result<BuiltTransaction> {
    let ix = system_instruction::transfer(&payer.pubkey(), recipient, lamports);
    let msg = LegacyMessage::new_with_blockhash(&[ix], Some(&payer.pubkey()), &recent_blockhash);
    let tx = VersionedTransaction::try_new(VersionedMessage::Legacy(msg), &[payer])
        .context("signing legacy Ed25519 transaction")?;
    let wire_bytes = wincode::serialize(&tx).context("wincode-serializing legacy tx")?;
    let base58_sig = tx
        .signatures
        .first()
        .and_then(|s| s.as_ed25519().map(|sig| sig.to_string()));
    let hex_txid = tx
        .signatures
        .first()
        .and_then(|s| s.as_ed25519().map(|sig| hex::encode(sig.as_ref())))
        .unwrap_or_else(|| txid::to_hex(&tx.message.hash()));
    Ok(BuiltTransaction {
        tx,
        wire_bytes,
        hex_txid,
        base58_sig,
    })
}

/// Build & sign a V1 Ed25519 System transfer (`~215–250 B`, inline TransactionConfig).
pub fn build_v1_ed25519_transfer(
    payer: &Keypair,
    recipient: &Pubkey,
    lamports: u64,
    recent_blockhash: Hash,
    priority_fee_lamports: Option<u64>,
) -> Result<BuiltTransaction> {
    let ix = system_instruction::transfer(&payer.pubkey(), recipient, lamports);
    let msg = v1::Message::try_compile_with_config(
        &payer.pubkey(),
        std::slice::from_ref(&ix),
        recent_blockhash,
        default_v2_config(priority_fee_lamports, 5_000),
    )
    .context("compiling V1 Ed25519 message")?;
    let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), &[payer])
        .context("signing V1 Ed25519 transaction")?;
    let wire_bytes = wincode::serialize(&tx).context("wincode-serializing V1 Ed25519 tx")?;
    let base58_sig = tx
        .signatures
        .first()
        .and_then(|s| s.as_ed25519().map(|sig| sig.to_string()));
    let hex_txid = tx
        .signatures
        .first()
        .and_then(|s| s.as_ed25519().map(|sig| hex::encode(sig.as_ref())))
        .unwrap_or_else(|| txid::to_hex(&tx.message.hash()));
    Ok(BuiltTransaction {
        tx,
        wire_bytes,
        hex_txid,
        base58_sig,
    })
}

/// Build & sign a V2 Ed25519 System transfer (65 B typed Ed25519 signature).
pub fn build_v2_ed25519_transfer(
    payer: &Keypair,
    recipient: &Pubkey,
    lamports: u64,
    recent_blockhash: Hash,
    priority_fee_lamports: Option<u64>,
) -> Result<BuiltTransaction> {
    let ix = system_instruction::transfer(&payer.pubkey(), recipient, lamports);
    let msg = v1::Message::try_compile_with_config(
        &payer.pubkey(),
        std::slice::from_ref(&ix),
        recent_blockhash,
        default_v2_config(priority_fee_lamports, 5_000),
    )
    .context("compiling V2 Ed25519 message")?;
    let signers: [&dyn TypedSigner; 1] = [payer];
    let tx = VersionedTransaction::try_new_typed(VersionedMessage::V2(msg), &signers)
        .context("signing V2 Ed25519 transaction")?;
    let wire_bytes = wincode::serialize(&tx).context("wincode-serializing V2 Ed25519 tx")?;
    let hex_txid = txid::to_hex(&tx.message.hash());
    Ok(BuiltTransaction {
        tx,
        wire_bytes,
        hex_txid,
        base58_sig: None,
    })
}

/// Build & sign a pure ML-DSA-44 V2 transfer (`1 × ML-DSA-44`, ~3,870 bytes on the wire).
pub fn build_pure_pq_v2_transfer(
    pq_payer: &MlDsa44Keypair,
    recipient: &Pubkey,
    lamports: u64,
    recent_blockhash: Hash,
    priority_fee_lamports: Option<u64>,
) -> Result<BuiltTransaction> {
    let ix = system_instruction::transfer(&pq_payer.address(), recipient, lamports);
    let msg = v1::Message::try_compile_with_config(
        &pq_payer.address(),
        std::slice::from_ref(&ix),
        recent_blockhash,
        default_v2_config(priority_fee_lamports, 5_000),
    )
    .context("compiling pure-PQ V2 message")?;
    let signers: [&dyn TypedSigner; 1] = [pq_payer];
    let tx = VersionedTransaction::try_new_typed(VersionedMessage::V2(msg), &signers)
        .context("signing pure-PQ V2 transaction")?;
    let wire_bytes = wincode::serialize(&tx).context("wincode-serializing pure-PQ V2 tx")?;
    let hex_txid = txid::to_hex(&tx.message.hash());
    Ok(BuiltTransaction {
        tx,
        wire_bytes,
        hex_txid,
        base58_sig: None,
    })
}

/// Build & sign a mixed V2 transfer (`1 × ML-DSA-44` fee payer + `1 × Ed25519` sender, ~4.0 KiB).
pub fn build_mixed_v2_transfer(
    pq_payer: &MlDsa44Keypair,
    ed_sender: &Keypair,
    recipient: &Pubkey,
    lamports: u64,
    recent_blockhash: Hash,
    priority_fee_lamports: Option<u64>,
) -> Result<BuiltTransaction> {
    let ix = system_instruction::transfer(&ed_sender.pubkey(), recipient, lamports);
    let msg = v1::Message::try_compile_with_config(
        &pq_payer.address(),
        std::slice::from_ref(&ix),
        recent_blockhash,
        default_v2_config(priority_fee_lamports, 5_000),
    )
    .context("compiling mixed V2 message")?;
    let signers: [&dyn TypedSigner; 2] = [pq_payer, ed_sender];
    let tx = VersionedTransaction::try_new_typed(VersionedMessage::V2(msg), &signers)
        .context("signing mixed V2 transaction")?;
    let wire_bytes = wincode::serialize(&tx).context("wincode-serializing mixed V2 tx")?;
    let hex_txid = txid::to_hex(&tx.message.hash());
    Ok(BuiltTransaction {
        tx,
        wire_bytes,
        hex_txid,
        base58_sig: None,
    })
}

/// Build & sign a dual-PQ V2 transfer (`2 × ML-DSA-44` signers, ~7.7 KiB — max under SIMD-0742 8 KiB cap).
pub fn build_dual_pq_v2_transfer(
    pq_payer: &MlDsa44Keypair,
    pq_sender: &MlDsa44Keypair,
    recipient: &Pubkey,
    lamports: u64,
    recent_blockhash: Hash,
    priority_fee_lamports: Option<u64>,
) -> Result<BuiltTransaction> {
    let ix = system_instruction::transfer(&pq_sender.address(), recipient, lamports);
    let msg = v1::Message::try_compile_with_config(
        &pq_payer.address(),
        std::slice::from_ref(&ix),
        recent_blockhash,
        default_v2_config(priority_fee_lamports, 5_000),
    )
    .context("compiling dual-PQ V2 message")?;
    let signers: [&dyn TypedSigner; 2] = [pq_payer, pq_sender];
    let tx = VersionedTransaction::try_new_typed(VersionedMessage::V2(msg), &signers)
        .context("signing dual-PQ V2 transaction")?;
    let wire_bytes = wincode::serialize(&tx).context("wincode-serializing dual-PQ V2 tx")?;
    let hex_txid = txid::to_hex(&tx.message.hash());
    Ok(BuiltTransaction {
        tx,
        wire_bytes,
        hex_txid,
        base58_sig: None,
    })
}

/// Build a batch funding transaction (Legacy Ed25519) transferring SOL from one payer to multiple recipients.
pub fn build_batch_fund_legacy_tx(
    payer: &Keypair,
    transfers: &[(Pubkey, u64)],
    recent_blockhash: Hash,
) -> Result<BuiltTransaction> {
    let instructions: Vec<_> = transfers
        .iter()
        .map(|(to, lamports)| system_instruction::transfer(&payer.pubkey(), to, *lamports))
        .collect();
    let msg = LegacyMessage::new_with_blockhash(&instructions, Some(&payer.pubkey()), &recent_blockhash);
    let tx = VersionedTransaction::try_new(VersionedMessage::Legacy(msg), &[payer])
        .context("signing batch funding transaction")?;
    let wire_bytes = wincode::serialize(&tx).context("wincode-serializing batch funding tx")?;
    let base58_sig = tx
        .signatures
        .first()
        .and_then(|s| s.as_ed25519().map(|sig| sig.to_string()));
    let hex_txid = tx
        .signatures
        .first()
        .and_then(|s| s.as_ed25519().map(|sig| hex::encode(sig.as_ref())))
        .unwrap_or_else(|| txid::to_hex(&tx.message.hash()));
    Ok(BuiltTransaction {
        tx,
        wire_bytes,
        hex_txid,
        base58_sig,
    })
}
