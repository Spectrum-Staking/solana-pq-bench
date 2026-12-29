use {
    crate::{
        crypto::{estimated_quic_packets, txs_per_fec_set, FEC_SET_BYTES, MAX_TX_V2_WIRE_BYTES},
        rpc::{
            RpcClient, COMMUNITY_ARCHIVAL_RPC, COMMUNITY_RPC_DEFAULT, DEMO_PQ_TXID, EDGENET_RPC,
        },
    },
    agave_transaction_view::{
        transaction_version::TransactionVersion, transaction_view::SanitizedTransactionView,
    },
    anyhow::{anyhow, bail, Context, Result},
    base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine},
    clap::Args,
    serde_json::Value,
    solana_typed_signature::{derive_address, SignatureScheme},
};

#[derive(Debug, Args)]
pub struct InspectTxArgs {
    /// Base58 signature or 64/128-char hex transactionId
    pub tx_id: Option<String>,

    /// Archival RPC endpoint (defaults to Community Cluster archival RPC)
    #[arg(long, env = "SOLANA_PQ_ARCHIVAL_RPC", default_value = COMMUNITY_ARCHIVAL_RPC)]
    pub rpc: String,

    /// Inspect the known live Community Cluster ML-DSA-44 V2 tx (no keys or funds needed)
    #[arg(long)]
    pub demo: bool,

    /// Also check health & slot of Community Cluster non-archival RPC and EdgeNet
    #[arg(long)]
    pub check_clusters: bool,
}

pub async fn run(args: InspectTxArgs) -> Result<()> {
    let tx_id = match (args.tx_id, args.demo) {
        (Some(id), _) => id,
        (None, true) => DEMO_PQ_TXID.to_string(),
        (None, false) => bail!("provide a <TX_ID> or pass --demo to inspect the live PQ tx"),
    };

    let client = RpcClient::new(&args.rpc)?;
    println!("Inspecting tx {} via {}", tx_id, args.rpc);

    // Fetch raw base64 wire bytes first (works on BOTH Community Cluster 6f54b247b0 and EdgeNet 4a6dd2f873)
    let raw_resp = client
        .get_transaction(&tx_id, "base64")
        .await?
        .ok_or_else(|| anyhow!("transaction {tx_id} not found on {}", args.rpc))?;

    let slot = raw_resp.get("slot").and_then(Value::as_u64).unwrap_or(0);
    let block_time = raw_resp.get("blockTime").and_then(Value::as_i64);
    let version_json = raw_resp.get("version").cloned().unwrap_or(Value::Null);
    let fee = raw_resp
        .pointer("/meta/fee")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cu = raw_resp
        .pointer("/meta/computeUnitsConsumed")
        .and_then(Value::as_u64);
    let cost_units = raw_resp
        .pointer("/meta/costUnits")
        .and_then(Value::as_u64);
    let err = raw_resp
        .pointer("/meta/err")
        .filter(|e| !e.is_null())
        .cloned();

    let b64_tx = raw_resp
        .pointer("/transaction/0")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("missing base64 transaction payload in getTransaction response"))?;
    let wire_bytes = BASE64_STANDARD
        .decode(b64_tx)
        .context("decoding base64 transaction wire bytes")?;

    // Parse with Agave's exact zero-copy SanitizedTransactionView
    let view = SanitizedTransactionView::try_new_sanitized(wire_bytes.as_slice())
        .map_err(|e| anyhow!("SanitizedTransactionView failed: {e:?}"))?;

    let tx_ver_str = match view.version() {
        TransactionVersion::Legacy => "Legacy",
        TransactionVersion::V0 => "V0",
        TransactionVersion::V1 => "V1",
        TransactionVersion::V2 => "V2 (SIMD-0759 Typed Signatures)",
    };

    let wire_len = wire_bytes.len();
    let sig_bytes = view.signature_data().len();
    let msg_bytes = view.message_data().len();
    let sig_share_pct = if wire_len > 0 {
        (sig_bytes as f64 / wire_len as f64) * 100.0
    } else {
        0.0
    };
    let quic_pkts = estimated_quic_packets(wire_len);
    let fec_capacity = txs_per_fec_set(wire_len);

    println!();
    println!("=== Transaction Summary ===");
    println!("Transaction ID:       {tx_id}");
    println!("Slot / Block Time:    {slot} / {}", block_time.map(|t| t.to_string()).unwrap_or_else(|| "n/a".to_string()));
    println!("Version:              {tx_ver_str} (RPC version={version_json})");
    println!("Execution Status:     {}", err.as_ref().map(|e| format!("ERR {e}")).unwrap_or_else(|| "OK".to_string()));
    println!("Fee Paid:             {fee} lamports");
    println!(
        "Compute / Cost Units: CU={} | CostUnits={}",
        cu.map(|c| c.to_string()).unwrap_or_else(|| "n/a".to_string()),
        cost_units.map(|c| c.to_string()).unwrap_or_else(|| "n/a".to_string())
    );
    println!(
        "Wire Size:            {wire_len} B / {MAX_TX_V2_WIRE_BYTES} B ({:.1}% of SIMD-0742 8 KiB cap)",
        (wire_len as f64 / MAX_TX_V2_WIRE_BYTES as f64) * 100.0
    );
    println!("Signature Payload:    {sig_bytes} B ({sig_share_pct:.1}% of wire bytes) | Message: {msg_bytes} B");
    println!("Est. QUIC Datagrams:  ~{quic_pkts} UDP packets (@ 1,200 B payload/pkt)");
    println!(
        "32 KiB FEC Packing:   {:.2} txs / FEC set ({} B FEC set)",
        fec_capacity, FEC_SET_BYTES
    );

    // Off-chain cryptographic & PDA verification of every signature
    println!();
    println!("=== Signatures & Off-Chain Verification ===");
    let static_keys = view.static_account_keys();
    let message_data = view.message_data();
    let mut pq_count = 0usize;
    let mut ed_count = 0usize;

    for (idx, sig) in view.signatures().enumerate() {
        let signer_addr = static_keys
            .get(idx)
            .ok_or_else(|| anyhow!("missing signer account key at index {idx}"))?;
        let scheme = sig.scheme();
        match scheme {
            SignatureScheme::Ed25519 => ed_count += 1,
            SignatureScheme::MlDsa44 => pq_count += 1,
        }
        let verified = sig.verify(signer_addr, message_data);
        let pda_status = match scheme {
            SignatureScheme::Ed25519 => "on-curve Ed25519".to_string(),
            SignatureScheme::MlDsa44 => {
                let derived = derive_address(scheme, sig.bump(), sig.public_key());
                let matches = derived.as_ref() == Some(signer_addr);
                format!(
                    "off-curve PDA bump={} match={}",
                    sig.bump(),
                    if matches { "OK" } else { "MISMATCH" }
                )
            }
        };
        println!(
            "  [{idx}] scheme={scheme:?} signer={signer_addr} sig_entry={}B ({pda_status}) verify={}",
            sig.prefixed_len(),
            if verified { "PASS" } else { "FAIL" }
        );
    }

    // Comparison table vs legacy baseline
    let legacy_baseline_bytes = 215usize;
    let legacy_fec = txs_per_fec_set(legacy_baseline_bytes);
    println!();
    println!("=== Baseline Comparison Table ===");
    println!("| Metric | This Tx ({pq_count} ML-DSA-44, {ed_count} Ed25519) | Legacy Ed25519 (~215 B) | Ratio |");
    println!("| :--- | ---: | ---: | ---: |");
    println!(
        "| Wire Size (B) | {wire_len} | {legacy_baseline_bytes} | {:.2}x |",
        wire_len as f64 / legacy_baseline_bytes as f64
    );
    println!(
        "| Signature Bytes (B) | {sig_bytes} ({sig_share_pct:.1}%) | 64 (29.8%) | {:.2}x |",
        sig_bytes as f64 / 64.0
    );
    println!(
        "| Est. QUIC UDP Packets | {quic_pkts} | 1 | {:.2}x |",
        quic_pkts as f64
    );
    println!(
        "| Txs / 32 KiB FEC Set | {fec_capacity:.2} | {legacy_fec:.1} | {:.2}x fewer |",
        legacy_fec / fec_capacity.max(0.001)
    );
    println!(
        "| Fee Paid (lamports) | {fee} | 5000 | {:.2}x |",
        fee as f64 / 5000.0
    );
    if let Some(cu_used) = cu {
        println!("| Compute Units | {cu_used} | ~450-1000 | - |");
    }

    // Also probe JSON encoding support (demonstrates 6f54b247b0 vs 4a6dd2f873 diff)
    match client.get_transaction(&tx_id, "json").await {
        Ok(Some(json_tx)) => {
            let rpc_txid = json_tx
                .pointer("/transactionId")
                .or_else(|| json_tx.pointer("/transaction/transactionId"))
                .and_then(Value::as_str)
                .unwrap_or("n/a");
            println!();
            println!(
                "RPC JSON V2 encoding: SUPPORTED (transactionId={rpc_txid})"
            );
        }
        Ok(None) => {}
        Err(e) => {
            println!();
            println!(
                "RPC JSON V2 encoding: unavailable (expected on EdgeNet 4a6dd2f873; base64 worked): {e}"
            );
        }
    }

    if args.demo || args.check_clusters {
        println!();
        println!("=== Cluster Endpoint Health Check ===");
        let targets = [
            ("Community Non-Archival", COMMUNITY_RPC_DEFAULT),
            ("Community Archival", COMMUNITY_ARCHIVAL_RPC),
            ("EdgeNet Public", EDGENET_RPC),
        ];
        for (label, url) in targets {
            let probe = RpcClient::new(url)?;
            let health = probe.get_health().await;
            let slot = probe.get_slot("confirmed").await;
            let ver = probe.get_version().await;
            let core_ver = ver
                .as_ref()
                .ok()
                .and_then(|v| v.get("solana-core").and_then(Value::as_str))
                .unwrap_or("unknown");
            match (health, slot) {
                (Ok(h), Ok(s)) => {
                    println!("  - {label:<24} ({url}) -> health={h}, slot={s}, core={core_ver}");
                }
                (h, s) => {
                    println!("  - {label:<24} ({url}) -> health={h:?}, slot={s:?}, core={core_ver}");
                }
            }
        }
    }

    Ok(())
}
