use {
    anyhow::{anyhow, bail, Context, Result},
    base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine},
    serde::Deserialize,
    serde_json::{json, Value},
    solana_hash::Hash,
    solana_pubkey::Pubkey,
    std::{
        collections::HashMap,
        str::FromStr,
        sync::atomic::{AtomicU64, Ordering},
        time::{Duration, Instant},
    },
};

pub const COMMUNITY_RPC_DEFAULT: &str = "http://45.152.160.7:8899/";
pub const COMMUNITY_ARCHIVAL_RPC: &str = "http://40.160.66.64:8899/";
pub const EDGENET_RPC: &str = "https://edgenet.solana.com";
#[allow(dead_code)]
pub const SPECTRUM_TPU_QUIC: &str = "151.123.187.52:8002";
pub const DEMO_PQ_TXID: &str = "56c26f7b61c34f2379cfc6cb63fe744e0be7525773f8a292abe3b7bd479f8167";

/// Lightweight JSON-RPC 2.0 client supporting SIMD-0759 V2 hex transaction IDs
/// without pulling in the full `agave` workspace.
#[derive(Clone)]
pub struct RpcClient {
    url: String,
    http: reqwest::Client,
    next_id: std::sync::Arc<AtomicU64>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct ClusterNodeInfo {
    pub pubkey: String,
    pub gossip: Option<String>,
    #[serde(rename = "tpuQuic")]
    pub tpu_quic: Option<String>,
    #[serde(rename = "tpuForwardsQuic")]
    pub tpu_forwards_quic: Option<String>,
    pub tpu: Option<String>,
    pub rpc: Option<String>,
    pub version: Option<String>,
    #[serde(rename = "featureSet")]
    pub feature_set: Option<u64>,
    #[serde(rename = "shredVersion")]
    pub shred_version: Option<u16>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code)]
pub struct EpochInfo {
    pub absolute_slot: u64,
    pub block_height: u64,
    pub epoch: u64,
    pub slot_index: u64,
    pub slots_in_epoch: u64,
}

#[derive(Debug, Clone)]
pub struct SimulationSummary {
    pub err: Option<Value>,
    pub units_consumed: Option<u64>,
    pub logs: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct SignatureStatusInfo {
    pub slot: u64,
    pub confirmation_status: Option<String>,
    pub err: Option<Value>,
}

#[derive(Debug, Clone)]
pub struct ConfirmationResult {
    pub landed_slot: u64,
    pub confirmation_status: String,
    pub err: Option<Value>,
    pub confirm_ms: f64,
}

impl RpcClient {
    pub fn new(url: impl Into<String>) -> Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(20))
            .pool_max_idle_per_host(32)
            .build()
            .context("building reqwest HTTP client")?;
        Ok(Self {
            url: url.into(),
            http,
            next_id: std::sync::Arc::new(AtomicU64::new(1)),
        })
    }

    #[allow(dead_code)]
    pub fn url(&self) -> &str {
        &self.url
    }

    pub async fn call(&self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let body = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let resp = self
            .http
            .post(&self.url)
            .json(&body)
            .send()
            .await
            .with_context(|| format!("HTTP POST {method} -> {}", self.url))?;
        let status = resp.status();
        let text = resp.text().await.context("reading RPC response body")?;
        if !status.is_success() {
            bail!("RPC {method} HTTP {status}: {text}");
        }
        let parsed: Value = serde_json::from_str(&text)
            .with_context(|| format!("parsing JSON-RPC response for {method}: {text}"))?;
        if let Some(err) = parsed.get("error") {
            bail!("RPC {method} error: {err}");
        }
        Ok(parsed.get("result").cloned().unwrap_or(Value::Null))
    }

    pub async fn get_health(&self) -> Result<String> {
        let v = self.call("getHealth", json!([])).await?;
        Ok(v.as_str().unwrap_or("unknown").to_string())
    }

    pub async fn get_version(&self) -> Result<Value> {
        self.call("getVersion", json!([])).await
    }

    pub async fn get_slot(&self, commitment: &str) -> Result<u64> {
        let v = self
            .call("getSlot", json!([{"commitment": commitment}]))
            .await?;
        v.as_u64()
            .ok_or_else(|| anyhow!("unexpected getSlot response: {v}"))
    }

    pub async fn get_epoch_info(&self, commitment: &str) -> Result<EpochInfo> {
        let v = self
            .call("getEpochInfo", json!([{"commitment": commitment}]))
            .await?;
        serde_json::from_value(v).context("parsing getEpochInfo")
    }

    pub async fn get_balance(&self, pubkey: &Pubkey) -> Result<u64> {
        let v = self
            .call(
                "getBalance",
                json!([pubkey.to_string(), {"commitment": "confirmed"}]),
            )
            .await?;
        v.pointer("/value")
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow!("unexpected getBalance response: {v}"))
    }

    pub async fn get_latest_blockhash(&self, commitment: &str) -> Result<(Hash, u64)> {
        let v = self
            .call(
                "getLatestBlockhash",
                json!([{"commitment": commitment}]),
            )
            .await?;
        let bh_str = v
            .pointer("/value/blockhash")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("missing blockhash in {v}"))?;
        let last_valid = v
            .pointer("/value/lastValidBlockHeight")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let hash = Hash::from_str(bh_str).map_err(|e| anyhow!("invalid blockhash {bh_str}: {e}"))?;
        Ok((hash, last_valid))
    }

    pub async fn request_airdrop(&self, pubkey: &Pubkey, lamports: u64) -> Result<String> {
        let v = self
            .call(
                "requestAirdrop",
                json!([pubkey.to_string(), lamports, {"commitment": "confirmed"}]),
            )
            .await?;
        v.as_str()
            .map(ToOwned::to_owned)
            .ok_or_else(|| anyhow!("unexpected requestAirdrop response: {v}"))
    }

    pub async fn simulate_transaction(&self, wire_bytes: &[u8]) -> Result<SimulationSummary> {
        let encoded = BASE64_STANDARD.encode(wire_bytes);
        let v = self
            .call(
                "simulateTransaction",
                json!([encoded, {"encoding": "base64", "sigVerify": true, "commitment": "processed"}]),
            )
            .await?;
        let val = v.get("value").unwrap_or(&v);
        let err = val.get("err").filter(|e| !e.is_null()).cloned();
        let units_consumed = val.get("unitsConsumed").and_then(Value::as_u64);
        let logs = val
            .get("logs")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|l| l.as_str().map(ToOwned::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        Ok(SimulationSummary {
            err,
            units_consumed,
            logs,
        })
    }

    pub async fn send_transaction(&self, wire_bytes: &[u8], skip_preflight: bool) -> Result<String> {
        let encoded = BASE64_STANDARD.encode(wire_bytes);
        let v = self
            .call(
                "sendTransaction",
                json!([encoded, {
                    "encoding": "base64",
                    "skipPreflight": skip_preflight,
                    "preflightCommitment": "processed",
                    "maxRetries": 0
                }]),
            )
            .await?;
        v.as_str()
            .map(ToOwned::to_owned)
            .ok_or_else(|| anyhow!("unexpected sendTransaction response: {v}"))
    }

    pub async fn get_signature_statuses(
        &self,
        ids: &[String],
        search_history: bool,
    ) -> Result<Vec<Option<SignatureStatusInfo>>> {
        let v = self
            .call(
                "getSignatureStatuses",
                json!([ids, {"searchTransactionHistory": search_history}]),
            )
            .await?;
        let arr = v
            .pointer("/value")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("unexpected getSignatureStatuses response: {v}"))?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            if item.is_null() {
                out.push(None);
            } else {
                out.push(Some(SignatureStatusInfo {
                    slot: item.get("slot").and_then(Value::as_u64).unwrap_or(0),
                    confirmation_status: item
                        .get("confirmationStatus")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                    err: item.get("err").filter(|e| !e.is_null()).cloned(),
                }));
            }
        }
        Ok(out)
    }

    /// Fetch a transaction with `maxSupportedTransactionVersion: 2`.
    /// Tries `encoding` (e.g., `"base64"` or `"json"`), returning `Ok(None)` if not found.
    pub async fn get_transaction(&self, id: &str, encoding: &str) -> Result<Option<Value>> {
        let v = self
            .call(
                "getTransaction",
                json!([id, {
                    "encoding": encoding,
                    "commitment": "confirmed",
                    "maxSupportedTransactionVersion": 2
                }]),
            )
            .await?;
        if v.is_null() {
            Ok(None)
        } else {
            Ok(Some(v))
        }
    }

    pub async fn get_cluster_nodes(&self) -> Result<Vec<ClusterNodeInfo>> {
        let v = self.call("getClusterNodes", json!([])).await?;
        serde_json::from_value(v).context("parsing getClusterNodes")
    }

    /// Returns map of leader identity pubkey -> relative slot indices within the epoch.
    pub async fn get_leader_schedule(&self, slot: Option<u64>) -> Result<HashMap<String, Vec<u64>>> {
        let params = match slot {
            Some(s) => json!([s]),
            None => json!([]),
        };
        let v = self.call("getLeaderSchedule", params).await?;
        if v.is_null() {
            return Ok(HashMap::new());
        }
        serde_json::from_value(v).context("parsing getLeaderSchedule")
    }

    /// Poll `getSignatureStatuses` until the transaction reaches at least `target_commitment`
    /// (`"processed"`, `"confirmed"`, or `"finalized"`) or times out.
    pub async fn confirm_transaction(
        &self,
        id: &str,
        target_commitment: &str,
        timeout: Duration,
    ) -> Result<ConfirmationResult> {
        let started = Instant::now();
        let ids = vec![id.to_string()];
        let min_rank = commitment_rank(target_commitment);
        let mut poll_interval = Duration::from_millis(120);

        loop {
            if let Ok(statuses) = self.get_signature_statuses(&ids, false).await {
                if let Some(Some(st)) = statuses.into_iter().next() {
                    let status_str = st
                        .confirmation_status
                        .clone()
                        .unwrap_or_else(|| "processed".to_string());
                    if st.err.is_some() || commitment_rank(&status_str) >= min_rank {
                        return Ok(ConfirmationResult {
                            landed_slot: st.slot,
                            confirmation_status: status_str,
                            err: st.err,
                            confirm_ms: started.elapsed().as_secs_f64() * 1000.0,
                        });
                    }
                }
            }
            if started.elapsed() >= timeout {
                bail!(
                    "timed out waiting {:.1}s for confirmation of {id}",
                    timeout.as_secs_f64()
                );
            }
            tokio::time::sleep(poll_interval).await;
            if poll_interval < Duration::from_millis(250) {
                poll_interval += Duration::from_millis(20);
            }
        }
    }
}

fn commitment_rank(c: &str) -> u8 {
    match c {
        "processed" => 1,
        "confirmed" => 2,
        "finalized" => 3,
        _ => 0,
    }
}

/// Infer client flavor from `getClusterNodes` version string.
pub fn classify_client(version: Option<&str>) -> String {
    let Some(v) = version else {
        return "Unknown".to_string();
    };
    let lower = v.to_ascii_lowercase();
    if lower.starts_with("0.1") || lower.contains("fd") || lower.contains("firedancer") {
        format!("Firedancer ({v})")
    } else if lower.starts_with("0.9") || lower.contains("vexor") {
        format!("Vexor ({v})")
    } else if lower.starts_with("5.") || lower.starts_with("2.") || lower.starts_with("3.") || lower.contains("agave") {
        format!("Agave ({v})")
    } else {
        v.to_string()
    }
}
