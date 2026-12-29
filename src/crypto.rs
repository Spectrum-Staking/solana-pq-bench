use {
    anyhow::{bail, Context, Result},
    serde::{Deserialize, Serialize},
    sha2::{Digest, Sha256},
    solana_keypair::Keypair,
    solana_ml_dsa_keypair::{MlDsa44Keypair, SEED_BYTES},
    solana_typed_signature::ML_DSA_44_PUBLIC_KEY_BYTES,
    std::path::Path,
};

/// Wire size of a single V2 ML-DSA-44 TypedSignature entry:
/// 1B scheme (0x01) + 1B bump + 1,312B pubkey + 2,420B signature = 3,734 bytes.
pub const ML_DSA_44_TYPED_SIG_WIRE_BYTES: usize = 1 + 1 + 1_312 + 2_420;

/// Wire size of a single V2 Ed25519 TypedSignature entry:
/// 1B scheme (0x00) + 64B signature = 65 bytes.
#[allow(dead_code)]
pub const ED25519_TYPED_SIG_WIRE_BYTES: usize = 1 + 64;

/// Maximum serialized transaction size under SIMD-0742 (8 KiB).
pub const MAX_TX_V2_WIRE_BYTES: usize = 8_192;

/// Default QUIC UDP payload budget per datagram (~1,200 bytes) for packet-count estimation.
pub const QUIC_MTU_PAYLOAD_BYTES: usize = 1_200;

/// FEC-set payload size in Agave's record_channels (32 KiB).
pub const FEC_SET_BYTES: usize = 32 * 1024;

/// Portable JSON schema for storing a seed-derived ML-DSA-44 keypair.
///
/// The 32-byte `seed_hex` is byte-for-byte interoperable with
/// `@solana/web3.js@experimental`'s `MlDsa44Keypair.fromSeed(seed)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlDsaKeyfile {
    pub scheme: String,
    pub seed_hex: String,
    pub address: String,
    pub bump: u8,
    pub public_key_bytes: usize,
    pub public_key_sha256_hex: String,
}

impl MlDsaKeyfile {
    pub fn from_keypair(kp: &MlDsa44Keypair) -> Self {
        let pk_hash = Sha256::digest(kp.public_key());
        Self {
            scheme: "ml-dsa-44".to_string(),
            seed_hex: hex::encode(kp.seed()),
            address: kp.address().to_string(),
            bump: kp.bump(),
            public_key_bytes: ML_DSA_44_PUBLIC_KEY_BYTES,
            public_key_sha256_hex: hex::encode(pk_hash),
        }
    }

    pub fn to_keypair(&self) -> Result<MlDsa44Keypair> {
        if self.scheme != "ml-dsa-44" {
            bail!("unsupported PQ keyfile scheme: {}", self.scheme);
        }
        let seed = parse_seed_hex(&self.seed_hex)?;
        let kp = MlDsa44Keypair::from_seed(&seed);
        if kp.address().to_string() != self.address {
            bail!(
                "keyfile address mismatch: file has {}, derived {}",
                self.address,
                kp.address()
            );
        }
        Ok(kp)
    }

    pub fn write_to_file(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("creating directory {}", parent.display()))?;
            }
        }
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, format!("{json}\n"))
            .with_context(|| format!("writing PQ keyfile {}", path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }

    pub fn read_from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading PQ keyfile {}", path.display()))?;
        let keyfile: Self = serde_json::from_str(&raw)
            .with_context(|| format!("parsing PQ keyfile JSON {}", path.display()))?;
        Ok(keyfile)
    }
}

pub fn load_ml_dsa_keypair(path: &Path) -> Result<MlDsa44Keypair> {
    MlDsaKeyfile::read_from_file(path)?.to_keypair()
}

pub fn parse_seed_hex(seed_hex: &str) -> Result<[u8; SEED_BYTES]> {
    let trimmed = seed_hex.trim().strip_prefix("0x").unwrap_or(seed_hex.trim());
    let bytes = hex::decode(trimmed).context("decoding seed_hex")?;
    if bytes.len() != SEED_BYTES {
        bail!(
            "seed must be {} bytes (64 hex chars), got {} bytes",
            SEED_BYTES,
            bytes.len()
        );
    }
    let mut seed = [0u8; SEED_BYTES];
    seed.copy_from_slice(&bytes);
    Ok(seed)
}

/// Load a standard Solana CLI Ed25519 keypair file (`[u8; 64]` JSON array).
pub fn load_ed25519_keypair(path: &Path) -> Result<Keypair> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading Ed25519 keypair {}", path.display()))?;
    let bytes: Vec<u8> = serde_json::from_str(&raw)
        .with_context(|| format!("parsing Solana keypair JSON array {}", path.display()))?;
    if bytes.len() != 64 {
        bail!(
            "expected 64-byte Solana Ed25519 keypair in {}, got {} bytes",
            path.display(),
            bytes.len()
        );
    }
    Keypair::try_from(bytes.as_slice())
        .map_err(|e| anyhow::anyhow!("invalid Ed25519 keypair in {}: {e}", path.display()))
}

/// Save a standard Solana CLI Ed25519 keypair file (`[u8; 64]` JSON array).
#[allow(dead_code)]
pub fn save_ed25519_keypair(kp: &Keypair, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating directory {}", parent.display()))?;
        }
    }
    let bytes: Vec<u8> = kp.to_bytes().to_vec();
    let json = serde_json::to_string(&bytes)?;
    std::fs::write(path, format!("{json}\n"))
        .with_context(|| format!("writing Ed25519 keypair {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

/// Derive a deterministic 32-byte sub-seed from a master seed and integer index.
pub fn derive_indexed_seed(master_seed: &[u8; SEED_BYTES], domain: &[u8], index: u32) -> [u8; SEED_BYTES] {
    let mut hasher = Sha256::new();
    hasher.update(domain);
    hasher.update(master_seed);
    hasher.update(index.to_le_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; SEED_BYTES];
    out.copy_from_slice(&digest);
    out
}

pub fn estimated_quic_packets(wire_bytes: usize) -> usize {
    wire_bytes.div_ceil(QUIC_MTU_PAYLOAD_BYTES)
}

pub fn txs_per_fec_set(wire_bytes: usize) -> f64 {
    if wire_bytes == 0 {
        return 0.0;
    }
    FEC_SET_BYTES as f64 / wire_bytes as f64
}
