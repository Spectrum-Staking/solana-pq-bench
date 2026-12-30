use {
    crate::crypto::MAX_TX_V2_WIRE_BYTES,
    anyhow::{anyhow, Context, Result},
    quinn::{
        crypto::rustls::QuicClientConfig, ClientConfig, Connection, Endpoint, IdleTimeout,
        TransportConfig, VarInt,
    },
    rcgen::{
        CertificateParams, DistinguishedName, DnType, ExtendedKeyUsagePurpose, KeyPair as RcgenKeyPair,
        KeyUsagePurpose, SanType, PKCS_ED25519,
    },
    rustls::{
        client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
        pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime},
        DigitallySignedStruct, SignatureScheme as TlsSignatureScheme,
    },
    solana_keypair::Keypair,
    solana_signer::Signer,
    std::{
        collections::HashMap,
        net::{IpAddr, Ipv4Addr, SocketAddr},
        sync::Arc,
        time::{Duration, Instant},
    },
    tokio::sync::Mutex,
};

/// Solana TPU QUIC ALPN protocol identifier (used by Agave, Firedancer, and Vexor).
pub const ALPN_TPU_PROTOCOL_ID: &[u8] = b"solana-tpu";

/// RFC 8410 PKCS#8 v1 PrivateKeyInfo DER header for a 32-byte Ed25519 private seed:
/// SEQUENCE { INTEGER 0, SEQUENCE { OID 1.3.101.112 }, OCTET STRING { OCTET STRING (32B) } }
const ED25519_PKCS8_V1_PREFIX: [u8; 16] = [
    0x30, 0x2e, 0x02, 0x01, 0x00, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x04, 0x22, 0x04, 0x20,
];

/// Build an Agave/SWQoS-compatible Ed25519 self-signed X.509 v3 client certificate
/// from a Solana Ed25519 `Keypair`.
///
/// Agave's TPU QUIC server extracts the Ed25519 public key from the client certificate's
/// SubjectPublicKeyInfo (SPKI) and looks up its stake weight in `StakedNodes` for SWQoS.
pub fn build_solana_tls_client_cert(
    identity: &Keypair,
) -> Result<(CertificateDer<'static>, PrivateKeyDer<'static>)> {
    let secret_bytes = identity.to_bytes();
    let mut pkcs8 = Vec::with_capacity(48);
    pkcs8.extend_from_slice(&ED25519_PKCS8_V1_PREFIX);
    pkcs8.extend_from_slice(&secret_bytes[..32]);

    let pkcs8_der = PrivatePkcs8KeyDer::from(pkcs8.clone());
    let rcgen_kp = RcgenKeyPair::from_pkcs8_der_and_sign_algo(&pkcs8_der, &PKCS_ED25519)
        .map_err(|e| anyhow!("constructing rcgen Ed25519 keypair from Solana identity: {e}"))?;

    let mut params = CertificateParams::default();
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, "Solana node");
    params.distinguished_name = dn;
    params.subject_alt_names = vec![SanType::IpAddress(IpAddr::V4(Ipv4Addr::LOCALHOST))];
    params.use_authority_key_identifier_extension = false;
    params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
    params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ClientAuth];

    let cert = params
        .self_signed(&rcgen_kp)
        .map_err(|e| anyhow!("self-signing Solana Ed25519 X.509 certificate: {e}"))?;
    let cert_der = cert.der().clone();
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(pkcs8));
    Ok((cert_der, key_der))
}

/// Custom verifier accepting self-signed validator TPU QUIC server certificates.
#[derive(Debug)]
struct SkipServerVerification {
    provider: Arc<rustls::crypto::CryptoProvider>,
}

#[allow(deprecated)]
fn ring_provider() -> rustls::crypto::CryptoProvider {
    rustls::crypto::ring::default_provider()
}

impl SkipServerVerification {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            provider: Arc::new(ring_provider()),
        })
    }
}

impl ServerCertVerifier for SkipServerVerification {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> std::result::Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<TlsSignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

pub const DEFAULT_QUIC_STREAM_TIMEOUT_MS: u64 = 2_500;

/// Direct TPU QUIC client with connection pooling and optional SWQoS staked identity authentication.
pub struct TpuQuicClient {
    endpoint: Endpoint,
    connections: Mutex<HashMap<SocketAddr, Connection>>,
    identity_pubkey: String,
    is_staked_mode: bool,
    stream_timeout: Duration,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct QuicSendOutcome {
    pub target: SocketAddr,
    pub stream_write_ms: f64,
    pub rtt_ms: f64,
    pub cold_connect: bool,
}

impl TpuQuicClient {
    /// Create a direct TPU QUIC client with the default per-stream write timeout (`2,500 ms`).
    #[allow(dead_code)]
    pub fn new(staked_identity: Option<&Keypair>) -> Result<Self> {
        Self::new_with_timeout(
            staked_identity,
            Duration::from_millis(DEFAULT_QUIC_STREAM_TIMEOUT_MS),
        )
    }

    /// Create a direct TPU QUIC client with an explicit per-stream write timeout.
    ///
    /// If `staked_identity` is `Some`, its Ed25519 keypair is presented as the TLS 1.3
    /// client certificate so TPU validators apply Stake-Weighted QoS (SWQoS).
    /// Otherwise, an ephemeral unstaked Ed25519 identity certificate is used.
    pub fn new_with_timeout(
        staked_identity: Option<&Keypair>,
        stream_timeout: Duration,
    ) -> Result<Self> {
        let _ = ring_provider().install_default();

        let ephemeral = Keypair::new();
        let (identity, is_staked_mode) = match staked_identity {
            Some(kp) => (kp, true),
            None => (&ephemeral, false),
        };
        let identity_pubkey = identity.pubkey().to_string();
        let (cert_der, key_der) = build_solana_tls_client_cert(identity)?;

        let mut tls_config = rustls::ClientConfig::builder_with_provider(Arc::new(
            ring_provider(),
        ))
        .with_safe_default_protocol_versions()
        .context("configuring TLS protocol versions")?
        .dangerous()
        .with_custom_certificate_verifier(SkipServerVerification::new())
        .with_client_auth_cert(vec![cert_der], key_der)
        .context("configuring Ed25519 TLS client auth cert")?;

        tls_config.alpn_protocols = vec![ALPN_TPU_PROTOCOL_ID.to_vec()];
        tls_config.enable_early_data = true;

        let quic_crypto = QuicClientConfig::try_from(tls_config)
            .map_err(|e| anyhow!("building Quinn rustls QuicClientConfig: {e}"))?;

        let mut transport = TransportConfig::default();
        transport.keep_alive_interval(Some(Duration::from_secs(2)));
        transport.max_idle_timeout(Some(
            IdleTimeout::try_from(Duration::from_secs(15)).expect("valid idle timeout"),
        ));
        // SIMD-0742 aligns TPU stream data windows to 8,192 B (max V2 transaction size)
        transport.stream_receive_window(VarInt::from_u32(MAX_TX_V2_WIRE_BYTES as u32));
        transport.initial_mtu(1280);
        transport.send_window(1024 * 1024);

        let mut client_config = ClientConfig::new(Arc::new(quic_crypto));
        client_config.transport_config(Arc::new(transport));

        let bind_addr: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0);
        let mut endpoint = Endpoint::client(bind_addr).context("binding local UDP QUIC socket")?;
        endpoint.set_default_client_config(client_config);

        Ok(Self {
            endpoint,
            connections: Mutex::new(HashMap::new()),
            identity_pubkey,
            is_staked_mode,
            stream_timeout: stream_timeout.max(Duration::from_millis(100)),
        })
    }

    pub fn identity_pubkey(&self) -> &str {
        &self.identity_pubkey
    }

    pub fn is_staked_mode(&self) -> bool {
        self.is_staked_mode
    }

    pub fn stream_timeout(&self) -> Duration {
        self.stream_timeout
    }

    /// Obtain an open pooled QUIC connection to `addr` or establish a fresh one.
    /// Returns `(Connection, cold_connect)` where `cold_connect` is `true` when a
    /// new 1-RTT TLS 1.3 handshake was performed.
    pub async fn get_or_connect(&self, addr: SocketAddr) -> Result<(Connection, bool)> {
        {
            let guard = self.connections.lock().await;
            if let Some(conn) = guard.get(&addr) {
                if conn.close_reason().is_none() {
                    return Ok((conn.clone(), false));
                }
            }
        }

        let server_name = addr.ip().to_string();
        let connecting = self
            .endpoint
            .connect(addr, &server_name)
            .with_context(|| format!("initiating QUIC connection to {addr}"))?;
        let conn = tokio::time::timeout(Duration::from_secs(5), connecting)
            .await
            .map_err(|_| anyhow!("QUIC handshake timeout connecting to {addr}"))?
            .with_context(|| format!("QUIC handshake failed with {addr}"))?;

        let mut guard = self.connections.lock().await;
        if let Some(existing) = guard.get(&addr) {
            if existing.close_reason().is_none() {
                conn.close(VarInt::from_u32(0), b"duplicate connect");
                return Ok((existing.clone(), false));
            }
        }
        guard.insert(addr, conn.clone());
        Ok((conn, true))
    }

    /// Pre-establish pooled QUIC connections concurrently to upcoming TPU targets so
    /// timed benchmark waves do not absorb initial 1-RTT TLS handshake overhead.
    pub async fn prewarm_targets(&self, addrs: &[SocketAddr]) -> usize {
        let mut to_connect: Vec<SocketAddr> = Vec::with_capacity(addrs.len());
        {
            let guard = self.connections.lock().await;
            for &a in addrs {
                let already_open = guard
                    .get(&a)
                    .is_some_and(|existing| existing.close_reason().is_none());
                if !already_open && !to_connect.contains(&a) {
                    to_connect.push(a);
                }
            }
        }

        let mut tasks = tokio::task::JoinSet::new();
        for addr in to_connect {
            let endpoint = self.endpoint.clone();
            tasks.spawn(async move {
                let server_name = addr.ip().to_string();
                let connecting = endpoint.connect(addr, &server_name).ok()?;
                let conn = tokio::time::timeout(Duration::from_millis(2_500), connecting)
                    .await
                    .ok()?
                    .ok()?;
                Some((addr, conn))
            });
        }

        let mut newly_warmed = 0usize;
        while let Some(joined) = tasks.join_next().await {
            if let Ok(Some((addr, conn))) = joined {
                let mut guard = self.connections.lock().await;
                let already_open = guard
                    .get(&addr)
                    .is_some_and(|existing| existing.close_reason().is_none());
                if already_open {
                    conn.close(VarInt::from_u32(0), b"duplicate prewarm");
                } else {
                    guard.insert(addr, conn);
                    newly_warmed += 1;
                }
            }
        }
        newly_warmed
    }

    /// Open a unidirectional QUIC stream and write the serialized transaction bytes,
    /// matching Agave's TPU QUIC ingress protocol, bounded by `self.stream_timeout`
    /// so stalled `MAX_STREAMS` / `MAX_STREAM_DATA` credits cannot block indefinitely.
    pub async fn send_wire_tx(&self, addr: SocketAddr, wire_bytes: &[u8]) -> Result<QuicSendOutcome> {
        let t0 = Instant::now();
        let (conn, cold_connect) = self.get_or_connect(addr).await?;
        let timeout_dur = self.stream_timeout;

        let send_fut = async {
            let mut stream = conn
                .open_uni()
                .await
                .with_context(|| format!("opening QUIC uni-stream to {addr}"))?;
            stream
                .write_all(wire_bytes)
                .await
                .with_context(|| format!("writing {}B tx to QUIC stream ({addr})", wire_bytes.len()))?;
            stream
                .finish()
                .map_err(|e| anyhow!("finishing QUIC uni-stream to {addr}: {e}"))?;
            Ok::<(), anyhow::Error>(())
        };

        let send_res = match tokio::time::timeout(timeout_dur, send_fut).await {
            Ok(inner) => inner,
            Err(_) => Err(anyhow!(
                "QUIC stream write timed out after {} ms ({addr}, {}B tx)",
                timeout_dur.as_millis(),
                wire_bytes.len()
            )),
        };

        if send_res.is_err() {
            // Close and evict broken or credit-stalled connection so next send reconnects cleanly
            conn.close(VarInt::from_u32(1), b"stream write error or timeout");
            let mut guard = self.connections.lock().await;
            guard.remove(&addr);
            send_res?;
        }

        Ok(QuicSendOutcome {
            target: addr,
            stream_write_ms: t0.elapsed().as_secs_f64() * 1000.0,
            rtt_ms: conn.rtt().as_secs_f64() * 1000.0,
            cold_connect,
        })
    }

    /// Gracefully flush and close all pooled QUIC connections.
    pub async fn close(&self) {
        let guard = self.connections.lock().await;
        for conn in guard.values() {
            conn.close(VarInt::from_u32(0), b"bench complete");
        }
        drop(guard);
        self.endpoint.wait_idle().await;
    }
}
