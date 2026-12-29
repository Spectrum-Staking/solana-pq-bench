use {
    crate::crypto::{
        parse_seed_hex, MlDsaKeyfile, ML_DSA_44_TYPED_SIG_WIRE_BYTES,
    },
    anyhow::{bail, Result},
    clap::Args,
    solana_ml_dsa_keypair::MlDsa44Keypair,
    std::path::PathBuf,
};

#[derive(Debug, Args)]
pub struct KeygenArgs {
    /// Output path for the PQ keyfile JSON (if omitted, prints JSON to stdout)
    #[arg(short, long)]
    pub out: Option<PathBuf>,

    /// Optional deterministic 32-byte seed as 64 hex characters
    /// (byte-for-byte compatible with @solana/web3.js@experimental MlDsa44Keypair.fromSeed)
    #[arg(long)]
    pub seed_hex: Option<String>,

    /// Overwrite output file if it already exists
    #[arg(long)]
    pub force: bool,
}

pub fn run(args: KeygenArgs) -> Result<()> {
    let kp = match args.seed_hex {
        Some(ref hex_str) => {
            let seed = parse_seed_hex(hex_str)?;
            MlDsa44Keypair::from_seed(&seed)
        }
        None => MlDsa44Keypair::new(),
    };

    let keyfile = MlDsaKeyfile::from_keypair(&kp);

    if let Some(ref out_path) = args.out {
        if out_path.exists() && !args.force {
            bail!(
                "refusing to overwrite existing keyfile {} (pass --force to overwrite)",
                out_path.display()
            );
        }
        keyfile.write_to_file(out_path)?;
        println!("Wrote ML-DSA-44 keyfile: {}", out_path.display());
    } else {
        println!("{}", serde_json::to_string_pretty(&keyfile)?);
    }

    eprintln!("Scheme:            ml-dsa-44 (FIPS 204, SIMD-0759 discriminant 0x01)");
    eprintln!("Solana Address:    {} (off-curve System PDA)", keyfile.address);
    eprintln!("Canonical Bump:    {}", keyfile.bump);
    eprintln!("Public Key Size:   {} B", keyfile.public_key_bytes);
    eprintln!("Pubkey SHA-256:    {}", keyfile.public_key_sha256_hex);
    eprintln!(
        "V2 Sig Wire Cost:  {} B (1B scheme + 1B bump + 1,312B PK + 2,420B sig)",
        ML_DSA_44_TYPED_SIG_WIRE_BYTES
    );

    Ok(())
}
