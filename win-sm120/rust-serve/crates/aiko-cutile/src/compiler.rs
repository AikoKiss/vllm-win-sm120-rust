//! `tileiras` discovery, capability validation, bytecode emission, and atomic disk `.cubin` cache.

use cutile_ir::bytecode::{write_bytecode_version, BytecodeVersion};
use cutile_ir::capabilities::TargetCapabilities;
use cutile_ir::ir::Module;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
pub struct TileIrStatus {
    pub available: bool,
    pub tileiras_path: Option<String>,
    pub tileiras_version: Option<String>,
    pub bytecode_version: Option<String>,
    pub cache_dir: String,
    pub supported_versions: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CompiledCubin {
    pub kernel_name: String,
    pub arch: String,
    pub bytecode_version: String,
    pub cubin: Vec<u8>,
    pub cache_path: PathBuf,
    pub cache_hit: bool,
}

#[derive(Debug, Clone)]
pub struct TileIrCompiler {
    pub tileiras_path: PathBuf,
    pub tileiras_version: String,
    pub supported_versions: Vec<BytecodeVersion>,
    pub default_version: BytecodeVersion,
    pub cache_dir: PathBuf,
}

pub fn default_cache_dir() -> PathBuf {
    if let Ok(v) = std::env::var("AIKO_CUTILE_CACHE_DIR") {
        if !v.trim().is_empty() {
            return PathBuf::from(v);
        }
    }
    #[cfg(windows)]
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            return PathBuf::from(local).join("aiko-cutile-cache");
        }
    }
    #[cfg(not(windows))]
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("aiko-cutile-cache");
        }
    }
    std::env::temp_dir().join("aiko-cutile-cache")
}

fn find_tileiras() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("CUTILE_TILEIRAS_PATH") {
        let pb = PathBuf::from(p.trim());
        if pb.is_file() {
            return Some(pb);
        }
    }
    let exe_name = if cfg!(windows) {
        "tileiras.exe"
    } else {
        "tileiras"
    };
    for var in ["CUDA_TOOLKIT_PATH", "CUDA_HOME", "CUDA_PATH"] {
        if let Ok(root) = std::env::var(var) {
            let cand = PathBuf::from(root.trim()).join("bin").join(exe_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    #[cfg(windows)]
    {
        for ver in ["v13.5", "v13.4", "v13.3", "v13.2", "v13.1"] {
            let cand = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
                .join(ver)
                .join("bin")
                .join(exe_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    #[cfg(not(windows))]
    {
        for root in [
            "/usr/local/cuda-13.5",
            "/usr/local/cuda-13.4",
            "/usr/local/cuda-13.3",
            "/usr/local/cuda-13.2",
            "/usr/local/cuda-13",
            "/usr/local/cuda",
            "/opt/cuda",
        ] {
            let cand = PathBuf::from(root).join("bin").join(exe_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let cand = dir.join(exe_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn parse_bytecode_version(s: &str) -> Option<BytecodeVersion> {
    let t = s.trim();
    if t.starts_with("13.5") {
        Some(BytecodeVersion::V13_5)
    } else if t.starts_with("13.4") {
        Some(BytecodeVersion::V13_4)
    } else if t.starts_with("13.3") {
        Some(BytecodeVersion::V13_3)
    } else if t.starts_with("13.2") {
        Some(BytecodeVersion::V13_2)
    } else {
        None
    }
}

fn version_tag(v: BytecodeVersion) -> &'static str {
    match v {
        BytecodeVersion::V13_2 => "13.2",
        BytecodeVersion::V13_3 => "13.3",
        BytecodeVersion::V13_4 => "13.4",
        BytecodeVersion::V13_5 => "13.5",
        _ => "13.x",
    }
}

fn hex_prefix_16(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn sanitize_name(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

impl TileIrCompiler {
    pub fn discover() -> Result<Self, String> {
        let tileiras_path = find_tileiras()
            .ok_or_else(|| "tileiras executable not found (need CUDA 13.2+)".to_string())?;
        let ver_out = Command::new(&tileiras_path)
            .arg("--version")
            .output()
            .map_err(|e| format!("run tileiras --version: {e}"))?;
        let ver_text = format!(
            "{}{}",
            String::from_utf8_lossy(&ver_out.stdout),
            String::from_utf8_lossy(&ver_out.stderr)
        );
        let tileiras_version = ver_text
            .lines()
            .find(|l| l.contains("release ") || l.contains("V13."))
            .or_else(|| ver_text.lines().next())
            .unwrap_or("unknown")
            .trim()
            .to_string();

        let lv_out = Command::new(&tileiras_path)
            .arg("--list-versions")
            .output()
            .map_err(|e| format!("run tileiras --list-versions: {e}"))?;
        let lv_text = String::from_utf8_lossy(&lv_out.stdout);
        let mut supported_versions: Vec<BytecodeVersion> = lv_text
            .lines()
            .filter_map(parse_bytecode_version)
            .collect();
        if supported_versions.is_empty() {
            supported_versions.push(BytecodeVersion::V13_4);
        }
        let default_version = *supported_versions
            .last()
            .unwrap_or(&BytecodeVersion::V13_4);
        let cache_dir = default_cache_dir();
        Ok(Self {
            tileiras_path,
            tileiras_version,
            supported_versions,
            default_version,
            cache_dir,
        })
    }

    pub fn probe_status() -> TileIrStatus {
        let cache_dir = default_cache_dir();
        match Self::discover() {
            Ok(c) => TileIrStatus {
                available: true,
                tileiras_path: Some(c.tileiras_path.display().to_string()),
                tileiras_version: Some(c.tileiras_version),
                bytecode_version: Some(version_tag(c.default_version).to_string()),
                cache_dir: c.cache_dir.display().to_string(),
                supported_versions: c
                    .supported_versions
                    .into_iter()
                    .map(|v| version_tag(v).to_string())
                    .collect(),
            },
            Err(_) => TileIrStatus {
                available: false,
                tileiras_path: None,
                tileiras_version: None,
                bytecode_version: None,
                cache_dir: cache_dir.display().to_string(),
                supported_versions: Vec::new(),
            },
        }
    }

    pub fn compile_module(
        &self,
        module: &Module,
        arch: &str,
        version: BytecodeVersion,
    ) -> Result<CompiledCubin, String> {
        TargetCapabilities::new(version, arch)
            .validate_module(module)
            .map_err(|e| format!("Tile IR validation failed ({arch}, v{}): {e}", version_tag(version)))?;
        let bytecode = write_bytecode_version(module, version)
            .map_err(|e| format!("Tile IR bytecode emit failed: {e}"))?;
        let vtag = version_tag(version);
        let mut key_hasher = Sha256::new();
        key_hasher.update(&bytecode);
        key_hasher.update(arch.as_bytes());
        key_hasher.update(vtag.as_bytes());
        key_hasher.update(self.tileiras_version.as_bytes());
        let key_hex = hex_prefix_16(&key_hasher.finalize());
        let fname = format!(
            "{}_{}_v{}_{}.cubin",
            sanitize_name(&module.name),
            sanitize_name(arch),
            vtag,
            key_hex
        );
        std::fs::create_dir_all(&self.cache_dir)
            .map_err(|e| format!("create cutile cache dir {:?}: {e}", self.cache_dir))?;
        let cache_path = self.cache_dir.join(&fname);
        if cache_path.is_file() {
            if let Ok(bytes) = std::fs::read(&cache_path) {
                if !bytes.is_empty() {
                    return Ok(CompiledCubin {
                        kernel_name: module.name.clone(),
                        arch: arch.to_string(),
                        bytecode_version: vtag.to_string(),
                        cubin: bytes,
                        cache_path,
                        cache_hit: true,
                    });
                }
            }
        }
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp_bc = self.cache_dir.join(format!("tmp_{pid}_{seq}.tilebc"));
        let tmp_cubin = self.cache_dir.join(format!("tmp_{pid}_{seq}.cubin"));
        std::fs::write(&tmp_bc, &bytecode)
            .map_err(|e| format!("write temp bytecode {:?}: {e}", tmp_bc))?;

        let host_os = if cfg!(windows) { "windows" } else { "linux" };
        let output = Command::new(&self.tileiras_path)
            .arg(format!("--gpu-name={arch}"))
            .arg("--host-arch=x86_64")
            .arg(format!("--host-os={host_os}"))
            .arg("-O3")
            .arg("-o")
            .arg(&tmp_cubin)
            .arg(&tmp_bc)
            .output()
            .map_err(|e| {
                let _ = std::fs::remove_file(&tmp_bc);
                format!("launch tileiras: {e}")
            })?;
        let _ = std::fs::remove_file(&tmp_bc);
        if !output.status.success() {
            let _ = std::fs::remove_file(&tmp_cubin);
            return Err(format!(
                "tileiras failed for {} ({arch}, v{vtag}): {}{}",
                module.name,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        let cubin = std::fs::read(&tmp_cubin)
            .map_err(|e| format!("read assembled cubin {:?}: {e}", tmp_cubin))?;
        let _ = rename_replace(&tmp_cubin, &cache_path);
        Ok(CompiledCubin {
            kernel_name: module.name.clone(),
            arch: arch.to_string(),
            bytecode_version: vtag.to_string(),
            cubin,
            cache_path,
            cache_hit: false,
        })
    }
}

fn rename_replace(src: &Path, dst: &Path) -> std::io::Result<()> {
    if dst.exists() {
        let _ = std::fs::remove_file(dst);
    }
    std::fs::rename(src, dst)
}
