//! Model discovery, built-in tiny steering assets, and resumable auto-download for Inkling 2 Mini.
//!
//! Manual placement directory (canonical):
//!   `~/.inkling/models/` (overridable via `INKLING_MODELS_DIR`)
//!
//! Search order (before auto-downloading):
//!   1. Explicit CLI path (`-m`, `--dspark`, `--think-compress-dir`, `--ws-patch`)
//!   2. `$INKLING_MODELS_DIR/<name>` (if set)
//!   3. `<exe_dir>/models/<name>` and `<exe_dir>/<name>`
//!   4. `./models/<name>` and `../inkling-engine/models/<name>`
//!   5. `~/.inkling/models/<name>`
//!   6. LM Studio cache (`~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/` for base GGUF)
//!   7. Build checkout `<CARGO_MANIFEST_DIR>/models/<name>`
//!
//! If the default base GGUF (`Inkling-2-Mini-Q4_K_M.gguf`, 16.3 GiB) or DSpark drafter
//! (`mtp.safetensors`, 606 MiB) is not found locally, it is automatically downloaded via macOS's
//! built-in `curl` (resumable `.part` + atomic rename) into `~/.inkling/models/` unless
//! `INKLING_NO_AUTO_DOWNLOAD=1` is set.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const MODEL_GGUF_NAME: &str = "Inkling-2-Mini-Q4_K_M.gguf";
pub const MODEL_GGUF_URL: &str =
    "https://huggingface.co/lmstudio-community/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-Q4_K_M.gguf";
pub const MODEL_GGUF_HUMAN_SIZE: &str = "16.3 GiB";
pub const MODEL_GGUF_MIN_BYTES: u64 = 10_000_000_000;

pub const DSPARK_MTP_NAME: &str = "mtp.safetensors";
pub const DSPARK_MTP_ALIASES: &[&str] = &["mtp.safetensors", "dspark-intuit-mtp.safetensors"];
pub const DSPARK_MTP_URL: &str =
    "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/mtp.safetensors";
pub const DSPARK_MTP_HUMAN_SIZE: &str = "606 MiB";
pub const DSPARK_MTP_MIN_BYTES: u64 = 500_000_000;

/// Built-in 9 KiB Layer-17 Effort/Density steering direction (`[2304] f32` little-endian),
/// so `--fast` (`L17-Coda`) works out of the box even from a standalone binary.
pub const DEFAULT_THINK_EFFORT_L17_BYTES: &[u8] =
    include_bytes!("../assets/think_effort_l17.f32");

pub fn expand_tilde(path: &str) -> String {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                return format!("{home}/{rest}");
            }
        }
    } else if path == "~" {
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                return home;
            }
        }
    }
    path.to_string()
}

/// Canonical model cache directory: `$INKLING_MODELS_DIR` if set, otherwise `~/.inkling/models`.
pub fn canonical_models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("INKLING_MODELS_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(expand_tilde(trimmed));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home).join(".inkling").join("models");
        }
    }
    PathBuf::from("models")
}

pub fn auto_download_disabled() -> bool {
    std::env::var("INKLING_NO_AUTO_DOWNLOAD")
        .ok()
        .map(|v| {
            let s = v.trim().to_ascii_lowercase();
            matches!(s.as_str(), "1" | "true" | "yes" | "on")
        })
        .unwrap_or(false)
}

fn search_dirs(include_lmstudio: bool) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(env_dir) = std::env::var("INKLING_MODELS_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            dirs.push(PathBuf::from(expand_tilde(trimmed)));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.push(parent.join("models"));
            dirs.push(parent.to_path_buf());
        }
    }
    dirs.push(PathBuf::from("models"));
    dirs.push(PathBuf::from("../inkling-engine/models"));
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            let h = PathBuf::from(&home);
            dirs.push(h.join(".inkling").join("models"));
            if include_lmstudio {
                dirs.push(
                    h.join(".lmstudio")
                        .join("models")
                        .join("lmstudio-community")
                        .join("Inkling-2-Mini-GGUF"),
                );
            }
        }
    }
    dirs.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models"));
    dirs
}

pub fn find_existing_in_dirs(dirs: &[PathBuf], filenames: &[&str]) -> Option<PathBuf> {
    for dir in dirs {
        for name in filenames {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Locate an existing sidecar file (e.g. `.ipatch`, `think_eff_exp_bias.f32`) without downloading.
pub fn find_sidecar(filenames: &[&str]) -> Option<String> {
    let dirs = search_dirs(false);
    find_existing_in_dirs(&dirs, filenames).map(|p| p.to_string_lossy().to_string())
}

/// Locate an existing default base GGUF without downloading.
pub fn find_default_base_model() -> Option<PathBuf> {
    let dirs = search_dirs(true);
    find_existing_in_dirs(&dirs, &[MODEL_GGUF_NAME])
}

/// Locate an existing default DSpark drafter without downloading.
pub fn find_default_dspark() -> Option<PathBuf> {
    let dirs = search_dirs(false);
    find_existing_in_dirs(&dirs, DSPARK_MTP_ALIASES)
}

/// Resumable, atomic file download via system `curl` (`<dest>.part` -> `<dest>`).
pub fn download_file(
    url: &str,
    dest: &Path,
    label: &str,
    human_size: &str,
    min_bytes: u64,
) -> Result<(), String> {
    if auto_download_disabled() {
        return Err(format!(
            "{label} not found and INKLING_NO_AUTO_DOWNLOAD=1 is set.\n\
             Download manually from:\n  {url}\n\
             and place it at:\n  {}",
            dest.display()
        ));
    }

    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create model directory {}: {e}", parent.display()))?;
    }

    let part_path = PathBuf::from(format!("{}.part", dest.display()));
    eprintln!("[models] {label} not found locally.");
    eprintln!("[models] auto-downloading ({human_size}) from {url}");
    eprintln!("[models] destination: {}", dest.display());
    eprintln!("[models] (set INKLING_NO_AUTO_DOWNLOAD=1 or pass -m / --dspark to manage manually)");

    let curl_bin = if Path::new("/usr/bin/curl").is_file() {
        "/usr/bin/curl"
    } else {
        "curl"
    };

    let mut cmd = Command::new(curl_bin);
    cmd.args([
        "--fail",
        "--location",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "--continue-at",
        "-",
        "--progress-bar",
        "-o",
    ])
    .arg(&part_path);

    if let Ok(token) = std::env::var("HF_TOKEN") {
        let tok = token.trim();
        if !tok.is_empty() {
            cmd.arg("-H").arg(format!("Authorization: Bearer {tok}"));
        }
    }

    cmd.arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());

    let status = cmd
        .status()
        .map_err(|e| format!("failed to run `{curl_bin}` to download {label}: {e}"))?;
    if !status.success() {
        return Err(format!(
            "download of {label} failed (curl exit {:?}). Partial file kept at {} (re-run to resume) or download manually from {url}.",
            status.code(),
            part_path.display()
        ));
    }

    let meta = std::fs::metadata(&part_path)
        .map_err(|e| format!("stat downloaded {}: {e}", part_path.display()))?;
    if meta.len() < min_bytes {
        let _ = std::fs::remove_file(&part_path);
        return Err(format!(
            "downloaded {label} is unexpectedly small ({} bytes < {min_bytes} bytes); removed corrupt partial file",
            meta.len()
        ));
    }

    std::fs::rename(&part_path, dest).map_err(|e| {
        format!(
            "move {} -> {}: {e}",
            part_path.display(),
            dest.display()
        )
    })?;
    eprintln!(
        "[models] downloaded {label} ({:.2} MiB) -> {}",
        meta.len() as f64 / (1024.0 * 1024.0),
        dest.display()
    );
    Ok(())
}

/// Ensure the base GGUF model is present locally, auto-downloading into `~/.inkling/models/`
/// if no explicit `-m PATH` was provided and no local copy was found.
pub fn ensure_base_model(explicit_path: Option<&str>) -> Result<String, String> {
    if let Some(p) = explicit_path {
        let expanded = expand_tilde(p);
        if Path::new(&expanded).is_file() {
            return Ok(expanded);
        }
        return Err(format!("model file not found: {expanded}"));
    }
    if let Some(found) = find_default_base_model() {
        return Ok(found.to_string_lossy().to_string());
    }
    let dest = canonical_models_dir().join(MODEL_GGUF_NAME);
    download_file(
        MODEL_GGUF_URL,
        &dest,
        MODEL_GGUF_NAME,
        MODEL_GGUF_HUMAN_SIZE,
        MODEL_GGUF_MIN_BYTES,
    )?;
    Ok(dest.to_string_lossy().to_string())
}

/// Ensure the DSpark MTP drafter (`mtp.safetensors`) is present locally, auto-downloading into
/// `~/.inkling/models/` if no explicit `--dspark PATH` was provided and no local copy was found.
pub fn ensure_dspark_model(explicit_path: Option<&str>) -> Result<String, String> {
    if let Some(p) = explicit_path {
        let expanded = expand_tilde(p);
        if Path::new(&expanded).is_file() {
            return Ok(expanded);
        }
        return Err(format!("DSpark drafter file not found: {expanded}"));
    }
    if let Some(found) = find_default_dspark() {
        return Ok(found.to_string_lossy().to_string());
    }
    let dest = canonical_models_dir().join(DSPARK_MTP_NAME);
    download_file(
        DSPARK_MTP_URL,
        &dest,
        DSPARK_MTP_NAME,
        DSPARK_MTP_HUMAN_SIZE,
        DSPARK_MTP_MIN_BYTES,
    )?;
    Ok(dest.to_string_lossy().to_string())
}

/// Load the `[E]` F32 Layer-17 steering vector:
/// explicit `--think-compress-dir PATH` -> on-disk `think_effort_l17.f32` -> embedded built-in vector.
pub fn load_think_effort_l17(explicit_path: Option<&str>) -> Result<(Vec<f32>, String), String> {
    let expected_bytes = crate::engine::E * 4;
    let parse_f32s = |bytes: &[u8], src: &str| -> Result<(Vec<f32>, String), String> {
        if bytes.len() != expected_bytes {
            return Err(format!(
                "think-compress dir `{src}` has {} bytes (expected {expected_bytes})",
                bytes.len()
            ));
        }
        let dir: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        Ok((dir, src.to_string()))
    };

    if let Some(p) = explicit_path {
        let expanded = expand_tilde(p);
        let bytes = std::fs::read(&expanded)
            .map_err(|e| format!("cannot read think-compress dir `{expanded}`: {e}"))?;
        return parse_f32s(&bytes, &expanded);
    }
    if let Some(found) = find_sidecar(&["think_effort_l17.f32"]) {
        if let Ok(bytes) = std::fs::read(&found) {
            if bytes.len() == expected_bytes {
                return parse_f32s(&bytes, &found);
            }
        }
    }
    parse_f32s(DEFAULT_THINK_EFFORT_L17_BYTES, "built-in:think_effort_l17.f32")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_builtin_think_effort_l17_vector_is_valid() {
        assert_eq!(DEFAULT_THINK_EFFORT_L17_BYTES.len(), crate::engine::E * 4);
        let (dir, src) = load_think_effort_l17(None).expect("load built-in/local L17 vector");
        assert_eq!(dir.len(), crate::engine::E);
        assert!(dir.iter().all(|v| v.is_finite()));
        let l2: f32 = dir.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(l2 > 0.1, "expected non-zero L17 direction from {src}, got L2={l2}");
    }

    #[test]
    fn test_find_existing_in_dirs_respects_priority() {
        let tmp = std::env::temp_dir().join(format!(
            "inkling_models_test_{}",
            std::process::id()
        ));
        let d1 = tmp.join("first");
        let d2 = tmp.join("second");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&d1).unwrap();
        std::fs::create_dir_all(&d2).unwrap();
        std::fs::write(d2.join("mtp.safetensors"), b"second").unwrap();
        assert_eq!(
            find_existing_in_dirs(&[d1.clone(), d2.clone()], DSPARK_MTP_ALIASES),
            Some(d2.join("mtp.safetensors"))
        );
        std::fs::write(d1.join("dspark-intuit-mtp.safetensors"), b"first").unwrap();
        assert_eq!(
            find_existing_in_dirs(&[d1.clone(), d2.clone()], DSPARK_MTP_ALIASES),
            Some(d1.join("dspark-intuit-mtp.safetensors"))
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_explicit_missing_path_does_not_auto_download() {
        let err = ensure_base_model(Some("/nonexistent/definitely_missing_model.gguf"))
            .expect_err("explicit missing path must error");
        assert!(err.contains("model file not found"));
        let err = ensure_dspark_model(Some("/nonexistent/definitely_missing_mtp.safetensors"))
            .expect_err("explicit missing dspark must error");
        assert!(err.contains("DSpark drafter file not found"));
    }
}
