//! Cross-platform, zero-admin installer, uninstaller, and automatic `ffmpeg` provisioner
//! for macOS (11 Big Sur → 15 Sequoia+), Windows (10 & 11), and Linux (systemd & XDG desktop,
//! including native, Snap, and Flatpak VLC installations).
//!
//! Running `vlc-live-subs --install` once:
//! 1. Copies `vlc-live-subs` into the user's application bin folder.
//! 2. Locates `ffmpeg` or automatically downloads a standalone static `ffmpeg` binary.
//! 3. Installs `live_subs.lua` into all user VLC extension folders on the system.
//! 4. Registers and starts `vlc-live-subs --service` as an on-demand login background service
//!    (~5 MB idle RAM, 0% CPU, 0 MB GPU — loads AI models only when VLC requests a stream and
//!    automatically unloads them after playback ends).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use anyhow::{Context, Result, bail};

use crate::languages::{LANGUAGES, display_name, find_language};
use crate::models::{
    check_cached_models, clear_model_progress, configure_installer_progress,
    FilePin, download_file_with_progress, ensure_llm_model_ready, ensure_model_ready,
    ensure_nllb_model_ready, ensure_vad_model_ready, report_installer_milestone,
};

/// Per-user application directory holding `bin/vlc-live-subs` and standalone `bin/ffmpeg`.
pub fn app_home_dir() -> Result<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME").context("HOME is not set")?;
        return Ok(PathBuf::from(home).join("Library/Application Support/vlc-live-subs"));
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            return Ok(PathBuf::from(local).join("vlc-live-subs"));
        }
        if let Some(appdata) = std::env::var_os("APPDATA") {
            return Ok(PathBuf::from(appdata).join("vlc-live-subs"));
        }
        bail!("neither LOCALAPPDATA nor APPDATA is set");
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
            return Ok(PathBuf::from(xdg).join("vlc-live-subs"));
        }
        let home = std::env::var_os("HOME").context("HOME is not set")?;
        Ok(PathBuf::from(home).join(".local/share/vlc-live-subs"))
    }
}

/// Most translated subtitle languages one stream should carry. Each extra language costs
/// translation time on every sentence; above 3 most computers fall behind the speech.
pub const MAX_SUBTITLE_LANGS: usize = 3;

pub const DEFAULT_PREFERRED_LANGS: &str = "en,tr,es";

/// Turns "EN, tr es" into "en,tr,es": 1 to 3 known languages, no repeats (`orig` is implied).
pub fn normalize_preferred_langs(spec: &str) -> Result<String> {
    let mut out: Vec<&str> = Vec::new();
    for token in spec.split([',', ' ', ';']).map(str::trim).filter(|t| !t.is_empty()) {
        if token.eq_ignore_ascii_case("orig") {
            continue;
        }
        let Some(lang) = find_language(token) else {
            let mut codes: Vec<&str> = LANGUAGES.iter().map(|l| l.code).collect();
            codes.sort_unstable();
            bail!("unknown language `{token}` (choose from: {})", codes.join(", "));
        };
        if !out.contains(&lang.code) {
            out.push(lang.code);
        }
    }
    if out.is_empty() {
        bail!("choose at least one language");
    }
    if out.len() > MAX_SUBTITLE_LANGS {
        bail!("choose at most {MAX_SUBTITLE_LANGS} languages (you chose {})", out.len());
    }
    Ok(out.join(","))
}

fn preferred_langs_path() -> Result<PathBuf> {
    Ok(app_home_dir()?.join("preferred-languages.txt"))
}

/// The subtitle languages picked during setup, if any (the VLC extension starts with these).
pub fn load_preferred_langs() -> Option<String> {
    let raw = std::fs::read_to_string(preferred_langs_path().ok()?).ok()?;
    normalize_preferred_langs(raw.trim()).ok()
}

fn save_preferred_langs(langs: &str) -> Result<()> {
    let path = preferred_langs_path()?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, format!("{langs}\n"))
        .with_context(|| format!("failed to save {}", path.display()))
}

/// Asks in the terminal which languages to translate into; Enter keeps `current`.
fn ask_preferred_langs(current: &str) -> String {
    use std::io::{BufRead, Write};
    println!("Which languages should subtitles be translated into? Pick up to {MAX_SUBTITLE_LANGS}.");
    println!("  One language keeps things fastest; 3 needs a recent computer (see the user manual).");
    println!("  All {} languages:", LANGUAGES.len());
    let mut choices: Vec<String> =
        LANGUAGES.iter().map(|l| format!("{} ({})", display_name(l.code), l.code)).collect();
    choices.sort_unstable();
    for row in choices.chunks(4) {
        println!("  {}", row.iter().map(|c| format!("{c:<18}")).collect::<String>().trim_end());
    }
    let stdin = std::io::stdin();
    for _ in 0..5 {
        print!("Subtitle languages [{current}]: ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            return current.to_string();
        }
        if line.trim().is_empty() {
            return current.to_string();
        }
        match normalize_preferred_langs(&line) {
            Ok(langs) => return langs,
            Err(err) => println!("  {err}"),
        }
    }
    current.to_string()
}

/// Settles the preferred subtitle languages for `--install`: given on the command line, asked in
/// an interactive terminal, or kept from an earlier install (default en,tr,es).
fn choose_preferred_langs(requested: Option<&str>, interactive: bool) -> Result<String> {
    if let Some(spec) = requested {
        return normalize_preferred_langs(spec).context("--subtitle-langs");
    }
    let current = load_preferred_langs().unwrap_or_else(|| DEFAULT_PREFERRED_LANGS.to_string());
    if interactive {
        Ok(ask_preferred_langs(&current))
    } else {
        Ok(current)
    }
}

pub fn app_bin_dir() -> Result<PathBuf> {
    Ok(app_home_dir()?.join("bin"))
}

pub fn installed_exe_path() -> Result<PathBuf> {
    let name = if cfg!(windows) {
        "vlc-live-subs.exe"
    } else {
        "vlc-live-subs"
    };
    Ok(app_bin_dir()?.join(name))
}

/// All VLC Lua extension folders applicable to the current user (covers standard VLC,
/// macOS VLC.app, Windows VLC, Linux native packages, Snap VLC, and Flatpak VLC).
pub fn vlc_lua_extension_dirs() -> Result<Vec<PathBuf>> {
    let mut dirs = Vec::new();
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = std::env::var_os("HOME") {
            dirs.push(
                PathBuf::from(home)
                    .join("Library/Application Support/org.videolan.vlc/lua/extensions"),
            );
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            dirs.push(PathBuf::from(appdata).join("vlc").join("lua").join("extensions"));
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        if let Some(home) = std::env::var_os("HOME") {
            let home_path = PathBuf::from(home);
            dirs.push(home_path.join(".local/share/vlc/lua/extensions"));
            let flatpak_root = home_path.join(".var/app/org.videolan.VLC");
            if flatpak_root.exists() {
                dirs.push(flatpak_root.join("data/vlc/lua/extensions"));
            }
            let snap_current = home_path.join("snap/vlc/current");
            if snap_current.exists() {
                dirs.push(snap_current.join(".local/share/vlc/lua/extensions"));
            }
        }
    }
    if dirs.is_empty() {
        bail!("could not determine user home/config directory for VLC");
    }
    Ok(dirs)
}

/// Install ONLY the VLC Lua extension file into all detected user VLC directories.
pub fn install_vlc_lua_only(lua_source: &str) -> Result<Vec<PathBuf>> {
    let targets = vlc_lua_extension_dirs()?;
    let mut written = Vec::with_capacity(targets.len());
    for dir in targets {
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create {}", dir.display()))?;
        let dest = dir.join("live_subs.lua");
        std::fs::write(&dest, lua_source)
            .with_context(|| format!("failed to write {}", dest.display()))?;
        written.push(dest);
    }
    Ok(written)
}

/// Probe whether a given `ffmpeg` binary path actually runs (`ffmpeg -version`).
fn ffmpeg_works(candidate: &Path) -> bool {
    Command::new(candidate)
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Locate an existing working `ffmpeg` across `requested`, `PATH`, our app `bin/` folder,
/// and standard macOS / Windows / Linux package manager locations, always returning an
/// **absolute path** whenever possible so background daemons (`launchd`, `systemd --user`,
/// Windows `Run` registry) never fail due to a stripped login `PATH`.
pub fn find_existing_ffmpeg(requested: &str) -> Option<String> {
    let req_path = Path::new(requested);
    if (req_path.is_absolute() || req_path.components().count() > 1) && ffmpeg_works(req_path) {
        let abs = std::fs::canonicalize(req_path).unwrap_or_else(|_| req_path.to_path_buf());
        return Some(abs.to_string_lossy().into_owned());
    }

    let bin_names: &[&str] = if cfg!(windows) {
        &["ffmpeg.exe", "ffmpeg"]
    } else {
        &["ffmpeg"]
    };

    let mut candidates: Vec<PathBuf> = Vec::new();

    // 1. Search every directory in current `PATH` so bare `"ffmpeg"` resolves to its full path.
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if req_path.components().count() == 1 && requested != "ffmpeg" && requested != "ffmpeg.exe" {
                candidates.push(dir.join(requested));
            }
            for name in bin_names {
                candidates.push(dir.join(name));
            }
        }
    }

    // 2. Check our own per-user `vlc-live-subs/bin` folder.
    if let Ok(bin_dir) = app_bin_dir() {
        candidates.push(bin_dir.join(if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" }));
    }

    #[cfg(target_os = "macos")]
    {
        candidates.push(PathBuf::from("/opt/homebrew/bin/ffmpeg"));
        candidates.push(PathBuf::from("/usr/local/bin/ffmpeg"));
        candidates.push(PathBuf::from("/opt/local/bin/ffmpeg"));
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            candidates.push(
                PathBuf::from(&local)
                    .join("Microsoft")
                    .join("WinGet")
                    .join("Links")
                    .join("ffmpeg.exe"),
            );
        }
        // Only per-user folders: `C:\ffmpeg` and folders under `ProgramData` can be created by any
        // user on a shared PC, so a program planted there must never be picked up and autostarted.
        // (Chocolatey's own folder is on PATH when it is installed, which step 1 already covers.)
        if let Some(home) = std::env::var_os("USERPROFILE") {
            candidates.push(PathBuf::from(home).join("scoop").join("shims").join("ffmpeg.exe"));
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        candidates.push(PathBuf::from("/usr/bin/ffmpeg"));
        candidates.push(PathBuf::from("/usr/local/bin/ffmpeg"));
        candidates.push(PathBuf::from("/snap/bin/ffmpeg"));
        if let Some(home) = std::env::var_os("HOME") {
            candidates.push(PathBuf::from(home).join(".local/bin/ffmpeg"));
        }
    }

    for cand in candidates {
        if cand.exists() && ffmpeg_works(&cand) {
            let abs = std::fs::canonicalize(&cand).unwrap_or(cand);
            return Some(abs.to_string_lossy().into_owned());
        }
    }

    // Final fallback if `Command::new(requested)` works via OS shell lookup.
    if ffmpeg_works(req_path) {
        return Some(requested.to_string());
    }
    None
}

/// Resolve `ffmpeg`, or automatically download a standalone static `ffmpeg` binary into
/// the user's `vlc-live-subs/bin` folder so non-technical users need zero extra installs.
pub async fn ensure_ffmpeg_ready(requested: &str) -> Result<String> {
    if let Some(found) = find_existing_ffmpeg(requested) {
        return Ok(found);
    }

    let bin_dir = app_bin_dir()?;
    tokio::fs::create_dir_all(&bin_dir).await?;
    let target_bin = bin_dir.join(if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" });

    let pin = static_ffmpeg_download_spec()?;
    let archive_path = bin_dir.join("ffmpeg-download.zip");

    tracing::info!(
        url = %pin.file.url,
        dest = %target_bin.display(),
        "ffmpeg not found on system; downloading standalone static ffmpeg {}...",
        FFMPEG_VERSION
    );
    println!("      ffmpeg not found on system — downloading standalone static ffmpeg {FFMPEG_VERSION}...");
    download_file_with_progress(pin.file.url, &archive_path, "FFmpeg Media Engine", Some(pin.file.expected()))
        .await?;

    report_installer_milestone(28, "Step 2 of 5: Extracting FFmpeg", "Unpacking standalone ffmpeg binary...");
    let (archive, target) = (archive_path.clone(), target_bin.clone());
    let inner = pin.inner_path;
    tokio::task::spawn_blocking(move || extract_ffmpeg_from_zip(&archive, inner, &target)).await??;
    let _ = tokio::fs::remove_file(&archive_path).await;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&target_bin)?.permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&target_bin, perms)?;
    }

    if !ffmpeg_works(&target_bin) {
        bail!(
            "downloaded ffmpeg at {} failed `-version` verification",
            target_bin.display()
        );
    }
    println!("Standalone ffmpeg installed to: {}", target_bin.display());
    Ok(target_bin.to_string_lossy().into_owned())
}

/// The ffmpeg release the installer downloads when none is on the system.
const FFMPEG_VERSION: &str = "9.1";

/// A pinned ffmpeg zip and the path of the ffmpeg program inside it.
struct FfmpegPin {
    file: FilePin,
    inner_path: &'static str,
}

/// Versioned ffmpeg 9.1 builds whose addresses never change, each checked by SHA-256 and size:
/// Martin Riedl's build server for macOS and Linux, Gyan's essentials build for Windows.
/// Windows on ARM runs the x86-64 build under emulation, like the app itself.
fn static_ffmpeg_download_spec() -> Result<FfmpegPin> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        return Ok(FfmpegPin {
            file: FilePin {
                url: "https://ffmpeg.martin-riedl.de/download/macos/arm64/1795207104_9.1/ffmpeg.zip",
                sha256: "1f66e9a690a7f1c9e60b012379f8869c11818d1797f45b21dbb2f2564ba61ae1",
                size: 28_623_086,
            },
            inner_path: "ffmpeg",
        });
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        return Ok(FfmpegPin {
            file: FilePin {
                url: "https://ffmpeg.martin-riedl.de/download/macos/amd64/1795212433_9.1/ffmpeg.zip",
                sha256: "35b3d82cccc2c1d644d49d15f5e57eb913a08ef68f798042c90eecec62c51f1e",
                size: 34_064_287,
            },
            inner_path: "ffmpeg",
        });
    }
    #[cfg(target_os = "windows")]
    {
        return Ok(FfmpegPin {
            file: FilePin {
                url: "https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip",
                sha256: "b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd",
                size: 119_467_219,
            },
            inner_path: "ffmpeg-9.1-essentials_build/bin/ffmpeg.exe",
        });
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        return Ok(FfmpegPin {
            file: FilePin {
                url: "https://ffmpeg.martin-riedl.de/download/linux/amd64/1795205506_9.1/ffmpeg.zip",
                sha256: "707d4fa675932cc310e39e1506ac9224049786119689e345fed1c453a8a0896e",
                size: 33_573_944,
            },
            inner_path: "ffmpeg",
        });
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        return Ok(FfmpegPin {
            file: FilePin {
                url: "https://ffmpeg.martin-riedl.de/download/linux/arm64/1795204341_9.1/ffmpeg.zip",
                sha256: "e42242dd20b01cf9fe6cff1902b6e5e72be07c2b551d95abc8f332cdb0ff7d86",
                size: 29_002_466,
            },
            inner_path: "ffmpeg",
        });
    }
    #[allow(unreachable_code)]
    {
        bail!(
            "automatic ffmpeg download is not configured for {}/{}; please install ffmpeg via your package manager",
            std::env::consts::OS,
            std::env::consts::ARCH
        )
    }
}

/// Copy the one entry named `inner_path` out of a verified zip into `target_bin`. Nothing else in
/// the archive is written, so names like `../x` in it can never reach the disk.
fn extract_ffmpeg_from_zip(archive: &Path, inner_path: &str, target_bin: &Path) -> Result<()> {
    let file = std::fs::File::open(archive)
        .with_context(|| format!("failed to open {}", archive.display()))?;
    let mut zip = zip::ZipArchive::new(std::io::BufReader::new(file))
        .context("downloaded ffmpeg archive is not a valid zip")?;
    let mut entry = zip
        .by_name(inner_path)
        .with_context(|| format!("could not locate `{inner_path}` inside the ffmpeg archive"))?;
    let tmp = target_bin.with_extension("partial");
    {
        let mut out = std::fs::File::create(&tmp)
            .with_context(|| format!("failed to create {}", tmp.display()))?;
        std::io::copy(&mut entry, &mut out).context("failed to unpack ffmpeg")?;
    }
    std::fs::rename(&tmp, target_bin)
        .with_context(|| format!("failed to install {}", target_bin.display()))?;
    Ok(())
}

/// Options controlling `--install` model pre-fetching and GUI progress reporting.
#[derive(Debug, Clone)]
pub struct InstallOptions {
    pub port: u16,
    pub whisper_model: String,
    pub skip_model_prefetch: bool,
    pub prefetch_translator: Option<String>,
    pub progress_file: Option<PathBuf>,
    /// Preferred subtitle languages (`--subtitle-langs en,tr`); asked for when not given.
    pub preferred_langs: Option<String>,
}

impl Default for InstallOptions {
    fn default() -> Self {
        Self {
            port: 8787,
            whisper_model: "small".to_string(),
            skip_model_prefetch: false,
            prefetch_translator: None,
            progress_file: None,
            preferred_langs: None,
        }
    }
}

/// Copy the new program over the installed one. A helper that was just told to stop can hold its
/// file for a moment longer, so keep trying for about 5 seconds.
fn replace_binary(from: &Path, to: &Path) -> Result<()> {
    let mut tries = 0;
    loop {
        // Unlinking first lets Unix replace a program that is still running.
        #[cfg(unix)]
        let _ = std::fs::remove_file(to);
        match std::fs::copy(from, to) {
            Ok(_) => return Ok(()),
            Err(_) if tries < 20 => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(250));
            }
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("failed to copy {} -> {}", from.display(), to.display()));
            }
        }
    }
}

/// Run a download step up to 3 times. Finished files are kept and partial ones resume.
async fn with_retries<T, F, Fut>(what: &str, mut step: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T>>,
{
    const ATTEMPTS: u32 = 3;
    let mut attempt = 1;
    loop {
        match step().await {
            Ok(v) => return Ok(v),
            Err(err) if attempt < ATTEMPTS => {
                println!("      {what}: {err:#}. Trying again ({attempt} of {} retries)...", ATTEMPTS - 1);
                tokio::time::sleep(Duration::from_secs(2 * u64::from(attempt))).await;
                attempt += 1;
            }
            Err(err) => return Err(err),
        }
    }
}

/// Where setup leaves a message (a failure, or something to know) for the Windows wizard, whose
/// progress window closes as soon as setup ends.
fn setup_message_path() -> Result<PathBuf> {
    Ok(app_home_dir()?.join("setup-message.txt"))
}

/// Write the wizard's message as plain ASCII (Inno Setup reads it as ANSI); empty removes it.
pub fn write_setup_message(message: &str) {
    let Ok(path) = setup_message_path() else { return };
    if message.is_empty() {
        let _ = std::fs::remove_file(path);
        return;
    }
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let ascii: String = message.chars().map(|c| if c.is_ascii() { c } else { '?' }).collect();
    let _ = std::fs::write(path, ascii);
}

/// Setup step 3: download the speech models, and the translator if one was picked.
async fn prefetch_models(opts: &InstallOptions) -> Result<()> {
    let cached_before = check_cached_models(&opts.whisper_model);
    let has_extra_translator = opts
        .prefetch_translator
        .as_deref()
        .map(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("none"))
        .unwrap_or(false);
    let speech_end_pct = if has_extra_translator { 52 } else { 85 };

    if cached_before.vad_cached && cached_before.whisper_cached {
        report_installer_milestone(
            speech_end_pct,
            "Step 3 of 5: Core Speech AI Ready",
            "Whisper + Silero VAD already cached locally.",
        );
        let _ = ensure_vad_model_ready(None).await?;
        let _ = ensure_model_ready(&opts.whisper_model).await?;
        println!(
            "[3/5] Verified Core Speech AI (Whisper `{}` + Silero VAD): already cached!",
            opts.whisper_model
        );
    } else {
        println!(
            "[3/5] Downloading Core Speech AI (Silero VAD + Whisper `{}`, ~182 MB)...",
            opts.whisper_model
        );
        configure_installer_progress(
            true,
            None,
            30,
            34,
            "Step 3 of 5: Downloading Silero Voice Detector",
        );
        let _ = ensure_vad_model_ready(None).await?;

        configure_installer_progress(
            true,
            None,
            34,
            speech_end_pct,
            &format!("Step 3 of 5: Downloading Whisper Speech AI ({})", opts.whisper_model),
        );
        let _ = ensure_model_ready(&opts.whisper_model).await?;
        println!("      Core Speech AI cached and ready!");
    }

    if let Some(ref tr) = opts.prefetch_translator {
        let norm = tr.trim().to_ascii_lowercase();
        if !norm.is_empty() && norm != "none" {
            println!("      Pre-downloading AI Translation Model (`{norm}`)...");
            configure_installer_progress(
                true,
                None,
                speech_end_pct,
                88,
                &format!("Step 3 of 5: Downloading AI Translator ({norm})"),
            );
            if norm == "nllb" || norm == "nllb-200" {
                let _ = ensure_nllb_model_ready(None).await?;
            } else {
                let _ = ensure_llm_model_ready(&norm).await?;
            }
            println!("      Translation model `{norm}` cached and ready!");
        }
    }
    Ok(())
}

/// Full 1-command installation across macOS, Windows, and Linux:
/// 1. Installs the `vlc-live-subs` engine binary
/// 2. Verifies or downloads standalone `ffmpeg` (with live `%` progress)
/// 3. Pre-downloads Core Speech AI (`Silero VAD` + `Whisper`, ~182 MB) with live `%` progress
///    (plus optional translator pre-fetch if requested)
/// 4. Installs the VLC Lua Extension (`live_subs.lua`)
/// 5. Registers & starts the zero-RAM on-demand login background service and verifies `/health`
pub async fn run_full_install(lua_source: &str, opts: InstallOptions) -> Result<()> {
    println!("=== Installing VLC Live AI Subtitles (v{}) ===", env!("CARGO_PKG_VERSION"));
    println!("This setup configures your VLC Extension, background AI helper, FFmpeg, and Core Speech AI.\n");

    write_setup_message("");
    crate::transcriber::check_cpu_support()?;

    // Ask first, so nobody has to wait through the downloads to answer.
    let interactive = opts.progress_file.is_none() && std::io::IsTerminal::is_terminal(&std::io::stdin());
    let preferred_langs = choose_preferred_langs(opts.preferred_langs.as_deref(), interactive)?;
    save_preferred_langs(&preferred_langs)?;
    println!("Subtitle languages: {preferred_langs} (change them any time in the VLC extension)\n");

    configure_installer_progress(
        true,
        opts.progress_file.clone(),
        2,
        10,
        "Step 1 of 5: Installing Engine Binary",
    );

    // 1. Copy binary to user application bin dir.
    let current_exe = std::env::current_exe().context("failed to determine current executable")?;
    let target_exe = installed_exe_path()?;
    if let Some(parent) = target_exe.parent() {
        std::fs::create_dir_all(parent)?;
    }

    // Stop any running background service before overwriting the binary (required on Windows!).
    let _ = stop_background_service();

    if current_exe.canonicalize().ok() != target_exe.canonicalize().ok() {
        replace_binary(&current_exe, &target_exe)?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&target_exe)?.permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&target_exe, perms)?;
    }
    println!("[1/5] Installed engine binary: {}", target_exe.display());

    // 2. Ensure `ffmpeg` is available (detects system ffmpeg or auto-downloads static binary).
    configure_installer_progress(
        true,
        None,
        10,
        30,
        "Step 2 of 5: Verifying FFmpeg Media Engine",
    );
    // A failed download must not leave a half-finished setup: everything here is also fetched on
    // first use, so note it, finish installing, and tell the user at the end.
    let mut notices: Vec<String> = Vec::new();
    let ffmpeg_path = match with_retries("FFmpeg", || ensure_ffmpeg_ready("ffmpeg")).await {
        Ok(path) => {
            println!("[2/5] Verified ffmpeg: {path}");
            path
        }
        Err(err) => {
            println!("[2/5] WARNING: ffmpeg is not ready: {err:#}");
            notices.push(format!("FFmpeg could not be downloaded ({err:#})."));
            "ffmpeg".to_string()
        }
    };

    // 3. Pre-download Core Speech AI (`Silero VAD` + `Whisper`) with real-time progress bar
    // so speech transcription is ready immediately on first launch in VLC!
    if opts.skip_model_prefetch {
        report_installer_milestone(
            85,
            "Step 3 of 5: Skipping AI Model Preload",
            "Models will download automatically on first use inside VLC.",
        );
        println!("[3/5] Skipped AI model preload (will auto-download with live % inside VLC).");
    } else {
        if let Err(err) = with_retries("AI models", || prefetch_models(&opts)).await {
            println!("[3/5] WARNING: the AI models are not ready: {err:#}");
            notices.push(format!("The AI models could not be downloaded ({err:#})."));
        }
    }

    // 4. Install VLC Lua extension into all user VLC folders.
    report_installer_milestone(
        90,
        "Step 4 of 5: Installing VLC Extension",
        "Copying live_subs.lua into VLC extensions folder...",
    );
    let lua_paths = install_vlc_lua_only(lua_source)?;
    for p in &lua_paths {
        println!("[4/5] Installed VLC Extension: {}", p.display());
    }

    // 5. Register & start the zero-RAM on-demand background service (`--service`).
    report_installer_milestone(
        95,
        "Step 5 of 5: Starting On-Demand Background Service",
        "Registering login service and checking /health...",
    );
    register_and_start_service(&target_exe, &ffmpeg_path, opts.port)?;
    println!(
        "[5/5] Registered & started on-demand background service (port {})",
        opts.port
    );

    // Verify `/health` responds cleanly.
    let health_url = format!("http://127.0.0.1:{}/health", opts.port);
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()?;
    let mut healthy = false;
    for _ in 0..25 {
        if let Ok(r) = client.get(&health_url).send().await {
            if r.status().is_success() {
                healthy = true;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    report_installer_milestone(
        100,
        "Installation Complete!",
        "VLC Live AI Subtitles is installed and ready.",
    );
    configure_installer_progress(false, None, 100, 100, "Done");
    clear_model_progress();

    let final_cache = check_cached_models(&opts.whisper_model);
    if healthy {
        println!("\nSUCCESS! VLC Live AI Subtitles is ready (~11 MB idle RAM, 0 MB GPU).");
    } else {
        println!(
            "\nInstalled! (Background service is starting on {health_url}; if needed, log out/in once.)"
        );
    }
    println!("\nAI Model Cache Status:");
    println!(
        "  • Core Speech AI (Whisper `{}` + Silero VAD): {}",
        opts.whisper_model,
        if final_cache.whisper_cached && final_cache.vad_cached {
            "CACHED & READY"
        } else {
            "Will auto-download on 1st stream"
        }
    );
    println!(
        "  • TranslateGemma-4B (Idiomatic GPU LLM, ~2.3 GB): {}",
        if final_cache.translategemma_4b_cached {
            "CACHED & READY"
        } else {
            "Auto-downloads on 1st use inside VLC (video plays immediately with live % on screen!)"
        }
    );
    println!(
        "  • NLLB-200 INT8 (Fast CPU Translator, ~616 MB):   {}",
        if final_cache.nllb_cached {
            "CACHED & READY"
        } else {
            "Auto-downloads on 1st use inside VLC (video plays immediately with live % on screen!)"
        }
    );
    if !notices.is_empty() {
        let text = format!(
            "{} Everything else is installed. The download starts again the first time you press Start in VLC. If it keeps failing, check your internet connection, firewall and free disk space.",
            notices.join(" ")
        );
        println!("\nNOTE: {text}");
        write_setup_message(&text);
    }
    println!("\nHow to use:");
    println!("  1. Open (or restart) VLC Media Player and play any stream or video.");
    #[cfg(target_os = "macos")]
    println!("  2. Click: VLC -> Extensions -> Live AI Subtitles");
    #[cfg(not(target_os = "macos"))]
    println!("  2. Click: View -> Live AI Subtitles");
    println!("  3. Choose your languages & engine and click Start — switch tracks anytime under Subtitles -> Sub Track!");
    Ok(())
}

/// Cleanly stop the background service, unregister login startup, and remove installed files.
pub fn run_full_uninstall() -> Result<()> {
    println!("=== Uninstalling VLC Live AI Subtitles ===");
    let _ = stop_and_remove_service();

    if let Ok(dirs) = vlc_lua_extension_dirs() {
        for dir in dirs {
            let lua = dir.join("live_subs.lua");
            if lua.exists() {
                let _ = std::fs::remove_file(&lua);
                println!("Removed VLC extension: {}", lua.display());
            }
        }
    }

    if let Ok(exe) = installed_exe_path() {
        if exe.exists() {
            // On Windows a running exe cannot delete itself; ignore if self-invoked from target.
            let _ = std::fs::remove_file(&exe);
            println!("Removed engine binary: {}", exe.display());
        }
    }

    println!("Uninstalled cleanly. (Cached AI models in your OS cache folder were kept; delete the `vlc-live-subs` cache folder if you also want to reclaim model disk space.)");
    Ok(())
}

/// Windows Script Host reads a script as the PC's old code page unless it is UTF-16 with a byte
/// order mark, so a user folder such as `C:\Users\Jürgen` would otherwise be misread.
#[cfg(any(test, target_os = "windows"))]
fn utf16_with_bom(text: &str) -> Vec<u8> {
    std::iter::once(0xFEFF_u16)
        .chain(text.encode_utf16())
        .flat_map(u16::to_le_bytes)
        .collect()
}

/// The process ids in `pgrep` output, without `own`.
#[cfg(any(test, not(any(target_os = "macos", target_os = "windows"))))]
fn other_pids(pgrep_output: &str, own: u32) -> Vec<u32> {
    pgrep_output
        .lines()
        .filter_map(|line| line.trim().parse().ok())
        .filter(|pid| *pid != own)
        .collect()
}

#[cfg(target_os = "macos")]
const MACOS_PLIST_LABEL: &str = "com.vlclivesubs.agent";

#[cfg(target_os = "macos")]
fn macos_plist_path() -> Result<PathBuf> {
    let home = std::env::var_os("HOME").context("HOME is not set")?;
    Ok(PathBuf::from(home)
        .join("Library/LaunchAgents")
        .join(format!("{MACOS_PLIST_LABEL}.plist")))
}

#[cfg(target_os = "macos")]
fn macos_uid() -> String {
    Command::new("id")
        .arg("-u")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "501".to_string())
}

#[cfg(target_os = "macos")]
fn register_and_start_service(exe: &Path, ffmpeg_path: &str, port: u16) -> Result<()> {
    let plist_path = macos_plist_path()?;
    if let Some(parent) = plist_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let log_dir = PathBuf::from(&home).join("Library/Logs");
    let _ = std::fs::create_dir_all(&log_dir);
    let log_path = log_dir.join("vlc-live-subs.log");

    let plist = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{label}</string>
    <key>ProgramArguments</key>
    <array>
        <string>{exe}</string>
        <string>--service</string>
        <string>--port</string>
        <string>{port}</string>
        <string>--ffmpeg</string>
        <string>{ffmpeg}</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>ProcessType</key>
    <string>Interactive</string>
    <key>StandardOutPath</key>
    <string>{log}</string>
    <key>StandardErrorPath</key>
    <string>{log}</string>
</dict>
</plist>
"#,
        label = MACOS_PLIST_LABEL,
        exe = xml_escape(&exe.to_string_lossy()),
        port = port,
        ffmpeg = xml_escape(ffmpeg_path),
        log = xml_escape(&log_path.to_string_lossy()),
    );
    std::fs::write(&plist_path, plist)?;

    let uid = macos_uid();
    let domain = format!("gui/{uid}");
    let _ = Command::new("launchctl")
        .args(["bootout", &format!("{domain}/{MACOS_PLIST_LABEL}")])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();

    let boot = Command::new("launchctl")
        .args(["bootstrap", &domain])
        .arg(&plist_path)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();

    if !boot.map(|s| s.success()).unwrap_or(false) {
        // Fallback for older macOS releases (macOS 10.14 - 11).
        let _ = Command::new("launchctl")
            .arg("unload")
            .arg(&plist_path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        Command::new("launchctl")
            .args(["load", "-w"])
            .arg(&plist_path)
            .status()
            .context("failed to load macOS LaunchAgent via launchctl")?;
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn stop_background_service() -> Result<()> {
    let uid = macos_uid();
    let _ = Command::new("launchctl")
        .args(["bootout", &format!("gui/{uid}/{MACOS_PLIST_LABEL}")])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    if let Ok(plist_path) = macos_plist_path() {
        if plist_path.exists() {
            let _ = Command::new("launchctl")
                .arg("unload")
                .arg(&plist_path)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn stop_and_remove_service() -> Result<()> {
    let _ = stop_background_service();
    if let Ok(plist_path) = macos_plist_path() {
        if plist_path.exists() {
            let _ = std::fs::remove_file(&plist_path);
            println!("Removed LaunchAgent: {}", plist_path.display());
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[cfg(target_os = "windows")]
fn register_and_start_service(exe: &Path, ffmpeg_path: &str, port: u16) -> Result<()> {
    let bin_dir = app_bin_dir()?;
    std::fs::create_dir_all(&bin_dir)?;
    let vbs_path = bin_dir.join("vlc-live-subs-hidden.vbs");
    // WindowStyle = 0 launches `vlc-live-subs.exe --service` completely hidden (no console flash)
    // across all Windows 10 and Windows 11 editions without needing administrator privileges.
    let cmd_str = format!(
        "\"\"{}\"\" --service --port {} --ffmpeg \"\"{}\"\"",
        exe.display(),
        port,
        ffmpeg_path
    );
    let vbs = format!(
        "Set WshShell = CreateObject(\"WScript.Shell\")\r\nWshShell.Run \"{cmd_str}\", 0, False\r\n"
    );
    std::fs::write(&vbs_path, utf16_with_bom(&vbs))?;

    let run_val = format!("wscript.exe //B //Nologo \"{}\"", vbs_path.display());
    let status = Command::new("reg.exe")
        .args([
            "add",
            r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run",
            "/v",
            "VLCLiveSubs",
            "/t",
            "REG_SZ",
            "/d",
            &run_val,
            "/f",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .context("failed to register Windows startup entry via reg.exe")?;
    if !status.success() {
        bail!("reg.exe failed to register HKCU Run entry");
    }

    Command::new("wscript.exe")
        .arg("//B")
        .arg("//Nologo")
        .arg(&vbs_path)
        .spawn()
        .context("failed to start background service via wscript.exe")?;
    Ok(())
}

#[cfg(target_os = "windows")]
fn stop_background_service() -> Result<()> {
    // The installer has the same image name: without the filter taskkill ends setup itself.
    let not_us = format!("PID ne {}", std::process::id());
    let _ = Command::new("taskkill.exe")
        .args(["/F", "/IM", "vlc-live-subs.exe", "/FI", &not_us])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    Ok(())
}

#[cfg(target_os = "windows")]
fn stop_and_remove_service() -> Result<()> {
    let _ = Command::new("reg.exe")
        .args([
            "delete",
            r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run",
            "/v",
            "VLCLiveSubs",
            "/f",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    if let Ok(bin_dir) = app_bin_dir() {
        let _ = std::fs::remove_file(bin_dir.join("vlc-live-subs-hidden.vbs"));
    }
    let _ = stop_background_service();
    Ok(())
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn register_and_start_service(exe: &Path, ffmpeg_path: &str, port: u16) -> Result<()> {
    let home = std::env::var_os("HOME").context("HOME is not set")?;
    let home_path = PathBuf::from(&home);

    // Also create `~/.local/bin/vlc-live-subs` convenience symlink if `~/.local/bin` exists or can be created.
    let local_bin = home_path.join(".local/bin");
    if std::fs::create_dir_all(&local_bin).is_ok() {
        let link = local_bin.join("vlc-live-subs");
        let _ = std::fs::remove_file(&link);
        #[cfg(unix)]
        let _ = std::os::unix::fs::symlink(exe, &link);
    }

    // 1. systemd --user unit (standard across Ubuntu, Debian, Fedora, Arch, Mint, openSUSE).
    let systemd_dir = home_path.join(".config/systemd/user");
    std::fs::create_dir_all(&systemd_dir)?;
    let unit_path = systemd_dir.join("vlc-live-subs.service");
    let unit = format!(
        "[Unit]\n\
         Description=VLC Live AI Subtitles On-Demand Proxy\n\
         After=network.target\n\n\
         [Service]\n\
         Type=simple\n\
         ExecStart=\"{exe}\" --service --port {port} --ffmpeg \"{ffmpeg}\"\n\
         Restart=on-failure\n\
         RestartSec=2\n\n\
         [Install]\n\
         WantedBy=default.target\n",
        exe = exe.display(),
        port = port,
        ffmpeg = ffmpeg_path
    );
    std::fs::write(&unit_path, unit)?;

    let systemd_ok = Command::new("systemctl")
        .args(["--user", "daemon-reload"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
        && Command::new("systemctl")
            .args(["--user", "enable", "--now", "vlc-live-subs.service"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);

    if !systemd_ok {
        // 2. Fallback for non-systemd Linux desktops / WSL (XDG Autostart + immediate detached spawn).
        let autostart_dir = home_path.join(".config/autostart");
        std::fs::create_dir_all(&autostart_dir)?;
        let desktop_path = autostart_dir.join("vlc-live-subs.desktop");
        let desktop = format!(
            "[Desktop Entry]\n\
             Type=Application\n\
             Name=VLC Live AI Subtitles\n\
             Exec=\"{exe}\" --service --port {port} --ffmpeg \"{ffmpeg}\"\n\
             Terminal=false\n\
             X-GNOME-Autostart-enabled=true\n",
            exe = exe.display(),
            port = port,
            ffmpeg = ffmpeg_path
        );
        std::fs::write(desktop_path, desktop)?;

        // Its own process group: closing the terminal that ran setup must not stop the helper.
        use std::os::unix::process::CommandExt;
        Command::new(exe)
            .args(["--service", "--port", &port.to_string(), "--ffmpeg", ffmpeg_path])
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("failed to spawn background vlc-live-subs service")?;
    }
    Ok(())
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn stop_background_service() -> Result<()> {
    let _ = Command::new("systemctl")
        .args(["--user", "stop", "vlc-live-subs.service"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    // The installer has the same process name, so `pkill -x` would end setup itself.
    if let Ok(out) = Command::new("pgrep").args(["-x", "vlc-live-subs"]).output() {
        for pid in other_pids(&String::from_utf8_lossy(&out.stdout), std::process::id()) {
            let _ = Command::new("kill")
                .arg(pid.to_string())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn stop_and_remove_service() -> Result<()> {
    let _ = Command::new("systemctl")
        .args(["--user", "disable", "--now", "vlc-live-subs.service"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let _ = stop_background_service();
    if let Some(home) = std::env::var_os("HOME") {
        let home_path = PathBuf::from(home);
        let _ = std::fs::remove_file(home_path.join(".config/systemd/user/vlc-live-subs.service"));
        let _ = std::fs::remove_file(home_path.join(".config/autostart/vlc-live-subs.desktop"));
        let _ = std::fs::remove_file(home_path.join(".local/bin/vlc-live-subs"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stopping_the_service_never_targets_the_installer() {
        assert_eq!(other_pids("101\n202\n303\n", 202), vec![101, 303]);
        assert!(other_pids("202\n", 202).is_empty());
        assert!(other_pids("", 202).is_empty());
    }

    #[test]
    fn windows_start_script_keeps_non_english_user_names() {
        let bytes = utf16_with_bom("Jürgen ış");
        assert_eq!(&bytes[..2], &[0xFF, 0xFE]);
        let units: Vec<u16> = bytes[2..].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        assert_eq!(String::from_utf16(&units).unwrap(), "Jürgen ış");
    }

    #[test]
    fn replacing_the_program_overwrites_the_old_one() {
        let dir = std::env::temp_dir().join(format!("vls-replace-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("new"), "new").unwrap();
        std::fs::write(dir.join("old"), "older").unwrap();
        replace_binary(&dir.join("new"), &dir.join("old")).unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("old")).unwrap(), "new");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn downloads_are_retried_then_reported() {
        let mut calls = 0;
        let ok = with_retries("x", || {
            calls += 1;
            let n = calls;
            async move { if n < 3 { bail!("offline") } else { Ok(n) } }
        })
        .await;
        assert_eq!(ok.unwrap(), 3);
        let mut calls = 0;
        let failed: Result<()> = with_retries("x", || {
            calls += 1;
            async { bail!("offline") }
        })
        .await;
        assert!(failed.is_err());
        assert_eq!(calls, 3);
    }

    #[test]
    fn preferred_languages_are_validated_and_capped_at_three() {
        assert_eq!(normalize_preferred_langs("EN, tr es").unwrap(), "en,tr,es");
        assert_eq!(normalize_preferred_langs("orig,turkish,tr").unwrap(), "tr");
        assert!(normalize_preferred_langs("en,tr,es,de").is_err(), "more than 3");
        assert_eq!(normalize_preferred_langs("no, Greek, uk").unwrap(), "no,el,uk");
        assert!(normalize_preferred_langs("en,xx").is_err(), "unknown code");
        assert!(normalize_preferred_langs(" , ").is_err(), "none");
    }

    /// The Mac and Windows setup windows carry their own copy of the language list.
    #[test]
    fn setup_windows_offer_every_language() {
        let mac = include_str!("../packaging/macos/build-dmg.sh");
        let windows = include_str!("../packaging/windows/vlc-live-subs.iss");
        let line = |script: &'static str, start: &str| {
            script.lines().find(|l| l.trim_start().starts_with(start)).expect("language list")
        };
        let mac_codes = line(mac, "set knownLangs to {");
        let windows_codes = line(windows, "KnownLangs = '");
        assert_eq!(mac_codes.matches('"').count(), 2 * LANGUAGES.len());
        assert_eq!(windows_codes.matches(',').count(), LANGUAGES.len() + 1);
        for lang in LANGUAGES {
            let shown = format!("{} {}", lang.code, display_name(lang.code));
            assert!(mac_codes.contains(&format!("\"{}\"", lang.code)), "Mac: {shown}");
            assert!(windows_codes.contains(&format!(",{},", lang.code)), "Windows: {shown}");
            assert!(mac.contains(&shown), "Mac text: {shown}");
            assert!(windows.contains(&shown), "Windows text: {shown}");
        }
    }

    #[test]
    fn extracts_only_the_named_ffmpeg_entry_from_a_zip() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("vls-zip-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let archive = dir.join("ffmpeg.zip");
        {
            let mut zw = zip::ZipWriter::new(std::fs::File::create(&archive).unwrap());
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("../escaped.txt", opts).unwrap();
            zw.write_all(b"should never be written").unwrap();
            zw.start_file("build/bin/ffmpeg.exe", opts).unwrap();
            zw.write_all(b"fake ffmpeg").unwrap();
            zw.finish().unwrap();
        }
        let target = dir.join("out").join("ffmpeg.exe");
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        extract_ffmpeg_from_zip(&archive, "build/bin/ffmpeg.exe", &target).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"fake ffmpeg");
        assert!(!dir.join("escaped.txt").exists() && !dir.parent().unwrap().join("escaped.txt").exists());
        assert!(extract_ffmpeg_from_zip(&archive, "missing", &target).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_platform_app_bin_and_vlc_lua_dirs() {
        let bin = app_bin_dir().expect("app_bin_dir");
        assert!(bin.ends_with("bin"));

        let exe = installed_exe_path().expect("installed_exe_path");
        assert!(
            exe.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .starts_with("vlc-live-subs")
        );

        let lua_dirs = vlc_lua_extension_dirs().expect("vlc_lua_extension_dirs");
        assert!(!lua_dirs.is_empty());
        assert!(lua_dirs[0].ends_with("extensions"));
    }

    #[test]
    fn embedded_vlc_lua_extension_has_required_entrypoints() {
        let lua = include_str!("../vlc/live_subs.lua");
        assert!(lua.contains("function descriptor()"));
        assert!(lua.contains("function activate()"));
        assert!(lua.contains("llm_model="));
        assert!(lua.contains("/health"));
    }

    #[test]
    fn find_existing_ffmpeg_resolves_to_absolute_path_when_present() {
        if let Some(resolved) = find_existing_ffmpeg("ffmpeg") {
            assert!(
                Path::new(&resolved).is_absolute(),
                "expected absolute path for daemon safety, got: {resolved}"
            );
        }
    }
}
