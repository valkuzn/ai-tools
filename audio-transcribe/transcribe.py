#!/usr/bin/env python3
# Copyright (c) 2026 Valentin K Kuznetsov (https://github.com/valkuzn)
# All rights reserved.
"""
transcribe.py — batch audio transcription with a resumable index and
crash-resistant interval-split recovery.

See DESIGN.md for the full design.  Summary:
  * Pluggable backend (openai-whisper | faster-whisper | whisper.cpp | custom).
    New backends can be registered with register_backend() without editing this
    file.  The tool also detects backends already installed on the system PATH,
    so no duplicate install is done.
  * Takes an INPUT_DIR (audio files) and OUTPUT_DIR (transcripts + index).
  * Mirrors INPUT_DIR's tree under OUTPUT_DIR, writing txt/srt/vtt/json/tsv.
  * Maintains OUTPUT_DIR/index.json (+ human index.md / index.csv).
  * Resumable: re-running only processes new / changed / failed files.
  * Reports overall + per-file progress on a timer.
  * On failure (nonzero exit, OOM/signal, stall, empty output) it retries by
    slicing into TIME WINDOWS passed as backend parameters (audio never cut),
    runs each window in its own process, adaptively halves failing windows, then
    merges the windows back into one transcript.

Orchestrator deps: Python 3.8+ stdlib only + ffmpeg/ffprobe on PATH.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import venv
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

# --------------------------------------------------------------------------- #
# Constants & small helpers
# --------------------------------------------------------------------------- #

DEFAULT_HOME = Path(
    os.environ.get(
        "AUDIO_TRANSCRIBE_HOME",
        str(Path.home() / ".cache" / "audio-transcribe"),
    )
)

DEFAULT_EXTS = [
    "mp3", "wav", "m4a", "flac", "ogg", "opus", "aac", "wma",
    "mp4", "mkv", "mov", "webm",
]
ALL_FORMATS = ["txt", "srt", "vtt", "json", "tsv"]
DEFAULT_FORMATS = ["txt", "srt", "json"]

WHISPERCPP_REPO = "https://github.com/ggerganov/whisper.cpp"

# `[hh:mm:ss.mmm --> hh:mm:ss.mmm]` lines emitted by whisper-family backends.
_TS_RE = re.compile(r"-->\s*((?:\d{1,2}:){1,2}\d{2}[.,]\d+)\s*\]")
# whisper.cpp `--print-progress`: `progress = 42%`
_PCT_RE = re.compile(r"progress\s*=\s*(\d+)\s*%")
# openai-whisper warning when no GPU is available; signals very slow CPU-only inference.
_CPU_WARN_RE = re.compile(r"FP16 is not supported on CPU", re.IGNORECASE)


def now_iso() -> str:
    """Return the current local time as an ISO-8601 string with seconds precision."""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def human_dur(seconds: Optional[float]) -> str:
    """Format a duration in seconds as hh:mm:ss or mm:ss; returns '??:??' if unknown."""
    if seconds is None:
        return "??:??"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def parse_ts(token: str) -> float:
    """Parse a timestamp string (hh:mm:ss.sss or mm:ss.sss) into total seconds."""
    token = token.replace(",", ".")
    parts = [float(p) for p in token.split(":")]
    if len(parts) == 3:
        h, m, s = parts
    elif len(parts) == 2:
        h, (m, s) = 0.0, parts
    else:
        return parts[0]
    return h * 3600 + m * 60 + s


def parse_progress_line(line: str, duration: Optional[float]) -> Optional[float]:
    """Return absolute audio-second position implied by a backend log line, or None."""
    m = _TS_RE.search(line)
    if m:
        return parse_ts(m.group(1))
    m = _PCT_RE.search(line)
    if m and duration:
        return duration * int(m.group(1)) / 100.0
    return None


def sha256_file(path: Path, limit_bytes: int = 0) -> str:
    """Return the SHA-256 hex digest of a file, optionally reading only the first limit_bytes."""
    h = hashlib.sha256()
    read = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
            read += len(chunk)
            if limit_bytes and read >= limit_bytes:
                break
    return h.hexdigest()


def log(msg: str, level: str = "info", cfg_level: str = "info") -> None:
    """Print msg if level is at or below the configured verbosity threshold."""
    order = {"quiet": 0, "info": 1, "debug": 2}
    if order.get(level, 1) <= order.get(cfg_level, 1):
        prefix = {"debug": "[debug] "}.get(level, "")
        print(f"{prefix}{msg}", flush=True)


def _makedirs(path: Path, description: str, cfg_level: str = "info") -> None:
    """Create path and all parents; log the action and raise a clear RuntimeError on failure."""
    if not path.exists():
        log(f"  creating {description}: {path}", cfg_level=cfg_level)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"Cannot create {description} directory {path}: {exc}") from exc


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

@dataclass
class Config:
    """All runtime settings for one invocation, parsed from CLI args and carried through the app.

    Fields mirror the CLI flags one-to-one; see build_parser() for the full
    descriptions shown to users.  public_dict() selects the subset that is
    persisted in index.json so subsequent runs can reproduce the same behavior.
    """

    # --- required positional ------------------------------------------------ #
    input_dir: Path                 # folder containing the source audio files
    output_dir: Path                # folder where transcripts and the index are written

    # --- engine / model ----------------------------------------------------- #
    backend: str = "openai-whisper" # registered backend key (see _BACKEND_REGISTRY)
    model: str = "base"             # whisper model size: tiny/base/small/medium/large-v3
    language: str = "auto"          # two-letter language code, or "auto" for detection
    formats: List[str] = field(default_factory=lambda: list(DEFAULT_FORMATS))  # output formats
    device: str = "auto"            # compute device: auto / cpu / cuda

    # --- file discovery ----------------------------------------------------- #
    recursive: bool = True          # descend into subdirectories of input_dir
    extensions: List[str] = field(default_factory=lambda: list(DEFAULT_EXTS))  # audio extensions
    retry_failed: bool = False      # re-attempt files marked failed or partial in the index
    reprocess_changed: bool = True  # re-transcribe files whose size/mtime changed

    # --- crash recovery ----------------------------------------------------- #
    interval: float = 600.0         # time-window size (seconds) for split recovery
    min_interval: float = 60.0      # smallest window before giving up adaptive halving
    timeout: float = 3600.0         # kill a process after this many seconds of no output
    max_attempts: int = 1           # whole-file attempts before falling back to windowed mode

    # --- progress and control ----------------------------------------------- #
    progress_interval: float = 5.0  # how often (seconds) to print a progress line
    jobs: int = 1                   # number of files to transcribe in parallel
    dry_run: bool = False           # list pending files without running the engine
    non_interactive: bool = False   # skip all prompts; required for scripts/CI
    auto_install_system: bool = False  # auto-install ffmpeg via system package manager
    log_level: str = "info"         # verbosity: quiet / info / debug

    # --- paths -------------------------------------------------------------- #
    home: Path = DEFAULT_HOME                # root dir for the managed venv and model files
    state_dir: Optional[Path] = None         # None → INPUT_DIR/transcription_state/

    @property
    def effective_state_dir(self) -> Path:
        """Resolve the actual state directory: explicit --state-dir or INPUT_DIR/transcription_state/."""
        return self.state_dir if self.state_dir is not None else self.input_dir / "transcription_state"

    def public_dict(self) -> dict:
        """Return the subset of config fields that are persisted in index.json."""
        return {
            "backend": self.backend,
            "model": self.model,
            "language": self.language,
            "formats": self.formats,
            "device": self.device,
            "interval": self.interval,
            "min_interval": self.min_interval,
            "timeout": self.timeout,
            "state_dir": str(self.effective_state_dir),
        }


# --------------------------------------------------------------------------- #
# Environment: managed venv + ffmpeg detection
# --------------------------------------------------------------------------- #

class Environment:
    """Manages the execution environment: a dedicated Python virtualenv and system tool detection.

    Backend packages are installed into an isolated virtualenv under `cfg.home`
    so they never touch the system or user Python installation.  ffmpeg and its
    companion tools are required by all backends and detected on the system PATH;
    the class can optionally install them via the detected package manager.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.home = cfg.home                # root dir for venv and model files
        self.venv_dir = self.home / "venv"  # path of the managed virtualenv

    @property
    def venv_python(self) -> Path:
        """Path to the Python interpreter inside the managed virtualenv."""
        return self.venv_dir / "bin" / "python"

    @property
    def venv_bin(self) -> Path:
        """Path to the bin/ directory of the managed virtualenv."""
        return self.venv_dir / "bin"

    def ensure_venv(self) -> None:
        """Create the managed virtualenv if it doesn't exist yet, then upgrade pip."""
        if self.venv_python.exists():
            return
        self.home.mkdir(parents=True, exist_ok=True)
        log(f"Creating managed virtualenv at {self.venv_dir} ...", cfg_level=self.cfg.log_level)
        venv.EnvBuilder(with_pip=True, clear=False).create(self.venv_dir)
        self._run([str(self.venv_python), "-m", "pip", "install", "--upgrade", "pip", "wheel"])

    def pip_install(self, *pkgs: str) -> None:
        """Install or upgrade one or more pip packages into the managed virtualenv."""
        self.ensure_venv()
        log(f"Installing into venv: {' '.join(pkgs)} ...", cfg_level=self.cfg.log_level)
        self._run([str(self.venv_python), "-m", "pip", "install", "--upgrade", *pkgs])

    def _run(self, cmd: List[str]) -> None:
        """Run a command and raise RuntimeError if it exits with a non-zero code."""
        log(f"$ {' '.join(cmd)}", cfg_level=self.cfg.log_level)
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")

    def find_ffmpeg(self) -> Tuple[Optional[str], Optional[str]]:
        """Return (ffmpeg_path, ffprobe_path) from PATH, or None for each that's missing."""
        return shutil.which("ffmpeg"), shutil.which("ffprobe")

    def ensure_ffmpeg(self) -> None:
        """Verify ffmpeg and ffprobe are on PATH; optionally install them, or raise."""
        ffmpeg, ffprobe = self.find_ffmpeg()
        if ffmpeg and ffprobe:
            return
        hint = self._system_install_hint("ffmpeg")
        if self.cfg.auto_install_system and hint:
            log(f"ffmpeg/ffprobe missing — installing via: {' '.join(hint)}", cfg_level=self.cfg.log_level)
            self._run(hint)
            return
        raise RuntimeError(
            "ffmpeg/ffprobe not found on PATH.\n"
            f"  Install with: {' '.join(hint) if hint else 'your package manager'}\n"
            "  Or re-run with --auto-install-system."
        )

    def _system_install_hint(self, pkg: str) -> Optional[List[str]]:
        """Return the argv to install pkg via the detected system package manager, or None."""
        if shutil.which("brew"):
            return ["brew", "install", pkg]
        if shutil.which("apt-get"):
            return ["sudo", "apt-get", "install", "-y", pkg]
        if shutil.which("dnf"):
            return ["sudo", "dnf", "install", "-y", pkg]
        if shutil.which("pacman"):
            return ["sudo", "pacman", "-S", "--noconfirm", pkg]
        return None


# --------------------------------------------------------------------------- #
# Process runner with stall watchdog
# --------------------------------------------------------------------------- #

@dataclass
class RunResult:
    """Outcome of a single backend subprocess invocation."""

    returncode: int   # exit code from the process (0 = success; 137 = OOM kill, etc.)
    timed_out: bool   # True if the stall watchdog killed the process

    @property
    def ok(self) -> bool:
        """True when the process exited with code 0 and was not killed by the stall watchdog."""
        return self.returncode == 0 and not self.timed_out


def run_process(
    cmd: List[str],
    log_path: Path,
    duration: Optional[float],
    on_progress: Optional[Callable[[float], None]],
    timeout: float,
    stop_event: threading.Event,
) -> RunResult:
    """Run a backend command, stream output to a log, parse progress lines.

    Kills the process if no output appears within `timeout` seconds (stall
    detection) or if `stop_event` is set (Ctrl-C)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    last_activity = [time.time()]
    timed_out = [False]

    print(f"$ {' '.join(cmd)}", flush=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as logf:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
        )

        cpu_warned = [False]

        def reader():
            assert proc.stdout is not None
            for line in proc.stdout:
                logf.write(line)
                logf.flush()
                last_activity[0] = time.time()
                if not cpu_warned[0] and _CPU_WARN_RE.search(line):
                    cpu_warned[0] = True
                    print(
                        "WARNING: backend is running in CPU-only mode (no GPU / FP16 support). "
                        "Inference will be very slow — consider using --model base or increasing "
                        "--stall-timeout (current: {:.0f} s).".format(timeout),
                        flush=True,
                    )
                pos = parse_progress_line(line, duration)
                if pos is not None and on_progress:
                    on_progress(pos)

        t = threading.Thread(target=reader, daemon=True)
        t.start()

        while True:
            if proc.poll() is not None:
                break
            if stop_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
            if timeout and (time.time() - last_activity[0]) > timeout:
                timed_out[0] = True
                proc.kill()
                break
            time.sleep(0.5)

        proc.wait()
        t.join(timeout=2)

    return RunResult(returncode=proc.returncode, timed_out=timed_out[0])


# --------------------------------------------------------------------------- #
# Backend plugin system
# --------------------------------------------------------------------------- #
#
# Three concrete backends ship in the box.  Additional backends can be
# registered at runtime (before App.run() is called) with register_backend().
#
# Minimal example:
#
#   class MyBackend(Backend):
#       key = "mybrand"
#       cli_name = "mybrand-stt"
#       pip_packages = ["mybrand-stt"]
#
#       def build_cmd(self, input_path, tmp_out, stem, cfg, window):
#           cmd = [str(self.cli_path()), str(input_path), "--out", str(tmp_out)]
#           if window:
#               cmd += ["--start", str(window[0]), "--end", str(window[1])]
#           return cmd
#
#   register_backend(MyBackend)
#
# --------------------------------------------------------------------------- #

_BACKEND_REGISTRY: Dict[str, type] = {}


def register_backend(cls: type) -> type:
    """Register a Backend subclass so --backend <cls.key> will use it."""
    _BACKEND_REGISTRY[cls.key] = cls
    return cls


def ext_for(fmt: str) -> str:
    """Return the file extension (with leading dot) for a transcript format name."""
    return "." + fmt


class Backend:
    """Abstract base for transcription backends.

    Subclass and implement build_cmd() at minimum.  Override the rest to
    customize install behavior, input preparation, and output discovery.
    """
    key: str = "base"          # unique slug used in --backend / index.json
    pip_packages: List[str] = []   # packages to pip-install into the managed venv
    cli_name: str = ""             # executable name searched on PATH and in the managed venv

    def __init__(self, env: Environment):
        self.env = env

    # --- availability --------------------------------------------------- #

    def cli_path(self) -> Optional[Path]:
        """Return the path to the backend CLI, or None if not found.

        Checks the system PATH first (so system/pipx/brew installs are
        honoured without a redundant pip install), then falls back to the
        managed venv.
        """
        # 1. System PATH (pipx, brew, apt, manual install, …)
        system = shutil.which(self.cli_name)
        if system:
            return Path(system)
        # 2. Managed venv
        p = self.env.venv_bin / self.cli_name
        return p if p.exists() else None

    def is_installed(self) -> bool:
        """Return True if the backend CLI can be located (PATH or managed venv)."""
        return self.cli_path() is not None

    def install(self) -> None:
        """Install this backend into the managed venv."""
        if not self.pip_packages:
            raise RuntimeError(
                f"Backend '{self.key}' provides no pip_packages; "
                "override install() to handle setup."
            )
        self.env.pip_install(*self.pip_packages)

    # --- per-file work -------------------------------------------------- #

    def prepare_input(self, src: Path, tmp_dir: Path) -> Path:
        """Pre-process the source file if needed (e.g. format conversion).
        Default: return src unchanged."""
        return src

    def build_cmd(
        self,
        input_path: Path,
        tmp_out: Path,
        stem: str,
        cfg: Config,
        window: Optional[Tuple[float, float]],
    ) -> List[str]:
        """Return the argv list to run for one transcription pass.

        window: (start_s, end_s) for interval-split recovery, or None for a
                whole-file pass.  Must write output files under tmp_out.
        """
        raise NotImplementedError

    def produced_path(self, tmp_out: Path, stem: str, fmt: str) -> Path:
        """Where build_cmd writes the output for a given format."""
        return tmp_out / f"{stem}{ext_for(fmt)}"


# --------------------------------------------------------------------------- #
# Built-in backends
# --------------------------------------------------------------------------- #

class _PipWhisperBackend(Backend):
    """Shared behavior for openai-whisper and whisper-ctranslate2 (drop-in CLI)."""

    def build_cmd(self, input_path, tmp_out, stem, cfg, window):
        """Build the whisper/whisper-ctranslate2 CLI command, adding --clip_timestamps for windowed passes."""
        cmd = [
            str(self.cli_path()),
            str(input_path),
            "--model", cfg.model,
            "--output_dir", str(tmp_out),
            "--output_format", "all",
            "--verbose", "True",
        ]
        if cfg.language and cfg.language != "auto":
            cmd += ["--language", cfg.language]
        if cfg.device and cfg.device != "auto":
            cmd += ["--device", cfg.device]
        if window is not None:
            cmd += ["--clip_timestamps", f"{window[0]:.3f},{window[1]:.3f}"]
        return cmd


@register_backend
class OpenAIWhisperBackend(_PipWhisperBackend):
    """The original OpenAI Whisper Python package (heaviest; ~2 GB with PyTorch)."""

    key = "openai-whisper"           # --backend openai-whisper
    pip_packages = ["openai-whisper"] # installed into the managed venv if not on PATH
    cli_name = "whisper"             # binary name; detected on PATH first (e.g. pipx install)


@register_backend
class FasterWhisperBackend(_PipWhisperBackend):
    """CTranslate2-based re-implementation: ~4× faster and uses ~½ the RAM of openai-whisper."""

    key = "faster-whisper"                                   # --backend faster-whisper
    pip_packages = ["faster-whisper", "whisper-ctranslate2"] # second package provides the CLI binary
    cli_name = "whisper-ctranslate2"                         # binary name; detected on PATH first


@register_backend
class WhisperCppBackend(Backend):
    """Native C++ port of Whisper; best on macOS (Metal) and for minimal-dependency setups."""

    key = "whisper-cpp"    # --backend whisper-cpp
    cli_name = "whisper-cli"  # built binary; searched in the managed home build tree

    @property
    def repo_dir(self) -> Path:
        """Local clone of the whisper.cpp repository."""
        return self.env.home / "whisper.cpp"

    def model_bin(self, model: str) -> Path:
        """Path to the ggml model weights file for the given model name."""
        return self.repo_dir / "models" / f"ggml-{model}.bin"

    def _binary_candidates(self) -> List[Path]:
        """Ordered list of paths where the whisper.cpp binary may have been built."""
        return [
            self.repo_dir / "build" / "bin" / "whisper-cli",
            self.repo_dir / "build" / "bin" / "main",
            self.repo_dir / "main",
            self.repo_dir / "whisper-cli",
        ]

    def cli_path(self) -> Optional[Path]:
        # For cpp we don't fall back to PATH since the binary name is ambiguous.
        for c in self._binary_candidates():
            if c.exists():
                return c
        return None

    def is_installed(self) -> bool:
        """Return True only when both the binary and the requested model weights exist."""
        return self.cli_path() is not None and self.model_bin(self.env.cfg.model).exists()

    def install(self) -> None:
        """Clone whisper.cpp, build the binary with cmake/make, and download the model weights."""
        if not shutil.which("git"):
            raise RuntimeError("git is required to build whisper.cpp")
        self.env.home.mkdir(parents=True, exist_ok=True)
        if not self.repo_dir.exists():
            self.env._run(["git", "clone", "--depth", "1", WHISPERCPP_REPO, str(self.repo_dir)])
        if self.cli_path() is None:
            if shutil.which("cmake"):
                self.env._run(["cmake", "-S", str(self.repo_dir), "-B", str(self.repo_dir / "build")])
                self.env._run(["cmake", "--build", str(self.repo_dir / "build"),
                                "--config", "Release", "-j"])
            elif shutil.which("make"):
                cmd_make = ["make", "-j"]
                log(f"$ {' '.join(cmd_make)}  (cwd: {self.repo_dir})", cfg_level=self.env.cfg.log_level)
                subprocess.run(cmd_make, cwd=self.repo_dir, check=True)
            else:
                raise RuntimeError("Need cmake or make to build whisper.cpp")
        model = self.env.cfg.model
        if not self.model_bin(model).exists():
            script = self.repo_dir / "models" / "download-ggml-model.sh"
            cmd_dl = ["bash", str(script), model]
            log(f"$ {' '.join(cmd_dl)}  (cwd: {self.repo_dir})", cfg_level=self.env.cfg.log_level)
            subprocess.run(cmd_dl, cwd=self.repo_dir, check=True)
        if self.cli_path() is None:
            raise RuntimeError("whisper.cpp build did not produce a usable binary")

    def prepare_input(self, src: Path, tmp_dir: Path) -> Path:
        """whisper.cpp requires 16 kHz mono WAV; convert once."""
        wav = tmp_dir / (src.stem + ".16k.wav")
        if not wav.exists():
            cmd = ["ffmpeg", "-y", "-i", str(src), "-ar", "16000", "-ac", "1", str(wav)]
            log(f"$ {' '.join(cmd)}", cfg_level=self.env.cfg.log_level)
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return wav

    def build_cmd(self, input_path, tmp_out, stem, cfg, window):
        """Build the whisper.cpp CLI command, using -ot/-d for windowed passes (milliseconds)."""
        cmd = [
            str(self.cli_path()),
            "-m", str(self.model_bin(cfg.model)),
            "-f", str(input_path),
            "-of", str(tmp_out / stem),
            "-otxt", "-osrt", "-ovtt", "-oj",
            "-pp",
            "-l", (cfg.language if cfg.language and cfg.language != "auto" else "auto"),
        ]
        if window is not None:
            start_ms = int(window[0] * 1000)
            dur_ms = int((window[1] - window[0]) * 1000)
            cmd += ["-ot", str(start_ms), "-d", str(dur_ms)]
        return cmd


def make_backend(key: str, env: Environment) -> Backend:
    """Instantiate a registered backend by key; raises RuntimeError if the key is unknown."""
    if key not in _BACKEND_REGISTRY:
        raise RuntimeError(
            f"Unknown backend '{key}'. Available: {', '.join(_BACKEND_REGISTRY)}. "
            "Register custom backends with register_backend()."
        )
    return _BACKEND_REGISTRY[key](env)


# --------------------------------------------------------------------------- #
# Transcript merge (interval-split recovery)
# --------------------------------------------------------------------------- #

def _read(p: Path) -> str:
    """Read a file as UTF-8 text, replacing undecodable bytes rather than raising."""
    return p.read_text(encoding="utf-8", errors="replace")


def _split_blocks(text: str) -> List[str]:
    """Split text into non-empty paragraph blocks separated by blank lines."""
    return [b for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]


def merge_txt(paths: List[Path]) -> str:
    """Concatenate plain-text transcript files from multiple windows into one."""
    return "\n".join(_read(p).strip() for p in paths if p.exists()).strip() + "\n"


def merge_srt(paths: List[Path]) -> str:
    """Merge SRT subtitle files from multiple windows, stripping per-file cue numbers and renumbering."""
    cues = []
    for p in paths:
        if not p.exists():
            continue
        for block in _split_blocks(_read(p)):
            lines = block.splitlines()
            if lines and lines[0].strip().isdigit():
                lines = lines[1:]
            if not lines:
                continue
            cues.append((lines[0], "\n".join(lines[1:])))
    return "\n".join(f"{i}\n{ts}\n{body}\n" for i, (ts, body) in enumerate(cues, 1))


def merge_vtt(paths: List[Path]) -> str:
    """Merge WebVTT files from multiple windows into one file with a single WEBVTT header."""
    cues = []
    for p in paths:
        if not p.exists():
            continue
        for block in _split_blocks(_read(p)):
            if "-->" in block:
                cues.append(block.strip())
    return "WEBVTT\n\n" + "\n\n".join(cues) + "\n"


def merge_tsv(paths: List[Path]) -> str:
    """Merge TSV transcript files, keeping one header row and concatenating data rows."""
    rows = ["start\tend\ttext"]
    for p in paths:
        if not p.exists():
            continue
        for i, line in enumerate(_read(p).splitlines()):
            if i == 0 and line.lower().startswith("start"):
                continue
            if line.strip():
                rows.append(line)
    return "\n".join(rows) + "\n"


def merge_json(paths: List[Path]) -> str:
    """Merge Whisper JSON outputs, concatenating segment arrays and joining text fields."""
    segments: List[dict] = []
    texts: List[str] = []
    language = None
    for p in paths:
        if not p.exists():
            continue
        try:
            d = json.loads(_read(p))
        except json.JSONDecodeError:
            continue
        language = language or d.get("language")
        segments.extend(d.get("segments", []) or [])
        if d.get("text"):
            texts.append(d["text"].strip())
    return json.dumps(
        {"text": " ".join(texts).strip(), "segments": segments, "language": language},
        ensure_ascii=False, indent=2,
    )


MERGERS: Dict[str, Callable[[List[Path]], str]] = {
    "txt": merge_txt, "srt": merge_srt, "vtt": merge_vtt,
    "tsv": merge_tsv, "json": merge_json,
}


# --------------------------------------------------------------------------- #
# Index store
# --------------------------------------------------------------------------- #

class IndexStore:
    """Persistent per-output-directory index tracking the status of every source file.

    Handles atomic reads and writes of `index.json` (temp-file + rename), an
    exclusive `flock` on `.lock` to prevent concurrent runs, and the human-readable
    `index.md` / `index.csv` summaries.  All public mutation methods are
    thread-safe via an internal lock.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.out_dir = cfg.output_dir                      # OUTPUT_DIR: where .txt files go
        self.state_dir = cfg.effective_state_dir           # root of all internal state
        self.index_dir = self.state_dir / "index"          # index.json, index.md, index.csv
        self.json_path = self.index_dir / "index.json"     # machine-readable source of truth
        self.lock_path = self.state_dir / ".lock"          # flock sentinel file
        self._lock_fh = None                               # open file handle while lock is held
        self._save_lock = threading.Lock()                 # guards concurrent in-process writes
        self.data: dict = {}                               # in-memory copy of index.json

    # --- lock ----------------------------------------------------------- #

    def acquire_lock(self) -> None:
        """Acquire an exclusive flock on STATE_DIR/.lock to prevent concurrent runs."""
        import fcntl
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._lock_fh = open(self.lock_path, "w")
        try:
            fcntl.flock(self._lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError(
                f"Another instance holds the lock on {self.state_dir}. "
                "Wait for it to finish or remove .lock if stale."
            )
        self._lock_fh.write(f"{os.getpid()} {now_iso()}\n")
        self._lock_fh.flush()

    def release_lock(self) -> None:
        """Release the flock and close the lock file handle."""
        if self._lock_fh:
            try:
                self._lock_fh.close()
            finally:
                self._lock_fh = None

    # --- load / save ---------------------------------------------------- #

    def load(self) -> None:
        """Load index.json from disk, or initialise an empty index if the file doesn't exist yet."""
        if self.json_path.exists():
            self.data = json.loads(_read(self.json_path))
        else:
            self.data = {
                "version": 1,
                "created_at": now_iso(),
                "updated_at": now_iso(),
                "config": self.cfg.public_dict(),
                "overall": {},
                "files": {},
            }
        self.data["config"] = self.cfg.public_dict()

    def save(self) -> None:
        """Atomically write index.json via a temp file, then regenerate index.md and index.csv."""
        with self._save_lock:
            self.data["updated_at"] = now_iso()
            self._recompute_overall()
            self.index_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.json_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.json_path)
            self._write_human()

    def _recompute_overall(self) -> None:
        """Recalculate the overall summary block (counts per status, total audio seconds done)."""
        files = self.data["files"]
        counts: Dict[str, int] = {
            "total": len(files), "done": 0, "partial": 0,
            "failed": 0, "pending": 0, "in_progress": 0,
        }
        audio_done = 0.0
        for e in files.values():
            st = e.get("status", "pending")
            counts[st] = counts.get(st, 0) + 1
            if st in ("done", "partial"):
                audio_done += (e.get("source", {}).get("duration_s") or 0)
        ov = self.data.setdefault("overall", {})
        ov.update(counts)
        ov["audio_seconds_done"] = round(audio_done, 1)
        ov["last_run"] = now_iso()

    def _write_human(self) -> None:
        """Write the human-readable index.md Markdown table and index.csv spreadsheet."""
        ov = self.data.get("overall", {})
        md = [
            "# Transcription index",
            "",
            f"_Updated: {self.data.get('updated_at')}_",
            "",
            f"- Backend: `{self.data['config'].get('backend')}`  "
            f"Model: `{self.data['config'].get('model')}`",
            f"- Total: **{ov.get('total', 0)}**  "
            f"Done: **{ov.get('done', 0)}**  Partial: {ov.get('partial', 0)}  "
            f"Failed: {ov.get('failed', 0)}  Pending: {ov.get('pending', 0)}",
            f"- Audio transcribed: {human_dur(ov.get('audio_seconds_done'))}",
            "",
            "| Source | Status | Outputs | Duration | Finished |",
            "| --- | --- | --- | --- | --- |",
        ]
        for rel, e in sorted(self.data["files"].items()):
            md.append(
                f"| {rel} | {e.get('status')} | {len(e.get('outputs', []))} | "
                f"{human_dur(e.get('source', {}).get('duration_s'))} | "
                f"{e.get('ended_at') or ''} |"
            )
        (self.index_dir / "index.md").write_text("\n".join(md) + "\n", encoding="utf-8")

        with (self.index_dir / "index.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["source", "status", "backend", "model", "duration_s",
                        "outputs", "started_at", "ended_at", "attempts"])
            for rel, e in sorted(self.data["files"].items()):
                w.writerow([
                    rel, e.get("status"), e.get("backend"), e.get("model"),
                    e.get("source", {}).get("duration_s"),
                    ";".join(Path(p).name for p in e.get("outputs", [])),
                    e.get("started_at"), e.get("ended_at"),
                    len(e.get("attempts", [])),
                ])

    # --- entries -------------------------------------------------------- #

    def entry(self, rel: str) -> dict:
        """Return the index entry for a relative path, creating a pending stub if absent."""
        return self.data["files"].setdefault(rel, {"status": "pending", "attempts": []})

    def needs_processing(self, rel: str, src_meta: dict) -> bool:
        """Return True if the file should be transcribed: new, changed, failed/partial with retry, or missing outputs."""
        e = self.data["files"].get(rel)
        if e is None:
            return True
        status = e.get("status")
        if status in ("pending", "in_progress"):
            return True
        if status == "failed":
            return self.cfg.retry_failed
        if status == "partial":
            return self.cfg.retry_failed
        # status == done
        rec = e.get("source", {})
        if self.cfg.reprocess_changed and (
            rec.get("bytes") != src_meta["bytes"]
            or int(rec.get("mtime", -1)) != src_meta["mtime"]
        ):
            return True
        for out_path in e.get("outputs", []):
            p = Path(out_path)
            if not p.is_absolute():
                p = self.out_dir / p  # legacy index: paths were relative to output_dir
            if not p.exists():
                return True
        return False


# --------------------------------------------------------------------------- #
# Progress reporter
# --------------------------------------------------------------------------- #

class Reporter(threading.Thread):
    """Daemon thread that prints a progress line every `cfg.progress_interval` seconds.

    Tracks which files are actively transcribing, their current audio-second
    position (parsed from backend stderr), and overall done/total counts.
    Call `file_started` / `file_progress` / `file_done` from the worker threads;
    the reporter reads them under a lock and formats a compact status line.
    """

    def __init__(self, cfg: Config):
        super().__init__(daemon=True)
        self.cfg = cfg
        self._lock = threading.Lock()                            # guards _active, completed
        self._active: Dict[str, Tuple[float, Optional[float]]] = {}  # rel → (pos_s, dur_s)
        self.total = 0                   # total files to process (set before starting)
        self.completed = 0               # files finished so far
        self.start_time = time.time()    # wall-clock start, used for elapsed + ETA
        self._stop = threading.Event()   # set by stop() to end the reporter loop

    def set_total(self, n: int) -> None:
        """Set the total number of files to be processed, used for overall percentage."""
        self.total = n

    def file_started(self, rel: str, duration: Optional[float]) -> None:
        """Register that a file has started transcribing, recording its total duration."""
        with self._lock:
            self._active[rel] = (0.0, duration)

    def file_progress(self, rel: str, pos: float) -> None:
        """Update the current audio-second position for an in-progress file."""
        with self._lock:
            dur = self._active.get(rel, (0.0, None))[1]
            self._active[rel] = (pos, dur)

    def file_done(self, rel: str) -> None:
        """Mark a file as finished, removing it from the active set and incrementing the counter."""
        with self._lock:
            self._active.pop(rel, None)
            self.completed += 1

    def stop(self) -> None:
        """Signal the reporter thread to exit after its current sleep interval."""
        self._stop.set()

    def run(self) -> None:
        """Thread entry point: print a progress line every progress_interval seconds."""
        while not self._stop.wait(self.cfg.progress_interval):
            self._print()

    def _print(self) -> None:
        """Print a one-line status: files done/total, active file progress, elapsed, and ETA."""
        with self._lock:
            active = dict(self._active)
            completed, total = self.completed, self.total
        elapsed = time.time() - self.start_time
        pct = (completed / total * 100) if total else 0
        eta = (elapsed / completed * (total - completed)) if completed else None
        parts = [
            f"[{datetime.now().strftime('%H:%M:%S')}]",
            f"files {completed}/{total} ({pct:.0f}%)",
        ]
        for rel, (pos, dur) in list(active.items())[:3]:
            name = Path(rel).name
            frac = f"{pos/dur*100:.0f}%" if dur else "?"
            parts.append(f"| now: {name} {human_dur(pos)}/{human_dur(dur)} ({frac})")
        parts.append(f"| elapsed {human_dur(elapsed)}")
        parts.append(f"| ETA ~{human_dur(eta)}")
        print(" ".join(parts), flush=True)


# --------------------------------------------------------------------------- #
# Runner: whole-file attempt → failure detection → interval split → merge
# --------------------------------------------------------------------------- #

class Runner:
    """Orchestrates transcription of a single file: whole-file attempt → failure
    detection → time-window split → per-window subprocess → per-format merge.

    One Runner instance is shared across all worker threads; all public state is
    either read-only after construction or guarded by IndexStore's internal lock.
    """

    def __init__(self, cfg: Config, backend: Backend, store: IndexStore,
                 reporter: Reporter, stop_event: threading.Event):
        self.cfg = cfg
        self.backend = backend
        self.store = store
        self.reporter = reporter
        self.stop_event = stop_event       # set by SIGINT/SIGTERM to abort cleanly
        self.ffprobe = shutil.which("ffprobe")  # None if not on PATH; disables duration probing

    def probe_duration(self, path: Path) -> Optional[float]:
        """Use ffprobe to get the audio duration in seconds; returns None if ffprobe is unavailable."""
        if not self.ffprobe:
            return None
        try:
            cmd = [self.ffprobe, "-v", "error", "-show_entries", "format=duration",
                   "-of", "default=nokey=1:noprint_wrappers=1", str(path)]
            log(f"$ {' '.join(cmd)}", level="debug", cfg_level=self.cfg.log_level)
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            return float(out.stdout.strip())
        except (ValueError, subprocess.SubprocessError):
            return None

    def _final_paths(self, src: Path, stem: str) -> Dict[str, Path]:
        """Return the destination path for each output format, mirroring the input directory tree.

        .txt files go to OUTPUT_DIR; all other formats (srt, vtt, json, tsv) go to
        STATE_DIR/auxiliaries/ so the output directory contains only plain-text transcripts.
        """
        rel_parent = src.relative_to(self.cfg.input_dir).parent
        txt_base = self.cfg.output_dir / rel_parent
        aux_base = self.cfg.effective_state_dir / "auxiliaries" / rel_parent
        return {
            fmt: (txt_base if fmt == "txt" else aux_base) / f"{stem}{ext_for(fmt)}"
            for fmt in self.cfg.formats
        }

    def _run_one(self, src_for_backend: Path, stem: str, tmp_out: Path,
                 duration: Optional[float], rel: str,
                 window: Optional[Tuple[float, float]], log_path: Path) -> RunResult:
        """Run the backend for one pass (whole-file or a single window) and return the result.

        Treats exit-0 with no output files produced as a failure (returncode 99).
        """
        tmp_out.mkdir(parents=True, exist_ok=True)
        cmd = self.backend.build_cmd(src_for_backend, tmp_out, stem, self.cfg, window)

        def on_prog(pos: float) -> None:
            self.reporter.file_progress(rel, pos)

        res = run_process(cmd, log_path, duration, on_prog, self.cfg.timeout, self.stop_event)
        if res.ok:
            produced = any(
                self.backend.produced_path(tmp_out, stem, f).exists()
                for f in self.cfg.formats
            )
            if not produced:
                return RunResult(returncode=99, timed_out=False)
        return res

    def transcribe(self, src: Path, rel: str, src_meta: dict) -> None:
        """Transcribe one audio file: try whole-file passes first, then fall back to interval-split recovery."""
        stem = src.stem
        entry = self.store.entry(rel)
        entry.update({
            "source": src_meta, "status": "in_progress",
            "backend": self.backend.key, "model": self.cfg.model,
            "started_at": now_iso(), "attempts": entry.get("attempts", []),
        })
        self.store.save()

        duration = self.probe_duration(src)
        src_meta["duration_s"] = round(duration, 2) if duration else None
        self.reporter.file_started(rel, duration)
        t0 = time.time()

        with tempfile.TemporaryDirectory(prefix="at_", dir=self.cfg.output_dir) as td:
            tmp = Path(td)
            try:
                backend_src = self.backend.prepare_input(src, tmp)
            except subprocess.SubprocessError as exc:
                self._fail(entry, rel, f"input prepare failed: {exc}", t0)
                return

            # ---- whole-file attempts ---- #
            for n in range(1, self.cfg.max_attempts + 1):
                if self.stop_event.is_set():
                    self._reset_pending(entry, rel)
                    return
                whole_out = tmp / f"whole_{n}"
                logp = self.cfg.effective_state_dir / "logs" / f"{stem}.whole{n}.log"
                res = self._run_one(backend_src, stem, whole_out, duration, rel, None, logp)
                entry["attempts"].append({
                    "n": n, "mode": "whole", "exit": res.returncode,
                    "timed_out": res.timed_out, "ok": res.ok, "at": now_iso(),
                })
                self.store.save()
                if res.ok:
                    self._finalize(entry, rel, whole_out, stem, t0, partial=False)
                    return

            # ---- interval-split recovery ---- #
            if not duration:
                self._fail(entry, rel, "cannot split: unknown duration (ffprobe?)", t0)
                return
            self._split_recover(entry, rel, backend_src, stem, tmp, duration, t0)

    def _split_recover(self, entry, rel, backend_src, stem, tmp, duration, t0) -> None:
        """Slice the file into time windows, run each in isolation, adaptively halve failures, then merge."""
        log(f"  whole-file failed; recovering via {self.cfg.interval:.0f}s windows",
            cfg_level=self.cfg.log_level)
        windows: Deque[Tuple[float, float]] = deque()
        t = 0.0
        while t < duration:
            windows.append((t, min(t + self.cfg.interval, duration)))
            t += self.cfg.interval

        completed: List[Tuple[Tuple[float, float], Path, bool]] = []
        wi = 0
        while windows:
            if self.stop_event.is_set():
                self._reset_pending(entry, rel)
                return
            w = windows.popleft()
            wi += 1
            wout = tmp / f"win_{wi}"
            logp = self.cfg.effective_state_dir / "logs" / f"{stem}.win{wi}.log"
            res = self._run_one(backend_src, stem, wout, duration, rel, w, logp)
            if res.ok:
                completed.append((w, wout, True))
            elif (w[1] - w[0]) / 2 >= self.cfg.min_interval:
                mid = (w[0] + w[1]) / 2
                windows.appendleft((mid, w[1]))
                windows.appendleft((w[0], mid))
            else:
                completed.append((w, wout, False))
            entry["attempts"].append({
                "n": len(entry["attempts"]) + 1, "mode": "split",
                "window": [round(w[0], 1), round(w[1], 1)],
                "ok": res.ok, "exit": res.returncode, "at": now_iso(),
            })
            self.store.save()

        good = sorted([c for c in completed if c[2]], key=lambda c: c[0][0])
        all_ok = all(c[2] for c in completed) and bool(completed)
        if not good:
            self._fail(entry, rel, "all windows failed", t0)
            return
        self._merge_finalize(entry, rel, good, stem, t0, partial=not all_ok)

    # --- finalize helpers ---------------------------------------------- #

    def _finalize(self, entry, rel, src_out: Path, stem, t0, partial: bool) -> None:
        """Atomically move successful whole-file outputs to their final destination paths."""
        finals = self._final_paths(self.cfg.input_dir / rel, stem)
        outputs = []
        for fmt, dest in finals.items():
            src = self.backend.produced_path(src_out, stem, fmt)
            if src.exists():
                _makedirs(dest.parent, f"output ({fmt})", self.cfg.log_level)
                os.replace(src, dest)
                outputs.append(str(dest))
        self._succeed(entry, rel, outputs, t0, partial)

    def _merge_finalize(self, entry, rel, good, stem, t0, partial: bool) -> None:
        """Merge per-window output files into final transcripts using the format-specific mergers."""
        finals = self._final_paths(self.cfg.input_dir / rel, stem)
        outputs = []
        for fmt, dest in finals.items():
            parts = [self.backend.produced_path(out, stem, fmt) for (_, out, _) in good]
            merged = MERGERS[fmt]([p for p in parts if p.exists()])
            _makedirs(dest.parent, f"output ({fmt})", self.cfg.log_level)
            dest.write_text(merged, encoding="utf-8")
            outputs.append(str(dest))
        self._succeed(entry, rel, outputs, t0, partial)

    def _succeed(self, entry, rel, outputs, t0, partial: bool) -> None:
        """Record a successful (or partial) transcription in the index and notify the reporter."""
        entry.update({
            "status": "partial" if partial else "done",
            "outputs": outputs, "ended_at": now_iso(),
            "duration_s": round(time.time() - t0, 1),
        })
        self.store.save()
        self.reporter.file_done(rel)
        label = "PARTIAL" if partial else "done"
        log(f"  {label}: {rel} -> {len(outputs)} file(s)", cfg_level=self.cfg.log_level)

    def _fail(self, entry, rel, msg, t0) -> None:
        """Record a failed transcription with an error message and update the index."""
        entry.update({
            "status": "failed", "error": msg, "ended_at": now_iso(),
            "duration_s": round(time.time() - t0, 1),
        })
        self.store.save()
        self.reporter.file_done(rel)
        log(f"  FAILED: {rel} ({msg})", cfg_level=self.cfg.log_level)

    def _reset_pending(self, entry, rel) -> None:
        """Reset a file to pending after a user interrupt so the next run picks it up automatically."""
        entry["status"] = "pending"
        self.store.save()
        self.reporter.file_done(rel)
        log(f"  interrupted (will retry on next run): {rel}", cfg_level=self.cfg.log_level)


# --------------------------------------------------------------------------- #
# Discovery + App
# --------------------------------------------------------------------------- #

def discover_files(cfg: Config) -> List[Path]:
    """Walk the input directory and return all audio files matching the configured extensions."""
    exts = {("." + e.lower().lstrip(".")) for e in cfg.extensions}
    it = cfg.input_dir.rglob("*") if cfg.recursive else cfg.input_dir.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in exts)


def src_meta_for(path: Path) -> dict:
    """Return a dict of size and mtime for a source file, used to detect changes between runs."""
    st = path.stat()
    return {"relpath": None, "bytes": st.st_size, "mtime": int(st.st_mtime)}


def interactive_backend(default: str) -> str:
    """Prompt the user to choose a backend from the registry; returns the default on empty input."""
    keys = list(_BACKEND_REGISTRY.keys())
    labels = {
        "openai-whisper": "original OpenAI implementation — pip install, ~2 GB (torch), most compatible",
        "faster-whisper": "CTranslate2 reimplementation — ~4× faster, lower RAM, same accuracy",
        "whisper-cpp":    "native C++ binary — no Python/torch, best on Apple Silicon, smallest footprint",
    }
    print("Select a transcription backend:")
    for i, k in enumerate(keys, 1):
        mark = " [default]" if k == default else ""
        print(f"  {i}) {k:<16} - {labels.get(k, k)}{mark}")
    try:
        raw = input(f"Choice [1-{len(keys)}] (default: {default}): ").strip()
    except EOFError:
        return default
    if not raw:
        return default
    if raw in keys:
        return raw
    if raw.isdigit() and 1 <= int(raw) <= len(keys):
        return keys[int(raw) - 1]
    return default


class App:
    """Top-level coordinator: discovers files, selects the backend, and drives the Runner.

    Wires together Environment, IndexStore, Reporter, and Runner; handles
    signal registration, parallel job pools, and the `--check-env` / `--dry-run`
    short-circuit paths.
    """

    def __init__(self, cfg: Config, backend_was_explicit: bool):
        self.cfg = cfg
        self.backend_was_explicit = backend_was_explicit  # True when --backend was given on CLI
        self.env = Environment(cfg)
        self.stop_event = threading.Event()  # set on SIGINT/SIGTERM to stop new work gracefully

    def _log_run_header(self) -> None:
        """Print a startup summary of all directories and active parameters."""
        cfg = self.cfg
        sd = cfg.effective_state_dir
        lines = [
            f"Run started {now_iso()}",
            f"  input dir:    {cfg.input_dir}",
            f"  output dir:   {cfg.output_dir}",
            f"  state dir:    {sd}",
            f"    index:      {sd / 'index'}",
            f"    logs:       {sd / 'logs'}",
            f"    auxiliaries:{sd / 'auxiliaries'}",
            f"  backend:      {cfg.backend}",
            f"  model:        {cfg.model}",
        ]
        if cfg.language != "auto":
            lines.append(f"  language:     {cfg.language}")
        lines.append(f"  formats:      {', '.join(cfg.formats)}")
        if cfg.device != "auto":
            lines.append(f"  device:       {cfg.device}")
        if cfg.jobs > 1:
            lines.append(f"  parallel jobs:{cfg.jobs}")
        log("\n".join(lines), cfg_level=cfg.log_level)

    def _select_backend(self, store: IndexStore) -> str:
        """Resolve which backend to use: remembered in index > explicit flag > interactive prompt."""
        remembered = store.data.get("config", {}).get("backend")
        if not self.backend_was_explicit and remembered in _BACKEND_REGISTRY:
            return remembered
        if not self.backend_was_explicit and not self.cfg.non_interactive and sys.stdin.isatty():
            return interactive_backend(self.cfg.backend)
        return self.cfg.backend

    def run(self) -> int:
        """Main entry point: discover files, install backend if needed, transcribe, return exit code."""
        if not self.cfg.input_dir.is_dir():
            print(f"error: input dir not found: {self.cfg.input_dir}", file=sys.stderr)
            return 2
        try:
            _makedirs(self.cfg.output_dir, "output dir", self.cfg.log_level)
            sd = self.cfg.effective_state_dir
            _makedirs(sd, "state dir", self.cfg.log_level)
            _makedirs(sd / "index", "state/index", self.cfg.log_level)
            _makedirs(sd / "logs", "state/logs", self.cfg.log_level)
            _makedirs(sd / "auxiliaries", "state/auxiliaries", self.cfg.log_level)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        store = IndexStore(self.cfg)
        store.acquire_lock()
        try:
            store.load()
            self.cfg.backend = self._select_backend(store)
            store.data["config"] = self.cfg.public_dict()

            self._log_run_header()

            files = discover_files(self.cfg)
            todo: List[Tuple[Path, str, dict]] = []
            for f in files:
                rel = str(f.relative_to(self.cfg.input_dir))
                meta = src_meta_for(f)
                meta["relpath"] = rel
                if store.needs_processing(rel, meta):
                    todo.append((f, rel, meta))

            log(
                f"Discovered {len(files)} audio file(s), {len(todo)} to process.",
                cfg_level=self.cfg.log_level,
            )

            if self.cfg.dry_run:
                for _, rel, _ in todo:
                    print(f"  would transcribe: {rel}")
                store.save()
                return 0

            if not todo:
                log("Nothing to do — index is up to date.", cfg_level=self.cfg.log_level)
                store.save()
                return 0

            # Environment + backend
            self.env.ensure_ffmpeg()
            backend = make_backend(self.cfg.backend, self.env)
            if not backend.is_installed():
                log(f"Installing backend '{self.cfg.backend}' ...", cfg_level=self.cfg.log_level)
                backend.install()
                if not backend.is_installed():
                    print("error: backend install did not produce a usable CLI", file=sys.stderr)
                    return 3

            def handle_sigint(signum, frame):
                log("\nInterrupt — finishing current window then stopping ...",
                    cfg_level=self.cfg.log_level)
                self.stop_event.set()
            signal.signal(signal.SIGINT, handle_sigint)

            reporter = Reporter(self.cfg)
            reporter.set_total(len(todo))
            reporter.start()
            runner = Runner(self.cfg, backend, store, reporter, self.stop_event)

            try:
                if self.cfg.jobs > 1:
                    self._run_parallel(runner, todo)
                else:
                    for f, rel, meta in todo:
                        if self.stop_event.is_set():
                            break
                        log(f"Transcribing {rel} ...", cfg_level=self.cfg.log_level)
                        runner.transcribe(f, rel, meta)
            finally:
                reporter.stop()
                store.save()

            ov = store.data["overall"]
            log(
                f"\nDone. done={ov.get('done',0)} partial={ov.get('partial',0)} "
                f"failed={ov.get('failed',0)} pending={ov.get('pending',0)}",
                cfg_level=self.cfg.log_level,
            )
            return 0 if not ov.get("failed") else 1
        finally:
            store.release_lock()

    def _run_parallel(self, runner: Runner, todo) -> None:
        """Submit all pending files to a thread pool and wait for all to complete."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=self.cfg.jobs) as ex:
            futs = [
                ex.submit(runner.transcribe, f, rel, meta)
                for f, rel, meta in todo
                if not self.stop_event.is_set()
            ]
            for fut in futs:
                fut.result()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    """Construct and return the ArgumentParser with all supported flags."""
    backend_choices = list(_BACKEND_REGISTRY.keys())
    p = argparse.ArgumentParser(
        prog="transcribe",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Batch audio-to-text transcription with a resumable index and\n"
            "crash-resistant interval-split recovery.\n\n"
            "On first run you will be prompted to choose a transcription engine\n"
            "(backend). That choice is saved in the output index and reused\n"
            "automatically on subsequent runs. Use --backend to override it."
        ),
    )

    # --- positional -------------------------------------------------------- #
    p.add_argument(
        "input_dir", type=Path,
        help="Directory containing the audio files to transcribe.",
    )
    p.add_argument(
        "output_dir", type=Path,
        help=(
            "Directory where final plain-text (.txt) transcripts are written, "
            "mirroring the INPUT_DIR tree. Other formats (srt, vtt, json, tsv) "
            "go to STATE_DIR/auxiliaries/."
        ),
    )

    # --- engine / model ---------------------------------------------------- #
    eng = p.add_argument_group("Engine and model")
    eng.add_argument(
        "--backend", choices=backend_choices, default=None, metavar="ENGINE",
        help=(
            f"Transcription engine to use. Available: {', '.join(backend_choices)}. "
            "If omitted, you will be prompted on the first run and the choice will "
            "be remembered in the output index for future runs. "
            "Use --non-interactive to skip the prompt and accept the default."
        ),
    )
    eng.add_argument(
        "--model", default="base", metavar="NAME",
        help=(
            "Model size to load. Larger models are more accurate but slower and "
            "require more RAM/VRAM. "
            "Options: tiny, base, small, medium, large-v3. (default: base)"
        ),
    )
    eng.add_argument(
        "--language", default="auto", metavar="CODE",
        help=(
            "Two-letter language code of the spoken language, e.g. 'en', 'fr', 'de'. "
            "Use 'auto' to let the engine detect the language automatically. (default: auto)"
        ),
    )
    eng.add_argument(
        "--formats", default=",".join(DEFAULT_FORMATS), metavar="LIST",
        help=(
            "Comma-separated list of transcript formats to write for each file. "
            f"Available: {', '.join(ALL_FORMATS)}. "
            "txt = plain text; srt = SubRip subtitles; vtt = WebVTT subtitles; "
            "json = structured output with word-level timestamps; tsv = tab-separated. "
            f"(default: {','.join(DEFAULT_FORMATS)})"
        ),
    )
    eng.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda"],
        help=(
            "Hardware device to run the model on. "
            "'auto' lets the engine choose (GPU if available, CPU otherwise). "
            "'cuda' requires an NVIDIA GPU with CUDA drivers installed. (default: auto)"
        ),
    )

    # --- file discovery ---------------------------------------------------- #
    disc = p.add_argument_group("File discovery")
    disc.add_argument(
        "--recursive", dest="recursive", action="store_true", default=True,
        help="Search all subdirectories of INPUT_DIR for audio files. (default: on)",
    )
    disc.add_argument(
        "--no-recursive", dest="recursive", action="store_false",
        help="Only scan the top level of INPUT_DIR; do not descend into subdirectories.",
    )
    disc.add_argument(
        "--extensions", default=",".join(DEFAULT_EXTS), metavar="LIST",
        help=(
            "Comma-separated list of file extensions (without dots) to treat as audio. "
            f"(default: {','.join(DEFAULT_EXTS)})"
        ),
    )
    disc.add_argument(
        "--retry-failed", action="store_true",
        help=(
            "Re-attempt files that were previously marked 'failed' or 'partial' in the "
            "index. Without this flag those files are skipped on subsequent runs."
        ),
    )
    disc.add_argument(
        "--no-reprocess-changed", dest="reprocess_changed",
        action="store_false", default=True,
        help=(
            "Skip re-transcription even if a source file's size or modification time "
            "has changed since the last run. By default, changed files are re-processed."
        ),
    )

    # --- crash recovery ---------------------------------------------------- #
    rec = p.add_argument_group(
        "Crash recovery",
        "If a whole-file transcription fails (crash, OOM, stall), the tool retries by\n"
        "splitting the audio timeline into windows and transcribing each window\n"
        "separately. The audio file itself is never modified or split.",
    )
    rec.add_argument(
        "--window-duration", dest="interval", type=float, default=600.0,
        metavar="SECONDS",
        help=(
            "Duration (in seconds) of each time window used during crash-recovery. "
            "Smaller values reduce memory pressure but increase overhead. (default: 600 s = 10 min)"
        ),
    )
    rec.add_argument(
        "--min-window-duration", dest="min_interval", type=float, default=60.0,
        metavar="SECONDS",
        help=(
            "Minimum window duration (in seconds) when adaptively halving a failing window. "
            "A window smaller than this is abandoned rather than halved further. (default: 60 s)"
        ),
    )
    rec.add_argument(
        "--stall-timeout", dest="timeout", type=float, default=3600.0,
        metavar="SECONDS",
        help=(
            "Kill a transcription process that produces no output for this many seconds. "
            "CPU-only inference (no GPU) can be very slow and may not emit output for a long time "
            "between segments — raise this value if you are using a large model on CPU. "
            "(default: 3600 s = 1 h)"
        ),
    )
    rec.add_argument(
        "--max-attempts", type=int, default=1,
        help=(
            "Number of times to attempt whole-file transcription before falling back "
            "to window-based recovery. (default: 1)"
        ),
    )

    # --- progress and control ---------------------------------------------- #
    ctrl = p.add_argument_group("Progress and control")
    ctrl.add_argument(
        "--progress-interval", type=float, default=30.0, metavar="SECONDS",
        help=(
            "How often (in seconds) to print a progress line showing files completed, "
            "current file position, elapsed time, and estimated time remaining. (default: 30 s)"
        ),
    )
    ctrl.add_argument(
        "--jobs", type=int, default=1,
        help=(
            "Number of audio files to transcribe in parallel. Transcription is "
            "CPU/GPU-intensive; values above 1 are only beneficial if you have "
            "multiple GPUs or very fast CPUs. (default: 1)"
        ),
    )
    ctrl.add_argument(
        "--dry-run", action="store_true",
        help=(
            "Print the list of files that would be transcribed without actually "
            "running the engine. Useful for verifying discovery and skip logic."
        ),
    )
    ctrl.add_argument(
        "--non-interactive", dest="non_interactive", action="store_true",
        help=(
            "Run without any interactive prompts. Uses the value of --backend (or the "
            "engine remembered in the index) and applies all other flags as given. "
            "Required when running in scripts or CI pipelines."
        ),
    )
    ctrl.add_argument(
        "--install-system-deps", dest="auto_install_system", action="store_true",
        help=(
            "Automatically install missing system-level dependencies (currently: ffmpeg) "
            "using the detected package manager (brew, apt-get, dnf, or pacman). "
            "Without this flag the tool prints the install command and exits."
        ),
    )
    ctrl.add_argument(
        "--log-level", choices=["quiet", "info", "debug"], default="info",
        help=(
            "Output verbosity. 'quiet' prints only errors; 'info' prints progress and "
            "status updates (default); 'debug' prints every command and decision made."
        ),
    )

    # --- paths ------------------------------------------------------------- #
    paths = p.add_argument_group("Paths")
    paths.add_argument(
        "--state-dir", type=Path, default=None, metavar="DIR", dest="state_dir",
        help=(
            "Directory for all internal state: index/ (index.json, index.md, index.csv), "
            "logs/, and auxiliaries/ (srt, vtt, json, tsv transcripts). "
            "Defaults to INPUT_DIR/transcription_state/."
        ),
    )
    paths.add_argument(
        "--home", type=Path, default=DEFAULT_HOME, metavar="DIR",
        help=(
            "Directory used to store the managed Python virtualenv and downloaded model "
            "files. Can also be set via the AUDIO_TRANSCRIBE_HOME environment variable. "
            f"(default: {DEFAULT_HOME})"
        ),
    )
    paths.add_argument(
        "--check-env", action="store_true",
        help=(
            "Check and print the status of all environment dependencies "
            "(ffmpeg, managed virtualenv, each registered engine) then exit. "
            "Useful for verifying setup before starting a long batch run."
        ),
    )

    return p


def parse_args(argv: List[str]) -> Tuple[Config, bool, bool]:
    """Parse argv into a Config, a flag indicating whether --backend was explicit, and --check-env."""
    args = build_parser().parse_args(argv)
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    bad = [f for f in formats if f not in ALL_FORMATS]
    if bad:
        build_parser().error(f"unknown format(s): {bad}; choose from {ALL_FORMATS}")
    cfg = Config(
        input_dir=args.input_dir.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
        backend=args.backend or "openai-whisper",
        model=args.model,
        language=args.language,
        formats=formats,
        device=args.device,
        recursive=args.recursive,
        extensions=[e.strip() for e in args.extensions.split(",") if e.strip()],
        retry_failed=args.retry_failed,
        reprocess_changed=args.reprocess_changed,
        interval=args.interval,
        min_interval=args.min_interval,
        timeout=args.timeout,
        max_attempts=args.max_attempts,
        progress_interval=args.progress_interval,
        jobs=args.jobs,
        dry_run=args.dry_run,
        non_interactive=args.non_interactive,
        auto_install_system=args.auto_install_system,
        log_level=args.log_level,
        home=args.home.expanduser().resolve(),
        state_dir=args.state_dir.expanduser().resolve() if args.state_dir else None,
    )
    return cfg, (args.backend is not None), args.check_env


def check_env(cfg: Config) -> int:
    """Print environment status (venv, ffmpeg, each registered backend) and return 0 if usable."""
    env = Environment(cfg)
    ffmpeg, ffprobe = env.find_ffmpeg()
    print(f"home:             {cfg.home}")
    print(f"managed venv:     {env.venv_python} "
          f"({'present' if env.venv_python.exists() else 'missing'})")
    print(f"ffmpeg:           {ffmpeg or 'MISSING'}")
    print(f"ffprobe:          {ffprobe or 'MISSING'}")
    print(f"registered backends: {', '.join(_BACKEND_REGISTRY)}")
    all_ok = bool(ffmpeg and ffprobe)
    for key in _BACKEND_REGISTRY:
        b = make_backend(key, env)
        try:
            installed = b.is_installed()
            where = str(b.cli_path()) if installed else "not found"
        except Exception as exc:
            installed, where = False, str(exc)
        status = "installed" if installed else "not installed"
        print(f"  backend {key:<16}  {status:<14}  {where}")
        if installed:
            all_ok = True
    return 0 if all_ok else 1


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point: parse args, run check-env or App, and return an exit code."""
    cfg, backend_explicit, do_check = parse_args(argv if argv is not None else sys.argv[1:])
    if do_check:
        return check_env(cfg)
    try:
        return App(cfg, backend_explicit).run()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
