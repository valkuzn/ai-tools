# audio-transcribe

Batch audio → text transcription with a resumable index and crash-resistant
**interval-split recovery**. Runs on Linux and macOS, Python 3.8+ stdlib only.

The backend is **pluggable** — three ship in the box (openai-whisper,
faster-whisper, whisper-cpp) and you can register additional ones at runtime
without editing this file. See [DESIGN.md](DESIGN.md) for the full architecture,
pros/cons table, and plugin API.

## Quick start

```bash
# Check environment and which backends are installed
python3 transcribe.py --check-env ./audio ./out

# First run: prompts for backend, then remembers it
python3 transcribe.py ./audio ./out

# Explicit backend, non-interactive
python3 transcribe.py ./audio ./out --backend openai-whisper --model small --non-interactive

# Preview what would run without doing anything
python3 transcribe.py ./audio ./out --dry-run

# Re-attempt previously failed or partial files
python3 transcribe.py ./audio ./out --retry-failed

# Or use the shell shim from any directory
./transcribe ./audio ./out --backend faster-whisper --model base
```

## Requirements

- Python 3.8+ (no third-party deps for the orchestrator)
- `ffmpeg` on `PATH` — detected automatically; install with
  `--install-system-deps` or manually (`brew install ffmpeg` / `apt install ffmpeg`)
- The selected backend (installed on first use into `~/.cache/audio-transcribe/`)

## Backends

| key | what it is | install size | notes |
|---|---|---|---|
| `openai-whisper` | openai-whisper | ~2 GB (torch) | original; heaviest; detected from PATH/pipx |
| `faster-whisper` | faster-whisper + whisper-ctranslate2 | ~500 MB | ~4× faster, lower RAM |
| `whisper-cpp` | whisper.cpp (native binary) | ~100 MB + model | best on Mac; needs `cmake`/`make` |

All three expose a **time-window parameter** which powers split-recovery.
System/pipx/brew installations are detected automatically — no redundant install.

## Adding a custom backend

```python
from transcribe import Backend, register_backend

@register_backend
class MyBackend(Backend):
    key = "mybrand"
    cli_name = "mybrand-stt"
    pip_packages = ["mybrand-stt"]

    def build_cmd(self, input_path, tmp_out, stem, cfg, window):
        cmd = [str(self.cli_path()), str(input_path), "--out", str(tmp_out)]
        if window:
            cmd += ["--start", str(int(window[0])), "--end", str(int(window[1]))]
        return cmd
```

After `register_backend()`, `--backend mybrand` is a valid flag.

## Key options

| flag | meaning | default |
|---|---|---|
| `--model` | tiny / base / small / medium / large-v3 | `base` |
| `--formats` | comma list of txt,srt,vtt,json,tsv | `txt,srt,json` |
| `--language` | language code or `auto` | `auto` |
| `--window-duration` | split-recovery window size (s) | `600` |
| `--min-window-duration` | smallest window before giving up halving | `60` |
| `--stall-timeout` | kill a stalled job after N s of no output | `1800` |
| `--max-attempts` | whole-file tries before splitting | `1` |
| `--progress-interval` | progress print cadence (s) | `30` |
| `--jobs` | files transcribed in parallel | `1` |
| `--home` | dir for venv / whisper.cpp / models | `~/.cache/audio-transcribe` |
| `--check-env` | report environment + backend status, exit | — |

## Output layout

```
OUTPUT/
├── index.json      # machine-readable; source of truth for resume
├── index.md        # human summary table
├── index.csv       # spreadsheet rows
├── logs/
└── <mirrored input tree>/<name>.{txt,srt,json,...}
```

## How split-recovery works

When a transcription fails (nonzero exit, OOM/kill-signal, stall timeout, or
empty output), the runner:

1. Slices the file's duration into time windows (e.g. 10 min each) passed as
   **backend parameters** — the audio file is never split.
2. Runs each window in an **isolated subprocess** so a crash kills only that window.
3. **Adaptively halves** any failing window down to `--min-window-duration` before giving up.
4. **Merges** the window outputs back into one file per format (with correct
   cue numbering and timestamps for srt/vtt/json).
5. Records the result as `done` or `partial` (with missing ranges noted) in the
   index for targeted `--retry-failed` later.

---

© 2026 [Valentin K Kuznetsov](https://github.com/valkuzn). All rights reserved.
