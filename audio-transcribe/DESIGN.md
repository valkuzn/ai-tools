# Audio Transcription Utility — Design & Implementation


## 1. Goal

A single CLI utility (`transcribe.py` + `transcribe` shell shim) that:

1. **Installs the transcription backend** if it isn't present.
2. Takes an **input folder** (audio files) and an **output folder** (transcripts
   + an **index file** with provenance, timestamps, and overall statistics).
3. **Finds not-yet-transcribed files**, transcribes them, writes outputs, and
   updates the index.
4. **Periodically reports progress** (overall + per-file).
5. On a **failed transcription**, detects the failure and **retries by slicing
   into time windows via backend parameters** (audio never cut), decoding each
   window in an isolated process to minimize blast-radius, then **merges** the
   windows into one transcript.

The whole thing is **resumable**: re-running picks up exactly where it left off.

---

## 2. Backend choice — pros / cons

Three backends ship in the box. The user picks one with `--backend`, via the
interactive menu on first run, or remembers the choice from the index. Additional
backends can be **registered at runtime** without editing `transcribe.py` — see
§ 3 below.

| | **openai** (`openai-whisper`) | **faster** (`faster-whisper`) | **cpp** (`whisper.cpp`) |
|---|---|---|---|
| **What it is** | Original reference impl, Python + PyTorch | CTranslate2 re-implementation | C/C++ port, native binary |
| **Install** | `pip install openai-whisper` (~2 GB torch) | `pip install faster-whisper whisper-ctranslate2` | clone + `cmake`/`make`; models as `ggml-*.bin` |
| **PATH detection** | ✓ detected if installed via pipx/brew/system | ✓ same | binary searched under managed home only |
| **Speed / RAM** | Baseline, heaviest | ~4× faster, ~½ RAM | Fast on CPU; Metal/CoreML on Mac |
| **GPU** | CUDA | CUDA + strong CPU | Metal (Mac), CUDA, Vulkan |
| **Crash resilience** | OOM-prone on large models | More robust (lower RAM) | Very robust, tiny footprint |
| **Time-window param** _(recovery)_ | `--clip_timestamps "s,e"` | `--clip_timestamps "s,e"` | `-ot <ms> -d <ms>` |
| **Output formats** | txt/srt/vtt/json/tsv | txt/srt/vtt/json/tsv | txt/srt/vtt/json |
| **Best for** | Most literal "Whisper" | Large batches / limited RAM | Macs, minimal deps |

---

## 3. Backend plugin system

The tool is **not Whisper-specific**. Any speech-to-text CLI that can be driven
by subprocess fits the `Backend` ABC.

### Built-in extension point

```python
# In transcribe.py (or any code that imports it):
from transcribe import Backend, register_backend

@register_backend
class VoskBackend(Backend):
    key = "vosk"          # used with --backend vosk
    cli_name = "vosk-transcriber"
    pip_packages = ["vosk"]

    def build_cmd(self, input_path, tmp_out, stem, cfg, window):
        cmd = [str(self.cli_path()), "-i", str(input_path), "-o", str(tmp_out)]
        if window:
            cmd += ["--start", str(int(window[0])), "--end", str(int(window[1]))]
        return cmd
```

`register_backend()` is a class decorator that adds the class to the internal
registry. After registration, `--backend vosk` becomes a valid flag, the backend
appears in `--check-env` output, and the interactive menu lists it. No changes to
`transcribe.py` are required.

### Backend interface (required to implement)

| Method | Required | Purpose |
|---|---|---|
| `build_cmd(input_path, tmp_out, stem, cfg, window)` | **yes** | Return argv list for one pass |
| `is_installed()` | no (default: `cli_path() is not None`) | Override for e.g. multi-file checks |
| `install()` | no (default: `pip_install(*pip_packages)`) | Override for native builds |
| `prepare_input(src, tmp_dir)` | no (default: returns `src`) | Pre-process the audio (e.g. resample) |
| `produced_path(tmp_out, stem, fmt)` | no (default: `tmp_out/stem.fmt`) | Where the backend writes each format |
| `cli_path()` | no (default: PATH then managed venv) | Find the binary |

### PATH detection policy

`Backend.cli_path()` checks the system `PATH` first (so pipx / brew / apt
installs are used without a redundant install), then falls back to the managed
virtualenv under `~/.cache/audio-transcribe/venv/`. `WhisperCppBackend` overrides
this to search its own build tree instead.

---

## 4. Runtime & installation

**Python 3.8+** orchestrator, stdlib only (no third-party pip deps). Backends are
installed on demand into a managed virtualenv at
`~/.cache/audio-transcribe/venv` (override with `AUDIO_TRANSCRIBE_HOME` or
`--home`). `whisper.cpp` lives under the same home. The managed home is separate
from any system or user Python environment.

`ffmpeg` + `ffprobe` are required by most backends for format probing and
conversion. The tool detects them and prints the install command; `--auto-install-system`
runs it automatically.

---

## 5. CLI

```
transcribe INPUT_DIR OUTPUT_DIR [options]

Backend / model
  --backend {openai,faster,cpp,...}   default: prompt on first run, then remembered
  --model NAME                         tiny/base/small/medium/large-v3 (default: base)
  --language CODE                      default: auto-detect
  --formats LIST                       default: txt,srt,json  (also vtt,tsv)
  --device {auto,cpu,cuda}             default: auto

Discovery
  --recursive / --no-recursive         default: on
  --extensions LIST                    default: mp3,wav,m4a,flac,ogg,opus,aac,wma,mp4,mkv,mov,webm
  --retry-failed                       re-attempt failed / partial files
  --no-reprocess-changed               skip files whose source size/mtime changed

Robustness
  --interval SECONDS                   recovery window size (default: 600)
  --min-interval SECONDS               smallest window before giving up (default: 60)
  --timeout SECONDS                    kill a stalled job after N s (default: 1800)
  --max-attempts N                     whole-file tries before splitting (default: 1)

Reporting
  --progress-interval SECONDS          print cadence (default: 5)
  --jobs N                             parallel files (default: 1)
  --dry-run                            list what would happen, change nothing
  --yes                                non-interactive
  --log-level {quiet,info,debug}
  --check-env                          report environment + backend status, then exit
  --home PATH                          dir for managed venv / models (default: ~/.cache/audio-transcribe)
```

---

## 6. Output layout & index file

```
OUTPUT_DIR/
├── index.json            # machine-readable source of truth (atomic + locked)
├── index.md              # human-readable summary table
├── index.csv             # spreadsheet-friendly per-file rows
├── logs/<stem>.<stage>.log
└── <mirrored input tree>/<name>.{txt,srt,json,...}
```

### `index.json` schema (sketch)

```jsonc
{
  "version": 1,
  "created_at": "...", "updated_at": "...",
  "config": { "backend": "openai", "model": "base", "formats": ["txt","srt","json"], ... },
  "overall": {
    "total": 42, "done": 30, "partial": 1, "failed": 1, "pending": 10,
    "audio_seconds_done": 51234, "last_run": "..."
  },
  "files": {
    "<relpath>": {
      "source": { "relpath": "...", "bytes": 123, "mtime": 0, "duration_s": 612.3 },
      "status": "done|pending|in_progress|partial|failed",
      "backend": "openai", "model": "base",
      "outputs": ["subdir/name.txt", "subdir/name.srt"],
      "attempts": [
        { "n": 1, "mode": "whole", "exit": 137, "ok": false },
        { "n": 2, "mode": "split", "window": [0, 600], "ok": true }
      ],
      "started_at": "...", "ended_at": "...", "duration_s": 95.2
    }
  }
}
```

**"Already done?" decision** for each discovered file:

| Condition | Action |
|---|---|
| Not in index | Process |
| `status` is `pending` or `in_progress` | Process |
| `status` is `failed` or `partial` | Process if `--retry-failed`, else skip |
| Source size or mtime changed | Re-process (unless `--no-reprocess-changed`) |
| Any declared output missing on disk | Re-process |
| Otherwise | Skip |

Outputs are written to temp paths and `os.rename`d into place atomically.
`index.json` is written via temp-file + rename. An `flock`-based `.lock` file
prevents two instances from corrupting the index.

---

## 7. Progress reporting

- **Duration**: probed once with `ffprobe` per file at the start of each job.
- **Per-file progress**: a reader thread parses backend stderr timestamp lines
  (`[hh:mm:ss --> hh:mm:ss]`) or `progress = N%` lines into a current audio-second
  position.
- **Timer thread** prints every `--progress-interval` seconds:

  ```
  [12:04:33] files 30/42 (71%) | now: lecture_03.m4a 312s/612s (51%) | elapsed 02:15:21 | ETA ~00:48
  ```

---

## 8. Failure detection & interval-split recovery

```
transcribe(file):
  duration = ffprobe(file)
  for n in 1..max_attempts:
    run whole file; detect failure:
      nonzero exit | OOM/signal (e.g. 137) | stall (no output for --timeout) | empty output
    if ok: finalize; return DONE

  # Whole-file failed — split into windows using backend TIME PARAMS (audio not cut)
  windows = [(0,600), (600,1200), ..., (..., duration)]
  while windows:
    w = windows.pop()
    ok = run_window(file, w)          # isolated process per window
      # openai/faster: --clip_timestamps "w.start,w.end"
      # whisper.cpp:   -ot w.start_ms -d duration_ms
    if not ok and (w.size / 2) >= min_interval:
      windows.prepend(halved(w))      # adaptive bisection
    else:
      record as failed window
  merge(window_outputs)  ->  single transcript per format
  status = DONE if all windows ok else PARTIAL
```

- **Per-window isolation**: each window runs in its own subprocess; OOM/crash
  kills only that window.
- **Adaptive halving**: keeps bisecting down to `--min-interval` before giving up.
- **Merge**: stitches window outputs back:
  - `txt`: concatenate in time order.
  - `srt`/`vtt`: renumber cues in order (timestamps assumed absolute, which is
    true for `--clip_timestamps` and `whisper.cpp`'s `-ot`).
  - `json`: concatenate `segments` arrays; reconstruct `text`.
  - `tsv`: concatenate rows; strip duplicate headers.
- `PARTIAL` records exactly which time ranges are missing for targeted `--retry-failed`.

---

## 9. Module layout (single file)

- `Config` — parsed CLI config + index persistence config.
- `Environment` — managed venv, ffmpeg detection, system-package hints.
- `Backend` (ABC) + `register_backend()` — plugin registry.
  - `OpenAIWhisperBackend`, `FasterWhisperBackend`, `WhisperCppBackend` (built-in).
- `run_process()` — subprocess runner with stall watchdog.
- `merge_*` + `MERGERS` — per-format merge functions.
- `IndexStore` — load/scan/diff/atomic-save, skip/redo decision, flock.
- `Reporter` — duration probe, stderr parser, timer-thread printer.
- `Runner` — per-file orchestration: whole-file → detection → split → merge → finalize.
- `App` / `main()` — discovery loop, backend selection, optional parallel pool.

---

## 10. Implementation phases (completed)

| Phase | Description | Done when |
|---|---|---|
| P0 Scaffold | CLI, Config, logging, `--dry-run` | `--help` works; discovery lists files |
| P1 Environment | venv bootstrap, ffmpeg detection, backend selection | `--check-env` reports green |
| P2 Backends | `Backend` ABC + 3 impls, whole-file transcribe | Sample file transcribes |
| P3 Index | schema, atomic+lock, hash/mtime diffing | Re-run skips completed files |
| P4 Progress | ffprobe duration, stderr parsing, timer reporter | Live % + ETA printed |
| P5 Split+merge | Failure detection, windows, adaptive halve, merge | Fault-injection test passes |
| P6 Polish | `--retry-failed`, `--jobs`, signal handling | Kill+resume, no corruption |

_© 2026 [Valentin K Kuznetsov](https://github.com/valkuzn). All rights reserved._
