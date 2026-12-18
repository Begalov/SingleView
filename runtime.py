"""Provisioning of the MoGe-2 runtime (a Python venv) and the model weights.

Pure stdlib on purpose: this module is importable and testable outside
Blender, and it never imports torch itself.

The runtime is a plain uv/pip virtualenv holding torch + the `moge` package.
Inference always runs as a SUBPROCESS with that venv's python (see
moge_worker.py): Blender's bundled Python cannot import torch built for a
different Python version, so sharing an interpreter is impossible by design.

Two provisioning modes, in order of preference:
1. Reuse ("symlink" mode): point the add-on preferences at an existing
   runtime venv + weights file (e.g. an existing project venv).
2. Download: create a fresh venv (uv when available, pip otherwise) into
   the platform data dir (appdata_dir()) and fetch the MoGe-2 weights
   (moge-2-vitl.pt).
"""

import math
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path


class Cancelled(RuntimeError):
    """Raised when a cooperative cancel terminated the work: the cancel
    event was noticed between download chunks / install steps, or a
    subprocess child was terminated because of it."""


class creeping_progress:
    """Context manager: while the block runs, report an eased fraction
    creeping from `lo` toward `hi` every `tick` seconds.

    uv/pip and the MoGe-2 worker emit no parseable percentage, so between
    real checkpoints a frozen progress bar is the alternative to nothing -
    elapsed-time easing (exponential approach to `hi`) beats it: the value
    keeps moving (owner asked for updates every few seconds instead of
    0.5 -> 0.95 jumps) and never overshoots the next real checkpoint, which
    the following report() overwrites. report() must be thread-safe (the
    tasks.start queue push is); the ticker is a daemon thread, stopped on
    exit (also when the block raises Cancelled).
    """

    def __init__(self, report, lo, hi, text, tick=5.0, tau=45.0):
        self._report = report
        self._lo, self._hi, self._text = lo, hi, text
        self._tick, self._tau = tick, tau
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        t0 = time.monotonic()

        def tick():
            while not self._stop.wait(self._tick):
                elapsed = time.monotonic() - t0
                frac = self._lo + (self._hi - self._lo) * (
                    1.0 - math.exp(-elapsed / self._tau))
                self._report(frac, self._text)

        self._thread = threading.Thread(target=tick, daemon=True,
                                        name="singleview:progress-creep")
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

HF_WEIGHTS_URL = "https://huggingface.co/microsoft/moge-2-vitl/resolve/main/model.pt"
MODEL_CARD_URL = "https://huggingface.co/microsoft/moge-2-vitl"
# Local weights file name: the original model name, not the generic
# "model.pt" (the file on the HF server is still model.pt - the rename is
# local; LEGACY_WEIGHTS_NAME covers prefs provisioned before the change).
WEIGHTS_FILENAME = "moge-2-vitl.pt"
LEGACY_WEIGHTS_NAME = "model.pt"
MOGE_GIT = "git+https://github.com/microsoft/MoGe.git"
UTILS3D_GIT = (
    "git+https://github.com/EasternJournalist/utils3d-moge.git"
    "@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
)
# Minimal dependency set for v2 inference (matches what MoGe v2 actually imports).
# Keep in sync with requirements.txt (the by-hand venv recipe).
WORKER_DEPS = [
    "numpy",
    "opencv-python-headless",
    "huggingface-hub",
    "requests",
    "tqdm",
]


def appdata_dir() -> Path:
    """Where downloaded runtimes/weights live when not reusing an existing
    install. Platform data dirs: %APPDATA%\\singleview on Windows,
    ~/Library/Application Support/singleview on macOS,
    $XDG_DATA_HOME/singleview (else ~/.local/share/singleview) on Linux."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", str(Path.home())))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get(
            "XDG_DATA_HOME", str(Path.home() / ".local" / "share")))
    return base / "singleview"


def runtime_python(venv_dir: Path) -> Path:
    """Path to the python executable of a virtualenv directory."""
    if os.name == "nt":
        return Path(venv_dir) / "Scripts" / "python.exe"
    return Path(venv_dir) / "bin" / "python"


def run_capture(cmd, timeout, cancel_event=None):
    """Run a subprocess, return (returncode, stdout, stderr) as str.

    Captures bytes and decodes lossily: with text=True the reader thread dies
    on non-UTF-8 bytes (Windows codepage output from children) and
    communicate() re-raises that as UnicodeDecodeError. Python children get
    PYTHONIOENCODING=utf-8 so they emit UTF-8 in the first place. On timeout
    it raises RuntimeError (not subprocess.TimeoutExpired), so callers that
    only catch RuntimeError/ValueError/OSError stay clean. With a
    cancel_event the child is POLLED and TERMINATED when the event is set
    (raising Cancelled): a blocked child cannot be interrupted
    cooperatively, but the process can be killed.
    """
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if cancel_event is None:
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"command timed out after {timeout}s")
        return (
            result.returncode,
            result.stdout.decode("utf-8", errors="replace"),
            result.stderr.decode("utf-8", errors="replace"),
        )
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    out, err = [], []

    def _drain(pipe, sink):
        data = pipe.read()
        if data:
            sink.append(data)

    readers = [threading.Thread(target=_drain, args=(pipe, sink), daemon=True)
               for pipe, sink in ((proc.stdout, out), (proc.stderr, err))]
    for reader in readers:
        reader.start()
    deadline = time.monotonic() + timeout
    try:
        while proc.poll() is None:
            if cancel_event.is_set():
                proc.terminate()
                raise Cancelled("terminated by user")
            if time.monotonic() > deadline:
                proc.kill()
                raise RuntimeError(f"command timed out after {timeout}s")
            time.sleep(0.1)
    finally:
        for reader in readers:
            reader.join()
    return (
        proc.returncode,
        b"".join(out).decode("utf-8", errors="replace"),
        b"".join(err).decode("utf-8", errors="replace"),
    )


def probe_runtime(python: Path, timeout: float = 180.0) -> dict:
    """Check that a venv python can import torch and moge. Returns {"ok", "detail"}."""
    if not Path(python).exists():
        return {"ok": False, "detail": f"no python at {python}"}
    code = (
        "import torch, moge.model.v2 as m;"
        "print(f'torch {torch.__version__} cuda={torch.cuda.is_available()}')"
    )
    try:
        returncode, out, err = run_capture([str(python), "-c", code], timeout)
    except RuntimeError:
        return {"ok": False, "detail": "probe timed out or failed"}
    if returncode != 0:
        tail = (err or out).strip().splitlines()
        return {"ok": False, "detail": tail[-1] if tail else "probe failed"}
    return {"ok": True, "detail": out.strip()}


def _run(cmd: list, log, cancel_event=None) -> bool:
    """Run a provisioning command, streaming its output to `log`. With a
    cancel_event the child is terminated when the event is set (Cancelled)."""
    log("$ " + " ".join(str(c) for c in cmd))
    args = [str(c) for c in cmd]
    if cancel_event is None:
        return subprocess.run(args).returncode == 0
    proc = subprocess.Popen(args)
    while proc.poll() is None:
        if cancel_event.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise Cancelled("terminated by user")
        time.sleep(0.25)
    return proc.returncode == 0


def _can_create_venvs(python) -> bool:
    """Capability check: the interpreter can run the venv module with
    ensurepip (a venv needs both to get pip)."""
    try:
        result = subprocess.run([str(python), "-c", "import venv, ensurepip"],
                                capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def base_python():
    """An interpreter that can create venvs, or None.

    NEVER sys.executable inside Blender: Blender builds have differed in
    what it returns (blender.exe on some; 5.3 ships a bundled CPython and
    points sys.executable at it), so don't assume it's the interpreter.
    Order: Blender's bundled python under sys.prefix/bin (validated), then
    a system python from PATH. None means callers must fail with a clear
    message rather than silently re-invoking Blender.
    """
    bin_dir = Path(sys.prefix) / "bin"
    if os.name == "nt":
        candidates = [bin_dir / "python.exe"]
    else:
        candidates = [p for p in bin_dir.glob("python[0-9]*")
                      if p.is_file() and "config" not in p.name]
    for cand in candidates:
        if cand.is_file() and _can_create_venvs(cand):
            return str(cand)
    system = shutil.which("python")
    if system and _can_create_venvs(system):
        return system
    return None


def _has_nvidia_gpu() -> bool:
    """nvidia-smi probe (no torch import needed): an NVIDIA driver + GPU is
    present when it exits 0. A provisioning HINT only - torch stays the
    runtime truth (the worker resolves 'auto' with cuda.is_available())."""
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, timeout=15)
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def install_runtime(venv_dir: Path, log=print, cancel_event=None, report=None,
                    device="auto") -> bool:
    """Create a venv with torch + moge. uv is preferred when present on the OS.

    `device` picks the torch wheels: "cpu" installs the CPU build only;
    "auto" installs cu130 when nvidia-smi finds an NVIDIA GPU, else CPU (a
    CPU-only machine should not download the ~2.5 GB CUDA wheels); "cuda"
    tries cu130 and falls back to CPU. report(fraction, text) gets step
    progress; cancel_event is checked between steps and terminates the
    current child when set (Cancelled).
    """
    venv_dir = Path(venv_dir)
    py = runtime_python(venv_dir)
    if probe_runtime(py)["ok"]:
        log(f"runtime already usable: {py}")
        if report:
            report(1.0, "Runtime already usable")
        return True

    if device == "cpu":
        want_cuda = False
    elif device == "cuda":
        want_cuda = True
    else:  # auto: probe the driver; torch stays the runtime truth
        want_cuda = _has_nvidia_gpu()
    log(f"installing for device={device} (cuda wheels: {want_cuda})")

    def _step(fraction, text, cmd, creep_to=None):
        if report:
            report(fraction, text)
        if report and creep_to is not None:
            # Long step (torch download dominates): keep the bar moving
            # toward the next checkpoint while the child runs.
            with creeping_progress(report, fraction, creep_to, text):
                return _run(cmd, log, cancel_event)
        return _run(cmd, log, cancel_event)

    venv_dir.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv")
    if uv:
        ok = _step(0.1, "Creating venv (uv)", [uv, "venv", venv_dir])
        if ok:
            if want_cuda and not _step(
                    0.5, "Installing torch cu130 (uv)",
                    [uv, "pip", "install", "--python", py, "--torch-backend=cu130",
                     "torch", "torchvision"], creep_to=0.68):
                log("cu130 wheel failed, retrying with CPU build")
                ok = _step(
                    0.7, "Installing torch CPU (uv)",
                    [uv, "pip", "install", "--python", py, "--torch-backend=cpu",
                     "torch", "torchvision"], creep_to=0.88)
            elif not want_cuda:
                ok = _step(
                    0.5, "Installing torch CPU (uv)",
                    [uv, "pip", "install", "--python", py, "--torch-backend=cpu",
                     "torch", "torchvision"], creep_to=0.68)
        if ok:
            ok = _step(
                0.9, "Installing MoGe dependencies (uv)",
                [uv, "pip", "install", "--python", py, *WORKER_DEPS,
                 f"utils3d_moge @ {UTILS3D_GIT}", MOGE_GIT], creep_to=0.94)
    else:
        base = base_python()
        if base is None:
            log("no usable Python found (Blender's bundled python under "
                "sys.prefix/bin, or a system python on PATH) - install uv "
                "or a regular Python")
            return False
        log(f"uv not found, falling back to venv + pip with {base}")
        ok = _step(0.1, "Creating venv (pip)", [base, "-m", "venv", venv_dir])
        if ok and want_cuda:
            ok = _step(0.5, "Installing torch (pip)",
                       [py, "-m", "pip", "install", "torch", "torchvision"],
                       creep_to=0.68)
        if ok and not want_cuda:
            # Explicit CPU index: plain pip pulls CUDA wheels on Linux.
            ok = _step(
                0.5, "Installing torch CPU (pip)",
                [py, "-m", "pip", "install",
                 "--index-url", "https://download.pytorch.org/whl/cpu",
                 "torch", "torchvision"], creep_to=0.68)
        ok = ok and _step(
            0.7, "Installing MoGe dependencies (pip)",
            [py, "-m", "pip", "install", *WORKER_DEPS,
             f"utils3d_moge @ {UTILS3D_GIT}", MOGE_GIT], creep_to=0.94)

    if ok:
        if report:
            report(0.95, "Verifying runtime")
            # The probe imports torch: seconds to tens of seconds.
            with creeping_progress(report, 0.95, 0.99, "Verifying runtime",
                                   tau=15.0):
                probe = probe_runtime(py)
        else:
            probe = probe_runtime(py)
        log(probe["detail"])
        if report:
            report(1.0, probe["detail"])
        return probe["ok"]
    log("runtime installation failed")
    return False


def ensure_weights_readme(dest: Path):
    """README next to the weights: origin, model-card link and the license
    (the MoGe WEIGHTS are CC BY-NC-SA 4.0 - the MIT license of the MoGe
    source code does NOT cover them). Never overwrites an existing file."""
    readme = Path(dest).parent / "README.md"
    if readme.exists():
        return
    readme.write_text(
        "# MoGe-2 weights (SingleView extension)\n"
        "\n"
        f"- File: {Path(dest).name} (~1.3 GB)\n"
        f"- Original model card: {MODEL_CARD_URL}\n"
        "- Original repository (source code): https://github.com/microsoft/MoGe\n"
        "\n"
        "License: the weights are released under CC BY-NC-SA 4.0 "
        "(attribution, non-commercial, share-alike) - the MIT license of "
        "the MoGe source code does NOT apply to them. See the model card "
        "for the full notice (including upstream dataset terms).\n"
        "\n"
        "Everything here is regenerable: delete it and the extension's "
        "'Download weights' re-creates it.\n",
        encoding="utf-8")


def migrate_legacy_weights(prefs) -> None:
    """One-time rename of a provisioned weights file: the default file name
    changed from the generic 'model.pt' to the original model name
    ('moge-2-vitl.pt'). Saved preferences may still point at the old name;
    rename the file (when present) and repoint the preference. No-op
    otherwise - callers just call this before using prefs.weights_path."""
    path = Path(prefs.weights_path)
    if path.name != LEGACY_WEIGHTS_NAME:
        return
    new = path.with_name(WEIGHTS_FILENAME)
    if path.is_file() and not new.exists():
        path.rename(new)
    if new.exists():
        prefs.weights_path = str(new)


def download_weights(dest: Path, log=print, report=None, cancel_event=None) -> Path:
    """Fetch the MoGe-2 weights (moge-2-vitl.pt) from Hugging Face. Idempotent:
    keeps an existing complete file; the folder always gets a README with the
    model-card link + license.

    Chunked download with cooperative cancel (the .part file is removed when
    cancelled) and optional report(fraction, text) progress. Python's urllib
    is tried first; on this owner's machine Python sockets are
    firewall-blocked (WinError 10013), so curl.exe is the fallback.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ensure_weights_readme(dest)
    if dest.exists() and dest.stat().st_size > 1_000_000_000:
        log(f"weights already present: {dest}")
        return dest
    tmp = dest.with_suffix(".pt.part")
    tmp.unlink(missing_ok=True)

    def _download_urllib():
        with urllib.request.urlopen(HF_WEIGHTS_URL) as response, open(tmp, "wb") as fh:
            total = int(response.headers.get("Content-Length") or 0)
            downloaded = 0
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise Cancelled("terminated by user")
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if report is not None:
                    report(downloaded / total if total else None,
                           f"Downloading {downloaded / 1e9:.2f} GB"
                           + (f" / {total / 1e9:.2f} GB" if total else ""))

    try:
        log(f"downloading {HF_WEIGHTS_URL}")
        try:
            _download_urllib()
        except Cancelled:
            raise
        except OSError as err:
            log(f"urllib failed ({err}), falling back to curl")
            curl = "curl.exe" if os.name == "nt" else "curl"
            if not _run([curl, "-L", "--retry", "3", "-o", tmp, HF_WEIGHTS_URL],
                        log, cancel_event):
                raise RuntimeError("weight download failed (urllib and curl both failed)")
        tmp.replace(dest)
        log(f"weights saved to {dest}")
    except BaseException:
        # Never leave a partial download behind (cancel or failure).
        tmp.unlink(missing_ok=True)
        raise
    return dest