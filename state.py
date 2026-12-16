"""Shared extension state: cached status lines + the runtime probe cache.

Kept apart from operators/prefs so both can import it without cycles
(prefs imports ui, ui imports operators; nothing imports prefs except
__init__).
"""

from pathlib import Path

from . import runtime

# Cached status shown in the panel; refreshed by the operators / Check button.
_status = {"runtime": "not checked", "weights": "not checked"}

# Runtime probe is slow (imports torch); cache per runtime dir until changed.
_runtime_probe_cache = {}


def addon_prefs(context):
    """The extension's AddonPreferences (registered under the package name)."""
    return context.preferences.addons[__package__].preferences


def runtime_ok(runtime_dir: str) -> bool:
    """Cached runtime probe (imports torch in a subprocess - slow, cache it)."""
    if runtime_dir not in _runtime_probe_cache:
        _runtime_probe_cache[runtime_dir] = runtime.probe_runtime(
            runtime.runtime_python(Path(runtime_dir)))["ok"]
    return _runtime_probe_cache[runtime_dir]