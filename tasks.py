"""Background-task plumbing: worker thread + queue + bpy.app.timers pump.

Blocking work (network, disk, subprocesses) runs on a daemon worker thread;
progress and results flow through a queue.Queue; a bpy.app.timers callback
drains the queue and performs ALL Blender data access on the main thread -
timer callbacks are the only safe place to touch bpy properties outside
operators. Cancellation is cooperative: the worker checks a
threading.Event between work units (a thread cannot be safely force-killed);
subprocess-owning code terminates its child (see runtime.run_capture's
cancel_event / Cancelled).

One task runs at a time; start() refuses while a worker is alive.
"""

import queue
import threading
import time

import bpy

from . import runtime

_events = queue.Queue()
_cancel = threading.Event()
_worker = None
_task_name = ""
_finish = None
_last = None  # terminal event ("done"/"cancelled"/"error", payload) of the last task


def trace(message):
    # Also append to a log file: on GUI Blender stdout is only visible while
    # the system console is open, and startup lines printed before it is
    # opened are lost. The file is the reliable trail. (Lives here because
    # worker-thread terminal events need it too; __init__ imports it back.)
    line = f"[singleview] {message}"
    print(line, flush=True)
    try:
        log = runtime.appdata_dir() / "singleview.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n")
    except OSError:
        pass  # tracing must never break the caller


def busy() -> bool:
    """True while a worker thread is alive."""
    return _worker is not None and _worker.is_alive()


def last():
    """Terminal event of the most recent task, or None (tests inspect this)."""
    return _last


def cancel():
    """Cooperative cancel: the worker notices between work units."""
    _cancel.set()


def abort():
    """Shut the plumbing down (extension unregister): cancel + stop timer."""
    _cancel.set()
    if bpy.app.timers.is_registered(pump):
        bpy.app.timers.unregister(pump)


def start(name: str, work, finish=None) -> bool:
    """Run work(report, cancel_event) on a daemon thread. False when busy.

    work() must never touch bpy: it reports progress with
    report(fraction_or_None, text) and returns whatever finish() needs.
    finish(payload) runs on the MAIN thread (driven by pump) and applies the
    result to Blender data; its return value becomes the final status line.
    Raise runtime.Cancelled from work() to end the task "cancelled".
    """
    global _worker, _task_name, _finish, _last
    if busy():
        return False
    # Drop stale events: a progress-creep tick can be queued AFTER the
    # previous task's terminal event (the pump stops there), and would
    # otherwise surface as a stale status line on the next task.
    while True:
        try:
            _events.get_nowait()
        except queue.Empty:
            break
    _cancel.clear()
    _last = None
    _finish = finish
    _task_name = name
    wm = bpy.context.window_manager
    wm.singleview_task_running = True
    wm.singleview_task_status = "Starting…"
    wm.singleview_task_progress = 0.0

    def report(fraction, text):
        _events.put(("progress", fraction, text))

    def worker_main():
        t0 = time.perf_counter()
        try:
            payload = work(report, _cancel)
        except runtime.Cancelled:
            _events.put(("cancelled", "Cancelled by user"))
            trace(f"{name}: cancelled by user after {time.perf_counter() - t0:.1f}s")
        except Exception as err:
            _events.put(("error", f"{name} failed after "
                                  f"{time.perf_counter() - t0:.1f}s: {err}"))
            trace(f"{name} FAILED: {err}")
        else:
            _events.put(("done", payload))

    _worker = threading.Thread(target=worker_main, daemon=True,
                               name=f"singleview:{name}")
    _worker.start()
    # The pump self-unregisters on its terminal event; guard against a
    # duplicate registration when a new task starts before the old pump fired.
    if bpy.app.timers.is_registered(pump):
        bpy.app.timers.unregister(pump)
    bpy.app.timers.register(pump, first_interval=0.1)
    return True


def pump():
    """Timer callback - the ONLY other place besides operators that touches
    bpy. Drains the queue on the main thread; returns 0.1 to poll again,
    None to stop once the task reached a terminal state."""
    global _last
    wm = bpy.context.window_manager
    while True:
        try:
            event = _events.get_nowait()
        except queue.Empty:
            break
        kind = event[0]
        if kind == "progress":
            fraction, text = event[1], event[2]
            if fraction is not None:
                wm.singleview_task_progress = fraction
            wm.singleview_task_status = text
            continue
        _last = event
        wm.singleview_task_running = False
        if kind == "done":
            wm.singleview_task_progress = 1.0
            try:
                status = _finish(event[1]) if _finish else None
            except Exception as err:
                # A failing apply must not strand the timer/properties.
                trace(f"{_task_name}: apply failed: {err}")
                status = f"Error applying result: {err}"
            if not status and isinstance(event[1], str):
                status = event[1]
            wm.singleview_task_status = status or "Done"
        else:
            wm.singleview_task_progress = 0.0
            wm.singleview_task_status = (event[1] if kind == "cancelled"
                                             else f"Error: {event[1]}")
        return None
    return 0.1