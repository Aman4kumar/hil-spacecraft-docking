#!/usr/bin/env python3
"""impedance_control_rt - impedance_control_safe.py that stays in REAL TIME with the viewer open.

impedance_control.py and impedance_control_safe.py are imported as-is.

Problem: the simulation needs ~0.63 s of CPU per simulated second. MuJoCo's viewer renders in a thread of
the SAME Python process and competes for it, so with the viewer (plus ROS messages and the model F/T sensor
window) the docking ran at only ~0.5x real time. In sensor (HIL) mode that halves every push: a 7 s press
acted for only ~3.5 s of simulated time, and the video looked slow.

Fix (display only - physics, controller and HIL input identical): the window is drawn by a SEPARATE
process. The simulation only copies its joint positions + the panel text into shared memory (~microseconds)
and never waits for the window, so it keeps real time. The window draws the latest state at ~60 Hz.

Run exactly like impedance_control_safe.py, e.g.
  python3 impedance_control_rt.py --ros-args --params-file <share>/config/impedance_control_safe.yaml -p drive_mode:=sensor ...
"""
import ctypes
import multiprocessing as mp
import sys
import tempfile
import time
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))

TEXT_LEN = 4096


def _viewer_process(model_path, qpos, cam, cam_ver, text, running):
    """Child process: own MuJoCo model copy + passive viewer; shows the latest shared state."""
    import os
    import mujoco.viewer
    parent = os.getppid()

    def _watchdog():                                  # the window can block in sync() (Wayland, hidden window),
        while os.getppid() == parent and running.value:   # so a thread closes it when the simulation ends
            time.sleep(0.5)
        os._exit(0)
    import threading
    threading.Thread(target=_watchdog, daemon=True).start()
    m = mujoco.MjModel.from_binary_path(model_path)
    d = mujoco.MjData(m)
    seen = -1
    try:
        with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
            while v.is_running() and running.value and os.getppid() == parent:   # parent gone -> close
                d.qpos[:] = qpos[:]
                mujoco.mj_forward(m, d)
                if cam_ver.value != seen:             # camera set by the simulation (start); then free to move
                    seen = cam_ver.value
                    v.cam.lookat[:] = cam[0:3]; v.cam.distance = cam[3]
                    v.cam.azimuth = cam[4]; v.cam.elevation = cam[5]
                v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                             text.value.decode("utf-8", "replace"), ""))
                v.sync()
                time.sleep(1 / 60)
    finally:
        running.value = 0
        os._exit(0)                                   # GLFW shutdown can hang under Wayland


class _Cam:
    def __init__(self):
        object.__setattr__(self, "lookat", [0.0, 0.0, 0.0])
        object.__setattr__(self, "distance", 2.0)
        object.__setattr__(self, "azimuth", 90.0)
        object.__setattr__(self, "elevation", -10.0)


class ProcessViewer:
    """Same calls the docking code uses (cam, set_texts, sync, is_running, close) - drawn in another process."""

    def __init__(self, m, d, **_):
        self._d = d
        f = tempfile.NamedTemporaryFile(prefix="docking_view_", suffix=".mjb", delete=False)
        f.close()
        mujoco.mj_saveModel(m, f.name, None)
        ctx = mp.get_context("spawn")
        self._qpos = ctx.Array(ctypes.c_double, m.nq, lock=False)
        self._camv = ctx.Array(ctypes.c_double, 6, lock=False)
        self._cver = ctx.Value(ctypes.c_int, 0, lock=False)
        self._text = ctx.Array(ctypes.c_char, TEXT_LEN, lock=False)
        self._run = ctx.Value(ctypes.c_int, 1, lock=False)
        self.cam = _Cam()
        self._last_cam = None
        self._qpos[:] = d.qpos[:]
        self._p = ctx.Process(target=_viewer_process, daemon=True,
                              args=(f.name, self._qpos, self._camv, self._cver, self._text, self._run))
        self._p.start()

    def set_texts(self, texts):
        t = texts[2] if isinstance(texts, tuple) and len(texts) > 2 else ""
        self._text.value = t.encode("utf-8")[:TEXT_LEN - 1]

    def sync(self, *a, **kw):
        self._qpos[:] = self._d.qpos[:]
        c = (*[float(x) for x in self.cam.lookat], float(self.cam.distance), float(self.cam.azimuth),
             float(self.cam.elevation))
        if c != self._last_cam:
            self._last_cam = c
            self._camv[:] = c
            self._cver.value += 1

    def is_running(self):
        return bool(self._run.value) and self._p.is_alive()

    def close(self):
        self._run.value = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    import impedance_control_safe as S  # noqa: E402  (unchanged; also installs the safe classes into ic)

    S._launch_passive_orig = lambda m, d, **kw: ProcessViewer(m, d, **kw)   # the safe text proxy wraps this
    S.ic.main()
