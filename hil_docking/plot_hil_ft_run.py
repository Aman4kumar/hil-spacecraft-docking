#!/usr/bin/env python3
"""Plot one docking run (log.csv + summary.json from impedance_control*.py) around seating:
model wrist F/T, probe tip depth, speeds, deflections. t = 0 at seating (capture).

  python3 plot_hil_ft_run.py ~/hil_docking_logs/<run> [--before 30] [--after 15]
Writes <run>/hil_ft_plot.png (never overwrites; adds a number).
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--before", type=float, default=30.0)
ap.add_argument("--after", type=float, default=15.0)
a = ap.parse_args()
s = json.loads((a.run / "summary.json").read_text())
p, r = s["params"], s["summary"]
rows = list(csv.DictReader((a.run / "log.csv").open()))
c = {k: np.array([float(x[k]) for x in rows]) for k in rows[0]}
tc = r["capture_time_s"] if r.get("captured") else c["t"][-1]
t = c["t"] - tc
m = (t >= -a.before) & (t <= a.after)

fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
ax[0].plot(t[m], c["ft_Fx"][m], lw=1.2, label="Fx (axial)")
ax[0].plot(t[m], c["ft_Fz"][m], lw=1.0, label="Fz (lateral)")
ax[0].set_ylabel("force [N]"); ax[0].set_title("Model wrist F/T sensor", loc="left", fontsize=10, fontweight="bold")
k = int(np.argmax(np.abs(c["ft_Fx"]) * m))
ax[0].annotate(f"{abs(c['ft_Fx'][k]):.1f} N impact (100 Hz log)", (t[k], c["ft_Fx"][k]), xytext=(10, 0),
               textcoords="offset points", fontsize=8)
ax[1].plot(t[m], c["tip_depth_m"][m] * 1e3, lw=1.2)
ax[1].set_ylabel("depth [mm]"); ax[1].set_title("Probe tip depth in drogue", loc="left", fontsize=10, fontweight="bold")
ax[2].plot(t[m], c["speed_target"][m] * 1e3, lw=1.2, label="target")
ax[2].plot(t[m], c["speed_base"][m] * 1e3, lw=1.0, label="chaser base")
ax[2].set_ylabel("speed [mm/s]"); ax[2].set_title("Speed", loc="left", fontsize=10, fontweight="bold")
ax[3].plot(t[m], np.abs(c["ee_defl_x"][m]) * 1e3, lw=1.2, label="end-effector deflection")
ax[3].plot(t[m], c["base_disp"][m] * 1e3, lw=1.0, label="chaser base displacement")
ax[3].set_ylabel("[mm]"); ax[3].set_title("Deflection", loc="left", fontsize=10, fontweight="bold")
ax[3].set_xlabel("time from seating [s]")
for x in ax:
    x.axvline(0, color="k", ls="--", lw=0.8); x.grid(alpha=0.3)
    if x.get_legend_handles_labels()[0]:
        x.legend(fontsize=8, loc="upper left")
fig.suptitle(f"{p['controller_mode']} control, {p['drive_mode']} drive, target {p['target_mass']:g} kg, "
             f"seating {r['capture_rel_speed'] * 1e3:.0f} mm/s, captured={r['captured']}", fontsize=10)
fig.tight_layout()
out = a.run / "hil_ft_plot.png"
n = 2
while out.exists():
    out = a.run / f"hil_ft_plot_{n}.png"; n += 1
fig.savefig(out, dpi=150)
print(out)
