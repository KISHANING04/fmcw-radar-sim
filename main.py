"""Run an automotive scenario and plot the range-Doppler map with CFAR detections."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.radar import RadarConfig, Target, process_frame

SCENARIO = [
    Target(12.0, 1.5, snr_db=5, name="pedestrian"),
    Target(20.0, -10.0, snr_db=15, name="oncoming car"),
    Target(30.0, 0.0, snr_db=12, name="parked car"),
    Target(45.0, 5.0, snr_db=18, name="truck ahead"),
]


def main():
    cfg = RadarConfig()
    print("Radar parameters")
    print(f"  range resolution : {cfg.range_res:.2f} m   (max {cfg.max_range:.0f} m)")
    print(f"  velocity res.    : {cfg.vel_res:.2f} m/s (max +/-{cfg.max_vel:.1f} m/s)\n")

    power, mask, dets = process_frame(cfg, SCENARIO, rng=0)

    print(f"{'target':<14}{'true R':>8}{'true v':>8}{'est R':>8}{'est v':>8}")
    for tg in SCENARIO:
        best = min(dets, key=lambda d: abs(d["range_m"] - tg.range_m)
                   + abs(d["velocity_mps"] - tg.velocity_mps))
        print(f"{tg.name:<14}{tg.range_m:8.1f}{tg.velocity_mps:8.1f}"
              f"{best['range_m']:8.2f}{best['velocity_mps']:8.2f}")
    print(f"\nTotal detections: {len(dets)} (targets: {len(SCENARIO)})")

    # ---- plot ----
    p_db = 10 * np.log10(power / power.max())
    r_ax, v_ax = cfg.range_axis(), cfg.vel_axis()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(p_db, aspect="auto", origin="lower", cmap="viridis",
                   extent=[r_ax[0], r_ax[-1], v_ax[0], v_ax[-1]], vmin=-60, vmax=0)
    for d in dets:
        ax.plot(d["range_m"], d["velocity_mps"], "o", mfc="none", mec="red", ms=12, mew=1.5)
    for tg in SCENARIO:
        ax.annotate(tg.name, (tg.range_m, tg.velocity_mps), xytext=(6, 8),
                    textcoords="offset points", color="white", fontsize=9)
    ax.set_xlim(0, 60)
    ax.set_xlabel("Range [m]")
    ax.set_ylabel("Radial velocity [m/s]  (+ = moving away)")
    ax.set_title("FMCW range-Doppler map with 2D CA-CFAR detections (red)")
    fig.colorbar(im, label="Power [dB, normalised]")
    fig.tight_layout()
    fig.savefig("docs/range_doppler.png", dpi=130)
    print("Saved docs/range_doppler.png")


if __name__ == "__main__":
    main()
