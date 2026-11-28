# FMCW Radar Simulator — Range-Doppler Processing with 2D CA-CFAR

A compact Python implementation of the signal-processing chain used in 77 GHz automotive radar:
**beat-signal simulation → range FFT → Doppler FFT → 2D CA-CFAR detection → target list**.

![Range-Doppler map](docs/range_doppler.png)

## Signal chain

| Stage | What it does |
|---|---|
| Beat signal | Mixed TX/RX signal per chirp: tone at `f_b = 2·S·R / c`, phase rotating chirp-to-chirp with velocity |
| Range FFT | FFT over fast time (samples within a chirp) → range bins |
| Doppler FFT | FFT over slow time (across chirps) → velocity bins |
| Windowing | 2D Hann window to suppress sidelobes |
| CA-CFAR | Adaptive threshold from averaged training cells around each cell under test, at constant false-alarm rate |
| Peak extraction | 3×3 local-maximum filter → one detection per target |

## Radar parameters (default)

| Parameter | Value | Formula |
|---|---|---|
| Carrier | 77 GHz | |
| Bandwidth | 300 MHz | |
| Chirp time | 40 µs | |
| Samples × chirps | 256 × 128 | |
| Range resolution | 0.50 m | `c / 2B` |
| Max range | 128 m | `fs·c / 2S` (IQ sampling) |
| Velocity resolution | 0.38 m/s | `λ / (2·N·Tc)` |
| Max velocity | ±24.4 m/s | `λ / (4·Tc)` |

## Results

| Target | True R [m] | True v [m/s] | Est. R [m] | Est. v [m/s] |
|---|---|---|---|---|
| Pedestrian (5 dB SNR) | 12.0 | 1.5 | 12.00 | 1.52 |
| Oncoming car | 20.0 | -10.0 | 20.00 | -9.89 |
| Parked car | 30.0 | 0.0 | 30.00 | 0.00 |
| Truck ahead | 45.0 | 5.0 | 45.00 | 4.95 |

All targets detected within one resolution cell, with no false alarms at `Pfa = 1e-6`.

## Usage

```bash
pip install -r requirements.txt
python main.py          # runs the scenario, saves docs/range_doppler.png
python -m pytest        # unit tests
doxygen Doxyfile        # API docs -> docs/doxygen/html/index.html
```

Define your own scenario in `main.py`:

```python
from src.radar import RadarConfig, Target, process_frame
power, mask, detections = process_frame(RadarConfig(), [Target(25.0, -8.0, snr_db=10)])
```

## Project structure

```
src/radar.py        signal model, FFT processing, CA-CFAR, detection extraction
main.py             demo scenario + plot
tests/test_radar.py resolution formulas, single-target accuracy, false-alarm rate, CFAR
```

## Possible extensions
- Angle estimation with a virtual antenna array (MIMO, angle FFT)
- OS-CFAR for better performance in multi-target / clutter scenes
- Fixed-point (Q15) implementation of the FFT + CFAR for an MCU/DSP target
- Kalman-filter tracking across frames

## License
MIT
