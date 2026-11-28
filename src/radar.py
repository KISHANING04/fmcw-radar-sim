"""
FMCW radar signal chain: simulation -> range FFT -> Doppler FFT -> 2D CA-CFAR -> detections.

Parameters default to a typical 77 GHz automotive short-range radar.
"""

from dataclasses import dataclass
import numpy as np
from scipy.signal import convolve2d

C = 3e8  # speed of light [m/s]


@dataclass
class RadarConfig:
    fc: float = 77e9          # carrier frequency [Hz]
    bandwidth: float = 300e6  # chirp bandwidth [Hz]
    t_chirp: float = 40e-6    # chirp duration [s]
    n_samples: int = 256      # ADC samples per chirp (fast time)
    n_chirps: int = 128       # chirps per frame (slow time)
    noise_std: float = 1.0    # complex noise standard deviation

    @property
    def wavelength(self):
        return C / self.fc

    @property
    def slope(self):                       # S = B / Tc  [Hz/s]
        return self.bandwidth / self.t_chirp

    @property
    def fs(self):                          # ADC sample rate
        return self.n_samples / self.t_chirp

    @property
    def range_res(self):                   # dR = c / 2B
        return C / (2 * self.bandwidth)

    @property
    def max_range(self):                   # complex (IQ) sampling
        return self.fs * C / (2 * self.slope)

    @property
    def vel_res(self):                     # dv = lambda / (2 N Tc)
        return self.wavelength / (2 * self.n_chirps * self.t_chirp)

    @property
    def max_vel(self):                     # +/- lambda / (4 Tc)
        return self.wavelength / (4 * self.t_chirp)

    def range_axis(self):
        return np.arange(self.n_samples) * self.range_res

    def vel_axis(self):
        return (np.arange(self.n_chirps) - self.n_chirps // 2) * self.vel_res


@dataclass
class Target:
    range_m: float
    velocity_mps: float      # positive = moving away from radar
    snr_db: float = 20.0     # per-sample SNR before FFT gain
    name: str = ""


def simulate_beat_signal(cfg: RadarConfig, targets, rng=None):
    """Complex IF (beat) signal, shape (n_chirps, n_samples)."""
    rng = np.random.default_rng(rng)
    t = np.arange(cfg.n_samples) / cfg.fs            # fast time
    n = np.arange(cfg.n_chirps)[:, None]             # slow time index
    x = np.zeros((cfg.n_chirps, cfg.n_samples), dtype=complex)

    for tg in targets:
        amp = cfg.noise_std * 10 ** (tg.snr_db / 20)
        r_n = tg.range_m + tg.velocity_mps * n * cfg.t_chirp   # range per chirp
        f_beat = 2 * cfg.slope * r_n / C
        phase = 4 * np.pi * r_n / cfg.wavelength
        x += amp * np.exp(1j * (2 * np.pi * f_beat * t + phase))

    noise = (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
    return x + cfg.noise_std / np.sqrt(2) * noise


def range_doppler_map(x):
    """Windowed 2D FFT. Returns power map (n_chirps, n_samples), Doppler centred."""
    n_chirps, n_samples = x.shape
    win = np.outer(np.hanning(n_chirps), np.hanning(n_samples))
    rd = np.fft.fft(x * win, axis=1)                         # range FFT
    rd = np.fft.fftshift(np.fft.fft(rd, axis=0), axes=0)     # Doppler FFT
    return np.abs(rd) ** 2


def ca_cfar_2d(power, guard=(2, 2), train=(8, 4), pfa=1e-6):
    """
    2D cell-averaging CFAR.
    guard/train = (doppler cells, range cells) on each side of the cell under test.
    Returns boolean detection mask and threshold map.
    """
    gd, gr = guard
    td, tr = train
    outer = np.ones((2 * (gd + td) + 1, 2 * (gr + tr) + 1))
    inner = np.zeros_like(outer)
    inner[td:td + 2 * gd + 1, tr:tr + 2 * gr + 1] = 1
    kernel = outer - inner
    n_train = kernel.sum()

    noise = convolve2d(power, kernel, mode="same", boundary="wrap") / n_train
    alpha = n_train * (pfa ** (-1 / n_train) - 1)            # CA-CFAR scaling
    threshold = alpha * noise
    return power > threshold, threshold


def extract_detections(power, mask, cfg: RadarConfig):
    """Keep only local maxima (3x3) among CFAR hits -> one detection per target."""
    padded = np.pad(power, 1, mode="wrap")
    neigh_max = np.max(
        [padded[1 + dy:1 + dy + power.shape[0], 1 + dx:1 + dx + power.shape[1]]
         for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
    peaks = mask & (power >= neigh_max)

    r_ax, v_ax = cfg.range_axis(), cfg.vel_axis()
    dets = []
    for d, r in zip(*np.nonzero(peaks)):
        dets.append({"range_m": r_ax[r], "velocity_mps": v_ax[d],
                     "power_db": 10 * np.log10(power[d, r])})
    return sorted(dets, key=lambda k: k["range_m"])


def process_frame(cfg, targets, rng=None, **cfar_kwargs):
    x = simulate_beat_signal(cfg, targets, rng)
    power = range_doppler_map(x)
    mask, thr = ca_cfar_2d(power, **cfar_kwargs)
    return power, mask, extract_detections(power, mask, cfg)
