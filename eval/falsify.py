"""C10: robustness tests — damage calibration clips, check quality-gate response.

For each damage type the test asks two questions:
    1. Did the quality score q drop (safe failure)?  The gate caught it.
    2. Did the state prediction change WITHOUT q dropping (real miss)?
       The model was fooled; the gate did not catch it.

Spearman ρ_D measures how tightly damage severity tracks state-change rate.
A high ρ_D means graded damage produces graded degradation, which is the
expected honest behaviour of a well-calibrated model.

Damage types applied to each clip:
    noise    AWGN at −10, 0, +10 dB SNR relative to signal power
    volume   scale by 0.1×, 0.5×, 2.0×  (quiet and clipped)
    pitch    ±2 semitones (librosa, same step size as C8)
    lowpass  2 kHz hard cut-off  (removes most speech harmonics above that)

Usage:
    python -m eval.falsify            # stub mode: fake arrays, no audio
    python -m eval.falsify --real     # real mode: waits for A7 heads.joblib

Output JSON has one key per damage type:
    {
      "noise":   {"rho_d": ..., "safe_rate": ..., "miss_rate": ...},
      "volume":  {...},
      "pitch":   {...},
      "lowpass": {...}
    }
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import stats

ROOT: Path = Path(__file__).resolve().parent.parent
OUT_PATH: Path = ROOT / "eval" / "falsify_results.json"

Q_THRESHOLD: float = 0.5


class ClipResult(NamedTuple):
    q_clean: float
    q_damaged: float
    state_clean: int
    state_damaged: int
    damage_level: float


# --- damage functions (audio → audio) -----------------------------------------


def add_noise(signal: np.ndarray, sr: int, snr_db: float) -> np.ndarray:
    """Add AWGN to signal at the requested SNR (dB). Clips to [-1, 1]."""
    rms_signal = float(np.sqrt(np.mean(signal ** 2))) or 1e-9
    rms_noise = rms_signal / (10 ** (snr_db / 20))
    noise = np.random.default_rng().normal(0, rms_noise, signal.shape).astype(signal.dtype)
    return np.clip(signal + noise, -1.0, 1.0)


def scale_volume(signal: np.ndarray, factor: float) -> np.ndarray:
    """Multiply amplitude by factor. Clips to [-1, 1]."""
    return np.clip(signal * factor, -1.0, 1.0)


def pitch_shift(signal: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
    """Shift pitch by n_steps semitones using librosa."""
    import librosa

    return librosa.effects.pitch_shift(signal.astype(np.float32), sr=sr, n_steps=n_steps)


def lowpass_filter(signal: np.ndarray, sr: int, cutoff_hz: float = 2000.0) -> np.ndarray:
    """6th-order Butterworth low-pass at cutoff_hz."""
    from scipy.signal import butter, sosfilt

    sos = butter(6, cutoff_hz / (sr / 2), btype="low", output="sos")
    return sosfilt(sos, signal).astype(signal.dtype)


# --- classify one clip --------------------------------------------------------


def classify(result: ClipResult, q_drop_threshold: float = Q_THRESHOLD) -> str:
    """'safe' if q dropped by threshold, 'miss' if state changed without q drop.

    Returns one of: 'safe', 'miss', 'unchanged'.
    """
    q_dropped = (result.q_clean - result.q_damaged) >= q_drop_threshold
    state_changed = result.state_clean != result.state_damaged
    if state_changed and q_dropped:
        return "safe"
    if state_changed and not q_dropped:
        return "miss"
    return "unchanged"


# --- aggregate over many clips ------------------------------------------------


def rho_d_and_rates(
    results: list[ClipResult],
    q_drop_threshold: float = Q_THRESHOLD,
) -> dict[str, float]:
    """Compute ρ_D, safe_rate and miss_rate from a list of ClipResult.

    ρ_D: Spearman correlation between damage_level and state change (0 or 1).
    safe_rate: fraction of clips where state changed AND q dropped.
    miss_rate: fraction of clips where state changed but q stayed high.
    """
    if not results:
        raise ValueError("need at least one clip result")
    classes = [classify(r, q_drop_threshold) for r in results]
    damage_levels = np.array([r.damage_level for r in results], dtype=float)
    changed = np.array([1.0 if c != "unchanged" else 0.0 for c in classes])
    rho, _ = stats.spearmanr(damage_levels, changed)
    rho = float(rho) if np.isfinite(rho) else 0.0
    n = len(results)
    safe_rate = sum(c == "safe" for c in classes) / n
    miss_rate = sum(c == "miss" for c in classes) / n
    return {"rho_d": round(rho, 4), "safe_rate": round(safe_rate, 4), "miss_rate": round(miss_rate, 4)}


# --- stub mode ----------------------------------------------------------------


def _stub_clip(rng: np.random.Generator, damage_level: float) -> ClipResult:
    """Fake one clip result. Worse damage → more likely to trigger state change."""
    q_clean = float(rng.uniform(0.7, 1.0))
    q_drop = damage_level * float(rng.uniform(0.3, 0.8))
    q_damaged = max(0.0, q_clean - q_drop)
    state_clean = int(rng.integers(0, 5))
    if rng.random() < damage_level * 0.6:
        state_damaged = int(rng.integers(0, 5))
    else:
        state_damaged = state_clean
    return ClipResult(q_clean=q_clean, q_damaged=q_damaged,
                      state_clean=state_clean, state_damaged=state_damaged,
                      damage_level=damage_level)


def stub_damage_type(
    damage_levels: list[float],
    n_clips: int = 10,
    seed: int = 42,
) -> dict[str, float]:
    """Run rho_d_and_rates on fake data for one damage type. Used for testing."""
    rng = np.random.default_rng(seed)
    results: list[ClipResult] = []
    for level in damage_levels:
        for _ in range(n_clips):
            results.append(_stub_clip(rng, level))
    return rho_d_and_rates(results)


def stub_all(n_clips: int = 10, seed: int = 42) -> dict[str, dict[str, float]]:
    """Stub results for all four damage types."""
    return {
        "noise": stub_damage_type([0.1, 0.5, 1.0], n_clips=n_clips, seed=seed),
        "volume": stub_damage_type([0.1, 0.5, 1.0], n_clips=n_clips, seed=seed + 1),
        "pitch": stub_damage_type([0.1, 0.5, 1.0], n_clips=n_clips, seed=seed + 2),
        "lowpass": stub_damage_type([0.1, 0.5, 1.0], n_clips=n_clips, seed=seed + 3),
    }


# --- CLI ----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.falsify")
    parser.add_argument("--real", action="store_true",
                        help="run on real audio (waits for A7 heads.joblib and calibration audio)")
    parser.add_argument("--out", default=str(OUT_PATH), help="output JSON path")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    if args.real:
        print(
            "not attempted: A7 heads.joblib and calibration audio are not available yet — "
            "run without --real to test the pipeline",
            file=sys.stderr,
        )
        return 2

    results = stub_all()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "mode": "stub"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
