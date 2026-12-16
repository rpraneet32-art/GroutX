"""Work unit 2.2: heads. One Row per second from the frozen encoder.

The order is fixed, and consent comes first:

    1. consent check: no CONFIRMED answer means zero rows
    2. ingest: 4 s windows on a 1 s hop
    3. encoder: one 1024-d unit vector per window
    4. heads: arousal, valence, state, d, u, r
    5. q: taken from groutx.quality (1.3), never recomputed here

When ``models/heads.joblib`` exists, ``RealRows`` loads the trained heads from
A7 for ``arousal``, ``valence``, ``state``, and raw ``d`` (``P(state == 0)``),
and applies ``models/d_calibrator.joblib`` only when its source matches.
When no heads file is loaded, it falls back to seeded unit-scale vectors
for plumbing and consent-gate tests; ``u`` and ``r`` still use those vectors.

    from groutx.heads import RealRows
    table = RealRows(consent_response="CONFIRMED").rows_from_file("call.wav")
"""

from __future__ import annotations

import numpy as np
import soundfile as sf

from . import audio
from .consent import suppress_score_if_needed
from .encoder import load as load_encoder
from .quality import quality_per_second
from .schema import Row, State, row_problems

DEFAULT_LAYERS: int = 2  # provisional; 2.3 picks the shipped number
SEED: int = 22
DIM: int = 1024  # XLS-R 300M hidden size
# Which score raw d came from, so a calibrator is used only on its own score.
SCORE_SOURCE_RANDOM: str = "random-d"
SCORE_SOURCE_HEADS: str = "state0-prob"


def _sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-z)))


def _state_for(d: float) -> State:
    """The same cut points the stub uses, so both sources agree on a state."""
    if d >= 0.66:
        return State.DISTRESSED
    if d >= 0.50:
        return State.RESIGNED
    if d >= 0.34:
        return State.ANXIOUS
    if d >= 0.18:
        return State.COOPERATIVE
    return State.NEUTRAL


def _weights(seed: int = SEED) -> dict[str, np.ndarray]:
    """Five fixed unit-scale vectors, one per head. Not trained."""
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(DIM)
    return {
        name: rng.normal(0.0, scale, DIM).astype(np.float32)
        for name in ("arousal", "valence", "d", "u", "r")
    }


def _n_rows(seconds: float) -> int:
    """1 + whole seconds - 4, the same count as the stub. Never below 0."""
    return max(1 + int(seconds) - int(audio.WINDOW_S), 0)


class RealRows:
    """The real row source. Same method as StubRows, so the swap is one line."""

    def __init__(
        self,
        consent_response: str = "",
        layers: int | None = DEFAULT_LAYERS,
        seed: int = SEED,
        calibrator_path: str | None = "auto",
        heads_path: str | None = "auto",
    ) -> None:
        self.consent_response = consent_response
        self.layers = layers
        self.seed = seed
        # The trained heads from A7. When the file exists, real rows use it for
        # arousal, valence and state, and raw d is its P(state == distressed).
        self.heads = None
        if heads_path == "auto":
            from .train import HEADS_PATH, Heads
            if HEADS_PATH.is_file():
                self.heads = Heads.load(HEADS_PATH)
        elif heads_path is not None:
            from .train import Heads
            self.heads = Heads.load(heads_path)
        if self.heads is not None and isinstance(self.heads.encoder_layers, int):
            self.layers = int(self.heads.encoder_layers)
        # A9: apply models/d_calibrator.joblib to raw d when it exists and it
        # was fitted on the same score. A calibrator for another score is not used.
        self.calibrator = None
        if calibrator_path == "auto":
            from .isotonic import D_CALIBRATOR_PATH, DCalibrator
            if D_CALIBRATOR_PATH.is_file():
                self.calibrator = DCalibrator.load(D_CALIBRATOR_PATH)
        elif calibrator_path is not None:
            from .isotonic import DCalibrator
            self.calibrator = DCalibrator.load(calibrator_path)
        if self.calibrator is not None:
            wanted = SCORE_SOURCE_HEADS if self.heads is not None else SCORE_SOURCE_RANDOM
            if self.calibrator.source != wanted:
                self.calibrator = None

    def rows_from_file(self, path: str) -> list[Row]:
        """One row per 4 s window on a 1 s hop: 177 rows for 180 s."""
        seconds = sf.info(str(path)).duration
        n = _n_rows(seconds)

        # Consent is checked first. No consent means no rows at all, so no
        # score can exist: this matches decision B8 and the Round 1 promise.
        proceed, _ = suppress_score_if_needed(self.consent_response)
        if not proceed:
            return []
        if n == 0:
            return []

        clip = audio.ingest(str(path))
        vectors = load_encoder(self.layers).encode_many(
            clip.windows, sr=audio.SAMPLE_RATE
        )

        # q comes from 1.3. Heads only place it in the row.
        x, sr = audio.read_mono(str(path))
        q = quality_per_second(audio.resample(x, sr))

        w = _weights(self.seed)
        predictions = None
        proba = None
        proba_col = 0
        if self.heads is not None:
            predictions = self.heads.predict(vectors)
            proba = np.asarray(self.heads.state.predict_proba(vectors), dtype=float)
            proba_col = [int(c) for c in self.heads.state.classes_].index(0)
        out: list[Row] = []
        for i, vector in enumerate(vectors):
            z = {name: float(np.dot(vector, w[name])) for name in w}
            if predictions is None:
                raw_d = _sigmoid(z["d"])
                arousal = round(float(np.tanh(z["arousal"])), 6)
                valence = round(float(np.tanh(z["valence"])), 6)
                state = None
            else:
                raw_d = float(proba[i, proba_col])
                arousal = round(float(predictions.arousal[i]), 6)
                valence = round(float(predictions.valence[i]), 6)
                state = int(predictions.state[i])
            d = raw_d
            if self.calibrator is not None:
                d = float(self.calibrator.predict(np.array([raw_d]))[0])
            if state is None:
                state = int(_state_for(d))
            row = Row(
                t=float(i),
                arousal=arousal,
                valence=valence,
                state=state,
                d=round(d, 6),
                q=round(float(q[i]) if i < q.size else 0.0, 6),
                # u and r have no trained model yet. They keep the seeded
                # vectors so the row stays complete; the gate does not read them.
                u=round(_sigmoid(z["u"]), 6),
                r=round(_sigmoid(z["r"]), 6),
            )
            problems = row_problems(row)
            if problems:  # heads never hand out a bad row
                raise ValueError(f"heads made a bad row at t={row.t}: {problems}")
            out.append(row)
        return out
