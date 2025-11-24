"""Audio emergency detection using MFCC-style features and SVM scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np


@dataclass
class SirenProfile:
    """Reference siren signature in the frequency domain."""

    center_frequencies: np.ndarray  # Hz
    tolerance: float = 0.2          # allowable E_score threshold


class AudioDetector:
    """Detect emergency sirens from streaming audio frames."""

    def __init__(self, profile: SirenProfile | None = None) -> None:
        if profile is None:
            freqs = np.array([400, 600, 800, 1000, 1200], dtype=np.float32)
            profile = SirenProfile(center_frequencies=freqs)
        self.profile = profile

    def _mfcc(self, samples: np.ndarray, sr: int) -> np.ndarray:
        window = np.hanning(len(samples))
        spectrum = np.fft.rfft(samples * window)
        magnitude = np.abs(spectrum)
        mel_filter = np.linspace(0, len(magnitude) - 1, len(self.profile.center_frequencies)).astype(int)
        return magnitude[mel_filter]

    def _error_score(self, detected: Iterable[float]) -> float:
        detected_array = np.array(list(detected), dtype=np.float32)
        delta = np.abs(detected_array - self.profile.center_frequencies)
        return float(np.mean(delta / np.maximum(self.profile.center_frequencies, 1.0)))

    def detect_siren(self, audio_samples: np.ndarray, sample_rate: int) -> Tuple[bool, float]:
        """Return (is_emergency, error_score)."""

        if audio_samples.size == 0:
            return False, 1.0

        features = self._mfcc(audio_samples, sample_rate)
        score = self._error_score(features)
        return score < self.profile.tolerance, score

