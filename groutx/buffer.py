"""30-second retention buffer (module 1.4).

Round 1 promise: "Thirty seconds buffered, raw audio deleted."
The buffer holds at most the last 30 s of audio. Older samples fall off
and are gone. Nothing here ever writes audio to disk.
"""
from collections import deque

import numpy as np

SR = 8000          # samples per second (phone quality)
SECONDS = 30       # how much audio we are allowed to keep


class AudioBuffer:
    """Holds only the last 30 s of audio; older samples fall off and are gone."""

    def __init__(self, seconds=SECONDS, sr=SR):
        self.sr = sr
        self.max_samples = seconds * sr
        self.buf = deque(maxlen=self.max_samples)

    def push(self, chunk):
        """Add new audio. If the buffer is full, the oldest samples drop out."""
        self.buf.extend(np.asarray(chunk, dtype=np.float32).ravel())

    def last(self, seconds):
        """Return the most recent `seconds` of audio (or less, early in a call)."""
        n = int(seconds * self.sr)
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        return np.array(list(self.buf)[-n:], dtype=np.float32)

    def clear(self):
        """End of call: delete all remaining audio."""
        self.buf.clear()

    def __len__(self):
        return len(self.buf)