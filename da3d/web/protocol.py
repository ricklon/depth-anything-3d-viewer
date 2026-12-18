"""Binary depth message sent to the browser after each frame.

A 32-byte little-endian header is followed by one uint16 per pixel. Zero marks an
invalid pixel; any other value q decodes to low + (q - 1) / 65534 * (high - low).
"""

import struct

import numpy as np

from da3d.estimators import DepthPrediction

MAGIC = b"DA3D"
HEADER = struct.Struct("<4sHHffffII")
FLAG_METRIC = 1


def encode_depth(prediction: DepthPrediction, infer_ms: float, sequence: int) -> bytes:
    depth = prediction.depth
    valid = prediction.valid_mask & np.isfinite(depth)
    low = high = median = 0.0
    quantized = np.zeros(depth.shape, dtype="<u2")
    if valid.any():
        values = depth[valid]
        low, high, median = float(values.min()), float(values.max()), float(np.median(values))
        span = high - low
        scaled = (values - low) / span if span > 0 else np.zeros_like(values)
        quantized[valid] = np.round(scaled * 65534).astype("<u2") + 1

    height, width = depth.shape
    flags = FLAG_METRIC if prediction.is_metric else 0
    header = HEADER.pack(MAGIC, width, height, low, high, median, infer_ms, flags, sequence)
    return header + quantized.tobytes()
