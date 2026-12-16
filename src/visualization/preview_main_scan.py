"""Save the main AFM scan's Amplitude2 channel as a 16-bit PNG for visual inspection.

The starter notebook uses Amplitude2 as the image the agent's patches come from,
so this preview shows what the agent "sees".
"""

import struct
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SCAN_PATH = ROOT / "dataset" / "scan_main_0000.ibw"
PREVIEW_PATH = ROOT / "dataset_preview" / "scan_main_0000_amplitude2.png"

CHANNELS = ("Height", "Amplitude1", "Amplitude2", "Phase1", "Phase2", "Frequency")

# Igor Binary Wave v5 layout (little-endian float32 data).
NPNTS_OFFSET = 76
DIMS_OFFSET = 132
DATA_OFFSET = 380


def load_ibw(path: Path) -> np.ndarray:
    """Return the wave data as an array of shape (channels, height, width)."""
    raw = path.read_bytes()
    (n_points,) = struct.unpack_from("<i", raw, NPNTS_OFFSET)
    dims = [d for d in struct.unpack_from("<4i", raw, DIMS_OFFSET) if d > 0]
    data = np.frombuffer(raw, dtype="<f4", count=n_points, offset=DATA_OFFSET)
    return np.moveaxis(data.reshape(dims, order="F"), -1, 0)


def to_uint16(image: np.ndarray) -> np.ndarray:
    """Min-max normalise to the full 16-bit range."""
    normalised = (image - image.min()) / (image.max() - image.min())
    return np.round(normalised * np.iinfo(np.uint16).max).astype(np.uint16)


def main() -> None:
    channel = load_ibw(SCAN_PATH)[CHANNELS.index("Amplitude2")].T
    PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint16(channel)).save(PREVIEW_PATH)
    print(f"Saved {PREVIEW_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
