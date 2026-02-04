import glob
import os
from logging import getLogger

import h5py
import numpy as np
import torch

logger = getLogger()


# s_t_x band indices (within the 13-channel s_t_x array):
#   0: S1_VV, 1: S1_VH,
#   2: S2_B2(Blue), 3: S2_B3(Green), 4: S2_B4(Red),
#   5: S2_B5, 6: S2_B6, 7: S2_B7, 8: S2_B8, 9: S2_B8A, 10: S2_B11, 11: S2_B12,
#   12: NDVI
#
# sp_x band indices (within the 16-channel sp_x array):
#   0: SRTM_elev, 1: SRTM_slope,
#   2-10: Dynamic World (9 classes),
#   11-15: WorldCereal (5 classes)

# Registry of band presets.
# Each entry maps a preset name to a dict with:
#   "s_t_x_idx": indices into the 13-ch s_t_x array (or None to skip)
#   "sp_x_idx":  indices into the 16-ch sp_x array (or None to skip)
#   "n_channels": total number of output channels
BAND_PRESETS = {
    # -- Full groups --
    "s_t_x": {
        "s_t_x_idx": list(range(13)),
        "sp_x_idx": None,
        "n_channels": 13,
    },
    "sp_x": {
        "s_t_x_idx": None,
        "sp_x_idx": list(range(16)),
        "n_channels": 16,
    },
    "s_t_x+sp_x": {
        "s_t_x_idx": list(range(13)),
        "sp_x_idx": list(range(16)),
        "n_channels": 29,
    },
    # -- S1 SAR --
    "s1": {
        "s_t_x_idx": [0, 1],
        "sp_x_idx": None,
        "n_channels": 2,
    },
    # -- S2 optical --
    "s2_rgb": {
        "s_t_x_idx": [4, 3, 2],  # B4(R), B3(G), B2(B)
        "sp_x_idx": None,
        "n_channels": 3,
    },
    "s2": {
        "s_t_x_idx": list(range(2, 12)),  # S2 B2-B12 (10 bands)
        "sp_x_idx": None,
        "n_channels": 10,
    },
    "s2+ndvi": {
        "s_t_x_idx": list(range(2, 13)),  # S2 B2-B12 + NDVI (11 bands)
        "sp_x_idx": None,
        "n_channels": 11,
    },
    # -- S1 + S2 combinations --
    "s1+s2_rgb": {
        "s_t_x_idx": [0, 1, 4, 3, 2],  # S1 VV, VH, B4(R), B3(G), B2(B)
        "sp_x_idx": None,
        "n_channels": 5,
    },
    "s1+s2": {
        "s_t_x_idx": list(range(12)),  # S1 + S2 (no NDVI)
        "sp_x_idx": None,
        "n_channels": 12,
    },
    # -- With spatial static --
    "s2_rgb+sp_x": {
        "s_t_x_idx": [4, 3, 2],
        "sp_x_idx": list(range(16)),
        "n_channels": 19,
    },
    "s2+sp_x": {
        "s_t_x_idx": list(range(2, 12)),
        "sp_x_idx": list(range(16)),
        "n_channels": 26,
    },
}


def get_galileo_n_channels(bands):
    """Return the number of output channels for a given band preset name."""
    if bands not in BAND_PRESETS:
        raise ValueError(f"Unknown Galileo band preset: {bands!r}. Available: {sorted(BAND_PRESETS.keys())}")
    return BAND_PRESETS[bands]["n_channels"]


# s_t_x indices for Sentinel-2 RGB bands: B4(Red), B3(Green), B2(Blue)
S_T_X_RGB_INDICES = [4, 3, 2]


def get_galileo_rgb_channel_indices(bands):
    """Return the positions of RGB channels within a given band preset.

    For a model pretrained on the given band preset, returns the indices into
    the model's input channels that correspond to R, G, B (Sentinel-2 B4, B3, B2).

    Returns None if the preset does not contain all three RGB bands.
    """
    if bands not in BAND_PRESETS:
        raise ValueError(f"Unknown Galileo band preset: {bands!r}. Available: {sorted(BAND_PRESETS.keys())}")
    s_t_x_idx = BAND_PRESETS[bands]["s_t_x_idx"]
    if s_t_x_idx is None:
        return None
    try:
        return [s_t_x_idx.index(i) for i in S_T_X_RGB_INDICES]
    except ValueError:
        return None


class GalileoDataset(torch.utils.data.Dataset):
    """
    Galileo satellite imagery dataset.

    Reads pre-processed h5py files containing multi-modal remote sensing data
    (Sentinel-1, Sentinel-2, NDVI, SRTM, Dynamic World, WorldCereal).

    Each h5py file contains:
    - s_t_x: (H, W, 24, 13) — S1 (VV, VH) + S2 (B2-B12) + NDVI, 24 monthly timesteps
    - sp_x: (H, W, 16) — SRTM (elev, slope) + Dynamic World (9) + WorldCereal (5)

    Parameters
    ----------
    root_path : str
        Root directory containing the dataset.
    image_folder : str
        Subfolder within root_path containing h5py files.
    bands : str
        Band preset name. See BAND_PRESETS for available options.
    transform : callable, optional
        Transform to apply to the image tensor.
    """

    # Normalization constants: (shift, div) per band
    # s_t_x bands (13): S1 VV, S1 VH, S2 B2-B11 (10 bands), NDVI
    _S_T_X_SHIFT = np.array([25.0, 25.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    _S_T_X_DIV = np.array(
        [25.0, 25.0, 10000.0, 10000.0, 10000.0, 10000.0, 10000.0, 10000.0, 10000.0, 10000.0, 10000.0, 10000.0, 1.0],
        dtype=np.float32,
    )

    # sp_x bands (16): SRTM elevation, SRTM slope, Dynamic World (9), WorldCereal (5)
    _SP_X_SHIFT = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    _SP_X_DIV = np.array(
        [2000.0, 50.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        dtype=np.float32,
    )

    def __init__(self, root_path, image_folder="h5pys_unnormed", bands="s_t_x", transform=None):
        self.data_dir = os.path.join(root_path, image_folder)
        self.h5_files = sorted(glob.glob(os.path.join(self.data_dir, "*.h5")))
        if len(self.h5_files) == 0:
            raise RuntimeError(f"No h5 files found in {self.data_dir}")

        if bands not in BAND_PRESETS:
            raise ValueError(f"Unknown Galileo band preset: {bands!r}. Available: {sorted(BAND_PRESETS.keys())}")
        self.bands = bands
        self._preset = BAND_PRESETS[bands]
        self.n_channels = self._preset["n_channels"]
        self.transform = transform

        # Pre-select normalization arrays for the chosen s_t_x indices
        s_t_x_idx = self._preset["s_t_x_idx"]
        if s_t_x_idx is not None:
            self._stx_idx = np.array(s_t_x_idx)
            self._stx_shift = self._S_T_X_SHIFT[self._stx_idx]
            self._stx_div = self._S_T_X_DIV[self._stx_idx]
        else:
            self._stx_idx = None

        sp_x_idx = self._preset["sp_x_idx"]
        if sp_x_idx is not None:
            self._spx_idx = np.array(sp_x_idx)
            self._spx_shift = self._SP_X_SHIFT[self._spx_idx]
            self._spx_div = self._SP_X_DIV[self._spx_idx]
        else:
            self._spx_idx = None

        logger.info(
            f"GalileoDataset: {len(self.h5_files)} files, bands={bands} ({self.n_channels}ch), data_dir={self.data_dir}"
        )

    def __len__(self):
        return len(self.h5_files)

    def __getitem__(self, idx):
        parts = []
        with h5py.File(self.h5_files[idx], "r") as hf:
            if self._stx_idx is not None:
                # Random timestep from 24 monthly timesteps
                t = np.random.randint(hf["s_t_x"].shape[2])
                stx = hf["s_t_x"][:, :, t, :].astype(np.float32)  # (H, W, 13)
                stx = stx[:, :, self._stx_idx]  # (H, W, n_stx)
                stx = (stx - self._stx_shift) / self._stx_div
                parts.append(stx)

            if self._spx_idx is not None:
                spx = hf["sp_x"][:].astype(np.float32)  # (H, W, 16)
                spx = spx[:, :, self._spx_idx]  # (H, W, n_spx)
                spx = (spx - self._spx_shift) / self._spx_div
                parts.append(spx)

        img = np.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]
        img = torch.from_numpy(img).permute(2, 0, 1)  # (C, H, W)
        if self.transform is not None:
            img = self.transform(img)
        return img, 0
