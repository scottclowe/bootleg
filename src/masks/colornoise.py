# ColorMAE-style masking based on colored noise patterns.
# Reference: "ColorMAE: Exploring data-independent masking strategies in Masked AutoEncoders"
# https://arxiv.org/abs/2407.13036

import math
from logging import getLogger
from multiprocessing import Value

import numpy as np
import torch
import torch.distributed as dist
import torch.fft

logger = getLogger()


def generate_colored_noise_2d(shape, color="green", generator=None):
    """
    Generate 2D colored noise using FFT filtering.

    The noise "color" refers to its frequency characteristics:
    - white: flat spectrum (uniform random)
    - blue: high-frequency emphasis (f^1 scaling)
    - green: mid-frequency band (bandpass filter)
    - red/brown: low-frequency emphasis (f^-2 scaling)
    - purple/violet: high and low frequency with mid-band removed

    Parameters
    ----------
    shape : tuple of int
        Output shape (H, W).
    color : str
        Type of colored noise: "white", "blue", "green", "red", or "purple".
    generator : torch.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    torch.Tensor
        2D noise tensor of given shape, normalized to [0, 1].
    """
    H, W = shape

    # Generate white noise in frequency domain
    noise_real = torch.randn(H, W, generator=generator)
    noise_imag = torch.randn(H, W, generator=generator)

    noise_fft = torch.complex(noise_real, noise_imag)

    # Create frequency grid
    freq_y = torch.fft.fftfreq(H).reshape(-1, 1)
    freq_x = torch.fft.fftfreq(W).reshape(1, -1)
    freq_magnitude = torch.sqrt(freq_x**2 + freq_y**2)
    freq_magnitude[0, 0] = 1e-10  # Avoid division by zero at DC

    # Apply frequency-dependent filter based on noise color
    if color == "white":
        # No filtering - uniform spectrum
        filter_response = torch.ones_like(freq_magnitude)

    elif color == "blue":
        # High-frequency emphasis: f^1 scaling
        filter_response = freq_magnitude

    elif color == "green":
        # Mid-frequency bandpass filter
        # Peak around 0.25-0.35 of Nyquist frequency
        center_freq = 0.3
        bandwidth = 0.15
        filter_response = torch.exp(-((freq_magnitude - center_freq) ** 2) / (2 * bandwidth**2))

    elif color == "red" or color == "brown":
        # Low-frequency emphasis: f^-2 scaling (Brownian noise)
        filter_response = 1.0 / (freq_magnitude**2 + 0.01)

    elif color == "purple" or color == "violet":
        # High and low frequency, mid-band removed
        # Combination of high-pass and low-pass with gap in middle
        low_cutoff = 0.15
        high_cutoff = 0.4
        low_pass = torch.exp(-((freq_magnitude / low_cutoff) ** 4))
        high_pass = 1.0 - torch.exp(-((freq_magnitude / high_cutoff) ** 4))
        filter_response = low_pass + high_pass

    else:
        raise ValueError(f"Unknown noise color: {color}. Choose from: white, blue, green, red, purple")

    # Apply filter
    filtered_fft = noise_fft * filter_response

    # Transform back to spatial domain
    noise = torch.fft.ifft2(filtered_fft).real

    # Normalize to [0, 1]
    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-10)

    return noise


class MaskCollator:
    """
    Mask collator using colored noise patterns (ColorMAE-style).

    This generates masks by:
    1. Creating structured noise with specific frequency characteristics
    2. Sorting patches by noise value
    3. Keeping/masking patches based on the sorted order

    This creates more structured masks than pure random masking, with
    different spatial patterns depending on the noise color.

    Parameters
    ----------
    color : str
        Type of colored noise: "white", "blue", "green", "red", or "purple".
        Default is "green" which showed best results in ColorMAE paper.
    ratio : tuple of float
        Min and max mask-out ratio (fraction of patches to mask).
    input_size : tuple of int
        Input image size (H, W).
    patch_size : int
        Patch size for ViT.
    noise_data_path : str, optional
        Path to pre-generated noise patterns (.npz file).
        If provided, uses pre-generated patterns instead of on-the-fly generation.
    world_size : int, optional
        Number of distributed workers.
    rank : int, optional
        Rank of current worker.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        color="green",
        ratio=(0.7, 0.8),
        input_size=(224, 224),
        patch_size=16,
        noise_data_path=None,
        world_size=None,
        rank=None,
        seed=0,
    ):
        super().__init__()
        if not isinstance(input_size, tuple):
            input_size = (input_size,) * 2
        self.global_seed = seed
        self.patch_size = patch_size
        self.height, self.width = input_size[0] // patch_size, input_size[1] // patch_size
        self.color = color
        if ratio is None:
            ratio = (0.75, 0.75)  # Default to 75% masking like MAE
        elif not isinstance(ratio, (list, tuple)):
            ratio = (ratio, ratio)  # Convert single value to tuple
        self.ratio = ratio

        # Load pre-generated noise patterns if provided
        self.noise_data = None
        if noise_data_path is not None:
            try:
                data = np.load(noise_data_path)
                self.noise_data = torch.from_numpy(data[data.files[0]]).float()
                logger.info(f"Loaded {color} noise patterns from {noise_data_path}, shape: {self.noise_data.shape}")
            except Exception as e:
                logger.warning(f"Failed to load noise patterns from {noise_data_path}: {e}")
                logger.warning("Falling back to on-the-fly noise generation")

        if world_size is None:
            if dist.is_available() and dist.is_initialized():
                world_size = dist.get_world_size()
            else:
                world_size = 1
        if rank is None:
            if dist.is_available() and dist.is_initialized():
                rank = dist.get_rank()
            else:
                rank = 0
        if rank >= world_size or rank < 0:
            raise ValueError(f"Invalid rank {rank}, rank should be in the interval [0, {world_size - 1}]")
        self.world_size = world_size
        self.rank = rank
        self._epoch = Value("i", 0)  # Current epoch (shared with workers via multiprocessing)
        # Per-worker state (each worker gets its own copy after fork)
        self._worker_step = -1
        self._worker_epoch = -1

    def set_epoch(self, epoch):
        """Set the current epoch for reproducible masking across epochs."""
        self._epoch.value = epoch

    def step(self):
        """Compute a deterministic seed for this collator call.

        Uses per-worker counters and worker IDs to ensure deterministic
        batch-to-seed mapping regardless of worker execution order.
        Components are mixed with large coprime multipliers (Knuth-style)
        so that changing any single input (seed, epoch, batch, rank) by 1
        produces a vastly different output seed.
        """
        current_epoch = self._epoch.value
        if current_epoch != self._worker_epoch:
            self._worker_step = -1
            self._worker_epoch = current_epoch
        self._worker_step += 1

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
        else:
            worker_id = 0
            num_workers = 1

        batch_index = worker_id + self._worker_step * num_workers
        seed = (
            self.global_seed * 2654435761
            + current_epoch * 1640531527
            + batch_index * 3266489917
            + self.rank * 668265263
        )
        return seed % 0x1_0000_0000_0000_0000

    def _get_noise_pattern(self, generator):
        """Get a noise pattern, either from pre-loaded data or generated on-the-fly."""
        if self.noise_data is not None:
            # Sample from pre-loaded patterns with random crop and augmentation
            L = self.noise_data.shape[0]
            idx = torch.randint(L, (), generator=generator).item()
            pattern = self.noise_data[idx]

            # Random crop to patch grid size
            H_full, W_full = pattern.shape
            if H_full > self.height and W_full > self.width:
                top = torch.randint(H_full - self.height + 1, (), generator=generator).item()
                left = torch.randint(W_full - self.width + 1, (), generator=generator).item()
                pattern = pattern[top : top + self.height, left : left + self.width]
            else:
                # If pattern is smaller than needed, tile it
                repeats_h = math.ceil(self.height / H_full)
                repeats_w = math.ceil(self.width / W_full)
                pattern = pattern.repeat(repeats_h, repeats_w)[: self.height, : self.width]

            # Random horizontal/vertical flip
            if torch.rand((), generator=generator) > 0.5:
                pattern = pattern.flip(0)
            if torch.rand((), generator=generator) > 0.5:
                pattern = pattern.flip(1)
        else:
            # Generate on-the-fly
            pattern = generate_colored_noise_2d((self.height, self.width), color=self.color, generator=generator)

        return pattern

    def _generate_mask_from_noise(self, noise_pattern, mask_ratio, generator):
        """
        Generate mask indices from a noise pattern.

        Patches with higher noise values are kept (visible to encoder),
        patches with lower noise values are masked (targets for prediction).

        Parameters
        ----------
        noise_pattern : torch.Tensor
            2D noise pattern of shape (H, W).
        mask_ratio : float
            Fraction of patches to mask out.
        generator : torch.Generator
            Random number generator.

        Returns
        -------
        mask_enc : torch.Tensor
            Indices of visible patches (encoder input).
        mask_pred : torch.Tensor
            Indices of masked patches (prediction targets).
        """
        num_patches = self.height * self.width
        num_keep = int(num_patches * (1.0 - mask_ratio))

        # Flatten noise pattern
        noise_flat = noise_pattern.flatten()

        # Sort by noise value (descending - keep highest values)
        # Add small random noise to break ties
        noise_with_tiebreaker = noise_flat + 1e-6 * torch.rand(
            noise_flat.size(), dtype=noise_flat.dtype, device=noise_flat.device, generator=generator
        )
        ids_sorted = torch.argsort(noise_with_tiebreaker, descending=True)

        # Split into keep (encoder) and mask (predictor) sets
        mask_enc = ids_sorted[:num_keep]
        mask_pred = ids_sorted[num_keep:]

        # Sort indices for consistent ordering
        mask_enc = torch.sort(mask_enc).values
        mask_pred = torch.sort(mask_pred).values

        return mask_enc, mask_pred

    def __call__(self, batch):
        """
        Create encoder and predictor masks when collating images into a batch.

        Returns
        -------
        collated_batch : torch.Tensor
            Batch of images.
        collated_masks_enc : torch.Tensor
            Encoder masks (visible patches) of shape (B, 1, num_keep).
        collated_masks_pred : torch.Tensor
            Predictor masks (masked patches) of shape (B, 1, num_mask).
        """
        B = len(batch)

        collated_batch = torch.utils.data.default_collate(batch)

        g = torch.Generator()
        g.manual_seed(self.step())

        # Sample mask ratio for this batch
        ratio_min, ratio_max = self.ratio
        mask_ratio = ratio_min + torch.rand(1, generator=g).item() * (ratio_max - ratio_min)

        collated_masks_enc, collated_masks_pred = [], []

        for _ in range(B):
            # Get noise pattern (either from file or generated)
            noise_pattern = self._get_noise_pattern(g)

            # Generate masks from noise
            mask_enc, mask_pred = self._generate_mask_from_noise(noise_pattern, mask_ratio, g)

            collated_masks_enc.append([mask_enc])
            collated_masks_pred.append([mask_pred])

        collated_masks_enc = torch.utils.data.default_collate(collated_masks_enc)
        collated_masks_pred = torch.utils.data.default_collate(collated_masks_pred)

        return collated_batch, collated_masks_enc, collated_masks_pred
