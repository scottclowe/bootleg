"""
CyclicMask masking strategy from Franca.

Block-based masking with circular shifts to overcome spatial position bias.
Reference: https://github.com/valeoai/Franca (arXiv:2507.14137)
"""

import math
from multiprocessing import Value

import torch
import torch.distributed as dist


class MaskCollator:
    """
    Mask collator using CyclicMask strategy (Franca-style).

    Generates block masks with circular shifts to eliminate spatial bias.

    Parameters
    ----------
    input_size : tuple of int
        Input image size (H, W).
    patch_size : int
        Patch size for ViT.
    mask_ratio : tuple of float
        Min and max mask-out ratio (fraction of patches to mask).
    aspect_ratio : tuple of float
        Min and max aspect ratio for blocks.
    log_uniform_aspect_ratio : bool
        If True, sample aspect ratio log-uniformly.
    use_inverse_block : bool
        If True: block=masked (predictor target), complement=visible (encoder context).
        If False: block=visible (encoder), complement=masked (predictor).
    roll : bool
        Enable circular shifts (key CyclicMask feature).
    world_size : int, optional
        Number of distributed workers.
    rank : int, optional
        Rank of current worker.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        input_size=(224, 224),
        patch_size=16,
        mask_ratio=(0.7, 0.8),
        aspect_ratio=(0.5, 2.0),
        log_uniform_aspect_ratio=True,
        use_inverse_block=True,
        roll=True,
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
        self.num_patches = self.height * self.width
        self.mask_ratio = mask_ratio
        self.aspect_ratio = aspect_ratio
        self.log_uniform_aspect_ratio = log_uniform_aspect_ratio
        self.use_inverse_block = use_inverse_block
        self.roll = roll
        if world_size is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            world_size = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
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

    def _sample_block_size(self, generator, num_masked_patches):
        """
        Sample block dimensions for the batch.

        Parameters
        ----------
        generator : torch.Generator
            Random number generator for reproducibility.
        num_masked_patches : int
            Target number of patches to mask.

        Returns
        -------
        h : int
            Block height in patches.
        w : int
            Block width in patches.
        """
        ar_min, ar_max = self.aspect_ratio

        # Sample aspect ratio (optionally log-uniform)
        if self.log_uniform_aspect_ratio:
            log_ar = torch.empty(1).uniform_(math.log(ar_min), math.log(ar_max), generator=generator)
            ar = torch.exp(log_ar).item()
        else:
            ar = torch.empty(1).uniform_(ar_min, ar_max, generator=generator).item()

        # Compute block dimensions (Franca formula)
        h = int(math.ceil(math.sqrt(num_masked_patches * ar)))
        w = int(math.ceil(math.sqrt(num_masked_patches / ar)))
        h = min(h, self.height)
        w = min(w, self.width)

        return h, w

    def _sample_block_mask(self, generator, block_h, block_w):
        """
        Sample a block mask with circular shift.

        Parameters
        ----------
        generator : torch.Generator
            Random number generator for reproducibility.
        block_h : int
            Block height in patches.
        block_w : int
            Block width in patches.

        Returns
        -------
        mask_enc : torch.Tensor
            Indices of visible (encoder) patches.
        mask_pred : torch.Tensor
            Indices of masked (predictor) patches.
        """
        # Sample block position
        top = torch.randint(0, self.height - block_h + 1, (1,), generator=generator).item()
        left = torch.randint(0, self.width - block_w + 1, (1,), generator=generator).item()

        # Create 2D binary mask (1 = block region)
        mask_2d = torch.zeros((self.height, self.width), dtype=torch.bool)
        mask_2d[top : top + block_h, left : left + block_w] = True

        # Apply circular shift (key CyclicMask feature)
        if self.roll:
            shift_y = torch.randint(0, self.height, (), generator=generator).item()
            shift_x = torch.randint(0, self.width, (), generator=generator).item()
            mask_2d = torch.roll(mask_2d, shifts=(shift_y, shift_x), dims=(0, 1))

        # Get indices of block and complement
        mask_flat = mask_2d.flatten()
        block_indices = torch.where(mask_flat)[0]
        complement_indices = torch.where(~mask_flat)[0]

        # Assign to encoder (visible) and predictor (masked) based on use_inverse_block
        if self.use_inverse_block:
            # Block = masked (predictor target), complement = visible (encoder context)
            # I-JEPA style: encoder sees small context, predictor predicts large target
            mask_enc = complement_indices
            mask_pred = block_indices
        else:
            # Block = visible (encoder), complement = masked (predictor)
            # Inverse: encoder sees the block, predictor predicts the complement
            mask_enc = block_indices
            mask_pred = complement_indices

        return mask_enc, mask_pred

    def __call__(self, batch):
        """
        Create encoder and predictor masks when collating imgs into a batch.

        Parameters
        ----------
        batch : list
            List of images from the dataset.

        Returns
        -------
        collated_batch : torch.Tensor
            Batched images.
        collated_masks_enc : list of torch.Tensor
            List of length 1 containing encoder mask indices tensor of shape [B, num_visible].
        collated_masks_pred : list of torch.Tensor
            List of length 1 containing predictor mask indices tensor of shape [B, num_masked].
        """
        B = len(batch)
        collated_batch = torch.utils.data.default_collate(batch)

        g = torch.Generator()
        g.manual_seed(self.step())

        # Sample mask ratio for this batch
        ratio_min, ratio_max = self.mask_ratio
        ratio = ratio_min + torch.rand(1, generator=g).item() * (ratio_max - ratio_min)
        num_masked = int(self.num_patches * ratio)
        num_masked = max(1, min(num_masked, self.num_patches - 1))  # Ensure at least 1 visible and 1 masked

        # Sample block dimensions once for the entire batch (ensures consistent mask sizes)
        block_h, block_w = self._sample_block_size(g, num_masked)

        masks_enc_list = []
        masks_pred_list = []

        for _ in range(B):
            mask_enc, mask_pred = self._sample_block_mask(g, block_h, block_w)
            masks_enc_list.append(mask_enc)
            masks_pred_list.append(mask_pred)

        # Stack into [B, num_patches] tensors, wrapped in a list (1 mask per image)
        # Output format: list of length 1, containing tensor of shape [B, num_patches]
        # This matches the format used by other mask collators (random, multiblock, etc.)
        collated_masks_enc = [torch.stack(masks_enc_list, dim=0)]
        collated_masks_pred = [torch.stack(masks_pred_list, dim=0)]

        return collated_batch, collated_masks_enc, collated_masks_pred
