# Inverse block masking strategy (Data2Vec 2.0 style).
# Seeds are sampled and expanded into blocks. The blocks become visible
# patches, and everything else is masked.
#
# Reference: "Efficient Self-supervised Learning with Contextualized Target
# Representations for Vision, Speech and Language"
# https://arxiv.org/abs/2212.07525
#
# Algorithm:
# 1. Sample num_seeds = L * ((1 - R) + A) / B seed locations
#    where L = sequence length, R = mask_ratio, A = mask_prob_adjust, B = block_size^2
# 2. Expand each seed into a sqrt(B) x sqrt(B) block
# 3. Adjust to exact target: randomly add/remove patches to achieve exactly L * (1 - R) visible
#
# This ensures all masks have exactly the same size (no truncation needed).

from logging import getLogger
from multiprocessing import Value

import torch
import torch.distributed as dist
import torch.nn.functional as F

logger = getLogger()


class MaskCollator:
    """
    Inverse block mask collator (Data2Vec 2.0 style).

    This generates masks by:
    1. Computing num_seeds = L * ((1 - R) + A) / B
    2. Sampling seed points and expanding each into a block_size x block_size block
    3. The union of expanded blocks becomes the visible (encoder) patches
    4. Adjusting to exact target ratio by randomly adding/removing patches

    This ensures all masks have exactly the same number of visible/masked patches.

    Parameters
    ----------
    input_size : tuple of int
        Input image size (H, W).
    patch_size : int
        Patch size for ViT.
    block_size : int
        Size of blocks to expand from each seed (block_size x block_size tokens).
    mask_ratio : float or tuple of float
        Target mask ratio. If tuple, samples uniformly between (min, max).
        Default is 0.8 (80% masked, 20% visible).
    mask_prob_adjust : float
        Adjustment factor A in the seed formula. Default is 0.07.
    num_masks : int
        Number of different masks to generate per image. Default is 1.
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
        block_size=3,
        mask_ratio=0.8,
        mask_prob_adjust=0.07,
        num_masks=1,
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
        self.block_size = block_size
        self.block_area = block_size * block_size

        # Handle mask_ratio as float or tuple
        if isinstance(mask_ratio, (list, tuple)):
            self.mask_ratio_min, self.mask_ratio_max = mask_ratio[0], mask_ratio[1]
        else:
            self.mask_ratio_min = self.mask_ratio_max = mask_ratio

        self.mask_prob_adjust = mask_prob_adjust
        self.num_masks = num_masks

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

    def _get_num_seeds(self, mask_ratio):
        """
        Compute number of seeds using Data2Vec 2.0 formula.

        num_seeds = L * ((1 - R) + A) / B

        where:
            L = num_patches (sequence length)
            R = mask_ratio
            A = mask_prob_adjust
            B = block_area (block_size^2)
        """
        visible_ratio = 1 - mask_ratio
        num_seeds = self.num_patches * (visible_ratio + self.mask_prob_adjust) / self.block_area
        return max(1, int(num_seeds))

    def _expand_seeds_to_blocks(self, seed_positions):
        """
        Expand seed positions into blocks using convolution.

        Parameters
        ----------
        seed_positions : torch.Tensor
            Binary tensor of shape (H, W) with 1s at seed positions.

        Returns
        -------
        torch.Tensor
            Binary tensor of shape (H, W) with 1s at all block positions.
        """
        block_h = block_w = self.block_size

        # Use convolution to expand seeds into blocks
        # Kernel is all ones of size (block_h, block_w)
        kernel = torch.ones(1, 1, block_h, block_w, dtype=torch.float32)

        # Pad to handle edge cases - we want blocks centered on seeds
        pad_top = block_h // 2
        pad_bottom = block_h - 1 - pad_top
        pad_left = block_w // 2
        pad_right = block_w - 1 - pad_left

        # Add batch and channel dims for conv2d
        x = seed_positions.unsqueeze(0).unsqueeze(0).float()

        # Pad and convolve
        x_padded = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0)
        expanded = F.conv2d(x_padded, kernel)

        # Convert back to binary
        expanded = (expanded.squeeze() > 0).to(seed_positions.dtype)

        return expanded

    def _generate_mask(self, generator, target_visible):
        """
        Generate encoder and predictor masks with exact target_visible patches.

        Parameters
        ----------
        generator : torch.Generator
            Random number generator.
        target_visible : int
            Exact number of visible patches to produce.

        Returns
        -------
        mask_enc : torch.Tensor
            Indices of visible patches (encoder input), shape (target_visible,).
        mask_pred : torch.Tensor
            Indices of masked patches (prediction targets), shape (num_patches - target_visible,).
        """
        # Compute mask ratio from target_visible
        mask_ratio = 1 - target_visible / self.num_patches
        num_seeds = self._get_num_seeds(mask_ratio)

        # Sample seed positions
        all_positions = torch.arange(self.num_patches)
        seed_indices = all_positions[torch.randperm(self.num_patches, generator=generator)[:num_seeds]]

        # Create seed position grid
        seed_grid = torch.zeros(self.height, self.width, dtype=torch.bool)
        seed_rows = seed_indices // self.width
        seed_cols = seed_indices % self.width
        seed_grid[seed_rows, seed_cols] = True

        # Expand seeds to blocks
        visible_grid = self._expand_seeds_to_blocks(seed_grid)

        # Adjust to exact target_visible
        current_visible = visible_grid.sum().item()

        if current_visible > target_visible:
            # Too many visible - randomly remove some
            visible_indices = torch.where(visible_grid.flatten())[0]
            keep = visible_indices[torch.randperm(len(visible_indices), generator=generator)[:target_visible]]
            visible_grid = torch.zeros(self.num_patches, dtype=torch.bool)
            visible_grid[keep] = True
            visible_grid = visible_grid.reshape(self.height, self.width)
        elif current_visible < target_visible:
            # Too few visible - randomly add some from masked region
            masked_indices = torch.where(~visible_grid.flatten())[0]
            num_add = target_visible - current_visible
            add = masked_indices[torch.randperm(len(masked_indices), generator=generator)[:num_add]]
            visible_flat = visible_grid.flatten()
            visible_flat[add] = True
            visible_grid = visible_flat.reshape(self.height, self.width)

        # Get indices
        visible_flat = visible_grid.flatten()
        all_indices = torch.arange(self.num_patches)

        mask_enc = all_indices[visible_flat]
        mask_pred = all_indices[~visible_flat]

        return mask_enc, mask_pred

    def __call__(self, batch):
        """
        Create encoder and predictor masks when collating images into a batch.

        For Data2Vec 2.0 multi-mask training (num_masks > 1), generates K different
        masks per image and returns them as a single batch of B*K masks. This allows
        amortizing the teacher forward pass across multiple student mask variations.

        All masks have exactly the same number of visible/masked patches (no truncation).

        Returns
        -------
        collated_batch : torch.Tensor
            Batch of images, shape (B, C, H, W).
        collated_masks_enc : list
            Encoder masks (visible patches) - single tensor of shape (B*K, num_visible).
        collated_masks_pred : list
            Predictor masks (masked patches) - single tensor of shape (B*K, num_masked).
        """
        B = len(batch)
        K = self.num_masks  # Number of different masks per image

        collated_batch = torch.utils.data.default_collate(batch)

        g = torch.Generator()
        g.manual_seed(self.step())

        # Sample mask ratio (same for all masks in this batch to ensure uniform size)
        if self.mask_ratio_min == self.mask_ratio_max:
            mask_ratio = self.mask_ratio_min
        else:
            mask_ratio = self.mask_ratio_min + torch.rand(1, generator=g).item() * (
                self.mask_ratio_max - self.mask_ratio_min
            )

        # Compute exact target_visible (same for all masks)
        target_visible = int(self.num_patches * (1 - mask_ratio))

        # Generate K masks per image, flattened to B*K total masks
        # Order: [img0_mask0, img0_mask1, ..., img0_maskK-1, img1_mask0, ...]
        all_masks_enc = []
        all_masks_pred = []

        for _b in range(B):
            for _k in range(K):
                mask_enc, mask_pred = self._generate_mask(g, target_visible)
                all_masks_enc.append(mask_enc)
                all_masks_pred.append(mask_pred)

        # Stack into single tensors: (B*K, num_visible) and (B*K, num_masked)
        # All masks have exactly the same size, no truncation needed
        collated_masks_enc = [torch.stack(all_masks_enc, dim=0)]
        collated_masks_pred = [torch.stack(all_masks_pred, dim=0)]

        return collated_batch, collated_masks_enc, collated_masks_pred
