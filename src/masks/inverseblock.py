# Inverse block masking strategy (Data2Vec 2.0 style).
# Seeds are sampled and expanded into blocks. The blocks become visible
# patches, and everything else is masked.
#
# Reference: "Efficient Self-supervised Learning with Contextualized Target
# Representations for Vision, Speech and Language"
# https://arxiv.org/abs/2212.07525

import math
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
    1. Sampling seed points on the patch grid
    2. Expanding each seed into a block of size (block_size x block_size)
    3. The union of expanded blocks becomes the visible (encoder) patches
    4. Everything else becomes the masked (predictor) patches

    When num_seeds=1, this produces a single contiguous visible block.
    When num_seeds>1 or num_seeds is a fraction, this produces multiple
    scattered visible blocks (Data2Vec 2.0 style).

    Parameters
    ----------
    input_size : tuple of int
        Input image size (H, W).
    patch_size : int
        Patch size for ViT.
    num_seeds : int or float
        Number of seed points to sample.
        If >= 1 (int): exact number of seed points.
        If 0 < n < 1 (float): fraction of total patches as seed points.
    block_size : int
        Size of blocks to expand from each seed (block_size x block_size).
    mask_ratio : tuple of float
        Target (min, max) mask ratio. Used to adjust final mask if needed.
        If None, no adjustment is made (mask ratio determined by seeds + block_size).
    aspect_ratio : tuple of float, optional
        Aspect ratio range for blocks. If provided, blocks can be rectangular.
        Only used when num_seeds results in a single seed point.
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
        num_seeds=0.2,
        block_size=3,
        mask_ratio=None,
        aspect_ratio=None,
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
        self.num_seeds = num_seeds
        self.block_size = block_size
        self.mask_ratio = mask_ratio
        self.aspect_ratio = aspect_ratio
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
        self._itr_counter = Value("i", -1)

    def step(self):
        i = self._itr_counter
        with i.get_lock():
            i.value += 1
            v = i.value
        return v

    def _get_num_seeds(self, generator):
        """Get the number of seed points to sample."""
        if 0 < self.num_seeds < 1:
            # Fraction of patches
            return max(1, int(self.num_patches * self.num_seeds))
        else:
            # Exact number
            return int(self.num_seeds)

    def _sample_block_size(self, generator):
        """Sample block size, optionally with aspect ratio variation."""
        if self.aspect_ratio is not None:
            min_ar, max_ar = self.aspect_ratio
            ar = min_ar + torch.rand(1, generator=generator).item() * (max_ar - min_ar)
            # Compute h, w such that h * w ≈ block_size^2 and h/w ≈ ar
            area = self.block_size**2
            h = int(round(math.sqrt(area * ar)))
            w = int(round(math.sqrt(area / ar)))
            h = max(1, min(h, self.height))
            w = max(1, min(w, self.width))
            return h, w
        else:
            return self.block_size, self.block_size

    def _expand_seeds_to_blocks(self, seed_positions, block_h, block_w):
        """
        Expand seed positions into blocks using convolution.

        Parameters
        ----------
        seed_positions : torch.Tensor
            Binary tensor of shape (H, W) with 1s at seed positions.
        block_h : int
            Block height.
        block_w : int
            Block width.

        Returns
        -------
        torch.Tensor
            Binary tensor of shape (H, W) with 1s at all block positions.
        """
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

    def _generate_mask(self, generator):
        """
        Generate encoder and predictor masks.

        Returns
        -------
        mask_enc : torch.Tensor
            Indices of visible patches (encoder input).
        mask_pred : torch.Tensor
            Indices of masked patches (prediction targets).
        """
        num_seeds = self._get_num_seeds(generator)
        block_h, block_w = self._sample_block_size(generator)

        # Sample seed positions
        all_positions = torch.arange(self.num_patches)
        seed_indices = all_positions[torch.randperm(self.num_patches, generator=generator)[:num_seeds]]

        # Create seed position grid
        seed_grid = torch.zeros(self.height, self.width, dtype=torch.bool)
        seed_rows = seed_indices // self.width
        seed_cols = seed_indices % self.width
        seed_grid[seed_rows, seed_cols] = True

        # Expand seeds to blocks
        visible_grid = self._expand_seeds_to_blocks(seed_grid, block_h, block_w)

        # Adjust mask ratio if specified
        if self.mask_ratio is not None:
            min_ratio, max_ratio = self.mask_ratio
            target_ratio = min_ratio + torch.rand(1, generator=generator).item() * (max_ratio - min_ratio)
            target_visible = int(self.num_patches * (1 - target_ratio))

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
                num_add = min(target_visible - current_visible, len(masked_indices))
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

        For Data2Vec 2.0 multi-mask training, generates num_masks different masks
        per image. This allows amortizing the teacher forward pass across multiple
        student mask variations.

        Returns
        -------
        collated_batch : torch.Tensor
            Batch of images.
        collated_masks_enc : list
            Encoder masks (visible patches) - list of num_masks tensors, each shape (B, num_visible).
        collated_masks_pred : list
            Predictor masks (masked patches) - list of num_masks tensors, each shape (B, num_masked).
        """
        B = len(batch)
        K = self.num_masks  # Number of different masks per image

        collated_batch = torch.utils.data.default_collate(batch)

        # Set up generator with deterministic seed
        seed = self.global_seed + self.rank + self.step() * self.world_size
        seed = seed % 0x1_0000_0000_0000_0000
        g = torch.Generator()
        g.manual_seed(seed)

        # Generate K masks per image
        # Structure: collated_masks_enc[b][k] = encoder mask k for batch item b
        collated_masks_enc = [[] for _ in range(B)]
        collated_masks_pred = [[] for _ in range(B)]
        min_keep = [self.num_patches] * K
        min_mask = [self.num_patches] * K

        for b in range(B):
            for k in range(K):
                mask_enc, mask_pred = self._generate_mask(g)
                collated_masks_enc[b].append(mask_enc)
                collated_masks_pred[b].append(mask_pred)
                min_keep[k] = min(min_keep[k], len(mask_enc))
                min_mask[k] = min(min_mask[k], len(mask_pred))

        # Truncate to minimum length for batching (masks may differ slightly due to edge effects)
        # Each mask k has its own min_keep[k] and min_mask[k]
        collated_masks_enc = [[m[: min_keep[k]] for k, m in enumerate(masks)] for masks in collated_masks_enc]
        collated_masks_pred = [[m[: min_mask[k]] for k, m in enumerate(masks)] for masks in collated_masks_pred]

        # Transpose structure: from [B][K] to [K][B]
        # This matches the expected format where masks_enc/masks_pred is a list of K mask groups
        collated_masks_enc = [[masks[k] for masks in collated_masks_enc] for k in range(K)]
        collated_masks_pred = [[masks[k] for masks in collated_masks_pred] for k in range(K)]

        # Stack each mask group into tensors: [K] x (B, num_patches)
        collated_masks_enc = [torch.stack(group, dim=0) for group in collated_masks_enc]
        collated_masks_pred = [torch.stack(group, dim=0) for group in collated_masks_pred]

        return collated_batch, collated_masks_enc, collated_masks_pred
