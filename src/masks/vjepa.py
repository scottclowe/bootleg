#
# V-JEPA 2.1 image masking (Mur-Labadia et al., 2026, arXiv:2603.14482).
#
# Ported from upstream facebookresearch/vjepa2 src/masks/multiseq_multiblock3d.py at 204698b, as used for
# images (one frame, tubelet size 1) with the `img_mask` config of configs/train_2_1/*/pretrain-256px-16f.yaml:
# a single mask generator placing 10 blocks of 15% spatial scale each, aspect ratio in [0.75, 1.5].
#
# Unlike I-JEPA's multiblock masking, whose target blocks are predicted in separate predictor passes and
# whose context is its own block with the targets cut out, here the *union* of the blocks is the single
# prediction target and the context is its full complement.
#
# One deliberate difference: upstream draws block positions from the global RNG of each dataloader worker,
# whereas here they come from the per-batch seeded generator, like the other collators in this repo, so
# masks are reproducible across resumption.
#

import math
from logging import getLogger

import torch

from src.masks.random import MaskCollator as _SeededCollator

logger = getLogger()


class MaskCollator(_SeededCollator):

    def __init__(
        self,
        input_size=(224, 224),
        patch_size=16,
        num_blocks=10,
        spatial_scale=(0.15, 0.15),
        aspect_ratio=(0.75, 1.5),
        max_keep=None,
        world_size=None,
        rank=None,
        seed=0,
    ):
        # The parent provides the grid geometry and the deterministic per-batch seeding
        super(MaskCollator, self).__init__(
            ratio=(0.0, 0.0),
            input_size=input_size,
            patch_size=patch_size,
            world_size=world_size,
            rank=rank,
            seed=seed,
        )
        self.num_blocks = num_blocks
        self.spatial_scale = spatial_scale
        self.aspect_ratio = aspect_ratio
        self.max_keep = max_keep

    def _sample_block_size(self, generator):
        # One block size per batch, shared by every block of every image, as upstream
        min_s, max_s = self.spatial_scale
        scale = min_s + torch.rand(1, generator=generator).item() * (max_s - min_s)
        num_keep = int(self.height * self.width * scale)
        min_ar, max_ar = self.aspect_ratio
        aspect_ratio = min_ar + torch.rand(1, generator=generator).item() * (max_ar - min_ar)
        h = min(int(round(math.sqrt(num_keep * aspect_ratio))), self.height)
        w = min(int(round(math.sqrt(num_keep / aspect_ratio))), self.width)
        return h, w

    def _sample_block_mask(self, h, w, generator):
        top = torch.randint(0, self.height - h + 1, (1,), generator=generator).item()
        left = torch.randint(0, self.width - w + 1, (1,), generator=generator).item()
        mask = torch.ones((self.height, self.width), dtype=torch.int32)
        mask[top : top + h, left : left + w] = 0
        return mask

    def __call__(self, batch):
        """
        Create encoder and predictor masks when collating imgs into a batch
        # 1. sample the block size (shared across the batch)
        # 2. for each image, place num_blocks blocks; their union is the prediction mask
        # 3. the context mask is the complement of the union
        # 4. truncate every mask to the shortest in the batch, keeping the lowest indices, as upstream
        """
        B = len(batch)
        collated_batch = torch.utils.data.default_collate(batch)

        g = torch.Generator()
        g.manual_seed(self.step())
        h, w = self._sample_block_size(g)

        masks_enc, masks_pred = [], []
        min_keep_enc = min_keep_pred = self.height * self.width
        for _ in range(B):
            while True:
                mask = torch.ones((self.height, self.width), dtype=torch.int32)
                for _ in range(self.num_blocks):
                    mask *= self._sample_block_mask(h, w, g)
                mask = mask.flatten()
                mask_e = torch.nonzero(mask).squeeze(-1)
                if len(mask_e) > 0:
                    break
            mask_p = torch.nonzero(mask == 0).squeeze(-1)
            min_keep_enc = min(min_keep_enc, len(mask_e))
            min_keep_pred = min(min_keep_pred, len(mask_p))
            masks_enc.append(mask_e)
            masks_pred.append(mask_p)

        if self.max_keep is not None:
            min_keep_enc = min(min_keep_enc, self.max_keep)
        masks_enc = torch.stack([m[:min_keep_enc] for m in masks_enc])
        masks_pred = torch.stack([m[:min_keep_pred] for m in masks_pred])

        return collated_batch, [masks_enc], [masks_pred]
