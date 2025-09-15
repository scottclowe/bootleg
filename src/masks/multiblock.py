# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import math

from multiprocessing import Value

from logging import getLogger

import torch
import torch.distributed as dist

logger = getLogger()


class MaskCollator(object):

    def __init__(
        self,
        input_size=(224, 224),
        patch_size=16,
        enc_mask_scale=(0.2, 0.8),
        pred_mask_scale=(0.2, 0.8),
        aspect_ratio=(0.3, 3.0),
        nenc=1,
        npred=2,
        min_keep=4,
        allow_overlap=False,
        alternating_orientation=False,
        log_uniform_aspect_ratio=False,
        debias_truncation_enc=0,
        debias_truncation_pred=0,
        world_size=None,  # Number of GPUs
        rank=None,  # Global ordinal of this GPU
        fix_size_bug=True,
        fix_place_bug=True,
        decorrelate_rng=True,
        seed=0,
    ):
        super(MaskCollator, self).__init__()
        if not isinstance(input_size, tuple):
            input_size = (input_size, ) * 2
        self.global_seed = seed
        self.patch_size = patch_size
        self.height, self.width = input_size[0] // patch_size, input_size[1] // patch_size
        self.enc_mask_scale = enc_mask_scale
        self.pred_mask_scale = pred_mask_scale
        self.aspect_ratio = aspect_ratio
        self.nenc = nenc
        self.npred = npred
        self.min_keep = min_keep  # minimum number of patches to keep
        self.allow_overlap = allow_overlap  # whether to allow overlap b/w enc and pred masks
        self.alternating_orientation = alternating_orientation  # whether orientation of masks should alternate
        self.log_uniform_aspect_ratio = log_uniform_aspect_ratio  # whether to sample aspect-ratio log-uniformly
        self.debias_truncation_enc = debias_truncation_enc  # shuffle masks before truncating
        self.debias_truncation_pred = debias_truncation_pred  # shuffle masks before truncating
        if world_size is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            world_size = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        if rank >= world_size or rank < 0:
            raise ValueError(
                f"Invalid rank {rank}, rank should be in the interval [0, {world_size - 1}]"
            )
        self.world_size = world_size
        self.rank = rank
        self._itr_counter = Value('i', -1)  # collator is shared across worker processes
        self.fix_size_bug = fix_size_bug  # whether to correct the bug in block size sampling
        self.fix_place_bug = fix_place_bug  # whether to correct the bug in block placement sampling
        self.decorrelate_rng = decorrelate_rng  # whether to decorrelate rng b/w block size and placement sampling

        self.occurrence_rates_enc = torch.zeros(self.height * self.width, dtype=torch.int32)
        self.occurrence_rates_pred = torch.zeros(self.height * self.width, dtype=torch.int32)
        self.occurrence_rates_prior = 10

    def step(self):
        i = self._itr_counter
        with i.get_lock():
            i.value += 1
            v = i.value
        return v

    def _sample_block_size(self, generator, scale, aspect_ratio_scale):
        # -- Sample block scale
        _rand = torch.rand(1, generator=generator).item()
        min_s, max_s = scale
        mask_scale = min_s + _rand * (max_s - min_s)
        max_keep = int(self.height * self.width * mask_scale)
        # -- Sample block aspect-ratio
        if self.decorrelate_rng:
            _rand = torch.rand(1, generator=generator).item()
        min_ar, max_ar = aspect_ratio_scale
        if self.log_uniform_aspect_ratio:
            aspect_ratio = math.exp(math.log(min_ar) + _rand * (math.log(max_ar) - math.log(min_ar)))
        else:
            aspect_ratio = min_ar + _rand * (max_ar - min_ar)
        # -- Compute block height and width (given scale and aspect-ratio)
        h = int(round(math.sqrt(max_keep * aspect_ratio)))
        w = int(round(math.sqrt(max_keep / aspect_ratio)))
        if not self.fix_size_bug:
            while h >= self.height:
                h -= 1
            while w >= self.width:
                w -= 1
        h = min(h, self.height)
        w = min(w, self.width)

        return (h, w)

    def _sample_block_mask(self, b_size, acceptable_regions=None, generator=None):
        h, w = b_size

        def constrain_mask(mask, tries=0):
            """ Helper to restrict given mask to a set of acceptable regions """
            N = max(int(len(acceptable_regions)-tries), 0)
            for k in range(N):
                mask *= acceptable_regions[k]
        # --
        # -- Loop to sample masks until we find a valid one
        tries = 0
        timeout = og_timeout = 20
        valid_mask = False
        while not valid_mask:
            # -- Sample block top-left corner
            top = torch.randint(0, self.height - h + (1 if self.fix_place_bug else 0), (1,), generator=generator)
            left = torch.randint(0, self.width - w + (1 if self.fix_place_bug else 0), (1,), generator=generator)
            mask = torch.zeros((self.height, self.width), dtype=torch.int32)
            mask[top:top+h, left:left+w] = 1
            # -- Constrain mask to a set of acceptable regions
            if acceptable_regions is not None:
                constrain_mask(mask, tries)
            mask = torch.nonzero(mask.flatten())
            # -- If mask too small try again
            valid_mask = len(mask) > self.min_keep
            if not valid_mask:
                timeout -= 1
                if timeout == 0:
                    tries += 1
                    timeout = og_timeout
                    logger.warning(f'Mask generator says: "Valid mask not found, decreasing acceptable-regions [{tries}]"')
        mask = mask.squeeze()
        # --
        mask_complement = torch.ones((self.height, self.width), dtype=torch.int32)
        mask_complement[top:top+h, left:left+w] = 0
        # --
        return mask, mask_complement

    def subsample_mask(self, options, num_samples, mtype='enc', generator=None):
        # -- Get occurrence rates to use for sampling weights
        if mtype == 'enc':
            occurrence_rates = self.occurrence_rates_enc
        elif mtype == "pred":
            occurrence_rates = self.occurrence_rates_pred
        else:
            raise ValueError(f"Invalid type {mtype}, must be 'enc' or 'pred'")
        # -- Sample
        if len(options) == num_samples:
            # We would select everything, so no need to sample
            selected = options
        else:
            weights = 1. / (occurrence_rates[options] + self.occurrence_rates_prior)
            select_indices = torch.multinomial(
                weights, num_samples=num_samples, replacement=False, generator=generator
            )
            selected = options[select_indices]
        # -- Update occurrence rates
        occurrence_rates[selected] += 1
        return selected

    def __call__(self, batch):
        '''
        Create encoder and predictor masks when collating imgs into a batch
        # 1. sample enc block (size + location) using seed
        # 2. sample pred block (size) using seed
        # 3. sample several enc block locations for each image (updated to use seed)
        # 4. sample several pred block locations for each image (updated to use seed)
        # 5. return enc mask and pred mask
        '''
        B = len(batch)

        collated_batch = torch.utils.data.default_collate(batch)

        # We declare the seed_offset depending on the GPU and the worker id for this GPU.
        # Step is incremented by 1 each call for each worker on this GPU, and scaled by the total number of GPUs.
        seed = self.global_seed + self.rank + self.step() * self.world_size
        seed = seed % 0x1_0000_0000_0000_0000  # Don't exceed maximum value of 2**64-1
        g = torch.Generator()
        g.manual_seed(seed)
        p_size = self._sample_block_size(
            generator=g,
            scale=self.pred_mask_scale,
            aspect_ratio_scale=self.aspect_ratio)
        e_size = self._sample_block_size(
            generator=g,
            scale=self.enc_mask_scale,
            aspect_ratio_scale=(1., 1.))

        collated_masks_pred, collated_masks_enc = [], []
        min_keep_pred = self.height * self.width
        min_keep_enc = self.height * self.width
        for _ in range(B):

            masks_p, masks_C = [], []
            for _ in range(self.npred):
                mask, mask_C = self._sample_block_mask(p_size, generator=g)
                masks_p.append(mask)
                masks_C.append(mask_C)
                min_keep_pred = min(min_keep_pred, len(mask))
                if self.alternating_orientation:
                    h, w = p_size
                    p_size = (w, h)
            collated_masks_pred.append(masks_p)

            acceptable_regions = masks_C
            try:
                if self.allow_overlap:
                    acceptable_regions= None
            except Exception as e:
                logger.warning(f'Encountered exception in mask-generator {e}')

            masks_e = []
            for _ in range(self.nenc):
                mask, _ = self._sample_block_mask(e_size, acceptable_regions=acceptable_regions, generator=g)
                masks_e.append(mask)
                min_keep_enc = min(min_keep_enc, len(mask))
                if self.alternating_orientation:
                    h, w = e_size
                    e_size = (w, h)
            collated_masks_enc.append(masks_e)

        if self.debias_truncation_pred == 3:
            # Select random samples, weighted based on occurrence rates
            collated_masks_pred = [
                [self.subsample_mask(cm, mtype='pred', num_samples=min_keep_pred, generator=g) for cm in cm_list]
                for cm_list in collated_masks_pred
            ]
        elif self.debias_truncation_pred >= 2:
            # Shuffle masks before truncating, so we will drop random tokens within the mask
            collated_masks_pred = [
                [cm[torch.randperm(len(cm), generator=g)] for cm in cm_list]
                for cm_list in collated_masks_pred
            ]
        elif self.debias_truncation_pred > 0:
            # Reflect masks before truncating, so we will drop a contiguous region from either the start or end
            collated_masks_pred = [
                [cm.flip(0) if torch.rand(1, generator=g) > 0.5 else cm for cm in cm_list]
                for cm_list in collated_masks_pred
            ]
        collated_masks_pred = [[cm[:min_keep_pred] for cm in cm_list] for cm_list in collated_masks_pred]
        if self.debias_truncation_pred > 0:
            # Sort mask indices (shouldn't make an impact, but just in case)
            collated_masks_pred = [[cm.sort().values for cm in cm_list] for cm_list in collated_masks_pred]
        collated_masks_pred = torch.utils.data.default_collate(collated_masks_pred)
        # --
        if self.debias_truncation_enc == 3:
            # Select random samples, weighted based on occurrence rates
            collated_masks_enc = [
                [self.subsample_mask(cm, mtype='enc', num_samples=min_keep_enc, generator=g) for cm in cm_list]
                for cm_list in collated_masks_enc
            ]
        elif self.debias_truncation_enc >= 2:
            # Shuffle masks before truncating, so we will drop random tokens within the mask
            collated_masks_enc = [
                [cm[torch.randperm(len(cm), generator=g)] for cm in cm_list]
                for cm_list in collated_masks_enc
            ]
        elif self.debias_truncation_enc > 0:
            # Reflect masks before truncating, so we will drop a contiguous region from either the start or end
            collated_masks_enc = [
                [cm.flip(0) if torch.rand(1, generator=g) > 0.5 else cm for cm in cm_list]
                for cm_list in collated_masks_enc
            ]
        collated_masks_enc = [[cm[:min_keep_enc] for cm in cm_list] for cm_list in collated_masks_enc]
        if self.debias_truncation_enc > 0:
            # Sort mask indices (shouldn't make an impact, but just in case)
            collated_masks_enc = [[cm.sort().values for cm in cm_list] for cm_list in collated_masks_enc]
        collated_masks_enc = torch.utils.data.default_collate(collated_masks_enc)

        return collated_batch, collated_masks_enc, collated_masks_pred
