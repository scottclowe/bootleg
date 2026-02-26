# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import functools
import math
from logging import getLogger
from multiprocessing import Value

import torch
import torch.distributed as dist

logger = getLogger()


def determine_furthest_side(mask_indices, shape=(14, 14), complement=False, sides="tblr", generator=None):
    """
    Determine the side (top, bottom, left, right) furthest from any (un)masked token.

    Given a set of mask indices in a grid of given shape, determine which side
    (top, bottom, left, right) is furthest from any (un)masked token.

    Parameters
    ----------
    mask_indices : torch.Tensor
        A 1D tensor containing the indices of the tokens in the mask.
    shape : tuple of int
        The shape of the grid (H, W).
    complement : bool
        If True, find the side furthest from the tokens not included in ``mask_indices``
        instead of the side furthest from ones which are in ``mask_indices``.
    sides : str
        A string containing the possible sides to select from. Defaults to "tblr" (top,
        bottom, left, right).
    generator : torch.Generator
        A random number generator used to yield a random side among joint furthest
        sides in the event of a tie.

    Returns
    -------
    str
        A character representing the furthest side: 't', 'b', 'l', or 'r'.
    """
    M = torch.zeros(shape, dtype=bool)
    M.view(-1)[mask_indices] = True
    if complement:
        M = ~M

    side_dist_map = {}

    # Find the distance of top and bottom from their nearest tokens in the mask
    row_pres = M.any(dim=-1)
    row_tot = row_pres.cumsum(dim=-1)

    if row_pres[0] != 0:
        side_dist_map["t"] = 0
    else:
        side_dist_map["t"] = (row_tot == 0).sum()
    if row_pres[-1] != 0:
        side_dist_map["b"] = 0
    else:
        side_dist_map["b"] = (row_tot == row_tot[-1]).sum() - 1

    # Find the distance of left and right from their nearest tokens in the mask
    col_pres = M.any(dim=0)
    col_tot = col_pres.cumsum(dim=-1)

    if col_pres[0] != 0:
        side_dist_map["l"] = 0
    else:
        side_dist_map["l"] = (col_tot == 0).sum()
    if col_pres[-1] != 0:
        side_dist_map["r"] = 0
    else:
        side_dist_map["r"] = (col_tot == col_tot[-1]).sum() - 1

    # Select the furthest side, with random ordering to break ties
    side_dist = torch.tensor([side_dist_map[s] for s in sides])
    order = torch.randperm(len(side_dist), generator=generator)
    furthest_side = sides[order[torch.argmax(side_dist[order])]]
    return furthest_side


def truncate_mask_from_side(
    mask,
    target_len,
    shape=(14, 14),
    side_selector="random",
    token_selector="randomuniform",
    sides="tblr",
    generator=None,
):
    """
    Truncate a mask to a target length by removing tokens from one side of the mask.

    Parameters
    ----------
    mask : torch.Tensor
        A 1D tensor containing the indices of the tokens in the mask.

    target_len : int
        The desired length of the mask after truncation.

    shape : tuple of int
        The shape of the grid (H, W).

    side_selector : str
        The method for selecting the side from which to remove tokens. Options are:

        - "random": Select a side uniformly at random.
        - "furthest": Select the side furthest from any token in the mask.

    token_selector : str
        The method for selecting tokens to remove from the chosen side. Options are:

        - "overallfirstlast": Remove tokens starting from the overall first or last token
          in matrix (only supported for top and bottom sides).
        - "randomuniform": Remove tokens uniformly at random from the row/column.
        - "randomflip": Randomly remove tokens from left-to-right or right-to-left.
        - "furthest": Remove tokens starting from the furthest from the center and working inwards.

    sides : str
        A string containing the possible sides to select from. Defaults to "tblr" (top,
        bottom, left, right).

    generator : torch.Generator
        A random number generator used for stochastic selection.

    Returns
    -------
    torch.Tensor
        A 1D tensor containing the indices of the tokens in the truncated mask.
    """
    H, W = shape
    full_idx = torch.arange(H * W).reshape(shape)

    if side_selector == "random":
        side = sides[torch.randint(len(sides), (), generator=generator)]
    elif side_selector == "furthest":
        side = determine_furthest_side(mask, shape=shape, complement=True, sides=sides, generator=generator)
    else:
        raise ValueError(f"Unrecognized side_selector: {side_selector}")

    if len(mask) < target_len:
        raise NotImplementedError("Growing masks is not supported, only trimming them")

    for i in range(W if side in "lr" else H):
        if side == "t":
            row = full_idx[i]
        elif side == "b":
            row = full_idx[H - 1 - i]
        elif side == "l":
            row = full_idx[:, i]
        elif side == "r":
            row = full_idx[:, W - 1 - i]
        else:
            raise ValueError(f"Unrecognized side: {side}")

        target_remove = len(mask) - target_len

        if target_remove < len(row):
            # Remove only part of this row
            if token_selector == "overallfirstlast":
                if side == "t":
                    pass
                elif side == "b":
                    row = row.flip(0)
                else:
                    raise NotImplementedError("overallfirstlast order only supported for top and bottom sides")
            elif token_selector == "randomuniform":
                # Select tokens with a uniform probability across the row
                row = row[torch.randperm(len(row), generator=generator)]
            elif token_selector == "randomflip":
                # Randomly remove from left-to-right or right-to-left
                if torch.rand((), generator=generator) > 0.5:
                    row = row.flip(0)
            elif token_selector == "furthest":
                # -- Select furthest tokens first and work inwards
                a = row[: (len(row) + 1) // 2]
                b = row.flip(0)[: (len(row) + 1) // 2]
                row = torch.stack((a, b), dim=-1)
                if torch.rand((), generator=generator) > 0.5:
                    row = row.flip(-1)
                row = row.flatten()
            else:
                raise ValueError(f"Unrecognized token_selector: {token_selector}")
            # Find which of these are present in the mask
            pres = torch.isin(row, mask)
            tally = torch.cumsum(pres, 0)
            if tally[-1] > target_remove:
                n_remove = torch.where(tally > target_remove)[0][0]
                row = row[:n_remove]
                pres = pres[:n_remove]
            row = row[pres]
        # Remove elements from the mask
        mask = mask[~torch.isin(mask, row)]
        if len(mask) <= target_len:
            break

    return mask


@functools.cache
def compute_pairwise_distances(shape):
    """
    Compute pairwise L2 squared distances between all locations in a grid of given shape.

    Parameters
    ----------
    shape : tuple of int
        The shape of the grid (H, W).

    Returns
    -------
    torch.Tensor
        A tensor of shape (H*W, H*W) and dtype int64 containing the pairwise L2
        squared distances.
    """
    H, W = shape
    x_WW = torch.arange(W).reshape(W, 1) - torch.arange(W).reshape(1, W)
    y_HH = torch.arange(H).reshape(H, 1) - torch.arange(H).reshape(1, H)
    l2sq_HWHW = x_WW.reshape(1, W, 1, W) ** 2 + y_HH.reshape(H, 1, H, 1) ** 2
    l2sq_NN = l2sq_HWHW.reshape(H * W, H * W)
    return l2sq_NN


def truncate_mask_furthest(mask, target_len, shape=(14, 14), generator=None):
    """
    Truncate a mask to a target length by removing tokens furthest from the mask's complement.

    Parameters
    ----------
    mask : torch.Tensor
        A 1D tensor containing the indices of the tokens in the mask.

    target_len : int
        The desired length of the mask after truncation.

    shape : tuple of int
        The shape of the grid (H, W).

    generator : torch.Generator
        A random number generator used for stochastic selection.

    Returns
    -------
    torch.Tensor
        A 1D tensor containing the indices of the tokens in the truncated mask.
    """
    # Compute pairwise L2 squared distances
    l2sq_NN = compute_pairwise_distances(shape)
    # Create complement mask
    mask_c = torch.ones((len(l2sq_NN),), dtype=bool)
    mask_c[mask] = False
    # Find minimum distance of each token in mask to any token in complement
    min_l2sq = l2sq_NN[mask_c][:, mask].min(dim=0).values
    # Keep the target_len tokens in mask that are closest to the mask's complement
    # with ties broken at random
    order = torch.randperm(len(mask), generator=generator)
    mask = mask[order[torch.argsort(min_l2sq[order], descending=False)][:target_len]]
    return mask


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
        truncation_method="last",
        world_size=None,  # Number of GPUs
        rank=None,  # Global ordinal of this GPU
        fix_size_bug=True,
        fix_place_bug=True,
        decorrelate_rng=True,
        conditional_hw=False,
        seed=0,
    ):
        super(MaskCollator, self).__init__()
        if not isinstance(input_size, tuple):
            input_size = (input_size,) * 2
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
        self.truncation_method = truncation_method  # method to use when truncating masks to make them equal length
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
        self.fix_size_bug = fix_size_bug  # whether to correct the bug in block size sampling
        self.fix_place_bug = fix_place_bug  # whether to correct the bug in block placement sampling
        self.decorrelate_rng = decorrelate_rng  # whether to decorrelate rng b/w block size and placement sampling
        self.conditional_hw = conditional_hw  # whether to conditionally sample mask width given from height

        self.occurrence_rates_enc = torch.zeros(self.height * self.width, dtype=torch.int32)
        self.occurrence_rates_pred = torch.zeros(self.height * self.width, dtype=torch.int32)
        self.occurrence_rates_prior = 10

    def set_epoch(self, epoch):
        """Set the current epoch for reproducible masking across epochs."""
        self._epoch.value = epoch

    def step(self):
        """Return a deterministic seed offset for this collator call.

        Uses per-worker counters and worker IDs to ensure deterministic
        batch-to-seed mapping regardless of worker execution order.
        The shared ``_itr_counter`` approach was racy because ``collate_fn``
        runs inside DataLoader worker processes, so workers could call
        ``step()`` in a non-deterministic order.
        """
        # Detect epoch change and reset per-worker counter
        current_epoch = self._epoch.value
        if current_epoch != self._worker_epoch:
            self._worker_step = -1
            self._worker_epoch = current_epoch
        self._worker_step += 1

        # Get worker info for deterministic batch indexing
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
        else:
            worker_id = 0
            num_workers = 1

        # Deterministic batch index within this epoch
        batch_index = worker_id + self._worker_step * num_workers
        # Include epoch to ensure different seeds across epochs
        # _MAX_BATCHES_PER_EPOCH (2^22 ≈ 4M) separates epoch seed spaces
        return current_epoch * (1 << 22) + batch_index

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
        if not self.conditional_hw:
            h = int(round(math.sqrt(max_keep * aspect_ratio)))
            w = int(round(math.sqrt(max_keep / aspect_ratio)))
        elif torch.rand((), generator=generator) > 0.5:
            h = int(round(math.sqrt(max_keep * aspect_ratio)))
            h = min(h, self.height)
            w = int(round(0.5 * ((max_keep / h) + (h / aspect_ratio))))
            w = min(w, self.width)
            h = int(round(0.5 * ((max_keep / w) + (w * aspect_ratio))))
        else:
            w = int(round(math.sqrt(max_keep / aspect_ratio)))
            w = min(w, self.width)
            h = int(round(0.5 * ((max_keep / w) + (w * aspect_ratio))))
            h = min(h, self.height)
            w = int(round(0.5 * ((max_keep / h) + (h / aspect_ratio))))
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
            """Helper to restrict given mask to a set of acceptable regions"""
            N = max(int(len(acceptable_regions) - tries), 0)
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
            mask[top : top + h, left : left + w] = 1
            # -- Constrain mask to a set of acceptable regions
            if acceptable_regions is not None:
                constrain_mask(mask, tries)
            mask = torch.nonzero(mask.flatten())
            # -- If mask too small try again
            if acceptable_regions is None:
                valid_mask = len(mask) > 0
            else:
                valid_mask = len(mask) > self.min_keep
            if not valid_mask:
                timeout -= 1
                if timeout == 0:
                    tries += 1
                    timeout = og_timeout
                    logger.warning(
                        f'Mask generator says: "Valid mask not found, decreasing acceptable-regions [{tries}]"'
                    )
        mask = mask.squeeze(dim=-1)
        # --
        mask_complement = torch.ones((self.height, self.width), dtype=torch.int32)
        mask_complement[top : top + h, left : left + w] = 0
        # --
        return mask, mask_complement

    def _subsample_mask_autoweighted(self, options, num_samples, mtype="enc", generator=None):
        # -- Get occurrence rates to use for sampling weights
        if mtype == "enc":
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
            weights = 1.0 / (occurrence_rates[options] + self.occurrence_rates_prior)
            select_indices = torch.multinomial(weights, num_samples=num_samples, replacement=False, generator=generator)
            selected = options[select_indices]
        # -- Update occurrence rates
        occurrence_rates[selected] += 1
        return selected

    def truncate_mask(self, mask_indices, num_keep, method=None, mtype="enc", generator=None):
        if method is None:
            method = self.truncation_method

        shape = (self.height, self.width)
        is_sorted = False

        if method == "last":
            # Original I-JEPA truncation method.
            # This is very simple, but introduces a bias towards removing patches
            # from the bottom row(s) of the image.
            mask_indices = mask_indices[:num_keep]
            is_sorted = True

        elif method == "firstlast":
            # Remove tokens starting from the overall first or last token in matrix
            # This is better than "last" since it removes removes from the top-left
            # corner half the time and the bottom-right the other half.
            mask_indices = truncate_mask_from_side(
                mask_indices,
                num_keep,
                shape=shape,
                side_selector="random",
                token_selector="overallfirstlast",
                sides="tb",
                generator=generator,
            )
            is_sorted = True

        elif method.startswith("side-"):
            # Progressively remove tokens from one side
            # The side can be selected randomly or as the furthest from any token in the mask.
            # Tokens on the selected side can be removed in various orders.
            parts = method.split("-")
            side_selector = parts[1]
            token_selector = parts[2]
            sides = parts[3] if len(parts) > 3 else "tblr"
            if side_selector not in ["random", "furthest"]:
                raise ValueError(f"Unrecognized side_selector: {side_selector}")
            if token_selector in {"uniform", "flip"}:
                token_selector = "random" + token_selector
            if token_selector not in ["randomuniform", "randomflip", "furthest"]:
                raise ValueError(f"Unrecognized token_selector: {token_selector}")
            mask_indices = truncate_mask_from_side(
                mask_indices,
                num_keep,
                shape=shape,
                side_selector=side_selector,
                token_selector=token_selector,
                sides=sides,
                generator=generator,
            )

        elif method == "global-uniform":
            mask_indices = mask_indices[torch.randperm(len(mask_indices), generator=generator)[:num_keep]]

        elif method == "global-autoweighted":
            # Select random samples, weighted to balance out against previous occurrence rates
            mask_indices = self._subsample_mask_autoweighted(
                mask_indices, num_samples=num_keep, mtype=mtype, generator=generator
            )

        elif method == "global-furthest":
            # Remove tokens furthest from the mask's complement
            mask_indices = truncate_mask_furthest(
                mask_indices,
                num_keep,
                shape=shape,
                generator=generator,
            )

        else:
            raise ValueError(f"Unrecognized truncation method: {method}")

        # Ensure mask is sorted (shouldn't make an impact if it isn't, but just in case)
        if not is_sorted:
            mask_indices = torch.sort(mask_indices).values
        return mask_indices

    def __call__(self, batch):
        """
        Create encoder and predictor masks when collating imgs into a batch
        # 1. sample enc block (size + location) using seed
        # 2. sample pred block (size) using seed
        # 3. sample several enc block locations for each image (updated to use seed)
        # 4. sample several pred block locations for each image (updated to use seed)
        # 5. return enc mask and pred mask
        """
        B = len(batch)

        collated_batch = torch.utils.data.default_collate(batch)

        # We declare the seed_offset depending on the GPU and the worker id for this GPU.
        # Step is incremented by 1 each call for each worker on this GPU, and scaled by the total number of GPUs.
        seed = self.global_seed + self.rank + self.step() * self.world_size
        seed = seed % 0x1_0000_0000_0000_0000  # Don't exceed maximum value of 2**64-1
        g = torch.Generator()
        g.manual_seed(seed)
        p_size = self._sample_block_size(generator=g, scale=self.pred_mask_scale, aspect_ratio_scale=self.aspect_ratio)
        e_size = self._sample_block_size(generator=g, scale=self.enc_mask_scale, aspect_ratio_scale=(1.0, 1.0))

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
                    acceptable_regions = None
            except Exception as e:
                logger.warning(f"Encountered exception in mask-generator {e}")

            masks_e = []
            for _ in range(self.nenc):
                mask, _ = self._sample_block_mask(e_size, acceptable_regions=acceptable_regions, generator=g)
                masks_e.append(mask)
                min_keep_enc = min(min_keep_enc, len(mask))
                if self.alternating_orientation:
                    h, w = e_size
                    e_size = (w, h)
            collated_masks_enc.append(masks_e)

        # Truncate masks to make them equal length
        # -- predictor (targets)
        collated_masks_pred = [
            [self.truncate_mask(cm, min_keep_pred, mtype="pred", generator=g) for cm in cm_list]
            for cm_list in collated_masks_pred
        ]
        collated_masks_pred = torch.utils.data.default_collate(collated_masks_pred)
        # -- encoder (visible)
        collated_masks_enc = [
            [self.truncate_mask(cm, min_keep_enc, mtype="enc", generator=g) for cm in cm_list]
            for cm_list in collated_masks_enc
        ]
        collated_masks_enc = torch.utils.data.default_collate(collated_masks_enc)

        return collated_batch, collated_masks_enc, collated_masks_pred
