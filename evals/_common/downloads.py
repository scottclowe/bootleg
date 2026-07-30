"""Shared helper for fetching third-party pretrained weights into a local cache.

Every third-party loader caches its weights inside its own package directory
(``evals/_common/<method>/.cache``), which is gitignored. Under distributed
evaluation only rank 0 downloads; the other ranks wait on a barrier and then
read the cached file.
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)


def download_weights(url, dest, download=True, description=None):
    """
    Ensure the weights at ``url`` are available at ``dest``, downloading if needed.

    Parameters
    ----------
    url : str
        URL to download the weights from.
    dest : str
        Local path the weights should live at.
    download : bool, default=True
        Whether downloading is permitted. If False and the file is missing,
        a FileNotFoundError is raised.
    description : str, optional
        Human-readable model name, used in log messages.

    Returns
    -------
    str
        The path to the downloaded (or already cached) weights, i.e. ``dest``.
    """
    what = description or os.path.basename(dest)

    is_distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_distributed else 0

    if not os.path.isfile(dest):
        if not download:
            raise FileNotFoundError(
                f"Weights for '{what}' not found at {dest}. Set download=True to fetch them from {url}."
            )
        if rank == 0:
            logger.info(f"Downloading weights for '{what}' from\n\t{url}\n\tto {dest}")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            # Downloads to a temporary file and renames on success, so a
            # partial download can never be mistaken for a cached file.
            torch.hub.download_url_to_file(url, dest, progress=rank == 0)
        # Other ranks wait for rank 0 to finish before reading the file.
        if is_distributed:
            torch.distributed.barrier()

    if not os.path.isfile(dest):
        raise FileNotFoundError(f"Weight file not found: {dest}")

    return dest
