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


def download_gdrive_weights(file_id, dest, download=True, description=None):
    """
    Ensure the Google-Drive-hosted weights for ``file_id`` are available at ``dest``.

    Google Drive is not a plain file host: files above the virus-scan threshold
    are served behind a confirmation page, so ``torch.hub.download_url_to_file``
    fetches an HTML page instead of the weights. ``gdown`` follows that flow, so
    it is required here (and only here).

    Parameters
    ----------
    file_id : str
        The Google Drive file id, i.e. the ``<id>`` in a
        ``https://drive.google.com/file/d/<id>/view`` share link.
    dest : str
        Local path the weights should live at.
    download : bool, default=True
        Whether downloading is permitted. If False and the file is missing,
        a FileNotFoundError is raised.
    description : str, optional
        Human-readable model name, used in log and error messages.

    Returns
    -------
    str
        The path to the downloaded (or already cached) weights, i.e. ``dest``.

    Notes
    -----
    Compute nodes on most clusters have no outbound internet, and Google Drive
    additionally rate-limits per file, so fetch these once on a login node
    rather than letting a fleet of jobs race for them.
    """
    what = description or os.path.basename(dest)
    url = f"https://drive.google.com/uc?id={file_id}"
    manual = f"Download it by hand from https://drive.google.com/file/d/{file_id}/view\n" f"and save it to {dest}."

    is_distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_distributed else 0

    if not os.path.isfile(dest):
        if not download:
            raise FileNotFoundError(f"Weights for '{what}' not found at {dest}.\n{manual}")
        if rank == 0:
            try:
                import gdown
            except ImportError as e:
                raise ImportError(
                    f"gdown is required to fetch '{what}' from Google Drive (pip install gdown).\n{manual}"
                ) from e

            logger.info(f"Downloading weights for '{what}' from\n\t{url}\n\tto {dest}")
            os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
            # Download to a temporary name and rename on success, so an
            # interrupted transfer can never be mistaken for a cached file.
            partial = f"{dest}.partial"
            got = gdown.download(url, partial, quiet=False, fuzzy=True)
            if not got:
                # gdown returns None on quota exhaustion and on the "too many
                # users have viewed this file" interstitial, neither of which
                # raises. Waiting a day, or a manual download, is the only fix.
                raise RuntimeError(f"Google Drive refused the download of '{what}'.\n{manual}")
            os.replace(partial, dest)
        # Other ranks wait for rank 0 to finish before reading the file.
        if is_distributed:
            torch.distributed.barrier()

    if not os.path.isfile(dest):
        raise FileNotFoundError(f"Weight file not found: {dest}")

    return dest
