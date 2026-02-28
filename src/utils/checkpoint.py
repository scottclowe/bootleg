import os
import tempfile

import torch


def safe_torch_save(obj, path, **kwargs):
    """Save a torch checkpoint atomically to avoid corruption on failure.

    Writes to a temporary file in the same directory, then atomically
    renames to the target path via ``os.replace``. This ensures the target
    file is never left in a partially-written state if the process is
    killed or runs out of disk space during the write.
    """
    path = str(path)
    dirname = os.path.dirname(path) or "."
    fd, tmp_path = tempfile.mkstemp(dir=dirname, suffix=".tmp")
    try:
        os.close(fd)
        torch.save(obj, tmp_path, **kwargs)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
