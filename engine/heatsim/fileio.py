"""Writing shared JSON files safely: several users, engine copies and workers read and write the same files, so a
reader must never see half a file. Write to a temporary file next to it, then swap it in (atomic on one filesystem)."""
import json
import os
import uuid
from pathlib import Path


def save_json(path, obj, mode: int | None = None, **kw):
    """mode: file permissions set before the swap (e.g. 0o600 for accounts), so the file is never briefly readable."""
    p = Path(path)
    tmp = p.with_name(f'.{p.name}.{uuid.uuid4().hex[:6]}')
    tmp.write_text(json.dumps(obj, **kw))
    if mode is not None:
        private(tmp, mode)
    os.replace(tmp, p)


def private(path, mode: int = 0o600):
    """Owner-only permissions where the filesystem has them. A network share (Azure Files in the cloud) has no Unix
    permissions and refuses chmod: access there is controlled by the share's own key, so the step is skipped."""
    try:
        os.chmod(path, mode)
    except (PermissionError, NotImplementedError, OSError):
        pass
