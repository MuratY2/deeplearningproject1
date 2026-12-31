"""Hugging Face Hub locations, read from configs/hub.yaml.

The Hub is the only store for large files, so every script gets its repo ids
from here instead of hard-coding them.
"""

from __future__ import annotations

from pathlib import Path

import yaml

DEFAULT_CONFIG = "configs/hub.yaml"


def load_hub_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def repo_id(cfg: dict, key: str) -> str:
    """Full repo id ("namespace/name") for the repo listed under `repos.<key>`."""
    namespace = cfg.get("namespace")
    if not namespace:
        raise ValueError("configs/hub.yaml: set `namespace` to your Hugging Face username first.")
    repos = cfg.get("repos") or {}
    if key not in repos:
        raise KeyError(f"configs/hub.yaml has no repo named {key!r} under `repos`.")
    return f"{namespace}/{repos[key]}"


def retry_upload(error: BaseException) -> bool:
    """True for a failed upload worth repeating: an HTTP or connection error that is not about access or a missing
    repo, whatever HTTP library this huggingface_hub version uses."""
    if isinstance(error, (FileNotFoundError, PermissionError, NotADirectoryError)):
        return False                                    # a local problem: repeating cannot help
    status = getattr(getattr(error, "response", None), "status_code", None)
    if status in (401, 403, 404):
        return False                                    # wrong token or repo: repeating cannot help
    http = type(error).__module__.split(".")[0] in ("httpx", "httpx2", "httpcore", "httpcore2", "requests", "urllib3", "huggingface_hub")
    return http or isinstance(error, OSError)


def upload_folder_retrying(cfg: dict, **kwargs) -> None:
    """HfApi.upload_folder, tried again after an HTTP or connection error (`upload` block of configs/hub.yaml).
    Two sessions that commit to one repo at the same moment make one of the commits fail; the files are unchanged
    locally, so the same upload is simply repeated."""
    import logging
    import time

    from huggingface_hub import HfApi
    tries, wait = cfg["upload"]["tries"], cfg["upload"]["wait_seconds"]
    for attempt in range(1, tries + 1):
        try:
            HfApi().upload_folder(**kwargs)
            return
        except Exception as e:
            if attempt == tries or not retry_upload(e):
                raise
            logging.getLogger("promptrec.hub").warning("upload failed (%s: %s); try %d of %d in %d s",
                                                       type(e).__name__, str(e)[:200], attempt + 1, tries, wait)
            time.sleep(wait)
            wait *= 2
