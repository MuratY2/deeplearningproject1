import pytest

import promptrec.hub as hub
from promptrec.hub import load_hub_config, repo_id, retry_upload, upload_folder_retrying


def test_repo_id():
    cfg = {"namespace": "me", "private": True, "repos": {"dataset": "ds"}}
    assert repo_id(cfg, "dataset") == "me/ds"


def test_repo_id_needs_namespace():
    with pytest.raises(ValueError):
        repo_id({"namespace": None, "repos": {"dataset": "ds"}}, "dataset")


def test_repo_id_unknown_key():
    with pytest.raises(KeyError):
        repo_id({"namespace": "me", "repos": {}}, "checkpoints")


def test_committed_config_is_private():
    cfg = load_hub_config()
    assert cfg["private"] is True
    assert "dataset" in cfg["repos"]


class _Response:
    def __init__(self, status):
        self.status_code = status


class _HttpError(OSError):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.response = _Response(status)


def test_which_upload_errors_are_repeated():
    assert retry_upload(_HttpError(412)) and retry_upload(_HttpError(503)) and retry_upload(ConnectionResetError())
    assert not retry_upload(_HttpError(401)) and not retry_upload(_HttpError(404))
    assert not retry_upload(FileNotFoundError()) and not retry_upload(ValueError("bad argument"))


def test_upload_is_repeated_after_a_failed_commit(monkeypatch):
    import huggingface_hub
    calls, waits = [], []

    class Api:
        def upload_folder(self, **kwargs):
            calls.append(kwargs)
            if len(calls) < 3:
                raise _HttpError(412)                   # "a commit has happened since": another session committed first

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr("time.sleep", waits.append)
    cfg = load_hub_config()
    upload_folder_retrying(cfg, folder_path="x", repo_id="me/ds")
    assert len(calls) == 3 and waits == [cfg["upload"]["wait_seconds"], 2 * cfg["upload"]["wait_seconds"]]
    calls.clear()

    class Denied:
        def upload_folder(self, **kwargs):
            calls.append(kwargs)
            raise _HttpError(403)

    monkeypatch.setattr(huggingface_hub, "HfApi", Denied)
    with pytest.raises(OSError):
        upload_folder_retrying(cfg, folder_path="x", repo_id="me/ds")
    assert len(calls) == 1                              # no access: not repeated
