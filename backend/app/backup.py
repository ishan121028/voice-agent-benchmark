"""Keep the app database (accounts, memories, paper accounts) in a private Hugging Face dataset.

Free hosts such as Hugging Face Spaces wipe the disk on every restart. With BACKUP_REPO and HF_TOKEN set, the
server restores the last copy before it starts and uploads a fresh snapshot whenever the data changed.
"""

from __future__ import annotations

import atexit
import hashlib
import logging
import shutil
import sqlite3
import tempfile
import threading
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)
FILE = "app.db"


class Backup:
    def __init__(self, db_path: str | Path, repo: str, token: str | None = None, every_s: float = 120,
                 api: Any = None) -> None:
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
        self.db_path, self.repo, self.every_s, self.api = Path(db_path), repo, every_s, api
        self._last: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def restore(self) -> bool:
        """Bring back the saved database unless one is already on disk. Network errors propagate on purpose:
        starting empty would later overwrite the good copy."""
        if self.db_path.exists():
            return False
        if not self.api.file_exists(self.repo, FILE, repo_type="dataset"):
            log.info("no saved database in %s; starting fresh", self.repo)
            return False
        saved = self.api.hf_hub_download(self.repo, FILE, repo_type="dataset")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(saved, self.db_path)
        self._last = hashlib.sha256(self.db_path.read_bytes()).hexdigest()
        log.info("restored database from %s", self.repo)
        return True

    def save(self) -> bool:
        """Upload a consistent snapshot if anything changed since the last one."""
        if not self.db_path.exists():
            return False
        with self._lock, tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / FILE
            src, dst = sqlite3.connect(self.db_path), sqlite3.connect(copy)
            try:
                src.backup(dst)
            finally:
                src.close()
                dst.close()
            digest = hashlib.sha256(copy.read_bytes()).hexdigest()
            if digest == self._last:
                return False
            self.api.upload_file(path_or_fileobj=str(copy), path_in_repo=FILE, repo_id=self.repo,
                                 repo_type="dataset", commit_message="Back up app database")
            self._last = digest
            return True

    def _safe_save(self) -> None:
        try:
            self.save()
        except Exception:
            log.exception("database backup failed; will retry")

    def start(self) -> None:
        def loop() -> None:
            while not self._stop.wait(self.every_s):
                self._safe_save()

        threading.Thread(target=loop, name="db-backup", daemon=True).start()
        atexit.register(self._safe_save)
