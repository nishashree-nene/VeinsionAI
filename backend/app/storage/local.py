from __future__ import annotations

from pathlib import Path, PurePosixPath


class LocalObjectStorage:
    """Local filesystem object storage adapter with path-traversal protection."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir.resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_key(self, key: str) -> Path:
        # Reject absolute paths or parent traversal
        normalized = PurePosixPath(key)
        if normalized.is_absolute() or ".." in normalized.parts:
            raise ValueError(f"Invalid storage key: {key}")
        target = (self.root_dir / Path(*normalized.parts)).resolve()
        try:
            target.relative_to(self.root_dir)
        except ValueError as exc:
            raise ValueError(f"Storage key escapes root directory: {key}") from exc
        return target

    def put(self, key: str, data: bytes) -> str:
        target = self._resolve_key(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write via temporary file in the same directory
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        tmp_path.write_bytes(data)
        tmp_path.replace(target)
        return key

    def get(self, key: str) -> bytes:
        target = self._resolve_key(key)
        return target.read_bytes()

    def exists(self, key: str) -> bool:
        target = self._resolve_key(key)
        return target.is_file()

    def delete(self, key: str) -> bool:
        target = self._resolve_key(key)
        if target.is_file():
            target.unlink()
            return True
        return False

    def list_keys(self, prefix: str = "") -> list[str]:
        base = self.root_dir if not prefix else self._resolve_key(prefix)
        if not base.exists():
            return []
        keys: list[str] = []
        for path in base.rglob("*"):
            if path.is_file() and not path.name.endswith(".tmp"):
                keys.append(path.relative_to(self.root_dir).as_posix())
        return sorted(keys)
