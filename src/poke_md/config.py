"""Project configuration, paths, and Showdown Regulation M-D format detection."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

DEFAULT_FORMAT_ID = "gen9championsbssregmd"


def _to_showdown_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def detect_reg_md_format_id(
    showdown_dir: str | Path,
    fallback: str = DEFAULT_FORMAT_ID,
) -> str:
    """Inspect Showdown's config/formats.ts to locate the exact Champions Reg M-D Singles format ID.

    Falls back to ``fallback`` if Showdown is not cloned yet or no matching entry is found.
    """
    formats_path = Path(showdown_dir) / "config" / "formats.ts"
    if not formats_path.exists():
        return fallback

    text = formats_path.read_text(encoding="utf-8", errors="ignore")
    names = re.findall(r'name:\s*["\']([^"\']+)["\']', text)

    # Priority 1: exact Champions + BSS/Singles + Reg M-D
    candidates: list[tuple[int, str]] = []
    for name in names:
        fmt_id = _to_showdown_id(name)
        if "champions" not in fmt_id:
            continue
        is_doubles = any(tok in fmt_id for tok in ("vgc", "doubles", "double"))
        is_md = "regmd" in fmt_id or "regulationmd" in fmt_id
        is_bss = "bss" in fmt_id or "singles" in fmt_id or "battlestadiumsingles" in fmt_id
        if is_md and is_bss and not is_doubles:
            candidates.append((100, fmt_id))
        elif is_md and not is_doubles:
            candidates.append((80, fmt_id))
        elif is_bss and not is_doubles:
            candidates.append((50, fmt_id))

    if not candidates:
        return fallback
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


@dataclass
class ProjectConfig:
    """Central configuration for both local development and Google Colab Pro."""

    repo_dir: Path
    showdown_dir: Path
    data_dir: Path
    work_dir: Path
    format_id: str = DEFAULT_FORMAT_ID
    num_workers: int = field(default_factory=lambda: max(1, (os.cpu_count() or 2) - 1))

    @classmethod
    def for_local(
        cls,
        repo_dir: str | Path = ".",
        format_id: Optional[str] = None,
    ) -> "ProjectConfig":
        root = Path(repo_dir).resolve()
        showdown = root / "third_party" / "pokemon-showdown"
        resolved_fmt = format_id or detect_reg_md_format_id(showdown)
        return cls(
            repo_dir=root,
            showdown_dir=showdown,
            data_dir=root / "data",
            work_dir=root / "runs",
            format_id=resolved_fmt,
        )

    @classmethod
    def for_colab(
        cls,
        drive_root: str | Path = "/content/drive/MyDrive/poke_md",
        repo_dir: str | Path = "/content/poke",
        format_id: Optional[str] = None,
    ) -> "ProjectConfig":
        root = Path(repo_dir).resolve()
        showdown = root / "third_party" / "pokemon-showdown"
        work = Path(drive_root)
        work.mkdir(parents=True, exist_ok=True)
        resolved_fmt = format_id or detect_reg_md_format_id(showdown)
        return cls(
            repo_dir=root,
            showdown_dir=showdown,
            data_dir=root / "data",
            work_dir=work,
            format_id=resolved_fmt,
        )

    def detect_format_id(self) -> str:
        """Re-scan Showdown's config/formats.ts and update ``self.format_id``."""
        self.format_id = detect_reg_md_format_id(self.showdown_dir, fallback=self.format_id)
        return self.format_id

    @property
    def meta_pool_path(self) -> Path:
        return self.data_dir / "reg_md_meta_pool.json"

    @property
    def full_dex_pool_path(self) -> Path:
        return self.data_dir / "reg_md_full_dex_pool.json"

    @property
    def checkpoints_dir(self) -> Path:
        path = self.work_dir / "checkpoints"
        path.mkdir(parents=True, exist_ok=True)
        return path
