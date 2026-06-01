from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    raw: dict[str, Any]
    config_path: Path
    root: Path

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def manifest_dir(self) -> Path:
        return self.root / self.raw["outputs"]["manifest_dir"]

    @property
    def figure_dir(self) -> Path:
        return self.root / self.raw["outputs"]["figure_dir"]

    @property
    def table_dir(self) -> Path:
        return self.root / self.raw["outputs"]["table_dir"]

    @property
    def dashboard_dir(self) -> Path:
        return self.root / self.raw["outputs"]["dashboard_dir"]


def load_config(path: str | Path = "configs/project.yml") -> ProjectConfig:
    config_path = Path(path).resolve()
    root = config_path.parents[1] if config_path.parent.name == "configs" else Path.cwd().resolve()
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return ProjectConfig(raw=raw, config_path=config_path, root=root)


def ensure_tree(cfg: ProjectConfig) -> None:
    for path in [
        cfg.raw_dir,
        cfg.interim_dir,
        cfg.processed_dir,
        cfg.manifest_dir,
        cfg.figure_dir,
        cfg.table_dir,
        cfg.dashboard_dir,
        cfg.root / "logs",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def assert_inside_root(cfg: ProjectConfig, path: str | Path) -> Path:
    resolved = Path(path).resolve()
    root = cfg.root.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"Refusing to operate outside project root: {resolved}")
    return resolved

