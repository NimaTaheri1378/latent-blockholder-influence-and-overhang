from __future__ import annotations

import re
from pathlib import Path


SKIP_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "logs",
    "artifacts",
}

SKIP_PATH_PREFIXES = (
    ("data", "raw"),
    ("data", "interim"),
    ("data", "processed"),
    ("data", "external"),
    ("data", "cache"),
)

TEXT_SUFFIXES = {
    ".py",
    ".ps1",
    ".sh",
    ".yml",
    ".yaml",
    ".toml",
    ".md",
    ".txt",
    ".json",
    ".cfg",
    ".ini",
}

PATTERNS = [
    re.compile(r"(?i)(password|passwd|pwd)\s*[:=]\s*['\"]?[^'\"\s]{6,}"),
    re.compile(r"(?i)(api[_-]?key|secret|token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}"),
    re.compile(r"(?i)(wrds_password|wrds_pass|wrds_pwd)\s*[:=]\s*['\"]?[^'\"\s]{6,}"),
    re.compile(r"(?i)(bearer|token)\s+[A-Za-z0-9_\-.]{24,}"),
    re.compile(r"(?i)(key|secret|token|password).{0,20}[A-Fa-f0-9]{32,}"),
]


def iter_text_files(root: Path):
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel_path = path.relative_to(root)
        rel_parts = set(rel_path.parts)
        if rel_parts & SKIP_DIRS:
            continue
        if rel_path.parts[:2] in SKIP_PATH_PREFIXES:
            continue
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in {".gitignore", ".env.example"}:
            yield path


def scan(root: Path) -> list[tuple[Path, int, str]]:
    findings: list[tuple[Path, int, str]] = []
    for path in iter_text_files(root):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for i, line in enumerate(lines, start=1):
            if "your.email@example.com" in line or "FRED_API_KEY=\"\"" in line:
                continue
            if "not_safe_value" in line:
                continue
            for pattern in PATTERNS:
                if pattern.search(line):
                    findings.append((path, i, line.strip()[:160]))
                    break
    return findings
