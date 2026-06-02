from __future__ import annotations

from pathlib import Path

from lbi.secret_guard import scan


def test_secret_guard_finds_password(tmp_path: Path):
    payload = "password" + "='example_fake_secret_123'\n"
    (tmp_path / "x.py").write_text(payload, encoding="utf-8")
    findings = scan(tmp_path)
    assert findings


def test_secret_guard_scans_public_manifests(tmp_path: Path):
    manifest_dir = tmp_path / "data" / "manifest"
    manifest_dir.mkdir(parents=True)
    payload = "api_key" + "='example_fake_secret_1234567890'\n"
    (manifest_dir / "x.json").write_text(payload, encoding="utf-8")
    assert scan(tmp_path)
