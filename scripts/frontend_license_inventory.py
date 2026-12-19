"""Collect metadata and notices from the actual npm lock and installed packages."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    frontend = ROOT / "frontend"
    lock = json.loads((frontend / "package-lock.json").read_text(encoding="utf-8"))
    packages = []
    for relative, locked in sorted(lock.get("packages", {}).items()):
        if not relative:
            continue
        folder = frontend / relative
        package_file = folder / "package.json"
        if not package_file.is_file():
            packages.append({"package_path": relative, "version": locked.get("version"), "installed": False})
            continue
        package = json.loads(package_file.read_text(encoding="utf-8"))
        name = package.get("name", relative)
        destination = ROOT / "third_party" / "frontend_licenses" / re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        notices = []
        for source in sorted(folder.iterdir()):
            if (
                not source.is_file()
                or not source.name.lower().startswith(("license", "copying", "notice", "authors"))
                or source.stat().st_size > 5_000_000
            ):
                continue
            destination.mkdir(parents=True, exist_ok=True)
            target = destination / source.name
            shutil.copyfile(source, target)
            notices.append(
                {
                    "notice_path": target.relative_to(ROOT).as_posix(),
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                }
            )
        packages.append(
            {
                "name": name,
                "version": package.get("version"),
                "package_path": relative,
                "license_metadata": package.get("license"),
                "development": bool(locked.get("dev")),
                "installed": True,
                "notices": notices,
            }
        )
    output = ROOT / "third_party" / "frontend_inventory.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "lockfile_sha256": hashlib.sha256((frontend / "package-lock.json").read_bytes()).hexdigest(),
                "packages": packages,
                "note": "Actual npm metadata/notices; optional packages missing on this platform are recorded separately.",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Frontend inventory: {sum(p['installed'] for p in packages)} installed packages")


if __name__ == "__main__":
    main()
