"""Collect actual installed wheel notices without downloading code or models.

Run with the project's Python after installing the lockfile. License files are
copied verbatim; this inventory records evidence rather than inferring terms.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    destination = ROOT / "third_party"
    destination.mkdir(parents=True, exist_ok=True)
    packages = []
    for distribution in sorted(metadata.distributions(), key=lambda d: d.metadata["Name"].lower()):
        name = distribution.metadata["Name"]
        if name.lower().replace("_", "-") == "vtubeclip-local":
            continue
        slug = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        notice_dir = destination / "licenses" / slug
        notices = []
        for index, relative in enumerate(distribution.files or []):
            pieces = str(relative).replace("\\", "/").split("/")
            filename = pieces[-1].lower()
            license_file = filename.startswith(("license", "copying", "notice", "authors"))
            if not license_file:
                continue
            source = Path(distribution.locate_file(relative))
            if not source.is_file() or source.stat().st_size > 5_000_000:
                continue
            notice_dir.mkdir(parents=True, exist_ok=True)
            target = notice_dir / f"{index:05d}_{re.sub(r'[^A-Za-z0-9_.-]', '_', source.name)}"
            shutil.copyfile(source, target)
            notices.append(
                {
                    "wheel_path": str(relative).replace("\\", "/"),
                    "notice_path": str(target.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                }
            )
        license_value = distribution.metadata.get("License")
        if license_value:
            notice_dir.mkdir(parents=True, exist_ok=True)
            target = notice_dir / "LICENSE_METADATA.txt"
            target.write_text(license_value + "\n", encoding="utf-8")
            notices.append(
                {
                    "wheel_path": "METADATA:License",
                    "notice_path": str(target.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                }
            )
        packages.append(
            {
                "name": name,
                "version": distribution.version,
                "license_expression": distribution.metadata.get("License-Expression"),
                "license_summary": license_value.splitlines()[0] if license_value else None,
                "license_classifiers": [
                    item
                    for item in distribution.metadata.get_all("Classifier", [])
                    if item.startswith("License ::")
                ],
                "project_urls": distribution.metadata.get_all("Project-URL", []),
                "homepage": distribution.metadata.get("Home-page"),
                "notices": notices,
                "missing_wheel_license_file": not any(n["wheel_path"] != "METADATA:License" for n in notices),
            }
        )
    ffmpeg_notices = []
    for source in sorted((ROOT / ".tools" / "ffmpeg").glob("**/LICENSE")):
        folder = destination / "licenses" / "ffmpeg"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{source.parent.name}_LICENSE.txt"
        shutil.copyfile(source, target)
        ffmpeg_notices.append(
            {
                "build": source.parent.name,
                "notice_path": str(target.relative_to(ROOT)).replace("\\", "/"),
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            }
        )
    result = {
        "inventory_basis": "installed distribution metadata and verbatim wheel notices",
        "python": sys.version,
        "packages": packages,
        "ffmpeg_notices": ffmpeg_notices,
        "note": "Declared license metadata is evidence, not an inference test or a complete binary redistribution audit.",
    }
    (destination / "installed_packages.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Collected {len(packages)} installed package entries and {sum(len(p['notices']) for p in packages)} notices"
    )


if __name__ == "__main__":
    main()
