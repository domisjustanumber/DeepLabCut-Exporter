"""Make the zip that FreeMoCap downloads: `uv run python pack.py FILE.zip`.

It prints what the list file of a plugin source needs: the SHA-256 of the zip and of each file in it. The same files give the same zip.
"""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).parent


def pack(target: Path) -> dict:
    names = ["pyproject.toml", "uv.lock", ".python-version"]
    files = [HERE / name for name in names] + [*HERE.glob("*.whl"), *HERE.glob("deeplabcut_plugin/*.py")]
    contents = {file.relative_to(HERE).as_posix(): file.read_bytes() for file in files}
    contents["LICENSE"] = (HERE.parent / "LICENSE").read_bytes()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(contents.items()):
            entry = zipfile.ZipInfo(name)  # it has a fixed date
            entry.create_system = 3  # else the zip of Windows differs
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, data, zipfile.ZIP_DEFLATED)
    return {
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(contents.items())},
    }


if __name__ == "__main__":
    print(json.dumps(pack(Path(sys.argv[1])), indent=2))
