"""Write or verify the byte-exact public protocol manifest."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(root=ROOT):
    paths = [root / "PROTOCOL.md", root / "scripts/timestamp_proof.py", root / "trading_eval/fees_us.json", *(root / "trading_eval").glob("*.py")]
    return {path.relative_to(root).as_posix(): sha256(path) for path in sorted(paths)}


def verify(root=ROOT):
    manifest = root / "protocol_manifest.json"
    frozen = json.loads(manifest.read_text(encoding="utf-8"))
    current = freeze(root)
    changed = [p for p in sorted(frozen.keys() | current.keys()) if frozen.get(p) != current.get(p)]
    if changed:
        raise ValueError("Protocol manifest mismatch: " + ", ".join(changed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.write:
        with NamedTemporaryFile(mode="w", dir=ROOT, encoding="utf-8", delete=False) as out:
            json.dump(freeze(), out, indent=2, sort_keys=True)
            out.write("\n")
        os.replace(out.name, ROOT / "protocol_manifest.json")
    try:
        verify()
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print("Verified protocol_manifest.json")


if __name__ == "__main__":
    main()
