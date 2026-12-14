"""Fetch the three locked GNOT numerical sources once, before training."""
import argparse
import sys
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tokareconbench.gnot_lock import UPSTREAM_COMMIT as COMMIT, UPSTREAM_FILES, verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "third_party/optional/GNOT")
    parser.add_argument("--source", type=Path, help="reuse an existing locked snapshot offline")
    args = parser.parse_args()
    for relative in UPSTREAM_FILES:
        path = args.output / relative
        if path.is_file() and verified(relative, path.read_bytes()):
            print("ready", relative); continue
        if args.source:
            raw = (args.source / relative).read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/thu-ml/GNOT/{COMMIT}/{relative}"
            with urlopen(url, timeout=60) as response: raw = response.read()
        if not verified(relative, raw):
            raise ValueError("upstream digest changed: " + relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        print("ready", relative)


if __name__ == "__main__": main()
