"""Run isolated T3 diagnostics using the installed common repository."""
import argparse
import json
from pathlib import Path

from tokareconbench.common.diagnostics import run_controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="optional JSON; command arguments override it")
    parser.add_argument("--prepared")
    parser.add_argument("--output")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--source-domains", nargs="+", choices=("SIM", "REAL"))
    for key in ("updates", "train-groups", "validation-groups", "frames-per-group", "batch-size",
                "microbatch-size", "cpu-threads", "seed", "sample-seed", "validation-every", "checkpoint-every"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--device")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    args = vars(parser.parse_args())
    path = args.pop("config")
    config = json.loads(path.read_text(encoding="utf-8")) if path else {}
    if path:
        for name in ("prepared", "output"):
            if name in config and not Path(config[name]).is_absolute():
                config[name] = str((path.parent / config[name]).resolve())
    resume, stop_after = args.pop("resume"), args.pop("stop_after")
    config.update({key: value for key, value in args.items() if value is not None})
    if not config.get("prepared") or not config.get("output"):
        parser.error("--prepared and --output (or their config values) are required")
    result = run_controls(config, resume=resume, stop_after=stop_after)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result["status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
