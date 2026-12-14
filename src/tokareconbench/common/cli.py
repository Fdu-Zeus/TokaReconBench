"""The public T1--T5 entry point; expensive preparation is an explicit command."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
from types import SimpleNamespace

from .config import load_config, MODEL_NAMES, TASKS


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prepare(config):
    from .data import prepare_bundle
    options = dict(config["prepare"])
    output = Path(config["prepared"]).parent
    return {"prepared": str(prepare_bundle(output=output, **options))}


def normalize(config):
    from .data import PreparedDataset
    from .preprocessing import Preprocessor
    task = config["task"]
    if config["phase"] in ("target", "zero_shot"):
        raise ValueError("target and scratch load the source checkpoint's normalizer; run normalize for the source once")
    source = TASKS[task]["source"]
    roles = ("train", "validation") if task == "T3" else "train"
    scales = config.get("scales")
    if isinstance(scales, str): scales = _read(scales)
    if task in ("T4", "T5") and scales is None:
        if "reference_field_t" not in config:
            raise ValueError("cross-device normalization needs scales or explicit reference_field_t")
        # A fixed unit reference, not an estimate of Bt or target signal statistics.
        scales = {}
        for domain in (source, TASKS[task]["target"]):
            with PreparedDataset(config["prepared"], domain, "train", task=task) as dataset:
                frame = dataset[0]
                scales[domain] = {"r0": float((frame.r[0] + frame.r[-1]) / 2),
                    "z0": float((frame.z[0] + frame.z[-1]) / 2),
                    "a0": float(max(frame.r[-1] - frame.r[0], frame.z[-1] - frame.z[0]) / 2),
                    "b0": float(config["reference_field_t"]),
                    "scale_id": domain + "-native-grid-fixed-field-v1",
                    "source_release_id": dataset.description["release"]}
        print(json.dumps({"fixed_geometry_scales": scales}, ensure_ascii=False), flush=True)
    with PreparedDataset(config["prepared"], source, roles, task=task) as dataset:
        def factory():
            started = time.monotonic()
            for count, frame in enumerate(dataset.iter_frames(), 1):
                # T3 has no source selection; both SIM development roles are its declared training pool.
                if task == "T3":
                    frame = replace(frame, record={**frame.record, "original_role": frame.record["role"], "role": "train"})
                yield frame
                if count % 10000 == 0:
                    print(json.dumps({"stage": "normalizer_statistics", "records": count,
                        "total": len(dataset), "seconds": round(time.monotonic() - started, 1)}), flush=True)
        def iter_selected(selected):
            # The same group ordinals and order as the full pass, without
            # rereading hundreds of thousands of unused calibration frames.
            positions, ids = {}, []
            for row in dataset.records:
                position = positions.get(row.group_id, 0)
                positions[row.group_id] = position + 1
                if position in selected.get(row.group_id, ()):
                    ids.append(row.record_id)
            for start in range(0, len(ids), 32):
                for frame in dataset.read_batch(ids[start:start + 32]):
                    if task == "T3":
                        frame = replace(frame, record={**frame.record, "original_role": frame.record["role"], "role": "train"})
                    yield frame
        factory.iter_selected = iter_selected
        def iter_statistics():
            started = time.monotonic()
            for count, frame in enumerate(dataset.iter_statistics_frames(), 1):
                if task == "T3":
                    frame = SimpleNamespace(sample=frame.sample,
                        record={**frame.record, "original_role": frame.record["role"], "role": "train"})
                yield frame
                if count % 10000 == 0:
                    print(json.dumps({"stage": "normalizer_statistics", "records": count,
                        "total": len(dataset), "seconds": round(time.monotonic() - started, 1)}), flush=True)
        factory.iter_statistics = iter_statistics
        processor = Preprocessor.fit(factory, task, scales, source_domain=source,
            postview_limit=config.get("postview_limit", 256), calibration_seed=config.get("calibration_seed", 1101))
        processor.save(config["normalizer"])
    return {"normalizer": config["normalizer"], "identity": processor.identity}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tokareconbench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="list the eleven shared model implementations")
    for name in ("prepare", "normalize", "train"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True)
        command.add_argument("--prepared")
        command.add_argument("--normalizer")
        if name == "train":
            for option in ("model", "device", "output", "parent", "arm", "phase"):
                command.add_argument("--" + option)
            for option in ("seed", "updates", "draw"):
                command.add_argument("--" + option, type=int)
            command.add_argument("--budget")
            command.add_argument("--resume")
            command.add_argument("--stop-after", type=int)
    command = commands.add_parser("evaluate")
    command.add_argument("--checkpoint", required=True)
    command.add_argument("--config")
    command.add_argument("--output")
    command.add_argument("--device")
    command.add_argument("--prepared")
    command.add_argument("--split", choices=("train", "validation", "test"), default="test")
    command.add_argument("--domain", choices=("SIM", "REAL"),
                         help="T3 only: SIM source diagnostics or REAL reference evaluation (default REAL)")
    command.add_argument("--target", action="store_true", help="evaluate a T4/T5 source checkpoint zero-shot on the target")
    command.add_argument("--geometry", action="store_true")
    command.add_argument("--max-records", type=int)
    command = commands.add_parser("plot")
    command.add_argument("--runs", nargs="+", required=True)
    command.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "models": result = list(MODEL_NAMES)
    elif args.command == "plot":
        from .plotting import plot_results
        result = [str(path) for path in plot_results(args.runs, args.output)]
    elif args.command == "evaluate":
        from .training import evaluate
        config = load_config(args.config) if args.config else {}
        for name in ("device", "prepared"):
            if getattr(args, name): config[name] = getattr(args, name)
        if args.target: config.update(phase="zero_shot", arm="transfer", actual_budget=0)
        result = evaluate(args.checkpoint, config, output=args.output, split=args.split,
                          geometry=args.geometry, max_records=args.max_records, domain=args.domain)
    else:
        overrides = {k: v for k, v in vars(args).items()
                     if k not in ("command", "config", "resume", "stop_after") and v is not None}
        config = load_config(args.config, overrides)
        if args.command == "prepare": result = prepare(config)
        elif args.command == "normalize": result = normalize(config)
        else:
            from .training import train
            result = train(config, resume=args.resume, stop_after=args.stop_after)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return result


def entrypoint():
    main()


if __name__ == "__main__": entrypoint()
