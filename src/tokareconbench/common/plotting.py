"""Shared figures from common evaluation outputs and history.jsonl.

Every figure is exported as SVG and PNG, with the underlying comparison/history
values in CSV. Runs with different tasks, test populations or preprocessing
contracts are put in separate panels/files. Examples use the evaluator's first
fixed records, including failures; no best-looking-example selection occurs.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .evaluation import COMPATIBILITY_KEYS, aggregate_rows


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    paths = [path.with_suffix(".svg"), path.with_suffix(".png")]
    for target in paths:
        fig.savefig(target, bbox_inches="tight", dpi=160)
    _plt().close(fig)
    return paths


def _csv(path, rows):
    if not rows:
        return []
    names = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    return [Path(path)]


def _key(summary):
    context = summary.get("context", {})
    value = {key: context.get(key) for key in COMPATIBILITY_KEYS}
    value.update(metric_version=summary.get("metric_version"),
                 test_ids_sha256=summary.get("test_ids_sha256"),
                 budget_unit=context.get("budget_unit"))
    return json.dumps(value, sort_keys=True)


def _load(path):
    directory = Path(path)
    if (directory / "metrics.json").exists():
        return json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    with (directory / "records.jsonl").open(encoding="utf-8") as stream:
        return aggregate_rows(json.loads(line) for line in stream if line.strip())


def _label(context):
    model = str(context.get("model", context.get("model_id", "model")))
    parts = [model]
    for key in ("arm", "seed", "draw", "Q"):
        if context.get(key) is not None:
            parts.append(f"{key}={context[key]}")
    return " ".join(parts)


def _metric_columns(summary):
    """Export every scalar endpoint, including excluded GS and failed rows."""
    columns = {}
    for name, endpoint in summary.get("metrics", {}).items():
        columns.update({name: endpoint.get("value"), name + "_status": endpoint.get("status"),
                        name + "_eligible_records": endpoint.get("eligible_records"),
                        name + "_successful_records": endpoint.get("successful_records"),
                        name + "_failed_records": endpoint.get("counts", {}).get("FAIL"),
                        name + "_excluded_records": endpoint.get("counts", {}).get("EXCLUDED"),
                        name + "_failure_rate_group_macro": endpoint.get("failure_rate_group_macro")})
    # Older summaries retain their original contract/version; only name an
    # already existing numeric field, never fabricate a newly added metric.
    if "Rel-L2" not in columns and "field_relative_l2" in columns:
        columns.update({key.replace("field_relative_l2", "Rel-L2", 1): value
                        for key, value in list(columns.items()) if key.startswith("field_relative_l2")})
    return columns


def plot_training_history(path, output_prefix=None):
    """Plot the training log as recorded, without smoothing or lost failures."""
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        return []
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    x = [row.get("update", row.get("step", index + 1)) for index, row in enumerate(rows)]
    y = [row.get("loss") if row.get("loss") is not None else np.nan for row in rows]
    ax.plot(x, y, linewidth=1)
    ax.set(xlabel="Optimizer updates", ylabel="Training loss", title="Recorded training loss")
    ax.grid(alpha=0.2)
    missing = sum(not np.isfinite(value) for value in y)
    if missing:
        ax.text(0.02, 0.98, f"{missing} nonfinite/missing loss records", va="top", transform=ax.transAxes)
    output = Path(output_prefix) if output_prefix else path.with_name("training_loss")
    output.parent.mkdir(parents=True, exist_ok=True)
    return _save(fig, output) + _csv(output.with_suffix(".csv"), rows)


def plot_comparison(summaries, output_prefix):
    """Compare one compatible population; FAIL remains an explicit column."""
    summaries = list(summaries)
    if not summaries:
        return []
    if len({_key(summary) for summary in summaries}) != 1:
        raise ValueError("comparison requires the same task/population/evaluation/normalization contracts")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(max(6, 0.65 * len(summaries)), 4))
    rows, values, labels, statuses = [], [], [], []
    for summary in summaries:
        context = summary.get("context", {})
        endpoint = summary["metrics"]["field_relative_l2"]
        label = _label(context)
        status, value = endpoint["status"], endpoint["value"]
        labels.append(label)
        statuses.append(status)
        values.append(value if status == "PASS" and value is not None else np.nan)
        rows.append({**{k: v for k, v in context.items() if not isinstance(v, (dict, list))},
                     **_metric_columns(summary),
                     "field_relative_l2": value, "status": status,
                     "failed_records": endpoint["counts"]["FAIL"],
                     "eligible_records": endpoint["eligible_records"],
                     "groups": summary["groups"], "test_ids_sha256": summary["test_ids_sha256"]})
        for name, geometric in summary.get("geometry", {}).items():
            rows[-1].update({name: geometric.get("value"),
                             name + "_status": geometric.get("status"),
                             name + "_eligible_records": geometric.get("eligible_records"),
                             name + "_failed_records": geometric.get("counts", {}).get("FAIL"),
                             name + "_success_coverage": geometric.get("success_coverage"),
                             name + "_conditional_success_group_macro": geometric.get("conditional_success_group_macro")})
        rows[-1]["topology_accuracy_group_macro"] = summary.get("geometry", {}).get("topology_error", {}).get("accuracy_group_macro")
    ax.bar(np.arange(len(values)), values, color="#326a9b")
    height = max((value for value in values if np.isfinite(value)), default=1.0) * 1.1 or 1.0
    for index, status in enumerate(statuses):
        if status != "PASS":
            ax.text(index, height, status, ha="center", va="bottom", rotation=90, color="#b3272b")
    ax.set_ylim(0, height * 1.35)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    context = summaries[0].get("context", {})
    title = " ".join(str(context.get(key) or "") for key in
                     ("task", "phase", "evaluation_domain", "evaluation_split")).strip()
    ax.set(ylabel="Rel-L2 (native area, gauge aligned; group macro)",
           title=title)
    ax.grid(axis="y", alpha=0.2)
    return _save(fig, output_prefix) + _csv(Path(output_prefix).with_suffix(".csv"), rows)


def plot_budget_curves(summaries, output_prefix):
    """Plot transfer/scratch errors at actual Q, retaining seed/draw identities.

No interpolation fills missing budgets. A failed point appears as FAIL in the
CSV and as an explicit marker. Errors are not converted into zero gains.
    """
    summaries = [summary for summary in summaries if summary.get("context", {}).get("Q") is not None]
    if not summaries:
        return []
    if len({_key(summary) for summary in summaries}) != 1:
        raise ValueError("budget curves require one fixed test population and preprocessing contract")
    series, rows = defaultdict(list), []
    for summary in summaries:
        context = summary["context"]
        endpoint = summary["metrics"]["field_relative_l2"]
        key = tuple(context.get(k) for k in ("model", "model_id", "arm", "seed", "draw"))
        q = context["Q"]
        if not isinstance(q, (int, float)):
            continue
        value = endpoint["value"] if endpoint["status"] == "PASS" else None
        series[key].append((q, value, endpoint["status"], context))
        rows.append({"model": context.get("model", context.get("model_id")),
                     "arm": context.get("arm"), "seed": context.get("seed"), "draw": context.get("draw"),
                     "Q": q, "field_relative_l2": value, "status": endpoint["status"],
                     "budget_unit": context.get("budget_unit", "frame"), **_metric_columns(summary)})
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    fail_height = max((row["field_relative_l2"] for row in rows if row["field_relative_l2"] is not None), default=1.0) * 1.1 or 1.0
    for points in series.values():
        points.sort(key=lambda item: item[0])
        label_context = dict(points[0][3])
        label_context.pop("Q", None)
        line, = ax.plot([p[0] for p in points], [np.nan if p[1] is None else p[1] for p in points],
                        marker="o", label=_label(label_context))
        for q, value, status, _ in points:
            if value is None:
                ax.scatter([q], [fail_height], marker="x", color=line.get_color())
                ax.annotate(status, (q, fail_height), fontsize=7, rotation=45)
    unit = summaries[0]["context"].get("budget_unit", "frame")
    ax.set(xlabel="K (distinct target shots)" if unit == "shot" else "Q (distinct target records)",
           ylabel="Rel-L2 (native area, gauge aligned; group macro)")
    ax.grid(alpha=0.2)
    if series:
        ax.legend(fontsize=7)
    return _save(fig, output_prefix) + _csv(Path(output_prefix).with_suffix(".csv"), rows)


def plot_examples(example_dir, output_dir):
    """Plot fixed native reference/prediction/gauge-corrected signed error."""
    plt = _plt()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    files = []
    for path in sorted(Path(example_dir).glob("*.npz")):
        with np.load(path, allow_pickle=False) as example:
            r, z, mask = example["r"], example["z"], example["mask"]
            reference = np.where(mask, example["reference"], np.nan)
            prediction = np.where(mask, example["prediction"] + float(example["additive_shift"]), np.nan)
            sample_id = str(example["sample_id"])
        error = prediction - reference
        combined = np.r_[reference.ravel(), prediction.ravel()]
        finite = combined[np.isfinite(combined)]
        lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (-1.0, 1.0)
        if lo == hi:
            lo, hi = lo - 1.0, hi + 1.0
        finite_error = np.abs(error[np.isfinite(error)])
        span = float(finite_error.max()) if finite_error.size else 1.0
        span = span or np.finfo(float).eps
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), constrained_layout=True)
        for index, (ax, values, title) in enumerate(zip(axes, (reference, prediction, error),
                                                      ("Reference", "Prediction (+ gauge offset)", "Signed error"))):
            artist = ax.pcolormesh(r, z, values, shading="auto",
                                  cmap="RdBu_r" if index == 2 else "viridis",
                                  vmin=-span if index == 2 else lo, vmax=span if index == 2 else hi)
            ax.set(title=title, xlabel="R [m]", ylabel="Z [m]", aspect="equal")
            if not np.isfinite(values).any():
                ax.text(0.5, 0.5, "UNAVAILABLE / FAIL", transform=ax.transAxes, ha="center")
            fig.colorbar(artist, ax=ax, label="psi [Wb/rad]", shrink=0.75)
        fig.suptitle(sample_id, fontsize=9)
        files += _save(fig, output / path.stem)
    return files


def plot_results(result_dirs, output_dir):
    """Generate all common figures, separating incompatible runs automatically."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    groups, files = defaultdict(list), []
    for directory in map(Path, result_dirs):
        summary = _load(directory)
        groups[_key(summary)].append(summary)
        run_tag = hashlib.sha256(str(directory.resolve()).encode()).hexdigest()[:10]
        for history in (directory / "history.jsonl", directory.parent / "history.jsonl"):
            if history.exists():
                files += plot_training_history(history, output / f"{run_tag}-loss")
                break
        if (directory / "examples").is_dir():
            files += plot_examples(directory / "examples", output / f"{run_tag}-examples")
    for contract, summaries in groups.items():
        tag = hashlib.sha256(contract.encode()).hexdigest()[:10]
        files += plot_comparison(summaries, output / f"{tag}-comparison")
        files += plot_budget_curves(summaries, output / f"{tag}-budget")
    return files
