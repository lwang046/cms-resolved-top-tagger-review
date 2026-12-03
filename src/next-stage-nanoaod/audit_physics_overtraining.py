"""Read-only audit of the frozen physics checkpoints on their original event split."""
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import roc_curve, auc

import resolved_top as rt


def process(sample):
    if sample.startswith("/TTTT_"):
        return "fourtop"
    if sample.startswith("/TTtoLNu2Q_"):
        return "ttbar_sl"
    if sample.startswith("/TTto2L2Nu_"):
        return "ttbar_os"
    raise ValueError(f"Unknown training process {sample}")


def interval(den, num, rng):
    if not den.sum():
        return None
    values = []
    for _ in range(500):
        pick = rng.integers(len(den), size=len(den))
        count = den[pick].sum()
        if count:
            values.append(num[pick].sum() / count)
    return np.quantile(values, [.025, .975]).tolist()


def summary(rows, threshold):
    p, n = (np.concatenate(items) for items in zip(*[(row[0], row[1]) for row in rows], strict=True))
    rng = np.random.default_rng(20221202)
    den = np.array([[len(s) for s in row[:2]] for row in rows])
    num = np.array([[np.count_nonzero(s > threshold) for s in row[:2]] for row in rows])
    p_count, n_count = map(int, den.sum(axis=0))
    p_pass, n_pass = map(int, num.sum(axis=0))
    losses = np.sort([row[2] for row in rows])
    top_n = min(len(rows) - 1, max(1, math.ceil(.01 * len(rows))))
    result = dict(
        events=len(rows), confirmed_candidates=p_count, fake_candidates=n_count,
        mean_objective=float(losses.mean()),
        median_objective=float(np.median(losses)),
        objective_excluding_top_one_percent=float(losses[:len(rows) - top_n].mean()),
        objective_share_top_one_percent=float(losses[len(rows) - top_n:].sum() / losses.sum())
            if top_n and losses.sum() else None,
        max_objective=float(losses[-1]),
        njet_ge10_events=sum(row[3] >= 10 for row in rows),
        signal_efficiency=p_pass / p_count if p_count else None,
        background_efficiency=n_pass / n_count if n_count else None,
        signal_efficiency_event_bootstrap95=interval(den[:, 0], num[:, 0], rng),
        background_efficiency_event_bootstrap95=interval(den[:, 1], num[:, 1], rng),
    )
    if p_count and n_count:
        fpr, tpr, _ = roc_curve(np.r_[np.ones(p_count), np.zeros(n_count)], np.r_[p, n])
        j = np.searchsorted(fpr, rt.LOW_FAKE_RATE, side="right") - 1
        result.update(auc=float(auc(fpr, tpr)), roc_signal_efficiency_at_2pct=float(tpr[j]))
    return result


def audit(work):
    events_path = work / "training.jsonl"
    provenance = rt.file_sha256(events_path)
    models, configs = {}, {}
    for name in ("candidate", "residual"):
        model_path = work / f"{name}.pt"
        saved = torch.load(model_path, weights_only=True, map_location="cpu")
        if saved["train_input_sha256"] != provenance or saved["split_version"] != rt.SPLIT_VERSION:
            raise ValueError("Audit input differs from original training input")
        models[name] = rt.model_from_checkpoint(saved)
        configs[name] = dict(
            checkpoint_sha256=rt.file_sha256(model_path),
            split_counts=saved["split_counts"],
            threshold=saved["validation_operating_point"]["tau"],
            validation=saved["validation_operating_point"],
        )
    groups = defaultdict(list)
    with torch.inference_mode():
        for e in rt.records(events_path):
            if "tops" not in e or len(e["jets"]) < 3:
                continue
            if e.get("unresolved_global", bool(e.get("unparsed_top_reasons"))) and not e["tops"]:
                continue
            split = rt.partition(e["key"])
            proc = process(e["key"][0])
            for name, model in models.items():
                scores = []
                loss, _ = rt.event_losses(model, e, auxiliary=0., validation_scores=scores)
                row = (*scores[0], float(loss), len(e["jets"]))
                groups[name, split, proc].append(row)
                groups[name, split, "all"].append(row)
    report = dict(training_input_sha256=provenance, models={})
    for name, meta in configs.items():
        threshold = meta["threshold"]
        result = {split: {proc: summary(rows, threshold)
                          for (m, s, proc), rows in groups.items() if (m, s) == (name, split)}
                  for split in meta["split_counts"]}
        for split, expected in meta["split_counts"].items():
            if len(groups[name, split, "all"]) != expected:
                raise ValueError("Audit subset differs from training split counts")
        for key in ("signal_efficiency", "background_efficiency"):
            saved_key = "fake_rate" if key == "background_efficiency" else key
            if not math.isclose(result["validation"]["all"][key], meta["validation"][saved_key]):
                raise ValueError("Audit did not reproduce the selected validation checkpoint")
        report["models"][name] = dict(**meta, splits=result)
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(audit(Path(sys.argv[1])), allow_nan=False))
