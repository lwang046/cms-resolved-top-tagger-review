"""Build paired continuous classifier inputs and a mass-plus-flavor baseline."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np
import torch

from compare import canonical, load_models, mass_scores, tag_transition
import resolved_top as rt

COEFFICIENTS = (0., .25, .5, 1., 2., 4., 8.)
TUNING_SPLIT_VERSION = "resolved-top-mass-flavor-v1"


def b_terms(event):
    return {index: float(np.clip(jet[4], 0, 1))
            for index, jet in zip(event["indices"], event["jets"], strict=True)}


def mass_flavor_scores(scores, b_values, strength):
    return {tag: score + strength * b_values[tag[0]] for tag, score in scores.items()}


def leading(scores):
    return min(scores, key=lambda tag: (-scores[tag], tag))


def tuning_fold(event):
    key = json.dumps(event["key"], separators=(",", ":")).encode()
    salt = TUNING_SPLIT_VERSION.encode() + b"\0"
    return "tune" if sha256(salt + key).digest()[0] < 128 else "check"


def source_identity(source):
    """Use the official LFN across redirectors. Local copies can declare their original LFN."""
    raw = source.get("source")
    lfn = source.get("lfn")
    if lfn is not None and not lfn.startswith("/store/"):
        raise ValueError(f"Invalid CMS logical file name {lfn!r}")
    path = urlsplit(raw).path if raw else ""
    if (pos := path.find("/store/")) >= 0:
        if lfn and lfn != path[pos:]:
            raise ValueError("Logical file name disagrees with the NanoAOD source")
        return path[pos:]
    if lfn:
        return lfn
    if not raw:
        raise ValueError("Baseline provenance requires the original NanoAOD source or logical file name")
    if urlsplit(raw).scheme:
        return raw
    return str(Path(raw).resolve())


def tuning_receipt(sources, strength):
    return dict(coefficient=strength, split_version=TUNING_SPLIT_VERSION,
                sources=[dict(source=source_identity(s), prepared_sha256=rt.file_sha256(Path(s["path"])))
                         for s in sources if s["process"] == "fourtop"])


def verify_tuning_independence(config):
    receipt = config.get("mass_flavor_tuning")
    if not receipt or not receipt.get("sources") or receipt.get("split_version") != TUNING_SPLIT_VERSION:
        raise ValueError("Frozen holdout requires a mass_flavor_tuning receipt from the development inputs")
    if receipt.get("coefficient") != config["mass_flavor_coefficient"]:
        raise ValueError("Mass-plus-flavor coefficient differs from its tuning receipt")
    tuned_files = {source_identity(s) for s in receipt["sources"]}
    overlap = tuned_files.intersection(source_identity(s) for s in config["sources"])
    if overlap:
        raise ValueError(f"Mass-plus-flavor tuning and frozen evaluation share NanoAOD files: {sorted(overlap)}")


def tune(sources):
    counts = defaultdict(lambda: [0, 0, 0])
    for source in sources:
        if source["process"] != "fourtop":
            continue
        for event in rt.records(Path(source["path"])):
            if len(event["jets"]) < 8 or not event.get("tops"):
                continue
            truth = canonical(event["tops"])
            sets = {frozenset(tag) for tag in truth}
            scores = mass_scores(event)
            b = b_terms(event)
            fold = tuning_fold(event)
            for strength in COEFFICIENTS:
                tag = leading(mass_flavor_scores(scores, b, strength))
                totals = counts[fold, event["channel"], strength]
                totals[0] += tag in truth
                totals[1] += frozenset(tag) in sets
                totals[2] += 1
    channels = sorted({channel for fold, channel, _ in counts if fold == "tune"})
    if not channels:
        raise ValueError("No high-jet matchable four-top development events for flavor tuning")

    def efficiency(strength):
        return sum(counts["tune", channel, strength][0] / counts["tune", channel, strength][2]
                   for channel in channels) / len(channels)
    selected = max(COEFFICIENTS, key=efficiency)
    rows = [dict(fold=fold, channel=channel, coefficient=strength,
                 correct_assignment=c[0], correct_set=c[1], matchable=c[2])
            for (fold, channel, strength), c in sorted(counts.items())]
    return selected, rows


def score_features(event, scores):
    cap = rt.CHANNEL_CAPS[event["channel"]]
    packings = rt.capped_packings(rt.unique_candidates(scores.keys(), scores.values()), cap)
    return dict(single_top=tag_transition(packings, 1), two_top=tag_transition(packings, 2))


def build(sources, predictors, strength, out, limit):
    counts = Counter()
    feasible = Counter()
    missing = Counter()
    seen = set()
    for source in sources:
        selected = 0
        for event in rt.records(Path(source["path"])):
            key = tuple(event["key"])
            if key in seen:
                raise ValueError("Duplicate event in feature inputs")
            seen.add(key)
            mass = mass_scores(event)
            scores = {name: score_features(event, predictor(event))
                      for name, predictor in predictors.items() if name != "mass"}
            scores["mass"] = score_features(event, mass)
            scores["mass_flavor"] = score_features(event, mass_flavor_scores(mass, b_terms(event), strength))
            possible = len(event["jets"]) >= 6
            assert all((v["two_top"] is not None) == possible for v in scores.values())
            assert all(v["single_top"] is not None for v in scores.values())
            record = dict(key=event["key"], channel=event["channel"], process=source["process"],
                          genWeight=event["genWeight"], njets=len(event["jets"]), n_btags=event["n_btags"],
                          ht=sum(j[0] for j in event["jets"]), two_top_feasible=possible, scores=scores)
            record["mass_flavor_fold"] = tuning_fold(event)
            record["used_for_mass_flavor_tuning"] = bool(
                source["process"] == "fourtop" and len(event["jets"]) >= 8 and event.get("tops")
                and record["mass_flavor_fold"] == "tune"
            )
            out.write(json.dumps(record, allow_nan=False)+"\n")
            group = f"{source['process']}/{event['channel']}"
            counts[group] += 1
            feasible[group] += possible
            missing[group] += not possible
            selected += 1
            if limit is not None and selected >= limit:
                break
    return dict(counts=dict(counts), two_top_feasible=dict(feasible), two_top_missing=dict(missing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared_manifest", type=Path)
    parser.add_argument("checkpoint_manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit-per-source", type=int)
    parser.add_argument("--tuning-receipt", type=Path, help="Record original NanoAOD files and the chosen coefficient.")
    args = parser.parse_args()
    if args.limit_per_source is not None and args.limit_per_source < 1:
        parser.error("The per-source limit must be positive")
    sources = json.loads(args.prepared_manifest.read_text())
    manifest = json.loads(args.checkpoint_manifest.read_text())
    if manifest["input_role"] != "development":
        parser.error("This runner includes development-only flavor tuning")
    torch.set_num_threads(1)
    tick = perf_counter()
    strength, tuning = tune(sources)
    receipt = tuning_receipt(sources, strength) if args.tuning_receipt is not None else None
    if args.tuning_receipt is not None and args.tuning_receipt.exists():
        raise FileExistsError(args.tuning_receipt)
    predictors = load_models(manifest)
    with torch.inference_mode(), rt.new_output(args.output) as out:
        statistics = build(sources, predictors, strength, out, args.limit_per_source)
    if receipt is not None:
        with rt.new_output(args.tuning_receipt) as out:
            json.dump(receipt, out, indent=2, allow_nan=False)
            out.write("\n")
    print(json.dumps(dict(elapsed_seconds=round(perf_counter()-tick, 2), coefficient=strength,
                          tuning=tuning, **statistics), allow_nan=False))


if __name__ == "__main__":
    main()
