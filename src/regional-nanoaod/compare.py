"""Compare frozen taggers and a mass score in matched reconstructed regions."""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest
import torch

from census import region
import resolved_top as rt
from resolved_top import tag_transition


def mass_scores(event):
    jets = np.asarray(event["jets"])
    pt, eta, phi, mass = jets[:, :4].T
    four = np.column_stack((np.hypot(pt * np.cosh(eta), mass),
                            pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)))
    triples = np.asarray(list(combinations(range(len(jets)), 3)))
    roles = np.concatenate([triples[:, p] for p in ((0, 1, 2), (1, 0, 2), (2, 0, 1))])
    daughter_vectors = four[roles]
    w = daughter_vectors[:, 1:].sum(axis=1)
    top = w + daughter_vectors[:, 0]

    def masses(vectors):
        squared = vectors[:, 0] ** 2 - (vectors[:, 1:] ** 2).sum(axis=1)
        return np.sqrt(np.maximum(squared, 0))

    values = -((masses(w) - 80.4) / 15) ** 2 - ((masses(top) - 172.5) / 25) ** 2
    indices = event["indices"]
    return {(indices[b], *sorted((indices[j], indices[k]))): v
            for (b, j, k), v in zip(roles, values.tolist(), strict=True)}


def calibration_threshold(rows, required, target):
    thresholds = [tag_transition(row[4], required) for row in rows]
    return rt.select_background_cut([t for t in thresholds if t is not None], len(rows), target)


def group_key(event):
    key = json.dumps(event["key"], separators=(",", ":")).encode()
    digest = hashlib.sha256(b"regional-development-v1\0" + key).digest()
    return "calibration" if digest[0] < 128 else "evaluation"


def canonical(triples):
    return {(b, *sorted((j, k))) for b, j, k in triples}


def take_profile(event, scores, cap):
    lead = min(scores, key=lambda tag: (-scores[tag], tag))
    truth = canonical(event.get("tops", []))
    masked = canonical(event.get("masked_tops", []))
    flags = dict(truth=truth, masked=masked,
                 labeled="tops" in event, leading_score=scores[lead],
                 global_unknown="tops" not in event or event.get("unresolved_global", False),
                 unknown_jets=set(event.get("unresolved_jets", [])))
    return lead, flags, rt.capped_packings(rt.unique_candidates(scores.keys(), scores.values()), cap)


def summary(rows, tau=None, needed=None):
    diagnostics = defaultdict(lambda: [[], []])
    counts = Counter()
    for _, _, weight, (lead, flags), packings in rows:
        truth = flags["truth"]

        def record(metric, passed):
            diagnostics[metric][0].append(bool(passed))
            diagnostics[metric][1].append(weight)

        record("has_matchable_top", truth)
        record("has_labeled_truth", flags["labeled"])
        if truth:
            same_set = set(lead) in [set(tag) for tag in truth]
            record("leading_correct_jet_set_given_matchable", same_set)
            record("leading_correct_assignment_given_matchable", lead in truth)
            if same_set:
                record("leading_correct_b_role_given_correct_jet_set", lead in truth)
        if tau is None:
            continue
        chosen = rt.pick_capped_assignment(packings, tau)
        record("event_pass", len(chosen) >= needed)
        counts[str(len(chosen))] += 1
        correct = len(truth.intersection(chosen))
        record("confirmed_recovery_inclusive", correct >= needed)
        if len(truth) >= needed:
            record("confirmed_recovery_given_matchable", correct >= needed)
        if lead in truth:
            record("leading_correct_assignment_passes_score_cut", flags["leading_score"] > tau)
            if flags["leading_score"] > tau:
                record("leading_correct_assignment_survives_disjoint_decode", lead in chosen)
        wrong = any(
            tag not in truth and tag not in flags["masked"]
            and not rt.unresolved_assignment(tag, flags["unknown_jets"], flags["global_unknown"])
            for tag in chosen
        )
        record("has_known_wrong_tag", wrong)
        if truth:
            record("genuine_top_plus_known_wrong_given_matchable", correct > 0 and wrong)
    results = {}
    for metric, (outcomes, weights) in diagnostics.items():
        out = rt.rate(outcomes, weights)
        ci = binomtest(out["passed"], out["total"]).proportion_ci(method="wilson")
        results[metric] = dict(out, wilson95=[ci.low, ci.high])
    return dict(selected=len(rows), diagnostics=results, tag_multiplicity=dict(sorted(counts.items())))


def compare_region(rows, target, min_calibration):
    calibration = [row for row in rows if row[0] == "calibration"]
    evaluation = defaultdict(list)
    for row in rows:
        if row[0] == "evaluation":
            evaluation[row[1]].append(row)
    report = dict(calibration_selected=len(calibration),
                  ranking={process: summary(events) for process, events in evaluation.items()}, cuts={})
    for required in (1, 2):
        result = report["cuts"][str(required)] = {}
        if len(calibration) < min_calibration:
            result["status"] = "insufficient_calibration_events"
            continue
        tau = calibration_threshold(calibration, required, target)
        if tau is None:
            result["status"] = "no_feasible_background_packing"
            continue
        cal = summary(calibration, tau, required)
        assert cal["diagnostics"]["event_pass"]["rate"] <= target
        result.update(status="calibrated", tau=tau, calibration=cal,
                      evaluation={p: summary(events, tau, required) for p, events in evaluation.items()})
    return report


def load_models(manifest):
    predictors = {"mass": mass_scores}
    expected_training = manifest.get("provenance", {}).get("training_input_sha256")
    for name, metadata in manifest["models"].items():
        path = Path(metadata["persistent_checkpoint"])
        if rt.file_sha256(path) != metadata["sha256"]:
            raise ValueError(f"Checkpoint checksum differs for {name}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["flavors"] != manifest["features"]:
            raise ValueError(f"Flavor branches differ for {name}")
        expected_architecture = metadata.get("architecture", name if name in rt.PHYSICS_ARCHITECTURES else None)
        if expected_architecture is not None and saved.get("architecture", "legacy") != expected_architecture:
            raise ValueError(f"Checkpoint architecture differs for {name}")
        if expected_training is not None and (saved.get("train_input_sha256") != expected_training
                                              or saved.get("split_version") != rt.SPLIT_VERSION):
            raise ValueError(f"Checkpoint training provenance differs for {name}")
        model = rt.model_from_checkpoint(saved)
        predictors[name] = lambda event, model=model: rt.assignment_scores(model, event)
    return predictors


def prepared_sources(manifest, work, minimum_jets):
    b, c = manifest["features"]
    for i, source in enumerate(manifest["sources"]):
        for channel in rt.CHANNEL_CAPS:
            path = work / f"source-{i}-{channel}.jsonl"
            with redirect_stdout(sys.stderr):
                rt.prepare(source["source"], path, source["dataset"], b, c, True, False, minimum_jets,
                           source["stop"], source["start"], channel, manifest["btag_threshold"], None)
            yield source["process"], channel, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("work", type=Path, help="New private directory for prepared NanoAOD records")
    parser.add_argument("--min-calibration", type=int, default=100)
    parser.add_argument("--min-jets", type=int, choices=(4, 6, 8, 10), default=4)
    args = parser.parse_args()
    if args.min_calibration < 1:
        parser.error("--min-calibration must be positive")
    manifest = json.loads(args.manifest.read_text())
    if manifest["input_role"] != "development":
        parser.error("This benchmark is for development samples")
    torch.set_num_threads(1)
    predictors = load_models(manifest)
    args.work.mkdir(mode=0o700)
    seen = set()
    groups = defaultdict(list)
    with torch.inference_mode():
        for process, channel, path in prepared_sources(manifest, args.work, args.min_jets):
            print(f"Scoring {path.name} ({process})", file=sys.stderr, flush=True)
            for event in rt.records(path):
                key = tuple(event["key"])
                if key in seen:
                    raise ValueError("Duplicate sample/run/lumi/event in development inputs")
                seen.add(key)
                cell = region(len(event["jets"]), event["n_btags"])
                split = "evaluation" if process == "fourtop" else group_key(event)
                for name, predictor in predictors.items():
                    lead, flags, packings = take_profile(event, predictor(event), rt.CHANNEL_CAPS[channel])
                    groups[channel, cell, name].append((split, process, event["genWeight"], (lead, flags), packings))
    for (channel, cell, name), rows in sorted(groups.items()):
        result = compare_region(rows, target=0.10, min_calibration=args.min_calibration)
        print(json.dumps(dict(channel=channel, region=cell, model=name, **result), allow_nan=False), flush=True)
    print(json.dumps(dict(completed=True, selected_unique=len(seen), min_jets=args.min_jets,
                          min_calibration=args.min_calibration, target=0.10)), flush=True)


if __name__ == "__main__":
    main()
