"""Replay generator matches and measure recovery under two loose response definitions."""
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import awkward as ak
import numpy as np
import torch
import uproot

import resolved_top as rt


GEN = ("pdgId", "genPartIdxMother", "eta", "phi", "statusFlags", "pt")
IDS = ("run", "luminosityBlock", "event")
LIMITS = {"angular": math.inf, "factor4": 4., "factor2": 2.}


def replay_responses(events, sources):
    seen = set()
    response = {}
    for source in sources:
        read = 0
        fields = [*IDS, *(f"GenPart_{name}" for name in GEN)]
        with uproot.open(source["source"]+":Events", timeout=45) as tree:
            if tree.num_entries != source.get("catalog_entries", tree.num_entries):
                raise ValueError("ROOT metadata differs from the response diagnostic manifest")
            for chunk in tree.iterate(fields, step_size=2000, entry_start=source["start"], entry_stop=source["stop"]):
                read += len(chunk)
                ids = zip(*(ak.to_numpy(chunk[field]) for field in IDS), strict=True)
                keys = [(source["dataset"], *map(int, row)) for row in ids]
                indices = [i for i, key in enumerate(keys) if key in events]
                for i, raw in zip(indices, ak.to_list(chunk[indices]), strict=True):
                    key = keys[i]
                    if key in seen:
                        raise ValueError("Repeated NanoAOD event in response diagnostic")
                    seen.add(key)
                    event = events[key]
                    gen = {field: raw[f"GenPart_{field}"] for field in GEN}
                    matched = []
                    rt.labels_from_gen(gen, np.asarray(event["jets"], dtype=float), confirmed_partons=matched)
                    by_assignment = {}
                    for local_jets, partons in matched:
                        original = [event["indices"][j] for j in local_jets]
                        assignment = original[0], *sorted(original[1:])
                        factors = []
                        for jet, parton in zip(local_jets, partons, strict=True):
                            jpt, ppt = event["jets"][jet][0], gen["pt"][parton]
                            factors.append(max(jpt/ppt, ppt/jpt) if ppt > 0 and math.isfinite(ppt) else math.inf)
                        by_assignment[assignment] = max(factors)
                    if set(by_assignment) != rt.event_confirmation(event):
                        raise ValueError("Raw NanoAOD matching differs from the prepared signal truth")
                    response[key] = by_assignment
        if read != source["stop"] - source["start"]:
            raise ValueError("Incomplete raw window in the response diagnostic")
    if seen != set(events):
        raise ValueError("Some prepared confirmed events were absent from the source windows")
    return response


def event_sets(by_assignment):
    return {label: {tag for tag, measured in by_assignment.items() if measured <= limit}
            for label, limit in LIMITS.items()}


def coverage(events, qualified):
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for key, event in events.items():
        channel = event["channel"]
        required = rt.CHANNEL_TAGS[channel]
        for selection, truth in qualified[key].items():
            counts[channel][selection]["confirmed_tops"] += len(truth)
            counts[channel][selection]["matchable_events"] += len(truth) >= required
    return counts


def recovery(model, points, events, qualified):
    outcomes = defaultdict(lambda: defaultdict(list))
    for key, event in events.items():
        channel = event["channel"]
        required = rt.CHANNEL_TAGS[channel]
        if len(qualified[key]["angular"]) < required:
            continue
        scores = rt.assignment_scores(model, event)
        chosen = rt.decode(scores.keys(), scores.values(), points[channel]["tau"], max_tags=rt.CHANNEL_CAPS[channel])
        for selection, truth in qualified[key].items():
            if len(truth) >= required:
                outcomes[channel][selection].append(len(truth.intersection(chosen)) >= required)
    return {channel: {label: rt.rate(outcomes[channel][label]) for label in LIMITS} for channel in rt.CHANNEL_TAGS}


def main(work):
    torch.set_num_threads(1)
    output = json.loads((work / "pilot-results.json").read_text())
    path = work / "test_signal.jsonl"
    if rt.file_sha256(path) != output["prepared_sha256"]["test_signal"]:
        raise ValueError("Signal input differs from the pilot test events")
    events = {tuple(row["key"]): row for row in rt.records(path) if row.get("tops")}
    response = replay_responses(events, output["config"]["sources"]["test_signal"])
    qualified = {key: event_sets(values) for key, values in response.items()}
    models = {}
    with torch.inference_mode():
        for seed, run in output["runs"].items():
            models[seed] = {}
            for name, stats in run["models"].items():
                checkpoint = work / f"{name}-{seed}.pt"
                if rt.file_sha256(checkpoint) != stats["checkpoint_sha256"]:
                    raise ValueError("Checkpoint digest differs from the evaluated checkpoint")
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                models[seed][name] = recovery(rt.model_from_checkpoint(saved), saved["decoded_working_points"], events, qualified)
                for channel, metrics in models[seed][name].items():
                    original = stats["test"][channel]["signal"]
                    if any(metrics["angular"][field] != original[field] for field in ("total", "passed")):
                        raise ValueError("Angular-match replay differs from the primary pilot metric")
    with rt.new_output(work / "response-diagnostic.json") as dst:
        json.dump(dict(events_with_confirmed=len(events), coverage=coverage(events, qualified), models=models,
                       definition="All three reco-jet to decay-parton pT ratios must lie between 1/f and f. "
                                  "Applied only to diagnostic signal truth. Working points are fixed."),
                  dst, indent=2, allow_nan=False)
        dst.write("\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
