"""Freeze the selected model and check it on independent official 2022EE files."""
from collections import Counter, defaultdict
from itertools import chain
import json
from pathlib import Path
from shutil import copyfileobj
import sys

import numpy as np
import torch

from compare import canonical, mass_scores
from event_features import b_terms, leading, mass_flavor_scores, verify_tuning_independence
from frozen_holdout import choose_tau, intervals, paired, selected_events, verify_file_windows
import resolved_top as rt


def load_predictors(frozen, protocol):
    def mass_flavor(ev):
        return mass_flavor_scores(mass_scores(ev), b_terms(ev), protocol["mass_flavor_coefficient"])

    def load(entry):
        path = Path(entry["persistent_checkpoint"])
        if rt.file_sha256(path) != entry["checkpoint_sha256"]:
            raise ValueError("Frozen checkpoint checksum changed")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        metadata = {k: v for k, v in saved.items() if k != "state"}
        if (metadata != entry["metadata"] or metadata["flavors"] != protocol["features"]
                or metadata["train_input_sha256"] != frozen["development_input_sha256"]["training"]):
            raise ValueError("Frozen checkpoint metadata or inputs differ")
        model = rt.model_from_checkpoint(saved)
        return lambda ev: rt.assignment_scores(model, ev)

    predictors = {"mass_flavor": mass_flavor, "selected": load(frozen["deployed"])}
    if frozen["decision"]["variant"] == "context":
        predictors["candidate_reference"] = load(frozen["candidate_reference"])
    return predictors


def check_event(ev, seen):
    if ev["key"] in seen:
        raise ValueError("An identical dataset-qualified event appears in multiple cohorts")
    seen.add(ev["key"])


def pack(scores, cap):
    return rt.capped_packings(rt.unique_candidates(scores.keys(), scores.values()), cap)


def calibrate(protocol, predictors, seen, source_counts):
    thresholds = defaultdict(list)
    selected = Counter()
    for source in protocol["sources"]:
        if source["fold"] != "calibration":
            continue
        channels = tuple(ch for ch, role in protocol["nominal_background"].items() if role == source["process"])
        if len(channels) != 1:
            raise ValueError("A calibration source must be nominal for exactly one channel")
        for channel, cell, ev, _ in selected_events(source, channels, protocol):
            check_event(ev, seen)
            selected[channel] += 1
            source_counts[source["lfn"]][channel, cell] += 1
            required = rt.CHANNEL_TAGS[channel]
            if len(ev["jets"]) < 3*required:
                continue
            for name, predict in predictors.items():
                transition = rt.tag_transition(pack(predict(ev), rt.CHANNEL_CAPS[channel]), required)
                if transition is None:
                    raise ValueError("A feasible calibration event has no packing")
                thresholds[channel, name].append(transition)
        print("Finished calibration file", source["process"], flush=True)
    cuts = {}
    for channel in rt.CHANNEL_TAGS:
        cuts[channel] = {}
        for name in predictors:
            transitions = thresholds[channel, name]
            stats = choose_tau(transitions, len(transitions), protocol["target"])
            cuts[channel][name] = dict(stats, inclusive_total=selected[channel], inclusive_rate=stats["passed"]/selected[channel])
    return cuts


def evaluated_event(ev, confirmed, channel, cut, predict):
    scores = predict(ev)
    chosen = set(rt.decode(scores.keys(), scores.values(), cut, max_tags=rt.CHANNEL_CAPS[channel]))
    result = dict(tags=len(chosen), confirmed=len(confirmed & chosen))
    if "truth" in ev:
        truth = ev["truth"]
        if truth is None:
            result.update(masked=0, unresolved=len(chosen), wrong=0)
        else:
            masked = canonical(truth["masked_tops"])
            extra = chosen - confirmed - masked
            unresolved_jets = set(truth["unresolved_jets"])
            unresolved = sum(rt.unresolved_assignment(tag, unresolved_jets, truth["unresolved_global"]) for tag in extra)
            result.update(masked=len(chosen & masked), unresolved=unresolved, wrong=len(extra)-unresolved)
        if confirmed:
            top = leading(scores)
            result.update(leading_exact=top in confirmed, leading_jet_set=any(set(top) == set(t) for t in confirmed))
    return result


def evaluate(protocol, predictors, seen, source_counts, cuts):
    cohorts = defaultdict(list)
    for source in protocol["sources"]:
        if source["fold"] != "test":
            continue
        process = source["process"]
        for channel, cell, ev, truth in selected_events(source, tuple(rt.CHANNEL_TAGS), protocol,
                                                         include_truth_details=process == "fourtop"):
            check_event(ev, seen)
            source_counts[source["lfn"]][channel, cell] += 1
            results = {name: evaluated_event(ev, truth, channel, cuts[channel][name]["tau"], predictor)
                       for name, predictor in predictors.items()}
            cohorts[channel, process].append((cell, ev["genWeight"], len(truth), results))
        print("Finished test file", process, flush=True)
    return cohorts


def weighted_error(values, weights, estimate):
    if estimate is None:
        return None
    return float(np.linalg.norm(weights*(values-estimate)) / abs(weights.sum()))


def compare_pair(reference, candidate, weights):
    result = paired(reference, candidate)
    difference = candidate.astype(np.int8)-reference
    denominator = float(weights.sum())
    weighted = (float(np.dot(weights, difference) / denominator)
                if abs(denominator) > 1e-12*np.abs(weights).sum() else None)
    return dict(result, signed_weight_delta=weighted, signed_weight_se=weighted_error(difference, weights, weighted))


def summarize(rows, channel, process, names):
    required = rt.CHANNEL_TAGS[channel]
    weights = np.array([row[1] for row in rows], dtype=float)
    enough_truth = np.array([row[2] >= required for row in rows], dtype=bool)
    any_truth = np.array([row[2] > 0 for row in rows], dtype=bool)
    feasible = np.array([not row[0].startswith("4to5/") or required == 1 for row in rows], dtype=bool)
    signal = process == "fourtop"
    totals, outcomes = {}, {}
    for name in names:
        entries = [row[3][name] for row in rows]
        tagged = np.array([row["tags"] >= required for row in entries], dtype=bool)
        metrics = {"tag_pass": (tagged, weights), "feasible_tag_pass": (tagged[feasible], weights[feasible])}
        if signal:
            recovery = np.array([row["confirmed"] >= required for row in entries], dtype=bool)
            metrics["confirmed_recovery"] = (recovery[enough_truth], weights[enough_truth])
            metrics["inclusive_confirmed"] = (recovery, weights)
            leading_roles = [row for row, valid in zip(entries, any_truth, strict=True) if valid]
            within_event_exact = np.array([row["leading_exact"] for row in leading_roles], dtype=bool)
            within_event_set = np.array([row["leading_jet_set"] for row in leading_roles], dtype=bool)
            metrics["leading_correct_assignment"] = (within_event_exact, weights[any_truth])
            metrics["leading_correct_jet_set"] = (within_event_set, weights[any_truth])
            metrics["correct_role_given_correct_jet_set"] = (within_event_exact[within_event_set],
                                                           weights[any_truth][within_event_set])
        outcomes[name] = metrics
        totals[name] = {}
        for metric, (values, metric_weights) in metrics.items():
            result = intervals(values, metric_weights)
            result["signed_weight_se"] = weighted_error(values, metric_weights, result["weighted_rate"])
            totals[name][metric] = result
        totals[name]["tag_multiplicity"] = dict(Counter(row["tags"] for row in entries))
        if signal:
            counts = {field: sum(row[field] for row in entries) for field in ("confirmed", "masked", "unresolved", "wrong")}
            classified = counts["confirmed"] + counts["wrong"]
            totals[name]["tag_truth_counts"] = counts
            totals[name]["classified_purity"] = counts["confirmed"]/classified if classified else None
    comparisons = {}
    comparisons_for = ("tag_pass", "feasible_tag_pass", "confirmed_recovery", "leading_correct_assignment")
    for name in names:
        if name != "selected":
            comparisons[name] = {metric: compare_pair(outcomes[name][metric][0], values, w)
                                 for metric, (values, w) in outcomes["selected"].items() if metric in comparisons_for}
    return dict(models=totals, selected_paired_to=comparisons)


def report(cohorts, names):
    result = {}
    for (channel, process), rows in cohorts.items():
        bins = {label: [] for label in ("4to5", "6to7", "8to9", "ge10")}
        for row in rows:
            bins[row[0].split("/")[0]].append(row)
        result.setdefault(channel, {})[process] = {name: summarize(group, channel, process, names)
                                                  for name, group in chain((("all", rows),), bins.items())}
    return result


def main(work, prior):
    torch.set_num_threads(1)
    config_path = work / "protocol.json"
    config = json.loads(config_path.read_text())
    frozen = json.loads((work / "frozen-model.json").read_text())
    if rt.file_sha256(config_path) != frozen["protocol_sha256"]:
        raise ValueError("The holdout protocol changed after the model was frozen")
    verify_tuning_independence(config)
    verify_file_windows(config, config["development_sources"])
    seen = set()
    for role, digest in frozen["development_input_sha256"].items():
        path = prior / f"{role}.jsonl"
        if rt.file_sha256(path) != digest:
            raise ValueError("Development event file changed")
        for event in rt.records(path):
            check_event(dict(key=tuple(event["key"])), seen)
    predictors = load_predictors(frozen, config)
    checkpoint = Path(frozen["deployed"]["persistent_checkpoint"])
    with checkpoint.open("rb") as src, rt.new_output(work / "selected-checkpoint.pt", "wb") as out:
        copyfileobj(src, out)
    if rt.file_sha256(work / "selected-checkpoint.pt") != frozen["deployed"]["checkpoint_sha256"]:
        raise ValueError("The standalone checkpoint differs from the frozen model")
    counts = defaultdict(Counter)
    with torch.inference_mode():
        cuts = calibrate(config, predictors, seen, counts)
        with rt.new_output(work / "frozen-operating-points.json") as out:
            json.dump(cuts, out, indent=2, allow_nan=False)
            out.write("\n")
        cohorts = evaluate(config, predictors, seen, counts, cuts)
    results = report(cohorts, tuple(predictors))
    with rt.new_output(work / "final-holdout.json") as out:
        json.dump(dict(protocol=config, model=frozen, calibration=cuts, results=results,
                       source_counts={source: {f"{ch}/{cell}": n for (ch, cell), n in group.items()}
                                      for source, group in counts.items()},
                       uncertainty="Wilson intervals and paired resampling use fixed working points. Signed SE uses independent events."
                                   " Generator weights are not cross-section normalized."),
                  out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
