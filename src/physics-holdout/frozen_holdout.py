"""Calibrate frozen taggers and compare disjoint assignments on file-disjoint MC."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import awkward as ak
import numpy as np
from scipy.stats import binomtest
import torch
import uproot

from census import region
from compare import canonical, load_models, mass_scores, tag_transition
from event_features import b_terms, mass_flavor_scores, source_identity, verify_tuning_independence
import resolved_top as rt


JETS = ("pt", "eta", "phi", "mass")
IDS = ("run", "luminosityBlock", "event")
GEN = ("pdgId", "genPartIdxMother", "eta", "phi", "statusFlags")
REQ = (1, 2)


def selected_events(source, channels, config, include_truth_details=False):
    """Read a file once and yield the same preselection used in the census."""
    b, c = config["features"]
    signal = source["process"] == "fourtop"
    extras = rt.PHYSICS_BRANCHES
    jet_branches = [*(f"Jet_{field}" for field in JETS), b, c, *extras]
    fields = [*IDS, "genWeight", *rt.SINGLE_LEPTON_FIELDS, "Muon_charge", "Electron_charge",
              "Jet_jetId", *jet_branches]
    if signal:
        fields.extend(f"GenPart_{field}" for field in GEN)
    read = 0
    with uproot.open(source["source"] + ":Events", timeout=45) as tree:
        if tree.num_entries != source["catalog_entries"]:
            raise ValueError("ROOT tree entry count differs from the DAS catalogue")
        for chunk in tree.iterate(fields, step_size=10000, entry_start=source["start"], entry_stop=source["stop"]):
            read += len(chunk)
            for channel in channels:
                accepted, leptons = rt.select_leptons(chunk, channel, analysis_pt=True)
                events = chunk[accepted]
                mask = rt.selected_jet_mask(events, 20., leptons)
                jets = ak.zip({name: events[name] for name in dict.fromkeys(jet_branches)})[mask]
                nb = ak.sum(np.isfinite(jets[b]) & (jets[b] > config["btag_threshold"]), axis=1)
                selected = (ak.num(jets, axis=1) >= 4) & (nb >= 2)
                ev = events[selected]
                fields_by_event = ak.to_list(ev[[*IDS, "genWeight"]])
                gen_by_event = (ak.to_list(ev[[f"GenPart_{field}" for field in GEN]]) if signal
                                else [None] * len(ev))
                for info, jet_list, nbtags, parts in zip(
                    fields_by_event, ak.to_list(jets[selected]), ak.to_list(nb[selected]), gen_by_event,
                    strict=True,
                ):
                    keys = [*jet_branches]
                    values = np.array([[jet[key] for key in keys] for jet in jet_list], dtype=np.float64)
                    values[:, 3] = np.where(np.isfinite(values[:, 3]), np.maximum(values[:, 3], 0), 0)
                    pnet = values[:, 4:6]
                    values[:, 4:6] = np.where(np.isfinite(pnet) & (pnet >= 0), pnet, -1.)
                    extra = values[:, 6:]
                    jet_input = values[:, :6]
                    weight = info["genWeight"]
                    if not math.isfinite(weight):
                        raise ValueError("Nonfinite selected event weight")
                    event = dict(key=(source["dataset"], *(info[name] for name in IDS)),
                                 jets=jet_input, indices=list(range(len(jet_list))), genWeight=weight,
                                 jet_extra_branches=extras,
                                 jet_extras=np.where(np.isfinite(extra) & (extra >= 0) & (extra <= 1), extra, -1))
                    labels = rt.labels_from_gen({k: parts[f"GenPart_{k}"] for k in GEN}, jet_input) if signal else None
                    confirmed = canonical(labels["tops"]) if labels is not None else set()
                    if include_truth_details:
                        event["truth"] = labels
                    yield channel, region(len(jet_list), nbtags), event, confirmed
    if read != source["stop"] - source["start"]:
        raise ValueError("Incomplete frozen file window")


def packs_for_event(event, cap, config, predictors):
    scores = {name: score(event) for name, score in predictors.items() if name != "mass"}
    scores["mass_flavor"] = mass_flavor_scores(
        mass_scores(event), b_terms(event), config["mass_flavor_coefficient"])
    return {name: rt.capped_packings(rt.unique_candidates(vals.keys(), vals.values()), cap)
            for name, vals in scores.items()}


def choose_tau(transitions, n_events, target):
    tau = rt.select_background_cut(transitions, n_events, target)
    if tau is None:
        raise ValueError("No feasible calibration events")
    observed = sum(threshold > tau for threshold in transitions)
    if observed / n_events > target:
        raise ValueError("Frozen calibration exceeds its declared target")
    return dict(tau=tau, passed=observed, total=n_events, feasible=len(transitions), rate=observed / n_events)


def completed_selection(source, counters, census_rows, channels):
    for channel in channels:
        expected = {key: val["selected"] for key, val in census_rows[file_window(source)]["regions"][channel].items()
                    if val["selected"]}
        if counters[channel] != expected:
            raise ValueError(f"Benchmark/census disagreement for {source['process']}/{channel}")


def file_window(source):
    return source_identity(source), source["start"], source["stop"]


def verify_file_windows(config, training_sources):
    windows = defaultdict(list)
    nominal = set(config["nominal_background"].values())
    for source in config["sources"]:
        if source["fold"] == "calibration" and source["process"] not in nominal:
            raise ValueError("Calibration folds must use nominal background")
    for source in (*training_sources, *config["sources"]):
        identity, start, stop = file_window(source)
        if not 0 <= start < stop:
            raise ValueError(f"Invalid entry window for {identity}")
        windows[identity].append((start, stop))
    for identity, spans in windows.items():
        ordered = sorted(spans)
        if any(stop > start for (_, stop), (start, _) in zip(ordered, ordered[1:])):
            raise ValueError(f"Overlapping entry windows for {identity}")


def intervals(values, weights):
    result = rt.rate(values.tolist(), weights.tolist())
    if result["total"]:
        ci = binomtest(result["passed"], result["total"]).proportion_ci(method="wilson")
        result["wilson95"] = [ci.low, ci.high]
    else:
        result["wilson95"] = None
    return result


def paired(baseline, candidate):
    delta = candidate.astype(np.int8) - baseline
    gains = int(np.count_nonzero(delta > 0))
    losses = int(np.count_nonzero(delta < 0))
    n = len(delta)
    result = dict(gains=gains, losses=losses, total=n, delta=None, paired_bootstrap95=None)
    if n:
        result["delta"] = (gains - losses) / n
        if gains or losses:
            draw = np.random.default_rng(20221203).multinomial(n, np.array([gains, losses, n-gains-losses]) / n, 2000)
            result["paired_bootstrap95"] = np.quantile((draw[:, 0] - draw[:, 1]) / n, [.025, .975]).tolist()
        # A degenerate all-agree resample carries no useful interval on a difference.
    return result


def summary(rows, required, signal):
    weights = np.array([row[1] for row in rows])
    matchable = np.array([row[2] >= required for row in rows], dtype=bool)
    names = ("mass_flavor", *rt.PHYSICS_ARCHITECTURES)
    outcomes = {}
    for name in names:
        if signal:
            confirmed = np.array([row[3][name][1] >= required for row in rows], dtype=bool)
            if np.any(confirmed & ~matchable):
                raise ValueError("A recovered event is absent from the matchable set")
            passed = np.array([row[3][name][0] >= required for row in rows], dtype=bool)
            outcomes[name] = {"confirmed": (confirmed[matchable], weights[matchable]),
                              "inclusive_confirmed": (confirmed, weights), "inclusive_pass": (passed, weights)}
        else:
            passed = np.array([row[3][name][0] >= required for row in rows], dtype=bool)
            outcomes[name] = {"pass": (passed, weights)}
    result = {}
    for name, measures in outcomes.items():
        result[name] = {metric: intervals(vals, ws) for metric, (vals, ws) in measures.items()}
        for baseline in names[:names.index(name)]:
            result[name][f"paired_to_{baseline}"] = {
                metric: paired(outcomes[baseline][metric][0], vals) for metric, (vals, _) in measures.items()
            }
    return result


def region_report(rows, required, signal):
    selections = {"all": rows, "ge8": [], "ge10": []}
    for row in rows:
        cell = row[0]
        selections.setdefault(cell, []).append(row)
        if cell.startswith(("8to9/", "ge10/")):
            selections["ge8"].append(row)
        if cell.startswith("ge10/"):
            selections["ge10"].append(row)
    return {name: summary(subset, required, signal) for name, subset in selections.items()}


def run(work):
    config = json.loads((work / "manifest.json").read_text())
    verify_tuning_independence(config)
    calibration_denominator = config.get("calibration_denominator", "inclusive")
    if calibration_denominator not in ("inclusive", "feasible"):
        raise ValueError("Choose inclusive or feasible calibration")
    training_root = Path(config["training_root"])
    training_cutflows = json.loads((training_root / "training-cutflows.json").read_text())
    verify_file_windows(config, [row["source"] for row in training_cutflows])
    census_data = list(rt.records(work / "census.jsonl"))
    census_rows = {file_window(row["source"]): row for row in census_data}
    expected = {file_window(source): source for source in config["sources"]}
    if (len(census_rows) != len(census_data) or expected != {key: row["source"] for key, row in census_rows.items()}
            or any(row["processed"] != key[2] - key[1] for key, row in census_rows.items())):
        raise ValueError("Census did not use the frozen file manifest")
    training = training_root / "training.jsonl"
    if rt.file_sha256(training) != config["provenance"]["training_input_sha256"]:
        raise ValueError("Training-event file checksum differs")
    seen = {tuple(row["key"]) for row in rt.records(training)}
    predictors = load_models(config)
    transitions = defaultdict(list)
    cal_counts = Counter()
    tests = defaultdict(list)
    for fold in ("calibration", "test", "stress"):
        for source in (s for s in config["sources"] if s["fold"] == fold):
            started = perf_counter()
            process = source["process"]
            channels = tuple(ch for ch, nominal in config["nominal_background"].items()
                             if process in (nominal, "fourtop") or (process == "tt_enriched_os" and ch == "os-dilepton"))
            counts = defaultdict(Counter)
            for channel, cell, ev, truth in selected_events(source, channels, config):
                if ev["key"] in seen:
                    raise ValueError("An evaluation event overlaps training or another evaluated window")
                seen.add(ev["key"])
                counts[channel][cell] += 1
                if fold == "stress" and not cell.startswith(("8to9/", "ge10/")):
                    continue
                packings = packs_for_event(ev, rt.CHANNEL_CAPS[channel], config, predictors)
                if fold == "calibration":
                    cal_counts[channel] += 1
                    for name, profile in packings.items():
                        for required in REQ:
                            cross = tag_transition(profile, required)
                            if cross is not None:
                                transitions[channel, required, name].append(cross)
                else:
                    for required in REQ:
                        results = {}
                        for name, profile in packings.items():
                            chosen = rt.pick_capped_assignment(profile, cuts[channel][str(required)][name]["tau"])
                            results[name] = (len(chosen), len(truth.intersection(chosen)))
                        tests[channel, process, required].append((cell, ev["genWeight"], len(truth), results))
            completed_selection(source, counts, census_rows, channels)
            print(fold, process, {ch: sum(c.values()) for ch, c in counts.items()},
                  f"{perf_counter()-started:.1f}s", file=sys.stderr, flush=True)
        if fold == "calibration":
            cuts = {channel: {str(required): {} for required in REQ} for channel in config["nominal_background"]}
            for (channel, required, name), values in transitions.items():
                total = cal_counts[channel] if calibration_denominator == "inclusive" else len(values)
                cut = choose_tau(values, total, config["target"])
                if calibration_denominator == "feasible":
                    cut.update(total_inclusive=cal_counts[channel], rate_inclusive=cut["passed"] / cal_counts[channel])
                cuts[channel][str(required)][name] = cut
            expected_models = {"mass_flavor", *rt.PHYSICS_ARCHITECTURES}
            if any(set(group) != expected_models for channel in cuts.values() for group in channel.values()):
                raise ValueError("Calibration is missing a requested model or tag count")
            thresholds = work / "frozen-thresholds.json"
            if thresholds.exists():
                if json.loads(thresholds.read_text()) != cuts:
                    raise ValueError("Reproduced thresholds differ from the saved frozen thresholds")
            else:
                with rt.new_output(thresholds) as out:
                    json.dump(cuts, out, indent=2, allow_nan=False)
                    out.write("\n")
    results = {channel: {str(required): {} for required in REQ} for channel in config["nominal_background"]}
    for (channel, process, required), rows in tests.items():
        results[channel][str(required)][process] = region_report(rows, required, process == "fourtop")
    return dict(manifest=config, calibration=cuts, results=results,
                census=list(census_rows.values()),
                reporting=dict(paired_intervals="Unit-count, event-level bootstrap, fixed validation thresholds",
                               weighted="Signed genWeight ratios, no process pooling or luminosity normalization",
                               signal="Confirmed recovery among matchable events plus all-selected inclusive recovery",
                               stress="Enriched dileptonic top pair with at least eight jets is evaluated separately at the nominal thresholds"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = Path(sys.argv[1])
    with torch.inference_mode():
        report = run(folder)
    with rt.new_output(folder / "holdout-report.json") as dest:
        json.dump(report, dest, indent=2, allow_nan=False)
        dest.write("\n")
