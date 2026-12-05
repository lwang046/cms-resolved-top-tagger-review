"""Run file-disjoint development comparisons for one tagger across all jet bins."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from frozen_holdout import paired
import resolved_top as rt


def validate_manifest(config):
    paths = set()
    reserved = set(config["reserved_filenames"])
    for role, sources in config["sources"].items():
        for source in sources:
            basename = Path(source["source"]).name
            if basename in paths or basename in reserved:
                raise ValueError(f"Repeated or reserved ROOT file in {role}")
            paths.add(basename)
            if not 0 <= source["start"] < source["stop"]:
                raise ValueError(f"Invalid entry window for {role}")
            if role.endswith("background"):
                expected = config["nominal_background"]
                if len(source["channels"]) != 1 or expected.get(source["channels"][0]) != source["process"]:
                    raise ValueError("Calibration and evaluation background must be nominal for each channel")
            elif role.endswith("signal") and source["process"] != "fourtop":
                raise ValueError("Decoded selection signal must use the four-top sample")


def prepare_groups(config, work):
    validate_manifest(config)
    paths, cutflows, seen = {}, [], set()
    for role, sources in config["sources"].items():
        paths[role] = work / f"{role}.jsonl"
        with rt.new_output(paths[role]) as group:
            for index, source in enumerate(sources):
                for channel in source["channels"]:
                    subset = work / f"{role}-{index}-{channel}.jsonl"
                    counts = rt.prepare(source["source"], subset, source["dataset"], *config["features"],
                                        mc=True, single_lepton=False, min_jets=4, entry_stop=source["stop"],
                                        entry_start=source["start"], channel=channel,
                                        btag_threshold=config["btag_threshold"], jet_pt=None, physics_features=True)
                    if counts["input"] != source["stop"] - source["start"]:
                        raise ValueError("Short ROOT input window")
                    totals = defaultdict(int)
                    for row in rt.records(subset):
                        key = tuple(row["key"])
                        if key in seen:
                            raise ValueError("Duplicate selected event across sources or roles")
                        seen.add(key)
                        if row["channel"] != channel or len(row["jets"]) < 4 or row["n_btags"] < 2:
                            raise ValueError("Prepared record does not match the common preselection")
                        totals["rows"] += 1
                        totals["negative_genweight"] += row["genWeight"] < 0
                        totals["confirmed_tops"] += len(row.get("tops", ()))
                        totals["matchable"] += len(row.get("tops", ())) >= rt.CHANNEL_TAGS[channel]
                        totals[rt.jet_bin(len(row["jets"]))] += 1
                        group.write(json.dumps(row, allow_nan=False) + "\n")
                    if totals["rows"] != counts["after_btags"]:
                        raise ValueError("Selected row count differs from the cutflow")
                    cutflows.append(dict(role=role, source=source, channel=channel, cutflow=counts, **totals))
    return paths, cutflows


def cache_events(model, rows, signal):
    cached = []
    for row in rows:
        truth = None
        if signal and "tops" in row:
            truth = rt.SignalTruth(rt.event_confirmation(row), {tuple(t) for t in row.get("masked_tops", ())},
                                   row.get("unresolved_global", False), set(row.get("unresolved_jets", ())))
        cached.append((rt.assignment_scores(model, row), truth, row["genWeight"], len(row["jets"])))
    return cached


def evaluate(model, points, background, signal):
    summaries, arrays = {}, {}
    for channel, required in rt.CHANNEL_TAGS.items():
        test = dict(background=cache_events(model, (r for r in background if r["channel"] == channel), False),
                    signal=cache_events(model, (r for r in signal if r["channel"] == channel), True))
        tau = points[channel]["tau"]
        outcomes, results = rt.decode_cached(test, tau, required, max_tags=rt.CHANNEL_CAPS[channel])
        feasible = [i for i, row in enumerate(test["background"]) if row[3] >= 3*required]
        results["feasible_background"] = rt.rate([outcomes["background"][i] for i in feasible],
                                                 [test["background"][i][2] for i in feasible])
        jet_counts = dict(signal=[row[3] for row in test["signal"] if row[1] is not None
                                  and len(row[1].confirmed) >= required],
                          signal_inclusive_pass=[row[3] for row in test["signal"]],
                          background=[row[3] for row in test["background"]])
        arrays[channel] = {}
        for metric, counts in jet_counts.items():
            values = outcomes[metric]
            if len(values) != len(counts):
                raise ValueError("Paired outcomes and jet counts differ")
            arrays[channel][metric] = {"all": np.asarray(values, dtype=bool), **{
                name: np.asarray([v for v, n in zip(values, counts, strict=True) if rt.jet_bin(n) == name], dtype=bool)
                for name in rt.JET_BINS}}
        summaries[channel] = results
    return summaries, arrays


def paired_outcomes(outcomes, baseline, candidate):
    reference, tested = outcomes[baseline], outcomes[candidate]
    return {channel: {metric: {name: paired(values, tested[channel][metric][name])
                               for name, values in bins.items()}
                      for metric, bins in measures.items()}
            for channel, measures in reference.items()}


def main(work, config):
    torch.set_num_threads(1)
    paths, cutflows = prepare_groups(config, work)
    input_hashes = {name: rt.file_sha256(path) for name, path in paths.items()}
    with rt.new_output(work / "preparation.json") as dst:
        json.dump(dict(input_hashes=input_hashes, cutflows=cutflows), dst, indent=2, allow_nan=False)
    test_background = list(rt.records(paths["test_background"]))
    test_signal = list(rt.records(paths["test_signal"]))
    decoded_hashes = dict(calibration=input_hashes["selection_background"], signal=input_hashes["selection_signal"])
    runs = {}
    for seed in config["seeds"]:
        models, arrays = {}, {}
        for name, options in config["variants"].items():
            start = perf_counter()
            checkpoint = work / f"{name}-{seed}.pt"
            print(f"Training {name} seed {seed}", flush=True)
            rt.train(paths["training"], checkpoint, config["epochs"], aux=0., seed=seed, batch=16,
                     architecture="candidate", decoded_calibration=paths["selection_background"],
                     decoded_signal=paths["selection_signal"], decoded_background_target=config["target"], **options)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if (saved["train_input_sha256"] != input_hashes["training"] or saved["architecture"] != "candidate"
                    or saved["decoded_input_sha256"] != decoded_hashes
                    or saved["split_version"] != rt.SPLIT_VERSION
                    or saved["checkpoint_selection"] != "decoded_recovery"
                    or any(saved[key] != value for key, value in options.items())):
                raise ValueError("Checkpoint metadata does not match the pilot inputs")
            with torch.inference_mode():
                models[name], arrays[name] = evaluate(rt.model_from_checkpoint(saved), saved["decoded_working_points"],
                                                      test_background, test_signal)
            metadata = {k: v for k, v in saved.items() if k != "state"}
            models[name] = dict(metadata=metadata, checkpoint_sha256=rt.file_sha256(checkpoint),
                                test=models[name], seconds=perf_counter()-start)
        runs[str(seed)] = dict(models=models, pairs={f"{a}_to_{b}": paired_outcomes(arrays, a, b)
                                                   for a, b in config["pairs"]})
        with rt.new_output(work / f"seed-{seed}.json") as dst:
            json.dump(runs[str(seed)], dst, indent=2, allow_nan=False)
    with rt.new_output(work / "pilot-results.json") as dst:
        json.dump(dict(config=config, prepared_sha256=input_hashes, cutflows=cutflows, runs=runs,
                       training_code_sha256=rt.file_sha256(Path(rt.__file__))), dst, indent=2, allow_nan=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()))
