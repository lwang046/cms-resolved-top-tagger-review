"""Measure decoded performance on bounded 2022EE four-top search selections."""

import json
from pathlib import Path
import sys

import torch

from compare import canonical, load_models, mass_scores
from event_features import b_terms, mass_flavor_scores
import resolved_top as rt


def read_scores(source, channel, path, config, predictors, seen):
    b, c = config["features"]
    rt.prepare(source["source"], path, source["dataset"], b, c, True, False, 4,
               source["stop"], source["start"], channel, config["pnet_wp"], None, True)
    by_model = {name: [] for name in (*predictors, "mass_flavor") if name != "mass"}
    for row in rt.records(path):
        key = tuple(row["key"])
        if key in seen:
            raise ValueError("An event occurs in multiple training or evaluation windows")
        seen.add(key)
        truth = None
        if source["process"] == "fourtop" and "tops" in row:
            truth = rt.SignalTruth(
                canonical(row["tops"]), canonical(row["masked_tops"]),
                row["unresolved_global"], frozenset(row["unresolved_jets"]),
            )
        scores = {name: scorer(row) for name, scorer in predictors.items() if name != "mass"}
        scores["mass_flavor"] = mass_flavor_scores(mass_scores(row), b_terms(row), config["mass_flavor_coefficient"])
        for name, values in scores.items():
            by_model[name].append((values, truth, row["genWeight"], len(row["jets"])))
    return by_model


def run(config, work, training_events):
    predictors = load_models(config)
    seen = {tuple(event["key"]) for event in rt.records(training_events)}
    results = {}
    with torch.inference_mode():
        for channel in rt.CHANNEL_CAPS:
            cap = rt.CHANNEL_CAPS[channel]
            signal = read_scores(config["signal"], channel, work / f"{channel}-fourtop.jsonl",
                                 config, predictors, seen)
            background = {
                split: read_scores(source, channel, work / f"{channel}-{split}.jsonl", config,
                                   predictors, seen)
                for split, source in config["background"][channel].items()
            }
            results[channel] = {}
            for required in (1, 2):
                result = {}
                for name, rows in signal.items():
                    calibration = dict(signal=[], background=background["calibration"][name])
                    test = dict(signal=rows, background=background["test"][name])
                    if not calibration["background"] or not test["background"]:
                        raise ValueError("Search benchmark has no background events")
                    tau = rt.calibrate_tau(calibration, config["target"], required, max_tags=cap)
                    _, validation = rt.decode_cached(calibration, tau, required, max_tags=cap)
                    _, performance = rt.decode_cached(test, tau, required, max_tags=cap)
                    if validation["background"]["rate"] > config["target"]:
                        raise ValueError("Decoded calibration does not meet target")
                    result[name] = dict(tau=tau, validation_background=validation["background"],
                                        test=performance)
                results[channel][str(required)] = result
            print(channel, "decoded benchmark completed", file=sys.stderr, flush=True)
    return dict(config=config, results=results)


if __name__ == "__main__":
    torch.set_num_threads(1)
    base = Path(sys.argv[1])
    metadata = json.loads((base / "checkpoints.json").read_text())
    config = json.load(sys.stdin)
    config["models"].update({
        name: dict(persistent_checkpoint=entry["checkpoint_path"], sha256=entry["checkpoint_sha256"])
        for name, entry in metadata.items()
    })
    work = base / "search-evaluation"
    work.mkdir(mode=0o700)
    report = run(config, work, base / "training.jsonl")
    with rt.new_output(work / "search-report.json") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
