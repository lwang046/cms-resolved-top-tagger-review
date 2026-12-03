"""Train on bounded independent 2022EE inputs, then replay the saved candidate benchmark."""

from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

import dpf_candidate_benchmark as dpf
import resolved_top as rt


def prepare_training(config, work):
    fields = ("tops", "pairs", "masked_tops", "masked_pairs", "unresolved_jets", "unresolved_global")
    evaluation_sources = {s["source"] for s in config["evaluation"]["sources"]}
    inputs = config["training"]
    if any(s["source"] in evaluation_sources for s in inputs):
        raise ValueError("Training input files overlap with the frozen benchmark files")
    seen = set()
    cutflows = []
    training_file = work / "training.jsonl"
    b, c = config["evaluation"]["features"]
    with rt.new_output(training_file) as output:
        for index, source in enumerate(inputs):
            counts = Counter()
            if source["process"] == "fourtop":
                for channel in rt.CHANNEL_CAPS:
                    path = work / f"search-{index}-{channel}.jsonl"
                    rt.prepare(source["source"], path, source["dataset"], b, c, True, False, 4,
                               source["stop"], source["start"], channel, config["pnet_wp"], None, True)
                    for event in rt.records(path):
                        key = tuple(event["key"])
                        if key in seen:
                            raise ValueError("Duplicate event in training")
                        seen.add(key)
                        output.write(json.dumps(event, allow_nan=False) + "\n")
                        counts[f"{channel}_kept"] += 1
                        counts[f"{channel}_confirmed"] += len(event.get("tops", ()))
            else:
                y = source["process"] == "ttbar_sl"
                for event, labels in dpf.event_rows(source, [b, c], config["evaluation"]["deepjet_wp"], counts,
                                                     config["evaluation"]["met_branch"], True):
                    if (labels is None or labels["n_parsed_tops"] != 2 or labels["unparsed_top_reasons"]
                            or labels["n_had_tops"] != int(y)):
                        counts["excluded_truth"] += 1
                        continue
                    if event["key"] in seen:
                        raise ValueError("Duplicate event in training")
                    seen.add(event["key"])
                    event = dict(key=event["key"], jets=event["jets"].tolist(), indices=event["indices"],
                                 jet_extras=event["jet_extras"].tolist(),
                                 jet_extra_branches=event["jet_extra_branches"], flavors=[b, c],
                                 **{name: labels[name] for name in fields})
                    output.write(json.dumps(event, allow_nan=False) + "\n")
                    counts["kept"] += 1
                    counts["confirmed"] += len(labels["tops"])
            cutflows.append(dict(source=source, counts=dict(counts)))
            print(source["process"], dict(counts), flush=True)
    (work / "training-cutflows.json").write_text(json.dumps(cutflows, indent=2))
    return training_file, seen


def main(config, work):
    started = perf_counter()
    torch.set_num_threads(1)
    training_file, events = prepare_training(config, work)
    trained = {}
    evaluation = config["evaluation"]
    evaluation["physics_features"] = True
    for architecture in config["architectures"]:
        path = work / f"{architecture}.pt"
        rt.train(training_file, path, epochs=config["epochs"], direct=False, aux=0.,
                 seed=config["seed"], batch=16, architecture=architecture,
                 decoded_validation_tau=config.get("decoded_validation_tau"))
        saved = torch.load(path, map_location="cpu", weights_only=True)
        trained[architecture] = {name: saved[name] for name in (
            "architecture", "epoch", "validation_operating_point", "train_input_sha256", "split_counts",
            "param_count", "seed", "samples",
        )}
        trained[architecture]["checkpoint_sha256"] = rt.file_sha256(path)
        trained[architecture]["checkpoint_path"] = str(path)
        evaluation["models"][architecture] = dict(persistent_checkpoint=str(path), sha256=rt.file_sha256(path))
    (work / "checkpoints.json").write_text(json.dumps(trained, indent=2))
    with (work / "evaluation.json").open("w") as result, torch.inference_mode():
        from contextlib import redirect_stdout
        with redirect_stdout(result):
            dpf.main(evaluation, excluded_keys=events)
    print(f"Pilot elapsed seconds {perf_counter() - started:.1f}", flush=True)


if __name__ == "__main__":
    config_path = Path(sys.argv[1])
    main(json.loads(config_path.read_text()), Path(sys.argv[2]).resolve())
