"""Compare jet context and a matched diagonal control before opening the holdout."""
import json
from pathlib import Path
import sys

import torch

import resolved_top as rt


def check_saved(path, expected_digest, expected_architecture, expected_scope, seed, inputs):
    digest = rt.file_sha256(path)
    if expected_digest is not None and expected_digest != digest:
        raise ValueError("Development checkpoint digest changed")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(architecture=expected_architecture, seed=seed, mass_prior_cap=4., hard_loss_scale=1.,
                    train_input_sha256=inputs["training"], checkpoint_selection="decoded_recovery",
                    split_version=rt.SPLIT_VERSION,
                    decoded_input_sha256=dict(calibration=inputs["selection_background"], signal=inputs["selection_signal"]))
    if any(saved.get(key) != value for key, value in expected.items()) or saved.get("attention_scope", "full") != expected_scope:
        raise ValueError("Development checkpoint failed training or model provenance")
    metadata = {k: v for k, v in saved.items() if k != "state"}
    return dict(checkpoint_sha256=digest, persistent_checkpoint=str(path), metadata=metadata)


def promote(runs, minimum_gain, channel_margin):
    full_deltas, control_deltas = [], []
    channel_deltas = {channel: [] for channel in rt.CHANNEL_TAGS}
    for row in runs.values():
        m = {name: details["metadata"] for name, details in row.items()}
        means = {name: details["decoded_mean_recovery"] for name, details in m.items()}
        full_deltas.append(means["context"] - means["candidate"])
        control_deltas.append(means["context"] - means["diagonal"])
        for channel in channel_deltas:
            channel_deltas[channel].append(m["context"]["decoded_working_points"][channel]["recovery"]["rate"]
                                           - m["candidate"]["decoded_working_points"][channel]["recovery"]["rate"])
    average = sum(full_deltas) / len(runs)
    average_control = sum(control_deltas) / len(runs)
    average_by_channel = {ch: sum(deltas)/len(runs) for ch, deltas in channel_deltas.items()}
    use_context = (all(x > 0 for x in full_deltas) and average >= minimum_gain and average_control >= minimum_gain
                   and min(average_by_channel.values()) >= -channel_margin)
    return dict(variant="context" if use_context else "candidate", context_minus_candidate=full_deltas,
                context_minus_diagonal=control_deltas, mean_context_minus_candidate=average,
                mean_context_minus_diagonal=average_control, mean_context_minus_candidate_by_channel=average_by_channel)


def main(work, prior):
    torch.set_num_threads(1)
    protocol = json.loads((work / "protocol.json").read_text())
    earlier = json.loads((prior / "pilot-results.json").read_text())
    inputs = earlier["prepared_sha256"]
    paths = {role: prior / f"{role}.jsonl" for role in ("training", "selection_background", "selection_signal")}
    if any(rt.file_sha256(path) != inputs[role] for role, path in paths.items()):
        raise ValueError("The prepared development inputs changed")
    if protocol["epochs"] != earlier["config"]["epochs"] or protocol["target"] != earlier["config"]["target"]:
        raise ValueError("Context variants require the candidate control's training budget and target")
    runs = {}
    for seed in protocol["seeds"]:
        key = str(seed)
        row = runs[key] = {}
        baseline = earlier["runs"][key]["models"]["full_bounded"]
        row["candidate"] = check_saved(prior / f"full_bounded-{seed}.pt", baseline["checkpoint_sha256"],
                                       "candidate", "full", seed, inputs)
        for variant, scope in (("context", "full"), ("diagonal", "diagonal")):
            path = work / f"{variant}-{seed}.pt"
            if not path.exists():
                print(f"Training {variant} seed {seed}", flush=True)
                rt.train(paths["training"], path, epochs=protocol["epochs"], aux=0., seed=seed, batch=16,
                         architecture="residual", hard_loss_scale=1., mass_prior_cap=4., attention_scope=scope,
                         decoded_calibration=paths["selection_background"], decoded_signal=paths["selection_signal"],
                         decoded_background_target=protocol["target"])
            row[variant] = check_saved(path, None, "residual", scope, seed, inputs)
    decision = promote(runs, protocol["minimum_mean_gain"], protocol["channel_margin"])
    deployment_seed = str(protocol["deployment_seed"])
    frozen = runs[deployment_seed][decision["variant"]]
    with rt.new_output(work / "frozen-model.json") as out:
        json.dump(dict(protocol_sha256=rt.file_sha256(work / "protocol.json"),
                       training_code_sha256=rt.file_sha256(Path(rt.__file__)), runs=runs, decision=decision,
                       deployed=frozen, candidate_reference=runs[deployment_seed]["candidate"],
                       development_input_sha256=inputs), out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
