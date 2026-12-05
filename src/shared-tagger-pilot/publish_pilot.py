"""Verify and publish the two-seed 2022EE shared-tagger development study."""
from ast import literal_eval
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path


def load(work, name):
    return json.loads((work / name).read_text())


def rate_cell(stats):
    passed, total = stats["passed"], stats["total"]
    return f"{passed/total:.1%} ({passed:,}/{total:,})" if total else "— (0 events)"


def logged_epochs(work):
    decoded, candidate = defaultdict(list), defaultdict(list)
    current = None
    for line in (work / "lxplus.log").read_text().splitlines():
        if line.startswith("Training "):
            _, name, _, seed = line.split()
            current = seed, name
        elif "decoded_checkpoint_selection" in line:
            info = literal_eval(line.split("decoded_checkpoint_selection ", 1)[1])
            decoded[current].append(info)
        elif " val_at_2pct " in line:
            info = literal_eval(line.split(" val_at_2pct ", 1)[1])
            val_loss = float(line.split("val_top ", 1)[1].split(",", 1)[0])
            candidate[current].append((-info["signal_efficiency"], val_loss))
    return decoded, candidate


def validate(data, loss, response, work):
    config = data["config"]
    assert config == load(work, "manifest.json")
    epochs, candidates = logged_epochs(work)
    selection = {}
    for seed, run in data["runs"].items():
        assert set(run["models"]) == set(config["variants"])
        selection[seed] = {}
        for name, model in run["models"].items():
            saved = model["metadata"]
            assert saved["checkpoint_selection"] == "decoded_recovery"
            assert saved["train_input_sha256"] == data["prepared_sha256"]["training"]
            assert len(epochs[seed, name]) == len(candidates[seed, name]) == config["epochs"]
            chosen = saved["decoded_working_points"]
            assert chosen == epochs[seed, name][saved["epoch"] - 1]
            assert all(point["feasible_background"]["rate"] <= config["target"] for point in chosen.values())
            mean = lambda points: sum(row["recovery"]["rate"] for row in points.values()) / len(points)
            assert saved["decoded_mean_recovery"] == mean(chosen) == max(map(mean, epochs[seed, name]))
            candidate = candidates[seed, name]
            selection[seed][name] = dict(decoded=saved["epoch"], pooled_candidate=1 + candidate.index(min(candidate)))
            for channel, measures in response["models"][seed][name].items():
                assert measures["angular"]["passed"] == model["test"][channel]["signal"]["passed"]
                for definition, metric in measures.items():
                    assert metric["total"] == response["coverage"][channel][definition]["matchable_events"]
        for pair_names in config["pairs"]:
            pair_id = "_to_".join(pair_names)
            baseline, candidate = [run["models"][name]["test"] for name in pair_names]
            for channel, by_metric in run["pairs"][pair_id].items():
                for metric, bins in by_metric.items():
                    for region, paired in bins.items():
                        reference, tested = (r[channel][metric] if region == "all" else
                                             r[channel]["by_njets"][region][metric] for r in (baseline, candidate))
                        assert reference["total"] == tested["total"] == paired["total"]
                        assert tested["passed"] - reference["passed"] == paired["gains"] - paired["losses"]
        assert loss[seed]["half_bounded"]["events"] == loss[seed]["half_quadratic"]["events"]
    assert len(data["runs"]) == len(config["seeds"])
    assert all(row["cutflow"]["after_btags"] == row["rows"] for row in data["cutflows"])
    return selection


def render(data, loss, response):
    config = data["config"]
    rows = data["cutflows"]
    processed = sum(src["stop"] - src["start"] for group in config["sources"].values() for src in group)
    lines = ["# Shared resolved-top tagger on 2022EE development files", "",
             f"The pilot used {processed:,} raw NanoAOD entries from disjoint file windows. Four-top and both "
             "nominal top-pair samples use the same reconstructed selection. Events have at least four selected "
             "jets above 20 GeV, two ParticleNet b tags and either one selected lepton or two opposite-sign "
             "leptons above 10 GeV. Each model scores every selected trijet and every b assignment across the full "
             "jet range. The reserved final files remained sealed. The four-top test window was previously used in "
             "the frozen pilot and serves as development evidence here.", "",
             "## Prepared cohorts", "",
             "| Cohort | Single lepton | OS dilepton |", "| --- | ---: | ---: |"]
    for role in config["sources"]:
        counts = [sum(r["rows"] for r in rows if r["role"] == role and r["channel"] == ch)
                  for ch in config["nominal_background"]]
        lines.append(f"| {role} | {counts[0]:,} | {counts[1]:,} |")
    lines.extend(["", "## Decoded test results", "",
                  "Each checkpoint was selected by the equal-channel mean of confirmed recovery on separate four-top "
                  "files. Each epoch calibrated its channel cuts on nominal background at a 10% feasible-event "
                  "target. Single lepton requires two disjoint tags, so the feasible denominator starts at six jets. "
                  "OS dilepton requires one tag. Exact recovery is conditional on enough confirmed tops. "
                  "Inclusive signal pass counts all selected four-top events that meet the tag requirement.", "",
                  "| Seed | Variant | Epoch | Channel | Exact recovery | Inclusive signal pass | Test background, feasible | Test background, inclusive |",
                  "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |"])
    for seed, run in data["runs"].items():
        for name, model in run["models"].items():
            stats = model["metadata"]
            for channel, test in model["test"].items():
                results = [rate_cell(test[metric]) for metric in ("signal", "signal_inclusive_pass", "feasible_background", "background")]
                lines.append(f"| {seed} | {name} | {stats['epoch']} | {channel} | " + " | ".join(results) + " |")
    lines.extend(["", "## Paired recovery and loss tails", "",
                  "The bounded variants cap each standardized mass pull at four before squaring it in the fixed "
                  "prior. The pairing below uses the same test events with each model's frozen cut. The JSON includes "
                  "test background pairs, jet-bin results, signed generator-weight summaries and tag purity.", "",
                  "| Seed | Baseline → candidate | SL gains / losses | OS gains / losses |",
                  "| --- | --- | ---: | ---: |"])
    for seed, run in data["runs"].items():
        for name, pair in run["pairs"].items():
            vals = [pair[ch]["signal"]["all"] for ch in config["nominal_background"]]
            lines.append(f"| {seed} | {name.replace('_to_', ' → ')} | "
                         + " | ".join(f"{r['gains']} / {r['losses']}" for r in vals) + " |")
    lines.extend(["", "| Seed | Half weight, bounded top-1% loss share | Half weight, quadratic top-1% loss share |",
                  "| --- | ---: | ---: |"])
    for seed, result in loss.items():
        lines.append(f"| {seed} | {result['half_bounded']['tail_share']:.1%} | {result['half_quadratic']['tail_share']:.1%} |")
    differences = [f"{name}, seed {seed} ({v['pooled_candidate']} → {v['decoded']})"
                   for seed, group in data["epoch_selection"].items() for name, v in group.items()
                   if v["pooled_candidate"] != v["decoded"]]
    if differences:
        lines.extend(["", "Runs where the pooled candidate metric and decoded recovery would select different epochs "
                      "(pooled → decoded) include " + ", ".join(differences) + "."])
    lines.extend(["", "## Truth-response check", "",
                  f"Raw NanoAOD replay reproduced the assignments in {response['events_with_confirmed']:,} test "
                  "events with at least one confirmed top. The diagnostic qualifies a truth assignment when all "
                  "three jet-to-parton transverse momentum ratios lie within the stated factor. The score cuts "
                  "and selected events are fixed. The recovery denominator is recomputed for each definition.", "",
                  "| Channel | Angular match | Within a factor of four | Within a factor of two |",
                  "| --- | ---: | ---: | ---: |"])
    for channel, selections in response["coverage"].items():
        lines.append(f"| {channel} | " + " | ".join(f"{selections[name]['matchable_events']:,}"
                     for name in ("angular", "factor4", "factor2")) + " |")
    lines.extend(["", "These comparisons use two seeds and partially reused development inputs. "
                  "The attained background pass rates can drift relative to calibration and differ across models. "
                  "The signed generator-weight summaries have no cross-section or luminosity normalization.", ""])
    return "\n".join(lines)


def main(work, outputs, tagger_source):
    data, loss, response = (load(work, name) for name in ("pilot-results.json", "loss-diagnostic.json", "response-diagnostic.json"))
    data["epoch_selection"] = validate(data, loss, response, work)
    assert data["training_code_sha256"] == sha256(tagger_source.read_bytes()).hexdigest()
    assert math.isfinite(sum(m["seconds"] for run in data["runs"].values() for m in run["models"].values()))
    data["loss_diagnostic"] = loss
    data["response_diagnostic"] = response
    workflow = Path(__file__).resolve().parent
    data["manifest_sha256"] = sha256((work / "manifest.json").read_bytes()).hexdigest()
    data["workflow_sha256"] = {name: sha256((workflow / name).read_bytes()).hexdigest() for name in (
        "run_pilot.py", "loss_diagnostic.py", "response_diagnostic.py", "publish_pilot.py",
    )}
    report = render(data, loss, response)
    outputs.mkdir(parents=True, exist_ok=True)
    with (outputs / "run3-2022EE-shared-tagger-pilot.json").open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
    with (outputs / "run3-2022EE-shared-tagger-pilot.md").open("x") as out:
        out.write(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("--tagger-source", type=Path, default=Path(__file__).resolve().parents[1] / "resolved_top.py")
    args = parser.parse_args()
    main(args.work, args.outputs, args.tagger_source)
