"""Check the result and publish a self-contained scoring bundle."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile


CHANNELS = ("single-lepton", "os-dilepton")
PREFIX = "run3-2022EE-resolved-top-tagger"


def load(work, name):
    return json.loads((work / name).read_text())


def validate(result, work, tagger_source):
    config, frozen = result["protocol"], result["model"]
    assert config == load(work, "protocol.json") and frozen == load(work, "frozen-model.json")
    assert sha256((work / "protocol.json").read_bytes()).hexdigest() == frozen["protocol_sha256"]
    assert sha256((work / "selected-checkpoint.pt").read_bytes()).hexdigest() == frozen["deployed"]["checkpoint_sha256"]
    assert sha256(tagger_source.read_bytes()).hexdigest() == frozen["training_code_sha256"]
    assert result["calibration"] == load(work, "frozen-operating-points.json")
    counts = result["source_counts"]
    assert set(counts) == {source["lfn"] for source in config["sources"]}
    for channel, processes in result["results"].items():
        nominal = config["nominal_background"][channel]
        for stats in result["calibration"][channel].values():
            cal = [counts[s["lfn"]] for s in config["sources"] if s["fold"] == "calibration" and s["process"] == nominal]
            inclusive = sum(n for group in cal for cell, n in group.items() if cell.startswith(channel+"/"))
            eligible = sum(n for group in cal for cell, n in group.items() if cell.startswith(channel+"/")
                           and (channel != "single-lepton" or not cell.startswith(channel+"/4to5/")))
            assert stats["total"] == stats["feasible"] == eligible
            assert stats["inclusive_total"] == inclusive
            assert stats["rate"] == stats["passed"]/eligible <= config["target"]
            assert stats["inclusive_rate"] == stats["passed"]/inclusive
        for process, regions in processes.items():
            test = [counts[s["lfn"]] for s in config["sources"] if s["fold"] == "test" and s["process"] == process]
            for label, report in regions.items():
                n = sum(k for group in test for cell, k in group.items() if cell.startswith(channel+"/")
                        and (label == "all" or cell.startswith(f"{channel}/{label}/")))
                for model in report["models"].values():
                    assert model["tag_pass"]["total"] == n
                    assert sum(model["tag_multiplicity"].values()) == n
                    for stats in model.values():
                        if isinstance(stats, dict) and "passed" in stats:
                            assert stats["rate"] == (stats["passed"]/stats["total"] if stats["total"] else None)
                for reference, metrics in report["selected_paired_to"].items():
                    for metric, paired in metrics.items():
                        base = report["models"][reference][metric]
                        selected = report["models"]["selected"][metric]
                        assert selected["total"] == base["total"] == paired["total"]
                        assert selected["passed"]-base["passed"] == paired["gains"]-paired["losses"]


def rate(stats):
    n, d = stats["passed"], stats["total"]
    return f"{n/d:.1%} ({n:,}/{d:,})" if d else "— (0 events)"


def report(result):
    frozen = result["model"]
    setup = frozen["deployed"]["metadata"]
    config = result["protocol"]
    lines = ["# Resolved hadronic top tagger for 2022EE NanoAOD", "",
             f"The frozen checkpoint uses the **{setup['architecture']}** architecture with "
             f"{setup['param_count']:,} learned parameters, full hard-negative weight and a cap of four on each "
             "standardized mass pull in the fixed prior. One checkpoint scores every selected trijet in both "
             "channels, including each of its three possible b-jet assignments. The accompanying cuts determine "
             "which disjoint candidates are kept at the event level.", "",
             "## Model selection before the final test", "",
             "The three architectures used the same development events, two random seeds, six training rounds and a "
             "checkpoint rule based on decoded recovery. The diagonal control uses the same transformer architecture "
             "and restricts each attention layer to one jet at a time. "
             "It measures the effect of giving jets access to the rest of the event. The choice between the trijet-only "
             "network and the transformer with full attention was fixed before any of the six reserved files were opened.", "",
             "| Seed | Trijet-only model | Transformer with full attention | Transformer with diagonal attention |",
             "| --- | ---: | ---: | ---: |"]
    for seed, run in frozen["runs"].items():
        vals = [run[name]["metadata"]["decoded_mean_recovery"] for name in ("candidate", "context", "diagonal")]
        lines.append(f"| {seed} | " + " | ".join(f"{v:.1%}" for v in vals) + " |")
    points = frozen["decision"]
    raw = sum(source["stop"] - source["start"] for source in config["sources"])
    lines.extend(["", f"Full attention changed the two-channel mean recovery by "
                  f"{100*points['mean_context_minus_candidate']:+.1f} percentage points against the trijet-only model and "
                  f"{100*points['mean_context_minus_diagonal']:+.1f} points against diagonal attention. "
                  f"The selected checkpoint was taken from training seed {setup['seed']}, fixed before the comparison. "
                  "Adding full attention required a gain in both runs over the trijet-only network and a mean gain "
                  "of at least one percentage point over both reference networks.", "",
                  "## Independent NanoAOD test", "",
                  f"The evaluation read {raw:,} entries across six files. Separate nominal top-pair files set the cuts "
                  "at a 10% target on events with enough jets to meet "
                  "the tag requirement. Single lepton needs two disjoint tops and therefore at least six jets. "
                  "OS dilepton needs one top. The same cut is used in all jet bins within a channel.", "",
                  "| Channel | Score | Confirmed four-top recovery | Inclusive four-top tag pass | Nominal background pass, feasible |",
                  "| --- | --- | ---: | ---: | ---: |"])
    for channel in CHANNELS:
        processes = result["results"][channel]
        nominal = config["nominal_background"][channel]
        for name, signal in processes["fourtop"]["all"]["models"].items():
            bg = processes[nominal]["all"]["models"][name]
            lines.append(f"| {channel} | {name.replace('_', ' ')} | {rate(signal['confirmed_recovery'])} | "
                         f"{rate(signal['tag_pass'])} | {rate(bg['feasible_tag_pass'])} |")
    lines.extend(["", "| Channel | Nominal background, 8–9 jets | Nominal background, ≥10 jets |",
                  "| --- | ---: | ---: |"])
    for channel in CHANNELS:
        nominal = result["results"][channel][config["nominal_background"][channel]]
        a, b = (rate(nominal[region]["models"]["selected"]["tag_pass"]) for region in ("8to9", "ge10"))
        lines.append(f"| {channel} | {a} | {b} |")
    lines.extend(["", "The results include paired event differences, within-event ranking, tag multiplicity, "
                  "truth ambiguities, and signed generator-weight summaries. The uncertainties refer to these MC "
                  "events at fixed cuts. Trigger validation, corrections, and the search sensitivity fit require "
                  "the full analysis setup.", ""])
    return "\n".join(lines)


def usage():
    return """# Score resolved top candidates

This directory contains one trained checkpoint and the cut for each analysis channel. The model uses the four-momentum of each selected jet and the ParticleNet and DeepJet discriminator branches specified by the preparation command. Selection requires jets above 20 GeV, leptons above 10 GeV, and at least two ParticleNet b tags per event. Every selected jet is eligible for every candidate role.

Run the script with `uv run resolved_top.py ...` or with Python and the dependencies listed at the top of the script. This example prepares and scores the single-lepton channel. Use `os-dilepton` in the selection and working-point filename for that channel.

```sh
uv run resolved_top.py prepare input.root events.jsonl \
  --sample my-2022ee-sample --b-branch Jet_btagPNetB --c-branch Jet_btagPNetCvL \
  --channel single-lepton --btag-threshold 0.2605 --physics-features
uv run resolved_top.py predict events.jsonl tagger.pt scores.jsonl \
  --benchmark-report working-point-single-lepton.json --all-assignments
```

Use `--mc` in `prepare` to store generator truth for simulation. Use `predict ... --all-assignments` without a working-point file to write the score for every trijet and b role. Predictions keep the input NanoAOD jet indices. The working-point files carry the digest of the checkpoint they were calibrated with.
"""


def smoke(bundle, results, work):
    check = work / "inference-check"
    check.mkdir()
    for channel in CHANNELS:
        inp, output = (check / f"{channel}-{suffix}.jsonl" for suffix in ("event", "prediction"))
        indices = [3, 5, 10, 12, 13, 18]
        event = dict(key=["sample", 1, 1, 1], channel=channel, flavors=results["protocol"]["features"],
                     indices=indices, jets=[[70.-i*6, i*.15, i-2., 8., .35, .2] for i in range(len(indices))],
                     jet_extra_branches=["Jet_btagDeepFlavB", "Jet_btagDeepFlavCvL", "Jet_btagDeepFlavCvB", "Jet_btagDeepFlavQG"],
                     jet_extras=[[.3, .2, .15, .4] for _ in indices])
        inp.write_text(json.dumps(event)+"\n")
        subprocess.run([sys.executable, str(bundle / "resolved_top.py"), "predict", str(inp), str(bundle / "tagger.pt"),
                        str(output), "--benchmark-report", str(bundle / f"working-point-{channel}.json"),
                        "--all-assignments"], check=True)
        row = json.loads(output.read_text())
        assert len(row["assignments"]) == 3*math.comb(len(indices), 3)
        assert row["tau"] == results["calibration"][channel]["selected"]["tau"]
        assert row["max_tags"] == (3 if channel == "single-lepton" else 2)
        assert all(set(item["indices"]) <= set(indices) and math.isfinite(item["score"]) for item in row["assignments"])


def main(work, outputs, tagger_source):
    results = load(work, "final-holdout.json")
    validate(results, work, tagger_source)
    outputs.mkdir(parents=True, exist_ok=True)
    bundle = work / "scoring-bundle"
    bundle.mkdir()
    copyfile(work / "selected-checkpoint.pt", bundle / "tagger.pt")
    copyfile(tagger_source, bundle / "resolved_top.py")
    digest = results["model"]["deployed"]["checkpoint_sha256"]
    for channel in CHANNELS:
        max_tags = 3 if channel == "single-lepton" else 2
        working = dict(channel=channel, max_tags=max_tags, required=2 if max_tags == 3 else 1,
                       models=[dict(tau=results["calibration"][channel]["selected"]["tau"],
                                    provenance=dict(checkpoint_sha256=digest))])
        (bundle / f"working-point-{channel}.json").write_text(json.dumps(working, indent=2)+"\n")
    (bundle / "README.md").write_text(usage())
    (bundle / "MODEL.md").write_text(report(results))
    smoke(bundle, results, work)
    with ZipFile(outputs / f"{PREFIX}.zip", "x", compression=ZIP_DEFLATED) as archive:
        for path in sorted(bundle.iterdir()):
            archive.write(path, path.name)
    with (outputs / f"{PREFIX}-report.md").open("x") as out:
        out.write(report(results))
    with (outputs / f"{PREFIX}-results.json").open("x") as out:
        json.dump(results, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("--tagger-source", type=Path, default=Path(__file__).resolve().parents[1] / "resolved_top.py")
    args = parser.parse_args()
    main(args.work, args.outputs, args.tagger_source)
