"""Validate frozen holdout aggregates before publishing the summary."""
from hashlib import sha256
import json
from pathlib import Path
import sys


PRIMARY = {"single-lepton": "2", "os-dilepton": "1"}
NAMES = {"mass_flavor": "Mass + ParticleNet b", "candidate": "Candidate-only",
         "residual": "Residual transformer"}


def rate_cell(stats):
    rate = f"{100*stats['rate']:.1f}%" if stats["rate"] is not None else "—"
    return f"{rate} ({stats['passed']:,}/{stats['total']:,})"


def paired_cell(stats):
    ci = stats["paired_bootstrap95"]
    if ci is None:
        return "—"
    return f"{100*stats['delta']:+.1f} pp [{100*ci[0]:+.1f}, {100*ci[1]:+.1f}]"


def verify(data, manifest, cuts):
    if data["manifest"] != manifest or data["calibration"] != cuts:
        raise ValueError("Report does not use the frozen manifest and threshold file")
    sources = {(row["source"]["process"], row["source"]["fold"]): row for row in data["census"]}
    if len(sources) != len(data["census"]) or set(sources) != {(s["process"], s["fold"]) for s in manifest["sources"]}:
        raise ValueError("Report has the wrong census sources")
    for channel, groups in data["results"].items():
        nominal = manifest["nominal_background"][channel]
        for required, by_process in groups.items():
            for cut in cuts[channel][required].values():
                expected = sources[nominal, "calibration"]["cutflow"][channel]["after_btags"]
                if cut["rate"] > manifest["target"] or cut["total"] != expected:
                    raise ValueError("Calibration differs from its target or census")
            for process, regions in by_process.items():
                fold = "stress" if process == "tt_enriched_os" else "test"
                cells = sources[process, fold]["regions"][channel]
                metric = "inclusive_confirmed" if process == "fourtop" else "pass"
                counters = {cell: v["selected"] for cell, v in cells.items()
                            if fold == "test" or cell.startswith(("8to9/", "ge10/"))}
                totals = {**counters, "all": sum(counters.values()),
                          "ge8": sum(v for k, v in counters.items() if k.startswith(("8to9/", "ge10/"))),
                          "ge10": sum(v for k, v in counters.items() if k.startswith("ge10/"))}
                for region, evaluations in regions.items():
                    if set(evaluations) != set(NAMES):
                        raise ValueError("Model missing in evaluation")
                    for name, stats in evaluations.items():
                        if stats[metric]["total"] != totals[region]:
                            raise ValueError("Evaluation denominator disagrees with census")
                        if name == "mass_flavor":
                            continue
                        for m, diff in stats["paired_to_mass_flavor"].items():
                            tested, baseline = stats[m], evaluations["mass_flavor"][m]
                            if (tested["total"] != baseline["total"] or tested["total"] != diff["total"]
                                    or tested["passed"] - baseline["passed"] != diff["gains"] - diff["losses"]):
                                raise ValueError("Paired comparison disagrees with the marginal counts")


def render(data):
    manifest = data["manifest"]
    lines = [
        "# Frozen 2022EE resolved-top search benchmark", "",
        "The benchmark uses six fixed windows in independent official Run3Summer22EE NanoAOD v12 files. "
        "Both checkpoint hashes were verified, and selected event keys were checked against the original "
        "training input. Models score all trijets and all possible b roles. The event preselection "
        "requires at least four jets with pT above 20 GeV, two ParticleNet b tags, and the specified "
        "single-lepton or opposite-sign dilepton selection above 10 GeV.", "",
        "## Census", "",
        "| Role | Fold | Processed | Selected single lepton | Selected OS dilepton | Single lepton ≥10 jets | OS dilepton ≥10 jets |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in data["census"]:
        selected = [row["cutflow"][ch]["after_btags"] for ch in PRIMARY]
        high = [sum(v["selected"] for k, v in row["regions"][ch].items() if k.startswith("ge10/")) for ch in PRIMARY]
        source = row["source"]
        lines.append(f"| {source['process']} | {source['fold']} | {row['processed']:,} | "
                     + " | ".join(f"{n:,}" for n in (*selected, *high)) + " |")
    lines.extend(["", "## Nominal calibration and held-out recovery", "",
                  "Thresholds were frozen on nominal top-pair calibration events at a target of at most "
                  "10% event pass rate. Exact recovery is conditional on having enough confirmed "
                  "hadronic tops. Paired intervals resample test events at the frozen thresholds.", "",
                  "| Channel | Required tops | Score | Calibration background | Test background | Exact recovery | Change vs mass + flavor, 95% interval |",
                  "| --- | ---: | --- | ---: | ---: | ---: | ---: |"])
    for channel in PRIMARY:
        for required, by_process in data["results"][channel].items():
            nominal = manifest["nominal_background"][channel]
            for name, title in NAMES.items():
                cal = data["calibration"][channel][required][name]
                bg = by_process[nominal]["all"][name]["pass"]
                sig = by_process["fourtop"]["all"][name]
                delta = sig.get("paired_to_mass_flavor", {}).get("confirmed")
                lines.append(f"| {channel} | {required} | {title} | {rate_cell(cal)} | {rate_cell(bg)} | "
                             f"{rate_cell(sig['confirmed'])} | {paired_cell(delta) if delta else 'Reference'} |")
    lines.extend(["", "## At least ten jets", "",
                  "The enriched dileptonic sample uses thresholds from nominal OS dilepton calibration. "
                  "Its pass rates carry no inclusive cross-section or stitching interpretation.", "",
                  "| Channel | Required tops | Score | Exact four-top recovery | Nominal background pass | Enriched background pass |",
                  "| --- | ---: | --- | ---: | ---: | ---: |"])
    for channel, required in PRIMARY.items():
        p = data["results"][channel][required]
        for name, title in NAMES.items():
            sig = p["fourtop"]["ge10"][name]["confirmed"]
            bg = p[manifest["nominal_background"][channel]]["ge10"][name]["pass"]
            stress = p.get("tt_enriched_os", {}).get("ge10", {}).get(name, {}).get("pass")
            lines.append(f"| {channel} | {required} | {title} | {rate_cell(sig)} | "
                         f"{rate_cell(bg)} | {rate_cell(stress) if stress else '—'} |")
    lines.extend(["", "The full JSON includes the jet and b-tag categories, inclusive confirmed "
                  "recovery, Wilson intervals for unit-count rates, and signed generator-weight ratios. "
                  "The intervals capture event counting uncertainty within the available files. "
                  "Data validation and the fit with systematic uncertainties remain separate studies.", ""])
    return "\n".join(lines)


def main(remote_work):
    work = Path(__file__).resolve().parent
    outputs = work.parents[1] / "outputs"
    data = json.loads((work / "holdout-report.json").read_text())
    cuts = json.loads((work / "frozen-thresholds.json").read_text())
    manifest = json.loads((work / "manifest.json").read_text())
    verify(data, manifest, cuts)
    artifacts = [work / name for name in ("frozen_holdout.py", "manifest.json", "frozen-thresholds.json")]
    data["provenance"] = dict(cern_directory=remote_work, local_artifacts={
        str(path): sha256(path.read_bytes()).hexdigest() for path in artifacts})
    text = render(data)
    with (outputs / "run3-2022EE-frozen-tagger-holdout.json").open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
    with (outputs / "run3-2022EE-frozen-tagger-holdout.md").open("x") as out:
        out.write(text)


if __name__ == "__main__":
    main(sys.argv[1])
