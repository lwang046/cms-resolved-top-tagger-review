"""Count the nominal search preselection in both reconstructed lepton channels."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import awkward as ak
import numpy as np
import uproot
from resolved_top import CHANNEL_CAPS, SINGLE_LEPTON_FIELDS, select_leptons, selected_jet_mask


def region(njets, nbtags):
    jet_bin = ("4to5", "6to7", "8to9", "ge10")[int(np.searchsorted([6, 8, 10], njets, side="right"))]
    return f"{jet_bin}/{nbtags if nbtags < 4 else 'ge4'}"


def census(source, b_branch, threshold, by_lepton_flavor=False):
    fields = [*SINGLE_LEPTON_FIELDS, "Muon_charge", "Electron_charge",
              "Jet_pt", "Jet_eta", "Jet_phi", "Jet_jetId", b_branch, "genWeight"]
    counts = {channel: dict(after_leptons=0, after_jets=0, after_btags=0) for channel in CHANNEL_CAPS}
    regions = {channel: defaultdict(lambda: np.zeros(4)) for channel in CHANNEL_CAPS}
    flavors = {channel: defaultdict(dict) for channel in CHANNEL_CAPS}
    names = [f"{j}/{b}" for j in ("4to5", "6to7", "8to9", "ge10") for b in ("2", "3", "ge4")]
    processed = 0
    sumw_blocks, sumw2_blocks = [], []
    file_gen_event_sumw = None
    with uproot.open(source["source"]) as root:
        tree = root["Events"]
        if not 0 <= source["start"] < source["stop"] <= tree.num_entries:
            raise ValueError("Census window is outside the Events tree")
        if source.get("catalog_entries", tree.num_entries) != tree.num_entries:
            raise ValueError("Census input entry count differs from the catalogue")
        if "Runs" in root and "genEventSumw" in root["Runs"]:
            file_gen_event_sumw = math.fsum(root["Runs"]["genEventSumw"].array(library="np"))
        for chunk in tree.iterate(fields, step_size=10000, entry_start=source["start"], entry_stop=source["stop"]):
            processed += len(chunk)
            raw_weights = ak.to_numpy(chunk.genWeight).astype(np.float64)
            if not np.isfinite(raw_weights).all():
                raise ValueError("Nonfinite generator weights in the census input")
            sumw_blocks.append(raw_weights.sum())
            sumw2_blocks.append(np.square(raw_weights).sum())
            for channel, cutflow in counts.items():
                lepton_mask, leptons = select_leptons(chunk, channel, analysis_pt=True, include_flavor=by_lepton_flavor)
                events = chunk[lepton_mask]
                keep = selected_jet_mask(events, 20, leptons)
                b = events[b_branch][keep]
                njets = ak.num(b, axis=1)
                nbtags = ak.sum(np.isfinite(b) & (b > threshold), axis=1)
                selected = (njets >= 4) & (nbtags >= 2)
                cutflow["after_leptons"] += len(events)
                cutflow["after_jets"] += int(ak.sum(njets >= 4))
                cutflow["after_btags"] += int(ak.sum(selected))
                weights = ak.to_numpy(events.genWeight[selected]).astype(np.float64)
                if not np.isfinite(weights).all():
                    raise ValueError("Nonfinite generator weights in selected events")
                nj = np.searchsorted([6, 8, 10], ak.to_numpy(njets[selected]), side="right")
                nb = np.minimum(ak.to_numpy(nbtags[selected]), 4) - 2
                cells = nj * 3 + nb
                components = (np.ones_like(weights), weights, weights ** 2, weights < 0)
                sums = np.array([np.bincount(cells, weights=w, minlength=len(names)) for w in components]).T
                for name, total in zip(names, sums, strict=True):
                    regions[channel][name] += total
                if by_lepton_flavor:
                    nmuons = ak.to_numpy(ak.sum(leptons.is_muon[selected], axis=1))
                    labels = ("e", "mu") if channel == "single-lepton" else ("ee", "emu", "mumu")
                    for nmuon, label in enumerate(labels):
                        target = flavors[channel][label]
                        entries = nmuons == nmuon
                        sums_by_flavor = np.array([
                            np.bincount(cells[entries], weights=w[entries], minlength=len(names))
                            for w in components
                        ]).T
                        for name, total in zip(names, sums_by_flavor, strict=True):
                            target.setdefault(name, np.zeros(4))
                            target[name] += total

    def moments(x):
        return dict(selected=int(x[0]), sumw=x[1], sumw2=x[2], negative=int(x[3]))

    for channel in CHANNEL_CAPS:
        assert sum(x[0] for x in regions[channel].values()) == counts[channel]["after_btags"]
        if by_lepton_flavor:
            assert all(sum(x[name][0] for x in flavors[channel].values()) == total[0]
                       for name, total in regions[channel].items())
    if processed != source["stop"] - source["start"]:
        raise ValueError("Incomplete census window")
    result = dict(source=source, processed=processed, processed_sumw=math.fsum(sumw_blocks),
                  processed_sumw2=math.fsum(sumw2_blocks), file_gen_event_sumw=file_gen_event_sumw,
                  cutflow=counts, regions={
        channel: {name: moments(x) for name, x in rows.items()} for channel, rows in regions.items()
    })
    if by_lepton_flavor:
        result["by_flavor"] = {
            channel: {flavor: {name: moments(x) for name, x in rows.items()}
                      for flavor, rows in group.items()} for channel, group in flavors.items()
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    for source in manifest["sources"]:
        print(json.dumps(census(source, manifest["features"][0], manifest["btag_threshold"]),
                         allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
