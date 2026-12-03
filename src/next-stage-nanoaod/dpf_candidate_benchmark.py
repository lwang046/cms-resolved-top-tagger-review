"""Evaluate frozen resolved-top scores using the DPF 2026 slide's ttbar sample definitions."""
from collections import Counter, defaultdict
import json
import sys
from time import perf_counter

import awkward as ak
import numpy as np
import torch
import uproot
import vector
from sklearn.metrics import roc_curve, auc

from compare import load_models, mass_scores
from event_features import b_terms, mass_flavor_scores
import resolved_top as rt


GEN = ("pdgId", "genPartIdxMother", "statusFlags", "eta", "phi")
JET = ("pt", "eta", "phi", "mass")
IDS = ("run", "luminosityBlock", "event")
PT_EDGES = np.array([0, 80, 120, 160, 200, 250, 300, 400, np.inf])
TARGETS = (.01, .02, .05, .10)


def cleaning_leptons(chunk):
    muon = ((chunk.Muon_pt > 10) & (abs(chunk.Muon_eta) < 2.4)
            & chunk.Muon_tightId & (chunk.Muon_pfRelIso04_all < .15))
    sc_eta = abs(chunk.Electron_eta + chunk.Electron_deltaEtaSC)
    electron = ((chunk.Electron_pt > 10) & (sc_eta < 2.5)
                & ((sc_eta < 1.4442) | (sc_eta > 1.566)) & (chunk.Electron_cutBased >= 4))
    return ak.concatenate([
        ak.zip({"eta": chunk.Muon_eta, "phi": chunk.Muon_phi})[muon],
        ak.zip({"eta": chunk.Electron_eta, "phi": chunk.Electron_phi})[electron],
    ], axis=1)


def event_rows(spec, features, deepjet_wp, counts, met_branch, physics_features=False):
    b, c = features
    fields = [*IDS, "genWeight", met_branch, "Jet_jetId", "Jet_btagDeepFlavB", b, c,
              *rt.SINGLE_LEPTON_FIELDS, *("Jet_" + k for k in JET),
              *("GenPart_" + k for k in GEN)]
    extras = rt.PHYSICS_BRANCHES if physics_features else ()
    fields.extend(branch for branch in extras if branch not in fields)
    with uproot.open(spec["source"] + ":Events", timeout=30) as tree:
        if tree.num_entries < spec["stop"]:
            raise ValueError("Requested entry window extends beyond the ROOT tree")
        for chunk in tree.iterate(fields, entry_start=spec["start"], entry_stop=spec["stop"],
                                  step_size=5000):
            counts["processed"] += len(chunk)
            chunk = chunk[np.isfinite(chunk.genWeight) & (chunk.genWeight >= 0)]
            counts["after_genweight"] += len(chunk)
            chunk = chunk[chunk[met_branch] > 100]
            counts["after_met"] += len(chunk)
            jets = ak.zip({**{key: chunk["Jet_" + key] for key in JET},
                           "b": chunk[b], "c": chunk[c], "deepjet": chunk.Jet_btagDeepFlavB,
                           **{branch: chunk[branch] for branch in extras}})
            jets = jets[rt.selected_jet_mask(chunk, 20., cleaning_leptons(chunk))]
            enough = ak.num(jets, axis=1) >= 5
            jets, chunk = jets[enough], chunk[enough]
            counts["after_jets"] += len(jets)
            tagged = ak.any(jets.deepjet > deepjet_wp, axis=1)
            jets, chunk = jets[tagged], chunk[tagged]
            counts["after_btags"] += len(jets)
            gen = ak.zip({key: chunk["GenPart_" + key] for key in GEN})
            for ident, jet_list, particles in zip(ak.to_list(chunk[list(IDS)]), ak.to_list(jets),
                                                  ak.to_list(gen), strict=True):
                key = (spec["dataset"], *(ident[k] for k in IDS))
                columns = [*JET, "b", "c"]
                values = np.array([[j[k] for k in columns] for j in jet_list])
                values[:, 3] = np.where(np.isfinite(values[:, 3]), np.maximum(values[:, 3], 0), 0)
                flavors = values[:, 4:]
                values[:, 4:] = np.where(np.isfinite(flavors) & (flavors >= 0), flavors, -1.)
                labels = rt.labels_from_gen({name: [p[name] for p in particles] for name in GEN}, values)
                event = dict(key=key, jets=values, indices=list(range(len(jet_list))),
                             deepjet=[j["deepjet"] for j in jet_list])
                if extras:
                    raw = np.array([[j[branch] for branch in extras] for j in jet_list])
                    event.update(jet_extra_branches=extras,
                                 jet_extras=np.where(np.isfinite(raw) & (raw >= 0) & (raw <= 1), raw, -1))
                yield event, labels


def candidate_rows(event, labels, signal, predictors, coefficient):
    if labels is None:
        return {}
    positive = {tuple(t) for t in labels["tops"]} if signal else set()
    complete = labels["n_parsed_tops"] == 2 and not labels["unparsed_top_reasons"]
    good_background = complete and labels["n_had_tops"] == int(signal)
    if not positive and not good_background:
        return {}
    mass = mass_scores(event)
    scores = {name: predict(event) for name, predict in predictors.items() if name != "mass"}
    scores["mass_flavor"] = mass_flavor_scores(mass, b_terms(event), coefficient)
    if any(values.keys() != mass.keys() for values in scores.values()):
        raise ValueError("Scorers disagree on the candidate set")
    p4 = vector.array({k: event["jets"][:, i] for i, k in enumerate(JET)})
    deepjet = np.array(event["deepjet"])
    deepjet = np.where(np.isfinite(deepjet), deepjet, -np.inf)
    selections = {}
    if positive:
        selections["signal"] = positive
    if good_background:
        masked = {tuple(t) for t in labels["masked_tops"]}
        role = "semileptonic_fakes" if signal else "dileptonic_fakes"
        selections[role] = mass.keys() - positive - masked
    result = {}
    for category, candidates in selections.items():
        if not candidates:
            continue
        tags = sorted(candidates)
        b, j, k = np.array(tags).T
        pt = (p4[b] + p4[j] + p4[k]).pt
        bins = np.searchsorted(PT_EDGES, pt, side="right") - 1
        if np.any(bins < 0) or np.any(bins >= len(PT_EDGES) - 1):
            raise ValueError("Candidate pT outside recorded bins")
        highest = (((deepjet[b] > deepjet[j]) | ((deepjet[b] == deepjet[j]) & (b < j)))
                   & ((deepjet[b] > deepjet[k]) | ((deepjet[b] == deepjet[k]) & (b < k))))
        result[category] = dict(pt_bin=bins, highest=highest,
                                scores={name: np.array([values[t] for t in tags])
                                        for name, values in scores.items()})
    return result


def combine(events, model, acceptance):
    bins, scores, event_ids = [], [], []
    for i, row in enumerate(events):
        keep = row["highest"] if acceptance == "highest_deepjet_b_role" else slice(None)
        values = row["scores"][model][keep]
        bins.append(row["pt_bin"][keep])
        scores.append(values)
        event_ids.append(np.full(len(values), i, dtype=np.int64))
    return tuple(np.concatenate(items) for items in (scores, bins, event_ids))


def choose_cut(scores, weights, target):
    keep = weights > 0
    order = np.argsort(scores[keep])[::-1]
    s, w = scores[keep][order], weights[keep][order]
    pass_counts = np.cumsum(w, dtype=float)
    i = min(np.searchsorted(pass_counts, target * pass_counts[-1], side="right"), len(s) - 1)
    return float(s[i])


def efficiency(scores, weights, ids, threshold, events, rng):
    passed = scores > threshold
    den = np.bincount(ids, weights=weights, minlength=events)
    num = np.bincount(ids, weights=weights * passed, minlength=events)
    ratios = []
    for _ in range(300):
        indices = rng.integers(events, size=events)
        total = den[indices].sum()
        if total > 0:
            ratios.append(num[indices].sum() / total)
    return dict(rate=float(num.sum() / den.sum()),
                event_bootstrap95=np.quantile(ratios, [.025, .975]).tolist(),
                candidates=len(scores), passed_candidates=int(passed.sum()),
                contributing_events=int(np.count_nonzero(den)),
                passing_events=int(np.count_nonzero(num)))


def evaluate(rows, model_names):
    result = {}
    for acceptance in ("all_b_roles", "highest_deepjet_b_role"):
        result[acceptance] = {}
        for model in model_names:
            groups = {key: combine(events, model, acceptance) for key, events in rows.items()}
            model_result = {}
            result[acceptance][model] = model_result
            for mode in ("unit_candidates", "calibration_pt_matched"):
                ratios = np.ones(len(PT_EDGES) - 1)
                signal_support = np.ones_like(ratios)
                cal_sig, cal_bg = (groups["calibration", c] for c in ("signal", "background"))
                ps, pb = (np.bincount(gr[1], minlength=len(ratios)).astype(float)
                          for gr in (cal_sig, cal_bg))
                if mode == "calibration_pt_matched":
                    common = (ps > 0) & (pb > 0)
                    ratios[:] = 0.
                    ratios[common] = ps[common] / pb[common]
                    signal_support = common.astype(float)
                sig, bg = (groups["test", c] for c in ("signal", "background"))
                ws, wb = signal_support[sig[1]], ratios[bg[1]]
                if min(ws.sum(), wb.sum()) <= 0.:
                    raise ValueError("No test candidate weight in the calibrated support")
                y = np.r_[np.ones(len(ws)), np.zeros(len(wb))]
                fpr, tpr, _ = roc_curve(y, np.r_[sig[0], bg[0]], sample_weight=np.r_[ws, wb])
                # Leave the held-out ROC untouched by threshold calibration.
                right = np.searchsorted(fpr, TARGETS, side="right") - 1
                grid = np.r_[0., np.geomspace(1e-4, .1, 100), np.linspace(.11, 1., 90)]
                rng = np.random.default_rng(20221212)
                points = {}
                for target, index in zip(TARGETS, right, strict=True):
                    cut = choose_cut(cal_bg[0], ratios[cal_bg[1]], target)
                    bg_rate = float(np.average(cal_bg[0] > cut, weights=ratios[cal_bg[1]]))
                    if bg_rate > target + 1e-12:
                        raise ValueError("Calibrated rate exceeds target")
                    points[str(target)] = dict(
                        threshold=cut, calibration_background_efficiency=bg_rate,
                        descriptive_roc_signal_efficiency=float(tpr[index]),
                        descriptive_roc_background_efficiency=float(fpr[index]),
                        test_signal=efficiency(sig[0], ws, sig[2], cut, len(rows["test", "signal"]), rng),
                        test_background=efficiency(bg[0], wb, bg[2], cut, len(rows["test", "background"]), rng))
                model_result[mode] = dict(
                    auc=float(auc(fpr, tpr)), operating_points=points,
                    roc_grid=[dict(background_efficiency=float(x), signal_efficiency=float(tpr[i]))
                              for x, i in zip(grid, np.searchsorted(fpr, grid, side="right") - 1,
                                              strict=True)],
                    calibration_pt_hist_signal=ps.astype(int).tolist(),
                    calibration_pt_hist_background=pb.astype(int).tolist(),
                    pt_weight_background=ratios.tolist(),
                    pt_support_signal=signal_support.astype(int).tolist(),
                    test_signal_candidates_zero_weight=int(np.count_nonzero(ws == 0)),
                    test_background_candidates_zero_weight=int(np.count_nonzero(wb == 0)),
                )
    return result


def main(config, excluded_keys=()):
    started = perf_counter()
    torch.set_num_threads(1)
    predictors = load_models(config)
    selected, source_counts, seen = defaultdict(list), [], set()
    excluded_keys = set(excluded_keys)
    with torch.inference_mode():
        for spec in config["sources"]:
            counts = Counter()
            for event, labels in event_rows(spec, config["features"], config["deepjet_wp"], counts,
                                            config["met_branch"], config.get("physics_features", False)):
                if event["key"] in seen:
                    raise ValueError("Duplicate selected event between processed source windows")
                if event["key"] in excluded_keys:
                    raise ValueError("Training and evaluation share an event")
                seen.add(event["key"])
                if labels is None:
                    counts["unlabeled"] += 1
                elif labels["unparsed_top_reasons"]:
                    counts["partially_parsed"] += 1
                by_role = candidate_rows(event, labels, spec["class"] == "signal", predictors,
                                         config["mass_flavor_coefficient"])
                for role, row in by_role.items():
                    counts[f"{role}_events"] += 1
                    counts[f"{role}_candidates"] += len(row["pt_bin"])
                    counts[f"{role}_highest_deepjet_candidates"] += int(row["highest"].sum())
                    selected[spec["split"], role].append(row)
            if counts["processed"] != spec["stop"] - spec["start"]:
                raise ValueError("Incomplete source window")
            print(spec["process"], spec["split"], dict(counts), file=sys.stderr, flush=True)
            source_counts.append(dict(**spec, counts=dict(counts)))
    result = {}
    for role in ("dileptonic_fakes", "semileptonic_fakes"):
        rows = {(split, category): selected[split, orig]
                for split in ("calibration", "test")
                for category, orig in (("signal", "signal"), ("background", role))}
        result[role] = evaluate(rows, (*config["models"], "mass_flavor"))
    report = dict(config=config, source_counts=source_counts, results=result,
                  elapsed_seconds=perf_counter() - started)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main(json.load(sys.stdin))
