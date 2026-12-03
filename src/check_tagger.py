"""Exercise the public prepare/train/predict commands with invented NanoAOD-like events."""
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import awkward as ak
import numpy as np
import torch
import uproot
import resolved_top as rt

ROOT = Path(__file__).resolve().parent
SCRATCH = ROOT.parent / ".work"
SCRATCH.mkdir(exist_ok=True)
RUN = Path(tempfile.mkdtemp(prefix="tagger-check-", dir=SCRATCH))
torch.set_num_threads(1)
torch.manual_seed(42)
rng = np.random.default_rng(42)


def cli(*args):
    subprocess.run([sys.executable, str(ROOT / "resolved_top.py"), *map(str,args)], check=True)


def fixture(path):
    events = []
    for number in range(96):
        # Four distinct directions per side ensure unique nearest-object labels.
        count = number % 3
        pdg, parent, y, phi = [], [], [], []
        jets = [[12., 0., 0., 2., .1, .1]]
        for side in range(2):
            base = len(pdg)
            sign = (-1)**side
            had = side < count
            pdg.extend([sign*x for x in (6,5,24,2 if had else -11,-1 if had else 12)])
            parent.extend([-1,base,base,base+2,base+2])
            eta = 1. if side == 0 else -1.
            y.extend([eta]*5)
            phi.extend([0.,-1.4,0.,0.,1.4])
            for child, (pt,b) in enumerate([(65.,.92),(50.,.08),(46.,.03)]):
                if child and not had:
                    continue
                jets.append([pt+rng.uniform(-2,2),eta,[-1.4,0.,1.4][child],6.,b,.2])
        jets.append([39.,0.,2.2,5.,.15,.1])
        events.append(dict(run=1, luminosityBlock=1,event=number, genWeight=(-1.)**number,
                           **{f"Jet_{k}":list(v) for k,v in zip(("pt","eta","phi","mass","B","C"),zip(*jets))},
                           GenPart_pdgId=pdg,GenPart_genPartIdxMother=parent,GenPart_eta=y,GenPart_phi=phi,
                           GenPart_statusFlags=[(1 << 8) | (1 << 13)] * len(pdg)))
        entry = events[-1]
        muon = number in (0, 1, 2, 4, 7, 8, 10)
        electron = number in (4, 5, 8)
        entry.update(
            Muon_pt=[{7:12., 8:12., 10:10.}.get(number, 40.)] if muon else [],
            Muon_tightId=[True] if muon else [], Muon_charge=[1] if muon else [],
            Muon_eta=[1. if number == 2 else 0.] if muon else [],
            Muon_phi=[0. if number == 2 else 2.2] if muon else [],
            Muon_pfRelIso04_all=[.05] if muon else [],
            Electron_pt=[12. if number == 8 else 45.] if electron else [],
            Electron_cutBased=[4] if electron else [],
            Electron_charge=[1 if number == 8 else -1] if electron else [],
            Electron_eta=[0.] if electron else [], Electron_deltaEtaSC=[0.] if electron else [],
            Electron_phi=[-2.2] if electron else [],
            Jet_jetId=[2] * len(jets),
        )
        if number == 2:
            entry["Jet_jetId"][-1] = 0
        if number == 7:
            entry["Jet_pt"][-2:] = [23., 20.]
    events[0]["Jet_mass"][-1] = -2.
    events[0]["Jet_B"][-1] = float("nan")
    events[0]["Jet_C"][-1] = -999.
    for event in events:
        for i, branch in enumerate(rt.PHYSICS_BRANCHES):
            event[branch] = [.1 * (i + 1)] * len(event["Jet_pt"])
    events[0][rt.PHYSICS_BRANCHES[-1]][-1] = float("nan")
    with uproot.recreate(path) as out:
        out.mktree("Events",{k:ak.Array([e[k] for e in events]) for k in events[0]})


cli("--help")
fixture(RUN / "fixture.root")
cli("prepare", RUN/"fixture.root", RUN/"events.jsonl", "--sample","toy","--b-branch","Jet_B",
    "--c-branch","Jet_C","--mc")
events = list(rt.records(RUN/"events.jsonl"))
assert len(events) == 96
prepare_options = ("--sample", "toy", "--b-branch", "Jet_B", "--c-branch", "Jet_C",
                   "--mc", "--single-lepton", "--entry-stop", "6")
cli("prepare", RUN/"fixture.root", RUN/"single-lepton.jsonl", *prepare_options)
selected = list(rt.records(RUN/"single-lepton.jsonl"))
assert [event["key"][-1] for event in selected] == [1, 2, 5]
assert selected[0]["indices"] == [1, 2, 3, 4]  # removes the muon-overlapping extra jet
assert selected[1]["indices"] == [1, 3, 4, 5, 6]  # removes a W jet and a jet failing ID
assert selected[1]["tops"] == [[4, 5, 6]] and selected[1]["genWeight"] == 1.
cli("prepare", RUN/"fixture.root", RUN/"six-jets.jsonl", *prepare_options, "--min-jets", "6")
assert [record["key"][-1] for record in rt.records(RUN/"six-jets.jsonl")] == [5]
for channel, event_ids in (("single-lepton", [1, 2, 5, 7]), ("os-dilepton", [4])):
    prepared = RUN / f"analysis-{channel}.jsonl"
    cli("prepare", RUN/"fixture.root", prepared, "--sample", "toy", "--b-branch", "Jet_B",
        "--c-branch", "Jet_C", "--mc", "--channel", channel, "--btag-threshold", ".8",
        "--entry-stop", "11")
    rows = list(rt.records(prepared))
    assert [row["key"][-1] for row in rows] == event_ids
    assert all(row["channel"] == channel and row["n_btags"] == 2 and len(row["jets"]) >= 4 for row in rows)
    if channel == "single-lepton":
        soft = rows[-1]
        assert len(soft["jets"]) == 4 and min(jet[0] for jet in soft["jets"]) == 23.
        assert len(soft["tops"]) == 1
        assignments = rt.assignment_scores(rt.Tagger(direct=True).eval(), soft)
        assert len(assignments) == 12 and any(soft["jets"][soft["indices"].index(b)][4] < .8 for b, _, _ in assignments)
cli("prepare", RUN/"fixture.root", RUN/"vetoed-btags.jsonl", "--sample", "toy", "--b-branch", "Jet_B",
    "--c-branch", "Jet_C", "--channel", "os-dilepton", "--btag-threshold", ".95", "--entry-stop", "11")
assert list(rt.records(RUN/"vetoed-btags.jsonl")) == []
assert events[0]["jets"][-1][3:] == [0., -1., -1.]
for i,e in enumerate(events):
    assert len(e["tops"]) == i%3 and len(e["pairs"]) == i%3
    assert e["indices"][0] == 1 and e["genWeight"] == (-1.)**i
    for b,j,k in e["tops"]:
        assert e["jets"][e["indices"].index(b)][4] > .9
x = torch.tensor(events[2]["jets"])
order = torch.randperm(len(x))
for direct in [False,True]:
    model = rt.Tagger(direct=direct).eval()
    def mapped(tensor, idx):
        assignments, scores, _, _ = model(tensor)
        return {(int(idx[b]), *sorted((int(idx[j]),int(idx[k])))): s.item()
                for (b,j,k),s in zip(assignments,scores)}
    original = mapped(x, torch.arange(len(x)))
    shuffled = mapped(x[order], order)
    assert original.keys() == shuffled.keys()
    np.testing.assert_allclose(list(original.values()), [shuffled[k] for k in original],atol=2e-6)
    assert len(original) == 3 * len(list(itertools.combinations(range(len(x)),3)))
    for n in [0,1,2]:
        assert len(model(x[:n])[1]) == 0

physics_events = RUN / "physics-events.jsonl"
cli("prepare", RUN/"fixture.root", physics_events, "--sample", "toy", "--b-branch", "Jet_B",
    "--c-branch", "Jet_C", "--mc", "--physics-features")
physics_rows = list(rt.records(physics_events))
assert physics_rows[0]["jet_extras"][-1][-1] == -1.
labelled = RUN / "physics-epochs.jsonl"
with labelled.open("x") as out:
    for event in physics_rows:
        print(json.dumps(dict(event, channel="single-lepton")), file=out)
expected_matchable = sum(rt.partition(event["key"]) == "validation" and len(event["tops"]) >= 2
                         for event in physics_rows)
assert expected_matchable > 0
for architecture in rt.PHYSICS_ARCHITECTURES:
    physics_model = rt.make_model(architecture, True).eval()
    event = physics_rows[2]
    inputs = rt.model_jets(physics_model, event)
    triples, prior, _, _ = physics_model(inputs)
    first = triples[0].tolist()
    p4 = rt.vector.array(dict(zip(("pt", "eta", "phi", "mass"), inputs[first, :4].numpy().T)))
    w = p4[1] + p4[2]
    expected = 4 * inputs[first[0], 4].item() - ((w.mass - 80.4) / 15)**2 - (((w + p4[0]).mass - 172.5) / 25)**2
    assert math.isclose(prior[0].item(), expected, abs_tol=2e-5)
    with torch.no_grad():
        physics_model.residual[-1].weight.normal_()
    permuted = dict(event, **{key: [event[key][i] for i in order]
                              for key in ("jets", "jet_extras", "indices")})
    scores_a = rt.assignment_scores(physics_model, event)
    scores_b = rt.assignment_scores(physics_model, permuted)
    np.testing.assert_allclose(list(scores_a.values()), [scores_b[k] for k in scores_a], atol=5e-5)
    assert len(scores_a) == 3 * math.comb(len(event["jets"]), 3)
    assert all(len(physics_model(inputs[:n])[1]) == 0 for n in range(3))
    checkpoint = RUN / f"physics-{architecture}.pt"
    cli("train", labelled, checkpoint, "--epochs", 1, "--architecture", architecture,
        "--decoded-validation-tau", "-100")
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["architecture"] == architecture and saved["validation_operating_point"]["fake_rate"] <= .02
    assert saved["decoded_validation_tau"] == -100.
    assert saved["decoded_validation"]["single-lepton"]["total"] == expected_matchable
    assert saved["decoded_validation"]["os-dilepton"]["rate"] is None
    cli("predict", physics_events, checkpoint, RUN / f"predicted-{architecture}.jsonl", "--all-assignments")
    prediction = list(rt.records(RUN / f"predicted-{architecture}.jsonl"))[2]
    with torch.inference_mode():
        restored = rt.assignment_scores(rt.model_from_checkpoint(saved), event)
    predicted = {tuple(row["indices"]): row["score"] for row in prediction["assignments"]}
    assert predicted.keys() == restored.keys()
    np.testing.assert_allclose(list(predicted.values()), [restored[k] for k in predicted], atol=2e-6)
    try:
        rt.assignment_scores(physics_model, events[2])
    except ValueError as err:
        assert "--physics-features" in str(err)
    else:
        raise AssertionError("Physics tagger silently inferred missing DeepJet features")

grad_scores = torch.tensor([0., 1., 8.], requires_grad=True)
rt.hard_candidate_loss(grad_scores, torch.tensor([[0, 1, 2], [1, 0, 2], [3, 4, 5]]),
                       torch.tensor([True, False, False]), torch.tensor([True, True, False])).backward()
assert grad_scores.grad[0] < 0 and grad_scores.grad[1] > 0 and grad_scores.grad[2] == 0

assert set(rt.decode([(0,1,2),(0,3,4),(1,2,5)],[9.,6.,6.],0)) == {(0,3,4),(1,2,5)}
assert rt.decode([(0,1,2)],[.1],.1) == ()
for direct,aux,name in [(True,0,"direct"),(False,0,"hierarchical"),(False,.1,"auxiliary")]:
    args = ["--direct"] if direct else []
    model_path = RUN / (name+".pt")
    cli("train", RUN/"events.jsonl", model_path,"--epochs",2,"--aux",aux,*args)
    cli("predict", RUN/"events.jsonl", model_path,RUN/(name+".jsonl"),"--tau","-2","--test-only")
    rows = list(rt.records(RUN/(name+".jsonl")))
    assert len(rows) == sum(rt.partition(e["key"]) == "test" for e in events) > 0
    for r in rows:
        used = [j for tag in r["tags"] for j in tag["indices"]]
        assert len(used) == len(set(used)) and set(used) <= set(events[r["key"][-1]]["indices"])
print("Synthetic software checks passed.",RUN)

# Use separate slices of the toy sample to exercise each benchmark denominator.
for channel, background_count, required in [("single-lepton",1,2), ("os-dilepton",0,1)]:
    signal = RUN / f"{channel}-signal.jsonl"
    background = RUN / f"{channel}-background.jsonl"
    with signal.open("x") as sig, background.open("x") as bg:
        for event in events:
            destination = bg if len(event["tops"]) == background_count else sig
            destination.write(json.dumps(event)+"\n")
    report = RUN / f"{channel}-benchmark.json"
    cli("benchmark", signal, background, report, "--channel", channel, "--target", 0,
        "--no-calibrate", "--tau", -100, "--tau", 100, "--checkpoint", RUN/"direct.pt",
        "--checkpoint", RUN/"hierarchical.pt", "--checkpoint", RUN/"auxiliary.pt")
    models = json.loads(report.read_text())["models"]
    test_events = [e for e in events if rt.partition(e["key"]) == "test"]
    eligible = sum(len(e["tops"]) >= required and len(e["tops"]) != background_count for e in test_events)
    for model in models:
        assert model["test"]["signal"]["total"] == eligible > 0
        assert model["test"]["background"]["total"] == sum(len(e["tops"]) == background_count for e in test_events) > 0
        assert model["scan"][-1]["background"]["passed"] == 0
        best = max((r for r in model["scan"] if r["background"]["rate"] == 0),
                   key=lambda r: (r["signal"]["rate"], r["tau"]))
        assert model["tau"] == best["tau"]
    assert all(m["paired_to_first"]["signal"]["total"] == eligible for m in models[1:])
    auto_report = RUN / f"{channel}-calibrated.json"
    cli("benchmark", signal, background, auto_report, "--channel", channel, "--target", 0.4,
        "--checkpoint", RUN/"direct.pt", "--checkpoint", RUN/"auxiliary.pt")
    auto = json.loads(auto_report.read_text())
    assert auto["calibrated"] and auto["models"][0]["scan"] == []
    for model in auto["models"]:
        assert model["provenance"]["train_input_sha256"] == rt.file_sha256(RUN/"events.jsonl")
        assert model["validation_at_tau"]["background"]["rate"] <= 0.4
        assert {"signal_clean", "signal_purity", "by_njets"} <= model["test"].keys()
        assert "weighted_rate" in model["test"]["signal"]
    assert "mcnemar_p" in auto["models"][1]["paired_to_first"]["signal"]
    report_predictions = RUN / f"{channel}-report-predictions.jsonl"
    cli("predict", signal, RUN/"direct.pt", report_predictions, "--benchmark-report", auto_report,
        "--test-only")
    prediction = next(rt.records(report_predictions))
    assert prediction["max_tags"] == auto["max_tags"]
    assert prediction["tau"] == auto["models"][0]["tau"]
    if channel == "single-lepton":
        original = torch.load(RUN/"direct.pt", weights_only=True)
        assert original["aux"] == 0.0
        changed = RUN/"different-input.pt"
        torch.save(dict(original, train_input_sha256="different"), changed)
        rejected = RUN/"provenance-rejected.json"
        cmd = [sys.executable, str(ROOT/"resolved_top.py"), "benchmark", str(signal), str(background),
               str(rejected), "--channel", channel, "--target", "0.4", "--checkpoint", str(RUN/"direct.pt"),
               "--checkpoint", str(changed)]
        result = subprocess.run(cmd, capture_output=True, text=True,
                                env={**os.environ, "NO_COLOR": "1", "COLUMNS": "160"})
        assert result.returncode and "Checkpoint provenance mismatch" in result.stderr
        assert not rejected.exists()
print("Both channel benchmarks passed.", RUN)

# Hand-scored assignments isolate metric correctness from random model scores.
class FixedScores(torch.nn.Module):
    def forward(self, jets):
        assignments = torch.tensor([[0, 1, 2], [3, 4, 5]])
        return assignments, torch.tensor([4., 2.]), None, None


metric_paths = {role: RUN / f"metric-{role}.jsonl" for role in ("signal", "background")}
for role, path in metric_paths.items():
    with path.open("x") as out:
        kept = 0
        for number in itertools.count():
            key = [role, 1, 1, number]
            if rt.partition(key) != "validation":
                continue
            event = dict(key=key, jets=[[40., 0., 0., 3., .2, .1]]*6,
                         indices=[1,3,5,7,9,11], flavors=["Jet_B","Jet_C"])
            if role == "signal":
                # Second event swaps the b and a W daughter in the second triplet.
                event["tops"] = [[1,5,3], [7,9,11] if kept == 0 else [9,7,11]]
            out.write(json.dumps(event)+"\n")
            kept += 1
            if kept == 2:
                break
results, _ = rt.evaluate_split(FixedScores(), ["Jet_B","Jet_C"], metric_paths,
                               "validation", [0., 3.], 2)
assert results[0.]["signal"] == [True, False]
assert results[0.]["background"] == [True, True]
assert results[3.]["signal"] == results[3.]["background"] == [False, False]
print("Original-index, b-role and extra-tag metric checks passed.")

# 1. Per-top masking: a split leptonic-b or merged 3rd top must not drop 2 clean hadronic tops.
gen_amb = dict(
    pdgId=[6, 5, 24, 2, -1,   -6, -5, -24, -2, 1,   6, 5, 24, 2, -1,   -6, -5, -24, 11, -12],
    genPartIdxMother=[-1, 0, 0, 2, 2,  -1, 5, 5, 7, 7,  -1, 10, 10, 12, 12,  -1, 15, 15, 17, 17],
    eta=[1.0, 1.0, 1.0, 1.0, 1.0,  -1.0, -1.0, -1.0, -1.0, -1.0,  0.0, 0.0, 0.0, 0.0, 0.0,  0.5, 0.5, 0.5, 0.5, 0.5],
    phi=[0.0, -2.5, 0.0, -1.8, -1.1,  0.0, -2.5, 0.0, -1.8, -1.1,  0.0, 0.2, 0.0, 0.9, 1.0,  2.2, 2.2, 2.2, 2.8, 2.8],
    statusFlags=[(1 << 8) | (1 << 13)] * 20,
)
jets_amb = np.array([
    [60., 1.0, -2.5, 5., .9, .1], [50., 1.0, -1.8, 5., .1, .1], [45., 1.0, -1.1, 5., .1, .1],   # clean top 1
    [60., -1.0, -2.5, 5., .9, .1], [50., -1.0, -1.8, 5., .1, .1], [45., -1.0, -1.1, 5., .1, .1], # clean top 2
    [60., 0.0, 0.2, 5., .9, .1], [70., 0.0, 0.95, 5., .1, .1],                                   # merged W on top 3
    [55., 0.5, 2.25, 5., .9, .1], [35., 0.5, 2.55, 5., .1, .1],                                  # leptonic b + FSR
])
truth_amb = rt.labels_from_gen(gen_amb, jets_amb)
assert truth_amb is not None
assert truth_amb["tops"] == [[0, 1, 2], [3, 4, 5]]
assert truth_amb["n_ambiguous_tops"] == 1
jets_amb = np.vstack([jets_amb, [35., 0., 1.25, 5., .1, .1]])
truth_amb = rt.labels_from_gen(gen_amb, jets_amb)
assert truth_amb["tops"] == [[0, 1, 2], [3, 4, 5]]
assert [6, 7, 10] in truth_amb["masked_tops"] and [7, 10] in truth_amb["masked_pairs"]
logits = torch.tensor([0., 0., 100.], requires_grad=True)
rt.balanced_loss(logits, [True, False, False], [True, True, False]).backward()
assert logits.grad[2] == 0 and logits.grad[1] > 0 and logits.grad[0] < 0

# A pruned early top, a W copy, a radiating b, and a CKM-suppressed top.
gen_copies = dict(
    pdgId=[6, 6, -6, 5, 5, 24, 24, 4, -3, -6, -3, -24, -2, 1],
    genPartIdxMother=[-1, 0, -1, 1, 3, 1, 5, 6, 6, -1, 9, 9, 11, 11],
    eta=[0.]*14,
    phi=[0., 0., 0., -2.5, -2.0, 0., 0., -1., 0., 0., 1., 0., 2., 3.],
    statusFlags=[(1 << 8) | (1 << 13)] * 14,
)
gen_copies["statusFlags"][0] = gen_copies["statusFlags"][2] = 1 << 8
gen_copies["statusFlags"][3] = gen_copies["statusFlags"][5] = 1 << 8
gen_copies["statusFlags"][4] |= 1 << 14
copy_jets = np.array([[45., 0., phi, 5., .1, .1] for phi in [-2., -1., 0., 1., 2., 3.]])
truth_copies = rt.labels_from_gen(gen_copies, copy_jets)
assert truth_copies["tops"] == [[0, 1, 2]]
assert truth_copies["pairs"] == [[1, 2], [4, 5]]
assert truth_copies["masked_tops"] == [[3, 4, 5]]
malformed = {field: list(values) for field, values in gen_copies.items()}
for field, value in dict(pdgId=-24, genPartIdxMother=9, eta=0., phi=2., statusFlags=1<<8).items():
    malformed[field].append(value)
partial = rt.labels_from_gen(malformed, copy_jets)
assert partial["tops"] == [[0, 1, 2]]
assert partial["unparsed_top_reasons"] == {"top_daughters": 1}
shower = {field: list(values) for field, values in gen_copies.items()}
for pdg, parent, phi, flags in ((5, 1, 0.6, 0), (-5, 1, 2.6, 0), (4, 7, -1.1, 1 << 8)):
    for field, value in dict(pdgId=pdg, genPartIdxMother=parent, eta=0., phi=phi, statusFlags=flags).items():
        shower[field].append(value)
with_copies = rt.labels_from_gen(shower, copy_jets)
assert with_copies["tops"] == [[0, 1, 2]]
assert with_copies["unparsed_top_reasons"] == {}


class PartialScores(torch.nn.Module):
    direct = True

    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(2))

    def forward(self, jets):
        return torch.tensor([[0, 1, 2], [3, 4, 5]]), self.logits, None, None


model = PartialScores()
row = dict(jets=copy_jets.tolist(), indices=list(range(6)), tops=partial["tops"],
           unparsed_top_reasons=partial["unparsed_top_reasons"])
rt.event_losses(model, row, auxiliary=0)[0].backward()
assert model.logits.grad[0] < 0 and model.logits.grad[1] == 0
localized = PartialScores()
rt.event_losses(localized, dict(row, unresolved_global=False, unresolved_jets=[9]), auxiliary=0)[0].backward()
assert localized.logits.grad[0] < 0 and localized.logits.grad[1] > 0
touching = PartialScores()
rt.event_losses(touching, dict(row, unresolved_global=False, unresolved_jets=[3]), auxiliary=0)[0].backward()
assert touching.logits.grad[0] < 0 and touching.logits.grad[1] == 0

# A terminal hard quark must not jump to a reparented same-flavor shower particle.
vertex = dict(
    pdgId=[6,5,24,2,-1,5,-5,2], genPartIdxMother=[-1,0,0,2,2,1,1,3],
    eta=[0.]*8, phi=[0.,0.,1.5,1.,2.,-2.,-2.8,-2.],
    statusFlags=[(1<<8)|(1<<13)]*5 + [0,0,0],
)
vertex_jets = np.array([[45.,0.,phi,5.,.1,.1] for phi in [0.,1.,2.,-2.]])
assert rt.labels_from_gen(vertex, vertex_jets)["tops"] == [[0,1,2]]
vertex["statusFlags"][0] &= ~(1<<13)
assert rt.labels_from_gen(vertex, vertex_jets)["tops"] == [[0,1,2]]
vertex["statusFlags"][1] &= ~(1<<13)
vertex["statusFlags"][5] = (1<<8)|(1<<13)
assert rt.labels_from_gen(vertex, vertex_jets)["tops"] == [[0,1,2]]  # post-FSR copy is far from the decay vertex

# Overlapping unresolved leaves mask a previously clean sibling's assignment.
branched = dict(
    pdgId=[6,5,24,2,-1,-6,-5,-24,-2,1,-2,-2],
    genPartIdxMother=[-1,0,0,2,2,-1,5,5,7,7,8,8],
    eta=[0.]*12, phi=[0.,0.,1.5,1.,2.,-1.,-2.,-1.,-1.,-2.8,.1,-1.5],
    statusFlags=[(1<<8)|(1<<13)]*12,
)
branched["statusFlags"][8] &= ~(1<<13)
branch_truth = rt.labels_from_gen(branched, vertex_jets)
assert branch_truth["tops"] == [] and [0,1,2] in branch_truth["masked_tops"]
assert 0 in branch_truth["unresolved_jets"] and not branch_truth["unresolved_global"]

# 2. Deterministic cross-set ties + MILP vs DP exactness + 18-jet speed check.
tied = [(0, 1, 2), (3, 4, 5), (0, 3, 4), (1, 2, 5)]
assert set(rt.decode(tied, [2.5, 2.5, 2.5, 2.5], 0.0)) == {(0, 1, 2), (3, 4, 5)}
assert set(rt.decode(list(reversed(tied)), [2.5, 2.5, 2.5, 2.5], 0.0)) == {(0, 1, 2), (3, 4, 5)}

triples_9 = list(itertools.combinations(range(9), 3))
scores_9 = rng.uniform(0.1, 5.0, size=len(triples_9))
dp_sol = rt._solve_dp(list(zip(scores_9, triples_9)), list(range(9)), None)
milp_sol = rt._solve_milp(list(zip(scores_9, triples_9)), None)
score_map_9 = dict(zip(triples_9, scores_9))
assert abs(sum(score_map_9[t] for t in dp_sol) - sum(score_map_9[t] for t in milp_sol)) < 1e-9

triples_18 = list(itertools.combinations(range(18), 3))
scores_18 = rng.uniform(0.5, 3.0, size=len(triples_18))
t0 = time.perf_counter()
sol_18 = rt.decode(triples_18, scores_18, tau=0.0, max_tags=3)
elapsed_18 = time.perf_counter() - t0
assert len(sol_18) <= 3 and len({j for t in sol_18 for j in t}) == 3 * len(sol_18)
assert elapsed_18 < 0.5, f"18-jet capped decode took {elapsed_18:.3f}s"
print(f"Dense 18-jet capped decode: {elapsed_18:.3f}s.")

# Near-tie found in the review. The best two tags beat the single tag by 1e-7.
big, small_a, small_b = (0,3,6), (0,1,2), (3,4,5)
near_tie = {big:2. - 1e-7, small_a:1., small_b:1.,
            (0,7,8):.001, (3,9,10):.001, (0,3,7):.001}
assert set(rt.decode(near_tie.keys(), near_tie.values(), 0., max_tags=2)) == {small_a, small_b}
assert set(rt.decode(near_tie.keys(), near_tie.values(), 0.)) == {small_a, small_b}
exact_tie = dict(near_tie)
exact_tie[big] = 2.
assert rt.decode(exact_tie.keys(), exact_tie.values(), 0., max_tags=2) == (big,)
cache_tie = {"background": [(near_tie, None, 1., 11)], "signal": []}
threshold = rt.calibrate_tau(cache_tie, 0.0, 2, max_tags=3)
assert len(rt.decode(near_tie.keys(), near_tie.values(), threshold, max_tags=3)) == 1
assert len(rt.decode(near_tie.keys(), near_tie.values(), math.nextafter(threshold, -math.inf), max_tags=3)) == 2
dominant = {(0,3,6):10., (0,1,2):1., (3,4,5):1.}
floor_cache = {"background": [(dominant, None, 1., 7)], "signal": []}
assert rt.calibrate_tau(floor_cache, 0.0, 2, max_tags=3) == -8.
legacy_cut = rt.calibrate_tau(floor_cache, 0.0, 2, max_tags=4)
assert math.isclose(legacy_cut, -8., abs_tol=1e-10)
assert len(rt.decode(dominant.keys(), dominant.values(), legacy_cut, max_tags=4)) == 1
loose = rt.calibrate_tau(floor_cache, 1.0, 2, max_tags=3)
assert len(rt.decode(dominant.keys(), dominant.values(), loose, max_tags=3)) == 2

for _ in range(25):
    triples = list(itertools.combinations(range(7), 3))
    weights = dict(zip(triples, rng.integers(-2, 50, size=len(triples)) / 16))
    for cap in [1, 2, None]:
        candidates = [()] + [(t,) for t in triples]
        if cap != 1:
            candidates += [(a,b) for a,b in itertools.combinations(triples, 2) if not set(a) & set(b)]
        expected = max(sum(weights[t] for t in group) for group in candidates)
        chosen = rt.decode(weights.keys(), weights.values(), 0., max_tags=cap)
        assert sum(weights[t] for t in chosen) == expected

# 3. Shifted-logit invariance under continuous calibration + fake-tag purity + weighted rate.
cal_cached_a = {
    "background": [({(0, 1, 2): 4.0, (3, 4, 5): 2.0}, None, 1.0, 6),
                   ({(0, 1, 2): 1.0, (3, 4, 5): 0.5}, None, 1.0, 6)],
    "signal": [
        ({(0, 1, 2): 5.0, (3, 4, 5): 3.0, (6, 7, 8): 2.5},
         rt.SignalTruth({(0, 1, 2), (3, 4, 5)}, {(6, 7, 8)}), 2.0, 9),
        ({(0, 1, 2): 5.0, (3, 4, 5): 1.0, (6, 7, 8): 0.5},
         rt.SignalTruth({(0, 1, 2), (3, 4, 5)}, set()), 1.0, 9),
    ],
}
cal_cached_b = {
    role: [({k: v + 0.75 for k, v in s.items()}, t, w, nj) for s, t, w, nj in rows]
    for role, rows in cal_cached_a.items()
}
tau_a = rt.calibrate_tau(cal_cached_a, target=0.0, required=2, max_tags=3)
tau_b = rt.calibrate_tau(cal_cached_b, target=0.0, required=2, max_tags=3)
assert abs((tau_b - tau_a) - 0.75) < 1e-6
_, sum_a = rt.decode_cached(cal_cached_a, tau_a, required=2, max_tags=3)
_, sum_b = rt.decode_cached(cal_cached_b, tau_b, required=2, max_tags=3)
assert sum_a["signal"]["rate"] == sum_b["signal"]["rate"] == 0.5
assert sum_a["signal"]["weighted_rate"] == 2.0 / 3.0
assert sum_a["signal_clean"]["rate"] == 0.0  # 3rd fake tag (6,7,8) exceeds tau_a (~2.0)
assert abs(sum_a["signal_purity"] - (3.0 / 4.0)) < 1e-9
assert sum_a["signal_tag_counts"] == {"confirmed": 3, "masked": 1, "unresolved": 0, "wrong": 0}
assert sum_a["signal_classified_purity"] == 1.0 and sum_a["signal_no_known_wrong"]["rate"] == 0.5
assert rt.rate([True, False], [1., -1.])["weighted_rate"] is None
signed = rt.rate([True, False], [2., -1.])
assert signed["weighted_rate"] == 2. and not signed["weighted_rate_in_unit_interval"]
assert signed["sumw2_pass"] == 4.
assert rt.calibrate_tau(cal_cached_a, target=0.5, required=1, max_tags=2) == 1.0
unreachable_background = {"background": cal_cached_a["background"][:1], "signal": []}
tight = rt.calibrate_tau(unreachable_background, 1.0, 2, max_tags=3)
unreachable_background["signal"] = [({(0, 1, 2): -1000.}, None, 1., 3)]
assert rt.calibrate_tau(unreachable_background, 1.0, 2, max_tags=3) == tight

# Independent productions can reuse the same run, lumi, event numbers.
event = events[2]
independent = next(
    dict(event, key=[f"independent-{idx}", *event["key"][1:]])
    for idx in itertools.count()
    if rt.partition([f"independent-{idx}", *event["key"][1:]]) == "validation"
)
independent["jets"] = [[pt+1, *jet] for pt, *jet in independent["jets"]]
signal, background = RUN / "identity-signal.jsonl", RUN / "identity-background.jsonl"
signal.write_text(json.dumps(event)+"\n")
background.write_text(json.dumps(independent)+"\n")
_, counts = rt.collect_split(FixedScores(), event["flavors"], {"signal": signal, "background": background},
                             "validation", 2)
assert counts["background"] == 1
train_input = RUN / "identity-train.jsonl"
train_input.write_text("".join(json.dumps(row)+"\n" for row in [*events[:6], independent]))
cli("train", train_input, RUN/"identity-check.pt", "--epochs", 1, "--direct")
duplicate = RUN / "duplicate.jsonl"
duplicate.write_text(json.dumps(event)+"\n"+json.dumps(event)+"\n")
try:
    rt.collect_split(FixedScores(), event["flavors"], {"signal": duplicate}, "validation", 2)
except ValueError as err:
    assert "Duplicate benchmark event" in str(err)
else:
    raise AssertionError("Duplicate events escaped validation")
for triples, scores, tau in [([(0,1,2)], [], 0.), ([(0,1,2)], [1.], float("nan"))]:
    try:
        rt.decode(triples, scores, tau)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid decoder arguments escaped validation")

bad_output = RUN / "incomplete.jsonl"
try:
    with rt.new_output(bad_output) as out:
        out.write("partial")
        raise ValueError("simulated serialization failure")
except ValueError:
    pass
assert not bad_output.exists()
print("All extended fairness, masking, MILP, and calibration checks passed.")
