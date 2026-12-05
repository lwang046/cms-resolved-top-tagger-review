"""Regression checks for decoded checkpoint selection and frozen-study guards."""
from unittest.mock import patch

import torch

import compare
import frozen_holdout
import publish_holdout
import resolved_top as rt


def check_mass_prior():
    jets = torch.tensor([[80., .1, 0., 10., .8, .2, .3, .1, .2, .1],
                         [550., 1.5, 1., 10., .1, .2, .3, .1, .2, .1],
                         [310., -1.5, 2., 10., .1, .2, .3, .1, .2, .1]])
    original = rt.make_model("candidate", True)
    saved = dict(architecture="candidate", direct=True, state=original.state_dict(), mass_prior_cap=4.)
    bounded = rt.model_from_checkpoint(saved)
    with torch.inference_mode():
        assert original(jets)[1].min() < -100
        assert bounded(jets)[1].min() >= -32
        saved.pop("mass_prior_cap")
        assert torch.equal(original(jets)[1], rt.model_from_checkpoint(saved)(jets)[1])


def check_decoded_selection():
    jets = [[60., 0., i, 10., .7, .2] for i in range(6)]
    assigned = [(0, 1, 2), (3, 4, 5)]
    background, signal = [], []
    for channel in rt.CHANNEL_TAGS:
        for count, score in ((6, 3.), (6, 1.), (4, 10.)):
            background.append(dict(channel=channel, jets=jets[:count], score=score))
        signal.append(dict(channel=channel, jets=jets, tops=assigned, score=4.))

    def scores(model, row):
        return {tag: row["score"] for tag in assigned if max(tag) < len(row["jets"])}

    with patch.object(rt, "assignment_scores", side_effect=scores):
        points = rt.decoded_validation_working_points(None, background, signal, .5)
    sl, os = (points[ch] for ch in rt.CHANNEL_TAGS)
    assert sl["tau"] == 1. and sl["feasible_background"]["rate"] == .5
    assert sl["inclusive_background"]["rate"] == 1/3
    assert os["tau"] == 3. and os["feasible_background"]["rate"] == 1/3
    assert sl["recovery"]["rate"] == os["recovery"]["rate"] == 1.


def check_study_guards():
    source = dict(source="root://first.example//store/mc/example.root", start=0, stop=10)
    other = dict(source, source="root://other.example//store/mc/example.root", start=10, stop=20,
                 process="ttbar_sl", fold="calibration")
    config = dict(sources=[other], nominal_background={"single-lepton": "ttbar_sl"})
    frozen_holdout.verify_file_windows(config, [source])
    for change in (dict(start=9), dict(process="fourtop")):
        try:
            frozen_holdout.verify_file_windows(dict(config, sources=[dict(other, **change)]), [source])
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted an invalid frozen manifest")

    model = rt.make_model("candidate", True)
    saved = dict(state=model.state_dict(), architecture="candidate", direct=True,
                 train_input_sha256="expected", split_version=rt.SPLIT_VERSION, flavors=["b", "c"])
    manifest = dict(features=saved["flavors"], provenance=dict(training_input_sha256="expected"),
                    models=dict(candidate=dict(persistent_checkpoint="synthetic.pt", sha256="test")))
    with patch.object(rt, "file_sha256", return_value="test"), patch.object(torch, "load") as load:
        load.return_value = saved
        assert "candidate" in compare.load_models(manifest)
        for change in (dict(architecture="residual"), dict(train_input_sha256="wrong")):
            load.return_value = dict(saved, **change)
            try:
                compare.load_models(manifest)
            except ValueError:
                pass
            else:
                raise AssertionError("Accepted wrong checkpoint provenance")



def check_multi_file_publication():
    channel, process = "single-lepton", "ttbar_sl"
    sources = [dict(source=f"/store/mc/synthetic-{fold}-{i}.root", process=process,
                    fold=fold, start=0, stop=10) for fold in ("calibration", "test") for i in (0, 1)]
    cells = {"4to5/2": {"selected": 1}, "6to7/2": {"selected": 1}}
    rows = [dict(source=source, processed=10, cutflow={channel: {"after_btags": 2}},
                 regions={channel: cells}) for source in sources]
    manifest = dict(sources=sources, nominal_background={channel: process}, target=.5, calibration_denominator="feasible")
    names = ("mass_flavor", *rt.PHYSICS_ARCHITECTURES)
    cut = dict(passed=1, total=2, rate=.5, total_inclusive=4, rate_inclusive=.25)
    cuts = {channel: {"2": {name: cut for name in names}}}
    events = [(cell, 1., 0, {name: (1 if cell == "4to5/2" else 2, 0) for name in names})
              for cell in cells for _ in range(2)]
    regions = frozen_holdout.region_report(events, required=2, signal=False)
    data = dict(manifest=manifest, calibration=cuts, census=rows, results={channel: {"2": {process: regions}}})
    publish_holdout.verify(data, manifest, cuts)


if __name__ == "__main__":
    check_mass_prior()
    check_decoded_selection()
    check_study_guards()
    check_multi_file_publication()
    print("Bounded prior, feasible calibration, provenance, and multi-file publication passed.")
