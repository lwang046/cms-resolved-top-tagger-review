"""Verify matched architectures, threshold guards, and final report arithmetic."""
import torch

import final_holdout as final
import resolved_top as rt
from train_context import promote


def check_context():
    torch.manual_seed(2828)
    full = rt.make_model("residual", True, 4., "full").eval()
    diagonal = rt.make_model("residual", True, 4., "diagonal").eval()
    diagonal.load_state_dict(full.state_dict())
    assert sum(p.numel() for p in full.parameters()) == sum(p.numel() for p in diagonal.parameters())
    original = torch.tensor([[80., .1, 0., 10., .8, .2, .3, .1, .2, .1],
                             [65., .3, 1., 10., .1, .2, .3, .1, .2, .1],
                             [60., -.3, 2., 10., .1, .2, .3, .1, .2, .1],
                             [25., 1.4, -2., 7., .2, .2, .3, .1, .2, .1]])
    changed = original.clone()
    changed[3, 0] = 250.
    permutation = torch.tensor([2, 0, 3, 1])
    with torch.inference_mode():
        for model in (full, diagonal):
            # The training initialization uses a zero output head. A nonzero head exposes attention behavior.
            model.residual[-1].weight.fill_(.05)
            roles, a, _, _ = model(original)
            _, b, _, _ = model(changed)
            mapping = {tuple(t): val for t, val in zip(roles.tolist(), a.tolist(), strict=True)}
            pr, ps, _, _ = model(original[permutation])
            for (r, j, k), value in zip(permutation[pr].tolist(), ps.tolist(), strict=True):
                assert abs(value - mapping[(r, *sorted((j, k)))]) < 1e-5
            same_jets = torch.all(roles < 3, dim=1)
            if model is diagonal:
                assert torch.allclose(a[same_jets], b[same_jets], atol=1e-6)
            else:
                assert not torch.allclose(a[same_jets], b[same_jets], atol=1e-6)


def check_decision_and_report():
    def validate(score):
        return dict(metadata=dict(decoded_mean_recovery=score, decoded_working_points={
            channel: dict(recovery=dict(rate=score)) for channel in rt.CHANNEL_TAGS}))
    group = dict(candidate=validate(.4), diagonal=validate(.41), context=validate(.43))
    assert promote({"42": group, "314": group}, .01, .03)["variant"] == "context"
    assert promote({"42": group, "314": dict(group, context=validate(.40))}, .01, .03)["variant"] == "candidate"

    def one(tags, confirmed):
        return dict(tags=tags, confirmed=confirmed, masked=0, unresolved=0, wrong=tags-confirmed,
                    leading_exact=confirmed > 0, leading_jet_set=confirmed > 0)

    rows = [("8to9/2", 1., 2, dict(selected=one(2, 2), mass_flavor=one(1, 1))),
            ("6to7/2", -1., 2, dict(selected=one(0, 0), mass_flavor=one(2, 2)))]
    result = final.summarize(rows, "single-lepton", "fourtop", ("selected", "mass_flavor"))
    assert result["models"]["selected"]["confirmed_recovery"]["weighted_rate"] is None
    delta = result["selected_paired_to"]["mass_flavor"]["confirmed_recovery"]
    assert delta["gains"] == delta["losses"] == 1 and delta["signed_weight_se"] is None
    empty = final.summarize([], "os-dilepton", "ttbar_os", ("selected", "mass_flavor"))
    assert empty["models"]["selected"]["tag_pass"]["rate"] is None


if __name__ == "__main__":
    check_context()
    check_decision_and_report()
    print("Context locality, permutation invariance, promotion rule and final reporting passed.")
