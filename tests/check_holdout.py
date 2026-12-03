"""Verify the frozen benchmark rules with synthetic candidates and outcomes."""
from itertools import combinations

import numpy as np

import frozen_holdout as holdout
import resolved_top as rt


def check_packings():
    rng = np.random.default_rng(2022)
    for n_jets in (7, 9, 10, 12):
        tags = list(combinations(range(n_jets), 3))
        for _ in range(15):
            scores = rng.integers(-16, 32, len(tags)) / 10.
            packings = rt.capped_packings(rt.unique_candidates(tags, scores), 3)
            for required in (1, 2):
                crossing = holdout.tag_transition(packings, required)
                for tau in (crossing, np.nextafter(crossing, -np.inf), 2., .4, -.2):
                    actual = rt.decode(tags, scores, tau, max_tags=3)
                    assert rt.pick_capped_assignment(packings, tau) == actual
                    assert (len(actual) >= required) == (tau < crossing)
    assert holdout.choose_tau([1., 2., 3., 3.], 10, .1)["passed"] == 0
    assert holdout.choose_tau([1.], 20, .1)["passed"] == 1


def check_reporting():
    rows = [
        ("ge10/2", 1., 2, {"mass_flavor": (2, 1), "candidate": (2, 2), "residual": (2, 0)}),
        ("8to9/3", -1., 1, {"mass_flavor": (1, 0), "candidate": (1, 1), "residual": (0, 0)}),
    ]
    signal = holdout.region_report(rows, required=2, signal=True)
    candidate = signal["all"]["candidate"]
    assert candidate["confirmed"]["total"] == 1
    assert candidate["confirmed"]["passed"] == 1
    assert candidate["inclusive_confirmed"]["weighted_rate"] is None
    assert candidate["paired_to_mass_flavor"]["confirmed"]["gains"] == 1
    assert signal["8to9/3"]["candidate"]["confirmed"]["wilson95"] is None
    background = holdout.region_report(rows, required=2, signal=False)
    assert background["ge10"]["candidate"]["pass"]["total"] == 1
    assert background["all"]["candidate"]["paired_to_mass_flavor"]["pass"]["delta"] == 0.


if __name__ == "__main__":
    check_packings()
    check_reporting()
    print("Passed synthetic frozen holdout checks")
