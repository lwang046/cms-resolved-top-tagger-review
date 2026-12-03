"""Verify the frozen benchmark rules with synthetic candidates and outcomes."""
from itertools import combinations

import numpy as np

import frozen_holdout as holdout
import resolved_top as rt
from compare import calibration_threshold
from event_features import TUNING_SPLIT_VERSION, verify_tuning_independence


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
    values = [float(score) for score in range(100)]
    events = [({(0, 1, 2): score}, None, 1., 3) for score in values]
    profiles = [(None,) * 4 + (rt.capped_packings([(score, (0, 1, 2))], 2),) for score in values]
    cut = holdout.choose_tau(values, 100, .29)
    assert cut["passed"] == 29
    assert cut["tau"] == rt.calibrate_tau({"background": events}, .29, 1, max_tags=2)
    assert cut["tau"] == calibration_threshold(profiles, 1, .29)


def check_provenance():
    receipt = dict(coefficient=4., split_version=TUNING_SPLIT_VERSION,
                   sources=[dict(source="/store/mc/example-tune.root")])
    config = dict(mass_flavor_tuning=receipt, mass_flavor_coefficient=4.,
                  sources=[dict(source="root://other.example//store/mc/example-test.root")])
    verify_tuning_independence(config)
    for changes, expected in (
        (dict(sources=[dict(source="root://another.example//store/mc/example-tune.root")]), "share"),
        (dict(sources=[dict(source="/scratch/alias.root", lfn="/store/mc/example-tune.root")]), "share"),
        (dict(mass_flavor_tuning=None), "requires"),
        (dict(mass_flavor_coefficient=2.), "differs"),
    ):
        try:
            verify_tuning_independence(dict(config, **changes))
        except ValueError as error:
            assert expected in str(error)
        else:
            raise AssertionError("Bad tuning provenance was accepted")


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
    check_provenance()
    check_reporting()
    print("Passed synthetic frozen holdout checks")
