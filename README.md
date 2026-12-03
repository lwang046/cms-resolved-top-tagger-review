# CMS resolved hadronic top tagger review

This repository contains a source snapshot for reviewing a Run 3 NanoAOD resolved-top tagger for the single-lepton and opposite-sign dilepton four-top channels. The task is to assign one b jet and two W-daughter jets to each hadronic top. The tagger scores every selected trijet in all three b roles. An exact decoder chooses disjoint trijets for the standard channel tag caps.

Start with [the reviewer brief](REVIEW.md). It identifies the code paths and validation questions for a browser-based review.

## Code map

| File | What to review |
| --- | --- |
| [resolved_top.py](src/resolved_top.py) | Event selection, truth matching and masks, candidate-only and event-context architectures, training loss, disjoint decoding, and threshold calibration |
| [frozen_holdout.py](src/physics-holdout/frozen_holdout.py) | File-disjoint evaluation, frozen thresholds, reconstruction denominators, and paired event-level comparisons |
| [publish_holdout.py](src/physics-holdout/publish_holdout.py) | Reconciliation of aggregate denominators with the census and paired outcome counts |
| [census.py](src/regional-nanoaod/census.py) | Score-independent NanoAOD counts by channel, jet count and b-tag count |
| [compare.py](src/regional-nanoaod/compare.py) | Mass baseline, exact tag-count transition and checkpoint verification |
| [train_physics_pilot.py](src/next-stage-nanoaod/train_physics_pilot.py) | Pilot training, split protection and checkpoint metadata |
| [dpf_candidate_benchmark.py](src/next-stage-nanoaod/dpf_candidate_benchmark.py) | Candidate-level top-pair benchmark and transverse-momentum reweighting |
| [audit_physics_overtraining.py](src/next-stage-nanoaod/audit_physics_overtraining.py) | Replay of the frozen checkpoints on the original train, validation and internal test partitions |

The candidate-only model applies a learned candidate correction to a mass-plus-flavor score. The residual transformer uses the same score structure with an event-wide jet encoder. Their inputs are reconstructed AK4 jet kinematics and NanoAOD flavor discriminants. Generator truth supplies the training labels and evaluation metrics.

## Reproduce the software checks

Use Python 3.11–3.13. Run from the repository root.

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python src/check_tagger.py
    PYTHONPATH="src:src/regional-nanoaod:src/next-stage-nanoaod:src/physics-holdout" \
      .venv/bin/python tests/check_holdout.py

The first check makes an invented NanoAOD-like ROOT file and exercises preparation, training, prediction and benchmarking. Outputs are written under the ignored .work directory. The second check exercises tie handling, tag transitions, sparse denominators, signed-weight cancellation and paired counting using synthetic inputs. These checks establish software behavior.

The actual MC workflows require a study manifest with dataset identities, independent file windows and checkpoint paths. This public snapshot contains source code and synthetic tests. An authorized collaborator can supply the separate aggregate report and file-window manifest for reviewing the real-MC results.

For a new frozen holdout, run [event_features.py](src/next-stage-nanoaod/event_features.py) with the option --tuning-receipt and a path for the exported receipt. Each prepared four-top input must identify its original NanoAOD file with a source URI or CMS logical file name. Copy the receipt into the holdout manifest as mass_flavor_tuning. The holdout checks that its coefficient matches and that the tuning and evaluation files are disjoint. Feature records carry mass_flavor_fold and used_for_mass_flavor_tuning so downstream validation can select the independent events explicitly.

The train command accepts --decoded-validation-tau to report exact validation recovery at a fixed decoder penalty alongside the epoch selection metric. It uses validation events with a channel label and enough confirmed tops. The diagnostic records its denominators and does not change the checkpoint selection rule.

Run the optional dense synthetic timing check from the repository root.

    PYTHONPATH=src .venv/bin/python tests/profile_decoding.py
