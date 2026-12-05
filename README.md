# CMS resolved hadronic top tagger review

This repository contains a source snapshot for reviewing a Run 3 NanoAOD resolved-top tagger for the single-lepton and opposite-sign dilepton four-top channels. The task is to assign one b jet and two W-daughter jets to each hadronic top. The tagger scores every selected trijet in all three b roles. An exact decoder chooses disjoint trijets for the standard channel tag caps.

Start with [the reviewer brief](REVIEW.md). It identifies the code paths and validation questions for a browser-based review.

The 2022EE workflow selects one trained tagger for both channels and all jet multiplicities. The frozen simulation model scores three jets at a time, uses the full hard-negative training weight, and caps the mass pulls in the fixed prior. Channel-specific score cuts select disjoint assignments from those same scores.

## Code map

| File | What to review |
| --- | --- |
| [resolved_top.py](src/resolved_top.py) | Event selection, truth matching and masks, candidate-only and event-context architectures, training loss, disjoint decoding, and threshold calibration |
| [run_pilot.py](src/shared-tagger-pilot/run_pilot.py) | Common preselection across processes, bounded mass-prior and hard-negative comparisons, and decoded checkpoint selection |
| [train_context.py](src/tagger-final-stage/train_context.py) | Comparison of the candidate-only tagger and two transformers with matched architectures and different access to other jets |
| [final_holdout.py](src/tagger-final-stage/final_holdout.py) | Final checkpoint verification, separate background calibration, and independent tests of recovery, rankings, and background pass rates by jet count |
| [publish_final.py](src/tagger-final-stage/publish_final.py) | Aggregate verification and creation of the one-checkpoint scoring bundle |
| [frozen_holdout.py](src/physics-holdout/frozen_holdout.py) | File-disjoint evaluation, frozen thresholds, reconstruction denominators, and paired event-level comparisons |
| [publish_holdout.py](src/physics-holdout/publish_holdout.py) | Reconciliation of aggregate denominators with the census and paired outcome counts |
| [census.py](src/regional-nanoaod/census.py) | Score-independent NanoAOD counts by channel, jet count and b-tag count |
| [compare.py](src/regional-nanoaod/compare.py) | Mass baseline, exact tag-count transition and checkpoint verification |
| [train_physics_pilot.py](src/next-stage-nanoaod/train_physics_pilot.py) | Pilot training, split protection and checkpoint metadata |
| [dpf_candidate_benchmark.py](src/next-stage-nanoaod/dpf_candidate_benchmark.py) | Candidate-level top-pair benchmark and transverse-momentum reweighting |
| [audit_physics_overtraining.py](src/next-stage-nanoaod/audit_physics_overtraining.py) | Replay of the frozen checkpoints on the original train, validation and internal test partitions |

The candidate-only model applies a learned candidate correction to a mass-plus-flavor score. The residual transformer uses the same score structure with an event-wide jet encoder. Their inputs are reconstructed AK4 jet kinematics and NanoAOD flavor discriminants. Generator truth supplies the training labels and evaluation metrics.

## Reproduce the software checks

Use a supported Python version with PyTorch available. Run from the repository root.

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python src/check_tagger.py
    export PYTHONPATH="src:src/regional-nanoaod:src/next-stage-nanoaod:src/physics-holdout:src/tagger-final-stage"
    .venv/bin/python tests/check_holdout.py
    .venv/bin/python tests/check_pilot.py
    .venv/bin/python tests/check_context.py

The first check makes an invented NanoAOD-like ROOT file and exercises preparation, training, prediction and benchmarking. Outputs are written under the ignored `.work` directory. The other checks cover exact decoding, feasible background denominators, checkpoint provenance, multi-file reports, signed-weight cancellation, and the attention controls using synthetic inputs.

The actual MC workflows require a study manifest with dataset identities, independent file windows and checkpoint paths. This public snapshot contains source code and synthetic tests. An authorized collaborator can supply the separate aggregate report and file-window manifest for reviewing the real-MC results.

For a new frozen holdout, run [event_features.py](src/next-stage-nanoaod/event_features.py) with the option --tuning-receipt and a path for the exported receipt. Each prepared four-top input must identify its original NanoAOD file with a source URI or CMS logical file name. Copy the receipt into the holdout manifest as mass_flavor_tuning. The holdout checks that its coefficient matches and that the tuning and evaluation files are disjoint. Feature records carry mass_flavor_fold and used_for_mass_flavor_tuning so downstream validation can select the independent events explicitly.

The train command accepts `--decoded-calibration` and `--decoded-signal` to select the best epoch by decoded recovery. The first input contains nominal background and the second contains independent four-top signal. The score cut is set on background events with enough jets to form the requested number of disjoint tags. `--decoded-validation-tau` also gives a fixed-cut diagnostic. `--mass-prior-cap` and `--hard-loss-scale` control the physics-model prior and loss.

## Run the 2022EE workflow with authorized inputs

Use the `PYTHONPATH` from the software checks. Supply the development manifest to `run_pilot.py`, with separate files for training, checkpoint selection, and testing. The final protocol specifies the independent calibration and test file windows, the tuning receipt, and the model selection rule. `train_context.py` saves the model choice before `final_holdout.py` opens those files.

    .venv/bin/python src/shared-tagger-pilot/run_pilot.py .work/development /path/to/development-manifest.json
    .venv/bin/python src/tagger-final-stage/train_context.py .work/final .work/development
    .venv/bin/python src/tagger-final-stage/final_holdout.py .work/final .work/development
    .venv/bin/python src/tagger-final-stage/publish_final.py .work/final outputs

Create the two work directories first and place the final protocol at `.work/final/protocol.json`. `publish_final.py` verifies the checkpoint and score cuts and runs inference on a synthetic event in each channel before writing the bundle. Actual file manifests, event data, checkpoints and aggregate results remain separate from this public code repository.

Run the optional dense synthetic timing check from the repository root.

    PYTHONPATH=src .venv/bin/python tests/profile_decoding.py
