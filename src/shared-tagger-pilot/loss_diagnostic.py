"""Measure the effect of bounding the mass prior on the holdout loss tail."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

import torch

import resolved_top as rt


def main(work):
    report = json.loads((work / "pilot-results.json").read_text())
    torch.set_num_threads(1)
    path = work / "test_signal.jsonl"
    if rt.file_sha256(path) != report["prepared_sha256"]["test_signal"]:
        raise ValueError("The loss diagnostic must use the pilot test events")
    events = [row for row in rt.records(path) if row.get("tops")]
    output = {}
    with torch.inference_mode():
        for seed, run in report["runs"].items():
            output[seed] = {}
            for name in ("half_bounded", "half_quadratic"):
                checkpoint = work / f"{name}-{seed}.pt"
                if rt.file_sha256(checkpoint) != run["models"][name]["checkpoint_sha256"]:
                    raise ValueError("Checkpoint digest differs from the evaluated checkpoint")
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model = rt.model_from_checkpoint(saved)
                losses = [(float(rt.event_losses(model, row, 0., hard_loss_scale=.5)[0]), len(row["jets"]))
                          for row in events]
                if not all(math.isfinite(loss) for loss, _ in losses):
                    raise ValueError("Nonfinite objective in the loss diagnostic")
                total = math.fsum(loss for loss, _ in losses)
                ordered = sorted(losses, key=lambda item: item[0], reverse=True)
                top = ordered[:max(1, math.ceil(.01 * len(losses)))]
                output[seed][name] = dict(events=len(losses), mean_loss=total/len(losses), max_loss=ordered[0][0],
                                          tail_events=len(top), tail_share=math.fsum(loss for loss, _ in top)/total,
                                          tail_by_njets=dict(Counter(rt.jet_bin(n) for _, n in top)))
    with rt.new_output(work / "loss-diagnostic.json") as dst:
        json.dump(output, dst, indent=2, allow_nan=False)
        dst.write("\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
