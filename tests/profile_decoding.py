"""Profile dense synthetic exact packings with overlapping high-score jets."""
from itertools import combinations
from time import perf_counter

import numpy as np

import resolved_top as rt


if __name__ == "__main__":
    rng = np.random.default_rng(20221203)
    for n_jets in (15, 18, 20):
        tags = list(combinations(range(n_jets), 3))
        for case in ("continuous", "shared high-score jets"):
            elapsed = []
            for _ in range(20):
                scores = rng.normal(size=len(tags))
                if case.startswith("shared"):
                    scores += np.array([8 * (0 in tag) + 4 * (1 in tag) for tag in tags])
                candidates = rt.unique_candidates(tags, scores)
                start = perf_counter()
                packings = rt.capped_packings(candidates, 3)
                elapsed.append(1000 * (perf_counter() - start))
                assert len(packings) == 4
            median, p95 = np.quantile(elapsed, [.5, .95])
            print(f"{n_jets:2d} jets, {case:22s}  median {median:7.3f} ms  "
                  f"p95 {p95:7.3f} ms  max {max(elapsed):7.3f} ms")
