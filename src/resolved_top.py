#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["torch>=2.4", "numpy>=1.26", "awkward>=2", "uproot>=5", "vector>=1.4", "typer>=0.12", "scipy>=1.11"]
# ///
"""Resolved AK4 top assignment pilot. All event indices in JSON refer to original jets."""
import hashlib
import json
import math
import os
import random
import tempfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Annotated, List

import awkward as ak
import numpy as np
import torch
import typer
import uproot
import vector
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
from scipy.stats import binomtest
from torch import nn
from torch.nn import functional as F

app = typer.Typer(add_completion=False)
vector.register_awkward()
SPLIT_VERSION = "sha256-v1-80-10-10"
JET_BINS = ("lt8", "8to9", "ge10")
SINGLE_LEPTON_FIELDS = (
    "Muon_pt", "Muon_eta", "Muon_phi", "Muon_tightId", "Muon_pfRelIso04_all",
    "Electron_pt", "Electron_eta", "Electron_phi", "Electron_deltaEtaSC", "Electron_cutBased",
)
CHANNEL_TAGS = {"single-lepton": 2, "os-dilepton": 1}
CHANNEL_CAPS = {"single-lepton": 3, "os-dilepton": 2}
PHYSICS_BRANCHES = ("Jet_btagDeepFlavB", "Jet_btagDeepFlavCvL", "Jet_btagDeepFlavCvB", "Jet_btagDeepFlavQG")
PHYSICS_ARCHITECTURES = ("candidate", "residual")
LOW_FAKE_RATE = 0.02


@contextmanager
def new_output(path, mode="w"):
    """Publish a complete file without replacing an existing destination."""
    if path.exists():
        raise FileExistsError(path)
    temporary = tempfile.NamedTemporaryFile(mode, dir=path.parent, prefix=f".{path.name}.", delete=False)
    try:
        with temporary as out:
            yield out
        os.link(temporary.name, path)
    finally:
        Path(temporary.name).unlink()


def mlp(n, hidden, out):
    return nn.Sequential(nn.Linear(n, hidden), nn.GELU(), nn.Linear(hidden, out))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=0.1, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                nn.GELU(), nn.Dropout(0.1), nn.Linear(4 * width, width))
        self.drop = nn.Dropout(0.1)

    def forward(self, h, bias):
        v = self.norm(h)
        h = h + self.drop(self.attn(v, v, v, attn_mask=bias, need_weights=False)[0])
        return h + self.drop(self.ff(h))


class Tagger(nn.Module):
    """Ragged events processed individually, so padded jets never enter attention."""
    def __init__(self, direct=False, width=128, depth=4, heads=4):
        super().__init__()
        self.direct = direct
        self.embed = mlp(5, width, width)
        self.bias = mlp(5, 32, heads)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        if not direct:
            self.w_pair = mlp(2 * width + 5, 128, 64)
            self.w_score = nn.Linear(64, 1)
        top_in = 3 * width + 5 if direct else width + 64
        self.top = nn.Sequential(nn.Linear(top_in + 3, 128), nn.GELU(),
                                 nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, jets):
        # Columns are pt, eta, phi, mass, b score, c score.
        pt, eta, phi, mass, btag, ctag = jets.T
        n = len(jets)
        ids = torch.arange(n, device=jets.device)
        j, k = torch.triu_indices(n, n, offset=1, device=jets.device)
        i, pair = torch.where((ids[:, None] != j) & (ids[:, None] != k))
        pairs = torch.stack((j, k), dim=1)
        triples = torch.stack((i, j[pair], k[pair]), dim=1)
        if n < 2:
            return triples, jets.new_empty(0), pairs, jets.new_empty(0)
        h = self.embed(torch.stack((pt.log(), eta, mass.clamp_min(0).log1p(), btag, ctag), -1))
        deta = eta[:, None] - eta
        dphi = phi[:, None] - phi
        angle = torch.atan2(dphi.sin(), dphi.cos())
        dr = torch.hypot(deta, angle)
        pz = pt * eta.sinh()
        four = torch.stack((torch.hypot(pt * eta.cosh(), mass), pt * phi.cos(),
                            pt * phi.sin(), pz), -1)
        dijet = four[:, None] + four
        mjj = invariant_mass(dijet)
        r = torch.stack((deta, angle.sin(), angle.cos(), dr, mjj.log1p()), -1)
        bias = self.bias(r).permute(2, 0, 1).contiguous()
        for block in self.blocks:
            h = block(h, bias)
        h = self.norm(h)
        if self.direct:
            sym = torch.stack((deta[j,k].abs(), angle[j,k].abs(), angle[j,k].cos(),
                               dr[j,k], mjj[j,k].log1p()), -1)
            w = torch.cat((h[j] + h[k], (h[j] - h[k]).abs(), sym), -1)
            w_logits = jets.new_empty(0)
        else:
            a = self.w_pair(torch.cat((h[j], h[k], r[j,k]), -1))
            b = self.w_pair(torch.cat((h[k], h[j], r[k,j]), -1))
            w = (a + b) / 2
            w_logits = self.w_score(w).flatten()
        wp4 = dijet[j, k][pair]
        top = wp4 + four[i]
        wpt = torch.hypot(wp4[:,1], wp4[:,2]).clamp_min(1e-6)
        dphi_bw = phi[i] - torch.atan2(wp4[:,2], wp4[:,1])
        dr_bw = torch.hypot(eta[i] - (wp4[:,3] / wpt).asinh(),
                            torch.atan2(dphi_bw.sin(), dphi_bw.cos()))
        kin = torch.stack((invariant_mass(top).log1p(), torch.hypot(top[:,1], top[:,2]).log1p(), dr_bw), -1)
        scores = self.top(torch.cat((h[i], w[pair], kin), -1)).flatten()
        return triples, scores, pairs, w_logits


class PhysicsTagger(nn.Module):
    """Correct a mass-and-flavor score using a symmetric, role-aware candidate head."""

    direct = True
    jet_branches = PHYSICS_BRANCHES

    def __init__(self, context, mass_prior_cap=None, attention_scope="full"):
        super().__init__()
        width, heads = 48, 4
        self.context = context
        self.mass_prior_cap = mass_prior_cap
        self.attention_scope = attention_scope
        self.jet_embedding = mlp(9, width, width)
        if context:
            self.attention_bias = mlp(3, 24, heads)
            self.attention = nn.ModuleList(Block(width, heads) for _ in range(2))
            self.context_norm = nn.LayerNorm(width)
        self.w_daughter = mlp(width + 3, width, width)
        self.residual = nn.Sequential(
            nn.Linear(3 * width + 10, 96), nn.GELU(),
            nn.Linear(96, 48), nn.GELU(), nn.Linear(48, 1),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, jets):
        n = len(jets)
        j, k = torch.triu_indices(n, n, offset=1, device=jets.device)
        pairs = torch.stack((j, k), dim=1)
        ids = torch.arange(n, device=jets.device)
        b, pair = torch.where((ids[:, None] != j) & (ids[:, None] != k))
        j, k = j[pair], k[pair]
        triples = torch.stack((b, j, k), dim=1)
        if not len(triples):
            return triples, jets.new_empty(0), pairs, jets.new_empty(0)

        pt, eta, phi, mass = jets[:, :4].T
        px, py, pz = pt * phi.cos(), pt * phi.sin(), pt * eta.sinh()
        p4 = torch.stack((torch.hypot(pt * eta.cosh(), mass), px, py, pz), dim=-1)
        dp = phi[:, None] - phi
        angle = torch.atan2(dp.sin(), dp.cos())
        dr = torch.hypot(eta[:, None] - eta, angle)
        pair_mass = invariant_mass(p4[:, None] + p4)
        h = self.jet_embedding(torch.cat((
            torch.stack(((pt / 50).log(), eta, (mass / 10).log1p()), dim=-1),
            jets[:, 4:],
        ), dim=-1))
        if self.context:
            bias = self.attention_bias(torch.stack((dr, angle.cos(), (pair_mass / 80).log1p()), dim=-1))
            bias = bias.permute(2, 0, 1).contiguous()
            if self.attention_scope == "diagonal":
                off_diagonal = ids[:, None] != ids[None, :]
                bias = bias.masked_fill(off_diagonal, -torch.inf)
            for block in self.attention:
                h = block(h, bias)
            h = self.context_norm(h)

        w = p4[j] + p4[k]
        top = p4[b] + w
        w_pt = torch.hypot(w[:, 1], w[:, 2])
        top_pt = torch.hypot(top[:, 1], top[:, 2])
        w_phi = torch.atan2(w[:, 2], w[:, 1])
        dphi_bw = phi[b] - w_phi
        dr_bw = torch.hypot(eta[b] - (w[:, 3] / w_pt.clamp_min(1e-3)).asinh(),
                            torch.atan2(dphi_bw.sin(), dphi_bw.cos()))
        w_residual = (pair_mass[j, k] - 80.4) / 15
        top_residual = (invariant_mass(top) - 172.5) / 25
        share = torch.minimum(pt[j], pt[k]) / (pt[j] + pt[k])
        pnet_b = jets[b, 4].clamp(0, 1)
        w_prior, top_prior = w_residual, top_residual
        if self.mass_prior_cap is not None:
            cap = self.mass_prior_cap
            w_prior, top_prior = w_prior.clamp(-cap, cap), top_prior.clamp(-cap, cap)
        prior = 4 * pnet_b - w_prior.square() - top_prior.square()
        kin = torch.stack((
            w_residual.clamp(-8, 8), top_residual.clamp(-8, 8),
            (top_pt / 100).log1p(), (w_pt / 80).log1p(), dr_bw.clamp_max(8), dr[j, k],
            (top_pt * dr_bw / 100).log1p(), (w_pt * dr[j, k] / 80).log1p(),
            share, share * dr[j, k].square(),
        ), dim=-1)

        def daughter(q):
            related = torch.stack(((pair_mass[b, q] / 80).log1p(), dr[b, q], pt[q] / (pt[q] + pt[b])), dim=-1)
            return self.w_daughter(torch.cat((h[q], related), dim=-1))

        first, second = daughter(j), daughter(k)
        features = torch.cat((h[b], first + second, (first - second).abs(), kin), dim=-1)
        scores = prior + self.residual(features).flatten()
        return triples, scores, pairs, jets.new_empty(0)


def make_model(architecture, direct, mass_prior_cap=None, attention_scope="full"):
    if mass_prior_cap is not None and (architecture not in PHYSICS_ARCHITECTURES
                                       or not math.isfinite(mass_prior_cap) or mass_prior_cap <= 0):
        raise ValueError("A finite positive mass prior cap requires a physics architecture")
    if attention_scope != "full" and (attention_scope != "diagonal" or architecture != "residual"):
        raise ValueError("Diagonal attention requires the residual architecture")
    if architecture == "legacy":
        return Tagger(direct=direct)
    if architecture in PHYSICS_ARCHITECTURES:
        return PhysicsTagger(context=architecture == "residual", mass_prior_cap=mass_prior_cap,
                             attention_scope=attention_scope)
    raise ValueError(f"Unknown tagger architecture {architecture!r}")


def model_from_checkpoint(saved):
    model = make_model(saved.get("architecture", "legacy"), saved["direct"], saved.get("mass_prior_cap"),
                       saved.get("attention_scope", "full"))
    model.load_state_dict(saved["state"])
    return model.eval()


def model_jets(model, event):
    jets = torch.as_tensor(event["jets"], dtype=torch.float32).reshape(-1, 6)
    branches = getattr(model, "jet_branches", ())
    if not branches:
        return jets
    if tuple(event.get("jet_extra_branches", ())) != branches:
        raise ValueError(f"Event {event['key']} requires jet inputs {branches}. Use prepare --physics-features.")
    extras = torch.as_tensor(event["jet_extras"], dtype=torch.float32)
    if not len(jets):
        extras = extras.reshape(0, len(branches))
    if extras.shape != (len(jets), len(branches)) or not torch.isfinite(extras).all():
        raise ValueError(f"Invalid extra jet columns in event {event['key']}")
    return torch.cat((jets, extras), dim=-1)


def invariant_mass(p4):
    return (p4[...,0].square() - p4[...,1:].square().sum(-1)).clamp_min(0).sqrt()


def _better_solution(val_a, chosen_a, val_b, chosen_b):
    if val_a != val_b:
        return val_a > val_b
    if len(chosen_a) != len(chosen_b):
        return len(chosen_a) < len(chosen_b)
    return tuple(sorted(chosen_a)) < tuple(sorted(chosen_b))


def _solve_dp(items, jets, max_tags):
    pos = {j: idx for idx, j in enumerate(jets)}
    by_jet = {}
    available = 0
    for gain, assignment in items:
        bits = sum(1 << pos[j] for j in assignment)
        available |= bits
        for j in assignment:
            by_jet.setdefault(1 << pos[j], []).append((bits, gain, assignment))

    @lru_cache(None)
    def solve(mask, rem):
        if not mask or rem == 0:
            return 0.0, ()
        first = mask & -mask
        value, chosen = solve(mask ^ first, rem)
        next_rem = rem - 1 if rem > 0 else -1
        for bits, gain, assignment in by_jet[first]:
            if mask & bits == bits:
                other, assignments = solve(mask ^ bits, next_rem)
                cand_val = other + gain
                cand_chosen = assignments + (assignment,)
                if _better_solution(cand_val, cand_chosen, value, chosen):
                    value, chosen = cand_val, cand_chosen
        return value, chosen

    return solve(available, -1 if max_tags is None else max_tags)[1]


def _solve_milp(items, max_tags):
    m = len(items)
    jets = sorted({j for _, a in items for j in a})
    jet_row = {j: r for r, j in enumerate(jets)}
    rows, cols, data = [], [], []
    for col, (_, assignment) in enumerate(items):
        for j in assignment:
            rows.append(jet_row[j])
            cols.append(col)
            data.append(1.0)
    n_rows = len(jets)
    ub = [1.0] * n_rows
    if max_tags is not None:
        rows.extend([n_rows] * m)
        cols.extend(range(m))
        data.extend([1.0] * m)
        ub.append(float(max_tags))
        n_rows += 1
    matrix = csc_matrix((data, (rows, cols)), shape=(n_rows, m))
    gains = np.asarray([gain for gain, _ in items], dtype=float)
    c = -gains / gains.max()
    res = milp(
        c=c,
        integrality=np.ones(m, dtype=int),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(matrix, -np.inf, np.asarray(ub, dtype=float)),
        options={"mip_rel_gap": 0.0},
    )
    if not res.success:
        raise RuntimeError(f"MILP decode failed: {res.message}")
    return tuple(items[i][1] for i in range(m) if res.x[i] > 0.5)


def unique_candidates(triples, scores):
    """Keep the highest-scoring role assignment for each unordered jet set."""
    best = {}
    for assignment, score in zip(triples, scores, strict=True):
        if not math.isfinite(score):
            raise ValueError("Candidate scores must be finite")
        b, j, k = assignment
        key = tuple(sorted((b, j, k)))
        canonical = (b, min(j, k), max(j, k))
        if (key not in best or score > best[key][0]
                or (score == best[key][0] and canonical < best[key][1])):
            best[key] = (float(score), canonical)
    return best.values()


def capped_packings(candidates, cap):
    """Find the best disjoint assignment and exact score sum at each feasible tag count."""
    candidates = sorted(candidates, key=lambda item: (-item[0], item[1]))
    packings = {0: (Fraction(0), ())}
    if not candidates:
        return packings
    jets = {jet for _, assignment in candidates for jet in assignment}
    cap = min(cap, len(jets) // 3)
    positions = {jet: i for i, jet in enumerate(sorted(jets))}
    ratios = [score.as_integer_ratio() for score, _ in candidates]
    scale = max(denominator for _, denominator in ratios)
    units = [numerator * (scale // denominator) for numerator, denominator in ratios]
    masks = [sum(1 << positions[j] for j in assignment) for _, assignment in candidates]
    prefix = [0]
    for value in units:
        prefix.append(prefix[-1] + value)

    for count in range(1, cap + 1):
        best_score = None
        best_indices = ()

        def search(start, remaining, used, score, selected):
            nonlocal best_score, best_indices
            for i in range(start, len(candidates) - remaining + 1):
                # Sorted weights bound every completion, even before enforcing disjointness.
                upper = score + prefix[i + remaining] - prefix[i]
                if best_score is not None and upper <= best_score:
                    break
                if masks[i] & used:
                    continue
                if remaining == 1:
                    best_score = score + units[i]
                    best_indices = (*selected, i)
                    break
                search(i + 1, remaining - 1, used | masks[i], score + units[i], (*selected, i))

        search(0, count, 0, 0, ())
        if best_score is None:
            break
        # Equal-score solutions keep the first traversal in score/index order.
        packings[count] = (Fraction(best_score, scale), tuple(candidates[i][1] for i in best_indices))
    return packings


def pick_capped_assignment(packings, tau):
    """Use the shared smaller-count tie break for exact capped packings."""
    penalty = Fraction(float(tau))
    best = max(packings, key=lambda count: (packings[count][0] - count * penalty, -count))
    return packings[best][1]


def decode(triples, scores, tau, max_tags=None):
    """Select disjoint tags. The one- to three-tag path compares exact score sums."""
    if not math.isfinite(tau):
        raise ValueError("Provide a finite tag penalty")
    if max_tags is not None and max_tags <= 0:
        return ()
    candidates = [(score, assignment) for score, assignment in unique_candidates(triples, scores) if score > tau]
    if not candidates:
        return ()
    all_jets = sorted({jet for _, assignment in candidates for jet in assignment})
    effective_cap = len(all_jets) // 3
    if max_tags is not None:
        effective_cap = min(max_tags, effective_cap)
    if effective_cap <= 3:
        return pick_capped_assignment(capped_packings(candidates, effective_cap), tau)
    items = sorted(((score - tau, a) for score, a in candidates), key=lambda x: x[1])
    if len(items) == 1:
        return (items[0][1],)
    if max_tags is not None:
        return _solve_dp(items, all_jets, max_tags) if len(all_jets) <= 10 else _solve_milp(items, max_tags)
    adj = {j: set() for j in all_jets}
    for _, a in items:
        for x in a:
            adj[x].update(a)
    seen, chosen = set(), []
    for root in all_jets:
        if root in seen:
            continue
        comp, stack = set(), [root]
        while stack:
            cur = stack.pop()
            if cur not in comp:
                comp.add(cur)
                stack.extend(adj[cur] - comp)
        seen.update(comp)
        comp_items = [it for it in items if it[1][0] in comp]
        comp_jets = sorted(comp)
        part = _solve_dp(comp_items, comp_jets, None) if len(comp_jets) <= 10 else _solve_milp(comp_items, None)
        chosen.extend(part)
    return tuple(sorted(chosen))


def labels_from_gen(gen, jets, *, confirmed_partons=None):
    """Per-top decay matching with ambiguity masking rather than whole-event veto."""
    pdg = np.asarray(gen["pdgId"])
    mother = np.asarray(gen["genPartIdxMother"])
    flags = np.asarray(gen["statusFlags"]) if "statusFlags" in gen else None
    children = [[] for _ in pdg]
    for child, parent in enumerate(mother):
        if 0 <= parent < len(pdg):
            children[parent].append(child)

    def hard_process(p):
        return flags is not None and bool(flags[p] & ((1 << 7) | (1 << 8)))

    def is_hard_top(p):
        if abs(pdg[p]) != 6 or (flags is not None and not hard_process(p)):
            return False
        copies = [c for c in children[p] if pdg[c] == pdg[p]]
        if flags is None:
            return not copies
        if any(map(hard_process, copies)):
            return False
        return bool(flags[p] & (1 << 13)) or any(abs(pdg[c]) in (1, 3, 5, 24) for c in children[p])

    def primary(candidates, expected):
        if flags is None or len(candidates) <= expected:
            return candidates
        hard = [p for p in candidates if hard_process(p)]
        return hard if len(hard) == expected else candidates

    def copy_children(p):
        if flags is not None and flags[p] & (1 << 13):
            return []
        copies = [c for c in children[p] if pdg[c] == pdg[p]]
        if hard_process(p):
            return [c for c in copies if hard_process(c)]
        return primary(copies, 1)

    def follow_copies(p):
        visited = {p}
        while True:
            copies = copy_children(p)
            if not copies:
                return p
            if len(copies) != 1 or copies[0] in visited:
                return None
            p = copies[0]
            visited.add(p)

    def quark_at_decay(p):
        """Use the designated pre-FSR copy when available, else the decay daughter."""
        initial = p
        visited = {p}
        while True:
            if flags is not None and flags[p] & (1 << 14):
                return p
            copies = copy_children(p)
            if not copies:
                return initial
            if len(copies) != 1 or copies[0] in visited:
                return None
            p = copies[0]
            visited.add(p)

    targets, had_decays = [], []
    unparsed = Counter()
    unresolved_targets = set()
    unresolved_global = False

    def quark_hypotheses(p):
        selected = quark_at_decay(p)
        if selected is not None:
            return {selected}
        pending, visited, possible = [p], set(), set()
        while pending:
            copy = pending.pop()
            if copy in visited:
                continue
            visited.add(copy)
            daughters = copy_children(copy)
            if daughters:
                pending.extend(daughters)
            else:
                possible.add(copy)
        return {p} | possible

    def record_failure(top, reason):
        nonlocal unresolved_global
        unparsed[reason] += 1
        downs = primary([c for c in children[top] if abs(pdg[c]) in (1, 3, 5)], 1)
        ws = primary([c for c in children[top] if abs(pdg[c]) == 24], 1)
        unresolved_global |= not downs or not ws
        for down in downs:
            unresolved_targets.update(quark_hypotheses(down))
        pending, visited = list(ws), set()
        while pending:
            w = pending.pop()
            if w in visited:
                unresolved_global = True
                continue
            visited.add(w)
            copies = copy_children(w)
            if copies:
                pending.extend(copies)
                continue
            quarks = primary([c for c in children[w] if 1 <= abs(pdg[c]) <= 5], 2)
            leptonic = any(abs(pdg[c]) in (11, 13, 15) for c in children[w])
            if len(quarks) < 2 and (quarks or not leptonic):
                unresolved_global = True
            for quark in quarks:
                unresolved_targets.update(quark_hypotheses(quark))

    tops_to_parse = [p for p in range(len(pdg)) if is_hard_top(p)]
    if not tops_to_parse and np.any(abs(pdg) == 6):
        return None
    for top in tops_to_parse:
        downs = primary([c for c in children[top] if abs(pdg[c]) in (1, 3, 5)], 1)
        ws = primary([c for c in children[top] if abs(pdg[c]) == 24], 1)
        if len(downs) != 1 or len(ws) != 1:
            record_failure(top, "top_daughters")
            continue
        w, down = follow_copies(ws[0]), quark_at_decay(downs[0])
        if w is None or down is None:
            record_failure(top, "top_or_w_copy_chain")
            continue
        quarks = primary([c for c in children[w] if 1 <= abs(pdg[c]) <= 5], 2)
        if len(quarks) == 2:
            q1, q2 = map(quark_at_decay, quarks)
            if q1 is None or q2 is None:
                record_failure(top, "w_daughter_copy_chain")
                continue
            targets.extend((down, q1, q2))
            had_decays.append((down, q1, q2, abs(pdg[down]) == 5))
        elif quarks or not any(11 <= abs(pdg[c]) <= 16 for c in children[w]):
            record_failure(top, "w_daughters")
        else:
            targets.append(down)
    targets = sorted(set(targets) | unresolved_targets)

    parton_hits = {p: [] for p in targets}
    jet_hit_counts = np.zeros(len(jets), dtype=int)
    if targets and len(jets):
        deta = np.asarray(gen["eta"])[targets, None] - jets[:, 1]
        dphi = np.asarray(gen["phi"])[targets, None] - jets[:, 2]
        dr = np.hypot(deta, np.arctan2(np.sin(dphi), np.cos(dphi)))
        valid = dr < 0.4
        jet_hit_counts = valid.sum(axis=0)
        for row, parton in enumerate(targets):
            parton_hits[parton] = np.flatnonzero(valid[row]).tolist()

    def clean_match(p):
        hits = parton_hits[p]
        return hits[0] if len(hits) == 1 and jet_hit_counts[hits[0]] == 1 else None

    def is_ambiguous(p):
        hits = parton_hits[p]
        return len(hits) > 1 or any(jet_hit_counts[j] > 1 for j in hits)

    tops, pairs = [], []
    masked_tops, masked_pairs = set(), set()
    n_ambiguous_tops = 0
    for b, q1, q2, is_b in had_decays:
        mb, m1, m2 = clean_match(b), clean_match(q1), clean_match(q2)
        w_amb = is_ambiguous(q1) or is_ambiguous(q2)
        top_amb = is_ambiguous(b) or w_amb
        if m1 is not None and m2 is not None and m1 != m2:
            pairs.append(sorted((m1, m2)))
        elif w_amb:
            for j1 in parton_hits[q1]:
                for j2 in parton_hits[q2]:
                    if j1 != j2:
                        masked_pairs.add(tuple(sorted((j1, j2))))
        if is_b and mb is not None and m1 is not None and m2 is not None and len({mb, m1, m2}) == 3:
            assignment = [mb, *sorted((m1, m2))]
            tops.append(assignment)
            if confirmed_partons is not None:
                w_partons = (q1, q2) if m1 < m2 else (q2, q1)
                confirmed_partons.append((assignment, (b, *w_partons)))
        elif top_amb or not is_b:
            if top_amb and all(parton_hits[p] for p in (b, q1, q2)):
                n_ambiguous_tops += 1
            for jb in parton_hits[b]:
                for j1 in parton_hits[q1]:
                    for j2 in parton_hits[q2]:
                        if len({jb, j1, j2}) == 3:
                            masked_tops.add((jb, *sorted((j1, j2))))
    clean_top_set = {tuple(t) for t in tops}
    clean_pair_set = {tuple(p) for p in pairs}
    return dict(
        tops=tops,
        pairs=pairs,
        masked_tops=[list(t) for t in sorted(masked_tops - clean_top_set)],
        masked_pairs=[list(p) for p in sorted(masked_pairs - clean_pair_set)],
        n_had_tops=len(had_decays),
        n_ambiguous_tops=n_ambiguous_tops,
        n_parsed_tops=len(tops_to_parse) - sum(unparsed.values()),
        unparsed_top_reasons=dict(unparsed),
        unresolved_jets=sorted({j for p in unresolved_targets for j in parton_hits[p]}),
        unresolved_global=unresolved_global,
    )


def select_leptons(events, channel, analysis_pt, include_flavor=False):
    """Select exactly one lepton or an opposite-sign pair."""
    muon_fields = {"eta": events.Muon_eta, "phi": events.Muon_phi}
    electron_fields = {"eta": events.Electron_eta, "phi": events.Electron_phi}
    if include_flavor:
        muon_fields["is_muon"] = ak.ones_like(events.Muon_pt, dtype=bool)
        electron_fields["is_muon"] = ak.zeros_like(events.Electron_pt, dtype=bool)
    if channel == "os-dilepton":
        muon_fields["charge"] = events.Muon_charge
        electron_fields["charge"] = events.Electron_charge
    muons = ak.zip(muon_fields)
    muons = muons[
        (events.Muon_pt > (10 if analysis_pt else 30)) & (abs(events.Muon_eta) < 2.4)
        & events.Muon_tightId & (events.Muon_pfRelIso04_all < 0.15)
    ]
    electrons = ak.zip(electron_fields)
    sc_eta = abs(events.Electron_eta + events.Electron_deltaEtaSC)
    electrons = electrons[
        (events.Electron_pt > (10 if analysis_pt else 35)) & (sc_eta < 2.5)
        & ((sc_eta < 1.4442) | (sc_eta > 1.566))
        & (events.Electron_cutBased >= 4)
    ]
    leptons = ak.concatenate([muons, electrons], axis=1)
    if channel == "os-dilepton":
        selected = (ak.num(leptons, axis=1) == 2) & (ak.sum(leptons.charge, axis=1) == 0)
    else:
        selected = ak.num(leptons, axis=1) == 1
    return selected, leptons[selected]


def selected_jet_mask(events, threshold, leptons=None):
    """Apply the shared AK4 selection to the unfiltered jet collection."""
    pt, eta, phi = events.Jet_pt, events.Jet_eta, events.Jet_phi
    keep = (pt > threshold) & (abs(eta) < 2.4) & np.isfinite(pt) & np.isfinite(phi)
    if leptons is None:
        return keep
    dphi = phi[:, :, None] - leptons.phi[:, None, :]
    deta = eta[:, :, None] - leptons.eta[:, None, :]
    dr = np.hypot(deta, np.arctan2(np.sin(dphi), np.cos(dphi)))
    return keep & ((events.Jet_jetId & 2) != 0) & ak.all(dr >= 0.4, axis=2)


@app.command()
def prepare(source: str, output: Path, sample: str = typer.Option(...),
            b_branch: str = typer.Option(...), c_branch: str = typer.Option(...),
            mc: bool = False,
            single_lepton: bool = typer.Option(False, help="Apply the single-lepton and tight jet-ID selection."),
            min_jets: int = typer.Option(None, min=0, help="Selected jet minimum (default: 4 with --single-lepton, otherwise 0)."),
            entry_stop: int = typer.Option(None, min=1, help="Limit input entries for a smoke test."),
            entry_start: Annotated[int, typer.Option(min=0, help="First input entry for a disjoint file slice.")] = 0,
            channel: Annotated[str, typer.Option(help="Search preselection: single-lepton or os-dilepton.")] = "",
            btag_threshold: Annotated[float | None, typer.Option(help="Verified b discriminator working point for the chosen branch and campaign.")] = None,
            jet_pt: Annotated[float | None, typer.Option(min=0, help="Jet pT cut in generic or legacy mode.")] = None,
            physics_features: Annotated[bool, typer.Option(help="Read DeepJet b, charm, and QG scores for physics taggers.")] = False):
    """Convert a NanoAOD Events tree to JSONL. MC adds generator labels."""
    if b_branch == c_branch:
        raise ValueError("Choose distinct b and c discriminator branches")
    if output.exists():
        raise FileExistsError(output)
    if entry_stop is not None and entry_start >= entry_stop:
        raise ValueError("The exclusive entry stop must be above the entry start")
    if channel and channel not in CHANNEL_TAGS:
        raise ValueError("Use --channel single-lepton or --channel os-dilepton")
    if single_lepton and channel:
        raise ValueError("Choose --channel or the legacy --single-lepton selection")
    if (single_lepton or channel) and min_jets is not None and min_jets < 4:
        raise ValueError("Channel preparation requires at least four selected jets")
    if channel and (btag_threshold is None or not math.isfinite(btag_threshold) or btag_threshold < 0):
        raise ValueError("--channel requires a nonnegative, finite --btag-threshold")
    if not channel and btag_threshold is not None:
        raise ValueError("--btag-threshold requires --channel")
    if channel and jet_pt is not None:
        raise ValueError("Search preselection uses the configured 20 GeV jet threshold")
    lepton_selection = channel or ("single-lepton" if single_lepton else "")
    jet_threshold = 20 if channel else (30 if jet_pt is None else jet_pt)
    kin = ["pt", "eta", "phi", "mass"]
    gen = ["pdgId", "genPartIdxMother", "eta", "phi"]
    fields = ["run", "luminosityBlock", "event", *["Jet_"+x for x in kin], b_branch, c_branch]
    if physics_features:
        fields.extend(branch for branch in PHYSICS_BRANCHES if branch not in fields)
    if lepton_selection:
        fields.extend(["Jet_jetId", *SINGLE_LEPTON_FIELDS])
    if channel == "os-dilepton":
        fields.extend(["Muon_charge", "Electron_charge"])
    jet_minimum = (4 if lepton_selection else 0) if min_jets is None else min_jets
    counts = dict(input=0, after_lepton=0, after_jets=0)
    if channel:
        counts["after_btags"] = 0
    with uproot.open(source) as root:
        tree = root["Events"]
        if mc:
            if "GenPart_statusFlags" in tree.keys():
                gen.append("statusFlags")
            fields += ["genWeight", *["GenPart_"+x for x in gen]]
        missing = set(fields) - set(tree.keys())
        if missing:
            raise ValueError(f"Missing branches {sorted(missing)}")
        with new_output(output) as out:
            for chunk in tree.iterate(fields, step_size=1000, entry_start=entry_start, entry_stop=entry_stop):
                counts["input"] += len(chunk)
                leptons = None
                if lepton_selection:
                    lepton_mask, leptons = select_leptons(chunk, lepton_selection, analysis_pt=bool(channel))
                    chunk = chunk[lepton_mask]
                counts["after_lepton"] += len(chunk)
                jets = ak.zip({**{k: chunk["Jet_"+k] for k in kin},
                               "b":chunk[b_branch], "c":chunk[c_branch],
                               **{branch: chunk[branch] for branch in PHYSICS_BRANCHES if physics_features},
                               "index":ak.local_index(chunk.Jet_pt)}, with_name="Momentum4D")
                jets = jets[selected_jet_mask(chunk, jet_threshold, leptons)]
                enough_jets = ak.num(jets, axis=1) >= jet_minimum
                jets, chunk = jets[enough_jets], chunk[enough_jets]
                counts["after_jets"] += len(chunk)
                if channel:
                    n_btags = ak.sum(np.isfinite(jets.b) & (jets.b > btag_threshold), axis=1)
                    enough_btags = n_btags >= 2
                    jets, chunk = jets[enough_btags], chunk[enough_btags]
                    n_btags = n_btags[enough_btags]
                    counts["after_btags"] += len(chunk)
                for row, js in enumerate(ak.to_list(jets)):
                    values = [
                        [float(j["pt"]), float(j["eta"]), float(j["phi"]),
                         max(0.0, j["mass"]) if math.isfinite(j["mass"]) else 0.0,
                         j["b"] if math.isfinite(j["b"]) and j["b"] >= 0 else -1.0,
                         j["c"] if math.isfinite(j["c"]) and j["c"] >= 0 else -1.0]
                        for j in js
                    ]
                    indices = [j["index"] for j in js]
                    event = dict(key=[sample, *[int(chunk[x][row]) for x in fields[:3]]],
                                 jets=values, indices=indices, flavors=[b_branch,c_branch])
                    if physics_features:
                        event["jet_extra_branches"] = PHYSICS_BRANCHES
                        event["jet_extras"] = [
                            [float(j[branch]) if math.isfinite(j[branch]) and 0 <= j[branch] <= 1 else -1.
                             for branch in PHYSICS_BRANCHES]
                            for j in js
                        ]
                    if channel:
                        event.update(channel=channel, n_btags=int(n_btags[row]), btag_threshold=btag_threshold)
                    if mc:
                        truth = labels_from_gen({k:ak.to_list(chunk["GenPart_"+k][row]) for k in gen},
                                                np.asarray(values).reshape(-1,6))
                        event["genWeight"] = float(chunk.genWeight[row])
                        if truth is None:
                            event["unlabeled_reason"] = "no_hard_last_copy_top"
                        else:
                            event["unparsed_top_reasons"] = truth["unparsed_top_reasons"]
                            if not truth["n_parsed_tops"] and truth["unparsed_top_reasons"]:
                                event["unlabeled_reason"] = "all_top_decays_unparsed"
                            else:
                                for field in ("tops", "pairs", "masked_tops", "masked_pairs"):
                                    event[field] = [[indices[i] for i in a] for a in truth[field]]
                                event["n_had_tops"] = truth["n_had_tops"]
                                event["n_ambiguous_tops"] = truth["n_ambiguous_tops"]
                                event["unresolved_jets"] = [indices[i] for i in truth["unresolved_jets"]]
                                event["unresolved_global"] = truth["unresolved_global"]
                    out.write(json.dumps(event, allow_nan=False)+"\n")
    print(json.dumps(counts))
    return counts


def partition(key):
    digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).digest()
    bucket = int.from_bytes(digest[:4], "big") % 10
    return "test" if bucket == 9 else "validation" if bucket == 8 else "train"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def balanced_loss(logits, targets, valid=None):
    mask = torch.as_tensor(targets, dtype=torch.bool, device=logits.device)
    if valid is not None:
        keep = torch.as_tensor(valid, dtype=torch.bool, device=logits.device)
        pos, neg = mask & keep, (~mask) & keep
    else:
        pos, neg = mask, ~mask
    terms = [F.softplus(-logits[pos]).mean()] if pos.any() else []
    if neg.any():
        terms.append(F.softplus(logits[neg]).mean())
    return sum(terms) if terms else logits.sum() * 0.0


def unresolved_assignment(assignment, unresolved_jets, unresolved_global):
    return unresolved_global or not unresolved_jets.isdisjoint(assignment)


def hard_candidate_loss(scores, triples, positive, valid):
    negatives = valid & ~positive
    fake_scores = scores[negatives]
    if not len(fake_scores):
        return scores.sum() * 0.0
    n_hard = min(len(fake_scores), max(3, math.ceil(LOW_FAKE_RATE * len(fake_scores))))
    tail = fake_scores.topk(n_hard).values
    loss = .5 * F.softplus(tail).mean()
    if positive.any():
        true_scores = scores[positive]
        # One-jet substitutions and wrong assignments of the same three jets.
        true_jets = triples[positive, None, :, None]
        fake_jets = triples[negatives][None, :, None, :]
        related = (true_jets == fake_jets).any(dim=-1).sum(dim=-1) >= 2
        related_max = fake_scores.expand(len(true_scores), -1).masked_fill(~related, -torch.inf).amax(dim=1)
        loss = loss + .25 * F.softplus(tail[0] - true_scores).mean()
        # Keep a separate gradient for wrong roles and nearby substitutions when present.
        if related.any():
            has_related = related.any(dim=1)
            loss = loss + .25 * F.softplus(related_max[has_related] - true_scores[has_related]).mean()
    return loss


def event_losses(model, ev, auxiliary, validation_scores=None, hard_loss_scale=1.):
    jets = model_jets(model, ev)
    triples, scores, pairs, w_scores = model(jets)
    indices = ev["indices"]
    truth = {(b, *sorted((j,k))) for b,j,k in ev["tops"]}
    masked = {(b, *sorted((j,k))) for b,j,k in ev.get("masked_tops", [])}
    cand_triples = [(indices[b], *sorted((indices[j], indices[k]))) for b,j,k in triples.tolist()]
    unresolved_global = ev.get("unresolved_global", bool(ev.get("unparsed_top_reasons")))
    unresolved_jets = set(ev.get("unresolved_jets", []))
    positive = torch.tensor([t in truth for t in cand_triples], dtype=torch.bool, device=scores.device)
    valid = torch.tensor(
        [t in truth or (t not in masked and not unresolved_assignment(t, unresolved_jets, unresolved_global))
         for t in cand_triples], dtype=torch.bool, device=scores.device)
    loss = balanced_loss(scores, positive, valid)
    if hard_loss_scale and isinstance(model, PhysicsTagger):
        loss = loss + hard_loss_scale * hard_candidate_loss(scores, triples, positive, valid)
    if validation_scores is not None:
        validation_scores.append((scores[positive].cpu().numpy(), scores[valid & ~positive].cpu().numpy()))
    pair_loss = scores.new_zeros(())
    if auxiliary and not model.direct:
        ws = {tuple(sorted(w)) for w in ev["pairs"]}
        masked_ws = {tuple(sorted(w)) for w in ev.get("masked_pairs", [])}
        cand_pairs = [tuple(sorted((indices[j], indices[k]))) for j,k in pairs.tolist()]
        pair_loss = balanced_loss(w_scores, [p in ws for p in cand_pairs],
                                  [p in ws or (p not in masked_ws and not unresolved_assignment(p, unresolved_jets, unresolved_global))
                                   for p in cand_pairs])
    return loss, pair_loss


def records(path):
    with path.open() as src:
        for line in src:
            if line.strip():
                yield json.loads(line)


def assignment_scores(model, event):
    jets = model_jets(model, event)
    triples, logits, _, _ = model(jets)
    if not torch.isfinite(logits).all():
        raise ValueError(f"Nonfinite model scores for {event['key']}")
    indices = event["indices"]
    assignments = [(indices[b], *sorted((indices[j], indices[k]))) for b, j, k in triples.tolist()]
    return dict(zip(assignments, logits.tolist()))


def decoded_validation_recovery(model, events, tau):
    """Track exact recovery on channel-labelled validation events at a fixed cut."""
    passed, totals = Counter(), Counter()
    for event in events:
        channel = event.get("channel")
        if channel not in CHANNEL_TAGS:
            continue
        required = CHANNEL_TAGS[channel]
        truth = {(b, *sorted((j, k))) for b, j, k in event["tops"]}
        if len(truth) < required:
            continue
        totals[channel] += 1
        scores = assignment_scores(model, event)
        chosen = decode(scores.keys(), scores.values(), tau, max_tags=CHANNEL_CAPS[channel])
        passed[channel] += len(truth.intersection(chosen)) >= required
    return {ch: dict(passed=passed[ch], total=totals[ch],
                     rate=passed[ch] / totals[ch] if totals[ch] else None) for ch in CHANNEL_TAGS}


def event_packings(model, event):
    scores = assignment_scores(model, event)
    return capped_packings(unique_candidates(scores.keys(), scores.values()), CHANNEL_CAPS[event["channel"]])


def event_confirmation(event):
    return {(b, *sorted((j, k))) for b, j, k in event.get("tops", ())}


def decoded_validation_working_points(model, background, signal, target):
    """Calibrate on feasible nominal background and select on file-disjoint four-top events."""
    result = {}
    for channel, required in CHANNEL_TAGS.items():
        selected = [row for row in background if row["channel"] == channel]
        crossovers = []
        for row in selected:
            if len(row["jets"]) < 3 * required:
                continue
            threshold = tag_transition(event_packings(model, row), required)
            if threshold is None:
                raise ValueError("A feasible background event has no complete disjoint packing")
            crossovers.append(threshold)
        tau = select_background_cut(crossovers, len(crossovers), target)
        if tau is None:
            raise ValueError(f"No feasible calibration events for {channel}")
        passed_background = sum(value > tau for value in crossovers)
        recovery = []
        for row in signal:
            if row["channel"] != channel:
                continue
            truth = event_confirmation(row)
            if len(truth) >= required:
                chosen = pick_capped_assignment(event_packings(model, row), tau)
                recovery.append(len(truth.intersection(chosen)) >= required)
        if not recovery:
            raise ValueError(f"No matchable checkpoint-selection signal for {channel}")
        result[channel] = dict(tau=tau, target=target, required=required, feasible_background=rate(
            [value > tau for value in crossovers]), inclusive_background=dict(
            passed=passed_background, total=len(selected), rate=passed_background / len(selected)),
            recovery=rate(recovery))
    return result


@app.command()
def train(events: Path, checkpoint: Path, epochs: int = typer.Option(5, min=1),
          direct: bool = False, aux: float = typer.Option(.1, min=0),
          seed: int = 42, batch: int = typer.Option(8, min=1),
          architecture: Annotated[str, typer.Option(help="legacy, candidate, or residual.")] = "legacy",
          decoded_validation_tau: Annotated[float | None, typer.Option(
              help="Log decoded validation recovery every epoch at this fixed penalty."
          )] = None,
          hard_loss_scale: Annotated[float, typer.Option(min=0, help="Scale the physics hard-negative objective.")] = 1.,
          mass_prior_cap: Annotated[float | None, typer.Option(help="Clip the standardized mass pulls in the prior.")] = None,
          decoded_calibration: Annotated[Path | None, typer.Option(help="File-disjoint nominal background JSONL.")] = None,
          decoded_signal: Annotated[Path | None, typer.Option(help="File-disjoint checkpoint-selection signal JSONL.")] = None,
          decoded_background_target: Annotated[float, typer.Option(min=0, max=1)] = .10,
          attention_scope: Annotated[str, typer.Option(help="Full attention or a diagonal residual control.")] = "full"):
    """Train a resolved tagger with optional decoded event-level checkpoint selection."""
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    if decoded_validation_tau is not None and not math.isfinite(decoded_validation_tau):
        raise ValueError("Decoded validation penalty must be finite")
    if not math.isfinite(hard_loss_scale) or hard_loss_scale < 0:
        raise ValueError("Hard-negative scale must be finite and nonnegative")
    if (decoded_calibration is None) != (decoded_signal is None):
        raise ValueError("Provide both decoded selection input files")
    if not 0 <= decoded_background_target <= 1:
        raise ValueError("The decoded background target must be in [0, 1]")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    if architecture not in ("legacy", *PHYSICS_ARCHITECTURES):
        raise ValueError(f"Unknown tagger architecture {architecture!r}")
    physics = architecture in PHYSICS_ARCHITECTURES
    direct = direct or physics
    effective_aux = 0.0 if direct else float(aux)
    input_sha = file_sha256(events)
    splits = {"train": [], "validation": [], "test": []}
    seen, samples = set(), set()
    flavors = None
    masked = 0
    for ev in records(events):
        key = tuple(ev["key"])
        if key in seen:
            raise ValueError(f"Duplicate event {key}")
        seen.add(key)
        samples.add(key[0])
        if flavors is None:
            flavors = ev["flavors"]
        if ev["flavors"] != flavors:
            raise ValueError("Mixed flavor definitions in input")
        if "tops" not in ev or len(ev["jets"]) < 3:
            masked += 1
            continue
        if ev.get("unresolved_global", bool(ev.get("unparsed_top_reasons"))) and not ev["tops"]:
            masked += 1
            continue
        if physics and tuple(ev.get("jet_extra_branches", ())) != PHYSICS_BRANCHES:
            raise ValueError("Physics architectures require events made with prepare --physics-features")
        splits[partition(key)].append(ev)
    print("Eligible events", {k: len(v) for k,v in splits.items()}, "excluded", masked)
    if not splits["train"] or not splits["validation"]:
        raise ValueError("Need labeled events with >=3 jets in both train and validation splits")
    decoded_groups = []
    decoded_digests = {}
    for role, path in (("calibration", decoded_calibration), ("signal", decoded_signal)):
        if path is None:
            continue
        decoded_groups.append(list(records(path)))
        decoded_digests[role] = file_sha256(path)
        for row in decoded_groups[-1]:
            key = tuple(row["key"])
            if key in seen:
                raise ValueError(f"Overlapping decoded checkpoint-selection event {key}")
            seen.add(key)
            if row.get("channel") not in CHANNEL_TAGS or row["flavors"] != flavors:
                raise ValueError("Decoded checkpoint selection needs channel labels and matching flavor inputs")
    model = make_model(architecture, direct, mass_prior_cap, attention_scope)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
    best = (math.inf, math.inf)
    best_checkpoint = None
    for epoch in range(epochs):
        model.train()
        rng.shuffle(splits["train"])
        for start in range(0,len(splits["train"]),batch):
            group = splits["train"][start:start+batch]
            opt.zero_grad()
            for ev in group:
                top_loss, pair_loss = event_losses(model, ev, effective_aux, hard_loss_scale=hard_loss_scale)
                ((top_loss + effective_aux * pair_loss) / len(group)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        model.eval()
        validation_scores = [] if physics else None
        with torch.no_grad():
            losses = [event_losses(model, ev, effective_aux, validation_scores, hard_loss_scale)
                      for ev in splits["validation"]]
            val_top, val_pair = map(float, torch.stack([torch.stack(loss) for loss in losses]).mean(0))
            val_total = val_top + effective_aux * val_pair
            decoded = (decoded_validation_recovery(model, splits["validation"], decoded_validation_tau)
                       if decoded_validation_tau is not None else None)
            decoded_points = (decoded_validation_working_points(model, *decoded_groups, decoded_background_target)
                              if decoded_groups else None)
        operating_point = None
        if validation_scores is not None:
            positive, negative = (np.concatenate(items) for items in zip(*validation_scores, strict=True))
            if not len(positive) or not len(negative):
                raise ValueError("Physics training needs both confirmed tops and valid fake candidates in validation")
            if not np.isfinite(positive).all() or not np.isfinite(negative).all():
                raise ValueError("Validation produced nonfinite scores")
            tau = select_background_cut(negative.tolist(), len(negative), LOW_FAKE_RATE)
            operating_point = dict(
                tau=tau, signal_efficiency=float(np.mean(positive > tau)),
                fake_rate=float(np.mean(negative > tau)),
                positives=len(positive), negatives=len(negative),
            )
        rank = (-operating_point["signal_efficiency"], val_top) if operating_point else (0., val_top)
        if decoded_points is not None:
            mean_recovery = sum(point["recovery"]["rate"] for point in decoded_points.values()) / len(decoded_points)
            rank = (-mean_recovery, val_top)
            print(f"Epoch {epoch+1}, decoded_checkpoint_selection {decoded_points}", flush=True)
        print(f"Epoch {epoch+1}, val_top {val_top:.5f}, val_pair {val_pair:.5f}, val_total {val_total:.5f}",
              "" if operating_point is None else f"val_at_2pct {operating_point}", flush=True)
        if decoded is not None:
            print(f"Epoch {epoch+1}, decoded_validation_tau {decoded_validation_tau} {decoded}", flush=True)
        if rank < best:
            best_checkpoint = dict(
                state={name: value.detach().clone() for name, value in model.state_dict().items()},
                direct=direct, aux=effective_aux, seed=seed, architecture=architecture,
                epoch=epoch+1, val=val_top, val_total=val_total, flavors=flavors,
                samples=sorted(samples), train_input_sha256=input_sha,
                split_version=SPLIT_VERSION, split_counts={k: len(v) for k, v in splits.items()},
                param_count=sum(p.numel() for p in model.parameters()),
                validation_operating_point=operating_point,
                hard_loss_scale=hard_loss_scale, mass_prior_cap=mass_prior_cap,
                attention_scope=attention_scope,
                checkpoint_selection="decoded_recovery" if decoded_points is not None else (
                    "candidate_efficiency" if operating_point else "validation_loss"),
            )
            if decoded_points is not None:
                best_checkpoint.update(decoded_working_points=decoded_points, decoded_input_sha256=decoded_digests,
                                       decoded_mean_recovery=mean_recovery)
            if decoded is not None:
                best_checkpoint.update(decoded_validation_tau=decoded_validation_tau, decoded_validation=decoded)
            best = rank
    if best_checkpoint is None or not math.isfinite(best[1]):
        raise ValueError("No finite validation loss")
    with new_output(checkpoint, "wb") as out:
        torch.save(best_checkpoint, out)


@app.command()
def predict(events: Path, checkpoint: Path, output: Path,
            tau: Annotated[float | None, typer.Option(help="Manual logit penalty.")] = None,
            test_only: bool = False,
            max_tags: Annotated[int | None, typer.Option(min=0, help="0 means uncapped.")] = None,
            benchmark_report: Annotated[Path | None, typer.Option(help="Reuse a benchmark's checkpoint, penalty, and tag cap.")] = None,
            all_assignments: bool = False):
    """Write scored trijets, decoded tags, or both, retaining original jet indices."""
    report_channel = None
    if benchmark_report is not None:
        if tau is not None or max_tags is not None:
            raise ValueError("--benchmark-report supplies both --tau and --max-tags")
        report = json.loads(benchmark_report.read_text())
        checkpoint_hash = file_sha256(checkpoint)
        matches = [record for record in report["models"]
                   if record["provenance"].get("checkpoint_sha256") == checkpoint_hash]
        if len(matches) != 1:
            raise ValueError("Benchmark report must contain one working point for this checkpoint digest")
        tau, max_tags = matches[0]["tau"], report["max_tags"]
        report_channel = report["channel"]
    if tau is None and (not all_assignments or max_tags is not None):
        raise ValueError("Give a penalty or benchmark report to decode tags, or use --all-assignments")
    if tau is not None and not math.isfinite(tau):
        raise ValueError("Provide a finite penalty")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = model_from_checkpoint(saved)
    with new_output(output) as out, torch.inference_mode():
        for ev in records(events):
            if test_only and partition(ev["key"]) != "test":
                continue
            if saved["flavors"] != ev["flavors"]:
                raise ValueError("Checkpoint and input flavor branches differ")
            if report_channel is not None and ev.get("channel", report_channel) != report_channel:
                raise ValueError(f"Prepared event {ev['key']} does not match the benchmark channel")
            jets = np.asarray(ev["jets"], dtype=np.float32).reshape(-1,6)
            scores = assignment_scores(model, ev)
            chosen = decode(scores.keys(), scores.values(), tau, max_tags=max_tags or None) if tau is not None else ()
            p4 = vector.array(dict(zip(("pt","eta","phi","mass"),jets[:,:4].astype(float).T)))
            local = {original: pos for pos, original in enumerate(ev["indices"])}
            tags = []
            for b,j,k in sorted(chosen, key=lambda t: -scores[t]):
                w = p4[local[j]] + p4[local[k]]
                top = w + p4[local[b]]
                tags.append(dict(indices=[b,j,k],
                                 score=scores[b,j,k], m_jj=float(w.mass), m_bjj=float(top.mass),
                                 pt=float(top.pt), eta=float(top.eta), phi=float(top.phi)))
            prediction = dict(key=ev["key"], tau=tau, max_tags=max_tags or None, tags=tags)
            if all_assignments:
                prediction["assignments"] = [dict(indices=a, score=s) for a, s in sorted(scores.items())]
            out.write(json.dumps(prediction, allow_nan=False)+"\n")


def jet_bin(count):
    return JET_BINS[0 if count < 8 else 1 if count < 10 else 2]


@dataclass(frozen=True)
class SignalTruth:
    confirmed: set
    masked: set
    unresolved_global: bool = False
    unresolved_jets: frozenset = frozenset()


def collect_split(model, flavors, paths, split, required, known_samples=None, channel=None):
    """Run one forward pass per event in split and cache scores, truth, weights, and Njet."""
    counts = {"signal": 0, "background": 0, "signal_unlabeled": 0,
              "signal_below_required": 0, "signal_matchable": 0,
              "signal_two_matchable": 0, "signal_ambiguous_events": 0, "signal_unparsed_events": 0}
    truth_counts = {name: dict(total=0, unlabeled=0, ambiguous=0, below_required=0, unparsed=0)
                    for name in JET_BINS}
    unparsed_reasons, unlabeled_reasons = Counter(), Counter()
    cached = {"signal": [], "background": []}
    samples = {"signal": set(), "background": set()}
    seen = set()
    with torch.inference_mode():
        for role, path in paths.items():
            for event in records(path):
                key = tuple(event["key"])
                if key in seen:
                    raise ValueError(f"Duplicate benchmark event {key}")
                seen.add(key)
                if known_samples is not None and key[0] not in known_samples:
                    raise ValueError(f"Unknown benchmark sample {key[0]!r}. Use the training sample ID "
                                     "or --allow-unseen-samples for independent datasets.")
                if channel is not None and event.get("channel", channel) != channel:
                    raise ValueError(f"Prepared event {key} does not match the benchmark channel")
                if partition(key) != split:
                    continue
                samples[role].add(key[0])
                counts[role] += 1
                if event["flavors"] != flavors:
                    raise ValueError(f"Flavor branches differ for {key}")
                weight = float(event.get("genWeight", 1.0))
                if not math.isfinite(weight):
                    raise ValueError(f"Nonfinite genWeight for {key}")
                njets = len(event["jets"])
                scores = assignment_scores(model, event)
                truth = None
                if role == "signal":
                    bin_counts = truth_counts[jet_bin(njets)]
                    bin_counts["total"] += 1
                    failures = event.get("unparsed_top_reasons", {})
                    if failures:
                        counts["signal_unparsed_events"] += 1
                        bin_counts["unparsed"] += 1
                        unparsed_reasons.update(failures)
                    if "tops" not in event:
                        counts["signal_unlabeled"] += 1
                        bin_counts["unlabeled"] += 1
                        unlabeled_reasons[event.get("unlabeled_reason", "unspecified")] += 1
                    else:
                        if event.get("n_ambiguous_tops", 0) > 0:
                            counts["signal_ambiguous_events"] += 1
                            bin_counts["ambiguous"] += 1
                        truth = SignalTruth(
                            confirmed={(b, *sorted((j, k))) for b, j, k in event["tops"]},
                            masked={(b, *sorted((j, k))) for b, j, k in event.get("masked_tops", [])},
                            unresolved_global=event.get("unresolved_global", bool(failures)),
                            unresolved_jets=frozenset(event.get("unresolved_jets", [])),
                        )
                        if len(truth.confirmed) < required:
                            counts["signal_below_required"] += 1
                            bin_counts["below_required"] += 1
                        else:
                            counts["signal_matchable"] += 1
                            counts["signal_two_matchable"] += int(len(truth.confirmed) >= 2)
                cached[role].append((scores, truth, weight, njets))
    counts["samples"] = {role: sorted(vals) for role, vals in samples.items()}
    counts["signal_truth_by_njets"] = truth_counts
    counts["signal_unparsed_top_reasons"] = dict(unparsed_reasons)
    counts["signal_unlabeled_reasons"] = dict(unlabeled_reasons)
    return cached, counts


def rate(outcomes, weights=None):
    passed = sum(outcomes)
    out = {"passed": passed, "total": len(outcomes),
           "rate": passed / len(outcomes) if outcomes else None}
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        w_sum = float(w.sum())
        passing = w[np.asarray(outcomes, dtype=bool)]
        w_pass = float(passing.sum())
        w_sq = float((w ** 2).sum())
        usable = abs(w_sum) > 1e-12 * np.abs(w).sum()
        weighted = w_pass / w_sum if usable else None
        out.update(sumw=w_sum, sumw_pass=w_pass, sumw2=w_sq, sumw2_pass=float((passing ** 2).sum()),
                   weighted_rate=weighted, weighted_rate_in_unit_interval=None if weighted is None else 0 <= weighted <= 1,
                   n_eff=(w_sum ** 2) / w_sq if w_sq > 0 else 0.0)
    return out


def decode_cached(cached, tau, required, max_tags=None):
    outcomes = {k: [] for k in ("signal", "signal_clean", "signal_two", "signal_no_known_wrong",
                                "signal_inclusive_pass", "signal_inclusive_correct", "background")}
    weights = {k: [] for k in outcomes}
    njets = {k: [] for k in outcomes}
    tag_counts = Counter(confirmed=0, masked=0, unresolved=0, wrong=0)
    for scores, _, w, nj in cached["background"]:
        chosen = decode(scores.keys(), scores.values(), tau, max_tags=max_tags)
        outcomes["background"].append(len(chosen) >= required)
        weights["background"].append(w)
        njets["background"].append(nj)
    for scores, truth, w, nj in cached["signal"]:
        chosen = decode(scores.keys(), scores.values(), tau, max_tags=max_tags)
        outcomes["signal_inclusive_pass"].append(len(chosen) >= required)
        weights["signal_inclusive_pass"].append(w)
        njets["signal_inclusive_pass"].append(nj)
        correct = len(truth.confirmed.intersection(chosen)) if truth is not None else 0
        outcomes["signal_inclusive_correct"].append(truth is not None and correct >= required)
        weights["signal_inclusive_correct"].append(w)
        njets["signal_inclusive_correct"].append(nj)
        if truth is None:
            continue
        if len(truth.confirmed) >= required:
            other = set(chosen) - truth.confirmed
            masked = len(truth.masked.intersection(other))
            unresolved = sum(unresolved_assignment(tag, truth.unresolved_jets, truth.unresolved_global)
                             for tag in other - truth.masked)
            wrong = len(other) - masked - unresolved
            tag_counts.update(confirmed=correct, masked=masked, unresolved=unresolved, wrong=wrong)
            for key, val in (("signal", correct >= required),
                             ("signal_clean", correct >= required and len(chosen) == correct),
                             ("signal_no_known_wrong", correct >= required and wrong == 0)):
                outcomes[key].append(val)
                weights[key].append(w)
                njets[key].append(nj)
        if len(truth.confirmed) >= 2:
            outcomes["signal_two"].append(correct >= 2)
            weights["signal_two"].append(w)
            njets["signal_two"].append(nj)
    summary = {k: rate(outcomes[k], weights[k]) for k in outcomes}
    n_match = len(outcomes["signal"])
    total_tags = sum(tag_counts.values())
    classified = tag_counts["confirmed"] + tag_counts["wrong"]
    summary["signal_tag_counts"] = dict(tag_counts)
    summary["signal_purity"] = tag_counts["confirmed"] / total_tags if total_tags else None
    summary["signal_classified_purity"] = tag_counts["confirmed"] / classified if classified else None
    summary["signal_mean_tags"] = total_tags / n_match if n_match else None
    summary["by_njets"] = {
        name: {
            metric: rate(
                [v for v, nj in zip(outcomes[metric], njets[metric]) if jet_bin(nj) == name],
                [w for w, nj in zip(weights[metric], njets[metric]) if jet_bin(nj) == name],
            )
            for metric in outcomes
        }
        for name in JET_BINS
    }
    return outcomes, summary


def evaluate_split(model, flavors, paths, split, thresholds, required, max_tags=None):
    """Compatibility wrapper returning per-threshold outcome lists and split counts."""
    cached, counts = collect_split(model, flavors, paths, split, required)
    outcomes = {t: decode_cached(cached, t, required, max_tags=max_tags)[0] for t in thresholds}
    return outcomes, counts


def select_background_cut(crossovers, n_events, target):
    """Return the loosest score cut permitted by a strict score > cut rule."""
    if not 0 <= target <= 1 or n_events < len(crossovers):
        raise ValueError("Invalid background target or calibration denominator")
    if not crossovers:
        return None
    allowed = math.floor(target * n_events)
    # Use the same floating comparison as the reported fraction.
    if allowed < n_events and (allowed + 1) / n_events <= target:
        allowed += 1
    elif allowed and allowed / n_events > target:
        allowed -= 1
    if allowed < len(crossovers):
        return sorted(crossovers, reverse=True)[allowed]
    return math.nextafter(min(crossovers), -math.inf)


def tag_transition(packings, required):
    """Find the first floating cut at which a smaller tag count wins."""
    if required not in packings:
        return None
    crossing = max(
        min((total - packings[fail][0]) / (count - fail) for fail in range(required))
        for count, (total, _) in packings.items() if count >= required
    )
    threshold = float(crossing)
    return math.nextafter(threshold, math.inf) if threshold < crossing else threshold


def calibrate_tau(cached, target, required, max_tags=None):
    """Calibrate from background tag-count crossover points for the standard channel caps."""
    background = cached["background"]
    bounds = [min(scores.values()) for scores, _, _, _ in background if scores]
    lo = min(bounds) - 1e-3 if bounds else 0.0
    if not bounds or (max_tags is not None and max_tags < required):
        return lo

    if required == 1:
        # A single candidate above tau is sufficient. Equal logits pass or fail together.
        return select_background_cut([max(scores.values()) for scores, _, _, _ in background if scores],
                                     len(background), target)
    if max_tags is not None and max_tags <= 3:
        crossovers = []
        for scores, _, _, _ in background:
            packings = capped_packings(unique_candidates(scores.keys(), scores.values()), max_tags)
            if (threshold := tag_transition(packings, required)) is not None:
                crossovers.append(threshold)
        cut = select_background_cut(crossovers, len(background), target)
        return lo if cut is None else cut
    hi = max(max(scores.values()) for scores, _, _, _ in background if scores)
    # For any feasible size-r packing, S_r >= r*minimum and S_f <= f*maximum for f<r.
    minimum = min(bounds)
    lo = math.nextafter(minimum - (required - 1) * (hi - minimum), -math.inf)

    def bg_rate(t):
        passed = sum(
            len(decode(scores.keys(), scores.values(), t, max_tags=max_tags)) >= required
            for scores, _, _, _ in background
        )
        return passed / len(background)

    if bg_rate(lo) <= target:
        return lo
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if not lo < mid < hi:
            break
        if bg_rate(mid) <= target:
            hi = mid
        else:
            lo = mid
    return hi


@app.command()
def benchmark(signal: Path, background: Path, output: Path,
              checkpoint: List[Path] = typer.Option(...),
              channel: str = typer.Option(..., help="single-lepton or os-dilepton"),
              tau: List[float] = typer.Option(default_factory=list, help="Optional diagnostic logit grid."),
              target: float = typer.Option(..., min=0, max=1),
              calibrate: bool = typer.Option(True, help="Calibrate tau continuously on validation background."),
              max_tags: int = typer.Option(-1, min=-1, help="Max tags per event (-1 = channel default, 0 = uncapped)."),
              allow_mixed_provenance: bool = typer.Option(False, help="Allow missing or different training provenance."),
              allow_unseen_samples: bool = typer.Option(False, help="Allow genuinely independent dataset IDs.")):
    """Optimize each checkpoint on validation MC and evaluate the frozen penalty on test MC."""
    required_tags = CHANNEL_TAGS
    if channel not in required_tags or not all(map(math.isfinite, [target, *tau])):
        raise ValueError("Check channel name and provide finite target and penalties")
    if not calibrate and not tau:
        raise ValueError("Provide --tau values when --no-calibrate is set")
    if output.exists():
        raise FileExistsError(output)
    cap = CHANNEL_CAPS[channel] if max_tags < 0 else (None if max_tags == 0 else max_tags)
    if cap is not None and cap < required_tags[channel]:
        raise ValueError("Tag cap cannot be below the channel's required tag count")
    paths = {"signal": signal, "background": background}
    thresholds = sorted(set(tau))
    report = dict(channel=channel, required_tags=required_tags[channel], max_tags=cap,
                  target=target, calibrated=calibrate, signal=str(signal.resolve()),
                  background=str(background.resolve()), models=[],
                  calibration_weighting="unit event counts",
                  reported_weighting="signed genWeight, without cross-section normalization",
                  baseline_checkpoint=str(checkpoint[0].resolve()),
                  allow_unseen_samples=allow_unseen_samples,
                  allow_mixed_provenance=allow_mixed_provenance)
    reference, ref_prov = None, None
    for path in checkpoint:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        prov = (saved.get("train_input_sha256"), tuple(saved.get("samples", [])),
                saved.get("split_version"), tuple(saved["flavors"]))
        if prov[2] not in (None, SPLIT_VERSION):
            raise ValueError(f"Unsupported partition version for {path}: {prov[2]}")
        if (not prov[0] or not prov[1] or not prov[2]) and not allow_mixed_provenance:
            raise ValueError(f"Checkpoint lacks training provenance: {path}. Retrain or use --allow-mixed-provenance.")
        if ref_prov is None:
            ref_prov = prov
        elif prov != ref_prov and not allow_mixed_provenance:
            raise ValueError(f"Checkpoint provenance mismatch for {path}")
        model = model_from_checkpoint(saved)
        known_samples = None if allow_unseen_samples or not prov[1] else set(prov[1])
        val_cached, val_counts = collect_split(model, saved["flavors"], paths, "validation",
                                               required_tags[channel], known_samples, channel)
        if not val_counts["signal_matchable"] or not val_counts["background"]:
            raise ValueError("Validation needs eligible signal and background events")
        scan = [{"tau": t, **decode_cached(val_cached, t, required_tags[channel], max_tags=cap)[1]}
                for t in thresholds]
        if calibrate:
            chosen = calibrate_tau(val_cached, target, required_tags[channel], max_tags=cap)
        else:
            feasible = [row for row in scan if row["background"]["rate"] <= target]
            if not feasible:
                raise ValueError(f"No tested penalty meets target for {path}. Extend the tau grid.")
            best = max(feasible, key=lambda row: (row["signal"]["rate"], -row["background"]["rate"], row["tau"]))
            chosen = best["tau"]
        _, val_at_chosen = decode_cached(val_cached, chosen, required_tags[channel], max_tags=cap)
        if val_at_chosen["background"]["rate"] > target:
            raise RuntimeError(f"Chosen penalty for {path} exceeds the validation background cap")
        test_cached, test_counts = collect_split(model, saved["flavors"], paths, "test",
                                                required_tags[channel], known_samples, channel)
        if not test_counts["signal_matchable"] or not test_counts["background"]:
            raise ValueError("Test split needs eligible signal and background events")
        results, test_summary = decode_cached(test_cached, chosen, required_tags[channel], max_tags=cap)
        entry = dict(
            checkpoint=str(path.resolve()),
            provenance=dict(
                checkpoint_sha256=file_sha256(path),
                train_input_sha256=saved.get("train_input_sha256"),
                samples=saved.get("samples"),
                split_version=saved.get("split_version"),
                split_counts=saved.get("split_counts"),
                param_count=saved.get("param_count"),
            ),
            validation_counts=val_counts, scan=scan, tau=chosen,
            validation_at_tau=val_at_chosen, test_counts=test_counts, test=test_summary,
        )
        if reference is None:
            reference = results, test_summary["background"]["rate"]
        else:
            reference_outcomes, reference_background = reference
            entry["paired_to_first"] = {}
            entry["test_background_rate_delta_to_first"] = test_summary["background"]["rate"] - reference_background
            for metric, values in results.items():
                pairs = list(zip(reference_outcomes[metric], values, strict=True))
                gains = sum(new and not old for old, new in pairs)
                losses = sum(old and not new for old, new in pairs)
                pval = float(binomtest(gains, gains + losses, 0.5).pvalue) if (gains + losses) else (1.0 if pairs else None)
                entry["paired_to_first"][metric] = dict(gains=gains, losses=losses, total=len(pairs),
                    delta=(gains-losses)/len(pairs) if pairs else None, mcnemar_p=pval)
        report["models"].append(entry)
    with new_output(output) as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    app()
