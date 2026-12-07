# coding=utf-8
"""
Step6 §6: evaluation specs (which (unit, attribute) pairs are given), shared by every system.

Eligible utterances: GT attrs ok AND prompt attrs ok (same set for all modes and systems).
Per utterance, gen_given is a list (one entry per generation unit = partition group of the target text) of {D,B,P,L} 0/1:
  free   : prompt none, gen none
  full   : prompt all, gen all -- except B of the last gen unit (no GT value: the GT utterance ends there) and P/L where
           the GT mask is 0
  sparse : prompt all; pick 2 or 3 units (equal prob) without replacement among units that have at least one eligible
           attribute, and give exactly ONE attribute per picked unit (user 1114), chosen uniformly among its eligible ones
           (B never on the last gen unit; P/L only if the GT mask is 1). Fewer eligible units -> as many as exist.
Values are NOT stored here; they always come from attrs/gt.jsonl (GT values, Step6 §6).
"""
from __future__ import annotations

import argparse
import json
import random

KEYS = ("D", "B", "P", "L")


def eligible(u, k, last):
    if k == "B":
        return not last
    if k == "P":
        return bool(u["P_mask"])
    if k == "L":
        return bool(u["L_mask"])
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    gt = {json.loads(l)["id"]: json.loads(l) for l in open(a.gt, encoding="utf-8")}
    pr = {json.loads(l)["id"]: json.loads(l) for l in open(a.prompt, encoding="utf-8")}
    rng = random.Random(a.seed)
    specs = {"free": {}, "full": {}, "sparse": {}}
    stat = {"eligible": 0, "skip_gt": 0, "skip_prompt": 0}
    for uid in sorted(gt):
        g = gt[uid]
        p = pr.get(uid)
        if not g["ok"]:
            stat["skip_gt"] += 1
            continue
        if p is None or not p["ok"]:
            stat["skip_prompt"] += 1
            continue
        stat["eligible"] += 1
        U = g["units"]
        n = len(U)
        specs["free"][uid] = {"prompt": "none", "gen_given": [{k: 0 for k in KEYS} for _ in U]}
        specs["full"][uid] = {"prompt": "all",
                              "gen_given": [{k: int(eligible(u, k, j == n - 1)) for k in KEYS} for j, u in enumerate(U)]}
        cands = [j for j, u in enumerate(U) if any(eligible(u, k, j == n - 1) for k in KEYS)]
        m = rng.choice([2, 3])
        pick = rng.sample(cands, min(m, len(cands)))
        gg = [{k: 0 for k in KEYS} for _ in U]
        for j in sorted(pick):
            ks = [k for k in KEYS if eligible(U[j], k, j == n - 1)]
            gg[j][rng.choice(ks)] = 1
        specs["sparse"][uid] = {"prompt": "all", "gen_given": gg}
    for mode, s in specs.items():
        with open(f"{a.outdir}/spec_{mode}_seed{a.seed}.json", "w", encoding="utf-8") as f:
            json.dump({"mode": mode, "seed": a.seed, "items": s}, f, ensure_ascii=False)
    cnt = {k: sum(sp["gen_given"][j][k] for sp in specs["sparse"].values() for j in range(len(sp["gen_given"]))) for k in KEYS}
    print(json.dumps({**stat, "sparse_pairs_per_attr": cnt}))


if __name__ == "__main__":
    main()
