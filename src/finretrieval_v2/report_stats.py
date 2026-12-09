"""Report statistics (Nov 16): the analyses behind "FinRetrieval v2 pilot: results and recommendation",
reusable for the full run's final report.

For each model, MCP + web vs web only, on paired questions:
  - accuracy (fully correct), gap, right-only-with-MCP / right-only-with-web (discordant pairs),
    McNemar exact p, paired bootstrap 95% interval, Holm adjustment across models;
    the sign test across models; pooled over all models
  - time and cost per question: means, medians, share of questions where MCP is faster / cheaper,
    Wilcoxon signed-rank p (normal approximation with tie correction), cost per fully correct answer
  - accuracy, time and cost by question type and by region (US / non-US), with a bootstrap interval
    for the difference of the region gaps
  - tokens per question by kind (cached, cache writes, uncached, output; answering model only, every paid
    attempt), median, per correct answer, Wilcoxon; billed web-search actions per question (Nov 16)
  - turn-limit nudges, attempts, and how often a given web domain was searched, opened and cited
    (default financialfilings.com)

Pure Python, no SciPy. Inputs are harness_v2.py outputs: a scores folder (one <model>__<arm>.jsonl per
configuration; pooled or corrected) and the matching runs folder(s) (.stats.jsonl / .responses.jsonl).

    python report_stats.py --scores main_draw_r3/scores_corrected/all --scores-as-scored main_draw_r3/pilot_pool/scores/all
        --runs main_draw_r3/pilot_sample_1/runs-pilot1 main_draw_r3/pilot_sample_2/runs-pilot2 main_draw_r3/pilot_sample_3/runs-pilot3
        --out report_stats_pilot.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ARMS = ("mcp_plus_web", "web_only")
TYPES = ("single_value", "computation", "period_snapshot", "time_series", "cross_company")


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test at p = 0.5 (McNemar exact on discordant pairs)."""
    if n == 0:
        return 1.0
    pmf = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    obs = pmf[k]
    return min(1.0, sum(p for p in pmf if p <= obs * (1 + 1e-12)))


def wilcoxon_p(a: list[float], b: list[float]) -> float:
    """Two-sided Wilcoxon signed-rank test, normal approximation with tie correction, zeros dropped."""
    d = [x - y for x, y in zip(a, b) if x != y]
    n = len(d)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    tie = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = r
        t = j - i + 1
        tie += t ** 3 - t
        i = j + 1
    w = sum(r for r, x in zip(ranks, d) if x > 0)
    mu = n * (n + 1) / 4
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - tie / 48)
    z = (w - mu) / sd if sd else 0.0
    return math.erfc(abs(z) / math.sqrt(2))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    out, prev, m = {}, 0.0, len(pvals)
    for i, (k, p) in enumerate(sorted(pvals.items(), key=lambda kv: kv[1])):
        prev = max(prev, min(1.0, (m - i) * p))
        out[k] = prev
    return out


def load_scores(folder: str) -> dict[str, dict[str, dict]]:
    return {Path(f).stem: {json.loads(l)["slot_id"]: json.loads(l) for l in open(f, encoding="utf-8")}
            for f in sorted(glob.glob(f"{folder}/*.jsonl"))}


def load_runs(folders: list[str]):
    stats, resp = defaultdict(dict), defaultdict(dict)
    for folder in folders:
        for f in glob.glob(f"{folder}/*.stats.jsonl"):
            k = Path(f).name.replace(".stats.jsonl", "")
            for l in open(f, encoding="utf-8"):
                x = json.loads(l)
                stats[k][x["slot_id"]] = x
        for f in glob.glob(f"{folder}/*.responses.jsonl"):
            k = Path(f).name.replace(".responses.jsonl", "")
            for l in open(f, encoding="utf-8"):
                r = json.loads(l)
                resp[k][r["slot_id"]] = r
    return stats, resp


def accuracy_block(S, model, ids, rng, boot):
    a, b = S[f"{model}__mcp_plus_web"], S[f"{model}__web_only"]
    x = [int(a[i]["all_correct"]) for i in ids]
    y = [int(b[i]["all_correct"]) for i in ids]
    n = len(ids)
    n10 = sum(1 for p, q in zip(x, y) if p and not q)
    n01 = sum(1 for p, q in zip(x, y) if q and not p)
    diffs = [p - q for p, q in zip(x, y)]
    bs = sorted(sum(rng.choice(diffs) for _ in range(n)) / n * 100 for _ in range(boot)) if n else [0.0]
    lo, hi = bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]
    return {"n": n, "mcp_correct": sum(x), "web_correct": sum(y), "mcp_pct": sum(x) / n * 100 if n else None,
            "web_pct": sum(y) / n * 100 if n else None, "gap_pp": (sum(x) - sum(y)) / n * 100 if n else None,
            "only_mcp": n10, "only_web": n01, "p_mcnemar_exact": binom_two_sided(min(n10, n01), n10 + n01),
            "ci95_pp": [lo, hi]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="FinRetrieval v2 report statistics")
    ap.add_argument("--scores", required=True, help="scores folder used for the headline (e.g. corrected)")
    ap.add_argument("--scores-as-scored", help="optional second scores folder (as scored) for side-by-side gaps")
    ap.add_argument("--runs", nargs="+", required=True, help="runs folder(s) from harness_v2.py collect")
    ap.add_argument("--domain", default="financialfilings.com", help="web domain to count")
    ap.add_argument("--primary", default="opus-5.5")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261116)
    ap.add_argument("--out", default="report_stats.json")
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    S = load_scores(a.scores)
    S0 = load_scores(a.scores_as_scored) if a.scores_as_scored else None
    stats, resp = load_runs(a.runs)
    models = sorted({k.split("__")[0] for k in S})
    if a.primary in models:
        models.remove(a.primary)
        models.insert(0, a.primary)
    out = {"inputs": vars(a), "models": {}}
    for m in models:
        ids = sorted(S[f"{m}__mcp_plus_web"])
        row = {"accuracy": accuracy_block(S, m, ids, rng, a.boot)}
        if S0:
            row["accuracy_as_scored"] = accuracy_block(S0, m, ids, rng, a.boot)
        row["by_type"] = {t: accuracy_block(S, m, [i for i in ids if S[f"{m}__mcp_plus_web"][i]["task_type"] == t], rng, 0 or 200)
                          for t in TYPES}
        row["by_region"] = {g: accuracy_block(S, m, [i for i in ids if S[f"{m}__mcp_plus_web"][i].get("region") == g], rng, 200)
                            for g in sorted({S[f"{m}__mcp_plus_web"][i].get("region") for i in ids})}
        sa, sb = stats.get(f"{m}__mcp_plus_web", {}), stats.get(f"{m}__web_only", {})
        ra, rb = resp.get(f"{m}__mcp_plus_web", {}), resp.get(f"{m}__web_only", {})
        common = [i for i in ids if i in sa and i in sb and i in ra and i in rb]
        if common:
            ta = [sa[i]["total_duration_ms"] / 1000 for i in common]
            tb = [sb[i]["total_duration_ms"] / 1000 for i in common]
            # Nov 20: an answer whose cost the harness couldn't price (question_cost_usd None: a retried
            # OpenRouter question where one attempt had no provider-reported cost) is left out of the cost
            # comparison only, pairwise, and counted; time, tokens and accuracy use every question.
            costed = [i for i in common if ra[i].get("question_cost_usd") is not None
                      and rb[i].get("question_cost_usd") is not None]
            ca = [float(ra[i]["question_cost_usd"]) for i in costed]
            cb = [float(rb[i]["question_cost_usd"]) for i in costed]
            kca = sum(int(S[f"{m}__mcp_plus_web"][i]["all_correct"]) for i in costed)
            kcb = sum(int(S[f"{m}__web_only"][i]["all_correct"]) for i in costed)
            med = lambda v: sorted(v)[len(v) // 2]
            ka = sum(int(S[f"{m}__mcp_plus_web"][i]["all_correct"]) for i in common)
            kb = sum(int(S[f"{m}__web_only"][i]["all_correct"]) for i in common)
            row["time_s"] = {"mcp_mean": sum(ta) / len(ta), "web_mean": sum(tb) / len(tb), "mcp_median": med(ta),
                             "web_median": med(tb), "mcp_faster_share": sum(p < q for p, q in zip(ta, tb)) / len(ta),
                             "p_wilcoxon": wilcoxon_p(ta, tb)}
            row["cost_usd"] = {"n_paired": len(costed), "excluded_no_cost": {
                                   "mcp": sum(ra[i].get("question_cost_usd") is None for i in common),
                                   "web": sum(rb[i].get("question_cost_usd") is None for i in common)}}
            if costed:
                row["cost_usd"].update({"mcp_mean": sum(ca) / len(ca), "web_mean": sum(cb) / len(cb), "mcp_total": sum(ca),
                               "web_total": sum(cb), "mcp_cheaper_share": sum(p < q for p, q in zip(ca, cb)) / len(ca),
                               "p_wilcoxon": wilcoxon_p(ca, cb), "mcp_per_correct": sum(ca) / max(1, kca),
                               "web_per_correct": sum(cb) / max(1, kcb)})
            def tok(r, i, k):
                return (r[i].get("question_tokens") or {}).get(k) or 0
            for arm, r, st in (("mcp", ra, sa), ("web", rb, sb)):
                tt = [tok(r, i, "total_tokens") for i in common]
                row[f"tokens_{arm}"] = {k: sum(tok(r, i, k) for i in common) / len(common) for k in
                                        ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens", "total_tokens")}
                row[f"tokens_{arm}"]["median_total"] = med(tt)
                row[f"tokens_{arm}"]["per_correct"] = sum(tt) / max(1, ka if arm == "mcp" else kb)
                row[f"search_actions_{arm}"] = sum(sum((st[i]["harness"].get("openai_hosted_actions") or {}).values()) for i in common) / len(common)
            xa = [tok(ra, i, "total_tokens") for i in common]
            xb = [tok(rb, i, "total_tokens") for i in common]
            row["tokens_mcp_fewer_share"] = sum(p < q for p, q in zip(xa, xb)) / len(common)
            row["tokens_p_wilcoxon"] = wilcoxon_p(xa, xb)
            row["turn_limit_nudges"] = {"mcp": sum(bool(sa[i]["harness"].get("final_turn_nudge")) for i in common),
                                        "web": sum(bool(sb[i]["harness"].get("final_turn_nudge")) for i in common)}
            row["attempts"] = {arm: dict(Counter(r[i]["attempts"] for i in common)) for arm, r in (("mcp", ra), ("web", rb))}
        out["models"][m] = row
    for key in ("p_mcnemar_exact",):
        adj = holm({m: r["accuracy"][key] for m, r in out["models"].items()})
        for m, p in adj.items():
            out["models"][m]["accuracy"]["p_holm"] = p
    pos = sum(1 for r in out["models"].values() if r["accuracy"]["gap_pp"] > 0)
    out["sign_test"] = {"positive": pos, "models": len(models), "p_two_sided": binom_two_sided(min(pos, len(models) - pos), len(models))}
    pooled = defaultdict(int)
    for m in models:
        acc = out["models"][m]["accuracy"]
        for k in ("n", "mcp_correct", "web_correct", "only_mcp", "only_web"):
            pooled[k] += acc[k]
    pooled["gap_pp"] = (pooled["mcp_correct"] - pooled["web_correct"]) / pooled["n"] * 100
    out["pooled_all_models"] = dict(pooled)
    # region difference of gaps, bootstrap over questions (all models averaged per question)
    regions = sorted({r.get("region") for r in S[f"{models[0]}__mcp_plus_web"].values()})
    if len(regions) == 2:
        per_q = {}
        for i, r in S[f"{models[0]}__mcp_plus_web"].items():
            per_q[i] = (r.get("region"), sum(int(S[f"{m}__mcp_plus_web"][i]["all_correct"]) - int(S[f"{m}__web_only"][i]["all_correct"])
                                             for m in models) / len(models))
        g = {reg: [d for rr, d in per_q.values() if rr == reg] for reg in regions}
        diffs = sorted((sum(rng.choice(g[regions[1]]) for _ in g[regions[1]]) / len(g[regions[1]])
                        - sum(rng.choice(g[regions[0]]) for _ in g[regions[0]]) / len(g[regions[0]])) * 100 for _ in range(a.boot))
        out["region_gap_difference"] = {"regions": regions, "difference_pp": (sum(g[regions[1]]) / len(g[regions[1]]) - sum(g[regions[0]]) / len(g[regions[0]])) * 100,
                                        "ci95_pp": [diffs[int(0.025 * a.boot)], diffs[int(0.975 * a.boot) - 1]]}
    # one web domain: searched, opened, cited
    dom = a.domain.replace(".", r"\.")
    d = Counter()
    for k, rows in stats.items():
        arm = k.split("__")[1]
        for x in rows.values():
            for t in x.get("tool_calls", []):
                o = t.get("output") or ""
                if t["name"] == "web_search":
                    d["searches"] += 1
                    d["searches_listing_it"] += bool(re.search(dom, o))
                if t["name"] in ("web_fetch", "find_in_page") and re.search(dom, json.dumps(t.get("input") or {})):
                    d[f"{t['name']}_{arm}"] += 1
                    if t["name"] == "web_fetch" and t.get("is_error"):
                        d["web_fetch_failed"] += 1
    for k, rows in resp.items():
        d[f"answers_citing_{k.split('__')[1]}"] += sum(1 for r in rows.values() if re.search(dom, r.get("response") or ""))
    out["domain"] = {"domain": a.domain, **dict(d)}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    p = out["models"].get(a.primary, {}).get("accuracy")
    if p:
        print(f"{a.primary}: {p['mcp_pct']:.1f}% vs {p['web_pct']:.1f}% ({p['gap_pp']:+.1f} pp, 95% {p['ci95_pp'][0]:+.1f} to "
              f"{p['ci95_pp'][1]:+.1f}), {p['only_mcp']}/{p['only_web']}, McNemar p={p['p_mcnemar_exact']:.3g}")
    print(f"sign test: {pos}/{len(models)} positive, p={out['sign_test']['p_two_sided']:.3g}; wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
