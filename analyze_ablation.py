"""Compare vanilla / memory both / EM only / PM only (3 seeds each).

Run inside UserArena/:  python analyze_ablation.py
"""
import collections
import glob
import json
import math
import os
import statistics as st

GROUPS = {
    "vanilla": "outputs/vanilla_a100/seed*_job5988537",
    "both": "outputs/memory_a100/seed*",
    "em": "outputs/memory_em_a100/seed*",
    "pm": "outputs/memory_pm_a100/seed*",
}
METRICS = ["OVA", "DM-JSD", "TE", "PF", "ΔCTR", "ΔACR", "T-JSD"]
# direction: +1 higher is better, -1 lower is better (ΔCTR/ΔACR are gaps, lower is better)
BETTER = {"OVA": 1, "DM-JSD": -1, "TE": -1, "PF": 1, "ΔCTR": -1, "ΔACR": -1, "T-JSD": -1}


def runs(pattern):
    # skip empty dirs left by crashed jobs
    return sorted(d for d in glob.glob(pattern) if os.path.exists(f"{d}/headline.json"))


def welch(a, b):
    se = math.sqrt(st.variance(a) / len(a) + st.variance(b) / len(b))
    return (st.mean(a) - st.mean(b)) / se if se else float("nan")


def traces(d):
    with open(f"{d}/simulated.jsonl") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def repeat_rates(d):
    visits = multi_cart = multi_buy = 0
    for t in traces(d):
        steps = [s for s in t["steps"] if s.get("executed")]
        cur = None
        carts = buys = 0
        for i, s in enumerate(steps + [{"action": "click"}]):
            if s["action"] in ("click", "back_home", "end") or i == len(steps):
                if cur is not None:
                    visits += 1
                    multi_cart += carts > 1
                    multi_buy += buys > 1
                cur = s.get("target_item_id") if s["action"] == "click" else None
                carts = buys = 0
            elif s["action"] == "ipv_cart":
                carts += 1
            elif s["action"] == "ipv_buy":
                buys += 1
    return multi_cart / max(visits, 1), multi_buy / max(visits, 1)


dirs = {g: runs(p) for g, p in GROUPS.items()}

# ---- 0. completeness check
print("===== 0. runs found")
for g, ds in dirs.items():
    for d in ds:
        n = sum(1 for _ in traces(d))
        print(f"  {g:8s} {d}  sessions={n}")
    if len(ds) != 3:
        print(f"  !! {g}: expected 3 runs, found {len(ds)}")

# ---- 1. headline metrics + Welch t vs vanilla
vals = {g: collections.defaultdict(list) for g in dirs}
for g, ds in dirs.items():
    for d in ds:
        h = json.load(open(f"{d}/headline.json"))
        for m in METRICS:
            if h[m]["value"] is not None:
                vals[g][m].append(h[m]["value"])

print("\n===== 1. headline (mean ± sd); t = Welch t vs vanilla, (+) better / (-) worse")
print("%-7s" % "metric" + "".join("%20s" % g for g in dirs))
for m in METRICS:
    row = "%-7s" % m
    for g in dirs:
        v = vals[g][m]
        if len(v) < 2:
            row += "%20s" % "n/a"
            continue
        cell = "%.4f±%.4f" % (st.mean(v), st.stdev(v))
        row += "%20s" % cell
    print(row)
    trow = "%-7s" % ""
    for g in dirs:
        v, base = vals[g][m], vals["vanilla"][m]
        if g == "vanilla" or len(v) < 2 or len(base) < 2:
            trow += "%20s" % ""
            continue
        t = welch(v, base)
        sign = "=" if not abs(t) >= 0.05 else "+" if t * BETTER[m] > 0 else "-"
        trow += "%20s" % ("t=%.1f(%s)" % (t, sign))
    print(trow)

# ---- 2. funnel, terminal outcome, repeat carting (mean over seeds)
print("\n===== 2. funnel sim rates (real in first row), terminal outcome, repeats")
real_printed = False
for g, ds in dirs.items():
    rates = collections.defaultdict(list)
    term = collections.defaultdict(list)
    rep_c, rep_b = [], []
    for d in ds:
        l4 = json.load(open(f"{d}/report.json"))["l4"]
        for k, v in l4["funnel"]["count_rates"].items():
            rates[k].append(v.get("sim"))
            if not real_printed:
                rates["_real_" + k].append(v.get("real"))
        for k, v in l4["terminal_outcome"]["sim_distribution"].items():
            term[k].append(v)
        if not real_printed:
            real_term = l4["terminal_outcome"]["real_distribution"]
        c, b = repeat_rates(d)
        rep_c.append(c)
        rep_b.append(b)
    if not ds:
        continue
    if not real_printed:
        real = {k[6:]: round(st.mean(v), 3) for k, v in rates.items() if k.startswith("_real_")}
        print(f"  {'real':8s} rates={real}  terminal={ {k: round(v, 3) for k, v in real_term.items()} }")
        real_printed = True
    sim = {k: round(st.mean(v), 3) for k, v in rates.items() if not k.startswith("_real_")}
    tm = {k: round(st.mean(v), 3) for k, v in term.items()}
    print(f"  {g:8s} rates={sim}  terminal={tm}")
    print(f"  {'':8s} >1 cart per item visit={st.mean(rep_c):.0%}  >1 buy={st.mean(rep_b):.0%}")

# ---- 3. memory updates + example memories
print("\n===== 3. memory updates (summed over seeds) and examples from seed42")
for g in ("both", "em", "pm"):
    upd = collections.Counter()
    for d in dirs[g]:
        for t in traces(d):
            for s in t.get("generation_outputs", []):
                for k, v in (s.get("memory_update") or {}).items():
                    upd[f"{k}:{v}"] += 1
    print(f"\n  [{g}] updates={dict(sorted(upd.items()))}")
    if dirs[g]:
        for i, t in enumerate(traces(dirs[g][0])):
            if i >= 2:
                break
            mem = t.get("memory_final") or {}
            print(f"    --- {t['session_id'][:16]}")
            if g in ("both", "em"):
                print(f"    EM: {mem.get('episodic_memory')}")
            if g in ("both", "pm"):
                print(f"    PM: {mem.get('preference_memory')}")