"""Why does PM-only lose OVA? Invalid-output reasons per group, and what malformed PM looks like.

Run inside UserArena/:  python diagnose_pm.py
"""
import collections
import glob
import json
import os

GROUPS = {
    "vanilla": "outputs/vanilla_a100/seed*_job5988537",
    "both": "outputs/memory_a100/seed*",
    "em": "outputs/memory_em_a100/seed*",
    "pm": "outputs/memory_pm_a100/seed*",
}


def runs(pattern):
    return sorted(d for d in glob.glob(pattern) if os.path.exists(f"{d}/headline.json"))


def traces(d):
    with open(f"{d}/simulated.jsonl") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def parse(text):
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except ValueError:
        return None


# ---- 1. invalid-output reasons, mean per seed
print("===== 1. invalid outputs per seed (mean over seeds)")
for g, pattern in GROUPS.items():
    ds = runs(pattern)
    reasons = collections.Counter()
    for d in ds:
        for t in traces(d):
            for s in t["steps"]:
                reasons[s.get("reject_reason") or "ok"] += 1
    print(f"  {g:8s}", {k: round(v / max(len(ds), 1)) for k, v in reasons.most_common()})

# ---- 2. failed outputs in pm vs both: why did parsing fail?
print("\n===== 2. failed outputs that are not valid JSON (seed42)")
for g in ("both", "pm"):
    d = runs(GROUPS[g])[0]
    kinds = collections.Counter()
    examples = []
    for t in traces(d):
        for o in t.get("generation_outputs", []):
            if o.get("executed"):
                continue
            text = o.get("action_output", "")
            if parse(text) is not None:
                kinds["valid JSON, bad action"] += 1
                continue
            if '"preference_memory"' in text or '"episodic_memory"' in text:
                kinds["broken JSON inside a memory field"] += 1
            elif not text.rstrip().endswith("}"):
                kinds["cut off (no closing brace)"] += 1
            else:
                kinds["other broken JSON"] += 1
            if len(examples) < 3:
                examples.append(text[-300:])
    print(f"  [{g}] {dict(kinds)}")
    for e in examples:
        print("    ...", e.replace("\n", " "))

# ---- 3. what does a malformed / odd PM value look like? (pm, seed42, executed steps)
print("\n===== 3. type of preference_memory in executed pm outputs (seed42)")
d = runs(GROUPS["pm"])[0]
types = collections.Counter()
examples = collections.defaultdict(list)
for t in traces(d):
    for o in t.get("generation_outputs", []):
        if not o.get("executed"):
            continue
        label = parse(o.get("action_output", "")) or {}
        if "preference_memory" not in label:
            kind = "missing"
        else:
            v = label["preference_memory"]
            kind = ("null" if v is None else
                    "string 'None'/'null'" if isinstance(v, str) and v.strip().lower() in ("none", "null") else
                    "empty string" if v == "" else
                    "string" if isinstance(v, str) else type(v).__name__)
        types[kind] += 1
        if kind not in ("string", "null") and len(examples[kind]) < 2:
            examples[kind].append(json.dumps(label.get("preference_memory"), ensure_ascii=False)[:200])
print(" ", dict(types.most_common()))
for k, es in examples.items():
    for e in es:
        print(f"    [{k}] {e}")