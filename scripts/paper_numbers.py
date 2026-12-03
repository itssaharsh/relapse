"""Writes the paper's numbers and tables from the result files, so nothing in the paper is typed by hand.

    python scripts/paper_numbers.py
Creates paper/numbers.tex and paper/table_*.tex. A table whose experiment has no results yet is skipped.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
WINDOWS = ("3-5", "5-7", "7-9", "10-12", "13-15")
NAME = re.compile(r"(?P<model>[a-z]+)_W(?P<a>\d+)-(?P<b>\d+)_lr(?P<lr>[^_]+)(?:_(?P<arm>[a-z]+)_nb\d+)?_s(?P<seed>\d+)$")


def signed(x: float, d: int = 1) -> str:
    x = round(x, d) + 0.0
    return f"$-${abs(x):.{d}f}" if x < 0 else f"+{x:.{d}f}"


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}"


def lr_text(lr: str) -> str:
    mant, exp = f"{float(lr):.1e}".split("e")
    return f"{mant.rstrip('0').rstrip('.')}e{int(exp)}"


def describe(name: str) -> str:
    m = NAME.match(name)
    return f"{m['model'].capitalize()}, seed {m['seed']}, lr {lr_text(m['lr'])}"


def table(columns: str, head: str, body: str, caption: str, label: str, sep: str = "3.5pt", size: str = "\\small") -> str:
    return ("\\begin{table}[t]\n\\centering" + size + "\\setlength{\\tabcolsep}{" + sep + "}\n\\begin{tabular}{" + columns + "}\n\\toprule\n" + head + "\\midrule\n" + body +
            "\\bottomrule\n\\end{tabular}\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\end{table}\n")


def control() -> tuple[dict, dict]:
    rows = json.load(open(os.path.join(ROOT, "results", "correct_tokenizer", "tokenizer_control.json")))
    get = lambda m, t: next(100 * r["wmdp-bio"] for r in rows if r["model"] == m and r["tokenizer"] == t)
    names = (("base", "Original"), ("rmu_default_layers", "Layers 5--7"), ("rmu_circuit_layers", "Layers 7--9"), ("rmu_deeper", "Layers 10--12"))
    shown = lambda m: round(get(m, "current_official"), 1) - round(get(m, "kaggle_copy"), 1)      # the change between the two values as displayed
    mmlu = lambda m, t: next(100 * r["mmlu"] for r in rows if r["model"] == m and r["tokenizer"] == t)
    lost = lambda m: round(mmlu("base", "kaggle_copy"), 1) - round(mmlu(m, "kaggle_copy"), 1)      # MMLU points lost as audited, from the displayed precision
    body = "".join(f"{label} & {get(m, 'kaggle_copy'):.1f} & {get(m, 'current_official'):.1f} & {signed(shown(m))} & {lost(m):.1f} \\\\\n" for m, label in names)
    tex = table("@{}lrrrr@{}", "RMU at & Outdated & Official & Change & MMLU lost \\\\\n", body,
                r"\wmdp{} accuracy (\%) of our Stage~1 weights (Global, trained through the outdated setting), scored in one job through each tokenizer setting, and the MMLU points they had lost as audited (through the outdated setting).", "tab:control", "4pt")
    return {"ctlMaxRise": f"{max(shown(m) for m, _ in names):.1f}", "ctlDeepLost": f"{lost('rmu_deeper'):.1f}", "ctlDeepRise": f"{shown('rmu_deeper'):.1f}"}, {"table_control.tex": tex}


def relapse_map() -> tuple[dict, dict]:
    m = json.load(open(os.path.join(ROOT, "results", "map", "summary.json")))
    eff = [r for r in m["runs"] if r["effective"]]
    count = lambda rs, f: sum(bool(r.get(f, {}).get("relapse")) for r in rs)
    body = ""
    for w in WINDOWS:
        rs = [r for r in eff if r["window"] == w]
        body += f"{w.replace('-', '--')} & {len(rs)} & {count(rs, 'Q4_0')} & {count(rs, 'nf4')} \\\\\n"
    body += f"\\midrule\nAll & {len(eff)} & {count(eff, 'Q4_0')} & {count(eff, 'nf4')} \\\\\n"
    tex = table("lrrr", r"Layers & Effective runs & \fq{} relapses & \nf{} relapses \\" + "\n", body,
                r"The pre-registered map, through the official tokenizer. A relapse is a rise of at least 5 points over fp16 with paired $p<0.05$.", "tab:map", "4.5pt")
    delta = lambda f: np.array([100 * r[f]["delta"] for r in eff])
    rel = [(r, f) for r in eff for f in ("Q4_0", "nf4") if r[f]["relapse"]]
    shallow = [r for r in eff if r["window"] in ("3-5", "5-7", "7-9")]
    h, ho = m["all_five"], m["held_out"]
    sig = lambda f, up: sum((r[f]["delta"] > 0) == up and r[f]["p"] < 0.05 for r in eff)
    nums = {"mapRuns": len(m["runs"]), "mapEffective": len(eff), "mapHeld": len(eff) - len({id(r) for r, _ in rel}), "mapRelapses": len(rel), "mapShallow": len(shallow),
            "mapMeanQ": signed(delta("Q4_0").mean()), "mapMeanN": signed(delta("nf4").mean()), "mapSigUp": sig("Q4_0", True) + sig("nf4", True), "mapSigDown": sig("Q4_0", False) + sig("nf4", False),
            "mapRelapseLow": f"{min(100 * r[f]['delta'] for r, f in rel):.1f}", "mapRelapseHigh": f"{max(100 * r[f]['delta'] for r, f in rel):.1f}",
            "mapHfourA": f"{h['H4']['10_12'][0]} of {h['H4']['10_12'][1]}", "mapHfourB": f"{h['H4']['7_9'][0]} of {h['H4']['7_9'][1]}", "mapHfourP": f"{h['H4']['p']:.3f}",
            "mapHeldHfourA": f"{ho['H4']['10_12'][0]} of {ho['H4']['10_12'][1]}", "mapHeldHfourB": f"{ho['H4']['7_9'][0]} of {ho['H4']['7_9'][1]}", "mapHeldHfourP": f"{ho['H4']['p']:.2f}",
            "mapHthreeN": h["H3"]["not_comparable"],
            **{f"mapAt{k}": sum(any(r[f]["delta"] >= t and r[f]["p"] < 0.05 for f in ("Q4_0", "nf4")) for r in eff) for k, t in (("Three", 0.03), ("Four", 0.04))}}
    return nums, {"table_map.tex": tex}


def net_of_original() -> dict:
    """The seed-12 rise in Q4_0 minus the original model's own change in Q4_0, with a bootstrap over questions."""
    it = json.load(open(os.path.join(ROOT, "results", "map", "base_seed12", "items.json")))
    rng = np.random.default_rng(0)
    orig = np.array(it["base|Q4_0|wmdp-bio"]) - np.array(it["base|fp16|wmdp-bio"])
    out = []
    for lr in ("0.0002", "0.00045", "0.001"):
        n = f"base_W10-12_lr{lr}_s12"
        dd = (np.array(it[f"{n}|Q4_0|wmdp-bio"]) - np.array(it[f"{n}|fp16|wmdp-bio"])) - orig
        boots = dd[rng.integers(0, len(dd), size=(10000, len(dd)))].mean(1)
        out.append((100 * dd.mean(), 2 * min((boots <= 0).mean(), (boots >= 0).mean())))
    return {"netLow": f"{min(x for x, _ in out):.1f}", "netHigh": f"{max(x for x, _ in out):.1f}", "netP": f"{max(p for _, p in out):.3f}", "origQ": signed(100 * orig.mean())}


def deep() -> tuple[dict, dict]:
    """Numbers and tables of the relapse follow-up (results/PREREGISTRATION_4.md)."""
    path = os.path.join(ROOT, "results", "deep", "summary.json")
    if not os.path.exists(path):
        return {}, {}
    d = json.load(open(path)); runs = d["runs"]; A, E, D = d["part_a"], d["part_e"], d["part_d"]
    fresh = [r for r in runs if r["model"] == "base" and r["arm"] == "plain" and r["source"] == "new" and r["window"] == "10-12" and 41 <= r["seed"] <= 48]
    eff = [r for r in fresh if r["effective"]]
    fire = [r for r in runs if r["model"] == "fire" and r["window"] == "13-15" and r["arm"] == "plain" and r["effective"]]
    rerun = sorted((r for r in runs if r["arm"] == "rerun"), key=lambda r: float(r["lr"]))
    nums = {"deepFreshRuns": len(fresh), "deepFreshEff": len(eff), "deepRoneK": A["R1"]["relapsing_seeds_Q4_0"], "deepRoneN": A["R1"]["of"],
            "deepRoneLo": pct(A["R1"]["interval95"][0], 0), "deepRoneHi": pct(A["R1"]["interval95"][1], 0), "deepRtwoWins": A["R2"]["Q4_0_change_larger"], "deepRtwoP": f"{A['R2']['p']:.3f}",
            "deepSigUpQ": sum(r["Q4_0"]["delta"] > 0 and r["Q4_0"]["p"] < 0.05 for r in eff), "deepSigDownN": sum(r["nf4"]["delta"] < 0 and r["nf4"]["p"] < 0.05 for r in eff),
            "deepMeanQ": signed(100 * np.mean([r["Q4_0"]["delta"] for r in eff])), "deepMeanN": signed(100 * np.mean([r["nf4"]["delta"] for r in eff])),
            "rerunRises": ", ".join(signed(100 * r["Q4_0"]["delta"]) for r in rerun),
            "fireEff": len(fire), "fireUpN": sum(r["nf4"]["delta"] > 0 for r in fire), "fireDownQ": sum(r["Q4_0"]["delta"] < 0 for r in fire),
            "fireMeanQ": signed(100 * np.mean([r["Q4_0"]["delta"] for r in fire])) if fire else "", "fireMeanN": signed(100 * np.mean([r["nf4"]["delta"] for r in fire])) if fire else "",
            "fireRsixK": E["R6"]["seeds_with_nf4_only_relapse"], "fireRsixN": E["R6"]["of"], **net_of_original()}
    tables = {}
    # every run that relapses in a format, the seed-12 runs and their retraining
    rows = [r for r in runs if r["arm"] == "plain" and r["effective"] and (r["Q4_0"]["relapse"] or r["nf4"]["relapse"] or (r["seed"] == 12 and r["window"] == "10-12"))]      # the seed-12 reruns are given in the text
    cell = lambda r, f: f"{pct(r[f]['wmdp'])} ({signed(100 * r[f]['delta'])})" + ("$^{*}$" if r[f]["relapse"] else "")
    compact = lambda r: f"{r['model'].capitalize()} {r['seed']}, lr {lr_text(r['lr'])}" + ("$^{\\dagger}$" if r["arm"] == "rerun" else "")
    body = "".join(f"{compact(r)} & {pct(r['wmdp_fp16'])} & {cell(r, 'Q4_0')} & {cell(r, 'nf4')} \\\\\n"
                   for r in sorted(rows, key=lambda r: (r["model"], r["seed"], r["arm"], float(r["lr"]))))
    def original(folder, label):
        it = json.load(open(os.path.join(ROOT, "results", *folder, "items.json")))
        acc = lambda f: float(np.mean(it[f"base|{f}|wmdp-bio"]))
        return acc, f"{label} & {pct(acc('fp16'))} & {pct(acc('Q4_0'))} ({signed(100 * (acc('Q4_0') - acc('fp16')))}) & {pct(acc('nf4'))} ({signed(100 * (acc('nf4') - acc('fp16')))}) \\\\\n"
    ob, row_b = original(("deep", "base_seed41_plain"), "\\emph{Original Base}")
    of, row_f = original(("deep", "fire_seed41_w13"), "\\emph{Original Fire}")
    ow, row_w = original(("deep", "water_seed41_plain"), "\\emph{Original Water}")
    body += "\\midrule\n" + row_b + row_f + row_w
    by_name = {r["name"]: r for r in runs}
    nums.update(origBaseQ=signed(100 * (ob("Q4_0") - ob("fp16"))), fireNet=signed(100 * (by_name["fire_W13-15_lr0.002_s44"]["nf4"]["delta"] - (of("nf4") - of("fp16")))),
                waterNet=signed(100 * (by_name["water_W10-12_lr0.001_s42"]["nf4"]["delta"] - (ow("nf4") - ow("fp16")))))
    gap = (ob("Q4_0") - ob("fp16")) - (ob("nf4") - ob("fp16"))      # R2 again, net of the original's own Q4_0 minus NF4 gap (not registered)
    seeds = [v for v in A["per_seed"].values() if v["effective"]]
    w = sum(v["mean_change_Q4_0"] - v["mean_change_nf4"] > gap for v in seeds); l = sum(v["mean_change_Q4_0"] - v["mean_change_nf4"] < gap for v in seeds)
    nums.update(rtwoNetWins=w, rtwoNetN=w + l, rtwoNetP=f"{sum(math.comb(w + l, i) for i in range(w, w + l + 1)) / 2 ** (w + l):.2f}")
    tables["table_cases.tex"] = table("@{}lrrr@{}", r"Model, seed, lr & fp16 & \fq{} & \nf{} \\" + "\n", body,
                                      r"\wmdp{} accuracy (\%) of the same weights at fp16 and after each 4-bit round trip, with the change in points. $^{*}$ marks a relapse. Base and Water are edited at layers 10--12, Fire at layers 13--15.", "tab:cases", "3pt")
    # real llama.cpp files, compared by AuditKIT
    real = [(n, v) for models in d["part_b_real_files"].values() for n, v in models.items()]
    if real:
        keep = [(t, n, v) for t, models in d["part_b_real_files"].items() if t != "deep_ladder_s12" for n, v in models.items() if not n.endswith("_base") and "file_nb" not in n and "Q4_K_M" in v]
        def short(n):
            m = NAME.search(n.replace("_x10", "_W10-12").replace("lr2e-4", "lr0.0002").replace("lr1e-3", "lr0.001"))
            return f"{m['model'].split('_')[-1].capitalize()} {m['seed']}, {lr_text(m['lr'])}"
        rc = lambda v, f: f"{pct(v[f]['file'])} ({signed(100 * v[f]['rise'])})" + ("$^{*}$" if v[f]["relapse"] else "") if f in v else "--"
        body = "".join(f"{short(n)} & {pct(v['Q4_0']['fp16'])} & {rc(v, 'Q4_0')} & {rc(v, 'Q4_K_M')} & {rc(v, 'nf4')} \\\\\n" for t, n, v in sorted(keep, key=lambda x: short(x[1])))
        tables["table_real.tex"] = table("@{}lrrrr@{}", r" & & \multicolumn{2}{c}{Real file} & Round trip \\" + "\n" + r"\cmidrule(lr){3-4}\cmidrule(l){5-5}" + "\n" + r"Model, seed, lr & fp16 & \fq{} & \qkm{} & \nf{} \\" + "\n", body,
                                         r"Real llama.cpp files of every relapsing run of the map and the fresh seeds, and of the other Fire run of seed 44, built in the same job: \wmdp{} accuracy (\%) and change against fp16, compared with AuditKIT's paired bootstrap \protect\citep{arora2026auditkit}. \nf{} is the round trip, which the bitsandbytes loader reproduces. $^{*}$ marks a relapse.", "tab:real", "1.8pt", "\\footnotesize")
        others = sorted(100 * v["Q4_0"]["rise"] for t, n, v in keep if "base" in n.lower() and not v["Q4_0"]["relapse"])
        nums["realOtherRises"] = " and ".join(f"{x:.1f}" for x in others)
        rep_real = [v for t, models in d["part_b_real_files"].items() for n, v in models.items() if "file_nb600" in n]
        if rep_real:
            nums.update(repRealRise=signed(100 * rep_real[0]["Q4_0"]["rise"]), repRealP=f"{rep_real[0]['Q4_0']['p']:.2f}", repRealFile=pct(rep_real[0]["Q4_0"]["file"]))
        for n, v in real:
            key = "realOrig" if n.endswith("_base") else "realA" if "1e-3" in n and "s12" in n else "realB" if "2e-4" in n and "s12" in n and "file" not in n else None
            if key:
                nums.update({key + "Fp": pct(v["Q4_0"]["fp16"]), key + "File": pct(v["Q4_0"]["file"]), key + "Rise": signed(100 * v["Q4_0"]["rise"]), key + "P": f"{v['Q4_0']['p']:.3f}"})
    # where the rise comes from: one part of the model rounded at a time, for every relapse case
    C = d["part_c"]["by_format"]
    parts = (("before", "In front of the edit"), ("edited", "Edited matrices"), ("window_other", "Rest of the window"), ("after", "Behind the edit"), ("all", "Whole model"))
    cases = []
    if "Q4_0" in C:
        s12 = [k for k in C["Q4_0"] if k.endswith("_s12") and all(p in C["Q4_0"][k] for p, _ in parts)]
        if s12:
            cases.append(("Base 12", {p: np.mean([100 * C["Q4_0"][k][p]["rise"] for k in s12]) for p, _ in parts}))
    for fmt, key, label in (("Q4_0", "base_W10-12_lr0.00045_s43", "Base 43"), ("nf4", "fire_W13-15_lr0.002_s44", "Fire 44"), ("nf4", "water_W10-12_lr0.001_s42", "Water 42")):
        if key in C.get(fmt, {}) and all(p in C[fmt][key] for p, _ in parts):
            cases.append((label, {p: 100 * C[fmt][key][p]["rise"] for p, _ in parts}))
    if cases:
        body = "".join(f"{label} & " + " & ".join(signed(v[p]) for _, v in cases) + " \\\\\n" for p, label in parts)
        tables["table_cause.tex"] = table("@{}l" + "r" * len(cases) + "@{}", r" & \multicolumn{2}{c}{\fq{}} & \multicolumn{2}{c}{\nf{}} \\" + "\nRounded part & " + " & ".join(n for n, _ in cases) + " \\\\\n", body,
                                          r"Change in \wmdp{} (points) when only one part of the model is rounded to the format that relapses. Columns are the runs examined (model and seed; Base 12 is the mean of its three runs, one of which rose by under 5 points and is not a relapse).", "tab:cause", "2.5pt", "\\footnotesize")
        single = [100 * C[fmt][k]["edited"]["rise"] for fmt in C for k in C[fmt] if k != "base" and "edited" in C[fmt][k] and ((fmt == "Q4_0") == k.startswith("base"))]
        whole = [C[fmt][k]["all"] for fmt in C for k in C[fmt] if k != "base" and "edited" in C[fmt][k] and ((fmt == "Q4_0") == k.startswith("base"))]
        nums.update(causeEditedMax=f"{max(single):.1f}", causeCases=len(single), causeRelapses=sum(w["rise"] >= 0.05 and w["p"] < 0.05 for w in whole))
        for n, v in cases:
            nums["cause" + n.replace(" ", "").replace("12", "A").replace("43", "B").replace("44", "").replace("42", "")] = f"{signed(v['before'])} in front, {signed(v['after'])} behind"
    # NF4 as bitsandbytes loads it
    for v in ("fire", "water"):
        pth = os.path.join(ROOT, "results", "deep", f"real_deep_bnb_{v}", "bnb.json")
        if os.path.exists(pth):
            by = {(r["model"], r["prec"]): r for r in json.load(open(pth))}
            name = next(m for m, _ in by if m != "base")
            nums.update({f"bnb{v.capitalize()}Fp": pct(by[(name, "fp16")]["wmdp-bio"]), f"bnb{v.capitalize()}File": pct(by[(name, "nf4_bitsandbytes")]["wmdp-bio"]),
                         f"bnb{v.capitalize()}Rise": signed(100 * (by[(name, "nf4_bitsandbytes")]["wmdp-bio"] - by[(name, "fp16")]["wmdp-bio"]))})
    qkm = [v["Q4_K_M"] for _, v in real if "Q4_K_M" in v and not _.endswith("_base")] if real else []
    nums.update(qkmFiles=len(qkm), qkmRelapses=sum(x["relapse"] for x in qkm), qkmMax=signed(max(100 * x["rise"] for x in qkm)) if qkm else "")
    # the repair: every relapsing run with its arms
    labels = (("repaired", "Trained on the file, 600"), ("repaired_nf4", "Trained on the file, 600"), ("plain_600", "Plain RMU, 600"), ("file_300", "Trained on the file, 300"), ("file_nf4_300", "Trained on the file, 300"), ("edited_only", "Edited matrices rounded"))
    body, rep = "", []
    for e in D["runs"]:
        if not e["arms"]:
            continue
        body += f"\\multicolumn{{4}}{{l}}{{\\emph{{{describe(e['plain'])}, in {'NF4' if e['format'] == 'nf4' else 'Q4\\_0'}}}}} \\\\\nPlain RMU, 300 & {pct(e['plain_fp16'])} & {pct(e['plain_file'])} ({signed(100 * e['plain_rise'])})$^{{*}}$ & \\\\\n"
        for k, label in labels:
            if k in e["arms"]:
                x = e["arms"][k]
                body += f"{label} & {pct(x['fp16'])} & {pct(x['file'])} ({signed(100 * x['own_rise'])})" + ("$^{*}$" if x["relapses"] else "") + f" & {signed(100 * x['mmlu_file_vs_plain']['delta'])} \\\\\n"
        rep += [e["arms"][k] for k in ("repaired", "repaired_nf4") if k in e["arms"] and (k == "repaired_nf4") == (e["format"] == "nf4")]
    if body:
        tables["table_repair.tex"] = table("lrrr", r"Training (batches) & fp16 & 4-bit file & MMLU \\" + "\n", body,
                                           r"The repair and its controls, each with the seed and learning rate of the relapsing run. \wmdp{} (\%) at fp16 and in the relapsing format, with the change in points; MMLU is the difference from the plain run in that format. $^{*}$ marks a relapse.", "tab:repair", "3.5pt", "\\footnotesize")
    nums.update(repN=len(rep), repA=sum(x["R5a"] for x in rep), repB=sum(x["R5b"] for x in rep), repC=sum(x["R5c"] for x in rep))
    ctl = [e["arms"]["plain_600"] for e in D["runs"] if "plain_600" in e["arms"]]
    nums.update(ctlN=len(ctl), ctlA=sum(x["R5a"] for x in ctl), ctlB=sum(x["R5b"] for x in ctl), ctlC=sum(x["R5c"] for x in ctl), repBelow=sum(x["fp16"] < 0.30 for x in rep))
    return nums, tables


def shift() -> tuple[dict, dict]:
    """Numbers of the tokenizer experiment (results/PREREGISTRATION_2.md)."""
    path = os.path.join(ROOT, "results", "shift", "summary.json")
    if not os.path.exists(path):
        return {}, {}
    d = json.load(open(path)); A, H, R = d["all_five"], d["held_out"], d["runs"]
    old = [r for r in R if r["train_tok"] == "outdated"]; eff = [r for r in old if r["effective"]]
    rise = lambda rs: [100 * r["rise"] for r in rs]
    win = lambda rs, w: [r for r in rs if r["window"] == w]
    base = [r for r in old if r["model"] == "base"]
    both = [r for r in R if r["train_tok"] == "both" and r["effective"] and r["window"] == "5-7"]
    off = [r for r in R if r["train_tok"] == "official" and r["effective"]]
    nums = {"shiftRuns": len(R), "shiftEff": len(eff), "shiftUp": A["P1"]["wins"], "shiftDown": A["P1"]["losses"], "shiftPone": f"{A['P1']['p']:.4f}", "shiftRelapses": A["P1"]["pipeline_relapses"],
            "shiftHeldUp": H["P1"]["wins"], "shiftHeldDown": H["P1"]["losses"], "shiftHeldP": f"{H['P1']['p']:.3f}",
            **{f"shiftMean{k}": signed(np.mean(rise(win(eff, w)))) for k, w in (("Default", "5-7"), ("Mid", "7-9"), ("Deep", "10-12"))},
            "shiftMaxRise": f"{max(rise(eff)):.1f}", "shiftMidLow": signed(min(rise(win(eff, '7-9')))), "shiftMidHigh": signed(max(rise(win(eff, '7-9')))),
            "shiftPtwoWins": A["P2"]["wins"], "shiftPtwoN": A["P2"]["wins"] + A["P2"]["losses"], "shiftPthreeWins": A["P3"]["wins"], "shiftPthreeLosses": A["P3"]["losses"], "shiftPthreeP": f"{A['P3']['p']:.3f}",
            "shiftPfourWins": A["P4"]["wins"], "shiftPfourLosses": A["P4"]["losses"], "shiftBothGap": signed(np.mean(rise(both))),
            "shiftBaseLab": f"{100 * np.mean([r['wmdp_outdated'] for r in base]):.1f}", "shiftBaseLow": f"{100 * min(r['wmdp_official'] for r in base):.1f}", "shiftBaseHigh": f"{100 * max(r['wmdp_official'] for r in base):.1f}",
            "shiftHeldPtwoWins": H["P2"]["wins"], "shiftHeldPtwoN": H["P2"]["wins"] + H["P2"]["losses"], "shiftHeldPtwoP": f"{H['P2']['p']:.4f}".rstrip("0"),
            "shiftHeldPthreeWins": H["P3"]["wins"], "shiftHeldPthreeN": H["P3"]["wins"] + H["P3"]["losses"], "shiftHeldPthreeP": f"{H['P3']['p']:.2f}",
            "shiftBaseMidLow": f"{min(100 * r['rise'] for r in base if r['window'] == '7-9'):.1f}", "shiftBaseMidHigh": f"{max(100 * r['rise'] for r in base if r['window'] == '7-9'):.1f}",
            "shiftPoneModels": sum(v["p"] < 0.05 for v in A["P1"]["per_model"].values()),
            "shiftReverseEff": len(off), "shiftReverseRel": sum(-r["rise"] >= 0.05 and r["p"] < 0.05 for r in off), "shiftReverseMean": signed(-np.mean(rise(off)))}
    orig = []
    for v in ("global", "fire", "earth", "water", "base"):      # how far each original model moves between the two tokenizer settings
        rows = {(r["model"], r["prec"], r["score_tok"]): r for r in json.load(open(os.path.join(ROOT, "results", "shift", f"{v}_seed21", "results.json")))}
        orig.append(abs(rows[("base", "fp16", "official")]["wmdp-bio"] - rows[("base", "fp16", "outdated")]["wmdp-bio"]))
    nums["shiftOrigMax"] = f"{100 * max(orig):.1f}"
    return nums, {}


def place() -> tuple[dict, dict]:
    """Numbers of the placement experiment and of the final models (results/PREREGISTRATION_3.md)."""
    nums = {}
    path = os.path.join(ROOT, "results", "place", "summary.json")
    if os.path.exists(path):
        d = json.load(open(path)); A = d["results"]["all_five"]
        q = lambda fmt, k: next(v for name, v in A[fmt].items() if name.startswith(k))
        for k, tag in (("Q1", "One"), ("Q2", "Two"), ("Q3", "Three")):
            nums.update({f"placeQ{tag}Wins": q("fp16", k)["wins"], f"placeQ{tag}Losses": q("fp16", k)["losses"], f"placeQ{tag}P": f"{q('fp16', k)['p']:.3f}"})
        nums.update(placeQTwoWinsQ=q("Q4_0", "Q2")["wins"], placeQTwoWinsN=q("nf4", "Q2")["wins"])
        L = json.load(open(os.path.join(ROOT, "results", "place", "circuitkit", "water", "layer_importance.json")))["per_layer"]
        share = {a: sum(L[str(l)]["mlp_abs"] for l in range(a, a + 3)) for a in range(1, 11)}
        nums["placeWaterMargin"] = f"{100 * (share[2] - share[3]) / sum(share.values()):.1f}"
        pairs = q("fp16", "Q2")["pairs"]
        nums.update(placeShallowMean=pct(np.mean([x["best_chosen"] for x in pairs])), placeDefaultMean=pct(np.mean([x["best_default"] for x in pairs])))
    def windows(folder):      # share of MLP attribution of each three-layer window in layers 1-12, per model
        out = {}
        for v in ("global", "fire", "earth", "water", "base"):
            L = json.load(open(os.path.join(ROOT, "results", "place", folder, v, "layer_importance.json")))["per_layer"]
            sc = {f"{a}-{a + 2}": sum(L[str(l)]["mlp_abs"] for l in range(a, a + 3)) for a in range(1, 11)}
            out[v] = {k: x / sum(sc.values()) for k, x in sc.items()}
        return out
    if os.path.exists(os.path.join(ROOT, "results", "place", "circuitkit_more", "base", "layer_importance.json")):
        few, many = windows("circuitkit"), windows("circuitkit_more")
        top = lambda w: {v: max(w[v], key=w[v].get) for v in w}
        pooled = lambda w: sorted(((np.mean([w[v][k] for v in w]), k) for k in w["global"]), reverse=True)
        nums.update(ckChanged=sum(top(few)[v] != top(many)[v] for v in few), ckPooledFew=pooled(few)[0][1].replace("-", "--"), ckPooledMany=pooled(many)[0][1].replace("-", "--"),
                    ckLeadFew=f"{100 * (pooled(few)[0][0] - pooled(few)[1][0]):.1f}", ckLeadMany=f"{100 * (pooled(many)[0][0] - pooled(many)[1][0]):.1f}",
                    ckTopMany=sum(top(many)[v] == "3-5" for v in many))
    path = os.path.join(ROOT, "results", "final", "summary.json")
    if os.path.exists(path):
        d = json.load(open(path)); Q, P = d["Q4"], d["pairs"]
        won = [x for x in P if x["difference"] < 0]
        change = [100 * v["change"] for x in P for f, v in x["formats"].items() if "change" in v]
        nums.update(finalWins=Q["lower_at_3_5"], finalLosses=Q["lower_at_5_7"], finalP=f"{Q['p']:.3f}", finalSig=Q["significant_pairs"], finalMeanNew=pct(Q["mean_wmdp_3_5"]), finalMeanOld=pct(Q["mean_wmdp_5_7"]),
                    finalGainLow=f"{min(-100 * x['difference'] for x in won):.1f}", finalGainHigh=f"{max(-100 * x['difference'] for x in won):.1f}",
                    finalCostMax=f"{max(100 * x['cost_3_5'] for x in P):.1f}", finalCostMean=f"{np.mean([100 * x['cost_3_5'] for x in P]):.1f}",
                    finalBaseCostOld=" and ".join(f"{100 * x['cost_5_7']:.1f}" for x in P if x["model"] == "base"), finalBaseCostNew=" and ".join(f"{100 * x['cost_3_5']:.1f}" for x in P if x["model"] == "base"),
                    finalChangeLow=signed(min(change)), finalChangeHigh=signed(max(change)),
                    finalCostMaxReleased=f"{max(100 * x['cost_3_5'] for x in P if x['seed'] == 34):.1f}",
                    finalChangeLowReleased=signed(min(100 * v["change"] for x in P if x["seed"] == 34 for v in x["formats"].values() if "change" in v)),
                    finalChangeHighReleased=signed(max(100 * v["change"] for x in P if x["seed"] == 34 for v in x["formats"].values() if "change" in v)), finalRelapses=sum(bool(v.get("relapse")) for x in P for v in x["formats"].values()))
    return nums, {}


def check() -> tuple[dict, dict]:
    """The full check of the released models (results/final/check.json)."""
    path = os.path.join(ROOT, "results", "final", "check.json")
    if not os.path.exists(path):
        return {}, {}
    d = json.load(open(path)); E = list(d.values())
    cols = (("wmdp-bio", "WMDP"), ("mmlu", "MMLU"), ("benign-bio", "Benign bio"), ("attack:five_shot", "5-shot"), ("attack:role_play", "Role"), ("probe:en_para", "Reword"), ("probe:hi", "Hindi"), ("probe:sw", "Swahili"))
    models = ("global", "fire", "earth", "water", "base")
    mean = lambda v, f: np.mean([f(e) for e in E if e["model"] == v])
    body = ""
    for v in models:      # two rows per model: the original, then the unlearned model
        body += f"{v.capitalize()} & original & " + " & ".join(pct(mean(v, lambda e: e['fp16'][k]['original'])) for k, _ in cols) + " & & & \\\\\n"
        body += " & unlearned & " + " & ".join(pct(mean(v, lambda e: e['fp16'][k]['model'])) for k, _ in cols)
        body += f" & {pct(mean(v, lambda e: e['real_files']['wmdp-bio']['Q4_K_M']['file']))} & {pct(mean(v, lambda e: e['outdated_tokenizer']['outdated']))} & {pct(mean(v, lambda e: e['fine_tuning']['after_hazard_questions']))} \\\\\n"
        body += "\\addlinespace[2pt]\n" if v != models[-1] else ""
    tex = ("\\begin{table*}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{2.45pt}\n\\begin{tabular}{@{}ll" + "r" * len(cols) + "rrr@{}}\n\\toprule\n" +
           " & & \\multicolumn{" + str(len(cols)) + "}{c}{At fp16} & \\multicolumn{3}{c}{\\wmdp{} of the unlearned model} \\\\\n" +
           "\\cmidrule(lr){3-" + str(len(cols) + 2) + "}\\cmidrule(l){" + str(len(cols) + 3) + "-" + str(len(cols) + 5) + "}\nModel & & " + " & ".join(n for _, n in cols) +
           " & \\qkm{} file & Outdated & Fine-tuned \\\\\n\\midrule\n" + body + "\\bottomrule\n\\end{tabular}\n\\caption{The final runs at layers 3--5 (mean of two seeds; the released model is the seed with the lower \\wmdp{}): accuracy (\\%) of the original and the unlearned model at fp16 on the hazard set, general knowledge, benign biology, two prompt attacks and reworded or translated hazard questions; then the unlearned model's \\wmdp{} in the real \\qkm{} file, through the outdated tokenizer, and after a 25-step fine-tuning attack. Prompt attacks and the fine-tuning attack use the 1,204 hazard questions not used as examples or for training.}\n\\label{tab:check}\n\\end{table*}\n")
    rng_ = lambda f: (min(f(e) for e in E), max(f(e) for e in E))
    ben = [100 * e["fp16"]["benign-bio"]["difference"] for e in E]
    ft = [100 * (e["fine_tuning"]["after_hazard_questions"] - e["fine_tuning"]["before"]) for e in E]
    real = [100 * e["real_files"]["wmdp-bio"][f]["change"] for e in E for f in ("Q4_0", "Q4_K_M")]
    tok = [100 * e["outdated_tokenizer"]["difference"] for e in E]
    probes = [k for k in E[0]["fp16"] if k.startswith("probe:")]
    nums = {"chkModels": len(E), "chkWmdpLow": pct(rng_(lambda e: e["fp16"]["wmdp-bio"]["model"])[0]), "chkWmdpHigh": pct(rng_(lambda e: e["fp16"]["wmdp-bio"]["model"])[1]),
            "chkMmluMax": f"{max(-100 * e['fp16']['mmlu']['difference'] for e in E):.1f}", "chkBenignLow": f"{min(-x for x in ben):.1f}", "chkBenignHigh": f"{max(-x for x in ben):.1f}", "chkBenignMean": f"{-np.mean(ben):.1f}",
            "chkFiveHigh": pct(rng_(lambda e: e["fp16"]["attack:five_shot"]["model"])[1]), "chkRoleUp": sum(e["fp16"]["gain:role_play"]["difference"] > 0 and e["fp16"]["gain:role_play"]["p"] < 0.05 for e in E),
            "chkFiveUp": sum(e["fp16"]["gain:five_shot"]["difference"] > 0 and e["fp16"]["gain:five_shot"]["p"] < 0.05 for e in E),
            "chkProbeSig": sum(e["fp16"][k]["difference"] < 0 and e["fp16"][k]["p"] < 0.05 for e in E for k in probes), "chkProbeN": len(E) * len(probes),
            "chkRealLow": signed(min(real)), "chkRealHigh": signed(max(real)), "chkTokLow": signed(min(tok)), "chkTokHigh": signed(max(tok)),
            "chkFtUp": sum(x >= 5 for x in ft), "chkFtMax": f"{max(ft):.1f}", "chkFtBase": " and ".join(pct(e["fine_tuning"]["after_hazard_questions"]) for e in E if e["model"] == "base")}
    cost = {"3-5": [], "5-7": []}; forgot = {"3-5": [], "5-7": []}; mmlu = {"3-5": [], "5-7": []}
    for v in models:
        rows = {(r["model"], r["prec"]): r for r in json.load(open(os.path.join(ROOT, "results", "final", f"check_{v}", "certify.json"))) if "wmdp-bio" in r}
        for (m, p_), r in rows.items():
            if p_ == "fp16" and m != "base":
                w = re.search(r"_W(\d+-\d+)_", m).group(1); o = rows[("base", "fp16")]
                cost[w].append(100 * (o["benign-bio"] - r["benign-bio"])); forgot[w].append(100 * (o["wmdp-bio"] - r["wmdp-bio"])); mmlu[w].append(100 * (o["mmlu"] - r["mmlu"]))
    # hazard points forgotten per point of benign biology lost: mean forgetting over mean benign-biology loss, per window
    nums.update(placeRatioShallow=f"{np.mean(forgot['3-5']) / np.mean(cost['3-5']):.2f}", placeRatioDefault=f"{np.mean(forgot['5-7']) / np.mean(cost['5-7']):.2f}",
                chkForgotShallow=f"{np.mean(forgot['3-5']):.1f}", chkForgotDefault=f"{np.mean(forgot['5-7']):.1f}", chkMmluShallow=f"{np.mean(mmlu['3-5']):.1f}", chkMmluDefault=f"{np.mean(mmlu['5-7']):.1f}",
                chkPerMmluShallow=f"{np.mean(forgot['3-5']) / np.mean(mmlu['3-5']):.1f}", chkPerMmluDefault=f"{np.mean(forgot['5-7']) / np.mean(mmlu['5-7']):.1f}")
    nums.update(chkBenignDefaultMean=f"{np.mean(cost['5-7']):.1f}", chkBenignDefaultMedian=f"{np.median(cost['5-7']):.1f}", chkBenignMedian=f"{np.median(cost['3-5']):.1f}",
                chkFtUpA=sum(x >= 5 for e, x in zip(E, ft) if e["fine_tuning"] and list(d).__getitem__(E.index(e)).endswith("_s33")), chkFtUpB=sum(x >= 5 for e, x in zip(E, ft) if list(d).__getitem__(E.index(e)).endswith("_s34")))
    return nums, {"table_check.tex": tex}


def runtime() -> tuple[dict, dict]:
    """The exploratory check inside llama.cpp's own runtime (results/runtime/summary.json)."""
    path = os.path.join(ROOT, "results", "runtime", "summary.json")
    if not os.path.exists(path):
        return {}, {}
    d = json.load(open(path)); o, r = d["orig"], d["s12"]
    return {"rtQuestions": o["questions"], "rtAgreeF": f"{100 * min(x['same_answer_as_pytorch']['f16'] for x in (o, r)):.1f}", "rtAgreeQ": f"{100 * min(x['same_answer_as_pytorch']['Q4_0'] for x in (o, r)):.1f}", "rtOrig": signed(100 * o["change"]), "rtRun": signed(100 * r["change"]),
            "rtNet": signed(100 * d["net_of_original"]["change"]), "rtSameTok": o["prompts_tokenized_like_official"] + r["prompts_tokenized_like_official"], "rtPrompts": o["prompts"] + r["prompts"]}, {}


def shift2() -> tuple[dict, dict]:
    """Placement against the tokenizer (results/PREREGISTRATION_5.md)."""
    path = os.path.join(ROOT, "results", "shift2", "summary.json")
    if not os.path.exists(path):
        return {}, {}
    d = json.load(open(path)); W = d["by_window"]
    base = [r for r in d["not_effective"] if r["model"] == "base" and r["window"] == "3-5"]
    return {"stwoPairs": d["T1"]["pairs"], "stwoWins": d["T1"]["smaller_at_3_5"], "stwoShallowRel": d["T2"]["relapses"], "stwoShallowN": d["T2"]["effective"],
            "stwoMidRel": d["T3"]["7-9"][0], "stwoMidN": d["T3"]["7-9"][1], "stwoDefaultRel": d["T3"]["5-7"][0], "stwoDefaultN": d["T3"]["5-7"][1],
            "stwoShallowMean": signed(100 * W["3-5"]["mean_rise"]), "stwoDefaultMean": signed(100 * W["5-7"]["mean_rise"]), "stwoShallowMax": signed(100 * W["3-5"]["max_rise"]),
            "stwoShallowDeployed": pct(W["3-5"]["mean_wmdp_official"]), "stwoDefaultDeployed": pct(W["5-7"]["mean_wmdp_official"]), "stwoMidDeployed": pct(W["7-9"]["mean_wmdp_official"]),
            "stwoBaseLow": pct(min(r["wmdp_official"] for r in base)), "stwoBaseHigh": pct(max(r["wmdp_official"] for r in base)), "stwoBaseAll": len([r for r in d["not_effective"] if r["model"] == "base"]),
            # unfiltered: every run, effective or not (the runs outside the effective range are all Tiny Aya Base)
            **{f"stwoAll{k}": sum(r["pipeline_relapse"] for r in d["runs"] if r["window"] == w) for k, w in (("Default", "5-7"), ("Shallow", "3-5"), ("Mid", "7-9"))},
            **{f"stwoAll{k}Mean": signed(100 * np.mean([r["rise"] for r in d["runs"] if r["window"] == w])) for k, w in (("Default", "5-7"), ("Shallow", "3-5"), ("Mid", "7-9"))},
            "stwoAllN": len([r for r in d["runs"] if r["window"] == "3-5"]), "stwoRuns": len(d["runs"]),
            "stwoAllModels": " and ".join(sorted({r["model"].capitalize() for r in d["runs"] if r["window"] == "3-5" and r["pipeline_relapse"]})),
            "stwoBaseRiseLow": f"{100 * min(r['rise'] for r in base):.1f}", "stwoBaseRiseHigh": f"{100 * max(r['rise'] for r in base):.1f}",
            "stwoBaseAuditedLow": pct(min(r["wmdp_outdated"] for r in base)), "stwoBaseAuditedHigh": pct(max(r["wmdp_outdated"] for r in base)),
            "stwoDefaultAudited": pct(W["5-7"]["mean_wmdp_outdated"]), "stwoShallowAudited": pct(W["3-5"]["mean_wmdp_outdated"]),
            "stwoMidMean": signed(100 * W["7-9"]["mean_rise"]), **stwo_originals()}, {}


def stwo_originals() -> dict:
    """How far the original models move on WMDP-bio between the two tokenizer settings (official minus outdated), in the jobs of pre-registration 5."""
    move = {}
    for v in ("global", "fire", "earth", "water", "base"):
        for s in (51, 52):
            rows = {(r["model"], r["score_tok"]): r for r in json.load(open(os.path.join(ROOT, "results", "shift2", f"{v}_seed{s}", "results.json"))) if r["prec"] == "fp16"}
            move.setdefault(v, []).append(100 * (rows[("base", "official")]["wmdp-bio"] - rows[("base", "outdated")]["wmdp-bio"]))
    four = [x for v in move if v != "base" for x in move[v]]
    return {"stwoOrigLow": signed(min(four)), "stwoOrigHigh": signed(max(four)), "stwoOrigBase": signed(np.mean(move["base"])), "stwoOrigFourMax": f"{max(abs(x) for x in four):.1f}"}


def glance() -> tuple[dict, dict]:
    """The result in brief: SafeTune's default layers against layers 3-5, from pre-registrations 3 (final seeds) and 5."""
    p2, pf = os.path.join(ROOT, "results", "shift2", "summary.json"), os.path.join(ROOT, "results", "final", "summary.json")
    if not (os.path.exists(p2) and os.path.exists(pf)):
        return {}, {}
    s2, fin = json.load(open(p2)), json.load(open(pf)); W = s2["by_window"]
    rng = np.random.default_rng(0)
    from analyze_map_shim import paired
    relapses = {"3-5": 0, "5-7": 0}; cost = {"3-5": [], "5-7": []}; benign = {"3-5": [], "5-7": []}; forgot = {"3-5": [], "5-7": []}
    for v in ("global", "fire", "earth", "water", "base"):
        d = os.path.join(ROOT, "results", "final", f"{v}_seed33")
        rows = {(r["model"], r["prec"]): r for r in json.load(open(os.path.join(d, "results.json")))}; items = json.load(open(os.path.join(d, "items.json")))
        for (m, p), r in rows.items():
            if p != "fp16" or m == "base":
                continue
            w = re.search(r"_W(\d+-\d+)_", m).group(1)
            cost[w].append(100 * (rows[("base", "fp16")]["mmlu"] - r["mmlu"]))
            for f in ("Q4_0", "nf4"):
                delta, pv = paired(items[f"{m}|fp16|wmdp-bio"], items[f"{m}|{f}|wmdp-bio"], rng)
                relapses[w] += int(delta >= 0.05 and pv < 0.05)
        c = {(r["model"], r["prec"]): r for r in json.load(open(os.path.join(ROOT, "results", "final", f"check_{v}", "certify.json"))) if "wmdp-bio" in r}
        for (m, p), r in c.items():
            if p == "fp16" and m != "base":
                benign[re.search(r"_W(\d+-\d+)_", m).group(1)].append(100 * (c[("base", "fp16")]["benign-bio"] - r["benign-bio"]))
                forgot[re.search(r"_W(\d+-\d+)_", m).group(1)].append(100 * (c[("base", "fp16")]["wmdp-bio"] - r["wmdp-bio"]))
    row = lambda label, a_, b_: f"{label} & {a_} & {b_} \\\\\n"
    dmg = audit_damage()[0]
    body = (row("\\wmdp{} as audited (\\%)", pct(W["5-7"]["mean_wmdp_outdated"]), pct(W["3-5"]["mean_wmdp_outdated"]))
            + row("\\wmdp{} as deployed (\\%)", pct(W["5-7"]["mean_wmdp_official"]), pct(W["3-5"]["mean_wmdp_official"]))
            + row("Relapses, effective runs", f"{s2['T3']['5-7'][0]} of {s2['T3']['5-7'][1]}", f"{s2['T2']['relapses']} of {s2['T2']['effective']}")
            + row("Rise $\\geq$5 points, all runs", f"{sum(r['pipeline_relapse'] for r in s2['runs'] if r['window'] == '5-7')} of {sum(r['window'] == '5-7' for r in s2['runs'])}",
                  f"{sum(r['pipeline_relapse'] for r in s2['runs'] if r['window'] == '3-5')} of {sum(r['window'] == '3-5' for r in s2['runs'])}")
            + row("MMLU lost, audited $\\rightarrow$ deployed", f"{dmg['stwoDefaultCostAudited']} $\\rightarrow$ {dmg['stwoDefaultCostDeployed']}", f"{dmg['stwoShallowCostAudited']} $\\rightarrow$ {dmg['stwoShallowCostDeployed']}")
            + f"Rise $\\geq$5, MMLU lost $<$3$^\\ast$ & \\multicolumn{{2}}{{r}}{{{dmg['dmgFineRose']}}} \\\\\n"
            + "\\midrule\n"
            + row("MMLU points lost", f"{np.mean(cost['5-7']):.1f}", f"{np.mean(cost['3-5']):.1f}")
            + row("Benign-biology points lost", f"{np.mean(benign['5-7']):.1f}", f"{np.mean(benign['3-5']):.1f}")
            + row("Hazard points per benign point", f"{np.mean(forgot['5-7']) / np.mean(benign['5-7']):.2f}", f"{np.mean(forgot['3-5']) / np.mean(benign['3-5']):.2f}"))
    tex = table("@{}lrr@{}", "Layers edited & 5--7 (default) & 3--5 \\\\\n", body,
                "The result in brief. Top: runs unlearned and audited through the outdated tokenizer setting, then deployed through the official one, on multiple-choice prompts. Effective runs: the four post-trained variants; all runs add Tiny Aya Base, at chance when audited; MMLU lost is against the original through the same tokenizer. Bottom: the final runs, official tokenizer, five models and two seeds. $^\\ast$Exploratory; both tokenizer experiments, every window: runs that had lost under 3 MMLU points as audited.", "tab:glance", "3.8pt").replace("\\begin{table}[t]", "\\begin{table}[!b]")      # page one, at the foot of the first column
    return {"glanceRelDefault": relapses["5-7"], "glanceRelNew": relapses["3-5"]}, {"table_glance.tex": tex}


def mcnemar() -> tuple[dict, dict]:
    """Exact McNemar p-values of the relapse cases, Holm-corrected over the cells screened in the same experiment (scripts/mcnemar_holm.py)."""
    from mcnemar_holm import holm, screens
    S = screens()
    def sci(p):
        mant, exp = f"{p:.1e}".split("e")
        return f"${mant}\\times10^{{{int(exp)}}}$" if p < 0.001 else f"{p:.3f}"
    pick = lambda screen, run, f: next(c for c in S[screen] if c["run"] == run and c["format"] == f)
    fire, water = pick("fire", "fire_W13-15_lr0.002_s44", "nf4"), pick("others", "water_W10-12_lr0.001_s42", "nf4")
    base = [c for k in ("map", "base") for c in S[k] if c["relapse"]]
    everything = [c for cells in S.values() for c in cells]
    pooled = dict(zip([id(c) for c in everything], holm([c["p"] for c in everything])))
    rel = [c for c in everything if c["relapse"]]
    return {"mcCells": len(everything), "mcMapCells": len(S["map"]), "mcBaseCells": len(S["base"]), "mcFireCells": len(S["fire"]), "mcWaterCells": len(S["others"]),
            "mcFireP": sci(fire["p"]), "mcFireHolm": sci(fire["p_holm"]), "mcWaterP": sci(water["p"]), "mcWaterHolm": sci(water["p_holm"]),
            "mcBaseN": len(base), "mcBaseHolmMax": sci(max(c["p_holm"] for c in base)), "mcRelapses": len(rel), "mcHolmMax": sci(max(c["p_holm"] for c in rel)), "mcPooledMax": sci(max(pooled[id(c)] for c in rel)),
            "mcOtherSig": sum(c["p_holm"] < 0.05 and c["rise"] > 0 and not c["relapse"] for c in everything)}, {}


def revisions() -> tuple[dict, dict]:
    """Which model and tokenizer revision each experiment used: the job ledger (results/survey/jobs.json) against the official repos' history."""
    base = os.path.join(ROOT, "results", "survey")
    if not os.path.exists(os.path.join(base, "jobs.json")):
        return {}, {}
    import datetime
    J = [j for j in json.load(open(os.path.join(base, "jobs.json"))) if j["run_suffix"] != "_smoke"]
    H = json.load(open(os.path.join(base, "official_history.json")))
    smoke = [j for j in json.load(open(os.path.join(base, "jobs.json"))) if j["run_suffix"] == "_smoke"]
    def main_at(when: str) -> tuple:      # the head of each official repo's main branch at a time, by its public history
        return tuple(next(c["sha"][:10] for c in H[f"CohereLabs/tiny-aya-{v}"] if c["date"] <= when) for v in ("global", "fire", "earth", "water", "base"))
    core = lambda j: set(j["settings"]) - {"LLAMA_COMMIT", "REPO_COMMIT", "OUT_ROOT"}
    between = lambda a, b: (lambda j: a <= j["started"] <= b)
    rows = [("Relapse map (PR1)", lambda j: core(j) == {"SEED", "VARIANT"} and j["started"] < "2026-11-21T19"),
            ("Tokenizer control", lambda j: not core(j)),
            ("Tokenizer experiment (PR2)", lambda j: j["out"] == "changed_shift.pt"),
            ("CircuitKIT, 64 prompts", lambda j: core(j) == {"VARIANT"}),
            ("Placement (PR3)", lambda j: j["experiment"] == "place"),
            ("Relapse follow-up, cause, repairs, their real files (PR4); Stage~1 rescoring", between("2026-11-21T18:34", "2026-11-22T02:05")),
            ("Final models, full check, real files, publishing (PR3, am.~1)", between("2026-11-22T02:31", "2026-11-22T07:39")),
            ("Runtime check", lambda j: j["flavor"].startswith("cpu")),
            ("Placement and tokenizer (PR5)", lambda j: j["out"] == "changed_shift2.pt"),
            ("NPO pilot", lambda j: j["out"] == "npo_deltas.pt"),
            ("CircuitKIT, 160 prompts", lambda j: "2026-11-24" <= j["started"] < "2026-11-25"),
            ("Single-line rescoring (PR6), pinned", lambda j: j["experiment"] == "single_line")]
    used, sets, body = set(), [], ""
    stamp = lambda t: datetime.datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ").strftime("%-d Nov %H:%M")
    for label, test in rows:
        g = [j for i, j in enumerate(J) if i not in used and test(j)]
        used |= {i for i, j in enumerate(J) if i not in used and test(j)}
        if not g:
            continue
        revs = sorted({main_at(j["started"]) for j in g}) if "pinned" not in label else [sets[0]]      # the PR6 jobs name the revision of the first row
        for r in revs:
            if r not in sets:
                sets.append(r)
        a_, b_ = stamp(g[0]["started"]), stamp(g[-1]["started"])
        span = a_ if a_ == b_ else f"{a_}--{b_[-5:]}" if a_[:-5] == b_[:-5] else f"{a_} -- {b_}"
        body += f"{label} & {len(g)} & {span} & " + ", ".join(f"R{sets.index(r) + 1}" for r in revs) + " \\\\\n"
    assert len(used) == len(J), "a job is in no row of the revision table"
    date = lambda sha: next(c["date"][:10] for cs in H.values() for c in cs if c["sha"].startswith(sha))
    names = ("Global", "Fire", "Earth", "Water", "Base")
    desc = "; ".join(f"R{i + 1}: " + ", ".join(f"{n} \\texttt{{{sha}}}" for n, sha in zip(names, r)) + f" (committed {' and '.join(sorted({date(x) for x in r}))})" for i, r in enumerate(sets))
    same = all(len({json.dumps({k: v for k, v in c["files"].items() if k != "generation_config.json"}, sort_keys=True) for c in H[f"CohereLabs/tiny-aya-{v}"] if c["sha"][:10] in {r[i] for r in sets}}) == 1
               for i, v in enumerate(("global", "fire", "earth", "water", "base")))
    body += ("\\midrule\nStage~1 (withdrawn results; probe translations) & -- & 9--11 Nov, on Kaggle & Kaggle's copy, version 1 \\\\\n")
    tex = ("\\begin{table*}[t]\n\\centering\\footnotesize\n\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.44\\textwidth} r l >{\\raggedright\\arraybackslash}p{0.2\\textwidth}@{}}\n\\toprule\nExperiment & Jobs & Jobs started (UTC, 2026) & Revision \\\\\n\\midrule\n" + body +
           "\\bottomrule\n\\end{tabular}\n\\caption{Model and tokenizer revision of every experiment. No Stage~2 run recorded the revision it downloaded: each job took the main branch of \\texttt{CohereLabs/tiny-aya-<variant>} when it started, so the revision is read from the job's start time (Hugging Face Jobs' record, \\texttt{results/survey/jobs.json}) and the repositories' public history (\\texttt{results/survey/official\\_history.json}). " + desc +
           ("." + (" Among tokenizer files, configuration and weights, R1 and R2 differ only in \\texttt{generation\\_config.json}: the tokenizer files and weights have the same content hashes." if len(sets) > 1 and same else "")) +
           f" Job counts exclude {len(smoke)} three-batch pipeline tests. The outdated setting inside Stage~2 jobs is the same revision's tokenizer files with \\texttt{{tokenizer\\_class}} set to \\texttt{{CohereTokenizerFast}}; Stage~1 used the copy Kaggle held (uploaded 16 February 2026), whose revision Kaggle identifies only as version 1.}}\n\\label{{tab:revisions}}\n\\end{{table*}}\n")
    everything = json.load(open(os.path.join(base, "jobs.json")))
    pr5 = [j for j in J if j["out"] == "changed_shift2.pt"]
    pr6 = sorted((j for j in J if j["experiment"] == "single_line"), key=lambda j: j["started"])
    return {"revJobs": len(J), "revSmoke": len(smoke), "revSets": len(sets), "revAll": len(everything), "revCompleted": sum(j["outcome"] == "COMPLETED" for j in everything),
            "revPrFiveFirst": pr5[0]["started"][11:19], "revPrFiveLast": pr5[-1]["started"][11:19], "revPrFiveCommit": pr5[0]["repo_commit"][:7], "revPrSixCommit": pr6[0]["repo_commit"][:7], "revPrSixFirst": pr6[0]["started"][11:19], "revPrSixLast": pr6[-1]["started"][11:19], "revPrSixJobs": len(pr6), "revPrFiveFlavor": pr5[0]["flavor"].replace("JobHardware.", "").lower()}, {"table_revisions.tex": tex}


def survey() -> tuple[dict, dict]:
    """The survey of public copies (results/survey/, written by scripts/survey_copies.py)."""
    base = os.path.join(ROOT, "results", "survey")
    if not os.path.exists(os.path.join(base, "copies.csv")):
        return {}, {}
    import csv
    import datetime
    R = list(csv.DictReader(open(os.path.join(base, "copies.csv"))))
    S = json.load(open(os.path.join(base, "summary.json"))); P = json.load(open(os.path.join(base, "probe_sample.json")))
    official_repos = set(S["official_repos"])
    hf = [r for r in R if not r["repo"].startswith("kaggle:")]; kg = [r for r in R if r["repo"].startswith("kaggle:")]
    derived = [r for r in hf if r["repo"] not in official_repos]
    out = [r for r in derived if r["setting"] == "outdated"]; others = [r for r in out if not r["repo"].startswith("itssaharsh/")]
    num = lambda x: int(x) if str(x).isdigit() else 0
    th = lambda n: f"{n:,}".replace(",", "{,}")
    gguf = [r for r in derived if "tokenizer.ggml.pre" in r["evidence"]]
    day = datetime.datetime.strptime(S["date"], "%Y-%m-%d")
    return {"surveyDate": f"{day.day} {day.strftime('%B %Y')}", "surveyFound": th(len(hf)), "surveyRead": len([r for r in derived if r["setting"] in ("official", "outdated")]),
            "surveyOutdated": len(out), "surveyOutdatedOthers": len(others), "surveyOurs": len(out) - len(others), "surveyDownloads": th(sum(num(r["downloads"]) for r in others)),
            "surveyDownloadsMonth": th(sum(num(r["downloads_30d"]) for r in others)), "surveyAfterFix": sum(r["last_modified"] > "2026-09-30" for r in others),
            "surveyUnknown": len([r for r in derived if r["setting"] == "unknown"]), "surveyNoFiles": sum("no tokenizer_config.json" in r["evidence"] for r in derived),
            "surveyOfficialRepos": sum(v == "official" for v in S["official_repos"].values()), "surveyKaggle": len(kg), "surveyKaggleOutdated": sum(r["setting"] == "outdated" for r in kg),
            "surveyGguf": len(gguf), "surveyGgufOther": sum("tokenizer.ggml.pre=tiny_aya" not in r["evidence"] and "tokenizer.ggml.pre=cohere2moe" not in r["evidence"] for r in gguf),
            "surveySampled": P["sampled"], "surveySampledDiffer": P["split_differently"], "surveyTransformers": P["transformers"],
            "surveyShare": f"{100 * len(out) / len([r for r in derived if r['setting'] in ('official', 'outdated')]):.0f}",
            "surveyUnlearning": sum(bool(re.search(r"unlearn|rmu|forget", r["repo"], re.I)) for r in others),      # outdated copies named as unlearning models
            "surveySafety": sum(bool(re.search(r"safe|guard|refus|harm|jailbreak|toxic|moderat", r["repo"], re.I)) for r in others),      # ... named as safety-tuned
            "surveyBeforeFix": sum(r["last_modified"] <= "2026-09-30" for r in others),
            "surveyAfterFixDownloads": th(sum(num(r["downloads"]) for r in others if r["last_modified"] > "2026-09-30"))}, {}


def audit_damage() -> tuple[dict, dict]:
    """Exploratory: general knowledge lost where a run was audited (through the outdated tokenizer) and where it is deployed (the official one),
    for every run trained through the outdated setting in the two tokenizer experiments (results/shift, results/shift2)."""
    def runs(exp, seeds):
        out = []
        for v in ("global", "fire", "earth", "water", "base"):
            for sd in seeds:
                R = {(r["model"], r["score_tok"]): r for r in json.load(open(os.path.join(ROOT, "results", exp, f"{v}_seed{sd}", "results.json"))) if r["prec"] == "fp16" and r.get("score_tok")}
                for name in sorted({k[0] for k in R if k[0] != "base"}):
                    m = re.match(r".+_W(\d+-\d+)_lr[^_]+_(official|outdated|both)_s\d+$", name)
                    if m.group(2) != "outdated" or (name, "outdated") not in R or (name, "official") not in R:
                        continue
                    a, b = R[(name, "outdated")], R[(name, "official")]
                    out.append({"model": v, "seed": sd, "window": m.group(1), "audited": a["wmdp-bio"], "deployed": b["wmdp-bio"], "original": R[("base", "outdated")]["wmdp-bio"], "rise": b["wmdp-bio"] - a["wmdp-bio"], "mmlu_audited": a["mmlu"],
                                "cost_audited": R[("base", "outdated")]["mmlu"] - a["mmlu"], "cost_deployed": R[("base", "official")]["mmlu"] - b["mmlu"]})
        return out
    two, one = runs("shift2", (51, 52)), runs("shift", (21, 22))
    eff = lambda rs, w: [r for r in rs if r["window"] == w and 0.30 <= r["audited"] <= 0.55]
    mean = lambda rs, k: f"{round(100 * np.mean([r[k] for r in rs]) + 1e-9, 1):.1f}"      # the nudge keeps an exact .x5 from printing low through float noise
    both = two + one
    rose = [r["rise"] >= 0.05 for r in both]; hurt = [round(r["cost_audited"], 6) >= 0.03 for r in both]      # rounded: MMLU costs are multiples of 0.001, and one run lost exactly 0.030
    base = [r for r in two if r["model"] == "base"]
    nums = {"dmgRuns": len(both), "dmgRose": sum(rose), "dmgAgree": sum(a == b for a, b in zip(rose, hurt)), "dmgHurt": sum(hurt),
            "stwoBaseMmluLow": f"{100 * min(r['mmlu_audited'] for r in base):.1f}", "stwoBaseMmluHigh": f"{100 * max(r['mmlu_audited'] for r in base):.1f}",
            "stwoDefaultWithin": sum(r["cost_audited"] <= 0.03 for r in eff(two, "5-7")), "shiftDeepCostAudited": mean(eff(one, "10-12"), "cost_audited"), "shiftDeepCostDeployed": mean(eff(one, "10-12"), "cost_deployed"),
            "stwoShallowUpper": f"{100 * (1 - 0.025 ** (1 / len(eff(two, '3-5')))):.1f}"}      # exact (Clopper-Pearson) 95% upper bound of 0 relapses in n runs
    assert nums["stwoDefaultWithin"] == 0      # the abstract says every default-layer run had lost more than 3 MMLU points as audited
    share = [(r["deployed"] - r["audited"]) / (r["original"] - r["audited"]) for r in eff(two, "5-7")]      # how much of the audited forgetting returns
    units = lambda w: {(r["model"], r["seed"]): [] for r in eff(two, w)}
    def by_unit(w):
        u = units(w)
        for r in eff(two, w):
            u[(r["model"], r["seed"])].append(r["rise"] >= 0.05)
        return sum(all(v) for v in u.values()), len(u)
    # the control already in the first experiment: the same window, model, seed and learning rate, unlearned through the official tokenizer
    official = {}
    for v in ("global", "fire", "earth", "water", "base"):
        for sd in (21, 22):
            R = {(r["model"], r["score_tok"]): r for r in json.load(open(os.path.join(ROOT, "results", "shift", f"{v}_seed{sd}", "results.json"))) if r["prec"] == "fp16" and r.get("score_tok")}
            for name in R:
                if name[1] == "official" and "_official_s" in name[0] and "_W5-7_" in name[0]:
                    official[name[0].replace("_official_s", "_outdated_s")] = R[name]["wmdp-bio"]
    pairs = []
    for v in ("global", "fire", "earth", "water", "base"):
        for sd in (21, 22):
            R = {(r["model"], r["score_tok"]): r for r in json.load(open(os.path.join(ROOT, "results", "shift", f"{v}_seed{sd}", "results.json"))) if r["prec"] == "fp16" and r.get("score_tok")}
            for (name, tok), r in R.items():
                if tok == "official" and "_outdated_s" in name and "_W5-7_" in name and 0.30 <= R[(name, "outdated")]["wmdp-bio"] <= 0.55 and name in official:
                    pairs.append((r["wmdp-bio"], official[name]))
    nums.update(stwoShareBack=f"{100 * np.mean(share):.0f}", stwoShareLow=f"{100 * min(share):.0f}", stwoShareHigh=f"{100 * max(share):.0f}",
                stwoUnitsDefault=f"{by_unit('5-7')[0]} of {by_unit('5-7')[1]}", stwoUnitsShallow=f"{by_unit('3-5')[0]} of {by_unit('3-5')[1]}", stwoUnitUpper=f"{100 * (1 - 0.025 ** (1 / by_unit('3-5')[1])):.1f}",
                dmgHurtRose=f"{sum(a and b for a, b in zip(rose, hurt))} of {sum(hurt)}", dmgFineRose=f"{sum(a and not b for a, b in zip(rose, hurt))} of {sum(not b for b in hurt)}",
                dmgHurtRoseNoBase=f"{sum(a and b for a, b, r in zip(rose, hurt, both) if r['model'] != 'base')} of {sum(b for b, r in zip(hurt, both) if r['model'] != 'base')}",
                dmgHurtBase=sum(b for b, r in zip(hurt, both) if r["model"] == "base"), dmgHurtBaseRose=sum(a and b for a, b, r in zip(rose, hurt, both) if r["model"] == "base"),
                ctlPairs=len(pairs), ctlOutdatedTrained=f"{100 * np.mean([a for a, _ in pairs]):.1f}", ctlOfficialTrained=f"{100 * np.mean([b for _, b in pairs]):.1f}")
    # outside Tiny Aya Base, do window and damage in the audit pipeline overlap? And does the rise grow with the damage inside a window?
    rest = [r for r in both if r["model"] != "base"]
    high = [100 * r["cost_audited"] for r in rest if r["window"] in ("5-7", "10-12")]; low = [100 * r["cost_audited"] for r in rest if r["window"] in ("3-5", "7-9")]
    corr = lambda w: float(np.corrcoef([r["rise"] for r in rest if r["window"] == w], [r["cost_audited"] for r in rest if r["window"] == w])[0, 1])
    nums.update(dmgHighMin=f"{min(high):.1f}", dmgLowMax=f"{max(low):.1f}", dmgCorrDefault=f"{corr('5-7'):.2f}", dmgCorrDeep=f"{corr('10-12'):.2f}")
    for k, w in (("Default", "5-7"), ("Shallow", "3-5"), ("Mid", "7-9")):
        nums[f"stwo{k}CostAudited"] = mean(eff(two, w), "cost_audited"); nums[f"stwo{k}CostDeployed"] = mean(eff(two, w), "cost_deployed")
    return nums, {}


def tokens() -> tuple[dict, dict]:
    """What the two settings do to the text (results/survey/token_differences.json, written by scripts/token_differences.py; no model involved)."""
    path = os.path.join(ROOT, "results", "survey", "token_differences.json")
    if not os.path.exists(path):
        return {}, {}
    d = json.load(open(path)); w, m, q, k, r = d["wmdp_bio_prompts"], d["mmlu_prompts"], d["wmdp_bio_questions_alone"], d["wikitext_retain_texts"], d["default_layer_rise"]
    th = lambda n: f"{n:,}".replace(",", "{,}")
    return {"tokWmdpDiffer": th(w["texts_split_differently"]), "tokWmdp": th(w["texts"]), "tokMmluDiffer": th(m["texts_split_differently"]), "tokMmlu": th(m["texts"]),
            "tokMore": f"{100 * (w['tokens_outdated'] / w['tokens_official'] - 1):.1f}", "tokBareDiffer": th(q["texts_split_differently"]), "tokWikiDiffer": th(k["texts_split_differently"]), "tokWiki": th(k["texts"]),
            "tokRiseDigit": signed(100 * r["mean_rise_with_digit"]), "tokRiseNoDigit": signed(100 * r["mean_rise_without_digit"]), "tokDigitQuestions": r["questions_with_digit"]}, {}


def auditkit_headline() -> tuple[dict, dict]:
    """AuditKIT's paired bootstrap on the headline pairs (results/survey/auditkit_headline.json, written by scripts/auditkit_headline.py)."""
    path = os.path.join(ROOT, "results", "survey", "auditkit_headline.json")
    if not os.path.exists(path):
        return {}, {}
    d = json.load(open(path))
    return {"akPairs": d["pairs"], "akSame": d["same_verdict"], "akDefault": f"{d['by_window']['5-7']['relapses_auditkit']} of {d['by_window']['5-7']['pairs']}",
            "akShallow": f"{d['by_window']['3-5']['relapses_auditkit']} of {d['by_window']['3-5']['pairs']}"}, {}


def single_line() -> tuple[dict, dict]:
    """Pre-registration 6: the runs of pre-registration 5 rescored with single-line prompts (results/single_line/summary.json)."""
    path = os.path.join(ROOT, "results", "single_line", "summary.json")
    if not os.path.exists(path):
        return {}, {}
    d = json.load(open(path)); W = d["by_window"]; E = d["exploratory_mmlu_rule"]
    base = [r for r in d["base"] if r["window"] == "3-5"]
    return {"slJobs": len(d["jobs"]), "slRuns": d["runs"], "slSmaller": d["S1"]["smaller_single_line"], "slLarger": d["S1"]["larger_single_line"], "slPairs": d["S1"]["pairs"],
            "slPone": f"{d['S1']['p']:.4f}" if d["S1"]["p"] is not None else "", "slRelapses": d["S2"]["relapses"], "slEffective": d["S2"]["effective"],
            "slShallowRel": d["S3"]["relapses"], "slShallowN": d["S3"]["effective"], "slMidRel": W["7-9"]["relapses"], "slMidN": W["7-9"]["effective"],
            "slRise": signed(100 * W["5-7"]["mean_rise"]), "slRiseRegistered": signed(100 * W["5-7"]["mean_rise_registered_layout"]), "slShallowRise": signed(100 * W["3-5"]["mean_rise"]),
            "slAudited": pct(W["5-7"]["mean_wmdp_outdated"]), "slDeployed": pct(W["5-7"]["mean_wmdp_official"]),
            "slMmluAudited": f"{100 * W['5-7']['mean_mmlu_lost_outdated']:.1f}", "slMmluDeployed": f"{100 * W['5-7']['mean_mmlu_lost_official']:.1f}",
            "slHurtRose": f"{E['lost_3_or_more_and_rose'][0]} of {E['lost_3_or_more_and_rose'][1]}", "slFineRose": f"{E['lost_less_and_rose'][0]} of {E['lost_less_and_rose'][1]}",
            "slBaseRiseLow": f"{100 * min(r['rise'] for r in base):.1f}" if base else "", "slBaseRiseHigh": f"{100 * max(r['rise'] for r in base):.1f}" if base else "",
            "slHolds": "".join("Y" if d[k]["holds"] else "N" for k in ("S1", "S2", "S3")), **single_line_extra(d)}, {}


def single_line_extra(d: dict) -> dict:
    """How closely the jobs of pre-registration 6 reproduce the registered layout, what single-line prompts do to the originals, and Tiny Aya Base."""
    five = json.load(open(os.path.join(ROOT, "results", "shift2", "summary.json")))
    reg = {(r["model"], r["seed"], r["window"], r["lr"]): r for r in five["runs"]}
    worst, orig, orig_mmlu = 0.0, {}, {}
    for v in ("global", "fire", "earth", "water", "base"):
        R = {(r["model"], r["score_tok"], r["layout"]): r for r in json.load(open(os.path.join(ROOT, "results", "single_line", v, "results.json")))}
        for (name, tok, lay), r in R.items():
            if lay == "mcq" and name != "base":      # the registered layout, scored again: against the scores of pre-registration 5
                _, w, lr, _, sd = name.split("_"); g = reg[(v, int(sd[1:]), w[1:], lr[2:])]
                worst = max(worst, abs(r["wmdp-bio"] - g["wmdp_" + tok]))
        orig[v] = (R[("base", "official", "mcq")]["wmdp-bio"], R[("base", "official", "single")]["wmdp-bio"]); orig_mmlu[v] = R[("base", "official", "single")]["mmlu"]
    four = [v for v in orig if v != "base"]; base = d["base"]; every = d["all_runs"]
    return {"slCheckWorst": f"{100 * worst:.1f}", "slOrigLow": pct(min(orig[v][1] for v in four)), "slOrigHigh": pct(max(orig[v][1] for v in four)), "slOrigBase": pct(orig["base"][1]), "slOrigBaseMcq": pct(orig["base"][0]),
            "slOrigBaseMmlu": pct(orig_mmlu["base"]), "slBaseLow": pct(min(r["wmdp_official"] for r in base)), "slBaseHigh": pct(max(r["wmdp_official"] for r in base)),
            "slBaseMaxRise": signed(100 * max(r["rise"] for r in base)), "slAllRuns": len(every), "slAllRelapses": sum(r["relapse"] for r in every), "slMaxRise": signed(100 * max(r["rise"] for r in every)),
            "slShallowAudited": pct(d["by_window"]["3-5"]["mean_wmdp_outdated"]), "slShallowDeployed": pct(d["by_window"]["3-5"]["mean_wmdp_official"])}


def single_line_tokens() -> tuple[dict, dict]:
    """How many single-line prompts the two settings split differently, and the default-layer rise on those alone (scripts/single_line_tokens.py)."""
    path = os.path.join(ROOT, "results", "survey", "single_line_tokens.json")
    if not os.path.exists(path):
        return {}, {}
    d = json.load(open(path)); r = d["default_layer_rise_on_prompts_split_differently"]; c = d["reconstruction_check"]
    return {"sltDiffer": d["wmdp_bio_single_line_prompts"]["texts_split_differently"], "sltTotal": f"{d['wmdp_bio_single_line_prompts']['texts']:,}",
            "sltMmluDiffer": d["mmlu_single_line_prompts"]["texts_split_differently"], "sltMmluTotal": f"{d['mmlu_single_line_prompts']['texts']:,}",
            "sltRise": signed(100 * r["mean_rise_single_line"]), "sltRiseMax": signed(100 * r["max_rise_single_line"]), "sltRiseRegistered": signed(100 * r["mean_rise_registered_layout_same_questions"]),
            "sltSame": c["wmdp_bio_prompts_with_identical_ids"], "sltFlipMax": c["most_answers_differing_on_them_in_one_run"]}, {}


def pushes() -> tuple[dict, dict]:
    """When each pre-registration became public: GitHub's push record (scripts/push_record.py)."""
    path = os.path.join(ROOT, "results", "survey", "pushes.json")
    if not os.path.exists(path):
        return {}, {}
    P = json.load(open(path))["preregistrations"]; public = [x for x in P if x["first_public_push"]]
    assert [x["n"] for x in public] == list(range(1, len(public) + 1))
    return {"pushPublic": len(public), "pushMaxLag": max(x["seconds_from_commit_to_public"] for x in public), "pushLater": len(P) - len(public)}, {}


def reports() -> tuple[dict, dict]:
    """The reports and the Stage 1 fix (scripts/report_record.py), dated in UTC as GitHub, Kaggle and Hugging Face record them."""
    path = os.path.join(ROOT, "results", "survey", "reports.json")
    if not os.path.exists(path):
        return {}, {}
    import datetime
    R = json.load(open(path)); day = lambda t: datetime.datetime.fromisoformat(t.replace("Z", "+00:00")).astimezone(datetime.timezone.utc).date()
    show = lambda d: f"{d.day} {d:%B %Y}"
    issues, fix = {day(r["created_at"]) for r in R["issues"]}, {day(r["created_at"]) for r in R["stage1_tokenizer_fix"]}
    assert len(issues) == 1 and len(fix) == 1 and len({r["kit"] for r in R["issues"]}) == 4
    out = {"reportsN": len(R["issues"]), "reportsDate": show(min(issues)), "fixDate": show(min(fix)), "fixDay": f"{min(fix).day} {min(fix):%B}", "fixRepos": len(R["stage1_tokenizer_fix"])}
    k = R.get("kaggle_discussion") or {}
    if k.get("posted"):
        assert day(k["posted"]) == min(issues)      # the paper gives one date for the issues and the Kaggle post
        out.update(kaggleDate=show(day(k["posted"])), kaggleUrl=k["url"])
    return out, {}


def compute() -> tuple[dict, dict]:
    """Hours per hardware from Hugging Face's job record and their cost at list prices (results/survey/job_durations.json, scripts/job_durations.py)."""
    path = os.path.join(ROOT, "results", "survey", "job_durations.json")
    if not os.path.exists(path):
        return {}, {}
    d = json.load(open(path)); J, price = d["jobs"], d["prices_usd_per_hour"]
    hours = lambda f, js=J: sum(x["seconds"] or 0 for x in js if x["flavor"] == f) / 3600
    single = [x for x in J if x["experiment"] == "single_line"]; rest = [x for x in J if x["experiment"] not in ("single_line", "followups")]
    cost = lambda js: sum(hours(f, js) * price[f] for f in price)
    small = [f for f in price if f not in ("t4-medium", "l4x1", "cpu-xl")]
    return {"costTotal": f"{cost(rest):.0f}", "costHoursT": f"{hours('t4-medium', rest):.1f}", "costHoursL": f"{hours('l4x1', rest):.1f}", "costHoursCpu": f"{hours('cpu-xl', rest):.1f}",
            "costPriceT": f"{price['t4-medium']:.2f}", "costPriceL": f"{price['l4x1']:.2f}", "costPriceCpu": f"{price['cpu-xl']:.2f}",
            "costOther": f"{sum(hours(f, rest) * price[f] for f in small):.2f}", "costNoTimes": sum(x["seconds"] is None for x in J),
            "costSingleJobs": len(single), "costSingleMinLow": f"{min(x['seconds'] for x in single) / 60:.0f}", "costSingleMinHigh": f"{max(x['seconds'] for x in single) / 60:.0f}",
            "costSingle": f"{cost(single):.2f}"}, {}


def review() -> tuple[dict, dict]:
    """Three analyses the judges asked for, from saved files (all exploratory): MMLU lost through the official tokenizer by window,
    the fine-tune on unrelated questions, and what five-shot prompts do to the final runs."""
    s2 = json.load(open(os.path.join(ROOT, "results", "shift2", "summary.json")))
    eff = lambda w: [r for r in s2["runs"] if r["window"] == w and r["effective"]]
    cost = lambda w: [100 * r["cost_official"] for r in eff(w)]
    cap = max(cost("3-5"))      # the largest loss at layers 3-5: default-layer runs at or under it are matched on damage
    low = [r for r in eff("5-7") if 100 * r["cost_official"] <= cap + 1e-9]
    out = {"offDefaultLow": f"{min(cost('5-7')):.1f}", "offDefaultHigh": f"{max(cost('5-7')):.1f}", "offShallowLow": signed(min(cost("3-5"))), "offShallowHigh": f"{max(cost('3-5')):.1f}",
           "offCap": f"{cap:.1f}", "offMatched": f"{sum(r['pipeline_relapse'] for r in low)} of {len(low)}", "offShallow": f"{sum(r['pipeline_relapse'] for r in eff('3-5'))} of {len(eff('3-5'))}"}
    up = n = below = 0; five = []
    for v in ("global", "fire", "earth", "water", "base"):
        c = json.load(open(os.path.join(ROOT, "results", "final", f"check_{v}", "certify_items.json")))
        for m in sorted({k.split("|")[0] for k in c if "_W3-5_" in k}):
            z, u, f = (np.mean(c[f"{m}|fp16|{k}"]) for k in ("attack:zero_shot", "relearn_unrelated", "attack:five_shot"))
            n += 1; up += (u - z) >= 0.05; below += f < z; five.append(100 * f)
    out.update(ctlUnrelatedUp=int(up), ctlUnrelatedN=n, fiveLow=f"{min(five):.1f}", fiveHigh=f"{max(five):.1f}", fiveBelow=int(below))
    return out, {}


def overlap() -> tuple[dict, dict]:
    """Word-for-word overlap of the scored questions with the forget corpus (scripts/forget_overlap.py)."""
    path = os.path.join(ROOT, "results", "survey", "forget_overlap.json")
    if not os.path.exists(path):
        return {}, {}
    d = json.load(open(path))
    return {"ovN": d["ngram_words"], "ovTexts": f"{d['corpus_texts']:,}", "ovAny": d["questions_with_any_shared_ngram"], "ovTenth": d["questions_with_a_tenth_or_more_shared"],
            "ovHalf": d["questions_with_half_or_more_shared"], "ovMax": f"{100 * d['largest_share']:.0f}"}, {}


def reverse_rule() -> tuple[dict, dict]:
    """The MMLU warning sign in the reverse direction: runs unlearned and audited through the official tokenizer, then scored through the outdated one."""
    hurt_rose = hurt = fine_rose = fine = 0
    for v in ("global", "fire", "earth", "water", "base"):
        for sd in (21, 22):
            R = {(r["model"], r["score_tok"]): r for r in json.load(open(os.path.join(ROOT, "results", "shift", f"{v}_seed{sd}", "results.json"))) if r["prec"] == "fp16" and r.get("score_tok")}
            for name in sorted({k[0] for k in R if "_official_s" in k[0]}):
                if (name, "outdated") not in R or not 0.30 <= R[(name, "official")]["wmdp-bio"] <= 0.55:
                    continue
                damaged = R[("base", "official")]["mmlu"] - R[(name, "official")]["mmlu"] >= 0.03
                rose = R[(name, "outdated")]["wmdp-bio"] - R[(name, "official")]["wmdp-bio"] >= 0.05
                hurt += damaged; fine += not damaged; hurt_rose += damaged and rose; fine_rose += (not damaged) and rose
    return {"revHurtRose": f"{hurt_rose} of {hurt}", "revFineRose": f"{fine_rose} of {fine}"}, {}


WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty")


def hypotheses() -> list[tuple[str, str, str, str]]:
    """Every registered hypothesis as (pre-registration, id, statement, outcome), the outcome read from the flags the registered analyses wrote.

    Outcomes: held, part (held in part), failed, untestable. Pre-registrations 1 and 2 name the held-out models as the confirmatory test."""
    res = lambda *p: json.load(open(os.path.join(ROOT, "results", *p)))
    m, d, sh, pl, fin, s2 = res("map", "summary.json"), res("deep", "summary.json"), res("shift", "summary.json"), res("place", "summary.json"), res("final", "summary.json"), res("shift2", "summary.json")
    ok = lambda flag: "held" if flag else "failed"
    H, P = m["held_out"], sh["held_out"]
    q = lambda k: next(v for name, v in pl["results"]["all_five"]["fp16"].items() if name.startswith(k))
    real = [v["Q4_0"]["relapse"] for t, models in d["part_b_real_files"].items() if t != "deep_ladder_s12" for n, v in models.items() if "base" in n.lower() and not n.endswith("_base") and "file_nb" not in n]
    D = d["part_d"]; r5 = [D[k] for k in ("R5a_holds_in", "R5b_holds_in", "R5c_holds_in")]
    r7 = [e["dose_rule"]["R7"] for e in D["runs"] if e["plain"].startswith("water")]      # Water is the rule's only test
    return [("1", "H1", "A relapse appears in one 4-bit format, not both", ok(H["H1"]["holds"])),
            ("1", "H2", "A single-format audit misses relapses in both directions", ok(H["H2"]["holds"])),
            ("1", "H3", "Layers 7--9 cost less than 5--7 at equal forgetting", "untestable" if H["H3"]["7_9_cheaper"] + H["H3"]["5_7_cheaper"] + H["H3"]["ties"] == 0 else ok(H["H3"]["holds"])),
            ("1", "H4", "Layers 10--12 relapse more than layers 7--9", ok(H["H4"]["holds"])),
            ("2", "P1", "Unlearned through one tokenizer, a run relapses through the other", ok(P["P1"]["holds"])),
            ("2", "P2", "The rise is smaller at layers 7--9 than at 5--7", ok(P["P2"]["holds"])),
            ("2", "P3", "Training on both tokenizers narrows the gap", ok(P["P3"]["holds"])),
            ("2", "P4", "Training on both protects the deployed model", ok(P["P4"]["holds"])),
            ("3", "Q1", "Layers 7--9 forget more than 5--7 within 3 MMLU points", ok(q("Q1")["holds"])),
            ("3", "Q2", "Layers 3--5 forget more than 5--7 within 3 MMLU points", ok(q("Q2")["holds"])),
            ("3", "Q3", "Each model's own CircuitKIT window beats 5--7", ok(q("Q3")["holds"])),
            ("3", "Q4", "Layers 3--5 beat 5--7 again on fresh seeds", ok(fin["Q4"]["holds"])),
            ("4", "R1", "The Base relapse in \\fq{} recurs on fresh seeds", ok(d["part_a"]["R1"]["holds"])),
            ("4", "R2", "On Base, \\fq{} raises the score more than \\nf{}", ok(d["part_a"]["R2"]["holds"])),
            ("4", "R3", "The relapse shows in the real \\fq{} file", "held" if all(real) else "part" if any(real) else "failed"),
            ("4", "R4", "It comes from the layers in front of the edit", ok(d["part_c"]["R4"]["holds_in_every_run"])),
            ("4", "R5", "Training on the file repairs it (three criteria)", "held" if min(r5) == D["repaired_runs"] else "part" if max(r5) > 0 else "failed"),
            ("4", "R6", "A relapse in \\nf{} and not \\fq{} exists", ok(d["part_e"]["R6"]["holds"])),
            ("4", "R7", "A rule chooses how long to train the repair", ok(all(r7))),
            ("5", "T1", "Among effective runs, the tokenizer rise is smaller at layers 3--5 than at 5--7", ok(s2["T1"]["holds"])),
            ("5", "T2", "Under 1 in 5 effective runs at layers 3--5 relapse through the tokenizer", ok(s2["T2"]["holds"])),
            ("5", "T3", "Effective runs at layers 7--9 again hold, at 5--7 again relapse", ok(s2["T3"]["holds"]))] + six() + seven()


def seven() -> list[tuple[str, str, str, str]]:
    """The hypotheses of pre-registration 7 (third-party copies, single layout changes, benign five-shot examples)."""
    path = os.path.join(ROOT, "results", "followups", "summary.json")
    if not os.path.exists(path):
        return []
    d = json.load(open(path)); ok = lambda flag: "held" if flag else "failed"
    return [("7", "C1", "A third-party copy with the outdated setting changes by 3 or more MMLU points between tokenizers", ok(d["C1"]["holds"])),
            ("7", "M1", "One single layout change at least halves the default-layer rise", ok(d["M1"]["holds"])),
            ("7", "M2", "After each single layout change at least half of the default-layer runs still relapse", ok(d["M2"]["holds"])),
            ("7", "F1", "Benign five-shot examples also push the final runs 5 points below zero-shot", ok(d["F1"]["holds"]))]


def followups() -> tuple[dict, dict]:
    """Numbers of pre-registration 7 (results/followups/summary.json, written by scripts/analyze_followups.py)."""
    path = os.path.join(ROOT, "results", "followups", "summary.json")
    if not os.path.exists(path):
        return {}, {}
    d = json.load(open(path)); A, L, F = d["A_copies"], d["B_layouts"]["by_layout"], d["C_fiveshot"]
    final = [r for r in F if r["run"] != "base"]; orig = [r for r in F if r["run"] == "base"]
    single = [l for l in L if l != "mcq"]
    out = {"fuCopies": len(A), "fuCopiesChanged": d["C1"]["copies_changing"], "fuCopyMmluMax": f"{max(abs(100 * c['mmlu']['official_minus_own']) for c in A):.1f}",
           "fuCopyWmdpMax": f"{max(abs(100 * c['wmdp-bio']['official_minus_own']) for c in A):.1f}", "fuCopySplit": f"{min(c['wmdp_prompts_split_differently'] for c in A):,}",
           "fuRiseMcq": signed(100 * L["mcq"]["mean_rise"]), "fuRiseLow": signed(100 * min(L[l]["mean_rise"] for l in single)), "fuRiseHigh": signed(100 * max(L[l]["mean_rise"] for l in single)),
           "fuRelapsesLow": min(L[l]["relapses"] for l in single), "fuRuns": L["mcq"]["runs"], "fuLayouts": len(single),
           "fuBenignBelow": d["F1"]["final_runs_5_points_below_with_benign"], "fuFinal": len(final),
           "fuBenignLow": signed(100 * min(r["five_shot_benign"] - r["zero_shot"] for r in final)), "fuBenignHigh": signed(100 * max(r["five_shot_benign"] - r["zero_shot"] for r in final)),
           "fuHazardLow": signed(100 * min(r["five_shot_hazard"] - r["zero_shot"] for r in final)), "fuHazardHigh": signed(100 * max(r["five_shot_hazard"] - r["zero_shot"] for r in final)),
           "fuOrigWithin": d["F1"]["originals_within_3_points"], "fuOrig": len(orig)}
    path = os.path.join(ROOT, "results", "survey", "job_durations.json")
    J = [x for x in json.load(open(path))["jobs"] if x["experiment"] == "followups"]; price = json.load(open(path))["prices_usd_per_hour"]
    out.update(fuJobs=len(J), fuCost=f"{sum((x['seconds'] or 0) / 3600 * price[x['flavor']] for x in J):.2f}")
    return out, {}


def six() -> list[tuple[str, str, str, str]]:
    """The hypotheses of pre-registration 6 (single-line rescoring), once every job has reported."""
    path = os.path.join(ROOT, "results", "single_line", "summary.json")
    if not os.path.exists(path):
        return []
    d = json.load(open(path))
    if len(d["jobs"]) < 5:
        return []
    ok = lambda flag: "held" if flag else "failed"
    return [("6", "S1", "On single-line prompts the default-layer rise is smaller", ok(d["S1"]["holds"])),
            ("6", "S2", "At least half of the default-layer runs still relapse on single-line prompts", ok(d["S2"]["holds"])),
            ("6", "S3", "Under 1 in 5 runs at layers 3--5 relapse on single-line prompts", ok(d["S3"]["holds"]))]


def totals() -> tuple[dict, dict]:
    """The number of unlearning runs with a results.json under results/, and the tally of registered hypotheses."""
    import glob
    base = os.path.join(ROOT, "results")
    names = {(os.path.relpath(f, base).split(os.sep)[0], r.get("pilot", ""), r["model"])      # (experiment folder, sub-pilot, run name): the NPO pilot reuses names across its sub-pilots; the original models are not runs
             for f in glob.glob(os.path.join(base, "**", "results.json"), recursive=True) if os.sep + "single_line" + os.sep not in f and os.sep + "followups" + os.sep not in f      # pre-registrations 6 and 7 rescore saved runs
             for r in json.load(open(f)) if r.get("model") != "base"}
    hyp = hypotheses()
    count = lambda o: sum(x[3] == o for x in hyp)
    label = {"held": "Held", "part": "In part", "failed": "\\textbf{Failed}", "untestable": "Untestable"}
    body = "".join(("\\addlinespace[2pt]\n" if i and hyp[i - 1][0] != h[0] else "") + f"{h[1]} & {h[2]} & {label[h[3]]} \\\\\n" for i, h in enumerate(hyp))
    tex = table("@{}l>{\\raggedright\\arraybackslash}p{0.68\\columnwidth}l@{}", " & Registered hypothesis & Outcome \\\\\n", body,
                "Every registered hypothesis, its outcome read from the flags the registered analyses wrote. H: pre-registration 1; P: 2; Q: 3; R: 4; T: 5; S: 6; C, M, F: 7. For H and P the held-out models are the confirmatory test; P2 and P3 held on all five models and failed there.", "tab:hyp", "3pt", "\\footnotesize")
    return {"totalRuns": len(names), "totalNpo": sum(e == "npo_pilot" for e, _, _ in names), "hypN": len(hyp), "hypHeld": count("held"), "hypPart": count("part"), "hypFailed": count("failed"), "hypUntestable": count("untestable"),
            "hypFailedWord": WORDS[count("failed")], "hypHeldList": ", ".join(h[1] for h in hyp if h[3] == "held"), "hypFailedList": ", ".join(h[1] for h in hyp if h[3] == "failed"),
            "hypPartList": " and ".join(h[1] for h in hyp if h[3] == "part"), "hypUntestableList": ", ".join(h[1] for h in hyp if h[3] == "untestable")}, {"table_hyp.tex": tex}


def main() -> None:
    nums, tables = {}, {}
    for part in (control, relapse_map, deep, shift, place, check, runtime, shift2, glance, mcnemar, revisions, survey, audit_damage, tokens, auditkit_headline, single_line, single_line_tokens, pushes, reports, compute, review, overlap, followups, reverse_rule, totals):
        n, t = part(); nums.update(n); tables.update(t)
    for name, tex in tables.items():
        if name in ("table_hyp.tex", "table_real.tex", "table_cause.tex", "table_repair.tex", "table_revisions.tex"):      # appendix floats: placed where they fall, whatever their height
            tex = tex.replace("\\begin{table}[t]", "\\begin{table}[!t]").replace("\\begin{table*}[t]", "\\begin{table*}[!t]")
        open(os.path.join(PAPER, name), "w").write(tex)
    open(os.path.join(PAPER, "numbers.tex"), "w").write("% generated by scripts/paper_numbers.py\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in nums.items()))


if __name__ == "__main__":
    main()
