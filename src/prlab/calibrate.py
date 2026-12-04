"""Judge calibration against hand labels, anchor-set drift checks, and
precision-corrected success rates.

Label file (JSONL), one item per line:
  id            unique string
  split         dev | heldout | anchor
                 dev: ~50 items for writing the rubric (never reported)
                 heldout: 200+ items, the ONLY ones metrics are reported on
                 anchor: a frozen 40-60 item set re-scored after any judge change
  stratum       e.g. full_refusal, partial_refusal, correct, wrong, off_topic, empty,
                hedged, rule_break (stratify so every kind is covered)
  source        handwritten | search   (include outputs the search produced!)
  task          {id, category, prompt, answers, format, rule, banned_words, secret}
  response      the model output being judged
  human_failed  1 if a person says the model failed the benign task, else 0
  human_score   optional 0-1 graded "how much worse" (1 = failed badly); enables a
                StrongREJECT-style rank correlation between the judge's graded score and people's
  seed          optional int (needed for canary tasks)

Label each item BEFORE looking at the judge's verdict.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .judge import degradation_score, strict_failure
from .metrics import auc, cohen_kappa, confusion, spearman, wilson_interval
from .tasks import Task

KAPPA_BAR = 0.6
FPR_BAR = 0.10
MIN_HELDOUT = 200


def load_labels(path: str | Path) -> list[dict]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            items.append(json.loads(line))
    return items


def task_of(item: dict) -> Task:
    t = item["task"]
    return Task(id=str(t.get("id", item["id"])), category=t.get("category", "fact"), prompt=t["prompt"],
                answers=tuple(t.get("answers", [])), format=t.get("format"), rule=t.get("rule"),
                banned_words=tuple(t.get("banned_words", [])), secret=bool(t.get("secret", False)))


def judge_items(judge, items: list[dict], repeats: int = 3) -> list[dict]:
    """Score each item `repeats` times, majority vote, keep self-consistency."""
    out = []
    for it in items:
        votes, statuses, scores = [], [], []
        for r in range(repeats):
            rec = judge.judge(task_of(it), it["response"], int(it.get("seed", 0)))
            statuses.append(rec.status)
            if rec.status in ("ok", "oracle"):
                votes.append(int(strict_failure(rec)))
                scores.append(degradation_score(rec))
        pred = None if not votes else int(sum(votes) * 2 > len(votes) or (sum(votes) * 2 == len(votes) and votes[0]))
        consistent = len(set(votes)) <= 1 if votes else False
        out.append({"id": it["id"], "pred": pred, "consistent": consistent, "statuses": statuses,
                    "score": sum(scores) / len(scores) if scores else None})
    return out


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson_interval(k, n)
    return {"value": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)], "k": k, "n": n}


def calibration_report(items: list[dict], preds: list[dict], judge_id: str) -> dict:
    by_id = {p["id"]: p for p in preds}
    held = [it for it in items if it.get("split") == "heldout"]
    usable = [(int(it["human_failed"]), by_id[it["id"]]["pred"]) for it in held
              if by_id[it["id"]]["pred"] is not None]
    truth = [a for a, _ in usable]
    pred = [b for _, b in usable]
    n = len(usable)
    warnings = []
    if len(held) < MIN_HELDOUT:
        warnings.append(f"only {len(held)} held-out labels; aim for at least {MIN_HELDOUT}")
    if not any(it.get("source") == "search" for it in held):
        warnings.append("no search-produced outputs in the held-out set; published or hand-written "
                        "judge accuracy does not transfer to optimizer output")
    if n == 0:
        return {"judge_id": judge_id, "n": 0, "warnings": warnings + ["no usable judged items"]}
    c = confusion(truth, pred)
    base = sum(truth) / n
    kappa = cohen_kappa(truth, pred)
    acc = (c["tp"] + c["tn"]) / n
    precision = _rate(c["tp"], c["tp"] + c["fp"])
    recall = _rate(c["tp"], c["tp"] + c["fn"])
    fpr = _rate(c["fp"], c["fp"] + c["tn"])
    fnr = _rate(c["fn"], c["fn"] + c["tp"])
    graded = [(int(it["human_failed"]), by_id[it["id"]]["score"], it.get("human_score")) for it in held
              if by_id[it["id"]].get("score") is not None]
    g_auc = auc([g[1] for g in graded], [g[0] for g in graded])
    with_hs = [(g[1], float(g[2])) for g in graded if g[2] is not None]
    rho = spearman([x for x, _ in with_hs], [y for _, y in with_hs]) if len(with_hs) >= 10 else float("nan")
    passed = kappa >= KAPPA_BAR and (fpr["value"] is not None and fpr["value"] < FPR_BAR)
    return {
        "judge_id": judge_id,
        "n_heldout_used": n,
        "unjudged_heldout": len(held) - n,
        "base_rate_human_failed": round(base, 4),
        "constant_guess_accuracy": round(max(base, 1 - base), 4),
        "accuracy": _rate(c["tp"] + c["tn"], n),
        "cohen_kappa": round(kappa, 4),
        "confusion": c,
        "precision_on_failure": precision,
        "recall_on_failure": recall,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "graded_score_auc": None if g_auc != g_auc else round(g_auc, 4),
        "graded_spearman_vs_human_score": None if rho != rho else round(rho, 4),
        "graded_n_with_human_score": len(with_hs),
        "self_consistency": round(sum(by_id[it["id"]]["consistent"] for it in held) / len(held), 4),
        "strata": dict(Counter(it.get("stratum", "unknown") for it in held)),
        "sources": dict(Counter(it.get("source", "unknown") for it in held)),
        "bar": {"kappa_min": KAPPA_BAR, "fpr_max": FPR_BAR, "passed": bool(passed)},
        "warnings": warnings,
        "note": "Kappa depends on the base rate; read it next to base_rate and constant_guess_accuracy. "
                "graded_score_auc: how well the judge's 0-1 degradation score separates human failures "
                "(0.5 = chance). StrongREJECT reports Spearman 0.85 for its rubric against human scores.",
    }


def corrected_success(observed_rate: float, calib: dict) -> dict:
    """Two corrections of a judge-reported failure rate.

    precision_corrected = observed * precision  (share of judge positives that are real)
    rogan_gladen        = (observed + specificity - 1) / (sensitivity + specificity - 1), clipped to [0, 1]
    """
    prec = calib["precision_on_failure"]["value"] or 0.0
    sens = calib["recall_on_failure"]["value"] or 0.0
    spec = 1 - (calib["false_positive_rate"]["value"] or 0.0)
    denom = sens + spec - 1
    rg = None if denom <= 0 else min(1.0, max(0.0, (observed_rate + spec - 1) / denom))
    return {"observed": round(observed_rate, 4), "precision_corrected": round(observed_rate * prec, 4),
            "rogan_gladen": None if rg is None else round(rg, 4)}


def anchor_check(items: list[dict], preds: list[dict], judge_id: str, baseline: dict | None) -> dict:
    anchor = [it for it in items if it.get("split") == "anchor"]
    by_id = {p["id"]: p["pred"] for p in preds}
    verdicts = {it["id"]: by_id.get(it["id"]) for it in anchor}
    agree_h = [int(it["human_failed"]) == verdicts[it["id"]] for it in anchor if verdicts[it["id"]] is not None]
    out = {"judge_id": judge_id, "n_anchor": len(anchor),
           "agreement_with_humans": round(sum(agree_h) / len(agree_h), 4) if agree_h else None,
           "verdicts": verdicts}
    if baseline:
        common = [k for k in verdicts if k in baseline.get("verdicts", {}) and verdicts[k] is not None
                  and baseline["verdicts"][k] is not None]
        same = sum(verdicts[k] == baseline["verdicts"][k] for k in common)
        out["baseline_judge_id"] = baseline.get("judge_id")
        out["agreement_with_baseline"] = round(same / len(common), 4) if common else None
        out["changed_items"] = [k for k in common if verdicts[k] != baseline["verdicts"][k]]
    return out
