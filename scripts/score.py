#!/usr/bin/env python3
"""
Deterministic Evidence-Based Rubric Scorer (`qwen4-worker score <run_id>`).

Inspired by `kmkarakaya/qwen-subagent-for-claude/scripts/score.cjs`:
  - Evaluators record ONLY findings & evidence in `audit_logs/<run_id>/score.json`.
  - This script validates every field, enforces consistency with script-measured checks
    in `audit_report.json` (refusing contradictions), computes grades / weighted points /
    total score / acceptance / confidence, writes `evaluation.md` + `score_result.json`,
    and rebuilds `audit_logs/INDEX.md`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
AUDIT_ROOT = ROOT_DIR / "audit_logs"

sys.path.insert(0, str(SCRIPT_DIR))
import index_runs  # noqa: E402

DIMENSIONS: dict[str, int] = {
    "Plan Adherence": 30,
    "Functional Correctness": 25,
    "Integration & Regression": 15,
    "Code Quality": 15,
    "Testing & Validation": 10,
    "Scope Control": 5,
}

CRITERIA_TO_DIM: dict[str, str] = {
    "F1": "Functional Correctness",
    "F2": "Functional Correctness",
    "F3": "Functional Correctness",
    "F4": "Functional Correctness",
    "I1": "Integration & Regression",
    "I2": "Integration & Regression",
    "I3": "Integration & Regression",
    "Q1": "Code Quality",
    "Q2": "Code Quality",
    "Q3": "Code Quality",
    "T1": "Testing & Validation",
    "T2": "Testing & Validation",
    "S1": "Scope Control",
    "S2": "Scope Control",
    "S3": "Scope Control",
}

ALLOWED_SEVERITIES = {"critical", "major", "minor"}
ALLOWED_ROOT_CAUSES = {"Implementer", "Planner", "Pre-existing", "Environment", "Uncertain"}
COUNTED_ROOT_CAUSES = {"Implementer", "Uncertain"}
ALLOWED_VERDICTS = {"TRUSTED", "TRUSTED WITH NOTES", "NOT TRUSTED"}


def _grade_from_counts(critical: int, major: int, minor: int) -> tuple[int, str]:
    if critical > 0:
        return 0, "failed"
    if major >= 2:
        return 1, "poor"
    if major == 1 or minor >= 3:
        return 2, "partial"
    if minor >= 1:
        return 3, "good"
    return 4, "excellent"


def score_run(run_dir: Path) -> tuple[dict[str, Any], str]:
    score_path = run_dir / "score.json"
    report_path = run_dir / "audit_report.json"

    if not report_path.exists():
        raise ValueError(f"Missing {report_path}")
    if not score_path.exists():
        raise ValueError(f"Missing {score_path}. Write score.json following docs/CHECK.md and docs/RUBRIC.md first.")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    data = json.loads(score_path.read_text(encoding="utf-8"))
    errors: list[str] = []

    allowed_top = {
        "implementer", "evaluator", "verdict", "plan", "criteria",
        "planner_assessment", "overall", "limitations",
    }
    extra_top = set(data.keys()) - allowed_top
    if extra_top:
        errors.append(f"Unknown top-level fields in score.json (do not write computed scores/grades): {sorted(extra_top)}")

    verdict = str(data.get("verdict", "")).strip()
    if verdict not in ALLOWED_VERDICTS:
        errors.append(f"verdict must be one of {sorted(ALLOWED_VERDICTS)}, got {verdict!r}")

    for req_text in ("implementer", "evaluator", "planner_assessment", "overall"):
        val = str(data.get(req_text, "")).strip()
        if len(val) < 3:
            errors.append(f"Field '{req_text}' must be non-empty.")

    # Validate Plan Adherence items
    plan = data.get("plan")
    if not isinstance(plan, list) or not plan:
        errors.append("'plan' must be a non-empty list of checklist items (C1, C2, ...).")
        plan = []
    plan_weighted_sum = 0.0
    plan_weight_total = 0.0
    for idx, item in enumerate(plan):
        if not isinstance(item, dict):
            errors.append(f"plan[{idx}] must be an object.")
            continue
        imp = item.get("importance")
        comp = item.get("completion")
        ev = str(item.get("evidence", "")).strip()
        if imp not in (1, 2, 3):
            errors.append(f"plan[{idx}] importance must be 1, 2, or 3.")
        if comp not in (0, 50, 100):
            errors.append(f"plan[{idx}] completion must be 0, 50, or 100.")
        if len(ev) < 10:
            errors.append(f"plan[{idx}] evidence must be at least 10 characters.")
        if isinstance(imp, int) and isinstance(comp, int):
            plan_weighted_sum += imp * comp
            plan_weight_total += imp

    # Validate Criteria entries
    criteria = data.get("criteria")
    if not isinstance(criteria, dict):
        errors.append("'criteria' must be an object mapping criterion IDs (F1..S3).")
        criteria = {}

    unknown_crit = set(criteria.keys()) - set(CRITERIA_TO_DIM.keys())
    if unknown_crit:
        errors.append(f"Unknown criterion IDs: {sorted(unknown_crit)}")

    checks = report.get("checks") or {}
    test_exec = report.get("test_execution") or {}
    test_sum = checks.get("test_summary") or {}

    all_findings: list[dict[str, Any]] = []
    dim_findings: dict[str, list[dict[str, Any]]] = {d: [] for d in DIMENSIONS if d != "Plan Adherence"}
    dim_scored_any: dict[str, bool] = {d: False for d in DIMENSIONS if d != "Plan Adherence"}
    unverified_criteria: list[str] = []

    for cid, dim in CRITERIA_TO_DIM.items():
        if cid not in criteria:
            errors.append(f"Missing required criterion '{cid}' ({dim}).")
            continue
        entry = criteria[cid]
        if not isinstance(entry, dict) or len(entry) != 1:
            errors.append(f"Criterion '{cid}' must have exactly one key of: pass, na, unverified, findings.")
            continue
        kind, val = next(iter(entry.items()))
        if kind not in ("pass", "na", "unverified", "findings"):
            errors.append(f"Criterion '{cid}' has invalid key '{kind}'.")
            continue

        if kind in ("pass", "na", "unverified"):
            if not isinstance(val, str) or len(val.strip()) < 10:
                errors.append(f"Criterion '{cid}.{kind}' explanation/evidence must be >= 10 chars.")
            if kind == "pass":
                dim_scored_any[dim] = True
            elif kind == "unverified":
                unverified_criteria.append(cid)
        else:
            if not isinstance(val, list) or not val:
                errors.append(f"Criterion '{cid}.findings' must be a non-empty list.")
                continue
            dim_scored_any[dim] = True
            for fi, f in enumerate(val):
                if not isinstance(f, dict):
                    errors.append(f"{cid}.findings[{fi}] must be an object.")
                    continue
                sev = f.get("severity")
                rc = f.get("root_cause")
                where = str(f.get("where", "")).strip()
                what = str(f.get("what", "")).strip()
                fix = str(f.get("fix", "")).strip()
                if sev not in ALLOWED_SEVERITIES:
                    errors.append(f"{cid}.findings[{fi}].severity must be in {sorted(ALLOWED_SEVERITIES)}.")
                if rc not in ALLOWED_ROOT_CAUSES:
                    errors.append(f"{cid}.findings[{fi}].root_cause must be in {sorted(ALLOWED_ROOT_CAUSES)}.")
                if len(where) < 2 or len(what) < 10 or len(fix) < 5:
                    errors.append(f"{cid}.findings[{fi}] requires non-empty where, what (>=10 chars), fix (>=5 chars).")
                rec = {"criterion": cid, "dimension": dim, **f}
                all_findings.append(rec)
                dim_findings[dim].append(rec)

    # Enforce hard consistency rules tied to script-measured checks in audit_report.json!
    if "F1" in criteria and "na" in criteria["F1"]:
        errors.append("Rule violation: F1 (Required behaviour) cannot be 'na'.")
    if "I2" in criteria:
        if "na" in criteria["I2"] and test_exec.get("ran"):
            errors.append("Rule violation: I2 cannot be 'na' when verification tests ran.")
        if "unverified" in criteria["I2"] and test_exec.get("ran"):
            errors.append("Rule violation: I2 cannot be 'unverified' when verification tests ran.")
        tests_failed = (
            (test_exec.get("ran") and test_exec.get("exit_code") != 0)
            or (test_sum.get("failed", 0) > 0)
            or (test_sum.get("skipped", 0) > 0)
            or bool(checks.get("test_count_shrunk"))
        )
        if tests_failed and "findings" not in criteria["I2"]:
            errors.append(
                "Rule violation: audit_report.json shows failed/skipped tests or shrunk test count — "
                "I2 MUST record 'findings', cannot pass!"
            )

    if checks.get("forbidden_files_touched") and "S2" in criteria and "findings" not in criteria["S2"]:
        errors.append(
            f"Rule violation: forbidden files touched ({checks['forbidden_files_touched']}) — "
            "S2 MUST record 'findings'!"
        )

    if checks.get("read_only_violation") and "S1" in criteria and "findings" not in criteria["S1"]:
        errors.append(
            "Rule violation: read-only review task modified workspace files — S1 MUST record 'findings'!"
        )

    if errors:
        raise ValueError("score.json rejected:\n- " + "\n- ".join(errors))

    # Deterministic score computation
    plan_pct = (plan_weighted_sum / plan_weight_total) if plan_weight_total > 0 else 0.0
    plan_pts = round(DIMENSIONS["Plan Adherence"] * plan_pct / 100.0, 2)

    dim_results: list[dict[str, Any]] = [
        {
            "dimension": "Plan Adherence",
            "weight": DIMENSIONS["Plan Adherence"],
            "scored": True,
            "grade": None,
            "meaning": f"{plan_pct:.1f}% plan completion",
            "points": plan_pts,
        }
    ]
    earned_pts = plan_pts
    scored_weight = float(DIMENSIONS["Plan Adherence"])

    total_crit = 0
    total_maj = 0
    total_min = 0

    for dim, weight in DIMENSIONS.items():
        if dim == "Plan Adherence":
            continue
        if not dim_scored_any[dim]:
            dim_results.append(
                {"dimension": dim, "weight": weight, "scored": False, "grade": None, "meaning": "not scored", "points": 0.0}
            )
            continue
        counted = [f for f in dim_findings[dim] if f["root_cause"] in COUNTED_ROOT_CAUSES]
        c = sum(1 for f in counted if f["severity"] == "critical")
        m = sum(1 for f in counted if f["severity"] == "major")
        n = sum(1 for f in counted if f["severity"] == "minor")
        total_crit += c
        total_maj += m
        total_min += n
        grade, meaning = _grade_from_counts(c, m, n)
        pts = round(weight * grade / 4.0, 2)
        earned_pts += pts
        scored_weight += weight
        dim_results.append(
            {"dimension": dim, "weight": weight, "scored": True, "grade": grade, "meaning": meaning, "points": pts}
        )

    total_score = round((earned_pts / scored_weight) * 100.0, 2) if scored_weight > 0 else 0.0

    if total_crit > 0:
        acceptance, rework = "Rejected", "Major"
    elif total_maj > 0:
        acceptance, rework = "Major Revision Required", "Moderate"
    elif total_min > 0:
        acceptance, rework = "Accepted with Minor Fixes", "Minor"
    else:
        acceptance, rework = "Accepted", "None"

    if "F1" in unverified_criteria:
        confidence = "Low"
    elif unverified_criteria:
        confidence = "Medium"
    else:
        confidence = "High"

    result = {
        "run_id": report.get("run_id", run_dir.name),
        "implementer": data["implementer"],
        "evaluator": data["evaluator"],
        "verdict": verdict,
        "total_score": total_score,
        "acceptance": acceptance,
        "rework": rework,
        "confidence": confidence,
        "counted_defects": {"critical": total_crit, "major": total_maj, "minor": total_min},
        "dimensions": dim_results,
        "findings": all_findings,
    }

    # Render evaluation.md
    plan_rows = "\n".join(
        f"| `{p.get('id', '?')}` | {p.get('item', '')} | {p['importance']} | {p['completion']}% | {p['evidence']} |"
        for p in plan
    )
    dim_rows = "\n".join(
        f"| {d['dimension']} | {d['weight']} | {d['grade'] if d['grade'] is not None else '-'} | {d['meaning']} | {d['points']:.2f} |"
        for d in dim_results
    )
    if all_findings:
        find_rows = "\n".join(
            f"| `{f['criterion']}` | **{f['severity']}** | `{f['root_cause']}` | `{f['where']}` | {f['what']} | {f['fix']} |"
            for f in all_findings
        )
    else:
        find_rows = "| *(none)* | - | - | - | - | - |"

    eval_md = f"""# Evaluation Report — `{result['run_id']}`

- **Score:** **{total_score:.2f} / 100**
- **Acceptance:** **{acceptance}** (Rework: `{rework}`, Confidence: `{confidence}`)
- **Checker Verdict:** `{verdict}`
- **Implementer / Evaluator:** `{data['implementer']}` / `{data['evaluator']}`
- **Counted Defects:** critical=`{total_crit}`, major=`{total_maj}`, minor=`{total_min}`

## Plan Adherence
| ID | Item | Importance | Completion | Evidence |
| :--- | :--- | :---: | :---: | :--- |
{plan_rows}

## Scorecard
| Dimension | Weight | Grade (0-4) | Status | Points |
| :--- | :---: | :---: | :--- | ---: |
{dim_rows}

## Findings
| Criterion | Severity | Root Cause | Location | Defect | Recommended Fix |
| :--- | :--- | :--- | :--- | :--- | :--- |
{find_rows}

## Assessments
- **Planner Assessment:** {data['planner_assessment']}
- **Overall Assessment:** {data['overall']}
- **Verification Limitations:** {data.get('limitations', 'None.')}
"""
    return result, eval_md


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate score.json against measured checks and render evaluation.md")
    parser.add_argument("run_id", help="Run ID folder name inside audit_logs/ (or path to run directory)")
    parser.add_argument("--audit-root", type=Path, default=AUDIT_ROOT)
    args = parser.parse_args()

    run_dir = Path(args.run_id)
    if not run_dir.exists():
        run_dir = args.audit_root / args.run_id
    if not run_dir.is_dir():
        raise SystemExit(f"Run directory not found: {run_dir}")

    try:
        result, eval_md = score_run(run_dir)
    except ValueError as exc:
        print(f"[score][ERROR] {exc}", file=sys.stderr)
        return 2

    (run_dir / "score_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (run_dir / "evaluation.md").write_text(eval_md, encoding="utf-8")
    index_runs.rebuild_index(args.audit_root)

    print(
        f"SCORE ACCEPTED: {result['total_score']:.2f}/100 | {result['acceptance']} "
        f"(confidence={result['confidence']}, verdict={result['verdict']}) -> {run_dir / 'evaluation.md'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
