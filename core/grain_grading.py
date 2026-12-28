"""Pure rule-based grain quality grading helpers for YOLOv5 detections.

Thresholds are prototype grading bands intended for demo/screening only and
should be calibrated against official mandi / Agmark / FCI standards before
commercial use.
"""


def grade_grain_detections(detections):
    """Compute counts, percentages, and a prototype Grade (A/B/C/Ungraded)."""
    healthy_count = 0
    bad_count = 0
    impurity_count = 0

    for item in detections or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("name") or "").strip().lower()
        if label == "healthy seed":
            healthy_count += 1
        elif label == "bad seed":
            bad_count += 1
        elif label == "impurity":
            impurity_count += 1

    total = healthy_count + bad_count + impurity_count
    if total == 0:
        return {
            "healthy_count": 0,
            "bad_count": 0,
            "impurity_count": 0,
            "total_count": 0,
            "healthy_pct": 0.0,
            "bad_pct": 0.0,
            "impurity_pct": 0.0,
            "grade": "Ungraded",
            "tone": "slate",
            "summary": "No wheat grains or impurities were detected in the image.",
        }

    healthy_pct = round((healthy_count / total) * 100.0, 1)
    bad_pct = round((bad_count / total) * 100.0, 1)
    impurity_pct = round((impurity_count / total) * 100.0, 1)

    if healthy_pct >= 90.0 and impurity_pct <= 2.0:
        grade, tone = "Grade A", "green"
    elif healthy_pct >= 75.0 and impurity_pct <= 5.0:
        grade, tone = "Grade B", "amber"
    else:
        grade, tone = "Grade C", "red"

    summary = (
        f"{grade}: {healthy_count} Healthy ({healthy_pct}%), "
        f"{bad_count} Bad ({bad_pct}%), {impurity_count} Impurities ({impurity_pct}%)."
    )
    return {
        "healthy_count": healthy_count,
        "bad_count": bad_count,
        "impurity_count": impurity_count,
        "total_count": total,
        "healthy_pct": healthy_pct,
        "bad_pct": bad_pct,
        "impurity_pct": impurity_pct,
        "grade": grade,
        "tone": tone,
        "summary": summary,
    }
