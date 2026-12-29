"""Rule-based grain quality grading helpers reconciling all model outcomes.

Accounts for healthy, bad, impurity (including external YOLOv8n foreign-matter
detections), uncertain (low-confidence crops), and unscored (over-cap dense
piles) so grades are never inflated when coverage is low or predictions are
uncertain. Thresholds are prototype bands only, not official mandi standards.
"""

MIN_SCORED_COVERAGE_PCT = 50.0
MAX_UNCERTAIN_PCT = 25.0


def grade_grain_detections(detections, external_impurity_count=0):
    """Compute counts, coverage, percentages, and a gated Grade."""
    healthy_count = 0
    bad_count = 0
    det_impurity_count = 0
    uncertain_count = 0
    unscored_count = 0

    for item in detections or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("name") or "").strip().lower()
        if label == "healthy seed":
            healthy_count += 1
        elif label == "bad seed":
            bad_count += 1
        elif label == "impurity":
            det_impurity_count += 1
        elif label == "uncertain":
            uncertain_count += 1
        elif label == "unscored":
            unscored_count += 1

    ext_imp = max(0, int(external_impurity_count or 0))
    # Use the stronger impurity count without double-counting overlapping boxes
    impurity_count = max(det_impurity_count, ext_imp)
    impurity_source = "YOLOv8n" if ext_imp > det_impurity_count else "detector"

    scored_total = healthy_count + bad_count + det_impurity_count + uncertain_count
    detected_total = scored_total + unscored_count

    if scored_total == 0:
        return {
            "healthy_count": 0,
            "bad_count": 0,
            "impurity_count": impurity_count,
            "uncertain_count": 0,
            "unscored_count": unscored_count,
            "total_count": 0,
            "detected_total": detected_total,
            "coverage_pct": 0.0,
            "healthy_pct": 0.0,
            "bad_pct": 0.0,
            "impurity_pct": 0.0,
            "uncertain_pct": 0.0,
            "impurity_source": impurity_source,
            "grade": "Ungraded",
            "tone": "slate",
            "summary": (
                f"No scorable wheat grains detected ({impurity_count} external impurities found)."
                if impurity_count > 0
                else "No wheat grains or impurities were detected in the image."
            ),
        }

    # Include external impurities in denominator only when larger than detector impurities
    grade_denom = scored_total + max(0, ext_imp - det_impurity_count)
    healthy_pct = round((healthy_count / grade_denom) * 100.0, 1)
    bad_pct = round((bad_count / grade_denom) * 100.0, 1)
    impurity_pct = round((impurity_count / grade_denom) * 100.0, 1)
    uncertain_pct = round((uncertain_count / scored_total) * 100.0, 1)
    coverage_pct = round((scored_total / detected_total) * 100.0, 1) if detected_total else 100.0

    if unscored_count > 0 and coverage_pct < MIN_SCORED_COVERAGE_PCT:
        grade, tone = "Sampled Only", "amber"
        summary = (
            f"Sampled Only ({scored_total}/{detected_total} scored, {coverage_pct}%): "
            f"{healthy_count} Healthy, {bad_count} Bad, {impurity_count} Impurities ({impurity_source}), "
            f"{uncertain_count} Uncertain, {unscored_count} Unscored."
        )
    elif uncertain_pct > MAX_UNCERTAIN_PCT:
        grade, tone = "Inconclusive", "amber"
        summary = (
            f"Inconclusive ({uncertain_count}/{scored_total} uncertain, {uncertain_pct}%): "
            f"{healthy_count} Healthy, {bad_count} Bad, {impurity_count} Impurities, "
            f"{uncertain_count} Uncertain."
        )
    else:
        if healthy_pct >= 90.0 and impurity_pct <= 2.0 and uncertain_pct <= 10.0:
            grade, tone = "Grade A", "green"
        elif healthy_pct >= 75.0 and impurity_pct <= 5.0:
            grade, tone = "Grade B", "amber"
        else:
            grade, tone = "Grade C", "red"

        parts = [
            f"{healthy_count} Healthy ({healthy_pct}%)",
            f"{bad_count} Bad ({bad_pct}%)",
            f"{impurity_count} Impurities ({impurity_pct}%)",
        ]
        if uncertain_count > 0:
            parts.append(f"{uncertain_count} Uncertain ({uncertain_pct}%)")
        if unscored_count > 0:
            parts.append(f"{unscored_count} Unscored")
        summary = f"{grade}: " + ", ".join(parts) + "."

    return {
        "healthy_count": healthy_count,
        "bad_count": bad_count,
        "impurity_count": impurity_count,
        "uncertain_count": uncertain_count,
        "unscored_count": unscored_count,
        "total_count": scored_total,
        "detected_total": detected_total,
        "coverage_pct": coverage_pct,
        "healthy_pct": healthy_pct,
        "bad_pct": bad_pct,
        "impurity_pct": impurity_pct,
        "uncertain_pct": uncertain_pct,
        "impurity_source": impurity_source,
        "grade": grade,
        "tone": tone,
        "summary": summary,
    }
