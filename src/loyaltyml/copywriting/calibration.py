"""Judge calibration against marketer labels.

Cohen's kappa is agreement corrected for chance: (p_observed - p_expected) / (1 - p_expected), where p_expected
is the agreement two raters would reach by labelling at random with their own pass rates. A judge that passes
90% of drafts agrees with a marketer who also passes 90% most of the time by luck alone; kappa does not give it
credit for that. A criterion is automated only when its kappa is at least 0.6 on the labelled set.
"""
from __future__ import annotations

import numpy as np
import psycopg

from ..params import KAPPA_THRESHOLD
from .judge import ALL_CRITERIA, CRITERIA, Judge


def cohen_kappa(a, b) -> float:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe = float(pa * pb + (1 - pa) * (1 - pb))
    return 1.0 if pe == 1.0 else (po - pe) / (1.0 - pe)


def calibrate(conn: psycopg.Connection, judge: Judge, rubric: str = "v2", save: bool = True) -> dict:
    """Score every labelled draft with the judge and measure agreement per criterion. Runs as the platform role."""
    rows = conn.execute(
        """SELECT l.payload, l.labels, o.value_phrase, o.title, o.exclusions, b.voice
             FROM judge_labels l JOIN offers o ON o.id = l.offer_id JOIN brands b ON b.id = l.brand_id
            ORDER BY l.id""").fetchall()
    out = {"rubric": rubric, "n": len(rows), "criteria": {}}
    for c in ALL_CRITERIA:
        human = [r["labels"][c] for r in rows]
        model = [judge.score(r["payload"], r, r["voice"], c, rubric).passed for r in rows]
        k = cohen_kappa(model, human)
        agree = float(np.mean(np.array(model) == np.array(human)))
        automated = k >= KAPPA_THRESHOLD
        out["criteria"][c] = {"kappa": k, "agreement": agree, "automated": automated,
                              "judge_pass_rate": float(np.mean(model)), "marketer_pass_rate": float(np.mean(human))}
        if save:
            conn.execute(
                """INSERT INTO judge_calibrations (rubric_version, criterion, kappa, agreement, n, automated)
                   VALUES (%s, %s, %s, %s, %s, %s)""", (rubric, c, k, agree, len(rows), automated))
    return out


def automated_criteria(conn: psycopg.Connection, rubric: str = "v2") -> list[str]:
    """Criteria whose latest calibration cleared the bar. With no calibration yet, nothing is automated."""
    rows = conn.execute(
        """SELECT DISTINCT ON (criterion) criterion, automated FROM judge_calibrations
            WHERE rubric_version = %s ORDER BY criterion, id DESC""", (rubric,)).fetchall()
    ok = {r["criterion"] for r in rows if r["automated"]}
    return [c for c in ALL_CRITERIA if c in ok]


__all__ = ["cohen_kappa", "calibrate", "automated_criteria", "CRITERIA"]
