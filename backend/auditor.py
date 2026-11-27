"""AI Quality Auditor — LangGraph workflow + Ollama explanation.

Workflow:  load_inspection → validate_evidence → generate_explanation → END

Rule-based steps: load_inspection, validate_evidence (deterministic, no LLM)
LLM step:        generate_explanation (Ollama; graceful rule-based fallback)

Audit results are dicts returned to the caller (stored in app.state.audit_cache).
No DB writes are made; the original inspection decision is never modified.
"""

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

logger = logging.getLogger(__name__)

PROJECT_ROOT  = Path(__file__).resolve().parents[1]
THRESHOLDS_PATH = PROJECT_ROOT / "demo_data" / "thresholds.json"

_OLLAMA_TIMEOUT  = 45
_FALLBACK_NOTE   = "(LLM unavailable — rule-based analysis)"


# ── State ──────────────────────────────────────────────────────────────────────

class AuditState(TypedDict, total=False):
    db:            Any
    inspection_id: str

    # Loaded from DB
    inspection:    dict
    ticket:        dict | None
    review:        dict | None
    decision_log:  list

    # Evidence
    score:            float
    low_threshold:    float
    high_threshold:   float
    score_band:       str          # "normal" | "uncertain" | "defect"
    original_decision: str
    defect_type:      str | None
    severity:         str | None
    reviewer_label:   str | None
    is_reviewed:      bool

    # Computed
    conflicts:        list[str]
    potential_fp:     list[str]
    evidence_summary: str

    # LLM or rule output
    explanation:       str
    root_causes:       list[str]
    corrective_action: str
    audit_source:      str         # "llm" | "rule_fallback"

    # Final
    audit_recommendation:  str    # "PASS" | "DEFECT" | "REVIEW"
    requires_human_review: bool
    audit_timestamp:       str
    error:                 str | None


# ── Helpers ────────────────────────────────────────────────────────────────────

def _load_thresholds() -> dict[str, float]:
    try:
        with THRESHOLDS_PATH.open(encoding="utf-8") as fh:
            d = json.load(fh)
        return {
            "low_threshold":  float(d["low_threshold"]),
            "high_threshold": float(d["high_threshold"]),
        }
    except Exception:
        return {"low_threshold": 0.3413, "high_threshold": 0.4618}


def _is_pending(review: dict) -> bool:
    label = str(review.get("reviewer_label") or "").strip().lower()
    return not label or (label == "quality_control" and not review.get("reviewed_at"))


# ── Graph nodes ────────────────────────────────────────────────────────────────

def _load_inspection_node(state: AuditState) -> dict[str, Any]:
    db  = state["db"]
    iid = str(state["inspection_id"])

    rows = db.list_inspections()
    inspection = next((r for r in rows if str(r.get("id")) == iid), None)
    if inspection is None:
        return {"error": f"Inspection {iid} was not found in the database."}

    tickets = db.list_tickets(inspection_id=inspection["id"])
    reviews = db.list_reviews(inspection_id=inspection["id"])
    logs    = db.list_log(inspection_id=inspection["id"])

    thresholds = _load_thresholds()
    low  = thresholds["low_threshold"]
    high = thresholds["high_threshold"]
    score = float(inspection.get("score", 0))

    if score < low:
        band = "normal"
    elif score < high:
        band = "uncertain"
    else:
        band = "defect"

    ticket        = tickets[0] if tickets else None
    review        = reviews[0] if reviews else None
    reviewer_label = review.get("reviewer_label", "") if review else None
    is_reviewed   = bool(review and review.get("reviewed_at"))

    logs.sort(key=lambda r: str(r.get("created_at", "")))

    return {
        "inspection":       inspection,
        "ticket":           ticket,
        "review":           review,
        "decision_log":     logs,
        "score":            score,
        "low_threshold":    low,
        "high_threshold":   high,
        "score_band":       band,
        "original_decision": str(inspection.get("decision", "")).lower(),
        "defect_type":      ticket.get("defect_type") if ticket else None,
        "severity":         ticket.get("severity")    if ticket else None,
        "reviewer_label":   reviewer_label,
        "is_reviewed":      is_reviewed,
        "error":            None,
    }


def _validate_evidence_node(state: AuditState) -> dict[str, Any]:
    if state.get("error"):
        return {}

    score    = state["score"]
    band     = state["score_band"]
    decision = state["original_decision"]
    low      = state["low_threshold"]
    high     = state["high_threshold"]
    defect_type    = state.get("defect_type")
    reviewer_label = state.get("reviewer_label", "")
    is_reviewed    = state.get("is_reviewed", False)

    conflicts:  list[str] = []
    potential_fp: list[str] = []

    # Decision vs score-band alignment
    if decision == "defect" and band == "normal":
        conflicts.append(
            f"Decision is 'defect' but DINOv2 score ({score:.5f}) is below the "
            f"normal threshold ({low:.4f}). Possible false positive from a non-DINOv2 detector."
        )
        potential_fp.append(
            "Score is in the normal range despite a defect classification."
        )

    if decision == "normal" and band == "defect":
        conflicts.append(
            f"Decision is 'normal' but DINOv2 score ({score:.5f}) exceeds the "
            f"defect threshold ({high:.4f})."
        )

    if decision == "defect" and not defect_type:
        conflicts.append(
            "Defect decision recorded but no defect type was assigned (ticket may be missing)."
        )

    # Human reviewer disagreement
    if is_reviewed and reviewer_label and reviewer_label not in ("", "quality_control"):
        if reviewer_label != decision:
            conflicts.append(
                f"Human reviewer classified as '{reviewer_label}' but the original "
                f"decision was '{decision}'."
            )

    # Borderline score (within 5% of defect threshold)
    margin = (high - low) * 0.05
    if abs(score - high) < margin:
        potential_fp.append(
            f"Score ({score:.5f}) is within 5% of the defect threshold ({high:.4f}) — "
            "borderline result, prone to threshold sensitivity."
        )

    # Build plain-text evidence summary
    parts = [
        f"DINOv2 score: {score:.5f}  (normal <{low:.4f} | defect ≥{high:.4f})",
        f"Score band: {band}",
        f"Original decision: {decision}",
    ]
    if defect_type:
        parts.append(
            f"Defect type: {defect_type}  (severity: {state.get('severity') or 'unknown'})"
        )
    if is_reviewed:
        parts.append(f"Human review completed: {reviewer_label or 'label missing'}")
    elif state.get("review"):
        parts.append("Human review: pending")
    else:
        parts.append("Human review: not requested")

    return {
        "conflicts":        conflicts,
        "potential_fp":     potential_fp,
        "evidence_summary": " | ".join(parts),
    }


def _generate_explanation_node(state: AuditState) -> dict[str, Any]:
    if state.get("error"):
        return {}

    score    = state["score"]
    band     = state["score_band"]
    decision = state["original_decision"]
    high     = state["high_threshold"]
    conflicts       = state.get("conflicts", [])
    reviewer_label  = state.get("reviewer_label", "")
    is_reviewed     = state.get("is_reviewed", False)

    # Deterministic recommendation
    if is_reviewed and reviewer_label and reviewer_label not in ("", "quality_control"):
        recommendation = reviewer_label.upper()
    elif conflicts and decision == "defect" and band == "normal":
        recommendation = "REVIEW"
    elif band == "defect":
        recommendation = "DEFECT"
    elif band == "uncertain" or decision == "uncertain":
        recommendation = "REVIEW"
    else:
        recommendation = "PASS"

    requires_review = recommendation == "REVIEW" or bool(conflicts)

    # LLM explanation attempt
    try:
        expl, causes, action, src = _ask_ollama_audit(state, recommendation)
    except Exception as exc:
        logger.warning("Audit LLM unavailable (%s) — using rule-based explanation.", exc)
        expl   = _rule_explanation(state, recommendation)
        causes = _rule_causes(state)
        action = _rule_action(recommendation)
        src    = "rule_fallback"

    return {
        "audit_recommendation":  recommendation,
        "requires_human_review": requires_review,
        "explanation":           expl,
        "root_causes":           causes,
        "corrective_action":     action,
        "audit_source":          src,
        "audit_timestamp":       datetime.now(timezone.utc).isoformat(),
    }


# ── LLM call ───────────────────────────────────────────────────────────────────

def _ask_ollama_audit(
    state: AuditState,
    recommendation: str,
) -> tuple[str, list[str], str, str]:
    """Call Ollama for a JSON audit explanation. Raises on failure."""
    from dotenv import load_dotenv
    import requests as _req

    load_dotenv(PROJECT_ROOT / ".env")
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if provider != "ollama":
        raise RuntimeError("LLM_PROVIDER is not ollama.")

    model   = os.getenv("LLM_MODEL",      "qwen3:1.7b").strip()
    api_url = os.getenv("OLLAMA_API_URL",  "http://localhost:11434/api/chat").strip()

    ctx = {
        "anomaly_score":    round(state["score"], 5),
        "score_band":       state["score_band"],
        "decision":         state["original_decision"],
        "defect_type":      state.get("defect_type"),
        "severity":         state.get("severity"),
        "reviewer_decision":state.get("reviewer_label") if state.get("is_reviewed") else None,
        "audit_recommendation": recommendation,
        "conflicts":        state.get("conflicts", []),
        "potential_false_positives": state.get("potential_fp", []),
    }

    system = (
        "You are an AI quality auditor for an industrial bottle inspection system. "
        "Given numerical inspection evidence, write a concise audit report. "
        "Rules: (1) Do not alter the original detector decision. "
        "(2) Do not fabricate data or scores. "
        "(3) State root causes as hypotheses, not confirmed facts. "
        "(4) Keep explanation under 200 words. "
        'Return exactly one JSON object: '
        '{"explanation": "...", "root_causes": ["...", ...], "corrective_action": "..."}'
    )

    payload = {
        "model": model, "stream": False, "temperature": 0,
        "format": "json", "think": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": json.dumps(ctx, allow_nan=False)},
        ],
    }

    resp = _req.post(api_url, json=payload, timeout=_OLLAMA_TIMEOUT,
                     headers={"Content-Type": "application/json"})
    resp.raise_for_status()
    content = resp.json().get("message", {}).get("content", "")
    parsed  = json.loads(content)

    expl   = str(parsed.get("explanation",     "")).strip()[:800]
    causes = [str(c).strip() for c in parsed.get("root_causes", []) if str(c).strip()][:5]
    action = str(parsed.get("corrective_action", "")).strip()[:400]

    if not expl:
        raise ValueError("LLM returned an empty explanation.")

    return expl, causes, action, "llm"


# ── Rule-based fallbacks ───────────────────────────────────────────────────────

def _rule_explanation(state: AuditState, recommendation: str) -> str:
    score    = state["score"]
    band     = state["score_band"]
    decision = state["original_decision"]
    conflicts = state.get("conflicts", [])
    defect_type = state.get("defect_type")
    low  = state["low_threshold"]
    high = state["high_threshold"]

    parts = [
        f"DINOv2 anomaly score {score:.5f} places this inspection in the '{band}' "
        f"band (normal <{low:.4f}, defect ≥{high:.4f}).",
        f"The detector decision was '{decision}'.",
    ]
    if conflicts:
        parts.append(f"Conflict detected: {conflicts[0]}")
    if defect_type:
        parts.append(f"The agent classified this as '{defect_type}'.")
    parts.append(f"Audit recommendation: {recommendation}. {_FALLBACK_NOTE}")
    return " ".join(parts)


def _rule_causes(state: AuditState) -> list[str]:
    band        = state["score_band"]
    defect_type = state.get("defect_type")
    if band == "defect":
        if defect_type == "contamination":
            return ["Hypothesis: surface contamination from the production line."]
        if defect_type == "broken_or_chipped_bottle":
            return ["Hypothesis: mechanical damage during filling, capping, or transport."]
        return ["Hypothesis: uncharacterised surface anomaly detected by the DINOv2 scorer."]
    if band == "uncertain":
        return [
            "Hypothesis: borderline anomaly near the detection threshold.",
            "Hypothesis: lighting or positioning variation during capture.",
        ]
    return ["No significant anomaly pattern was detected by DINOv2."]


def _rule_action(recommendation: str) -> str:
    if recommendation == "DEFECT":
        return "Remove from production line. Inspect physically. Create a ticket if confirmed."
    if recommendation == "REVIEW":
        return "Flag for human quality review before accepting or rejecting this bottle."
    return "No immediate action required. Continue normal production flow."


# ── Graph ──────────────────────────────────────────────────────────────────────

def _build_graph():
    g = StateGraph(AuditState)
    g.add_node("load_inspection",    _load_inspection_node)
    g.add_node("validate_evidence",  _validate_evidence_node)
    g.add_node("generate_explanation", _generate_explanation_node)
    g.set_entry_point("load_inspection")
    g.add_edge("load_inspection",    "validate_evidence")
    g.add_edge("validate_evidence",  "generate_explanation")
    g.add_edge("generate_explanation", END)
    return g.compile()


_GRAPH = _build_graph()


# ── Public API ─────────────────────────────────────────────────────────────────

def run_audit(db: Any, inspection_id: str) -> dict[str, Any]:
    """Run AI audit on a saved inspection. Returns the full audit result dict."""
    started = time.perf_counter()
    state   = _GRAPH.invoke({"db": db, "inspection_id": str(inspection_id)})

    if state.get("error"):
        return {
            "inspection_id": inspection_id,
            "error":         state["error"],
            "audit_source":  "error",
            "audit_timestamp": datetime.now(timezone.utc).isoformat(),
        }

    return {
        "inspection_id":        inspection_id,
        "audit_timestamp":      state.get("audit_timestamp", datetime.now(timezone.utc).isoformat()),
        "original_decision":    state.get("original_decision"),
        "audit_recommendation": state.get("audit_recommendation"),
        "score":                state.get("score"),
        "score_band":           state.get("score_band"),
        "low_threshold":        state.get("low_threshold"),
        "high_threshold":       state.get("high_threshold"),
        "evidence_summary":     state.get("evidence_summary"),
        "conflicts":            state.get("conflicts", []),
        "potential_false_positives": state.get("potential_fp", []),
        "explanation":          state.get("explanation"),
        "root_causes":          state.get("root_causes", []),
        "corrective_action":    state.get("corrective_action"),
        "requires_human_review": state.get("requires_human_review", False),
        "audit_source":         state.get("audit_source", "unknown"),
        "ticket":               state.get("ticket"),
        "review":               state.get("review"),
        "processing_seconds":   round(time.perf_counter() - started, 3),
    }
