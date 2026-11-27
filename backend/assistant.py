"""AI Quality Assistant — answers natural language questions about inspection data.

Flow:
  1. Query DB deterministically → compute stats
  2. Build structured context (no raw SQL exposed to LLM)
  3. Ask Ollama to explain the stats in natural language
  4. Graceful fallback: return computed stats when LLM unavailable

The LLM never executes queries, never accesses raw data, and never modifies records.
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ROOT    = Path(__file__).resolve().parents[1]
THRESHOLDS_PATH = PROJECT_ROOT / "demo_data" / "thresholds.json"
_OLLAMA_TIMEOUT = 45


# ── Statistics helpers ─────────────────────────────────────────────────────────

def _load_thresholds() -> dict[str, float]:
    try:
        with THRESHOLDS_PATH.open(encoding="utf-8") as fh:
            d = json.load(fh)
        return {"low": float(d["low_threshold"]), "high": float(d["high_threshold"])}
    except Exception:
        return {"low": 0.3413, "high": 0.4618}


def _today_prefix() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def gather_statistics(db: Any) -> dict[str, Any]:
    """Compute all statistics deterministically from live DB data. No LLM involved."""
    inspections = db.list_inspections()
    tickets     = db.list_tickets()
    reviews     = db.list_reviews()
    today       = _today_prefix()

    today_rows = [
        r for r in inspections
        if str(r.get("created_at", "")).startswith(today)
    ]
    total = len(inspections)

    decisions: dict[str, int] = {}
    today_decisions: dict[str, int] = {}
    for d in ("normal", "uncertain", "defect"):
        decisions[d]       = sum(str(r.get("decision", "")).lower() == d for r in inspections)
        today_decisions[d] = sum(str(r.get("decision", "")).lower() == d for r in today_rows)

    defect_rate       = decisions["defect"] / total if total > 0 else 0
    today_defect_rate = today_decisions["defect"] / len(today_rows) if today_rows else 0

    # Defect-type frequency from tickets
    type_counts: dict[str, int] = {}
    for t in tickets:
        dt = str(t.get("defect_type") or "unknown")
        type_counts[dt] = type_counts.get(dt, 0) + 1
    most_common = max(type_counts, key=type_counts.get) if type_counts else None

    # Pending reviews
    pending_reviews = sum(
        1 for r in reviews
        if not r.get("reviewed_at")
        and str(r.get("reviewer_label") or "").strip().lower() in ("", "quality_control")
    )

    thresholds = _load_thresholds()

    return {
        "today_date":          today,
        "total_inspections":   total,
        "today_total":         len(today_rows),
        "decisions":           decisions,
        "today_decisions":     today_decisions,
        "defect_rate_pct":     round(defect_rate * 100, 1),
        "today_defect_rate_pct": round(today_defect_rate * 100, 1),
        "open_tickets":        sum(t.get("status") == "open" for t in tickets),
        "total_tickets":       len(tickets),
        "defect_type_counts":  type_counts,
        "most_common_defect":  most_common,
        "pending_reviews":     pending_reviews,
        "low_threshold":       thresholds["low"],
        "high_threshold":      thresholds["high"],
    }


def _inspection_context_text(db: Any, inspection_id: str) -> str:
    """Short text summary of one inspection for LLM context."""
    rows = db.list_inspections()
    insp = next((r for r in rows if str(r.get("id")) == inspection_id), None)
    if not insp:
        return f"Inspection {inspection_id} was not found."

    tickets = db.list_tickets(inspection_id=insp["id"])
    reviews = db.list_reviews(inspection_id=insp["id"])

    parts = [
        f"Inspection {inspection_id}:",
        f"  Decision: {insp.get('decision')}",
        f"  Anomaly score: {insp.get('score')}",
        f"  Timestamp: {insp.get('created_at')}",
    ]
    if tickets:
        t = tickets[0]
        parts.append(
            f"  Defect type: {t.get('defect_type')}  "
            f"(severity: {t.get('severity')}, ticket status: {t.get('status')})"
        )
    if reviews:
        r = reviews[0]
        label = r.get("reviewer_label") or "not yet reviewed"
        parts.append(f"  Human review: {label}")
    return "\n".join(parts)


# ── Plain-language fallback (no LLM) ──────────────────────────────────────────

def _data_summary(stats: dict, q_lower: str, inspection_id: str | None, db: Any) -> str:
    today = stats["today_date"]

    if "today" in q_lower and "inspect" in q_lower:
        td = stats["today_decisions"]
        return (
            f"Today ({today}): {stats['today_total']} inspections — "
            f"{td['normal']} normal, {td['uncertain']} uncertain, "
            f"{td['defect']} defect ({stats['today_defect_rate_pct']}% defect rate)."
        )
    if "defect rate" in q_lower:
        d = stats["decisions"]
        return (
            f"Overall defect rate: {stats['defect_rate_pct']}% "
            f"({d['defect']} defects out of {stats['total_inspections']} inspections)."
        )
    if any(w in q_lower for w in ("frequent", "common", "most")):
        counts = stats["defect_type_counts"]
        if not counts:
            return "No defect tickets have been recorded yet."
        sorted_types = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        lines = [f"  {dt}: {cnt}" for dt, cnt in sorted_types[:5]]
        return "Defect type frequency:\n" + "\n".join(lines)
    if "review" in q_lower:
        return f"{stats['pending_reviews']} inspection(s) are currently pending human review."
    if inspection_id and any(w in q_lower for w in ("why", "classif", "defect", "explain")):
        return _inspection_context_text(db, inspection_id)
    if "report" in q_lower:
        d = stats["decisions"]
        return (
            f"Quality Report — {today}\n"
            f"Total inspections (all time): {stats['total_inspections']}\n"
            f"Today: {stats['today_total']}\n"
            f"Decisions — normal: {d['normal']}, uncertain: {d['uncertain']}, defect: {d['defect']}\n"
            f"Overall defect rate: {stats['defect_rate_pct']}%\n"
            f"Today defect rate: {stats['today_defect_rate_pct']}%\n"
            f"Open tickets: {stats['open_tickets']}\n"
            f"Pending reviews: {stats['pending_reviews']}\n"
            f"Most common defect type: {stats['most_common_defect'] or 'none'}"
        )
    # General fallback
    d = stats["decisions"]
    return (
        f"Total: {stats['total_inspections']} inspections | "
        f"Normal: {d['normal']} | Uncertain: {d['uncertain']} | Defect: {d['defect']} "
        f"({stats['defect_rate_pct']}%) | "
        f"Open tickets: {stats['open_tickets']} | Pending reviews: {stats['pending_reviews']}"
    )


# ── LLM call ───────────────────────────────────────────────────────────────────

def _ask_ollama(system_prompt: str, user_message: str) -> str:
    from dotenv import load_dotenv
    import requests as _req

    load_dotenv(PROJECT_ROOT / ".env")
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if provider != "ollama":
        raise RuntimeError("LLM_PROVIDER is not ollama.")

    model   = os.getenv("LLM_MODEL",     "qwen3:1.7b").strip()
    api_url = os.getenv("OLLAMA_API_URL", "http://localhost:11434/api/chat").strip()

    payload = {
        "model": model, "stream": False, "temperature": 0, "think": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ],
    }
    resp = _req.post(api_url, json=payload, timeout=_OLLAMA_TIMEOUT,
                     headers={"Content-Type": "application/json"})
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "").strip()


# ── Public API ─────────────────────────────────────────────────────────────────

def answer_question(
    db: Any,
    question: str,
    inspection_id: str | None = None,
) -> dict[str, Any]:
    """
    Answer a natural language quality question using DB data + optional LLM.

    Returns:
        answer       — text answer (LLM or rule-based)
        data_summary — plain computed data for display
        llm_used     — bool
        stats        — raw stats dict
    """
    q_lower = question.lower().strip()
    stats   = gather_statistics(db)
    summary = _data_summary(stats, q_lower, inspection_id, db)

    # Build structured context for the LLM (no raw DB objects, no secrets)
    ctx: dict[str, Any] = {
        "statistics":   stats,
        "question":     question,
    }
    if inspection_id:
        ctx["inspection_context"] = _inspection_context_text(db, inspection_id)

    system = (
        "You are an AI quality assistant for an industrial bottle inspection system. "
        "Answer the user's question using ONLY the provided inspection statistics and context data. "
        "Never fabricate numbers. If information is not in the data, say so. "
        "Be concise (under 150 words). Do not make decisions for the user. "
        "Format numbers clearly."
    )
    user_msg = f"Data:\n{json.dumps(ctx, indent=2, default=str)}\n\nQuestion: {question}"

    try:
        answer = _ask_ollama(system, user_msg)
        llm_used = True
    except Exception as exc:
        logger.warning("Assistant LLM unavailable (%s) — using computed data.", exc)
        answer   = summary + "\n\n(LLM unavailable — showing computed data only.)"
        llm_used = False

    return {
        "answer":       answer,
        "data_summary": summary,
        "llm_used":     llm_used,
        "stats":        stats,
    }
