# GPT Training / Session Summary

This document captures the project context, rules, architecture, and implementation notes established in the current session so it can be reused for teaching or future GPT prompts.

## 1. Project identity

Project name: Vision Transformer-Based Visual Defect Detection and Quality Inspection Agent

Type: college capstone, "Project 12"

Goal: build an industrial visual defect inspection flow that learns what a normal product looks like, highlights defects, and can create tickets/reports for human review.

## 2. High-level architecture

### Detector layer
- Folder: [detector/](detector/)
- Runs only on Google Colab.
- Uses DINOv2 + FAISS for visual defect detection.
- Produces:
  - [demo_data/detections.csv](demo_data/detections.csv)
  - [demo_data/heatmaps/](demo_data/heatmaps/)
  - [demo_data/thresholds.json](demo_data/thresholds.json)
- This code must not be imported or run on this Windows laptop.

### Dashboard layer
- Frontend: [frontend/](frontend/)
- Stack: React + Vite
- Backend: [backend/](backend/)
- The dashboard is a browser app, but the backend owns Supabase access and file serving rules.
- The legacy app folder must be left untouched.

### Agent + backend layer
- Agent folder: [agent/](agent/)
- Backend folder: [backend/](backend/)
- Tests folder: [tests/](tests/)
- These run on this Windows laptop inside the project virtual environment.

## 3. Current runtime constraints and project rules

### Environment rules
- Use the project virtual environment: `.venv`
- This is a Windows environment with a Windows Application Control policy that blocks packages with compiled DLLs.
- `torch` and `pyarrow` are blocked, which also makes `pandas` unusable in this project context.

### Allowed imports by area
In [agent/](agent/) and the legacy [app/](app/) folder use only:
- Python standard library
- `requests`
- `python-dotenv`
- `langgraph`
- `pytest`
- `streamlit` only if `import streamlit` works

In [backend/](backend/) and [tests/](tests/) also allow:
- `fastapi`
- plain `uvicorn` (never `uvicorn[standard]`)
- `httpx`
- `pytest`

Forbidden imports in [agent/](agent/), [app/](app/), [backend/](backend/), and [tests/](tests/):
- `pandas`, `numpy`, `pyarrow`, `torch`, `cv2`, `scikit-learn`, `supabase`

Important note:
- `Pillow` is allowed only inside a `try/except` with fallback handling.

### Business/data rules
- The frontend must never contain or receive Supabase keys.
- All Supabase access must go through the backend using [agent/db.py](agent/db.py).
- The backend may serve image files only from [data/mvtec/](data/mvtec/) and [demo_data/](demo_data/).
- The backend must resolve and verify every requested path stays inside the allowed folder to stop path traversal.
- Never open, print, log, copy, or commit `.env`.
- Secrets `SUPABASE_URL` and `SUPABASE_SECRET_KEY` live in `.env`, which is gitignored.
- Send the key only in the `apikey` header.
- Never use `git add -f`.

Before any commit:
- run `git status`
- confirm `.env`, [data/](data/), [results/](results/), and `.venv/` are not staged
- if any of them are staged, stop and tell the user

## 4. Supabase schema and database contract

The database is Supabase (hosted Postgres), accessed through the REST API:
- `GET/POST/PATCH` to `/rest/v1/<table>`
- using the `requests` library

Tables already exist and should not be created or altered:

### `inspections`
Columns:
- `id`
- `image_path` (unique)
- `heatmap_path`
- `score`
- `decision`
- `created_at`

### `tickets`
Columns:
- `id`
- `inspection_id`
- `defect_type`
- `severity`
- `procedure_text`
- `status` (`open`, `in_progress`, `closed`)
- `created_at`

### `reviews`
Columns:
- `id`
- `inspection_id`
- `reason`
- `reviewer_label`
- `notes`
- `created_at`
- `reviewed_at`

### `decision_log`
Columns:
- `id`
- `inspection_id`
- `step`
- `tool_name`
- `input_summary`
- `output_summary`
- `created_at`

## 5. Key implementation notes from the codebase

### [agent/db.py](agent/db.py)
This file contains a small Supabase REST client and an in-memory fallback database.

Relevant details:
- `SupabaseDB` reads `.env` values and uses `requests.request` to call `/rest/v1/<table>`.
- It sends the secret only in the `apikey` header.
- It strips the secret from any error output before raising exceptions.
- `upsert_inspection()` uses `on_conflict=image_path`.
- `create_ticket()`, `add_review()`, and `log()` write rows to their tables.
- `InMemoryDB` allows offline/test runs without live Supabase access.

### [backend/main.py](backend/main.py)
This file defines the FastAPI server for the dashboard.

Relevant details:
- It reads the offline demo dataset when `DASHBOARD_OFFLINE=1`.
- It replays the detection CSV into an in-memory database using `run_detection()`.
- It normalizes image and heatmap paths using a safe relative-path helper.
- It rejects traversal attempts and files outside the allowed roots.
- It embeds safe images as data URLs for downloadable HTML reports.

### Path safety rule implemented in the backend
Any backend request that resolves an image path must be checked against the allowed roots:
- [data/mvtec/](data/mvtec/)
- [demo_data/](demo_data/)

If a path escapes these directories, the backend responds with 404.

## 6. Working style and coding principles

The current project instructions emphasize:
- Keep code simple and readable.
- Add comments only when they clarify a non-obvious idea.
- Keep files small and understandable.
- Favor surgical, precise changes.
- Do not fix unrelated existing issues.
- Validate with the smallest relevant command.

## 7. Project workflow and constraints for future GPT agents

### What should be treated as source of truth
- The architecture described above.
- The project rules in this document.
- The actual code in [agent/](agent/), [backend/](backend/), [frontend/](frontend/), and [detector/](detector/).

### What should never be assumed
- Do not assume the detector can run on the laptop.
- Do not assume frontend code can access Supabase directly.
- Do not assume legacy code in [app/](app/) is safe to modify without reading first.
- Do not assume it is okay to use pandas/numpy/torch in restricted folders.

### Safe default behaviors
- Prefer reading the current repository before editing.
- Prefer backend routes for any required database or file access.
- Use `.venv` Python for all local runtime checks.
- Keep secrets out of logs and out of the repo.
- Only commit after checking `git status` and making sure sensitive directories are not staged.

## 8. Current repository snapshot

Important workspace entries referenced in this session:
- [README.md](README.md)
- [agent/](agent/)
- [backend/](backend/)
- [frontend/](frontend/)
- [detector/](detector/)
- [data/](data/)
- [demo_data/](demo_data/)
- [tests/](tests/)
- [app/](app/)

## 9. Session note

This session established the fundamental rules and architecture for the project. The work so far is mainly project setup, environment policy, security constraints, and database/backend design. No broad code execution beyond reading project context was required for this summary.

## 10. Suggested use for future teaching

This summary can be used as a baseline for future GPT training prompts because it captures:
- the project purpose
- the constraints of the current workstation
- the architecture split between detector, backend, and frontend
- the secure database handling rules
- the dependency restrictions
- the required safety checks before committing

Use this document as a compact knowledge base for the next iteration of the project and for training an AI assistant to work safely within the repo.
