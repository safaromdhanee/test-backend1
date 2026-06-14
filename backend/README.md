# AR Inspection Backend (FastAPI + MongoDB + OpenRouter Vision)

This backend matches the workflow in your PDF tutorial:

- Unity sends a frame every ~5 seconds to `POST /analyze/` as `WWWForm` fields:
  - `image_base64` (JPEG base64)
  - `zone`
  - `agent_id`
- Backend calls an OpenRouter vision model and returns a **JSON array** of detections
  (Unity can draw bounding boxes from `box_2d`).
- Backend stores each inspection in MongoDB.
- Unity confirms/rejects via `POST /inspections/validate` (form or JSON supported).

## Setup

1. Create a virtualenv and install deps:

```bash
cd backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2. Create `.env`:

```bash
copy .env.example .env
```

Edit `.env` and set:
- `OPENROUTER_API_KEY`
- `MONGO_URI` (local or Atlas)

3. Run:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open docs at `http://localhost:8000/docs`.

## API

- `POST /analyze/` (form-data): returns saved inspection (includes `_id`, `detections`)
- `POST /inspections/validate` (JSON or form-data): updates inspection status
- `GET /inspections`: list history (does not include `image_base64`)
- `GET /inspections/{id}`: fetch a full inspection (includes `image_base64`)

