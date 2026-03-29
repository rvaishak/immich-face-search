import asyncio
import base64
import json
import os
import time
from io import BytesIO

import httpx
import numpy as np
from PIL import Image, ImageOps

import face_db

IMMICH_URL = os.environ["IMMICH_URL"].rstrip("/")
IMMICH_API_KEY = os.environ["IMMICH_API_KEY"]
ML_URL = os.environ.get("ML_URL", "http://immich-machine-learning:3003").rstrip("/")
MATCH_THRESHOLD = float(os.environ.get("MATCH_THRESHOLD", "0.45"))
ML_FACE_MODEL = os.environ.get("ML_FACE_MODEL", "buffalo_l")

_headers = {"x-api-key": IMMICH_API_KEY}
_sync_lock = asyncio.Lock()
_sync_running = False
_last_sync_at: float | None = None

# In-memory face matrix — replaced atomically after each sync
_face_data: dict = {"matrix": None, "index": []}


# ── ML service ─────────────────────────────────────────────────────────────────

async def _call_ml(image_bytes: bytes, min_score: float = 0.7) -> list[dict]:
    entries = {
        "facial-recognition": {
            "detection": {
                "modelName": ML_FACE_MODEL,
                "options": {"minScore": min_score},
            },
            "recognition": {
                "modelName": ML_FACE_MODEL,
                "options": {},
            },
        }
    }
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(
            f"{ML_URL}/predict",
            files={"image": ("photo.jpg", image_bytes, "image/jpeg")},
            data={"entries": json.dumps(entries)},
        )
        r.raise_for_status()
        return r.json().get("facial-recognition", [])


# ── Face detection (uploaded photos) ──────────────────────────────────────────

async def detect_faces(image_bytes: bytes) -> list[dict]:
    """Detect all faces in an uploaded photo, return crops + embeddings."""
    faces = await _call_ml(image_bytes, min_score=0.4)
    if not faces:
        return []

    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    results = []

    for i, face in enumerate(faces):
        box = face.get("boundingBox", {})
        x1, y1 = int(box.get("x1", 0)), int(box.get("y1", 0))
        x2, y2 = int(box.get("x2", w)), int(box.get("y2", h))
        pad = int(max(x2 - x1, y2 - y1) * 0.15)
        crop = img.crop((max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)))
        buf = BytesIO()
        crop.save(buf, format="JPEG", quality=85)

        # embedding is a JSON-serialised string from the ML service
        raw = face.get("embedding", "[]")
        enc = np.array(json.loads(raw) if isinstance(raw, str) else raw, dtype=np.float32)
        results.append({
            "index": i,
            "crop": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
            "encoding": base64.b64encode(enc.tobytes()).decode(),
        })

    return results


# ── Thumbnail encoding (sync) ──────────────────────────────────────────────────

async def _encode_thumbnail(image_bytes: bytes) -> np.ndarray | None:
    """Encode an Immich face thumbnail via the ML service.
    Adds padding because thumbnails are tightly cropped and confuse the detector.
    """
    try:
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        w, h = img.size
        pad = int(max(w, h) * 0.4)
        padded = ImageOps.expand(img, border=pad, fill=(128, 128, 128))
        buf = BytesIO()
        padded.save(buf, format="JPEG", quality=90)

        faces = await _call_ml(buf.getvalue(), min_score=0.3)
        if not faces:
            return None

        best = max(
            faces,
            key=lambda f: (f["boundingBox"]["x2"] - f["boundingBox"]["x1"])
                        * (f["boundingBox"]["y2"] - f["boundingBox"]["y1"]),
        )
        raw = best["embedding"]
        return np.array(json.loads(raw) if isinstance(raw, str) else raw, dtype=np.float32)
    except Exception as e:
        print(f"    Thumbnail encode error: {e}")
        return None


# ── In-memory matrix ───────────────────────────────────────────────────────────

def _rebuild_matrix():
    global _face_data
    rows = face_db.get_all_people()
    if not rows:
        _face_data = {"matrix": None, "index": []}
        return
    _face_data = {
        "matrix": np.stack([r["encoding"] for r in rows]),  # (N, 512) float32
        "index": [{"id": r["person_id"], "name": r["name"]} for r in rows],
    }
    print(f"Matrix rebuilt: {len(rows)} faces loaded.")


def load_matrix_from_db():
    _rebuild_matrix()


# ── Incremental sync ───────────────────────────────────────────────────────────

async def _fetch_and_store(person: dict, client: httpx.AsyncClient, sem: asyncio.Semaphore):
    async with sem:
        try:
            r = await client.get(
                f"{IMMICH_URL}/api/people/{person['id']}/thumbnail",
                headers=_headers,
            )
            if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image/"):
                return
            encoding = await _encode_thumbnail(r.content)
            if encoding is not None:
                face_db.upsert_person(person["id"], person.get("name"), encoding)
        except Exception as e:
            print(f"  Skipping {person.get('name') or person['id']}: {e}")


async def _do_sync():
    global _sync_running, _last_sync_at
    _sync_running = True
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.get(
                f"{IMMICH_URL}/api/people",
                headers=_headers,
                params={"withHidden": "false"},
            )
            r.raise_for_status()

        people = r.json().get("people", [])
        immich_ids = {p["id"] for p in people}
        stored_ids = face_db.get_stored_ids()

        to_remove = stored_ids - immich_ids
        to_add = [p for p in people if p["id"] not in stored_ids]

        if to_remove:
            face_db.delete_people(list(to_remove))
            print(f"  Removed {len(to_remove)} people.")

        for p in people:
            if p["id"] in stored_ids:
                face_db.update_name(p["id"], p.get("name"))

        if to_add:
            print(f"  Adding {len(to_add)} new people via ML service...")
            sem = asyncio.Semaphore(5)
            async with httpx.AsyncClient(timeout=60) as client:
                await asyncio.gather(*[
                    _fetch_and_store(p, client, sem) for p in to_add
                ])

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, _rebuild_matrix)
        _last_sync_at = time.time()
        print(f"Sync complete. {face_db.count_people()} faces stored.")
    finally:
        _sync_running = False


async def trigger_sync():
    async with _sync_lock:
        await _do_sync()


async def maybe_sync():
    if not _sync_lock.locked():
        asyncio.create_task(trigger_sync())


# ── Matching ───────────────────────────────────────────────────────────────────

def _match_sync(encoding_b64: str) -> dict:
    data = _face_data
    matrix, index = data["matrix"], data["index"]

    if matrix is None or not index:
        return {"error": "Face database is empty — sync is still running, please wait."}

    enc = np.frombuffer(base64.b64decode(encoding_b64), dtype=np.float32)

    # Cosine similarity via dot product (both vectors are L2-normalised by buffalo_l)
    sims = matrix @ enc          # (N,)
    best_idx = int(np.argmax(sims))
    best_dist = float(1.0 - sims[best_idx])   # cosine distance: 0 = identical

    if best_dist > MATCH_THRESHOLD:
        return {
            "error": f"No close match (closest distance: {best_dist:.3f}). Try a clearer photo.",
            "distance": best_dist,
        }

    return {"person": index[best_idx], "distance": best_dist}


async def find_best_match(encoding_b64: str) -> dict:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _match_sync, encoding_b64)


# ── Assets ─────────────────────────────────────────────────────────────────────

async def get_person_assets(person_id: str) -> list:
    all_assets = []
    page = 1
    async with httpx.AsyncClient(timeout=60) as client:
        while True:
            r = await client.post(
                f"{IMMICH_URL}/api/search/metadata",
                headers=_headers,
                json={"personIds": [person_id], "size": 1000, "page": page},
            )
            r.raise_for_status()
            items = r.json().get("assets", {}).get("items", [])
            all_assets.extend(items)
            if len(items) < 1000:
                break
            page += 1
    return all_assets


# ── Status ─────────────────────────────────────────────────────────────────────

def get_sync_status() -> dict:
    return {
        "syncing": _sync_running,
        "lastSyncAt": _last_sync_at,
        "storedFaces": face_db.count_people(),
        "matrixLoaded": _face_data["matrix"] is not None,
    }
