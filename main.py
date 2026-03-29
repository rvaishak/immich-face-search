import asyncio
import io
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

import face_db
import face_match

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB


def _require_uuid(value: str, label: str) -> None:
    if not _UUID_RE.match(value):
        raise HTTPException(400, f"Invalid {label}.")

UPLOADS_DIR = Path(face_db.UPLOADS_DIR)


@asynccontextmanager
async def lifespan(app: FastAPI):
    face_db.init_db()
    face_match.load_matrix_from_db()
    asyncio.create_task(face_match.trigger_sync())
    yield


app = FastAPI(lifespan=lifespan)

IMMICH_URL = os.environ["IMMICH_URL"].rstrip("/")
IMMICH_API_KEY = os.environ["IMMICH_API_KEY"]
_immich_headers = {"x-api-key": IMMICH_API_KEY}


class MatchRequest(BaseModel):
    encoding: str
    upload_id: str | None = None


# ── Detect faces ───────────────────────────────────────────────────────────────

@app.post("/api/detect")
async def detect(photo: UploadFile = File(...)):
    if not photo.content_type.startswith("image/"):
        raise HTTPException(400, "Only image files are allowed.")

    data = await photo.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large. Maximum 20 MB.")

    upload_id = str(uuid.uuid4())
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        jpeg_bytes = buf.getvalue()
        (UPLOADS_DIR / f"{upload_id}.jpg").write_bytes(jpeg_bytes)
    except Exception as e:
        raise HTTPException(400, f"Could not read image: {e}")

    face_db.create_upload(upload_id)

    faces = await face_match.detect_faces(jpeg_bytes)
    if not faces:
        raise HTTPException(422, "No face detected in the uploaded image.")

    return {"faces": faces, "upload_id": upload_id}


# ── Match face ─────────────────────────────────────────────────────────────────

@app.post("/api/match")
async def match_face(body: MatchRequest):
    result = await face_match.find_best_match(body.encoding)

    if "error" in result:
        raise HTTPException(422, result["error"])

    person = result["person"]
    assets = await face_match.get_person_assets(person["id"])

    if body.upload_id:
        face_db.update_upload(
            body.upload_id,
            body.encoding,
            person["id"],
            person.get("name"),
            result["distance"],
            len(assets),
        )

    return {
        "person": {
            "id": person["id"],
            "name": person.get("name") or None,
            "thumbnailUrl": f"/api/thumbnail/{person['id']}",
            "assetCount": len(assets),
        },
        "distance": result["distance"],
        "assets": [
            {
                "id": a["id"],
                "type": a.get("type"),
                "thumbUrl": f"/api/photo/{a['id']}?size=thumbnail",
                "previewUrl": f"/api/photo/{a['id']}?size=preview",
                "localDateTime": a.get("localDateTime"),
                "originalFileName": a.get("originalFileName"),
            }
            for a in assets
        ],
    }


# ── Upload history ─────────────────────────────────────────────────────────────

@app.get("/api/uploads")
def list_uploads():
    uploads = face_db.get_recent_uploads()
    return [
        {
            "id": u["id"],
            "photoUrl": f"/api/uploads/{u['id']}/photo",
            "encoding": u["encoding"],
            "personId": u["person_id"],
            "personName": u["person_name"],
            "confidence": round((1 - u["distance"]) * 100) if u["distance"] is not None else None,
            "assetCount": u["asset_count"],
            "uploadedAt": u["uploaded_at"],
        }
        for u in uploads
    ]


@app.get("/api/uploads/{upload_id}/photo")
def get_upload_photo(upload_id: str):
    try:
        uuid.UUID(upload_id)
    except ValueError:
        raise HTTPException(400, "Invalid upload ID.")
    path = UPLOADS_DIR / f"{upload_id}.jpg"
    if not path.exists():
        raise HTTPException(404, "Upload not found.")
    return Response(
        content=path.read_bytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


# ── Immich proxy ───────────────────────────────────────────────────────────────

@app.get("/api/thumbnail/{person_id}")
async def person_thumbnail(person_id: str):
    _require_uuid(person_id, "person_id")
    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.get(
            f"{IMMICH_URL}/api/people/{person_id}/thumbnail",
            headers=_immich_headers,
        )
    if r.status_code != 200:
        raise HTTPException(404, "Thumbnail not found.")
    return Response(
        content=r.content,
        media_type=r.headers.get("content-type", "image/jpeg"),
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/api/photo/{asset_id}")
async def asset_photo(asset_id: str, size: str = "thumbnail"):
    _require_uuid(asset_id, "asset_id")
    if size not in ("thumbnail", "preview"):
        raise HTTPException(400, "size must be 'thumbnail' or 'preview'.")
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(
            f"{IMMICH_URL}/api/assets/{asset_id}/thumbnail",
            headers=_immich_headers,
            params={"size": size},
        )
    if r.status_code != 200:
        raise HTTPException(404, "Photo not found.")
    return Response(
        content=r.content,
        media_type=r.headers.get("content-type", "image/jpeg"),
        headers={"Cache-Control": "public, max-age=3600"},
    )


# ── Status / sync ──────────────────────────────────────────────────────────────

@app.get("/api/sync/status")
def sync_status():
    return face_match.get_sync_status()


@app.post("/api/sync")
async def force_sync():
    asyncio.create_task(face_match.trigger_sync())
    return {"ok": True, "message": "Sync started in background."}


# Must be last
app.mount("/", StaticFiles(directory="public", html=True), name="static")
