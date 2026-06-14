from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import zipfile
from datetime import datetime, timezone
from io import BytesIO

from bson import ObjectId
from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response

from authlib.integrations.httpx_client import AsyncOAuth2Client

from app.core.config import settings
from app.core.auth import get_current_user, require_admin
from app.core.security import create_access_token, hash_password, verify_password
from app.db.mongo import inspections_collection, users_collection
from app.models.schemas import (
    AnalyzeResponse,
    AuthResponse,
    Detection,
    DetectResponse,
    InspectionInDB,
    InspectionPublic,
    MeResponse,
    SigninRequest,
    SignupRequest,
    StartInspectionRequest,
    StartInspectionResponse,
    UserPublic,
    ValidateInspectionRequest,
)
from app.services.report_service import build_inspection_pdf
from app.services.hybrid_detector import analyze_image
from app.ai.yolo_detector import detector as yolo_detector


router = APIRouter()


def _user_public(u: dict) -> UserPublic:
    return UserPublic(
        user_id=str(u["_id"]),
        email=u["email"],
        name=u.get("name"),
        zone=u.get("zone"),
        provider=u.get("provider"),
        is_approved=bool(u.get("is_approved", False)),
        role=u.get("role", "user"),
        created_at=u.get("created_at"),
        updated_at=u.get("updated_at"),
    )


async def _persist_user(doc: dict) -> str:
    """Insert user and verify the document exists in MongoDB."""
    col = users_collection()
    res = await col.insert_one(doc)
    if not res.acknowledged or res.inserted_id is None:
        raise HTTPException(status_code=500, detail="User was not saved to MongoDB")
    saved = await col.find_one({"_id": res.inserted_id})
    if not saved:
        raise HTTPException(status_code=500, detail="User save verification failed")
    return str(res.inserted_id)


def _resolve_param(query_val: str | None, form_val: str | None, name: str) -> str:
    value = query_val or form_val
    if not value:
        raise HTTPException(status_code=400, detail=f"{name} is required (query or form field)")
    return value


@router.get("/")
async def root():
    col = users_collection()
    return {
        "message": "AR Inspection Backend is running",
        "mongodb": {
            "database": settings.mongo_db,
            "users_collection": settings.mongo_collection_users,
            "users_count": await col.count_documents({}),
        },
    }


@router.post("/auth/signup", response_model=AuthResponse)
async def signup(body: SignupRequest):
    col = users_collection()
    email = body.email.lower().strip()

    existing = await col.find_one({"email": email})
    if existing:
        raise HTTPException(status_code=409, detail="Email already registered")

    now = datetime.now(timezone.utc)
    doc = {
        "email": email,
        "password_hash": hash_password(body.password),
        "name": body.name,
        "zone": body.zone,
        "provider": "local",
        "provider_id": None,
        "is_approved": False,
        "role": "user",
        "created_at": now,
        "updated_at": now,
    }
    user_id = await _persist_user(doc)
    token = create_access_token(subject=user_id, claims={"email": email, "zone": body.zone, "is_approved": False})
    return {
        "user_id": user_id,
        "token": token,
        "message": "Account created. Pending administrator approval.",
    }


@router.post("/auth/signin", response_model=AuthResponse)
async def signin(body: SigninRequest):
    col = users_collection()
    email = body.email.lower().strip()
    user = await col.find_one({"email": email})
    if not user or not user.get("password_hash"):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    if not verify_password(body.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    if not user.get("is_approved", False):
        raise HTTPException(status_code=403, detail="Account pending administrator approval")

    user_id = str(user["_id"])
    token = create_access_token(
        subject=user_id,
        claims={"email": email, "zone": user.get("zone"), "is_approved": True, "role": user.get("role", "user")},
    )
    return {"user_id": user_id, "token": token, "message": "Signed in successfully."}


def _sign_state(data: str) -> str:
    mac = hmac.new(settings.jwt_secret_key.encode("utf-8"), data.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{data}.{mac}"


def _verify_state(state: str) -> str:
    try:
        data, mac = state.rsplit(".", 1)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid state")
    expected = hmac.new(settings.jwt_secret_key.encode("utf-8"), data.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, mac):
        raise HTTPException(status_code=400, detail="Invalid state")
    return data


@router.get("/auth/oauth/{provider}/login")
async def oauth_login(provider: str, zone: str = Query(...)):
    provider = provider.lower()
    nonce = secrets.token_urlsafe(16)
    state = _sign_state(f"{provider}|{zone}|{nonce}")

    if provider == "google":
        if not settings.google_client_id or not settings.google_client_secret:
            raise HTTPException(status_code=500, detail="Google OAuth is not configured")
        client = AsyncOAuth2Client(
            client_id=settings.google_client_id,
            client_secret=settings.google_client_secret,
            scope="openid email profile",
            redirect_uri=settings.oauth_redirect_uri_google,
        )
        uri, _ = client.create_authorization_url(
            "https://accounts.google.com/o/oauth2/v2/auth",
            state=state,
            access_type="offline",
            prompt="consent",
        )
        return {"auth_url": uri}

    if provider == "github":
        if not settings.github_client_id or not settings.github_client_secret:
            raise HTTPException(status_code=500, detail="GitHub OAuth is not configured")
        client = AsyncOAuth2Client(
            client_id=settings.github_client_id,
            client_secret=settings.github_client_secret,
            scope="read:user user:email",
            redirect_uri=settings.oauth_redirect_uri_github,
        )
        uri, _ = client.create_authorization_url("https://github.com/login/oauth/authorize", state=state)
        return {"auth_url": uri}

    raise HTTPException(status_code=404, detail="Unknown provider")


@router.get("/auth/oauth/{provider}/callback", response_model=AuthResponse)
async def oauth_callback(
    provider: str,
    code: str = Query(...),
    state: str = Query(...),
):
    provider = provider.lower()
    data = _verify_state(state)
    try:
        state_provider, zone, _nonce = data.split("|", 2)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid state")
    if state_provider != provider:
        raise HTTPException(status_code=400, detail="Invalid state")

    col = users_collection()

    if provider == "google":
        client = AsyncOAuth2Client(
            client_id=settings.google_client_id,
            client_secret=settings.google_client_secret,
            redirect_uri=settings.oauth_redirect_uri_google,
        )
        token = await client.fetch_token(
            "https://oauth2.googleapis.com/token",
            code=code,
        )
        resp = await client.get("https://www.googleapis.com/oauth2/v3/userinfo", token=token)
        resp.raise_for_status()
        info = resp.json()
        provider_id = info.get("sub")
        email = (info.get("email") or "").lower().strip()
        name = info.get("name")
        if not provider_id or not email:
            raise HTTPException(status_code=502, detail="Google did not return user identity")

    elif provider == "github":
        client = AsyncOAuth2Client(
            client_id=settings.github_client_id,
            client_secret=settings.github_client_secret,
            redirect_uri=settings.oauth_redirect_uri_github,
        )
        token = await client.fetch_token("https://github.com/login/oauth/access_token", code=code)
        resp = await client.get("https://api.github.com/user", token=token)
        resp.raise_for_status()
        info = resp.json()
        provider_id = str(info.get("id") or "")
        name = info.get("name") or info.get("login")

        email = (info.get("email") or "").lower().strip()
        if not email:
            emails_resp = await client.get("https://api.github.com/user/emails", token=token)
            emails_resp.raise_for_status()
            emails = emails_resp.json() or []
            primary = next((e for e in emails if e.get("primary") and e.get("verified")), None)
            fallback = next((e for e in emails if e.get("verified")), None)
            picked = primary or fallback
            if picked:
                email = (picked.get("email") or "").lower().strip()

        if not provider_id or not email:
            raise HTTPException(status_code=502, detail="GitHub did not return user identity")

    else:
        raise HTTPException(status_code=404, detail="Unknown provider")

    user = await col.find_one({"provider": provider, "provider_id": provider_id})
    if not user:
        user = await col.find_one({"email": email})

    now = datetime.now(timezone.utc)
    if user:
        await col.update_one(
            {"_id": user["_id"]},
            {
                "$set": {
                    "email": email,
                    "name": user.get("name") or name,
                    "provider": provider,
                    "provider_id": provider_id,
                    "updated_at": now,
                    "zone": user.get("zone") or zone,
                }
            },
        )
        user_id = str(user["_id"])
        final_zone = user.get("zone") or zone
        is_approved = bool(user.get("is_approved", False))
        role = user.get("role", "user")
    else:
        doc = {
            "email": email,
            "password_hash": None,
            "name": name,
            "zone": zone,
            "provider": provider,
            "provider_id": provider_id,
            "is_approved": False,
            "role": "user",
            "created_at": now,
            "updated_at": now,
        }
        user_id = await _persist_user(doc)
        final_zone = zone
        is_approved = False
        role = "user"

    token = create_access_token(
        subject=user_id,
        claims={
            "email": email,
            "zone": final_zone,
            "provider": provider,
            "is_approved": is_approved,
            "role": role,
        },
    )
    return {
        "user_id": user_id,
        "token": token,
        "message": "Account pending administrator approval."
        if not is_approved
        else "Signed in successfully.",
    }


@router.get("/auth/me", response_model=MeResponse)
async def me(user: dict = Depends(get_current_user)):
    return {
        "user_id": user["_id"],
        "email": user["email"],
        "zone": user.get("zone"),
        "name": user.get("name"),
        "provider": user.get("provider"),
        "is_approved": bool(user.get("is_approved", False)),
        "role": user.get("role", "user"),
    }


@router.get("/admin/users", response_model=list[UserPublic])
async def list_all_users(_admin: dict = Depends(require_admin)):
    """List every user stored in MongoDB (users are never auto-deleted)."""
    col = users_collection()
    cursor = col.find({}).sort("created_at", -1).limit(1000)
    return [_user_public(u) async for u in cursor]


@router.get("/admin/users/pending", response_model=list[UserPublic])
async def list_pending_users(_admin: dict = Depends(require_admin)):
    col = users_collection()
    cursor = col.find({"is_approved": False}).sort("created_at", -1).limit(500)
    return [_user_public(u) async for u in cursor]


@router.delete("/admin/users/{user_id}")
async def delete_user(user_id: str, admin: dict = Depends(require_admin)):
    """Permanently remove a user — only an admin can do this."""
    if user_id == admin["_id"]:
        raise HTTPException(status_code=400, detail="Cannot delete your own account")

    col = users_collection()
    try:
        oid = ObjectId(user_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid user_id")

    target = await col.find_one({"_id": oid})
    if not target:
        raise HTTPException(status_code=404, detail="User not found")

    if target.get("role") == "admin":
        admin_count = await col.count_documents({"role": "admin"})
        if admin_count <= 1:
            raise HTTPException(status_code=400, detail="Cannot delete the last admin account")

    res = await col.delete_one({"_id": oid})
    if res.deleted_count == 0:
        raise HTTPException(status_code=500, detail="User could not be deleted")
    return {"message": f"User {user_id} permanently deleted", "deleted": True}


@router.post("/admin/users/{user_id}/approve")
async def approve_user(user_id: str, _admin: dict = Depends(require_admin)):
    col = users_collection()
    try:
        oid = ObjectId(user_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid user_id")
    res = await col.update_one(
        {"_id": oid},
        {"$set": {"is_approved": True, "approved_at": datetime.now(timezone.utc), "updated_at": datetime.now(timezone.utc)}},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="User not found")
    return {"message": f"User {user_id} approved"}


@router.post("/inspections/start", response_model=StartInspectionResponse)
async def start_inspection(body: StartInspectionRequest):
    """Flutter creates a session before launching Unity."""
    col = inspections_collection()
    doc = {
        "agent_id": body.agent_id,
        "zone": body.zone,
        "timestamp": datetime.now(timezone.utc),
        "status": "in_progress",
        "detections": [],
    }
    res = await col.insert_one(doc)
    return {"inspection_id": str(res.inserted_id)}


@router.post("/detect", response_model=DetectResponse)
async def detect(file: UploadFile = File(...)):
    """Simple image detection for Postman / API testing (no auth, no MongoDB save)."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file (image/jpeg, image/png, ...)")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        detections_raw = await analyze_image(raw, zone="test", agent_id="postman")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Vision model error: {e}")

    try:
        detections = [Detection.model_validate(d) for d in detections_raw]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Invalid detection format: {e}")

    return DetectResponse(
        count=len(detections),
        detections=detections,
        model="yolo" if yolo_detector.is_initialized else "llm",
    )


@router.post("/analyze/", response_model=AnalyzeResponse)
async def analyze(
    file: UploadFile | None = File(default=None),
    image_base64: str | None = Form(default=None),
    zone: str | None = Query(default=None),
    agent_id: str | None = Query(default=None),
    zone_form: str | None = Form(alias="zone", default=None),
    agent_id_form: str | None = Form(alias="agent_id", default=None),
    inspection_id: str | None = Query(default=None),
    inspection_id_form: str | None = Form(alias="inspection_id", default=None),
):
    zone = _resolve_param(zone, zone_form, "zone")
    agent_id = _resolve_param(agent_id, agent_id_form, "agent_id")
    insp_id = inspection_id or inspection_id_form

    if file is None and not image_base64:
        raise HTTPException(status_code=400, detail="Provide either image_base64 or file")
    if file is not None and image_base64:
        raise HTTPException(status_code=400, detail="Provide only one of image_base64 or file")

    if file is not None:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        if file.content_type == "application/zip" or (file.filename and file.filename.lower().endswith(".zip")):
            try:
                zf = zipfile.ZipFile(BytesIO(raw))
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid ZIP file")

            names = [
                n
                for n in zf.namelist()
                if not n.endswith("/")
                and n.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
            ]
            if not names:
                raise HTTPException(status_code=400, detail="ZIP must contain at least one image (.jpg/.png/.webp)")

            first = sorted(names)[0]
            data = zf.read(first)
            image_base64 = base64.b64encode(data).decode("utf-8")
        elif file.content_type and file.content_type.startswith("image/"):
            image_base64 = base64.b64encode(raw).decode("utf-8")
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Upload an image/* or a .zip of images.",
            )

    img_bytes = base64.b64decode(image_base64)
    try:
        detections_raw = await analyze_image(img_bytes, zone=zone, agent_id=agent_id)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Vision model error: {e}")

    try:
        detections = [Detection.model_validate(d) for d in detections_raw]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Invalid detection format: {e}")

    col = inspections_collection()
    detection_dicts = [d.model_dump() for d in detections]
    now = datetime.now(timezone.utc)

    if insp_id:
        try:
            oid = ObjectId(insp_id)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid inspection_id")

        existing = await col.find_one({"_id": oid})
        if not existing:
            raise HTTPException(status_code=404, detail="Inspection not found")

        merged = (existing.get("detections") or []) + detection_dicts
        await col.update_one(
            {"_id": oid},
            {
                "$set": {
                    "detections": merged,
                    "timestamp": now,
                    "status": existing.get("status") or "in_progress",
                }
            },
        )
        final_id = insp_id
        status = existing.get("status") or "in_progress"
        total = len(merged)
    else:
        doc = {
            "agent_id": agent_id,
            "zone": zone,
            "timestamp": now,
            "detections": detection_dicts,
            "status": "pending",
        }
        res = await col.insert_one(doc)
        final_id = str(res.inserted_id)
        status = "pending"
        total = len(detection_dicts)

    return AnalyzeResponse(
        inspection_id=final_id,
        total_anomalies=total,
        detections=detections,
        status=status,
    )


@router.post("/inspections/validate")
async def validate_inspection(
    body: ValidateInspectionRequest | None = Body(default=None),
    inspection_id: str | None = Form(default=None),
    status: str | None = Form(default=None),
):
    if body is not None:
        insp_id = body.inspection_id
        new_status = body.status
    else:
        if not inspection_id or not status:
            raise HTTPException(status_code=400, detail="inspection_id and status are required")
        insp_id = inspection_id
        new_status = status

    try:
        oid = ObjectId(insp_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid inspection_id")

    allowed = {"confirmed", "rejected", "corrected", "to_review", "completed"}
    if new_status not in allowed:
        raise HTTPException(status_code=400, detail="Invalid status")

    col = inspections_collection()
    result = await col.update_one({"_id": oid}, {"$set": {"status": new_status}})
    if result.matched_count == 0:
        raise HTTPException(status_code=404, detail="Inspection not found")
    return {"message": f"Inspection {insp_id} set to {new_status}"}


@router.get("/inspections", response_model=list[InspectionPublic])
async def list_inspections(
    agent_id: str | None = Query(default=None),
    zone: str | None = Query(default=None),
    status: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
):
    q: dict = {}
    if agent_id:
        q["agent_id"] = agent_id
    if zone:
        q["zone"] = zone
    if status:
        q["status"] = status

    col = inspections_collection()
    cursor = col.find(q).sort("timestamp", -1).limit(limit)
    items = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        doc.pop("image_base64", None)
        items.append(doc)
    return items


@router.get("/inspections/{inspection_id}", response_model=InspectionInDB)
async def get_inspection(inspection_id: str):
    try:
        oid = ObjectId(inspection_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid inspection_id")

    col = inspections_collection()
    doc = await col.find_one({"_id": oid})
    if not doc:
        raise HTTPException(status_code=404, detail="Inspection not found")
    doc["_id"] = str(doc["_id"])
    return doc


@router.get("/reports/{inspection_id}/pdf")
async def get_report_pdf(inspection_id: str):
    try:
        oid = ObjectId(inspection_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid inspection_id")

    col = inspections_collection()
    doc = await col.find_one({"_id": oid})
    if not doc:
        raise HTTPException(status_code=404, detail="Inspection not found")

    doc["_id"] = str(doc["_id"])
    pdf_bytes = build_inspection_pdf(doc)
    filename = f"inspection_{inspection_id}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
