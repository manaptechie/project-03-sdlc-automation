"""Local, single-process classroom authentication."""
import hashlib
import hmac
import json
import secrets
import threading
import time

import jwt
from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, SecretStr

from .config import data_directory

router = APIRouter(prefix="/auth", tags=["authentication"])
bearer = HTTPBearer(auto_error=False)
# A fresh signing key on restart also invalidates all previous sessions.
_key = secrets.token_bytes(32)
_lock = threading.Lock()
_revoked: dict[str, int] = {}
_iterations = 600_000


class Login(BaseModel):
    username: str
    password: SecretStr


def _derive(password: str, salt: str, iterations: int) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), iterations).hex()


def _record(password: str):
    salt = secrets.token_hex(16)
    return {"salt": salt, "iterations": _iterations,
            "pbkdf2_sha256": _derive(password, salt, _iterations)}


def _users(new_username=None, new_record=None):
    path = data_directory() / "users.json"
    with _lock:
        users = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if new_username is not None:
            if any(name.casefold() == new_username.casefold() for name in users):
                raise HTTPException(409, "Username already taken")
            users[new_username] = new_record
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(users, indent=2), encoding="utf-8")
            temporary.replace(path)
        return users


def unauthorized(message="Invalid or expired session"):
    return HTTPException(401, message, headers={"WWW-Authenticate": "Bearer"})


def require_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
    if not credentials:
        raise unauthorized()
    try:
        claims = jwt.decode(credentials.credentials, _key, algorithms=["HS256"],
                            options={"require": ["sub", "iat", "exp", "jti"]})
    except jwt.InvalidTokenError:
        raise unauthorized() from None
    with _lock:
        if claims["jti"] in _revoked:
            raise unauthorized()
    return claims


@router.post("/login")
def login(data: Login, response: Response):
    users = _users()
    record = users.get(data.username)
    # Perform the same expensive check for unknown usernames.
    candidate = record or {"salt": "00" * 16, "iterations": _iterations, "pbkdf2_sha256": "00" * 32}
    digest = _derive(data.password.get_secret_value(), candidate["salt"], candidate["iterations"])
    if not hmac.compare_digest(digest, candidate["pbkdf2_sha256"]) or not record:
        raise unauthorized("Invalid username or password")
    return _session(data.username, response)


@router.post("/signup", status_code=201)
def signup(data: Login, response: Response):
    username = data.username.strip()
    password = data.password.get_secret_value()
    if not 3 <= len(username) <= 32 or not all(c.isalnum() or c in "._-" for c in username):
        raise HTTPException(422, "Use 3–32 letters, digits, dots, underscores or hyphens for your username.")
    if not 8 <= len(password) <= 128 or not password.strip():
        raise HTTPException(422, "Use a password of 8–128 characters.")
    _users(username, _record(password))
    return _session(username, response)


def _session(username: str, response: Response):
    now = int(time.time())
    expiry = now + 3600
    claims = {"sub": username, "iat": now, "exp": expiry, "jti": secrets.token_hex(16)}
    response.headers["Cache-Control"] = "no-store"
    return {"access_token": jwt.encode(claims, _key, algorithm="HS256"), "token_type": "bearer",
            "username": username, "expires_at": expiry}


@router.get("/me")
def current_user(claims=Depends(require_user)):
    return {"username": claims["sub"], "expires_at": claims["exp"]}


@router.post("/logout")
def logout(claims=Depends(require_user)):
    now = time.time()
    with _lock:
        for token in [key for key, expiry in _revoked.items() if expiry <= now]:
            del _revoked[token]
        _revoked[claims["jti"]] = claims["exp"]
    return {"logged_out": True}
