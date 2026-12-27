import json
import time

import jwt

from sdlc import auth


def test_public_and_protected_routes(anonymous):
    assert anonymous.get("/health").status_code == 200
    for path, methods in anonymous.get("/openapi.json").json()["paths"].items():
        if path in {"/health", "/auth/login", "/auth/signup"}:
            continue
        for method, operation in methods.items():
            assert operation.get("security"), path
            assert anonymous.request(method, path).status_code == 401, path


def test_login_never_creates_accounts(anonymous, tmp_path):
    result = anonymous.post("/auth/login", json={"username": "demo", "password": "classroom"})
    assert result.status_code == 401
    assert not (tmp_path / "users.json").exists()


def test_password_store_and_invalid_login(client, tmp_path):
    for name, password in [("teacher", "wrong"), ("unknown", "lesson-secret")]:
        result = client.post("/auth/login", json={"username": name, "password": password})
        assert result.status_code == 401
        assert result.json()["detail"] == "Invalid username or password"
    raw = (tmp_path / "users.json").read_text()
    assert "lesson-secret" not in raw
    assert json.loads(raw)["teacher"]["pbkdf2_sha256"]


def test_signup_and_login(anonymous, tmp_path):
    data = {"username": "student", "password": "lesson-two"}
    result = anonymous.post("/auth/signup", json=data)
    assert result.status_code == 201
    headers = {"Authorization": "Bearer " + result.json()["access_token"]}
    assert anonymous.get("/auth/me", headers=headers).json()["username"] == "student"
    assert anonymous.post("/auth/logout", headers=headers).is_success
    for name in ["Student", "student"]:
        assert anonymous.post("/auth/signup", json={"username": name, "password": "overwritten"}).status_code == 409
    assert anonymous.post("/auth/login", json=data).is_success
    raw = (tmp_path / "users.json").read_text()
    assert "lesson-two" not in raw
    assert set(json.loads(raw)) == {"student"}


def test_invalid_signup(anonymous):
    for name, password in [("a b", "strong-enough"), ("student", "short")]:
        assert anonymous.post("/auth/signup", json={"username": name, "password": password}).status_code == 422


def test_session_logout(client):
    assert client.get("/auth/me").json()["username"] == "teacher"
    assert client.post("/auth/logout").is_success
    assert client.get("/auth/me").status_code == 401
    assert client.get("/projects").status_code == 401
    assert client.post("/auth/login", json={"username": "teacher", "password": "lesson-secret"}).is_success


def test_expired_and_invalid_tokens(anonymous):
    now = int(time.time())
    claims = {"sub": "teacher", "iat": now - 90, "exp": now - 1, "jti": "expired"}
    expired = jwt.encode(claims, auth._key, algorithm="HS256")
    invalid = jwt.encode(dict(claims, exp=now + 60), b"x" * 32, algorithm="HS256")
    for token in [expired, invalid, "malformed"]:
        result = anonymous.get("/projects", headers={"Authorization": "Bearer " + token})
        assert result.status_code == 401
        assert result.headers["www-authenticate"] == "Bearer"
