from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import jwt
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src import api as api_module
from src import auth as auth_module
from src.auth import (
    ALGORITHM,
    SECRET_KEY,
    create_access_token,
    current_user,
    decode_token,
)
from src.users import UserStore


@pytest.fixture
def store(tmp_path):
    return UserStore(db_path=tmp_path / "users.db")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(api_module, "_pipeline", None)
    monkeypatch.setattr(api_module, "_qa", None)
    monkeypatch.setattr(api_module, "_queue", None)
    monkeypatch.setattr(auth_module, "_user_store", UserStore(db_path=tmp_path / "users.db"))

    fake_pipeline = MagicMock()
    fake_pipeline.retriever.count.return_value = 0
    fake_pipeline.retriever.search.return_value = []
    fake_qa = MagicMock()
    fake_queue = MagicMock()
    fake_queue.__len__ = lambda self: 0
    fake_queue.connection = MagicMock()

    monkeypatch.setattr(api_module, "get_pipeline", lambda: fake_pipeline)
    monkeypatch.setattr(api_module, "get_qa", lambda: fake_qa)
    monkeypatch.setattr(api_module, "get_queue", lambda: fake_queue)

    yield TestClient(api_module.app)


class TestUserStore:
    def test_create_and_verify(self, store):
        store.create("alice", "secret123")
        u = store.verify("alice", "secret123")
        assert u is not None
        assert u.username == "alice"

    def test_wrong_password_returns_none(self, store):
        store.create("alice", "secret123")
        assert store.verify("alice", "wrong-pass") is None

    def test_unknown_user_returns_none(self, store):
        assert store.verify("ghost", "anything") is None

    def test_duplicate_username_rejected(self, store):
        store.create("alice", "secret123")
        with pytest.raises(ValueError, match="exists"):
            store.create("alice", "another-pw")

    def test_short_password_rejected(self, store):
        with pytest.raises(ValueError, match="8 characters"):
            store.create("bob", "short")

    def test_password_is_hashed(self, store):
        store.create("alice", "secret123")
        u = store.get("alice")
        assert u.password_hash != "secret123"
        assert u.password_hash.startswith("$2b$")

    def test_deactivate_blocks_verify(self, store):
        store.create("alice", "secret123")
        store.deactivate("alice")
        assert store.verify("alice", "secret123") is None

    def test_count(self, store):
        assert store.count() == 0
        store.create("a", "secret123")
        store.create("b", "secret123")
        assert store.count() == 2


class TestJWT:
    def test_encode_decode_roundtrip(self):
        token = create_access_token("alice")
        payload = decode_token(token)
        assert payload["sub"] == "alice"
        assert "exp" in payload
        assert "iat" in payload

    def test_expired_token_rejected(self):
        token = create_access_token("alice", expires_delta=timedelta(seconds=-1))
        with pytest.raises(jwt.ExpiredSignatureError):
            decode_token(token)

    def test_tampered_token_rejected(self):
        token = create_access_token("alice")
        bad = token[:-5] + "XXXXX"
        with pytest.raises(jwt.InvalidTokenError):
            decode_token(bad)

    def test_wrong_secret_rejected(self):
        token = jwt.encode({"sub": "alice"}, "wrong-secret", algorithm=ALGORITHM)
        with pytest.raises(jwt.InvalidTokenError):
            decode_token(token)


class TestCurrentUserDependency:
    def test_no_token_raises_401(self):
        with pytest.raises(HTTPException) as exc:
            current_user(token=None)
        assert exc.value.status_code == 401

    def test_invalid_token_raises_401(self):
        with pytest.raises(HTTPException) as exc:
            current_user(token="not.a.token")
        assert exc.value.status_code == 401

    def test_expired_token_raises_401(self, tmp_path):
        store = UserStore(db_path=tmp_path / "u.db")
        store.create("alice", "secret123")
        with patch.object(auth_module, "_user_store", store):
            token = create_access_token("alice", expires_delta=timedelta(seconds=-1))
            with pytest.raises(HTTPException) as exc:
                current_user(token=token)
        assert exc.value.status_code == 401
        assert "expired" in exc.value.detail.lower()

    def test_unknown_user_in_token_raises_401(self, tmp_path):
        store = UserStore(db_path=tmp_path / "u.db")
        with patch.object(auth_module, "_user_store", store):
            token = create_access_token("ghost")
            with pytest.raises(HTTPException) as exc:
                current_user(token=token)
        assert exc.value.status_code == 401


class TestAuthEndpoints:
    def test_register_creates_user(self, client):
        r = client.post("/auth/register", json={"username": "alice", "password": "secret123"})
        assert r.status_code == 201
        assert r.json()["username"] == "alice"

    def test_register_rejects_duplicate(self, client):
        client.post("/auth/register", json={"username": "alice", "password": "secret123"})
        r = client.post("/auth/register", json={"username": "alice", "password": "another1"})
        assert r.status_code == 400

    def test_register_rejects_short_password(self, client):
        r = client.post("/auth/register", json={"username": "bob", "password": "short"})
        assert r.status_code == 400

    def test_login_returns_token(self, client):
        client.post("/auth/register", json={"username": "alice", "password": "secret123"})
        r = client.post(
            "/auth/login",
            data={"username": "alice", "password": "secret123"},
        )
        assert r.status_code == 200
        body = r.json()
        assert "access_token" in body
        assert body["token_type"] == "bearer"
        assert body["expires_in"] > 0

    def test_login_wrong_password_rejected(self, client):
        client.post("/auth/register", json={"username": "alice", "password": "secret123"})
        r = client.post("/auth/login", data={"username": "alice", "password": "wrongpass"})
        assert r.status_code == 401

    def test_login_unknown_user_rejected(self, client):
        r = client.post("/auth/login", data={"username": "ghost", "password": "anypass"})
        assert r.status_code == 401

    def test_me_requires_auth(self, client):
        r = client.get("/auth/me")
        assert r.status_code == 401

    def test_me_with_token_returns_user(self, client):
        client.post("/auth/register", json={"username": "alice", "password": "secret123"})
        login = client.post("/auth/login", data={"username": "alice", "password": "secret123"})
        token = login.json()["access_token"]
        r = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 200
        assert r.json()["username"] == "alice"


class TestProtectedEndpoints:
    def test_health_no_auth_required(self, client):
        r = client.get("/health")
        assert r.status_code == 200

    def test_search_requires_auth(self, client):
        r = client.post("/search", json={"query": "anything"})
        assert r.status_code == 401

    def test_ask_requires_auth(self, client):
        r = client.post("/ask", json={"question": "anything"})
        assert r.status_code == 401

    def test_stats_requires_auth(self, client):
        r = client.get("/stats")
        assert r.status_code == 401

    def test_upload_requires_auth(self, client):
        import io

        files = {"file": ("test.pdf", io.BytesIO(b"%PDF"), "application/pdf")}
        r = client.post("/upload", files=files)
        assert r.status_code == 401

    def test_search_with_valid_token(self, client):
        client.post("/auth/register", json={"username": "alice", "password": "secret123"})
        login = client.post("/auth/login", data={"username": "alice", "password": "secret123"})
        token = login.json()["access_token"]
        r = client.post(
            "/search",
            json={"query": "x"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 200
