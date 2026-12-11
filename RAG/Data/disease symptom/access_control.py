"""OIDC authentication and permission helpers for the health-agent prototype."""

from __future__ import annotations

import hmac
import json
import os
from pathlib import Path
from typing import Any


ROLE_ALLOWLIST = {"patient", "doctor", "admin"}
_jwks_clients: dict[str, Any] = {}


class AuthConfigurationError(RuntimeError):
    """Authentication cannot be safely performed due to missing configuration."""


class InvalidBearerToken(ValueError):
    """The bearer token is absent, invalid, or expired."""


class ForbiddenRole(PermissionError):
    """The verified identity has no role allowed to use this service."""


def oidc_configuration() -> tuple[str, str, str] | None:
    issuer = os.getenv("OIDC_ISSUER", "").strip()
    audience = os.getenv("OIDC_AUDIENCE", "")
    jwks_url = os.getenv("OIDC_JWKS_URL", "")
    if issuer and not jwks_url:
        jwks_url = f"{issuer.rstrip('/')}/.well-known/jwks.json"
    if not issuer or not audience or not jwks_url:
        return None
    return issuer, audience, jwks_url


def authenticate_oidc_bearer(header: str | None) -> dict[str, Any]:
    """Verify an OIDC RS256/ES256 JWT and derive identity only from signed claims."""
    if not isinstance(header, str) or not header.startswith("Bearer ") or not header[7:]:
        raise InvalidBearerToken("Bearer token required")
    settings = oidc_configuration()
    if settings is None:
        raise AuthConfigurationError("OIDC issuer, audience, and JWKS URL must be configured")
    issuer, audience, jwks_url = settings
    try:
        import jwt
        from jwt import PyJWKClient
    except ImportError as exc:
        raise AuthConfigurationError("Install PyJWT[crypto] to enable OIDC authentication") from exc

    try:
        client = _jwks_clients.get(jwks_url)
        if client is None:
            client = PyJWKClient(jwks_url, cache_jwk_set=True, cache_keys=True)
            _jwks_clients[jwks_url] = client
        signing_key = client.get_signing_key_from_jwt(header[7:]).key
        claims = jwt.decode(
            header[7:],
            signing_key,
            algorithms=["RS256", "ES256"],
            issuer=issuer,
            audience=audience,
            options={"require": ["exp", "iat", "sub"]},
        )
    except jwt.PyJWKClientConnectionError as exc:
        raise AuthConfigurationError("Unable to retrieve OIDC signing keys") from exc
    except AuthConfigurationError:
        raise
    except Exception as exc:
        raise InvalidBearerToken("Bearer token validation failed") from exc

    subject = claims.get("sub")
    if not isinstance(subject, str) or not subject:
        raise InvalidBearerToken("Token subject is missing")
    roles = claims.get("roles", [])
    if isinstance(roles, str):
        roles = [roles]
    if not isinstance(roles, list):
        roles = []
    realm_access = claims.get("realm_access")
    if isinstance(realm_access, dict) and isinstance(realm_access.get("roles"), list):
        roles += realm_access["roles"]
    allowed_roles = sorted(set(
        role for role in roles if isinstance(role, str) and role in ROLE_ALLOWLIST
    ))
    if not allowed_roles:
        raise ForbiddenRole("No supported service role in token")
    return {"subject_id": subject, "roles": allowed_roles}


def load_principals(raw: str | None = None) -> list[dict[str, Any]]:
    """Load token-to-principal mappings from env JSON without shipping secrets."""
    raw = os.getenv("DEMO_ACCESS_TOKENS", "") if raw is None else raw
    if not raw:
        return []
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError("DEMO_ACCESS_TOKENS must be a JSON array.")
    principals = []
    for item in parsed:
        if not isinstance(item, dict):
            raise ValueError("Each demo principal must be a JSON object.")
        token = item.get("token")
        role = item.get("role")
        subject_id = item.get("subject_id")
        if not all(isinstance(v, str) and v for v in (token, role, subject_id)):
            raise ValueError("Each principal needs non-empty token, role, and subject_id.")
        if role not in ROLE_ALLOWLIST:
            raise ValueError(f"Unsupported demo role: {role}")
        assigned = item.get("assigned_subject_ids", [])
        if not isinstance(assigned, list) or not all(isinstance(v, str) for v in assigned):
            raise ValueError("assigned_subject_ids must be an array of strings.")
        principals.append({
            "token": token,
            "role": role,
            "subject_id": subject_id,
            "assigned_subject_ids": assigned,
        })
    return principals


def authenticate_bearer(header: str | None, principals: list[dict[str, Any]] | None = None):
    if not isinstance(header, str) or not header.startswith("Bearer "):
        return None
    supplied = header[7:]
    if not supplied:
        return None
    principals = load_principals() if principals is None else principals
    matched = None
    # Compare every configured token to avoid returning early on a match.
    for principal in principals:
        if hmac.compare_digest(supplied, principal["token"]):
            matched = principal
    return matched


def can_view_record(principal: dict[str, Any], record: dict[str, Any]) -> bool:
    """Apply deny-by-default role and ownership/assignment rules."""
    role = principal.get("role")
    subject_id = record.get("subject_id")
    if role == "admin":
        return True
    if role == "patient":
        return principal.get("subject_id") == subject_id
    if role == "doctor":
        return subject_id in principal.get("assigned_subject_ids", [])
    return False


def load_demo_records(path: Path) -> list[dict[str, Any]]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Demo records must be a JSON array.")
    required = {"record_id", "subject_id", "summary", "sensitivity"}
    for record in records:
        if not isinstance(record, dict) or not required.issubset(record):
            raise ValueError("Each record must include record_id, subject_id, summary, and sensitivity.")
    return records
