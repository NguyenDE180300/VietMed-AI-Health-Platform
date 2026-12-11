"""Small, isolated RBAC/ABAC demo for synthetic health records.

This module is a demonstration boundary; it does not secure the legacy agent
endpoint or replace production identity, policy, and storage services.
"""

from __future__ import annotations

import hmac
import json
import os
from pathlib import Path
from typing import Any


ROLE_ALLOWLIST = {"patient", "doctor", "admin"}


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
