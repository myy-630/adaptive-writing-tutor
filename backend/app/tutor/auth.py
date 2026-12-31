import hashlib
import secrets
from uuid import UUID

from sqlalchemy import select

from app.core.errors import DomainError
from app.tutor.models import StudentAccessRecord


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def identity(request) -> UUID | None:
    if not request.app.state.settings.tutor_auth_required:
        return None
    authorization = request.headers.get("authorization", "")
    if not authorization.startswith("Bearer "):
        raise DomainError("authentication_required", "Sign in to this student workspace", 401)
    token = authorization[7:]
    with request.app.state.sessions() as db:
        row = db.scalar(
            select(StudentAccessRecord).where(StudentAccessRecord.token_hash == token_digest(token))
        )
        if row is None:
            raise DomainError("authentication_required", "Student credential is invalid", 401)
        return row.student_id


def authorize(request, student_id: UUID) -> None:
    current = identity(request)
    if current is not None and current != student_id:
        raise DomainError("student_forbidden", "This workspace belongs to another student", 403)


def issue_token(sessions, student_id: UUID, *, replace: bool = False) -> str:
    token = secrets.token_urlsafe(48)
    with sessions.begin() as db:
        existing = db.get(StudentAccessRecord, student_id, with_for_update=True)
        if existing:
            if not replace:
                raise DomainError(
                    "student_registered", "This student already has a credential", 409
                )
            existing.token_hash = token_digest(token)
        else:
            db.add(StudentAccessRecord(student_id=student_id, token_hash=token_digest(token)))
    return token


def require_admin(request) -> None:
    configured = request.app.state.settings.admin_api_key
    supplied = request.headers.get("x-admin-api-key", "")
    if configured is None or not secrets.compare_digest(supplied, configured.get_secret_value()):
        raise DomainError("admin_required", "Teacher administration credential required", 403)
