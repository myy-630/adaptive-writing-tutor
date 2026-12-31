"""Issue a local workspace bearer credential for a migrated student profile."""

import argparse
from uuid import UUID

from app.core.config import Settings
from app.db.session import create_database_engine, create_session_factory
from app.models import StudentRecord
from app.tutor.auth import issue_token


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student_id", type=UUID)
    parser.add_argument("--replace", action="store_true", help="Revoke the previous credential")
    args = parser.parse_args()
    engine = create_database_engine(Settings())
    try:
        sessions = create_session_factory(engine)
        with sessions() as db:
            if db.get(StudentRecord, args.student_id) is None:
                parser.error("student does not exist")
        print(issue_token(sessions, args.student_id, replace=args.replace))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
