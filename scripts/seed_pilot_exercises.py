from app.core.config import Settings
from app.db.session import create_database_engine, create_session_factory
from app.tutor.exercise_bank import seed_pilot_items


def main():
    engine = create_database_engine(Settings())
    try:
        count = seed_pilot_items(create_session_factory(engine))
        print(f"Created {count} unreviewed pilot items. Teacher review is required before use.")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
