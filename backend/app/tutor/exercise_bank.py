"""Project-authored pilot items. A teacher must review them before they are served."""

PILOT_ITEMS = {
    "simple_past": [
        ("Yesterday, I ___ to school. Write the past form of go.", "went"),
        ("Last night, she ___ a letter. Write the past form of write.", "wrote"),
        ("We ___ the museum last week. Write the past form of visit.", "visited"),
        ("He ___ an apple yesterday. Write the past form of eat.", "ate"),
        ("They ___ a kite last Saturday. Write the past form of make.", "made"),
        ("Yesterday, Mei ___ her homework before dinner. Write the past form of do.", "did"),
    ],
    "subject_verb_agreement": [
        ("Every day she ___ to school. Choose go or goes.", "goes"),
        ("They ___ football on Sundays. Choose play or plays.", "play"),
        ("My brother ___ stories every evening. Choose write or writes.", "writes"),
        ("The students ___ the park each week. Choose visit or visits.", "visit"),
        ("Each of the students ___ a book. Choose has or have.", "has"),
        ("The box of old photographs ___ on the table. Choose is or are.", "is"),
    ],
    "article_usage": [
        ("She ate ___ apple. Choose a or an.", "an"),
        ("He studies at ___ university. Choose a or an.", "a"),
        ("Please close ___ door next to you. Choose a, an or the.", "the"),
        ("___ sun rises in the east. Choose A, An or The.", "the"),
        ("He is ___ honest person. Choose a or an.", "an"),
        ("She waited for ___ hour. Choose a or an.", "an"),
    ],
    "sentence_boundary": [
        (
            (
                "Choose the correctly punctuated pair: A: I was tired I went home. B: I "
                "was tired. I went home."
            ),
            "b",
        ),
        (
            (
                "Choose the complete sentence: A: Because it rained. B: We stayed home "
                "because it rained."
            ),
            "b",
        ),
        (
            (
                "Choose the correct connection: A: I like tea, he likes milk. B: I like "
                "tea, but he likes milk."
            ),
            "b",
        ),
        (
            (
                "Choose the correct punctuation: A: She read the book; I watched a film. "
                "B: She read the book I watched a film."
            ),
            "a",
        ),
        (
            (
                "Choose the complete sentence: A: Although she was tired, she finished "
                "the work. B: Although she was tired."
            ),
            "a",
        ),
        ("Choose the correct connection: A: It was late we left. B: It was late, so we left.", "b"),
    ],
    "identify_subject_predicate": [
        (
            "In 'Mia walks home', write the subject and finite verb as subject | verb.",
            "mia | walks",
        ),
        (
            "In 'The birds sing', write the subject and finite verb as subject | verb.",
            "the birds | sing",
        ),
        (
            "In 'My brother reads books', write the subject and finite verb as subject | verb.",
            "my brother | reads",
        ),
        (
            "In 'The students study English', write the subject and finite verb as subject | verb.",
            "the students | study",
        ),
        (
            (
                "In 'The box of photos is heavy', write the complete subject and finite "
                "verb as subject | verb."
            ),
            "the box of photos | is",
        ),
        (
            (
                "In 'Each of the players has a ball', write the complete subject and "
                "finite verb as subject | verb."
            ),
            "each of the players | has",
        ),
    ],
}


EXPLANATIONS = {
    "simple_past": "A completed past-time event uses the past form of the verb.",
    "subject_verb_agreement": ("Choose the verb form using the person and number of the subject."),
    "article_usage": (
        "Use the context to decide whether the noun is specific or general, "
        "and check its initial sound."
    ),
    "sentence_boundary": (
        "Two independent clauses need an appropriate sentence boundary or conjunction."
    ),
    "identify_subject_predicate": (
        "The complete subject names who or what the clause is about. "
        "The finite verb agrees with that subject."
    ),
}


def seed_pilot_items(sessions) -> int:
    from sqlalchemy.dialects.postgresql import insert

    from app.tutor.models import ExerciseItemRecord

    count = 0
    with sessions.begin() as db:
        for skill, items in PILOT_ITEMS.items():
            for index, (prompt, answer) in enumerate(items):
                result = db.execute(
                    insert(ExerciseItemRecord)
                    .values(
                        id=f"pilot:{skill}:{index + 1}",
                        skill_id=skill,
                        version="project-pilot-v1",
                        prompt=prompt,
                        accepted_answers=[answer],
                        explanation=EXPLANATIONS[skill],
                        reviewed=False,
                        diagnostic=True,
                        difficulty=("low", "medium", "high")[index // 2],
                    )
                    .on_conflict_do_nothing(index_elements=["id"])
                    .returning(ExerciseItemRecord.id)
                )
                count += int(result.scalar_one_or_none() is not None)
    return count
