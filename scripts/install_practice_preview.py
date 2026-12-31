"""Install original practice prompts in an isolated, opt-in local research index."""

import hashlib
from uuid import NAMESPACE_URL, uuid5

from app.core.config import Settings
from app.db.session import create_database_engine, create_session_factory
from app.domain.schemas import RetrievalResource
from app.services.retrieval.store import ResourceStore
from app.tutor.corpus import index_resources
from app.tutor.models import CorpusPublicationRecord
from app.tutor.retrieval import MODEL
from fastembed import TextEmbedding
from sqlalchemy import select

PROMPTS = (
    (
        "A time I helped someone. Write about an experience when you helped a classmate. "
        "Describe what happened, how you both felt and what you learned. Write about 100 "
        "words."
    ),
    (
        "The joy of giving. Write about a time you gave something important to someone "
        "else. Explain why you did it, how the person reacted and what the experience "
        "taught you. Write about 100 words."
    ),
    (
        "A friendship that grew. Tell the story of a time you shared an activity with a "
        "classmate and became closer friends. Describe one memorable moment and how your "
        "feelings changed. Write about 100 words."
    ),
    (
        "Sharing what I know. Describe a time you taught someone a skill. What was "
        "difficult, how did you help and what did you learn from each other? Write about "
        "100 words."
    ),
    (
        "An act of kindness. Write about a time someone helped you when you least expected "
        "it. Describe what happened and explain how it changed the way you treat others. "
        "Write about 100 words."
    ),
    (
        "A mistake I learned from. Write about a mistake you made at school, how you put it"
        " right and what you would do differently next time. Write about 100 words."
    ),
    (
        "Working together. Describe a challenge your team faced during a school event. "
        "Explain what each person did, how you felt and what you learned about teamwork. "
        "Write about 100 words."
    ),
    (
        "A day without my phone. Tell the story of a day you spent without a screen. "
        "Describe what surprised you and how you felt by the end of the day. Write about "
        "100 words."
    ),
    (
        "Write an email to a friend about a book you enjoyed. Describe your favourite "
        "character, explain why the story matters to you and invite your friend to read it."
        " Write 80–100 words."
    ),
    (
        "Write an email inviting a classmate to a school book exchange. Explain when and "
        "where it takes place, what to bring and why you think it will be fun. Write 80–100"
        " words."
    ),
    (
        "Your pen friend is nervous about starting at a new school. Write an email sharing "
        "your experience and giving two practical suggestions. Write 80–100 words."
    ),
    (
        "Write a thank-you letter to someone who encouraged you. Describe a specific "
        "moment, explain how it helped and say what you plan to do next. Write about 100 "
        "words."
    ),
    (
        "Should students spend part of each week volunteering? Write an opinion essay. Give"
        " two reasons and support your view with an example. Write 120–150 words."
    ),
    (
        "Is it better to study alone or with friends? Discuss both approaches and explain "
        "your own preference. Write 120–150 words."
    ),
    (
        "Should schools set aside time for reading for pleasure every day? Write an essay "
        "giving your opinion, an example and a response to a different view. Write 120–150 "
        "words."
    ),
    (
        "Write a short article for your school magazine explaining how to organise a class "
        "book exchange. Describe the steps and give advice on making it fair. Write about "
        "120 words."
    ),
    (
        "Write an article introducing a place in your town to visiting students. Explain "
        "how to get there, what to do and why it is worth visiting. Write about 120 words."
    ),
    (
        "Write a guide for younger students on building a healthy daily routine. Explain "
        "two habits, why they matter and how to get started. Write about 120 words."
    ),
)


def main():
    settings = Settings()
    if settings.deployment_scope != "noncommercial_research":
        raise ValueError("Practice preview is for local research only")
    engine = create_database_engine(settings)
    sessions = create_session_factory(engine)
    version = "practice-preview-" + hashlib.sha256("\n".join(PROMPTS).encode()).hexdigest()[:16]
    with sessions() as db:
        if db.scalar(
            select(CorpusPublicationRecord.active).where(CorpusPublicationRecord.version == version)
        ):
            print(version, "already active")
            return
    items = []
    for prompt in PROMPTS:
        uid = uuid5(NAMESPACE_URL, "tutoragent/practice/" + prompt)
        items.append(
            RetrievalResource(
                id=uid,
                dataset_id=f"practice-{uid}",
                content=prompt,
                resource_type="writing_prompt",
                origin="generated",
                source="本地练习题库",
                attribution="TutorAgent 原创示例",
                license="开发预览，未经教师审核",
                processing_notes="Generated research preview only",
            )
        )
    ResourceStore(sessions).add_resources(items)
    encoder = TextEmbedding(
        model_name=MODEL,
        cache_dir=str(settings.embedding_cache_dir),
        local_files_only=True,
        threads=2,
    )
    index_resources(sessions, version, encoder, items, {}, practice_preview=True)
    print(version, len(items))


if __name__ == "__main__":
    main()
