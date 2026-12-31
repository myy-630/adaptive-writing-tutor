"""Versioned analytic assessment of a saved essay, independent of learner mastery."""

from pydantic import Field, ValidationError, field_validator

from app.domain.schemas import DomainModel

VERSION = "writing-quality-v1"

# Codes and weights are server-owned. Descriptions define the target at the learner's grade.
CRITERIA = {
    "grammar": {
        "verbs": (
            "时态、主谓一致和动词形式",
            25,
            "Verb forms, tense and agreement fit the intended timeline and subjects.",
        ),
        "words": (
            "名词、冠词、代词和介词",
            20,
            "Number, determiners, pronouns and prepositions are accurate in context.",
        ),
        "syntax": ("句法准确性", 30, "Clauses, word order and sentence boundaries are controlled."),
        "mechanics": (
            "拼写和标点",
            15,
            "Spelling, capitalization and punctuation support reading.",
        ),
        "impact": (
            "语法对理解的影响",
            10,
            "The reader can recover meaning without rereading due to grammar errors.",
        ),
    },
    "structure": {
        "genre": (
            "文体结构",
            25,
            "Follow genre conventions. For letters assess greeting, purpose, body and close.",
        ),
        "focus": (
            "段落划分与主题",
            25,
            "Each paragraph has a clear purpose and appropriate scope.",
        ),
        "order": (
            "整体逻辑与顺序",
            25,
            "Ideas progress in a coherent order and the ending follows from the body.",
        ),
        "links": (
            "句间和段间衔接",
            25,
            "References and transitions make actual relationships clear.",
        ),
    },
    "content": {
        "coverage": (
            "题目要点覆盖",
            30,
            "Use point checks, prompt constraints, required points and allowed alternatives.",
        ),
        "relevance": ("主题相关性", 20, "Details serve the topic and communicative purpose."),
        "development": ("观点与展开", 25, "Develop reasons or events sufficiently for this genre."),
        "support": ("例子与细节", 15, "Specific examples or details support the intended point."),
        "effect": (
            "内容合理性与说服力",
            10,
            "Claims follow from evidence, or events and details are credible for the genre.",
        ),
    },
    "language": {
        "precision": ("用词与搭配", 25, "Words convey the intended meaning and combine naturally."),
        "vocabulary": (
            "词汇丰富度",
            15,
            "Vocabulary is varied where useful and precise for the task.",
        ),
        "variety": (
            "句式多样性与效果",
            20,
            "Sentence patterns suit the ideas. Reward effective simplicity.",
        ),
        "clarity": (
            "清晰与简洁",
            20,
            "Wording is clear, economical and free of distracting repetition.",
        ),
        "register": (
            "语体、语气与读者",
            20,
            "Tone fits the audience. For formal letters, grade 5 consistently respectful, "
            "4 minor lapses, 3 occasional bluntness, 2 repeated inappropriate tone, "
            "1 pervasive mismatch, 0 wholly unsuitable. Check accusations even when grammatical.",
        ),
    },
}


class Rating(DomainModel):
    code: str
    level: int = Field(strict=True, ge=0, le=5)
    reason: str = Field(min_length=1, max_length=350)
    quote: str = Field(min_length=1, max_length=400)


class RatedOutput(DomainModel):
    ratings: list[Rating] = Field(default_factory=list)

    @field_validator("ratings", mode="before")
    @classmethod
    def tolerate_bad_ratings(cls, values):
        # A malformed score must not discard otherwise usable diagnostic evidence.
        if not isinstance(values, list):
            return []
        try:
            return [Rating.model_validate(v) for v in values]
        except ValidationError:
            return []


class Criterion(Rating):
    label: str
    weight: int


def instructions(kind: str) -> str:
    targets = " ".join(f"{code}: {desc}" for code, (_, _, desc) in CRITERIA[kind].items())
    return (
        "\nRate the entire original draft for this grade, genre and prompt. "
        'Include ratings: [{"code":"...","level":3,"reason":"中文评价","quote":"excerpt"}]. '
        "Use each code once. Explain in Chinese. Cite a unique continuous "
        "excerpt from the current draft, even for strengths. Give no rewritten answers. "
        "Judge actual quality. Ignore issue counts, uncertain and historic hints. "
        "For each target use 5 only for consistently effective, demonstrated control throughout, "
        "4 mostly effective with minor limitations, 3 adequate but uneven, 2 frequent limitations, "
        "1 minimal success, 0 demonstrable failure. Omit unsupported criteria. "
        "Do not reward complexity for its own sake. Adapt to the task and audience. " + targets
    )


def validated(kind: str, ratings, text: str) -> list[Criterion]:
    targets = CRITERIA[kind]
    try:
        rows = [Rating.model_validate(row) for row in ratings]
    except (ValidationError, TypeError):
        return []
    by_code = {row.code: row for row in rows}
    if len(rows) != len(targets) or by_code.keys() != targets.keys():
        return []
    if any(
        not row.reason.strip() or not row.quote.strip() or text.count(row.quote) != 1
        for row in rows
    ):
        return []
    return [
        Criterion(**by_code[code].model_dump(), label=label, weight=weight)
        for code, (label, weight, _) in targets.items()
    ]
