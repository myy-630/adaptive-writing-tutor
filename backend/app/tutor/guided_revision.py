"""Evidence and revision actions for teaching without feedback-case retrieval."""

import re

from app.tutor.case_query import grammar_case_subtype
from app.tutor.schemas import DiagnosticKind, DraftSnapshot, Finding

# These are learner operations. None contains a source essay or a model answer.
ACTIONS = {
    "subject_verb_agreement": "找出这个谓语真正对应的主语，判断人称和单复数，再核对谓语形式。",
    "past_tense": "找出叙述这件事的时间线索，判断动作发生的时间，再检查动词形式。",
    "present_general": "区分眼前讲的是常态还是过去的一件事，再检查这个动词的时间形式。",
    "relative_pronoun": "先找出从句修饰谁或什么，再判断连接词在从句中做什么成分。",
    "modal_subject_review": "找出情态动词前的名词，判断这里指一个还是多个，再检查名词形式。",
    "introductory_comma": "圈出句首的过渡词，再检查它与后面主句之间的标点。",
    "punctuation_spacing": "检查标点前后单词的间隔，并与同段相同标点的写法对照。",
    "verb_complement_preposition": "找出这个动词所支配的对象，检查它们之间是否需要介词。",
    "letter_spelling": "确认想写的那个词，再对照字母顺序检查标出的位置。",
    "missing_article": "先找出这个短语的中心名词，再判断它在这里需要什么限定词。",
    "wrong_article": "判断这里是泛指还是特指，再检查冠词是否适合这个名词。",
    "a_an_choice": "读出冠词后紧接的词，根据开头的声音检查冠词。",
    "pronoun_reference": "指出这个代词具体代替谁或什么，再检查读者能否唯一确定所指。",
    "run_on": "分别找出两部分的主语和谓语，再判断两个完整分句的边界该怎样表达。",
    "clause_boundary": "给两边各找一个主语和谓语，再检查它们是否已经恰当地连接。",
    "dependent_fragment": "找到引出从句的词，再看这个从句能接到哪个完整的主句上。",
    "word_order": "圈出位置可疑的部分，辨认它修饰或补充哪个词，再比较两者的位置。",
    "spelling": "先确认本来想表达的单词，再逐个对照字母，看看哪一处需要调整。",
    "punctuation": "读到标记处时判断两边的成分是什么关系，再检查标点能否表示这种关系。",
    "preposition": "找出这个短语的中心词，核对它和后面的名词或动作通常怎样搭配。",
    "incorrect_verb_form": "找出支配这个动词形式的词或时间线索，再检查动词在句中的作用。",
    "word_form": "判断这个位置在句中承担什么成分，再检查所用的词形。",
    "word_choice": "先用自己的话说出想表达的意思，再检查选词在这个语境中的含义。",
    "collocation": "把搭配的两个词一起读，检查它们能否共同表达这里的意思。",
    "language_word_choice": "说说这个词在这里想表达什么，再比较它的含义是否贴切。",
    "language_collocation": "把相邻的词放在一起读，检查这个搭配能否表达原意。",
    "language_redundancy": "找出重复表达同一个意思的部分，尝试精简。",
    "language_clarity": "想想读者可能怎样理解这句话，再把容易引起歧义的地方写清楚。",
    "unsupported_claim": (
        "分别指出结论和文中已有的依据。"
        "选一个做法：补能支持这项结论的依据，或把结论收窄到现有依据支持的程度。"
    ),
    "example_not_explained": "找出例子要支持的理由，再用自己的话说出两者怎样联系。",
    "off_topic": "对照题目与这句话的讨论对象，找出范围不同的地方，再决定保留哪些内容。",
    "contradictory_claims": "对照两处判断，检查它们是否针对同一对象和条件，再决定要澄清哪一点。",
    "missing_required_point": "对照题目中这项要求和已有内容，确定在哪一段补上回应。",
    "sentence_link": "把这两句连起来读，检查指代、先后顺序和逻辑关系是否清楚。",
    "transition_break": "各用几个字概括相邻两段，判断它们是递进、转折还是因果，再检查过渡。",
    "order_break": "圈出读者需要先知道的信息，检查它是否出现在依赖它的叙述之前。",
    "paragraph_mixed_focus": "给这段拟一个小标题，找出与标题关系最弱的一句，决定移走还是说明联系。",
    "intro_conclusion_mismatch": "分别用一句话概括开头和结尾的立场，再确认结尾回应了哪个问题。",
    "missing_required_section": "对照题目要求找出缺少的段落功能，再决定在哪一处补上。",
}
GENERAL = {
    "language": "结合读者和写作目的，检查用词、句式和语气是否合适。",
    "grammar": "把标出的表达放回完整句子，先说明它在句中的作用，再试改这一处。",
    "structure": "概括有关段落各自的作用，再判断读者需要先知道什么。",
    "content": "将这处意思与题目或相邻句对照，找出需要解释的关系，再试着补充或收窄。",
}


def revision_action(finding: Finding) -> str:
    label = finding.subtype or finding.issue_type
    if finding.kind == DiagnosticKind.GRAMMAR:
        refined = grammar_case_subtype(finding, label)
        if refined != label:
            # A more precise mechanism must never inherit a conflicting coarse rule.
            return ACTIONS.get(refined, GENERAL["grammar"])
    return ACTIONS.get(label, GENERAL[finding.kind.value])


def current_evidence(finding: Finding, draft: DraftSnapshot) -> bool:
    if not finding.anchors:
        evidence = finding.absence_evidence
        return bool(
            evidence
            and evidence.checked_block_ids
            and set(evidence.checked_block_ids) <= {block.id for block in draft.blocks}
        )
    return all(
        a.draft_id == draft.id
        and a.draft_version == draft.version
        and a.end <= len(draft.text)
        and draft.text[a.start : a.end] == a.exact
        for a in finding.anchors
    )


def anchor_text(finding: Finding) -> str:
    return next((a.exact for a in finding.anchors if len(a.exact) <= 140), "")


def with_location(message: str, finding: Finding, level: int) -> str:
    quote = anchor_text(finding)
    if (
        level < 1
        or not quote
        or re.search(r"(?<![A-Za-z0-9])" + re.escape(quote) + r"(?![A-Za-z0-9])", message)
    ):
        return message
    return f"请看原文中的「{quote}」。{message}"


def unsupported_quotes(message: str, draft: DraftSnapshot) -> bool:
    # Check English text presented explicitly as a quotation of this draft. Ordinary
    # Chinese questions, alternative examples and metalinguistic terms need no anchor.
    quotes = re.findall(r"(?:原文中的?|文中(?:的|写道)|你写的)[：:\s]*[「“]([^」”]+)[」”]", message)
    return any(re.search(r"[a-zA-Z]", quote) and quote not in draft.text for quote in quotes)
