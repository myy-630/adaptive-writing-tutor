"""Published pgvector corpora and the v0.38 lexical-first feedback-case cascade."""

import math
import threading
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi
from sqlalchemy import bindparam, select

from app.core.errors import DomainError
from app.domain.schemas import RetrievalResult
from app.services.retrieval.hybrid import reciprocal_rank_fusion, rewrite_query, tokenize
from app.services.retrieval.store import ResourceStore
from app.tutor.models import (
    CorpusPublicationRecord,
    FeedbackCaseRecord,
    ResourceEmbeddingRecord,
    Vector768,
)

if TYPE_CHECKING:
    from app.domain.schemas import RetrievalResource
    from app.services.retrieval.prompt_matching import PromptFeatures

MODEL = "BAAI/bge-base-en-v1.5"


def lexical_scores(documents: list[str], terms: list[str]):
    index = BM25Okapi([tokenize(text) or ["__empty__"] for text in documents])
    # Common metadata can make average IDF negative in small, homogeneous categories.
    # Keep a positive floor so a matching evidence term never lowers its candidate rank.
    index.idf = {term: max(0.01, weight) for term, weight in index.idf.items()}
    return index.get_scores(terms)


def comparable_evidence(query: str, candidate: str) -> bool:
    left, right = set(tokenize(query)), set(tokenize(candidate))
    return bool(left and right) and len(left & right) / min(len(left), len(right)) >= 0.25


class PublishedRetriever:
    def __init__(self, sessions, settings, *, encoder=None, cache=None, case_cache=None) -> None:
        self.sessions, self.settings, self.cache = sessions, settings, cache
        self.encoder = encoder
        self.case_cache = case_cache
        self._model_lock = threading.Lock()
        self._bank_lock = threading.Lock()
        self._bank: tuple[str | None, dict[UUID, tuple[RetrievalResource, PromptFeatures]]] = (
            None,
            {},
        )

    def _encode(self, text: str) -> list[float]:
        with self._model_lock:
            if self.encoder is None:
                self.encoder = TextEmbedding(
                    model_name=MODEL,
                    cache_dir=str(self.settings.embedding_cache_dir),
                    local_files_only=True,
                )
            vector = [float(item) for item in next(iter(self.encoder.embed([text])))]
            tokenizer = getattr(getattr(self.encoder, "model", None), "tokenizer", None)
            if tokenizer is not None:
                from tokenizers import Tokenizer

                counter = Tokenizer.from_str(tokenizer.to_str())
                counter.no_truncation()
                if len(counter.encode(text).ids) > 512:
                    raise DomainError(
                        "embedding_input_over_budget",
                        "Narrow the evidence query before embedding",
                        422,
                    )
        if (
            len(vector) != 768
            or not all(math.isfinite(value) for value in vector)
            or not any(vector)
        ):
            raise DomainError(
                "embedding_model_mismatch", "Expected a finite BGE-base 768-dimensional vector", 409
            )
        return vector

    def publication(self, kind: str) -> tuple[str, str] | None:
        with self.sessions() as db:
            row = db.execute(
                select(CorpusPublicationRecord.version, CorpusPublicationRecord.model_version)
                .where(
                    CorpusPublicationRecord.active.is_(True),
                    CorpusPublicationRecord.manifest["kind"].as_string() == kind,
                )
                .order_by(CorpusPublicationRecord.created_at.desc())
                .limit(1)
            ).first()
            if row is None:
                return None
            if row.model_version != MODEL:
                raise DomainError(
                    "embedding_model_mismatch",
                    "Published model version does not match the configured encoder",
                    409,
                )
            return row.version, row.model_version

    def search(self, query) -> list[RetrievalResult]:
        publication = self.publication("resources")
        if publication is None:
            raise DomainError("index_missing", "No published pgvector teaching corpus", 409)
        version, model = publication
        if not query.text.strip():
            return []
        if self.cache:
            cached = self.cache.get(version + ":" + model, query)
            if cached is not None:
                return cached
        with self.sessions() as db:
            eligible_ids = set(
                db.scalars(
                    select(ResourceEmbeddingRecord.resource_id).where(
                        ResourceEmbeddingRecord.corpus_version == version
                    )
                )
            )
            reviews = (
                db.scalar(
                    select(CorpusPublicationRecord.manifest["resource_reviews"]).where(
                        CorpusPublicationRecord.version == version
                    )
                )
                or {}
            )

        def reviewed(item):
            metadata = reviews.get(str(item.id))
            return (
                item.model_copy(
                    update={
                        "knowledge_node_ids": metadata["knowledge_node_ids"],
                        "grade": metadata.get("grade", item.grade),
                        "genre": metadata.get("genre", item.genre),
                    }
                )
                if metadata
                else item
            )

        resources = [
            item
            for item in (reviewed(value) for value in ResourceStore(self.sessions).list_resources())
            if item.id in eligible_ids and self._matches(item, query)
        ]
        if not resources:
            return []
        rewrite = rewrite_query(query.text)
        scores = lexical_scores([item.content for item in resources], rewrite.bm25_terms)
        lexical = [
            resources[index].id
            for index in sorted(
                range(len(resources)), key=lambda index: (-scores[index], str(resources[index].id))
            )[:40]
        ]
        vector = self._encode(rewrite.normalized)
        distance = ResourceEmbeddingRecord.embedding.op("<=>")(
            bindparam("query_vector", type_=Vector768())
        )
        with self.sessions() as db:
            dense = list(
                db.scalars(
                    select(ResourceEmbeddingRecord.resource_id)
                    .where(
                        ResourceEmbeddingRecord.corpus_version == version,
                        ResourceEmbeddingRecord.resource_id.in_([item.id for item in resources]),
                    )
                    .order_by(distance)
                    .limit(30),
                    {"query_vector": vector},
                )
            )
        fused = reciprocal_rank_fusion(lexical, dense, 60)
        by_id = {item.id: item for item in resources}
        results = [
            RetrievalResult(
                resource=by_id[resource_id],
                rank=rank + 1,
                score=fused[resource_id],
                match_reasons=["pgvector", "bm25", "rrf", "metadata_filter"],
            )
            for rank, resource_id in enumerate(
                sorted(fused, key=lambda value: (-fused[value], str(value)))[: query.top_k]
            )
        ]
        if self.cache:
            self.cache.put(version + ":" + model, query, results)
        return results

    @staticmethod
    def _matches(resource, query):
        from app.services.retrieval.hybrid import HybridRetriever

        return HybridRetriever._matches(resource, query)

    def _prompt_bank(self, version):
        from app.domain.enums import ResourceType
        from app.models.retrieval import RetrievalResourceRecord as Resource
        from app.services.retrieval.prompt_matching import FEATURE_VERSION, PromptFeatures, extract

        with self._bank_lock:
            if self._bank[0] == version:
                return self._bank[1]
            with self.sessions() as db:
                saved = (
                    db.scalar(
                        select(CorpusPublicationRecord.manifest[FEATURE_VERSION]).where(
                            CorpusPublicationRecord.version == version
                        )
                    )
                    or {}
                )
                rows = db.scalars(
                    select(Resource)
                    .join(
                        ResourceEmbeddingRecord, Resource.id == ResourceEmbeddingRecord.resource_id
                    )
                    .where(
                        ResourceEmbeddingRecord.corpus_version == version,
                        Resource.resource_type == ResourceType.WRITING_PROMPT,
                    )
                    .order_by(Resource.id)
                )
                items = [
                    ResourceStore._to_schema(r)
                    for r in rows
                    if "v038_chunk_of=" not in r.processing_notes
                ]
            missing = [r for r in items if str(r.id) not in saved]
            features = {
                r.id: PromptFeatures.load(saved[str(r.id)]) for r in items if str(r.id) in saved
            }
            if missing:
                features.update(
                    zip([r.id for r in missing], extract([r.content for r in missing]), strict=True)
                )
            bank = {r.id: (r, features[r.id]) for r in items}
            self._bank = (version, bank)
            return bank

    def find_writing_prompts(self, text, top_k=3):
        from app.domain.enums import ResourceType
        from app.services.retrieval.prompt_matching import (
            FEATURE_VERSION,
            extract,
            identity,
            match,
            search_text,
            topic_overlap,
        )
        from app.services.retrieval.schemas import RetrievalQuery

        publication = self.publication("resources")
        if (
            self.settings.practice_preview_enabled
            and self.settings.deployment_scope == "noncommercial_research"
            and (not publication or not self._prompt_bank(publication[0]))
        ):
            publication = self.publication("practice_preview")
        if not publication or not text.strip():
            return []
        version, model = publication
        key = f"{version}:{model}:{FEATURE_VERSION}:zh2"
        query = RetrievalQuery(text=text, top_k=top_k, resource_types=[ResourceType.WRITING_PROMPT])
        if self.cache:
            cached = self.cache.get(key, query)
            if cached is not None:
                return cached
        bank = self._prompt_bank(version)
        source = None
        candidates = []
        target = identity(text)
        seen = {target}
        for rid, (item, features) in bank.items():
            normalized = identity(item.content)
            if normalized == target:
                source = features
            if normalized not in seen:
                candidates.append(rid)
                seen.add(normalized)
        if not candidates:
            return []
        ranking_text = search_text(text)
        if source is None or ranking_text != text:
            source = extract(
                [ranking_text], use_syntax=all(bank[i][1].sentences is not None for i in candidates)
            )[0]
        rewrite = rewrite_query(ranking_text)
        scores = lexical_scores([bank[i][0].content for i in candidates], rewrite.bm25_terms)
        lexical = sorted(
            candidates, key=dict(zip(candidates, scores, strict=True)).get, reverse=True
        )[:40]
        vector = self._encode(rewrite.normalized)
        table = ResourceEmbeddingRecord
        distance = table.embedding.op("<=>")(bindparam("q", type_=Vector768()))
        with self.sessions() as db:
            dense = list(
                db.scalars(
                    select(table.resource_id)
                    .where(table.corpus_version == version, table.resource_id.in_(candidates))
                    .order_by(distance, table.resource_id)
                    .limit(30),
                    {"q": vector},
                )
            )
        fused = reciprocal_rank_fusion(lexical, dense, 60)
        order = sorted(fused, key=lambda i: (-fused[i], i))
        ranks = {i: -n for n, i in enumerate(order, 1)}
        values, reasons = match(
            source, [bank[i][1] for i in candidates], [ranks.get(i, -math.inf) for i in candidates]
        )
        if ranking_text != text:
            overlap = topic_overlap(text, [bank[i][0].content for i in candidates])
            if overlap.max() > 0:
                values = 0.72 * values + 0.28 * overlap / overlap.max()
                reasons.append("bilingual_topic")
        ranked = sorted(zip(candidates, values, strict=True), key=lambda pair: -pair[1])
        results = [
            RetrievalResult(resource=bank[i][0], rank=n, score=float(score), match_reasons=reasons)
            for n, (i, score) in enumerate(ranked[: query.top_k], 1)
        ]
        if self.cache:
            self.cache.put(key, query, results)
        return results

    def rubric_examples(self, query, task):
        from app.domain.enums import ResourceType
        from app.services.retrieval.schemas import RetrievalQuery

        return [
            {
                "id": str(item.resource.id),
                "content": item.resource.content,
                "source": item.resource.source,
                "license": item.resource.license,
            }
            for item in self.search(
                RetrievalQuery(
                    text=query,
                    top_k=3,
                    grade=task.grade,
                    genre=task.genre,
                    resource_types=[ResourceType.RUBRIC_EXAMPLE],
                )
            )
        ]

    def _case_conditions(self, version, model, kind, *, preview=False, subtype=None):
        conditions = [
            FeedbackCaseRecord.corpus_version == version,
            FeedbackCaseRecord.model_version == model,
            FeedbackCaseRecord.split == "train",
            FeedbackCaseRecord.issue_type == kind,
            FeedbackCaseRecord.license_scope == "noncommercial_research",
        ]
        if preview:
            return [
                *conditions,
                FeedbackCaseRecord.publication_status == "research_preview",
                FeedbackCaseRecord.alignment_status == "pending_review",
                FeedbackCaseRecord.issue_subtype.is_not(None),
                FeedbackCaseRecord.issue_subtype == subtype,
            ]
        return [
            *conditions,
            FeedbackCaseRecord.publication_status == "published",
            FeedbackCaseRecord.alignment_status == "verified",
            FeedbackCaseRecord.case_quality > 0,
        ]

    def feedback_cases(
        self,
        *,
        kind: str,
        subtype: str | None,
        description: str,
        evidence: str,
        genre: str | None = None,
        strategy: Literal["adaptive", "bm25", "hybrid"] = "adaptive",
    ) -> dict:
        if self.settings.deployment_scope == "commercial":
            return {"status": "unavailable", "cases": [], "error_code": "leaf_noncommercial_only"}
        publication = self.publication("leaf")
        preview = False
        if publication is None and self.settings.leaf_research_preview_enabled:
            publication = self.publication("leaf_preview")
            preview = publication is not None
        if publication is None:
            return {"status": "unavailable", "cases": [], "error_code": "leaf_corpus_unpublished"}
        version, model = publication
        query = f"{kind} | {subtype or description} | {evidence}"
        cache_key = (
            self.case_cache.key(
                version, model, [query, subtype, genre, strategy], self.settings.case_minimum_score
            )
            if self.case_cache
            else None
        )
        if cache_key:
            cached = self.case_cache.get(cache_key)
            if cached is not None:
                return {**cached, "case_query_cache_hit": True, "query_embedding_calls": 0}
        if len(query.encode()) > 1800:
            return {"status": "unavailable", "cases": [], "error_code": "case_query_over_budget"}
        conditions = (
            self._case_conditions(version, model, kind, preview=True, subtype=subtype)
            if preview
            else self._case_conditions(version, model, kind)
        )
        with self.sessions() as db:
            cards = list(db.scalars(select(FeedbackCaseRecord).where(*conditions)))
        if preview:
            # A fixed expression or spelling example can share a broad subtype with
            # an unrelated mistake. Match its declared wording in the learner's quote.
            normalized = " " + " ".join(tokenize(evidence)) + " "
            cards = [
                card
                for card in cards
                if not (phrases := card.source_metadata.get("required_evidence_phrases"))
                or any(" " + " ".join(tokenize(phrase)) + " " in normalized for phrase in phrases)
            ]
            conditions.append(FeedbackCaseRecord.id.in_([card.id for card in cards]))
        if not cards:
            return {
                "status": "ok",
                "cases": [],
                "corpus_version": version,
                "query_embedding_calls": 0,
            }
        # The final selection rejects every explicitly different subtype. If
        # none can pass that same filter, dense ranking cannot produce a case.
        # Preserve untyped cards: they remain eligible in the existing filter.
        if (
            strategy == "adaptive"
            and kind == "grammar"
            and subtype
            and not any(not card.issue_subtype or card.issue_subtype == subtype for card in cards)
        ):
            response = {
                "status": "ok",
                "corpus_version": version,
                "model_version": model,
                "query_embedding_calls": 0,
                "path": "subtype_no_match",
                "candidate_counts": {"bm25": 0, "dense": 0, "reranked": 0, "final": 0},
                "cases": [],
                "case_query_cache_hit": False,
            }
            if cache_key:
                self.case_cache.put(cache_key, response)
            return response
        # The grammar shortcut needs actual lexical evidence, not just any top-ranked cards.
        scores = lexical_scores([card.retrieval_text for card in cards], tokenize(query))
        lexical_cards = [
            cards[index]
            for index in sorted(
                range(len(cards)), key=lambda index: (-scores[index], str(cards[index].id))
            )[:40]
        ]
        shortcut = strategy == "bm25" or (
            strategy == "adaptive"
            and kind == "grammar"
            and subtype is not None
            and sum(
                card.issue_subtype == subtype
                and card.case_quality >= 0.5
                and bool(card.feedback_strategy.strip())
                and comparable_evidence(evidence, card.evidence_excerpt)
                for card in lexical_cards[:10]
            )
            >= 3
        )
        dense_ids: list[UUID] = []
        if not shortcut:
            vector = self._encode(query)
            distance = FeedbackCaseRecord.embedding.op("<=>")(
                bindparam("query_vector", type_=Vector768())
            )
            with self.sessions() as db:
                dense_ids = list(
                    db.scalars(
                        select(FeedbackCaseRecord.id)
                        .where(*conditions)
                        .order_by(distance)
                        .limit(30),
                        {"query_vector": vector},
                    )
                )
        lexical_ids = [card.id for card in lexical_cards]
        by_id = {card.id: card for card in cards}
        fusion = reciprocal_rank_fusion(lexical_ids, dense_ids, 60)
        ranked = sorted(fusion, key=lambda value: (-fusion[value], str(value)))
        pool = (
            lexical_ids
            if shortcut
            else list(dict.fromkeys(ranked[:20] + lexical_ids[:5] + dense_ids[:5]))
        )
        scored = []
        for case_id in pool:
            card = by_id[case_id]
            if subtype and card.issue_subtype and subtype != card.issue_subtype:
                continue
            mechanism = 1.0 if subtype and card.issue_subtype == subtype else 0.5
            lexical_rank = (
                lexical_ids.index(case_id) if case_id in lexical_ids else len(lexical_ids)
            )
            semantic_rank = dense_ids.index(case_id) if case_id in dense_ids else len(dense_ids)
            evidence_rank = 1 - semantic_rank / max(len(dense_ids), 1)
            rank_score = 1 - ranked.index(case_id) / max(len(ranked), 1)
            genre_score = (
                0.5
                if not genre or not card.source_metadata.get("genre")
                else float(genre == card.source_metadata["genre"])
            )
            score = (
                (mechanism + card.case_quality + 1 / (lexical_rank + 1)) / 3
                if shortcut
                else 0.35 * mechanism
                + 0.25 * evidence_rank
                + 0.2 * card.case_quality
                + 0.1 * genre_score
                + 0.1 * rank_score
            )
            if score >= self.settings.case_minimum_score:
                scored.append((score, card))
        candidates = sorted(scored, key=lambda value: (-value[0], str(value[1].id)))[:8]
        chosen: list[tuple[float, FeedbackCaseRecord]] = []
        for score, card in candidates:
            if any(
                old[1].source_row_id == card.source_row_id
                or old[1].feedback_strategy == card.feedback_strategy
                for old in chosen
            ):
                continue
            chosen.append((score, card))
            if len(chosen) == 2:
                break
        response = {
            "status": "ok",
            "corpus_version": version,
            "model_version": model,
            "query_embedding_calls": 0 if shortcut else 1,
            "path": "bm25_only"
            if strategy == "bm25"
            else ("grammar_lexical" if shortcut else "hybrid"),
            "candidate_counts": {
                "bm25": len(lexical_ids),
                "dense": len(dense_ids),
                "reranked": len(pool),
                "final": len(chosen),
            },
            "cases": [
                {
                    "case_id": str(card.id),
                    "problem": card.problem_description,
                    "evidence_excerpt": card.evidence_excerpt,
                    "feedback_excerpt": card.feedback_excerpt,
                    "feedback_strategy": card.feedback_strategy,
                    "source_row_id": card.source_row_id,
                    "source": card.source_metadata.get("source_url"),
                    "attribution": card.source_metadata.get(
                        "attribution", "LEAF / Behzad et al. (2024) / EssayForum"
                    ),
                    "review_status": "research_preview" if preview else "verified",
                    "corpus_version": version,
                    "license": "CC BY-NC 4.0",
                    "quality": card.case_quality,
                    "score": score,
                    "match_reasons": [
                        "research_preview_exact_subtype" if preview else "verified_alignment",
                        "same_issue_type",
                        "lexical_shortcut" if shortcut else "independent_dense_recall",
                    ],
                }
                for score, card in chosen
            ],
        }
        response["case_query_cache_hit"] = False
        if cache_key:
            self.case_cache.put(cache_key, response)
        return response


class PublishedRetrievalRuntime:
    def __init__(self, store, settings) -> None:
        from app.services.retrieval.cache import RedisRetrievalCache
        from app.tutor.case_cache import PublicCaseCache

        self.cache = RedisRetrievalCache(settings) if settings.retrieval_cache_enabled else None
        self.case_cache = PublicCaseCache(settings) if settings.retrieval_cache_enabled else None
        self.retriever = PublishedRetriever(
            store.sessions, settings, cache=self.cache, case_cache=self.case_cache
        )

    def current(self):
        return self.retriever

    def close(self):
        if self.cache:
            self.cache.close()
        if self.case_cache:
            self.case_cache.close()
