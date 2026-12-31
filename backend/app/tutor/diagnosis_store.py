from uuid import NAMESPACE_URL, UUID, uuid5

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from app.core.errors import DomainError
from app.models import DraftRecord, TeachingSessionRecord, WorkflowEventRecord, WritingTaskRecord
from app.tutor.alignment import snapshot, upgrade_snapshot, validate_anchor
from app.tutor.models import (
    DiagnosisReportRecord,
    DiagnosisRunRecord,
    DraftSnapshotRecord,
    FindingRecord,
    WritingIssueEventRecord,
    WritingIssueRecord,
)
from app.tutor.schemas import (
    DiagnosisReport,
    DiagnosisResult,
    DraftSnapshot,
    Finding,
    RequiredPoint,
    TaskSpec,
)


def _restore_grammar_evidence(db, report: DiagnosisReport) -> None:
    """Recover literal edits lost by a previous check of the same immutable draft."""
    missing = {
        finding.issue_id
        for finding in report.findings
        if finding.kind == "grammar" and finding.origin_finding_id and not finding.anchors
    }
    for result in report.results:
        if result.kind == "grammar":
            missing.update(result.resolved_issue_ids)
    missing.difference_update(finding.issue_id for finding in report.findings if finding.anchors)
    if not missing:
        return
    findings = {finding.issue_id: finding for finding in report.findings}
    occupied = {
        (anchor.start, anchor.end)
        for finding in report.findings
        if finding.kind == "grammar"
        for anchor in finding.anchors
    }
    history = db.scalars(
        select(FindingRecord.payload)
        .join(DiagnosisReportRecord, FindingRecord.report_id == DiagnosisReportRecord.id)
        .where(
            FindingRecord.draft_id == report.draft.id,
            FindingRecord.issue_id.in_(missing),
            FindingRecord.report_id != report.id,
            FindingRecord.payload["verification_status"].as_string() == "verified",
        )
        .order_by(DiagnosisReportRecord.created_at.desc(), FindingRecord.id)
    )
    for row in history:
        old = Finding.model_validate(row)
        if old.kind != "grammar" or len(old.anchors) != 1 or old.expected_correction is None:
            continue
        evidence = old.anchors[0]
        span = (evidence.start, evidence.end)
        if (
            old.issue_id not in missing
            or span in occupied
            or old.expected_correction == evidence.exact
            or not validate_anchor(report.draft, evidence)
        ):
            continue
        findings[old.issue_id] = old
        missing.remove(old.issue_id)
        occupied.add(span)
    # This is input to the next diagnosis. Historical reports remain immutable.
    report.findings = list(findings.values())


class DiagnosisStore:
    def __init__(self, sessions) -> None:
        self.sessions = sessions

    def prior_evidence(self, report):
        """Recover the last anchored source for carried issues, including legacy reports."""
        missing = {f.issue_id for f in report.findings if f.origin_finding_id and not f.anchors}
        if not report.issue_reviews:
            missing.update(i for result in report.results for i in result.resolved_issue_ids)
        if not missing:
            return {}
        sources = {}
        with self.sessions() as db:
            rows = db.execute(
                select(FindingRecord.payload, DraftSnapshotRecord.payload)
                .select_from(FindingRecord)
                .join(DraftSnapshotRecord, DraftSnapshotRecord.draft_id == FindingRecord.draft_id)
                .where(
                    FindingRecord.issue_id.in_(missing),
                    DraftSnapshotRecord.student_id == report.draft.student_id,
                    DraftSnapshotRecord.task_id == report.draft.task_id,
                    DraftSnapshotRecord.version <= report.draft.version,
                ).order_by(DraftSnapshotRecord.version.desc())
            )
            for raw, snapshot_data in rows:
                if not raw.get("anchors"):
                    continue
                finding = Finding.model_validate(raw)
                if finding.issue_id not in sources:
                    source = DraftSnapshot.model_validate(snapshot_data)
                    sources[finding.issue_id] = (source, finding)
        return sources

    def session_for_request(self, request_id):
        with self.sessions() as db:
            event = db.get(WorkflowEventRecord, request_id)
            return event.session_id if event else None

    def issue_failures(self, issue_ids):
        if not issue_ids:
            return {}
        with self.sessions() as db:
            events = db.scalars(
                select(WritingIssueEventRecord)
                .where(WritingIssueEventRecord.issue_id.in_(issue_ids))
                .order_by(
                    WritingIssueEventRecord.draft_version, WritingIssueEventRecord.observed_at
                )
            ).all()
            versions = {}
            for event in events:
                versions.setdefault(event.issue_id, {})[event.draft_version] = event.status
            counts = {}
            for issue_id, history in versions.items():
                last_resolution = max(
                    (version for version, status in history.items() if status == "resolved"),
                    default=0,
                )
                counts[issue_id] = max(
                    0,
                    sum(
                        status == "open" and version > last_resolution
                        for version, status in history.items()
                    )
                    - 1,
                )
            return counts

    def task(self, task_id: UUID) -> TaskSpec:
        with self.sessions() as db:
            row = db.get(WritingTaskRecord, task_id)
            if row is None:
                raise DomainError("task_missing", "Task not found", 404)
            return TaskSpec(
                id=row.id,
                prompt=row.prompt,
                genre=row.genre,
                grade=row.grade,
                required_points=[
                    RequiredPoint.model_validate(value)
                    for value in row.task_spec["required_points_structured"]
                ]
                if row.task_spec.get("required_points_structured")
                else [
                    RequiredPoint(id=f"point-{index}", description=value)
                    for index, value in enumerate(row.required_points)
                ],
                required_sections=row.task_spec.get("required_sections", []),
                rubric_version=row.task_spec.get("rubric_version", "project-writing-v1"),
                teacher_reviewed=bool(row.task_spec.get("teacher_reviewed")),
            )

    def prepare(self, draft_id: UUID, student_id: UUID, *, final_review: bool = False):
        with self.sessions.begin() as db:
            draft = db.get(DraftRecord, draft_id)
            if draft is None or draft.student_id != student_id:
                raise DomainError("draft_missing", "Draft not found", 404)
            previous = db.scalar(
                select(DraftSnapshotRecord)
                .where(
                    DraftSnapshotRecord.student_id == student_id,
                    DraftSnapshotRecord.task_id == draft.task_id,
                    DraftSnapshotRecord.version < draft.version,
                )
                .order_by(DraftSnapshotRecord.version.desc())
                .limit(1)
            )
            old = (
                upgrade_snapshot(DraftSnapshot.model_validate(previous.payload))
                if previous
                else None
            )
            if previous and old and previous.payload != old.model_dump(mode="json"):
                # Upgrade derived JSON only; immutable submitted draft text is never changed.
                previous.payload = old.model_dump(mode="json")
                previous.content_hash = old.content_hash
            current, changes = snapshot(
                draft_id=draft.id,
                student_id=draft.student_id,
                task_id=draft.task_id,
                version=draft.version,
                text=draft.content,
                previous=old,
                final_review=final_review,
            )
            db.execute(
                insert(DraftSnapshotRecord)
                .values(
                    draft_id=draft.id,
                    student_id=student_id,
                    task_id=draft.task_id,
                    version=draft.version,
                    content_hash=current.content_hash,
                    payload=current.model_dump(mode="json"),
                )
                .on_conflict_do_update(
                    index_elements=["draft_id"],
                    set_={
                        "content_hash": current.content_hash,
                        "payload": current.model_dump(mode="json"),
                    },
                )
            )
            prior = db.scalar(
                select(DiagnosisReportRecord)
                .where(
                    DiagnosisReportRecord.student_id == student_id,
                    DiagnosisReportRecord.task_id == draft.task_id,
                    DiagnosisReportRecord.draft_version <= draft.version,
                )
                .order_by(
                    DiagnosisReportRecord.draft_version.desc(),
                    DiagnosisReportRecord.created_at.desc(),
                )
                .limit(1)
            )
            report = DiagnosisReport.model_validate(prior.payload) if prior else None
            if report:
                report.draft = upgrade_snapshot(report.draft)
                _restore_grammar_evidence(db, report)
                for finding in report.findings:
                    if finding.kind == "grammar" and not finding.sentence_ids:
                        # Recover scope from old exact offsets, without treating old model
                        # coverage as current. Analyzer-version checks still force a recheck.
                        finding.sentence_ids = [
                            sentence.id
                            for sentence in report.draft.sentences
                            if any(
                                sentence.start <= evidence.start < evidence.end <= sentence.end
                                and report.draft.text[evidence.start : evidence.end]
                                == evidence.exact
                                for evidence in finding.anchors
                            )
                        ]
            if report and report.draft.id == current.id:
                old = report.draft
                current, changes = snapshot(
                    draft_id=draft.id,
                    student_id=student_id,
                    task_id=draft.task_id,
                    version=draft.version,
                    text=draft.content,
                    previous=report.draft,
                    final_review=final_review,
                )
            return current, changes, old, report

    def report_for_request(self, request_id: UUID) -> DiagnosisReport | None:
        with self.sessions() as db:
            row = db.scalar(
                select(DiagnosisReportRecord).where(DiagnosisReportRecord.request_id == request_id)
            )
            return DiagnosisReport.model_validate(row.payload) if row else None

    def branch(self, job_id: str) -> DiagnosisResult | None:
        with self.sessions() as db:
            row = db.scalar(select(DiagnosisRunRecord).where(DiagnosisRunRecord.job_id == job_id))
            return DiagnosisResult.model_validate(row.payload) if row else None

    def save_branch(self, value: DiagnosisResult) -> DiagnosisResult:
        with self.sessions.begin() as db:
            db.execute(
                insert(DiagnosisRunRecord)
                .values(
                    id=value.id,
                    job_id=value.job_id,
                    draft_id=value.draft_id,
                    kind=value.kind.value,
                    status=value.status,
                    analyzer_version=value.analyzer_version,
                    coverage=value.analyzed_block_ids,
                    payload=value.model_dump(mode="json"),
                )
                .on_conflict_do_nothing(index_elements=["job_id"])
            )
        return self.branch(value.job_id) or value

    def save_report(
        self, report: DiagnosisReport, prior: DiagnosisReport | None
    ) -> DiagnosisReport:
        with self.sessions.begin() as db:
            event = db.get(WorkflowEventRecord, report.request_id, with_for_update=True)
            if event is None or event.student_id != report.draft.student_id:
                raise DomainError("request_missing", "Request not found", 404)
            existing = db.scalar(
                select(DiagnosisReportRecord).where(
                    DiagnosisReportRecord.request_id == report.request_id
                )
            )
            if existing:
                return DiagnosisReport.model_validate(existing.payload)
            session = db.get(TeachingSessionRecord, event.session_id, with_for_update=True)
            current = session is not None and session.current_draft_id == report.draft.id
            db.add(
                DiagnosisReportRecord(
                    id=report.id,
                    request_id=report.request_id,
                    draft_id=report.draft.id,
                    student_id=report.draft.student_id,
                    task_id=report.draft.task_id,
                    draft_version=report.draft.version,
                    status=report.status,
                    payload=report.model_dump(mode="json"),
                )
            )
            db.flush()
            for result in report.results:
                row = db.get(DiagnosisRunRecord, result.id)
                if row:
                    row.report_id = report.id
                else:
                    db.add(
                        DiagnosisRunRecord(
                            id=result.id,
                            report_id=report.id,
                            job_id=result.job_id,
                            draft_id=result.draft_id,
                            kind=result.kind.value,
                            status=result.status,
                            analyzer_version=result.analyzer_version,
                            coverage=result.analyzed_block_ids,
                            payload=result.model_dump(mode="json"),
                        )
                    )
            for finding in report.findings:
                issue = db.get(WritingIssueRecord, finding.issue_id)
                status = "open" if finding.verification_status == "verified" else "pending_review"
                if issue is None:
                    issue = WritingIssueRecord(
                        id=finding.issue_id,
                        student_id=report.draft.student_id,
                        task_id=report.draft.task_id,
                        kind=finding.kind.value,
                        issue_type=finding.issue_type,
                        current_status=status if current else "archived",
                        latest_draft_version=report.draft.version,
                        summary=finding.explanation,
                    )
                    db.add(issue)
                    db.flush()
                elif current and issue.latest_draft_version <= report.draft.version:
                    issue.current_status, issue.latest_draft_version = status, report.draft.version
                    issue.kind = finding.kind.value
                    issue.summary = finding.explanation
                db.add(
                    FindingRecord(
                        id=finding.id,
                        issue_id=finding.issue_id,
                        report_id=report.id,
                        draft_id=report.draft.id,
                        payload=finding.model_dump(mode="json"),
                    )
                )
                db.flush()
                db.add(
                    WritingIssueEventRecord(
                        id=uuid5(NAMESPACE_URL, f"{report.id}:{finding.issue_id}"),
                        issue_id=finding.issue_id,
                        draft_id=report.draft.id,
                        draft_version=report.draft.version,
                        report_id=report.id,
                        finding_id=finding.id,
                        status=status,
                    )
                )
            observed = {finding.issue_id for finding in report.findings}
            resolved = {
                issue
                for result in report.results
                if result.status == "complete"
                for issue in result.resolved_issue_ids
            }
            removed = {r.issue_id for r in report.issue_reviews if r.status == "removed"}
            for old in prior.findings if prior else []:
                if old.issue_id in observed:
                    continue
                status = "resolved" if old.issue_id in resolved else "pending_review"
                if old.issue_id in removed:
                    status = "removed"
                issue = db.get(WritingIssueRecord, old.issue_id)
                if issue and current and issue.latest_draft_version <= report.draft.version:
                    issue.current_status, issue.latest_draft_version = status, report.draft.version
                if issue:
                    db.add(
                        WritingIssueEventRecord(
                            id=uuid5(NAMESPACE_URL, f"{report.id}:{old.issue_id}"),
                            issue_id=old.issue_id,
                            draft_id=report.draft.id,
                            draft_version=report.draft.version,
                            report_id=report.id,
                            status=status,
                        )
                    )
        return report
