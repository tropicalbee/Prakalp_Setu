from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, replace
from typing import Literal, Mapping, Sequence

from scheme_ingestion import plain_scheme_text


ChecklistKind = Literal["eligibility", "document", "application_step", "verification"]
ChecklistStatus = Literal["pending", "completed", "needs_review"]


@dataclass(frozen=True)
class ChecklistItem:
    item_id: str
    kind: ChecklistKind
    title: str
    status: ChecklistStatus
    can_complete: bool
    evidence: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ApplicationChecklist:
    scheme_id: str
    scheme_name: str
    source_url: str | None
    source_status: str
    items: tuple[ChecklistItem, ...]
    completed_count: int
    total_completable: int
    submission_mode: Literal["guidance_only"] = "guidance_only"

    def to_dict(self) -> dict[str, object]:
        return {
            "scheme_id": self.scheme_id,
            "scheme_name": self.scheme_name,
            "source_url": self.source_url,
            "source_status": self.source_status,
            "items": [item.to_dict() for item in self.items],
            "completed_count": self.completed_count,
            "total_completable": self.total_completable,
            "submission_mode": self.submission_mode,
        }


@dataclass(frozen=True)
class ApplicationAssistanceResult:
    checklist: ApplicationChecklist
    progress_updated: bool
    update_error: str | None
    action_blocked: bool
    safety_boundary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "checklist": self.checklist.to_dict(),
            "progress_updated": self.progress_updated,
            "update_error": self.update_error,
            "action_blocked": self.action_blocked,
            "safety_boundary": self.safety_boundary,
        }


_PROHIBITED_ACTION = re.compile(
    r"\b(?:submit|file|send)\b.{0,30}\b(?:application|form)\b|"
    r"\bapply\b.{0,20}\bfor me\b|"
    r"\b(?:handle|enter|read|bypass)\b.{0,20}\b(?:otp|captcha)\b|"
    r"\b(?:make|send|complete|pay)\b.{0,20}\b(?:payment|fee)\b|"
    r"\bupload\b",
    re.I,
)
_COMPLETE_STEP = re.compile(
    r"\b(?:mark\s+)?(?:step|item)\s*#?\s*(\d{1,2})\s*(?:as\s+)?(?:done|complete|completed)\b|"
    r"\b(?:completed|complete|done with)\s+(?:step|item)\s*#?\s*(\d{1,2})\b",
    re.I,
)
_REOPEN_STEP = re.compile(
    r"\b(?:reopen|undo|mark)\s+(?:step|item)\s*#?\s*(\d{1,2})\s*(?:as\s+)?(?:pending|incomplete)?\b",
    re.I,
)
_HEADER_PREFIXES = (
    "scheme name:",
    "ministry:",
    "applicable states:",
    "section:",
)


def is_progress_message(message: str) -> bool:
    return bool(_COMPLETE_STEP.search(message) or _REOPEN_STEP.search(message))


def _item_id(scheme_id: str, kind: ChecklistKind, title: str) -> str:
    payload = f"{scheme_id}\0{kind}\0{title.casefold()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _item(
    scheme_id: str,
    kind: ChecklistKind,
    title: str,
    *,
    can_complete: bool = True,
    status: ChecklistStatus = "pending",
    evidence: str | None = None,
) -> ChecklistItem:
    clean_title = " ".join(title.split()).strip(" -*.")[:240]
    return ChecklistItem(
        item_id=_item_id(scheme_id, kind, clean_title),
        kind=kind,
        title=clean_title,
        status=status,
        can_complete=can_complete,
        evidence=evidence[:1_000] if evidence else None,
    )


def _application_steps(text: str) -> tuple[str, ...]:
    lines = []
    for raw_line in plain_scheme_text(text).splitlines():
        line = " ".join(re.sub(r"<[^>]+>", " ", raw_line).split()).strip()
        if not line or line.casefold().startswith(_HEADER_PREFIXES):
            continue
        line = re.sub(r"^(?:[-*]|\d+[.)])\s*", "", line).strip()
        if len(line) >= 8:
            lines.append(line)
    if len(lines) <= 1 and lines:
        sentence_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", lines[0])
        lines = [part.strip() for part in sentence_parts if len(part.strip()) >= 8]
    unique: list[str] = []
    seen: set[str] = set()
    for line in lines:
        normalized = line.casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        unique.append(line)
        if len(unique) >= 12:
            break
    return tuple(unique)


def _restore_items(existing: Mapping[str, object] | None) -> dict[str, ChecklistStatus]:
    if not isinstance(existing, Mapping):
        return {}
    raw_items = existing.get("items")
    if not isinstance(raw_items, list):
        return {}
    statuses: dict[str, ChecklistStatus] = {}
    for raw_item in raw_items:
        if not isinstance(raw_item, Mapping):
            continue
        item_id = raw_item.get("item_id")
        status = raw_item.get("status")
        if isinstance(item_id, str) and status in {"pending", "completed", "needs_review"}:
            statuses[item_id] = status  # type: ignore[assignment]
    return statuses


def build_application_checklist(
    evidence: Sequence[Mapping[str, object]],
    *,
    existing: Mapping[str, object] | None = None,
    eligibility: Mapping[str, object] | None = None,
) -> ApplicationChecklist:
    if not evidence:
        raise ValueError("application checklist requires scheme evidence")
    selected = evidence[0]
    scheme_id = str(selected.get("scheme_id", "")).strip()
    scheme_name = str(selected.get("scheme_name", "")).strip()
    if not scheme_id or not scheme_name:
        raise ValueError("application evidence requires scheme identity")

    existing_statuses = _restore_items(existing)
    items: list[ChecklistItem] = []
    eligibility_criteria = eligibility.get("criteria") if isinstance(eligibility, Mapping) else None
    if isinstance(eligibility_criteria, list):
        for criterion in eligibility_criteria:
            if not isinstance(criterion, Mapping) or criterion.get("status") == "met":
                continue
            explanation = criterion.get("explanation")
            if not isinstance(explanation, str) or not explanation.strip():
                continue
            title = (
                f"Resolve eligibility concern: {explanation}"
                if criterion.get("status") == "not_met"
                else f"Confirm eligibility condition: {explanation}"
            )
            items.append(
                _item(
                    scheme_id,
                    "eligibility",
                    title,
                    can_complete=False,
                    status="needs_review",
                    evidence=(
                        str(criterion["evidence"])
                        if isinstance(criterion.get("evidence"), str)
                        else None
                    ),
                )
            )
            if len(items) >= 8:
                break
    if not items:
        items.append(
            _item(
                scheme_id,
                "eligibility",
                "Verify every eligibility condition with the official authority",
                can_complete=False,
                status="needs_review",
            )
        )

    documents: list[str] = []
    for source in evidence:
        if str(source.get("scheme_id", "")) != scheme_id:
            continue
        raw_documents = source.get("required_documents")
        if isinstance(raw_documents, list):
            for document in raw_documents:
                if isinstance(document, str) and document.strip() and document.casefold() not in {
                    item.casefold() for item in documents
                }:
                    documents.append(document.strip())
                if len(documents) >= 25:
                    break
    for document in documents:
        items.append(_item(scheme_id, "document", f"Prepare: {document}"))

    application_sources = [
        source
        for source in evidence
        if str(source.get("scheme_id", "")) == scheme_id
        and source.get("section") == "application"
    ]
    for source in application_sources:
        text = source.get("supporting_text")
        if not isinstance(text, str):
            continue
        for step in _application_steps(text):
            items.append(
                _item(
                    scheme_id,
                    "application_step",
                    step,
                    evidence=step,
                )
            )

    source_url = next(
        (
            str(source["source_url"])
            for source in evidence
            if str(source.get("scheme_id", "")) == scheme_id
            and isinstance(source.get("source_url"), str)
            and source.get("source_url")
        ),
        None,
    )
    source_status = str(selected.get("source_status", "unverified"))
    if source_status != "verified" or not source_url:
        items.append(
            _item(
                scheme_id,
                "verification",
                "Confirm the current process and deadline with the official department",
                can_complete=False,
                status="needs_review",
            )
        )

    deduplicated: list[ChecklistItem] = []
    seen_ids: set[str] = set()
    for item in items:
        if not item.title or item.item_id in seen_ids:
            continue
        seen_ids.add(item.item_id)
        previous_status = existing_statuses.get(item.item_id)
        if item.can_complete and previous_status in {"pending", "completed"}:
            item = replace(item, status=previous_status)
        deduplicated.append(item)

    completed = sum(item.status == "completed" for item in deduplicated)
    total_completable = sum(item.can_complete for item in deduplicated)
    return ApplicationChecklist(
        scheme_id=scheme_id,
        scheme_name=scheme_name,
        source_url=source_url,
        source_status=source_status,
        items=tuple(deduplicated),
        completed_count=completed,
        total_completable=total_completable,
    )


def update_application_progress(
    checklist: ApplicationChecklist,
    message: str,
) -> tuple[ApplicationChecklist, bool, str | None]:
    complete_match = _COMPLETE_STEP.search(message)
    reopen_match = _REOPEN_STEP.search(message)
    match = complete_match or reopen_match
    if not match:
        return checklist, False, None
    index_text = next((group for group in match.groups() if group), None)
    if index_text is None:
        return checklist, False, "The checklist item number was not understood."
    index = int(index_text) - 1
    if not 0 <= index < len(checklist.items):
        return checklist, False, "That checklist item number does not exist."
    selected = checklist.items[index]
    if not selected.can_complete:
        return checklist, False, "That condition requires official review and cannot be self-completed."
    new_status: ChecklistStatus = "completed" if complete_match else "pending"
    if selected.status == new_status:
        return checklist, False, None
    items = list(checklist.items)
    items[index] = replace(selected, status=new_status)
    completed = sum(item.status == "completed" for item in items)
    return (
        replace(checklist, items=tuple(items), completed_count=completed),
        True,
        None,
    )


def restore_application_checklist(
    value: Mapping[str, object],
) -> ApplicationChecklist:
    scheme_id = value.get("scheme_id")
    scheme_name = value.get("scheme_name")
    raw_items = value.get("items")
    if not isinstance(scheme_id, str) or not scheme_id:
        raise ValueError("saved checklist has no scheme ID")
    if not isinstance(scheme_name, str) or not scheme_name:
        raise ValueError("saved checklist has no scheme name")
    if not isinstance(raw_items, list) or len(raw_items) > 50:
        raise ValueError("saved checklist items are invalid")
    items: list[ChecklistItem] = []
    for raw_item in raw_items:
        if not isinstance(raw_item, Mapping):
            raise ValueError("saved checklist item is invalid")
        item_id = raw_item.get("item_id")
        kind = raw_item.get("kind")
        title = raw_item.get("title")
        status = raw_item.get("status")
        can_complete = raw_item.get("can_complete")
        if (
            not isinstance(item_id, str)
            or kind not in {"eligibility", "document", "application_step", "verification"}
            or not isinstance(title, str)
            or status not in {"pending", "completed", "needs_review"}
            or not isinstance(can_complete, bool)
        ):
            raise ValueError("saved checklist item fields are invalid")
        evidence = raw_item.get("evidence")
        items.append(
            ChecklistItem(
                item_id=item_id,
                kind=kind,  # type: ignore[arg-type]
                title=title,
                status=status,  # type: ignore[arg-type]
                can_complete=can_complete,
                evidence=evidence if isinstance(evidence, str) else None,
            )
        )
    completed = sum(item.status == "completed" for item in items)
    total_completable = sum(item.can_complete for item in items)
    source_url = value.get("source_url")
    return ApplicationChecklist(
        scheme_id=scheme_id,
        scheme_name=scheme_name,
        source_url=source_url if isinstance(source_url, str) else None,
        source_status=str(value.get("source_status", "unverified")),
        items=tuple(items),
        completed_count=completed,
        total_completable=total_completable,
    )


def resume_application_assistance(
    saved_checklist: Mapping[str, object],
    message: str,
) -> ApplicationAssistanceResult:
    checklist = restore_application_checklist(saved_checklist)
    checklist, progress_updated, update_error = update_application_progress(
        checklist,
        message,
    )
    return ApplicationAssistanceResult(
        checklist=checklist,
        progress_updated=progress_updated,
        update_error=update_error,
        action_blocked=bool(_PROHIBITED_ACTION.search(message)),
        safety_boundary=(
            "Guidance only: no submission, OTP, CAPTCHA, payment, or file upload is performed."
        ),
    )


def prepare_application_assistance(
    evidence: Sequence[Mapping[str, object]],
    message: str,
    *,
    existing: Mapping[str, object] | None = None,
    eligibility: Mapping[str, object] | None = None,
) -> ApplicationAssistanceResult:
    checklist = build_application_checklist(
        evidence,
        existing=existing,
        eligibility=eligibility,
    )
    checklist, progress_updated, update_error = update_application_progress(
        checklist,
        message,
    )
    return ApplicationAssistanceResult(
        checklist=checklist,
        progress_updated=progress_updated,
        update_error=update_error,
        action_blocked=bool(_PROHIBITED_ACTION.search(message)),
        safety_boundary=(
            "Guidance only: no submission, OTP, CAPTCHA, payment, or file upload is performed."
        ),
    )
