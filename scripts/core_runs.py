from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import threading
import time
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from core_config import (
    find_profile,
    get_data_dir,
    load_config,
    remove_program_appended_template_suffix,
)
from core_documents import (
    CHUNK_PRESETS,
    DEFAULT_CHUNK_PRESET,
    DocumentError,
    build_chunk_manifest,
    document_path,
    export_docx,
    export_txt,
    load_document,
    save_document,
    set_latest_run,
)
from core_llm import StreamRequestError, StreamingLLMClient
from core_warnings import generate_rewrite_warnings


class RunError(RuntimeError):
    pass


ENGLISH_OUTPUT_REMINDER = (
    "The source text below is in English. Rewrite it in English and return only "
    "the rewritten English text."
)


def _format_prev_context(prev_context: str, *, language: str = "default") -> str:
    cleaned = str(prev_context or "").strip()
    if not cleaned:
        return ""
    if language == "en":
        return (
            "Read-only preceding context from the same paragraph (for terminology and continuity only; "
            f"do NOT repeat or rewrite this context):\n{cleaned}\n\n"
            "Rewrite ONLY the target segment below:"
        )
    return (
        "以下为同段前文（仅供衔接与术语一致参考，请勿重复输出或改写前文）：\n"
        f"{cleaned}\n\n"
        "请仅改写并输出下面的目标正文："
    )


def build_rewrite_prompt(
    template: Any,
    text: str,
    *,
    language: str = "default",
    prev_context: str = "",
) -> str:
    prompt = str(template or "")
    parts = [prompt] if prompt else []
    if language == "en":
        parts.append(ENGLISH_OUTPUT_REMINDER)
    context_block = _format_prev_context(prev_context, language=language)
    if context_block:
        parts.append(context_block)
    parts.append(text)
    return "\n\n".join(parts)


def _tail_context(text: str, max_chars: int = 120) -> str:
    cleaned = str(text or "").strip()
    if not cleaned or len(cleaned) <= max_chars:
        return cleaned
    window = cleaned[-max_chars:]
    boundary = re.search(r"[。！？；.!?]\s*", window)
    if boundary and boundary.end() < len(window) - 12:
        return window[boundary.end() :].strip()
    return window.strip()


class ExportConfirmationRequired(RunError):
    def __init__(self, summary: dict[str, Any]) -> None:
        super().__init__("导出前需要确认提醒。")
        self.summary = summary


# Kept as an import-compatible alias for integrations using the previous name.
WarningAcknowledgementRequired = ExportConfirmationRequired


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _upgrade_snapshot_rounds(snapshot: dict[str, Any]) -> bool:
    rounds = snapshot.get("rounds")
    changed = False
    if not isinstance(rounds, list) or not rounds:
        legacy_steps = snapshot.get("promptPlan", {}).get("steps", [])
        if isinstance(legacy_steps, list) and legacy_steps:
            snapshot["rounds"] = [
                {
                    "roundNumber": index + 1,
                    "templateId": str(step.get("templateId") or ""),
                    "name": str(step.get("name") or f"第 {index + 1} 轮"),
                    **({"content": step["content"]} if "content" in step else {}),
                }
                for index, step in enumerate(legacy_steps[:3])
                if isinstance(step, dict)
            ]
            changed = True
    if "promptPlan" in snapshot:
        snapshot.pop("promptPlan", None)
        changed = True
    if "repeatCount" in snapshot:
        snapshot.pop("repeatCount", None)
        changed = True
    for round_snapshot in snapshot.get("rounds", []):
        if not isinstance(round_snapshot, dict) or "content" not in round_snapshot:
            continue
        content = str(round_snapshot.get("content") or "")
        cleaned = remove_program_appended_template_suffix(content)
        if cleaned != content:
            round_snapshot["content"] = cleaned
            changed = True
    return changed


def runs_dir() -> Path:
    return get_data_dir() / "runs"


def run_path(run_id: str) -> Path:
    if not re.fullmatch(r"run-[0-9a-f]{32}", str(run_id)):
        raise RunError("改写任务标识无效。")
    return runs_dir() / f"{run_id}.json"


class RunManager:
    def __init__(self, llm_client: StreamingLLMClient | None = None) -> None:
        self.llm = llm_client or StreamingLLMClient()
        self._lock = threading.RLock()
        self._save_lock = threading.Lock()
        self._runs: dict[str, dict[str, Any]] = {}
        self._conditions: dict[str, threading.Condition] = {}
        self._runtimes: dict[str, tuple[asyncio.AbstractEventLoop, set[asyncio.Task[Any]]]] = {}
        self._doc_cache: dict[str, tuple[int, dict[str, Any]]] = {}

    def _condition(self, run_id: str) -> threading.Condition:
        with self._lock:
            return self._conditions.setdefault(run_id, threading.Condition(self._lock))

    def _load_document_cached(self, document_id: str) -> dict[str, Any]:
        try:
            mtime_ns = document_path(document_id).stat().st_mtime_ns
        except (OSError, DocumentError):
            return load_document(document_id)
        cached = self._doc_cache.get(document_id)
        if cached and cached[0] == mtime_ns:
            return cached[1]
        document = load_document(document_id)
        try:
            latest_mtime = document_path(document_id).stat().st_mtime_ns
        except (OSError, DocumentError):
            latest_mtime = mtime_ns
        self._doc_cache[document_id] = (latest_mtime, document)
        if len(self._doc_cache) > 32:
            self._doc_cache.pop(next(iter(self._doc_cache)), None)
        return document

    def _prepare_persisted_snapshot(self, run: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        run["updatedAt"] = _now()
        persisted = deepcopy(run)
        persisted["events"] = [
            event for event in persisted.get("events", []) if event.get("type") != "chunk-stream"
        ][-100:]
        return str(run["id"]), persisted

    def _write_persisted_snapshot(self, run_id: str, persisted: dict[str, Any]) -> None:
        with self._save_lock:
            _atomic_json(run_path(run_id), persisted)

    def _save(self, run: dict[str, Any]) -> None:
        with self._lock:
            run_id, persisted = self._prepare_persisted_snapshot(run)
        self._write_persisted_snapshot(run_id, persisted)

    def _load(self, run_id: str) -> dict[str, Any]:
        to_persist: tuple[str, dict[str, Any]] | None = None
        with self._lock:
            if run_id in self._runs:
                return self._runs[run_id]
            path = run_path(run_id)
            if not path.exists():
                raise RunError("改写任务不存在。")
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RunError("改写任务记录已损坏。") from exc
            if not isinstance(value, dict):
                raise RunError("改写任务记录无效。")
            snapshot_changed = _upgrade_snapshot_rounds(value.setdefault("snapshot", {}))
            value.setdefault(
                "usage",
                {"promptTokens": 0, "completionTokens": 0, "totalTokens": 0, "requestsWithUsage": 0},
            )
            if value.get("status") in {"running", "queued", "cancelling"}:
                value["status"] = "paused"
                value["message"] = "应用上次退出时任务尚未完成，可以继续改写。"
                value.setdefault("execution", {})["activeRequests"] = 0
                for chunk in value.get("chunks", []):
                    if chunk.get("status") == "running":
                        chunk["status"] = "paused"
                        chunk["error"] = "上次运行已中断"
                to_persist = self._prepare_persisted_snapshot(value)
            elif snapshot_changed:
                to_persist = self._prepare_persisted_snapshot(value)
            self._runs[run_id] = value
        if to_persist is not None:
            self._write_persisted_snapshot(*to_persist)
        return value

    def _emit(self, run: dict[str, Any], event_type: str, data: dict[str, Any], *, persist: bool = False) -> None:
        to_persist: tuple[str, dict[str, Any]] | None = None
        with self._lock:
            run["eventSequence"] = int(run.get("eventSequence", 0)) + 1
            event = {
                "id": run["eventSequence"],
                "type": event_type,
                "at": _now(),
                **data,
            }
            events = run.setdefault("events", [])
            events.append(event)
            del events[:-300]
            run["updatedAt"] = event["at"]
            if persist:
                to_persist = self._prepare_persisted_snapshot(run)
            self._condition(str(run["id"])).notify_all()
        if to_persist is not None:
            self._write_persisted_snapshot(*to_persist)

    def _register_run(
        self,
        document_id: str,
        snapshot: dict[str, Any],
        chunk_manifest: list[dict[str, Any]],
        *,
        message: str,
        initial_chunks: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        run_id = f"run-{uuid.uuid4().hex}"
        snapshot_value = deepcopy(snapshot)
        snapshot_value["chunkManifest"] = deepcopy(chunk_manifest)
        concurrency = max(1, min(16, int(snapshot_value.get("concurrency", 1))))
        snapshot_value["concurrency"] = concurrency
        created_at = _now()
        chunks = (
            deepcopy(initial_chunks)
            if initial_chunks is not None
            else [
                {
                    **item,
                    "status": "pending",
                    "stepIndex": 0,
                    "stepOutputs": [],
                    "streamText": "",
                    "revision": 0,
                    "finalText": "",
                    "warnings": [],
                    "error": "",
                }
                for item in chunk_manifest
            ]
        )
        run = {
            "id": run_id,
            "documentId": document_id,
            "status": "queued",
            "message": message,
            "cancelRequested": False,
            "snapshot": snapshot_value,
            "chunks": chunks,
            "reviewDecisions": {},
            "paragraphWarnings": {},
            "warningCheckErrors": {},
            "execution": {
                "configuredConcurrency": concurrency,
                "activeRequests": 0,
                "peakActiveRequests": 0,
                "requestsStarted": 0,
            },
            "usage": {
                "promptTokens": 0,
                "completionTokens": 0,
                "totalTokens": 0,
                "requestsWithUsage": 0,
            },
            "eventSequence": 0,
            "events": [],
            "formatAudit": None,
            "createdAt": created_at,
            "updatedAt": created_at,
            "completedAt": "",
        }
        with self._lock:
            self._runs[run_id] = run
            to_persist = self._prepare_persisted_snapshot(run)
        self._write_persisted_snapshot(*to_persist)
        set_latest_run(document_id, run_id)
        self._start_worker(run_id)
        return self.public_run(run_id)

    def _resolve_rounds(
        self, config: dict[str, Any], round_template_ids: list[str] | None
    ) -> list[dict[str, Any]]:
        preferences = config.get("preferences", {})
        templates_by_id = {item.get("id"): item for item in config.get("promptTemplates", [])}
        requested_template_ids = (
            round_template_ids
            if round_template_ids is not None
            else preferences.get("roundTemplateIds", [])
        )
        normalized_template_ids = [str(item) for item in requested_template_ids if str(item)][:3]
        if not 1 <= len(normalized_template_ids) <= 3:
            raise RunError("改写轮数必须为 1–3 轮。")
        rounds = []
        for round_index, template_id in enumerate(normalized_template_ids):
            template = templates_by_id.get(template_id)
            if not template:
                raise RunError(f"第 {round_index + 1} 轮选择的提示词不存在。")
            rounds.append(
                {
                    "roundNumber": round_index + 1,
                    "templateId": template["id"],
                    "name": template["name"],
                    "content": template["content"],
                }
            )
        return rounds

    def _build_run_snapshot(
        self,
        document: dict[str, Any],
        model_profile_id: str,
        round_template_ids: list[str] | None,
        *,
        concurrency: int | None,
        protected_terms: list[str] | None,
        chunk_preset: str | None,
        include_prev_context: bool | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        config = load_config()
        profile = find_profile(model_profile_id, config)
        if not profile:
            raise RunError("所选模型连接不存在。")
        preferences = config.get("preferences", {})
        rounds = self._resolve_rounds(config, round_template_ids)
        normalized_preset = str(chunk_preset or preferences.get("chunkPreset") or DEFAULT_CHUNK_PRESET)
        if normalized_preset not in CHUNK_PRESETS:
            normalized_preset = DEFAULT_CHUNK_PRESET
        chunk_manifest = build_chunk_manifest(document, preset=normalized_preset)
        if not chunk_manifest:
            raise RunError("当前范围内没有可改写的正文。")
        profile_snapshot = {key: value for key, value in profile.items() if key not in {"apiKey", "knownModels"}}
        terms = protected_terms if protected_terms is not None else config.get("preferences", {}).get("protectedTerms", [])
        requested_concurrency = concurrency if concurrency is not None else preferences.get("rewriteConcurrency", 1)
        try:
            normalized_concurrency = max(1, min(16, int(requested_concurrency)))
        except (TypeError, ValueError):
            normalized_concurrency = 1
        use_prev_context = (
            bool(include_prev_context)
            if include_prev_context is not None
            else bool(preferences.get("includePrevContext", False))
        )
        snapshot = {
            "document": {
                "id": document["id"],
                "name": document["name"],
                "kind": document["kind"],
                "sourceHash": document["sourceHash"],
                "selectedParagraphIds": [
                    item["id"] for item in document["paragraphs"] if item.get("selected")
                ],
            },
            "modelProfile": profile_snapshot,
            "credentialProfileId": profile["id"],
            "rounds": rounds,
            "chunking": {
                "preset": normalized_preset,
                "limits": {
                    language: {
                        "keep": values[0],
                        "target": values[1],
                        "hard": values[2],
                        "minTail": values[3],
                    }
                    for language, values in CHUNK_PRESETS[normalized_preset].items()
                },
            },
            "concurrency": normalized_concurrency,
            "includePrevContext": use_prev_context,
            "protectedTerms": list(dict.fromkeys(str(item).strip() for item in terms if str(item).strip()))[:200],
            "iteration": 1,
            "parentRunId": "",
            "rootRunId": "",
        }
        return snapshot, chunk_manifest

    def create_run(
        self,
        document_id: str,
        model_profile_id: str,
        round_template_ids: list[str] | None = None,
        *,
        concurrency: int = 1,
        protected_terms: list[str] | None = None,
        chunk_preset: str | None = None,
        include_prev_context: bool | None = None,
    ) -> dict[str, Any]:
        document = self._load_document_cached(document_id)
        if not document.get("scopeConfirmed"):
            raise RunError("请先确认需要改写的正文范围。")
        snapshot, chunk_manifest = self._build_run_snapshot(
            document,
            model_profile_id,
            round_template_ids,
            concurrency=concurrency,
            protected_terms=protected_terms,
            chunk_preset=chunk_preset,
            include_prev_context=include_prev_context,
        )
        return self._register_run(document_id, snapshot, chunk_manifest, message="任务已创建。")

    def _start_worker(self, run_id: str) -> None:
        thread = threading.Thread(target=self._worker_entry, args=(run_id,), name=f"fyadr-{run_id[-8:]}", daemon=True)
        thread.start()

    def _worker_entry(self, run_id: str) -> None:
        try:
            asyncio.run(self._run_async(run_id))
        except Exception as exc:  # worker boundary; individual request failures are handled below
            with self._lock:
                try:
                    run = self._load(run_id)
                    run["status"] = "paused"
                    run["message"] = f"任务暂停：{exc}"
                    self._emit(run, "run-status", {"status": "paused", "message": run["message"]}, persist=True)
                except RunError:
                    return

    def _resolved_profile(
        self,
        run: dict[str, Any],
        override_profile: dict[str, Any] | None = None,
        override_credential_id: str | None = None,
    ) -> dict[str, Any]:
        snapshot = deepcopy(override_profile or run["snapshot"]["modelProfile"])
        credential_id = str(
            override_credential_id
            or run["snapshot"].get("credentialProfileId")
            or ""
        )
        current = find_profile(credential_id)
        if not current:
            raise RunError("模型连接已被删除，无法继续任务。")
        snapshot["apiKey"] = current.get("apiKey", "")
        return snapshot

    def _supports_usage_callback(self) -> bool:
        try:
            signature = inspect.signature(self.llm.stream_completion)
        except (TypeError, ValueError):
            return False
        params = signature.parameters
        return "on_usage" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    def _record_usage(self, run: dict[str, Any], usage: dict[str, Any]) -> None:
        if not isinstance(usage, dict):
            return
        prompt_tokens = max(0, int(usage.get("promptTokens") or 0))
        completion_tokens = max(0, int(usage.get("completionTokens") or 0))
        total_tokens = max(0, int(usage.get("totalTokens") or (prompt_tokens + completion_tokens)))
        if not (prompt_tokens or completion_tokens or total_tokens):
            return
        with self._lock:
            bucket = run.setdefault(
                "usage",
                {"promptTokens": 0, "completionTokens": 0, "totalTokens": 0, "requestsWithUsage": 0},
            )
            bucket["promptTokens"] = int(bucket.get("promptTokens", 0)) + prompt_tokens
            bucket["completionTokens"] = int(bucket.get("completionTokens", 0)) + completion_tokens
            bucket["totalTokens"] = int(bucket.get("totalTokens", 0)) + total_tokens
            bucket["requestsWithUsage"] = int(bucket.get("requestsWithUsage", 0)) + 1

    def _prev_chunk_context(self, run: dict[str, Any], chunk: dict[str, Any]) -> str:
        if not run.get("snapshot", {}).get("includePrevContext"):
            return ""
        part_index = int(chunk.get("partIndex", 0))
        if part_index <= 0:
            return ""
        paragraph_id = chunk.get("paragraphId")
        with self._lock:
            previous = next(
                (
                    item
                    for item in run.get("chunks", [])
                    if item.get("paragraphId") == paragraph_id
                    and int(item.get("partIndex", -1)) == part_index - 1
                ),
                None,
            )
            if not previous:
                return ""
            source = str(previous.get("originalText") or "")
        return _tail_context(source, max_chars=120)

    async def _run_async(self, run_id: str) -> None:
        run = self._load(run_id)
        profile = self._resolved_profile(run)
        with self._lock:
            if run.get("cancelRequested"):
                run["status"] = "cancelled"
                run["message"] = "任务已停止，尚未开始的内容不会执行。"
                self._emit(run, "run-status", {"status": "cancelled", "message": run["message"]}, persist=True)
                return
            run["status"] = "running"
            run["message"] = "正在改写。"
            self._emit(run, "run-status", {"status": "running", "message": run["message"]}, persist=True)
        loop = asyncio.get_running_loop()
        concurrency = int(run["snapshot"].get("concurrency", 1))
        pending_chunks = [chunk for chunk in run.get("chunks", []) if chunk.get("status") == "pending"]
        worker_count = min(max(1, min(16, concurrency)), len(pending_chunks)) if pending_chunks else 0
        with self._lock:
            execution = run.setdefault("execution", {})
            execution.update(
                {
                    "configuredConcurrency": concurrency,
                    "activeRequests": 0,
                    "peakActiveRequests": 0,
                }
            )
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        for chunk in pending_chunks:
            queue.put_nowait(chunk)
        tasks: set[asyncio.Task[Any]] = set()

        async def worker() -> None:
            while not run.get("cancelRequested"):
                try:
                    chunk = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    if run.get("cancelRequested"):
                        return
                    await self._process_chunk(run, chunk, profile)
                finally:
                    queue.task_done()
                if run.get("cancelRequested"):
                    return

        for worker_index in range(worker_count):
            task = asyncio.create_task(worker(), name=f"{run_id}:worker-{worker_index + 1}")
            tasks.add(task)
        with self._lock:
            self._runtimes[run_id] = (loop, tasks)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        with self._lock:
            self._runtimes.pop(run_id, None)
            statuses = {str(item.get("status")) for item in run.get("chunks", [])}
            if run.get("cancelRequested"):
                run["status"] = "cancelled"
                run["message"] = "任务已停止，已完成内容已保存。"
            elif statuses == {"completed"}:
                run["status"] = "completed"
                run["message"] = "改写完成，可以审阅和导出。"
                run["completedAt"] = _now()
            else:
                run["status"] = "paused"
                run["message"] = "部分内容未完成，请检查后继续。"
            self._emit(
                run,
                "run-status",
                {"status": run["status"], "message": run["message"], "progress": self._progress(run)},
                persist=True,
            )

    @staticmethod
    def _safe_warnings(
        original: str, rewritten: str, protected_terms: list[str]
    ) -> tuple[list[dict[str, Any]], str]:
        try:
            return generate_rewrite_warnings(original, rewritten, protected_terms), ""
        except Exception as exc:
            return [], f"提醒检查暂时不可用：{exc}"

    @staticmethod
    def _joined_chunk_value(
        chunks: list[dict[str, Any]], field: str, *, require_complete: bool
    ) -> str:
        value = ""
        for index, chunk in enumerate(sorted(chunks, key=lambda item: int(item["partIndex"]))):
            if require_complete and chunk.get("status") != "completed":
                return ""
            part = str(chunk.get(field) or "")
            if index:
                value += str(chunk.get("joinerBefore") or "")
            value += part
        return value

    def _refresh_paragraph_warnings(self, run: dict[str, Any], paragraph_id: str) -> None:
        with self._lock:
            chunks = [
                item for item in run.get("chunks", []) if item.get("paragraphId") == paragraph_id
            ]
            if not chunks or any(item.get("status") != "completed" for item in chunks):
                return
            rewritten = self._joined_chunk_value(chunks, "finalText", require_complete=True)
            protected_terms = list(run.get("snapshot", {}).get("protectedTerms", []))
            document_id = str(run.get("documentId") or "")
        document = self._load_document_cached(document_id)
        paragraph = next(
            (item for item in document.get("paragraphs", []) if item.get("id") == paragraph_id),
            None,
        )
        original = (
            str(paragraph.get("text") or "")
            if paragraph
            else self._joined_chunk_value(chunks, "originalText", require_complete=False)
        )
        warnings, warning_error = self._safe_warnings(original, rewritten, protected_terms)
        with self._lock:
            run.setdefault("paragraphWarnings", {})[paragraph_id] = warnings
            errors = run.setdefault("warningCheckErrors", {})
            if warning_error:
                errors[paragraph_id] = warning_error
            else:
                errors.pop(paragraph_id, None)
            self._emit(
                run,
                "paragraph-warnings",
                {
                    "paragraphId": paragraph_id,
                    "warnings": warnings,
                    "warningCheckError": warning_error,
                },
                persist=True,
            )

    async def _process_chunk(
        self, run: dict[str, Any], chunk: dict[str, Any], profile: dict[str, Any]
    ) -> None:
        if run.get("cancelRequested"):
            return
        with self._lock:
            chunk["status"] = "running"
            chunk["error"] = ""
            chunk["streamText"] = ""
            self._emit(
                run,
                "chunk-status",
                {"chunkId": chunk["id"], "status": "running", "stepIndex": chunk["stepIndex"]},
            )
        rounds = chunk.get("overrideRounds") or run["snapshot"]["rounds"]
        chunk_profile = (
            self._resolved_profile(
                run,
                chunk.get("overrideModelProfile"),
                chunk.get("overrideCredentialProfileId"),
            )
            if chunk.get("overrideModelProfile") or chunk.get("overrideCredentialProfileId")
            else profile
        )
        prev_context = self._prev_chunk_context(run, chunk)
        supports_usage = self._supports_usage_callback()
        current_input = chunk["stepOutputs"][-1] if chunk.get("stepOutputs") else chunk["originalText"]
        start_index = int(chunk.get("stepIndex", 0))
        try:
            for step_index in range(start_index, len(rounds)):
                if run.get("cancelRequested"):
                    raise asyncio.CancelledError
                round_snapshot = rounds[step_index]
                prompt = build_rewrite_prompt(
                    round_snapshot["content"],
                    current_input,
                    language=str(chunk.get("language") or "default"),
                    prev_context=prev_context,
                )
                streamed: list[str] = []
                last_emit = 0.0

                async def on_delta(delta: str) -> None:
                    nonlocal last_emit
                    streamed.append(delta)
                    now = time.monotonic()
                    if last_emit == 0.0 or now - last_emit >= 0.1:
                        with self._lock:
                            chunk["streamText"] = "".join(streamed)
                            chunk["revision"] = int(chunk.get("revision", 0)) + 1
                            self._emit(
                                run,
                                "chunk-stream",
                                {
                                    "chunkId": chunk["id"],
                                    "stepIndex": step_index,
                                    "revision": chunk["revision"],
                                    "text": chunk["streamText"],
                                },
                            )
                        last_emit = now

                async def on_usage(usage: dict[str, Any]) -> None:
                    self._record_usage(run, usage)

                with self._lock:
                    execution = run.setdefault("execution", {})
                    execution["activeRequests"] = int(execution.get("activeRequests", 0)) + 1
                    execution["peakActiveRequests"] = max(
                        int(execution.get("peakActiveRequests", 0)),
                        int(execution["activeRequests"]),
                    )
                    execution["requestsStarted"] = int(execution.get("requestsStarted", 0)) + 1
                try:
                    if supports_usage:
                        result = await self.llm.stream_completion(
                            chunk_profile, prompt, on_delta, on_usage=on_usage
                        )
                    else:
                        result = await self.llm.stream_completion(chunk_profile, prompt, on_delta)
                finally:
                    with self._lock:
                        execution = run.setdefault("execution", {})
                        execution["activeRequests"] = max(
                            0, int(execution.get("activeRequests", 0)) - 1
                        )
                if not result.strip():
                    raise StreamRequestError("模型返回了空内容。", category="empty")
                with self._lock:
                    chunk["streamText"] = result
                    chunk["revision"] = int(chunk.get("revision", 0)) + 1
                    self._emit(
                        run,
                        "chunk-stream",
                        {
                            "chunkId": chunk["id"],
                            "stepIndex": step_index,
                            "revision": chunk["revision"],
                            "text": result,
                        },
                    )
                    outputs = list(chunk.get("stepOutputs", []))
                    if len(outputs) > step_index:
                        outputs[step_index] = result
                        del outputs[step_index + 1 :]
                    else:
                        outputs.append(result)
                    chunk["stepOutputs"] = outputs
                    chunk["stepIndex"] = step_index + 1
                    current_input = result
                    round_snapshot_to_save = self._prepare_persisted_snapshot(run)
                self._write_persisted_snapshot(*round_snapshot_to_save)
            with self._lock:
                chunk["finalText"] = current_input
                chunk["warnings"] = []
                chunk["status"] = "completed"
                chunk["error"] = ""
            self._emit(
                run,
                "chunk-complete",
                {
                    "chunkId": chunk["id"],
                    "status": "completed",
                    "warnings": [],
                    "progress": self._progress(run),
                },
                persist=True,
            )
            try:
                self._refresh_paragraph_warnings(run, str(chunk["paragraphId"]))
            except Exception:
                # The completed model result is already durable. Reminder generation
                # is deliberately best-effort and must never roll it back or pause it.
                pass
        except asyncio.CancelledError:
            cancel_snapshot: tuple[str, dict[str, Any]] | None = None
            with self._lock:
                if chunk.get("status") == "running":
                    chunk["status"] = "cancelled"
                    chunk["error"] = "任务已停止"
                    cancel_snapshot = self._prepare_persisted_snapshot(run)
            if cancel_snapshot is not None:
                self._write_persisted_snapshot(*cancel_snapshot)
            return
        except (StreamRequestError, RunError) as exc:
            with self._lock:
                chunk["status"] = "paused"
                chunk["error"] = str(exc)
                self._emit(
                    run,
                    "chunk-paused",
                    {
                        "chunkId": chunk["id"],
                        "status": "paused",
                        "message": str(exc),
                        "hasPartialPreview": bool(chunk.get("streamText")),
                    },
                    persist=True,
                )
        except Exception as exc:
            with self._lock:
                chunk["status"] = "paused"
                chunk["error"] = f"处理失败：{exc}"
                self._emit(
                    run,
                    "chunk-paused",
                    {"chunkId": chunk["id"], "status": "paused", "message": chunk["error"]},
                    persist=True,
                )

    @staticmethod
    def _progress(run: dict[str, Any]) -> dict[str, int]:
        chunks = list(run.get("chunks", []))
        by_paragraph: dict[str, list[dict[str, Any]]] = {}
        for chunk in chunks:
            by_paragraph.setdefault(str(chunk.get("paragraphId") or ""), []).append(chunk)
        paragraph_total = len(by_paragraph)
        paragraph_completed = sum(
            1 for paragraph_chunks in by_paragraph.values()
            if paragraph_chunks and all(chunk.get("status") == "completed" for chunk in paragraph_chunks)
        )
        chunk_total = len(chunks)
        chunk_completed = sum(1 for chunk in chunks if chunk.get("status") == "completed")
        return {
            "completed": paragraph_completed,
            "total": paragraph_total,
            "percent": round(chunk_completed * 100 / chunk_total) if chunk_total else 0,
            "completedChunks": chunk_completed,
            "totalChunks": chunk_total,
        }

    def cancel(self, run_id: str) -> dict[str, Any]:
        run = self._load(run_id)
        with self._lock:
            if run.get("status") not in {"running", "queued", "cancelling"}:
                return self.public_run(run_id)
            run["cancelRequested"] = True
            run["status"] = "cancelling"
            run["message"] = "正在停止当前连接…"
            runtime = self._runtimes.get(run_id)
            self._emit(run, "run-status", {"status": "cancelling", "message": run["message"]}, persist=True)
        if runtime:
            loop, tasks = runtime
            for task in list(tasks):
                loop.call_soon_threadsafe(task.cancel)
        return self.public_run(run_id)

    def resume(self, run_id: str) -> dict[str, Any]:
        run = self._load(run_id)
        with self._lock:
            if run.get("status") in {"running", "queued", "cancelling"}:
                return self.public_run(run_id)
            unfinished = False
            for chunk in run.get("chunks", []):
                if chunk.get("status") != "completed":
                    chunk["status"] = "pending"
                    chunk["error"] = ""
                    chunk["streamText"] = ""
                    unfinished = True
            if not unfinished:
                raise RunError("任务已经完成，无需继续。")
            run["status"] = "queued"
            run["cancelRequested"] = False
            run["message"] = "准备继续未完成的内容。"
            self._save(run)
        self._start_worker(run_id)
        return self.public_run(run_id)

    def continue_run(
        self,
        run_id: str,
        *,
        model_profile_id: str | None = None,
        round_template_ids: list[str] | None = None,
        concurrency: int | None = None,
        protected_terms: list[str] | None = None,
        chunk_preset: str | None = None,
        include_prev_context: bool | None = None,
        target_paragraph_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        previous = self._load(run_id)
        if previous.get("status") != "completed":
            raise RunError("当前任务完成后才能继续改写。")
        document = load_document(str(previous.get("documentId") or ""))
        previous_snapshot = deepcopy(previous.get("snapshot", {}))
        if document.get("sourceHash") != previous_snapshot.get("document", {}).get("sourceHash"):
            raise RunError("源文件已在任务创建后变化，无法继续改写。")
        selected_ids = [
            str(item)
            for item in previous_snapshot.get("document", {}).get("selectedParagraphIds", [])
        ]
        selected_set = set(selected_ids)
        document_ids = {str(item.get("id") or "") for item in document.get("paragraphs", [])}
        if any(paragraph_id not in document_ids for paragraph_id in selected_ids):
            raise RunError("任务中的正文位置已无法定位，请重新创建改写任务。")

        target_set: set[str] | None = None
        if target_paragraph_ids is not None:
            normalized_targets = [str(item).strip() for item in target_paragraph_ids if str(item).strip()]
            if not normalized_targets:
                raise RunError("请至少选择一个需要继续改写的段落。")
            target_set = set(normalized_targets)
            if not target_set.issubset(selected_set):
                raise RunError("所选段落不在本次正文范围内。")

        current_texts: dict[str, str] = {}
        for result in self._paragraph_results(previous, document):
            decision = str(result.get("decision", {}).get("decision") or "rewrite")
            if decision == "original":
                value = str(result.get("originalText") or "")
            elif decision == "manual":
                value = str(result.get("decision", {}).get("text") or "")
            elif result.get("complete"):
                value = str(result.get("rewrittenText") or "")
            else:
                raise RunError("仍有段落未完成，请先继续处理或保留原文。")
            if not value.strip():
                raise RunError("存在空白段落，无法继续改写。")
            current_texts[str(result["paragraphId"])] = value
        if set(current_texts) != selected_set:
            raise RunError("本轮结果与正文范围不一致，无法继续改写。")

        next_document = deepcopy(document)
        for paragraph in next_document.get("paragraphs", []):
            paragraph_id = str(paragraph.get("id") or "")
            paragraph["selected"] = paragraph_id in selected_set
            if paragraph_id in current_texts:
                paragraph["text"] = current_texts[paragraph_id]
        inherited_profile_id = str(
            previous_snapshot.get("credentialProfileId")
            or previous_snapshot.get("modelProfile", {}).get("id")
            or ""
        )
        inherited_round_template_ids = [
            str(item.get("templateId") or "")
            for item in previous_snapshot.get("rounds", [])
            if isinstance(item, dict) and str(item.get("templateId") or "")
        ]
        resolved_preset = (
            str(previous_snapshot.get("chunking", {}).get("preset") or DEFAULT_CHUNK_PRESET)
            if chunk_preset is None
            else chunk_preset
        )
        resolved_prev_context = (
            bool(previous_snapshot.get("includePrevContext", False))
            if include_prev_context is None
            else bool(include_prev_context)
        )
        snapshot, full_manifest = self._build_run_snapshot(
            next_document,
            model_profile_id or inherited_profile_id,
            inherited_round_template_ids if round_template_ids is None else round_template_ids,
            concurrency=previous_snapshot.get("concurrency", 1) if concurrency is None else concurrency,
            protected_terms=(
                list(previous_snapshot.get("protectedTerms", []))
                if protected_terms is None
                else protected_terms
            ),
            chunk_preset=resolved_preset,
            include_prev_context=resolved_prev_context,
        )
        snapshot["iteration"] = max(1, int(previous_snapshot.get("iteration") or 1)) + 1
        snapshot["parentRunId"] = str(previous.get("id") or "")
        snapshot["rootRunId"] = str(
            previous_snapshot.get("rootRunId") or previous.get("id") or ""
        )
        if target_set is not None and target_set != selected_set:
            snapshot["partialTargetParagraphIds"] = [pid for pid in selected_ids if pid in target_set]
            final_manifest: list[dict[str, Any]] = []
            initial_chunks: list[dict[str, Any]] = []
            chunks_by_para: dict[str, list[dict[str, Any]]] = {}
            for item in full_manifest:
                chunks_by_para.setdefault(str(item["paragraphId"]), []).append(item)
            for paragraph in document.get("paragraphs", []):
                pid = str(paragraph.get("id") or "")
                if pid not in selected_set:
                    continue
                if pid in target_set:
                    for item in chunks_by_para.get(pid, []):
                        final_manifest.append(item)
                        initial_chunks.append(
                            {
                                **item,
                                "status": "pending",
                                "stepIndex": 0,
                                "stepOutputs": [],
                                "streamText": "",
                                "revision": 0,
                                "finalText": "",
                                "warnings": [],
                                "error": "",
                            }
                        )
                else:
                    carried = current_texts[pid]
                    carried_chunk = {
                        "id": f"{pid}:c-000",
                        "paragraphId": pid,
                        "paragraphOrder": paragraph["order"],
                        "partIndex": 0,
                        "partCount": 1,
                        "originalText": carried,
                        "joinerBefore": "",
                        "boundaryBefore": "start",
                        "language": "default",
                        "chunkPreset": snapshot["chunking"]["preset"],
                    }
                    final_manifest.append(carried_chunk)
                    initial_chunks.append(
                        {
                            **carried_chunk,
                            "status": "completed",
                            "stepIndex": len(snapshot["rounds"]),
                            "stepOutputs": [carried],
                            "streamText": "",
                            "revision": 0,
                            "finalText": carried,
                            "warnings": [],
                            "error": "",
                        }
                    )
            return self._register_run(
                str(document["id"]),
                snapshot,
                final_manifest,
                message=f"局部继续改写已创建（仅改写 {len(target_set)} 段）。",
                initial_chunks=initial_chunks,
            )
        return self._register_run(
            str(document["id"]),
            snapshot,
            full_manifest,
            message="继续改写已创建。",
        )

    def retry_paragraph(
        self,
        run_id: str,
        paragraph_id: str,
        *,
        model_profile_id: str | None = None,
        round_template_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        run = self._load(run_id)
        override_profile: dict[str, Any] | None = None
        override_credential_id: str | None = None
        override_rounds: list[dict[str, Any]] | None = None
        if model_profile_id or round_template_ids is not None:
            config = load_config()
            if model_profile_id:
                found = find_profile(model_profile_id, config)
                if not found:
                    raise RunError("所选模型连接不存在。")
                override_profile = {
                    key: value for key, value in found.items() if key not in {"apiKey", "knownModels"}
                }
                override_credential_id = str(found["id"])
            if round_template_ids is not None:
                override_rounds = self._resolve_rounds(config, round_template_ids)
        with self._lock:
            if run.get("status") in {"running", "queued", "cancelling"}:
                raise RunError("请先停止当前任务，再重新改写该段。")
            targets = [chunk for chunk in run.get("chunks", []) if chunk.get("paragraphId") == paragraph_id]
            if not targets:
                raise RunError("未找到对应段落。")
            for chunk in targets:
                chunk.update(
                    {
                        "status": "pending",
                        "stepIndex": 0,
                        "stepOutputs": [],
                        "streamText": "",
                        "finalText": "",
                        "warnings": [],
                        "error": "",
                    }
                )
                if override_profile is not None:
                    chunk["overrideModelProfile"] = deepcopy(override_profile)
                    chunk["overrideCredentialProfileId"] = override_credential_id
                else:
                    chunk.pop("overrideModelProfile", None)
                    chunk.pop("overrideCredentialProfileId", None)
                if override_rounds is not None:
                    chunk["overrideRounds"] = deepcopy(override_rounds)
                else:
                    chunk.pop("overrideRounds", None)
            run.get("reviewDecisions", {}).pop(paragraph_id, None)
            run.get("paragraphWarnings", {}).pop(paragraph_id, None)
            run.get("warningCheckErrors", {}).pop(paragraph_id, None)
            run["status"] = "queued"
            run["cancelRequested"] = False
            run["message"] = "准备重新改写所选段落。"
            to_persist = self._prepare_persisted_snapshot(run)
        self._write_persisted_snapshot(*to_persist)
        self._start_worker(run_id)
        return self.public_run(run_id)

    def save_review(self, run_id: str, paragraph_id: str, decision: str, text: str = "") -> dict[str, Any]:
        run = self._load(run_id)
        if decision not in {"rewrite", "original", "manual"}:
            raise RunError("审阅决定无效。")
        document = load_document(str(run["documentId"]))
        paragraph = next((item for item in document["paragraphs"] if item["id"] == paragraph_id), None)
        selected_ids = set(run.get("snapshot", {}).get("document", {}).get("selectedParagraphIds", []))
        if not paragraph or paragraph_id not in selected_ids:
            raise RunError("未找到对应正文段落。")
        if decision == "manual" and not text.strip():
            raise RunError("手动编辑内容不能为空。")
        with self._lock:
            run.setdefault("reviewDecisions", {})[paragraph_id] = {
                "decision": decision,
                "text": text if decision == "manual" else "",
                "updatedAt": _now(),
            }
            self._save(run)
        return self.public_run(run_id)

    def _paragraph_results(self, run: dict[str, Any], document: dict[str, Any]) -> list[dict[str, Any]]:
        by_paragraph: dict[str, list[dict[str, Any]]] = {}
        for chunk in run.get("chunks", []):
            by_paragraph.setdefault(str(chunk["paragraphId"]), []).append(chunk)
        results: list[dict[str, Any]] = []
        decisions = run.get("reviewDecisions", {})
        selected_ids = set(run.get("snapshot", {}).get("document", {}).get("selectedParagraphIds", []))
        for paragraph in document.get("paragraphs", []):
            if paragraph.get("id") not in selected_ids:
                continue
            chunks = sorted(by_paragraph.get(paragraph["id"], []), key=lambda item: int(item["partIndex"]))
            complete = bool(chunks) and all(item.get("status") == "completed" for item in chunks)
            rewritten = self._joined_chunk_value(chunks, "finalText", require_complete=True) if complete else ""
            partial = ""
            for chunk_index, item in enumerate(chunks):
                value = (
                    str(item.get("finalText") or "")
                    if item.get("status") == "completed"
                    else str(item.get("streamText") or "")
                )
                if not value:
                    break
                if chunk_index:
                    partial += str(item.get("joinerBefore") or "")
                partial += value
            decision = decisions.get(paragraph["id"], {"decision": "rewrite", "text": ""})
            decision_name = str(decision.get("decision") or "rewrite")
            warning_error = ""
            if decision_name == "original":
                warning_items = []
            elif decision_name == "manual" and str(decision.get("text") or "").strip():
                warning_items, warning_error = self._safe_warnings(
                    str(paragraph.get("text") or ""),
                    str(decision.get("text") or ""),
                    run["snapshot"].get("protectedTerms", []),
                )
            elif complete:
                stored = run.get("paragraphWarnings", {})
                if paragraph["id"] in stored:
                    warning_items = deepcopy(stored.get(paragraph["id"], []))
                    warning_error = str(run.get("warningCheckErrors", {}).get(paragraph["id"], ""))
                else:
                    warning_items, warning_error = self._safe_warnings(
                        str(paragraph.get("text") or ""),
                        rewritten,
                        run["snapshot"].get("protectedTerms", []),
                    )
            else:
                warning_items = []
            result = {
                "paragraphId": paragraph["id"],
                "order": paragraph["order"],
                "originalText": paragraph["text"],
                "rewrittenText": rewritten,
                "partialText": partial,
                "complete": complete,
                "status": "completed" if complete else next((x.get("status") for x in chunks if x.get("status") != "completed"), "pending"),
                "error": next((str(x.get("error")) for x in chunks if x.get("error")), ""),
                "warnings": warning_items,
                "warningCheckError": warning_error,
                "decision": decision,
                "chunkIds": [item["id"] for item in chunks],
            }
            results.append(result)
        return results

    def public_run(self, run_id: str) -> dict[str, Any]:
        run = self._load(run_id)
        document = self._load_document_cached(str(run["documentId"]))
        with self._lock:
            snapshot = deepcopy(run["snapshot"])
            snapshot.pop("chunkManifest", None)
            for round_snapshot in snapshot.get("rounds", []):
                round_snapshot.pop("content", None)
            paragraphs = self._paragraph_results(run, document)
            complete_paragraph_ids = {
                item["paragraphId"] for item in paragraphs if item.get("complete")
            }
            chunks = []
            for item in run.get("chunks", []):
                chunks.append(
                    {
                        "id": item["id"],
                        "paragraphId": item["paragraphId"],
                        "partIndex": item["partIndex"],
                        "partCount": item["partCount"],
                        "status": item["status"],
                        "stepIndex": item["stepIndex"],
                        "originalText": item.get("originalText", ""),
                        "finalText": item.get("finalText", ""),
                        "joinerBefore": item.get("joinerBefore", ""),
                        "boundaryBefore": item.get("boundaryBefore", "direct"),
                        "streamText": "" if item["paragraphId"] in complete_paragraph_ids else item.get("streamText", ""),
                        "revision": item.get("revision", 0),
                        "error": item.get("error", ""),
                    }
                )
            usage = run.get("usage") or {}
            return {
                "id": run["id"],
                "documentId": run["documentId"],
                "status": run["status"],
                "message": run.get("message", ""),
                "progress": self._progress(run),
                "execution": {
                    "configuredConcurrency": int(
                        run.get("execution", {}).get(
                            "configuredConcurrency", run["snapshot"].get("concurrency", 1)
                        )
                    ),
                    "activeRequests": int(run.get("execution", {}).get("activeRequests", 0)),
                    "peakActiveRequests": int(run.get("execution", {}).get("peakActiveRequests", 0)),
                    "requestsStarted": int(run.get("execution", {}).get("requestsStarted", 0)),
                },
                "usage": {
                    "promptTokens": int(usage.get("promptTokens", 0)),
                    "completionTokens": int(usage.get("completionTokens", 0)),
                    "totalTokens": int(usage.get("totalTokens", 0)),
                    "requestsWithUsage": int(usage.get("requestsWithUsage", 0)),
                },
                "snapshot": snapshot,
                "chunks": chunks,
                "paragraphs": paragraphs,
                "formatAudit": run.get("formatAudit"),
                "createdAt": run["createdAt"],
                "updatedAt": run["updatedAt"],
                "completedAt": run.get("completedAt", ""),
            }

    def events(self, run_id: str, after: int = 0, heartbeat_seconds: float = 15) -> Iterator[dict[str, Any] | None]:
        run = self._load(run_id)
        condition = self._condition(run_id)
        cursor = max(0, int(after))
        while True:
            with condition:
                pending = [event for event in run.get("events", []) if int(event.get("id", 0)) > cursor]
                if not pending:
                    condition.wait(timeout=heartbeat_seconds)
                    pending = [event for event in run.get("events", []) if int(event.get("id", 0)) > cursor]
                copied = [deepcopy(event) for event in pending]
            if not copied:
                yield None
                continue
            for event in copied:
                cursor = int(event["id"])
                yield event

    def _effective_replacements(
        self,
        run: dict[str, Any],
        document: dict[str, Any],
        *,
        use_original_for_incomplete: bool,
    ) -> tuple[dict[str, str], list[dict[str, Any]], list[str]]:
        results = self._paragraph_results(run, document)
        replacements: dict[str, str] = {}
        warnings: list[dict[str, Any]] = []
        incomplete: list[str] = []
        for paragraph_number, result in enumerate(results, start=1):
            decision = result["decision"].get("decision", "rewrite")
            if decision == "original":
                final = result["originalText"]
            elif decision == "manual":
                final = str(result["decision"].get("text") or "")
                if not final.strip():
                    raise RunError("手动编辑内容不能为空。")
            elif result["complete"]:
                final = result["rewrittenText"]
            else:
                final = result["originalText"]
                incomplete.append(result["paragraphId"])
            replacements[result["paragraphId"]] = final
            if final != result["originalText"]:
                warning_items, _warning_error = self._safe_warnings(
                    result["originalText"], final, run["snapshot"].get("protectedTerms", [])
                )
                for warning in warning_items:
                    warnings.append(
                        {
                            "paragraphId": result["paragraphId"],
                            "paragraphNumber": paragraph_number,
                            "paragraphPreview": str(result["originalText"]).replace("\n", " ")[:120],
                            **warning,
                        }
                    )
        if incomplete and not use_original_for_incomplete:
            # The caller still receives one unified confirmation response. Original
            # text is only used in the generated file after explicit confirmation.
            pass
        return replacements, warnings, incomplete

    def export(
        self,
        run_id: str,
        *,
        output_format: str,
        acknowledge_warnings: bool = False,
        force_format_risk: bool = False,
        use_original_for_incomplete: bool = False,
    ) -> tuple[Path, dict[str, Any]]:
        run = self._load(run_id)
        document = load_document(str(run["documentId"]))
        snapshot_document = run.get("snapshot", {}).get("document", {})
        if document.get("sourceHash") != snapshot_document.get("sourceHash"):
            raise RunError("源文件已在任务创建后变化，请重新创建改写任务。")
        snapshot_paragraph_ids = [str(item) for item in snapshot_document.get("selectedParagraphIds", [])]
        current_ids = {str(item.get("id") or "") for item in document.get("paragraphs", [])}
        if any(paragraph_id not in current_ids for paragraph_id in snapshot_paragraph_ids):
            raise RunError("任务中的正文位置已无法定位，请重新创建改写任务。")
        normalized_format = output_format.lower()
        if normalized_format not in {"docx", "txt"}:
            raise RunError("导出格式无效。")
        if normalized_format == "docx" and document.get("kind") != "docx":
            raise RunError("TXT 文档不包含 Word 排版，不能导出为 DOCX。")
        replacements, warnings, incomplete = self._effective_replacements(
            run,
            document,
            use_original_for_incomplete=use_original_for_incomplete,
        )
        if normalized_format == "docx":
            output, audit = export_docx(document, replacements, run_id, set(snapshot_paragraph_ids))
        else:
            output, audit = export_txt(document, replacements, run_id, set(snapshot_paragraph_ids))
        audit["forceExported"] = bool(audit.get("status") == "warning" and force_format_risk)
        with self._lock:
            run["formatAudit"] = audit
            self._save(run)
        categories: dict[str, int] = {}
        for warning in warnings:
            categories[warning["label"]] = categories.get(warning["label"], 0) + 1
        needs_warning_confirmation = bool(warnings and not acknowledge_warnings)
        needs_format_confirmation = bool(
            normalized_format == "docx"
            and audit.get("status") == "warning"
            and not force_format_risk
        )
        needs_incomplete_confirmation = bool(incomplete and not use_original_for_incomplete)
        if needs_warning_confirmation or needs_format_confirmation or needs_incomplete_confirmation:
            messages = []
            if needs_warning_confirmation:
                messages.append("部分受保护信息发生变化")
            if needs_format_confirmation:
                messages.append("Word 格式检查发现风险")
            if needs_incomplete_confirmation:
                messages.append("存在未完成段落")
            raise ExportConfirmationRequired(
                {
                    "count": len(warnings),
                    "categories": categories,
                    "warnings": warnings[:100],
                    "formatAudit": audit,
                    "incompleteParagraphIds": incomplete,
                    "requires": {
                        "acknowledgeWarnings": needs_warning_confirmation,
                        "forceFormatRisk": needs_format_confirmation,
                        "useOriginalForIncomplete": needs_incomplete_confirmation,
                    },
                    "message": "、".join(messages) + "。确认后会按当前审阅选择生成文件。",
                }
            )
        document["lastExportAt"] = _now()
        document["lastExportPath"] = str(output)
        save_document(document)
        return output, audit


RUN_MANAGER = RunManager()
