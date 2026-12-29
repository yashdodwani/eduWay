import datetime
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from sqlalchemy.orm import Session

from app.db import models as db_models

load_dotenv()
logger = logging.getLogger("uvicorn.error")

DEFAULT_GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")
FALLBACK_GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_FALLBACK_MODEL", "gemini-2.5-flash-lite")
VALID_PROGRESS_STATUSES = {"not_started", "in_progress", "completed"}


def _get_gemini_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY")
    if key:
        key = key.strip().strip('"').strip("'")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in your environment or .env."
        )
    return key


def _safe_json_loads(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def resolve_module_progress_map(
    db: Session,
    roadmap_id: int,
    modules: List[db_models.Module],
) -> Dict[int, str]:
    """Return a mapping of module_index -> latest status for a roadmap.

    Handles both historical rows where ModuleProgress.module_id stored
    module_index (1..N) and canonical rows where it stores Module.id,
    always selecting the most recent ModuleProgress row by primary key.
    """
    rows = (
        db.query(db_models.ModuleProgress)
        .filter(db_models.ModuleProgress.roadmap_id == roadmap_id)
        .order_by(db_models.ModuleProgress.id.asc())
        .all()
    )

    latest_by_id: Dict[int, db_models.ModuleProgress] = {}
    for row in rows:
        latest_by_id[row.module_id] = row

    status_by_index: Dict[int, str] = {}
    for mod in modules:
        candidates = []
        if mod.id in latest_by_id:
            candidates.append(latest_by_id[mod.id])
        if mod.module_index in latest_by_id and mod.module_index != mod.id:
            candidates.append(latest_by_id[mod.module_index])

        if not candidates:
            status_by_index[mod.module_index] = "not_started"
        else:
            latest = max(candidates, key=lambda r: r.id or 0)
            raw_status = (latest.status or "not_started").strip().lower()
            if raw_status == "incomplete":
                raw_status = "not_started"
            status_by_index[mod.module_index] = (
                raw_status if raw_status in VALID_PROGRESS_STATUSES else "not_started"
            )

    return status_by_index


def upsert_module_progress(
    db: Session,
    roadmap_id: int,
    module_identifier: int,
    status_val: str,
) -> Tuple[db_models.ModuleProgress, int]:
    """Upsert ModuleProgress for a roadmap module and return (row, module_index)."""
    normalized_status = (status_val or "completed").strip().lower()
    if normalized_status == "incomplete":
        normalized_status = "not_started"
    if normalized_status not in VALID_PROGRESS_STATUSES:
        raise ValueError(
            f"Invalid status '{status_val}'. Expected one of: {sorted(VALID_PROGRESS_STATUSES)}"
        )

    modules = (
        db.query(db_models.Module)
        .filter(db_models.Module.roadmap_id == roadmap_id)
        .order_by(db_models.Module.module_index.asc())
        .all()
    )

    target_module: Optional[db_models.Module] = None
    for mod in modules:
        if mod.module_index == module_identifier or mod.id == module_identifier:
            target_module = mod
            break

    candidate_ids = [module_identifier]
    if target_module is not None:
        candidate_ids = list({target_module.id, target_module.module_index})

    existing_rows = (
        db.query(db_models.ModuleProgress)
        .filter(
            db_models.ModuleProgress.roadmap_id == roadmap_id,
            db_models.ModuleProgress.module_id.in_(candidate_ids),
        )
        .order_by(db_models.ModuleProgress.id.desc())
        .all()
    )

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    completed_at = now_utc if normalized_status == "completed" else None

    if existing_rows:
        row = existing_rows[0]
        row.status = normalized_status
        row.completed_at = completed_at
        if target_module is not None and target_module.id is not None:
            row.module_id = target_module.id
        # Remove older duplicate rows for the same module so queries stay consistent
        for dup in existing_rows[1:]:
            db.delete(dup)
        db.commit()
        db.refresh(row)
    else:
        stored_module_id = (
            target_module.id
            if (target_module is not None and target_module.id is not None)
            else module_identifier
        )
        row = db_models.ModuleProgress(
            roadmap_id=roadmap_id,
            module_id=stored_module_id,
            status=normalized_status,
            completed_at=completed_at,
        )
        db.add(row)
        db.commit()
        db.refresh(row)

    if normalized_status == "not_started":
        # When manually reset to not_started, also clear recorded link clicks for this module
        target_index = target_module.module_index if target_module is not None else module_identifier
        db.query(db_models.ResourceClick).filter(
            db_models.ResourceClick.roadmap_id == roadmap_id,
            db_models.ResourceClick.module_index == target_index,
        ).delete()
        db.commit()

    resolved_index = target_module.module_index if target_module is not None else module_identifier
    return row, resolved_index


def get_clicked_resources_map(
    db: Session,
    roadmap_id: int,
) -> Dict[int, List[str]]:
    """Return mapping of module_index -> deduplicated list of clicked resource URLs."""
    rows = (
        db.query(db_models.ResourceClick)
        .filter(db_models.ResourceClick.roadmap_id == roadmap_id)
        .order_by(db_models.ResourceClick.clicked_at.asc())
        .all()
    )
    clicked_map: Dict[int, List[str]] = {}
    for row in rows:
        urls = clicked_map.setdefault(row.module_index, [])
        if row.resource_url and row.resource_url not in urls:
            urls.append(row.resource_url)
    return clicked_map


def record_resource_click(
    db: Session,
    roadmap_id: int,
    module_identifier: int,
    resource_url: str,
    resource_title: str = "",
    total_resources: Optional[int] = None,
) -> Dict[str, Any]:
    """Record a resource link click and automatically derive module progress status.

    Rules:
      - 0 unique clicks -> not_started
      - 1..(total - 1) unique clicks -> in_progress
      - >= total unique clicks (when total > 0) -> completed
      - Only advances status upward (never downgrades an already completed module).
    """
    url = (resource_url or "").strip()
    if not url:
        raise ValueError("resource_url is required")

    modules = (
        db.query(db_models.Module)
        .filter(db_models.Module.roadmap_id == roadmap_id)
        .order_by(db_models.Module.module_index.asc())
        .all()
    )
    target_module: Optional[db_models.Module] = None
    for mod in modules:
        if mod.module_index == module_identifier or mod.id == module_identifier:
            target_module = mod
            break

    if target_module is None or target_module.id is None:
        raise ValueError(f"Module {module_identifier} not found for roadmap {roadmap_id}")

    # Upsert click (deduplicated per roadmap + module + resource_url)
    existing_click = (
        db.query(db_models.ResourceClick)
        .filter(
            db_models.ResourceClick.roadmap_id == roadmap_id,
            db_models.ResourceClick.module_index == target_module.module_index,
            db_models.ResourceClick.resource_url == url,
        )
        .first()
    )
    if existing_click:
        existing_click.clicked_at = datetime.datetime.now(datetime.timezone.utc)
        if resource_title:
            existing_click.resource_title = resource_title
        db.commit()
    else:
        click_row = db_models.ResourceClick(
            roadmap_id=roadmap_id,
            module_id=target_module.id,
            module_index=target_module.module_index,
            resource_url=url,
            resource_title=resource_title or "",
            clicked_at=datetime.datetime.now(datetime.timezone.utc),
        )
        db.add(click_row)
        db.commit()

    clicked_urls = get_clicked_resources_map(db, roadmap_id).get(target_module.module_index, [])
    clicked_count = len(clicked_urls)

    db_resource_count = (
        db.query(db_models.Resource)
        .filter(db_models.Resource.module_id == target_module.id)
        .count()
    )
    effective_total = (
        total_resources
        if (total_resources is not None and total_resources > 0)
        else max(db_resource_count, clicked_count)
    )

    progress_map = resolve_module_progress_map(db, roadmap_id, modules)
    current_status = progress_map.get(target_module.module_index, "not_started")

    if effective_total > 0 and clicked_count >= effective_total:
        derived_status = "completed"
    elif clicked_count > 0:
        derived_status = "in_progress"
    else:
        derived_status = "not_started"

    # Never downgrade an already-completed module when re-visiting a resource
    rank = {"not_started": 0, "in_progress": 1, "completed": 2}
    final_status = (
        derived_status if rank[derived_status] >= rank.get(current_status, 0) else current_status
    )

    status_changed = final_status != current_status
    if status_changed:
        upsert_module_progress(
            db=db,
            roadmap_id=roadmap_id,
            module_identifier=target_module.module_index,
            status_val=final_status,
        )

    return {
        "roadmap_id": roadmap_id,
        "module_index": target_module.module_index,
        "status": final_status,
        "status_changed": status_changed,
        "clicked_count": clicked_count,
        "total_resources": effective_total,
        "clicked_urls": clicked_urls,
    }


class LearningAssistantService:
    """Database-grounded Learning Assistant powered by Gemini reasoning and DB tools."""

    def __init__(self, db: Session):
        self.db = db
        self._progress_updates: Dict[int, str] = {}

    def _resolve_roadmap(self, session_id: Optional[int]) -> Optional[db_models.Roadmap]:
        if session_id:
            roadmap = (
                self.db.query(db_models.Roadmap)
                .filter(db_models.Roadmap.id == session_id)
                .first()
            )
            if roadmap:
                return roadmap
        # Fallback to most recent roadmap if session_id was omitted or not found
        return (
            self.db.query(db_models.Roadmap)
            .order_by(db_models.Roadmap.id.desc())
            .first()
        )

    def _load_roadmap_snapshot(self, roadmap: Optional[db_models.Roadmap]) -> Dict[str, Any]:
        if not roadmap:
            total_roadmaps = self.db.query(db_models.Roadmap).count()
            return {
                "has_active_roadmap": False,
                "total_roadmaps_in_db": total_roadmaps,
                "message": "No roadmap is currently stored in the database.",
            }

        user = (
            self.db.query(db_models.User)
            .filter(db_models.User.id == roadmap.user_id)
            .first()
        )
        modules = (
            self.db.query(db_models.Module)
            .filter(db_models.Module.roadmap_id == roadmap.id)
            .order_by(db_models.Module.module_index.asc())
            .all()
        )
        progress_map = resolve_module_progress_map(self.db, roadmap.id, modules)
        clicked_map = get_clicked_resources_map(self.db, roadmap.id)

        module_summaries = []
        completed_count = 0
        in_progress_count = 0
        not_started_count = 0
        next_recommended = None

        for mod in modules:
            st = progress_map.get(mod.module_index, "not_started")
            if st == "completed":
                completed_count += 1
            elif st == "in_progress":
                in_progress_count += 1
                if next_recommended is None:
                    next_recommended = {
                        "module_index": mod.module_index,
                        "module_name": mod.module_name,
                        "status": st,
                    }
            else:
                not_started_count += 1
                if next_recommended is None:
                    next_recommended = {
                        "module_index": mod.module_index,
                        "module_name": mod.module_name,
                        "status": st,
                    }

            resources = (
                self.db.query(db_models.Resource)
                .filter(db_models.Resource.module_id == mod.id)
                .all()
            )
            opened_urls = set(clicked_map.get(mod.module_index, []))

            module_summaries.append(
                {
                    "module_index": mod.module_index,
                    "db_module_id": mod.id,
                    "module_name": mod.module_name,
                    "status": st,
                    "estimated_time": mod.estimated_time,
                    "skills_covered": _safe_json_loads(mod.skills_covered, []),
                    "description": mod.description,
                    "why_needed": mod.why_needed,
                    "resources_opened": len(opened_urls),
                    "total_resources": len(resources),
                    "resources": [
                        {
                            "title": r.title,
                            "url": r.url,
                            "type": r.type,
                            "duration": r.duration,
                            "reason": r.reason,
                            "opened": r.url in opened_urls,
                        }
                        for r in resources
                    ],
                }
            )

        total_modules = len(modules)
        completion_pct = round((completed_count / total_modules) * 100, 1) if total_modules else 0.0

        profile_data = _safe_json_loads(roadmap.profile, {})
        market_analysis = _safe_json_loads(roadmap.market_analysis, [])
        gap_analysis = _safe_json_loads(roadmap.gap_analysis, None)

        return {
            "has_active_roadmap": True,
            "roadmap_id": roadmap.id,
            "learner_name": user.name if user else profile_data.get("name", "Learner"),
            "target_role": roadmap.target_role,
            "profile": profile_data,
            "created_at": roadmap.created_at.isoformat() if roadmap.created_at else None,
            "progress_summary": {
                "total_modules": total_modules,
                "completed": completed_count,
                "in_progress": in_progress_count,
                "not_started": not_started_count,
                "completion_percent": completion_pct,
                "next_recommended_module": next_recommended,
            },
            "market_analysis": market_analysis,
            "gap_analysis": gap_analysis,
            "modules": module_summaries,
        }

    def get_chat_history(self, session_id: int, limit: int = 30) -> List[Dict[str, Any]]:
        rows = (
            self.db.query(db_models.AgentLog)
            .filter(
                db_models.AgentLog.roadmap_id == session_id,
                db_models.AgentLog.agent_name.in_(["user", "assistant"]),
            )
            .order_by(db_models.AgentLog.id.asc())
            .all()
        )
        if limit and len(rows) > limit:
            rows = rows[-limit:]
        return [
            {
                "id": str(r.id),
                "sender": r.agent_name,
                "text": r.action,
                "timestamp": r.timestamp,
            }
            for r in rows
        ]

    def _build_db_tools(self, active_roadmap: Optional[db_models.Roadmap]):
        """Build callable database inspection/update tools for Gemini function calling."""
        db = self.db
        active_roadmap_id = active_roadmap.id if active_roadmap else None
        service = self

        def get_roadmap_progress(roadmap_id: int = 0) -> Dict[str, Any]:
            """Fetch live progress statistics and module statuses for a roadmap from the database.

            Args:
                roadmap_id: The roadmap ID to inspect. Pass 0 to use the user's currently active roadmap.
            """
            try:
                target_id = roadmap_id or active_roadmap_id
                rm = service._resolve_roadmap(target_id)
                if not rm:
                    return {"error": "No roadmap found in the database."}
                snap = service._load_roadmap_snapshot(rm)
                return {
                    "roadmap_id": snap["roadmap_id"],
                    "learner_name": snap["learner_name"],
                    "target_role": snap["target_role"],
                    "progress_summary": snap["progress_summary"],
                    "module_statuses": [
                        {
                            "module_index": m["module_index"],
                            "module_name": m["module_name"],
                            "status": m["status"],
                            "estimated_time": m["estimated_time"],
                        }
                        for m in snap["modules"]
                    ],
                }
            except Exception as exc:
                logger.exception("Tool get_roadmap_progress failed")
                return {"error": str(exc)}

        def get_module_details(module_query: str) -> Dict[str, Any]:
            """Look up full details and learning resources for a specific module in the active roadmap.

            Args:
                module_query: Module number (e.g. '1', '3') or keyword from the module name or skills.
            """
            try:
                rm = service._resolve_roadmap(active_roadmap_id)
                if not rm:
                    return {"error": "No active roadmap found."}
                snap = service._load_roadmap_snapshot(rm)
                q = (module_query or "").strip().lower()
                matches = []
                for mod in snap["modules"]:
                    if q.isdigit() and (
                        mod["module_index"] == int(q) or mod["db_module_id"] == int(q)
                    ):
                        return {"module": mod}
                    haystack = " ".join(
                        [
                            mod["module_name"],
                            mod["description"],
                            " ".join(mod["skills_covered"]),
                        ]
                    ).lower()
                    if q and q in haystack:
                        matches.append(mod)
                if matches:
                    return {"matches": matches}
                return {
                    "error": f"No module matched '{module_query}'.",
                    "available_modules": [
                        {"module_index": m["module_index"], "module_name": m["module_name"]}
                        for m in snap["modules"]
                    ],
                }
            except Exception as exc:
                logger.exception("Tool get_module_details failed")
                return {"error": str(exc)}

        def search_learning_resources(query: str) -> Dict[str, Any]:
            """Search the database for learning resources (videos, articles, docs, courses) matching a topic.

            Args:
                query: Topic, skill, or keyword to search for in saved resources.
            """
            try:
                q = (query or "").strip().lower()
                if not q:
                    return {"error": "Provide a non-empty search query."}

                # Prefer active roadmap resources first
                results = []
                if active_roadmap_id:
                    rm_modules = (
                        db.query(db_models.Module)
                        .filter(db_models.Module.roadmap_id == active_roadmap_id)
                        .all()
                    )
                    for mod in rm_modules:
                        res_list = (
                            db.query(db_models.Resource)
                            .filter(db_models.Resource.module_id == mod.id)
                            .all()
                        )
                        for r in res_list:
                            text = f"{r.title} {r.reason} {mod.module_name} {mod.skills_covered}".lower()
                            if q in text:
                                results.append(
                                    {
                                        "scope": "active_roadmap",
                                        "module_index": mod.module_index,
                                        "module_name": mod.module_name,
                                        "title": r.title,
                                        "type": r.type,
                                        "duration": r.duration,
                                        "url": r.url,
                                        "reason": r.reason,
                                    }
                                )

                if not results:
                    # Broaden search across all resources in DB
                    all_res = db.query(db_models.Resource).limit(200).all()
                    for r in all_res:
                        if q in f"{r.title} {r.reason} {r.type}".lower():
                            results.append(
                                {
                                    "scope": "all_roadmaps",
                                    "title": r.title,
                                    "type": r.type,
                                    "duration": r.duration,
                                    "url": r.url,
                                    "reason": r.reason,
                                }
                            )
                            if len(results) >= 10:
                                break

                return {"query": query, "count": len(results), "resources": results[:10]}
            except Exception as exc:
                logger.exception("Tool search_learning_resources failed")
                return {"error": str(exc)}

        def list_all_roadmaps(limit: int = 10) -> Dict[str, Any]:
            """List recent roadmaps stored in the database along with their learner name and progress.

            Args:
                limit: Maximum number of roadmaps to return (default 10, max 25).
            """
            try:
                safe_limit = max(1, min(int(limit or 10), 25))
                roadmaps = (
                    db.query(db_models.Roadmap)
                    .order_by(db_models.Roadmap.id.desc())
                    .limit(safe_limit)
                    .all()
                )
                items = []
                for rm in roadmaps:
                    user = db.query(db_models.User).filter(db_models.User.id == rm.user_id).first()
                    mods = (
                        db.query(db_models.Module)
                        .filter(db_models.Module.roadmap_id == rm.id)
                        .all()
                    )
                    pmap = resolve_module_progress_map(db, rm.id, mods)
                    completed = sum(1 for v in pmap.values() if v == "completed")
                    items.append(
                        {
                            "roadmap_id": rm.id,
                            "is_active": rm.id == active_roadmap_id,
                            "learner_name": user.name if user else "Unknown",
                            "target_role": rm.target_role,
                            "total_modules": len(mods),
                            "completed_modules": completed,
                            "created_at": rm.created_at.isoformat() if rm.created_at else None,
                        }
                    )
                return {"total_returned": len(items), "roadmaps": items}
            except Exception as exc:
                logger.exception("Tool list_all_roadmaps failed")
                return {"error": str(exc)}

        def update_module_status(module_index: int, status: str) -> Dict[str, Any]:
            """Update the learner's progress status for a module in the active roadmap in the database.

            Use this ONLY when the user explicitly asks to mark or update a module's status.

            Args:
                module_index: The 1-based module number in the active roadmap (e.g. 1, 2, 3).
                status: One of 'not_started', 'in_progress', or 'completed'.
            """
            try:
                if not active_roadmap_id:
                    return {"error": "No active roadmap found to update."}
                row, resolved_index = upsert_module_progress(
                    db=db,
                    roadmap_id=active_roadmap_id,
                    module_identifier=int(module_index),
                    status_val=status,
                )
                service._progress_updates[resolved_index] = row.status
                return {
                    "success": True,
                    "roadmap_id": active_roadmap_id,
                    "module_index": resolved_index,
                    "new_status": row.status,
                }
            except Exception as exc:
                logger.exception("Tool update_module_status failed")
                return {"error": str(exc)}

        return [
            get_roadmap_progress,
            get_module_details,
            search_learning_resources,
            list_all_roadmaps,
            update_module_status,
        ]

    def _build_system_instruction(
        self,
        snapshot: Dict[str, Any],
        selected_module_id: Optional[int] = None,
    ) -> str:
        selected_note = ""
        if selected_module_id is not None and snapshot.get("has_active_roadmap"):
            for mod in snapshot.get("modules", []):
                if (
                    mod["module_index"] == selected_module_id
                    or mod["db_module_id"] == selected_module_id
                ):
                    selected_note = (
                        f"\nThe user currently has Module {mod['module_index']} "
                        f"('{mod['module_name']}', status: {mod['status']}) open in the sidebar."
                    )
                    break

        snapshot_json = json.dumps(snapshot, ensure_ascii=False)
        return (
            "You are the EduPath AI Learning Assistant, an expert career mentor and study coach.\n"
            "You have direct access to the learner's live database through both the active roadmap snapshot below "
            "and database tool functions (get_roadmap_progress, get_module_details, search_learning_resources, "
            "list_all_roadmaps, update_module_status).\n\n"
            "Guidelines:\n"
            "1. Always base answers about progress, modules, skills, gaps, and resources on the real database data. "
            "Never fabricate module titles, completion counts, or resource URLs.\n"
            "2. Reason carefully about what the learner has finished vs. what remains, and recommend concrete next steps "
            "(including relevant saved resources with their real URLs when helpful).\n"
            "3. If the learner asks about other roadmaps, deeper resource searches, or explicitly asks to mark a module "
            "as completed/in_progress/not_started, call the appropriate database tool.\n"
            "4. Keep responses concise, structured, encouraging, and easy to scan in a chat panel "
            "(use short paragraphs and bullet points; avoid massive walls of text).\n"
            f"{selected_note}\n\n"
            "LIVE DATABASE SNAPSHOT FOR THIS SESSION:\n"
            f"{snapshot_json}"
        )

    def _call_gemini(
        self,
        system_instruction: str,
        history: List[Dict[str, Any]],
        user_text: str,
        tools: List[Any],
    ) -> str:
        import google.generativeai as genai

        genai.configure(api_key=_get_gemini_api_key())

        # Convert persisted chat history (excluding the brand-new message) into Gemini format
        gemini_history = []
        for item in history[-16:]:
            role = "user" if item.get("sender") == "user" else "model"
            text = (item.get("text") or "").strip()
            if not text:
                continue
            # Ensure alternating roles for Gemini chat history
            if gemini_history and gemini_history[-1]["role"] == role:
                gemini_history[-1]["parts"][0] += "\n" + text
            else:
                gemini_history.append({"role": role, "parts": [text]})
        # Gemini requires history to start with a user turn if non-empty
        while gemini_history and gemini_history[0]["role"] != "user":
            gemini_history.pop(0)
        # History passed to start_chat should end with a model turn before send_message(user_text)
        if gemini_history and gemini_history[-1]["role"] == "user":
            gemini_history.pop()

        models_to_try = [DEFAULT_GEMINI_CHAT_MODEL]
        if FALLBACK_GEMINI_CHAT_MODEL and FALLBACK_GEMINI_CHAT_MODEL not in models_to_try:
            models_to_try.append(FALLBACK_GEMINI_CHAT_MODEL)

        last_error: Optional[Exception] = None
        for model_name in models_to_try:
            try:
                model = genai.GenerativeModel(
                    model_name=model_name,
                    system_instruction=system_instruction,
                    tools=tools,
                )
                chat = model.start_chat(
                    history=gemini_history,
                    enable_automatic_function_calling=True,
                )
                response = chat.send_message(
                    user_text,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.4,
                        max_output_tokens=1536,
                    ),
                    request_options={"timeout": 45},
                )
                reply_text = (getattr(response, "text", None) or "").strip()
                if reply_text:
                    logger.info(f"Chat response generated using Gemini model '{model_name}'")
                    return reply_text
                raise ValueError(f"Empty text returned by Gemini model '{model_name}'")
            except Exception as exc:
                last_error = exc
                logger.warning(f"Gemini chat call with '{model_name}' failed: {exc}")

        raise RuntimeError(f"Gemini chat reasoning failed: {last_error}")

    def respond(
        self,
        session_id: Optional[int],
        user_text: str,
        selected_module_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Persist user message, reason over DB via Gemini, persist and return reply."""
        text = (user_text or "").strip()
        if not text:
            raise ValueError("Message text cannot be empty.")

        self._progress_updates = {}
        roadmap = self._resolve_roadmap(session_id)
        effective_roadmap_id = roadmap.id if roadmap else None

        # Fetch prior chat history BEFORE persisting the new user message
        prior_history = (
            self.get_chat_history(effective_roadmap_id, limit=20)
            if effective_roadmap_id is not None
            else []
        )

        # Save user message to DB if we have a valid roadmap row
        user_log_id: Optional[int] = None
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if effective_roadmap_id is not None:
            user_log = db_models.AgentLog(
                roadmap_id=effective_roadmap_id,
                agent_name="user",
                action=text,
                timestamp=now_iso,
            )
            self.db.add(user_log)
            self.db.commit()
            self.db.refresh(user_log)
            user_log_id = user_log.id

        # Build live DB snapshot & Gemini callable DB tools
        snapshot = self._load_roadmap_snapshot(roadmap)
        system_instruction = self._build_system_instruction(
            snapshot=snapshot,
            selected_module_id=selected_module_id,
        )
        tools = self._build_db_tools(roadmap)

        reply_text = self._call_gemini(
            system_instruction=system_instruction,
            history=prior_history,
            user_text=text,
            tools=tools,
        )

        assistant_log_id: Optional[int] = None
        reply_ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if effective_roadmap_id is not None:
            assistant_log = db_models.AgentLog(
                roadmap_id=effective_roadmap_id,
                agent_name="assistant",
                action=reply_text,
                timestamp=reply_ts,
            )
            self.db.add(assistant_log)
            self.db.commit()
            self.db.refresh(assistant_log)
            assistant_log_id = assistant_log.id

        return {
            "message_id": user_log_id,
            "assistant_message_id": assistant_log_id,
            "roadmap_id": effective_roadmap_id,
            "reply": reply_text,
            "timestamp": reply_ts,
            "updated_progress": self._progress_updates or None,
        }
