"""
Lecture des runs LangSmith par les API v2 (client.runs.query / retrieve), qui remplacent
list_runs / read_run (retirés le 31 janvier 2027).

Ces méthodes sont asynchrones, même sur le Client synchrone. Elles tournent toutes sur une
seule boucle dédiée : un même Client peut être appelé depuis plusieurs threads ou plusieurs
fois de suite sans « Event loop is closed ». Les champs sont à demander explicitement
(sans `selects`, seul l'id revient), et la fenêtre de temps vaut un jour par défaut.
"""
import asyncio
import threading
from datetime import datetime
from typing import Any, Coroutine, Dict, Iterable, List, Optional

RUN_FIELDS = [
    "ID", "NAME", "START_TIME", "END_TIME", "INPUTS", "OUTPUTS", "METADATA",
    "PROJECT_ID", "REFERENCE_EXAMPLE_ID", "IS_ROOT",
]

_loop: Optional[asyncio.AbstractEventLoop] = None
_lock = threading.Lock()


def run_sync(coro: Coroutine) -> Any:
    global _loop
    with _lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, name="langsmith-runs", daemon=True).start()
    return asyncio.run_coroutine_threadsafe(coro, _loop).result()


def query_runs(client, project_id, min_start_time: datetime, **filters) -> List:
    async def collect():
        return [run async for run in client.runs.query(
            project_ids=[str(project_id)], selects=RUN_FIELDS, min_start_time=min_start_time, **filters)]
    return run_sync(collect())


def retrieve_run(client, run_id, project_id):
    return run_sync(client.runs.retrieve(str(run_id), project_id=str(project_id), selects=RUN_FIELDS))


def add_runs_to_queue(client, queue_id, run_ids: Iterable, project_id) -> None:
    items: List[Dict[str, str]] = [
        {"item_type": "RUN", "run_id": str(run_id), "project_id": str(project_id)} for run_id in run_ids]
    run_sync(client.annotation_queues.items.create(str(queue_id), items=items))
