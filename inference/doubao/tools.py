from __future__ import annotations

import asyncio
import functools
import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

TOOL_NAME_VOLC_SEARCH = "volc_search"
TOOL_NAME_EXIT = "detect_exit_intent"
SEARCH_API_URL = "https://open.feedcoopapi.com/search_api/web_search"

# Daemon threads do not block interpreter shutdown.
_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="tooldemo")


@dataclass
class FunctionCallItem:
    call_id: str
    name: str
    arguments: str


def build_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "name": TOOL_NAME_VOLC_SEARCH,
            "description": (
                "Search the internet for up-to-date information. Use this tool when the user asks for "
                "current, factual, or web-based information. If the user's request depends on location, "
                "such as nearby places, local weather, local news, traffic, restaurants, stores, hospitals, "
                "events, or local services, and the location is not available in the conversation context, "
                "do not call this tool. Ask the user for their city, district, address, or current location first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "array"},
                },
                "required": ["query"],
            },
        },
        {
            "type": "function",
            "name": TOOL_NAME_EXIT,
            "description": (
                "Detect an explicit request to end or exit the current conversation. "
                "Call this tool only when the user clearly asks to terminate the session or interaction. "
                "Triggers include exit, close, end, quit, stop, goodbye, hang up, go away, "
                "and equivalent expressions in other languages. Do not call this tool when the user "
                "only changes topics, pauses, suggests talking later, or complains without asking to end the conversation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string"},
                },
                "required": ["reason"],
            },
        },
    ]


async def run_tool(item: FunctionCallItem, search_api_key: str) -> str:
    if item.name in (TOOL_NAME_VOLC_SEARCH, "Search"):
        return await run_volc_search(item.arguments, search_api_key)
    if item.name == TOOL_NAME_EXIT:
        return run_exit_intent(item.arguments)
    return f"Tool {item.name} is not registered"


def parse_queries(arguments: str) -> list[str]:
    if not arguments:
        return []
    try:
        data = json.loads(arguments)
    except json.JSONDecodeError:
        return []
    query = data.get("query")
    if isinstance(query, str) and query:
        return [query]
    if isinstance(query, list):
        return [str(q) for q in query if str(q)]
    queries = data.get("queries")
    if isinstance(queries, list):
        return [str(q) for q in queries if str(q)]
    return []


async def run_volc_search(arguments: str, search_api_key: str) -> str:
    queries = parse_queries(arguments)
    if not queries:
        return "Failed to parse volc_search arguments"
    if not search_api_key:
        return "volcSearchAPIKey is required for volc_search"

    tasks = [to_thread(search_api_key_client, search_api_key, q) for q in queries]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    success: list[Any] = []
    for query, result in zip(queries, results):
        if isinstance(result, Exception):
            print(f"[FC] volc search fail, query={query}, err={result}")
            continue
        success.append(result)
    if not success:
        return "volc_search tool call failed"
    if len(success) == 1:
        return json.dumps({"result": success[0]}, ensure_ascii=False)
    return json.dumps({"results": success}, ensure_ascii=False)


def run_exit_intent(arguments: str) -> str:
    # A tool call confirms the user's intent to exit.
    return "Exited successfully"


def search_api_key_client(api_key: str, query: str) -> dict[str, Any]:
    if not api_key or not query:
        raise ValueError("invalid request params")
    body = json.dumps(
        {
            "Query": query,
            "SearchType": "web",
            "Count": 10,
            "Filter": {
                "NeedContent": False,
                "NeedUrl": True,
            },
            "NeedSummary": True,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        SEARCH_API_URL,
        data=body,
        method="POST",
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = resp.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"search api status={e.code}, body={detail}") from e
    return json.loads(payload.decode("utf-8"))


async def to_thread(func, *args, **kwargs):
    # Use a separate pool to avoid shutdown hangs on Python 3.7.
    loop = asyncio.get_event_loop()
    call = functools.partial(func, *args, **kwargs)
    return await loop.run_in_executor(_EXECUTOR, call)


def shutdown_executor() -> None:
    # Close the tool pool before process exit.
    _EXECUTOR.shutdown(wait=False)
