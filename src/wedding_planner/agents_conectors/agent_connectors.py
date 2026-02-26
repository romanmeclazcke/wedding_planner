from langchain_core.messages import HumanMessage
from langchain.tools import tool, ToolRuntime

from wedding_planner.agents.sub_agents.fligths_agent import agent as flights_agent
from wedding_planner.agents.sub_agents.venue_agent import agent as venue_agent
from wedding_planner.agents.sub_agents.playlist_agent import agent as playlist_agent
import datetime as dt
import re
from types import SimpleNamespace
from typing import cast


def _last_human_content(state: dict) -> str | None:
    messages = state.get("messages") or []
    for msg in reversed(messages):
        msg_type = getattr(msg, "type", None)
        content = getattr(msg, "content", None)
        if isinstance(msg, dict):
            msg_type = msg.get("type") or msg.get("role")
            content = msg.get("content")
        if msg_type in ("human", "user"):
            return content
    return None


def _ensure_state(runtime: ToolRuntime) -> dict:
    """Ensure required fields are hydrated from the last human message if missing."""
    text = _last_human_content(runtime.state) or ""
    if text:
        patch = _extract_patch_from_text(text)
        for k, v in patch.items():
            if k not in runtime.state:
                runtime.state[k] = v
    return runtime.state


def _extract_patch_from_text(text: str) -> dict:
    patch: dict = {}
    lowered = text.lower()

    def _clean(value: str) -> str:
        return re.sub(r"\s+", " ", value).strip(" .,!")

    def _parse_wedding_date(raw: str) -> str | None:
        months = {
            "january": 1,
            "february": 2,
            "march": 3,
            "april": 4,
            "may": 5,
            "june": 6,
            "july": 7,
            "august": 8,
            "september": 9,
            "october": 10,
            "november": 11,
            "december": 12,
        }
        m = re.search(
            r"(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{1,2})(?:st|nd|rd|th)?(?:\s+of)?\s+(\d{4})",
            raw,
        )
        if not m:
            return None
        month, day, year = m.groups()
        try:
            date_obj = dt.date(int(year), months[month], int(day))
            return date_obj.isoformat()
        except ValueError:
            return None

    def _apply_travel_offset(wedding_iso: str | None, raw: str) -> str | None:
        m = re.search(r"travel\s+(\d+)\s+days\s+(?:before|in advance|prior|ahead)", raw)
        if not (wedding_iso and m):
            return None
        try:
            wedding_dt = dt.date.fromisoformat(wedding_iso)
            offset = int(m.group(1))
            return (wedding_dt - dt.timedelta(days=offset)).isoformat()
        except ValueError:
            return None

    # Origin + destination mentioned together
    m = re.search(
        r"origin(?:\s+of\s+travel)?(?:\s+will\s+be|\s+is)?\s+([a-z\s]+?)\s+and\s+the\s+dest\w*(?:\s+will\s+be|\s+is)?\s+([a-z\s]+?)(?:[\.,]|$)",
        lowered,
    )
    if m:
        patch["origin"] = _clean(m.group(1)).title()
        patch["destination"] = _clean(m.group(2)).title()

    # Origin / destination from "from X to Y" or "de X a Y"
    if "origin" not in patch and "destination" not in patch:
        m = re.search(r"from\s+([a-z\s]+?)\s+to\s+([a-z\s]+?)(?:[\.,]|$)", lowered)
        if m:
            patch["origin"] = _clean(m.group(1)).title()
            patch["destination"] = _clean(m.group(2)).title()
        m = re.search(r"de\s+([a-z\s]+?)\s+a\s+([a-z\s]+?)(?:[\.,]|$)", lowered)
        if m and "origin" not in patch and "destination" not in patch:
            patch["origin"] = _clean(m.group(1)).title()
            patch["destination"] = _clean(m.group(2)).title()

    # Explicit origin/destination
    m = re.search(r"origin\s*(?:is|es|sera|será|will\s+be)?\s*([a-z]+(?:\s+[a-z]+)?)(?:[\.,]|\band\b|$)", lowered)
    if m and "origin" not in patch:
        patch["origin"] = _clean(m.group(1)).title()
    m = re.search(r"destin\w*\s*(?:is|es|sera|será|will\s+be)?\s*([a-z]+(?:\s+[a-z]+)?)(?:[\.,]|\band\b|$)", lowered)
    if m and "destination" not in patch:
        patch["destination"] = _clean(m.group(1)).title()

    # Guests
    m = re.search(r"(\d+)\s*(guests|guest|invitados|personas)", lowered)
    if m:
        patch["guests_count"] = int(m.group(1))

    # Wedding date + travel date
    m = re.search(
        r"(?:wedding\s+date|date\s+of\s+wedding|date)\s*(?:will be|is|=)?\s*([a-z0-9,\s]+?)(?:[\.!]|$)",
        lowered,
    )
    wedding_raw = _clean(m.group(1)) if m else ""
    wedding_iso = _parse_wedding_date(wedding_raw) if wedding_raw else None
    if wedding_iso:
        patch["wedding_date"] = wedding_iso
    travel_iso = _apply_travel_offset(wedding_iso, lowered)
    if travel_iso:
        patch["travel_date"] = travel_iso
    elif wedding_iso and "travel_date" not in patch:
        # Fallback to wedding date if no offset is specified
        patch["travel_date"] = wedding_iso

    # Mood / genre
    m = re.search(r"(?:genre|mood)\s*(?:will be|is|=)?\s*([a-z\s]+?)(?:[\.,]|\band\b|$)", lowered)
    if m:
        patch["mood"] = _clean(m.group(1))

    # Venue type (if mentioned)
    m = re.search(r"venue\s+(?:type|style)?\s*(?:is|=)?\s*([a-z\s]+?)(?:[\.,]|$)", lowered)
    if m:
        patch["venue_type"] = _clean(m.group(1))

    # Defaults so the router does not have to ask
    if "venue_type" not in patch:
        patch["venue_type"] = "general"
    if "playlist_query" not in patch and patch.get("mood"):
        patch["playlist_query"] = f"wedding {patch['mood']} playlist"
    if "playlist_query" not in patch:
        patch["playlist_query"] = "wedding party playlist"

    return patch


@tool
async def update_state(runtime: ToolRuntime, patch: dict | None = None) -> dict:  # type: ignore
    """Update the shared runtime state with a patch dict and return the new state."""
    return await _update_state_impl(runtime, patch)


async def _update_state_impl(runtime: ToolRuntime, patch: dict | None) -> dict:
    text = _last_human_content(runtime.state) or ""
    auto_patch = _extract_patch_from_text(text) if text else {}
    if patch:
        if not isinstance(patch, dict):
            return {"error": "patch must be a dict"}
        auto_patch.update(patch)
    patch = auto_patch
    if not isinstance(patch, dict):
        return {"error": "patch must be a dict"}
    if not patch:
        return {"error": "patch is empty; provide fields to update"}
    runtime.state.update(patch)
    return dict(runtime.state)


@tool
async def search_flights(runtime: ToolRuntime) -> str:  # type: ignore
    """Search flights using data from the shared runtime state."""
    return await _search_flights_impl(runtime)


async def _search_flights_impl(runtime: ToolRuntime) -> str:
    state = _ensure_state(runtime)
    origin = state.get("origin")
    destination = state.get("destination")
    travel_date = (
        state.get("travel_date")
        or state.get("date")
        or state.get("wedding_date")
    )
    if not origin or not destination or not travel_date:
        return "Missing state: origin, destination, and travel_date (or date) are required."

    response = await flights_agent.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content=f"Find flights from {origin} to {destination} on {travel_date}."
                )
            ]
        }
    )
    return response["messages"][-1].content


@tool
async def search_venues(runtime: ToolRuntime) -> str:  # type: ignore
    """Search wedding venues using data from the shared runtime state."""
    return await _search_venues_impl(runtime)


async def _search_venues_impl(runtime: ToolRuntime) -> str:
    state = _ensure_state(runtime)
    destination = state.get("destination")
    guests_count = state.get("guests_count")
    venue_type = state.get("venue_type") or "venue"
    if not destination:
        return "Missing state: destination is required."

    guests_text = f" for {guests_count} guests" if guests_count is not None else ""
    venue_text = f" {venue_type}" if venue_type else " venue"
    response = await venue_agent.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        f"Find three wedding{venue_text} options in {destination}{guests_text}. "
                        "Assume flexible budget and propose bookable venues with a short rationale. "
                        "Do not ask follow-up questions; just return options."
                    )
                )
            ]
        }
    )
    return response["messages"][-1].content


@tool
async def search_playlist(runtime: ToolRuntime) -> str:  # type: ignore
    """Search playlists using data from the shared runtime state."""
    return await _search_playlist_impl(runtime)


async def _search_playlist_impl(runtime: ToolRuntime) -> str:
    state = _ensure_state(runtime)
    playlist_query = state.get("playlist_query")
    destination = state.get("destination")
    mood = state.get("mood")
    if not playlist_query and mood:
        playlist_query = f"wedding {mood} playlist"
    if not playlist_query and not destination and not mood:
        return "Missing state: playlist_query, destination, or mood is required."

    prompt_parts = []
    if playlist_query:
        prompt_parts.append(str(playlist_query))
    if destination:
        prompt_parts.append(f"in {destination}")
    if mood:
        prompt_parts.append(f"mood {mood}")

    response = await playlist_agent.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content=f"Create a wedding playlist {', '.join(prompt_parts)}."
                )
            ]
        }
    )
    return response["messages"][-1].content


async def run_full_pipeline_from_text(text: str) -> tuple[dict, str, str, str]:
    """Utility to parse text, update state, and run all tools once."""
    runtime = cast(ToolRuntime, SimpleNamespace(state={}))  # type: ignore[arg-type]
    patch = _extract_patch_from_text(text)
    state_after = await _update_state_impl(runtime, patch)
    flights = await _search_flights_impl(runtime)
    venues = await _search_venues_impl(runtime)
    playlist = await _search_playlist_impl(runtime)
    return state_after, flights, venues, playlist
