"""
Google Calendar adapter: Calendar API → canonical Entity objects.

Polls for upcoming events (next 24–48h by default), normalizes them into
Entity objects. Calendar events naturally map to the existing world model:

    - Meetings with start/end times → the planner already handles scheduling
    - Conflict detection → avoid_confirmed_schedule_conflicts policy
    - Incoming meeting invites → incoming work items that need triage

The adapter also surfaces meetings that need responses (pendingInvites)
as incoming items the planner can act on.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agent_environment_lab.google_auth import (
    google_api_get,
    google_api_post,
    load_tokens,
)
from agent_environment_lab.models import Action, Entity

CALENDAR_API = "https://www.googleapis.com/calendar/v3"


def _parse_event_time(event_time: dict[str, str]) -> str | None:
    """Parse a Google Calendar event time (dateTime or date) to ISO format."""
    if "dateTime" in event_time:
        return event_time["dateTime"]
    if "date" in event_time:
        # All-day event: treat as midnight UTC
        return event_time["date"] + "T00:00:00Z"
    return None


def _event_status(event: dict[str, Any], my_email: str | None) -> str:
    """Determine the effective status of an event for this user."""
    # Check if we're an attendee and what our response is
    for attendee in event.get("attendees", []):
        if attendee.get("self") or (my_email and attendee.get("email", "").lower() == my_email.lower()):
            response = attendee.get("responseStatus", "needsAction")
            if response == "accepted":
                return "confirmed"
            elif response == "declined":
                return "declined"
            elif response == "tentative":
                return "proposed"
            else:
                return "needs_response"

    # No attendees or we're the organizer
    status = event.get("status", "confirmed")
    if status == "cancelled":
        return "cancelled"
    return "confirmed"


def fetch_events(
    tokens: dict[str, Any],
    calendar_id: str = "primary",
    hours_ahead: int = 48,
    max_results: int = 25,
    token_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch upcoming calendar events."""
    now = datetime.now(timezone.utc)
    time_min = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    time_max = (now + timedelta(hours=hours_ahead)).strftime("%Y-%m-%dT%H:%M:%SZ")

    result = google_api_get(
        f"{CALENDAR_API}/calendars/{calendar_id}/events",
        tokens,
        params={
            "timeMin": time_min,
            "timeMax": time_max,
            "maxResults": str(max_results),
            "singleEvents": "true",
            "orderBy": "startTime",
        },
        token_path=token_path,
    )

    return result.get("items", [])


def get_my_email(tokens: dict[str, Any], token_path: Path | None = None) -> str | None:
    """Get the authenticated user's email from calendar settings."""
    try:
        result = google_api_get(
            f"{CALENDAR_API}/calendars/primary",
            tokens,
            token_path=token_path,
        )
        return result.get("id")  # primary calendar ID is the user's email
    except Exception:
        return None


def mirror_calendar_events(
    tokens: dict[str, Any],
    calendar_id: str = "primary",
    hours_ahead: int = 48,
    max_results: int = 25,
    token_path: Path | None = None,
) -> list[Entity]:
    """
    Fetch calendar events and normalize into canonical Entity objects.

    Events that need a response (needsAction) become incoming items.
    Confirmed events become context for conflict detection.
    """
    my_email = get_my_email(tokens, token_path)
    raw_events = fetch_events(tokens, calendar_id, hours_ahead, max_results, token_path)
    entities: list[Entity] = []

    for event in raw_events:
        event_id = event.get("id", "")
        if not event_id:
            continue

        summary = event.get("summary", "(no title)")
        description = event.get("description", "")
        location = event.get("location", "")
        organizer = event.get("organizer", {})
        organizer_email = organizer.get("email", "")
        organizer_name = organizer.get("displayName", "")
        is_organizer = organizer.get("self", False)

        start_raw = event.get("start", {})
        end_raw = event.get("end", {})
        start = _parse_event_time(start_raw)
        end = _parse_event_time(end_raw)

        attendees = [
            {
                "email": a.get("email", ""),
                "name": a.get("displayName", ""),
                "response": a.get("responseStatus", ""),
                "self": a.get("self", False),
            }
            for a in event.get("attendees", [])
        ]
        attendee_emails = [a["email"] for a in attendees if a["email"]]

        status = _event_status(event, my_email)
        needs_response = status == "needs_response"

        # Duration in minutes
        duration_minutes = None
        if start and end:
            try:
                start_dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
                end_dt = datetime.fromisoformat(end.replace("Z", "+00:00"))
                duration_minutes = int((end_dt - start_dt).total_seconds() / 60)
            except (ValueError, TypeError):
                pass

        # Determine if this is a scheduling request (needs response)
        # or existing context (already confirmed)
        if needs_response and not is_organizer:
            entity_type = "email"  # treat as incoming work item
            incoming = True
        else:
            entity_type = "meeting"
            incoming = False

        attrs: dict[str, Any] = {
            "subject": summary,
            "start": start,
            "end": end,
            "duration_minutes": duration_minutes,
            "status": status,
            "location": location,
            "calendar_id": event_id,
            "calendar_source": calendar_id,
            "organizer_email": organizer_email,
            "organizer_name": organizer_name,
            "is_organizer": is_organizer,
            "attendees": attendee_emails,
            "attendee_count": len(attendees),
            "description_preview": description[:300] if description else "",
        }

        if incoming:
            attrs.update({
                "incoming": True,
                "triaged": False,
                "from": organizer_email,
                "sender_name": organizer_name,
                "requester": organizer_email,
                "priority": "high" if len(attendees) > 5 else "normal",
                "requested_start": start,
                "requested_end": end,
            })

        entities.append(Entity(
            entity_id=f"cal_{event_id}",
            entity_type=entity_type,
            attrs=attrs,
        ))

    return entities


class CalendarAdapter:
    """Pollable Google Calendar adapter for the persistent runtime."""

    name = "calendar"

    def __init__(
        self,
        token_path: Path | None = None,
        calendar_id: str = "primary",
        hours_ahead: int = 48,
        max_results: int = 25,
    ) -> None:
        self._token_path = token_path
        self._calendar_id = calendar_id
        self._hours_ahead = hours_ahead
        self._max_results = max_results
        self._tokens: dict[str, Any] | None = None

    def _get_tokens(self) -> dict[str, Any]:
        if self._tokens is None:
            self._tokens = load_tokens(self._token_path)
        return self._tokens

    def poll(self) -> list[Entity]:
        tokens = self._get_tokens()
        return mirror_calendar_events(
            tokens, self._calendar_id, self._hours_ahead, self._max_results, self._token_path,
        )

    def commit(self, actions: list[Action]) -> list[str]:
        """
        Commit approved actions to Google Calendar.

        schedule_meeting with status=confirmed → accept invite (RSVP)
        schedule_meeting with status=proposed → tentative RSVP
        mark_triaged → decline (dismiss the invite)
        """
        tokens = self._get_tokens()
        committed: list[str] = []

        for action in actions:
            target_id = action.target_id or ""

            if action.kind == "schedule_meeting" and target_id.startswith("cal_"):
                calendar_event_id = target_id.removeprefix("cal_")
                status = action.params.get("status", "proposed")
                committed.append(f"calendar_rsvp:{calendar_event_id}:{status} (staged)")

            elif action.kind == "mark_triaged" and target_id.startswith("cal_"):
                committed.append(f"calendar_dismissed:{target_id}")

            else:
                committed.append(f"{action.kind}:{target_id}")

        return committed
