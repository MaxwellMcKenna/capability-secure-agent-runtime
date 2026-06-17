"""
Cross-adapter identity resolution.

When entities arrive from different adapters (CRM, GitHub, email, calendar),
the same real person appears under different identifiers:

    CRM:     from=sarah@acme-corp.com, contact_name=Sarah Chen
    GitHub:  from=sarahchen, requester=sarahchen
    Email:   from=sarah@acme-corp.com, sender_name=Sarah C.
    Calendar: attendee=sarah@acme-corp.com

The identity resolver maintains a canonical Person registry, matches
incoming entities to known persons (or creates new ones), and enriches
entities with resolved identity before they enter the planning pipeline.

This is what makes cross-app reasoning possible: the planner can see that
the high-priority CRM ticket and the stale GitHub issue are from the same
VP of Engineering, and prioritize accordingly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from agent_environment_lab.models import Entity


@dataclass
class Person:
    """A resolved identity across adapters."""
    person_id: str
    canonical_name: str | None = None
    emails: set[str] = field(default_factory=set)
    usernames: set[str] = field(default_factory=set)
    companies: set[str] = field(default_factory=set)
    entity_ids: set[str] = field(default_factory=set)  # which entities belong to this person
    attrs: dict[str, Any] = field(default_factory=dict)  # merged metadata

    def merge(self, other: Person) -> None:
        """Absorb another person record into this one."""
        if other.canonical_name and not self.canonical_name:
            self.canonical_name = other.canonical_name
        self.emails |= other.emails
        self.usernames |= other.usernames
        self.companies |= other.companies
        self.entity_ids |= other.entity_ids
        self.attrs.update(other.attrs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "person_id": self.person_id,
            "canonical_name": self.canonical_name,
            "emails": sorted(self.emails),
            "usernames": sorted(self.usernames),
            "companies": sorted(self.companies),
            "entity_ids": sorted(self.entity_ids),
        }


def _extract_signals(entity: Entity) -> dict[str, Any]:
    """Pull identity signals from an entity's attributes."""
    attrs = entity.attrs
    signals: dict[str, Any] = {}

    # Email addresses
    emails: set[str] = set()
    for key in ("from", "requester", "email", "contact_email", "sender"):
        val = attrs.get(key)
        if val and isinstance(val, str) and "@" in val:
            emails.add(val.lower().strip())
    if emails:
        signals["emails"] = emails

    # Usernames (non-email identifiers)
    usernames: set[str] = set()
    for key in ("from", "requester", "username", "author", "assignee"):
        val = attrs.get(key)
        if val and isinstance(val, str) and "@" not in val:
            usernames.add(val.lower().strip())
    # GitHub assignees list
    for assignee in attrs.get("assignees", []):
        if isinstance(assignee, str):
            usernames.add(assignee.lower().strip())
    if usernames:
        signals["usernames"] = usernames

    # Name
    for key in ("contact_name", "sender_name", "name", "display_name"):
        val = attrs.get(key)
        if val and isinstance(val, str) and val.strip():
            signals["name"] = val.strip()
            break

    # Company / org
    for key in ("company", "organization", "org"):
        val = attrs.get(key)
        if val and isinstance(val, str) and val.strip():
            signals["company"] = val.strip()
            break

    return signals


def _normalize_name(name: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    name = name.lower().strip()
    name = re.sub(r"[^a-z0-9\s]", "", name)
    return re.sub(r"\s+", " ", name).strip()


def _email_local(email: str) -> str:
    """Extract local part of an email address."""
    return email.split("@")[0].lower()


def _email_domain(email: str) -> str:
    """Extract domain of an email address."""
    parts = email.split("@")
    return parts[1].lower() if len(parts) > 1 else ""


def _name_matches_username(name: str, username: str) -> bool:
    """
    Check if a name plausibly matches a username.

    Examples:
        "Sarah Chen" matches "sarahchen", "sarah-chen", "sarah.chen", "schen"
        "James Wilson" matches "jameswilson", "jwilson", "james_wilson"
    """
    if not name or not username:
        return False

    norm_name = _normalize_name(name)
    norm_user = re.sub(r"[^a-z0-9]", "", username.lower())
    name_parts = norm_name.split()

    if not name_parts:
        return False

    # Full name concatenated
    full_concat = "".join(name_parts)
    if full_concat == norm_user:
        return True

    # First + last initial (e.g., "schen" for "Sarah Chen")
    if len(name_parts) >= 2:
        fl_init = name_parts[0][0] + name_parts[-1]
        if fl_init == norm_user:
            return True
        # First initial + last
        first_init_last = name_parts[0] + name_parts[-1][0]
        if first_init_last == norm_user:
            return True

    # First name only
    if name_parts[0] == norm_user:
        return True

    # Username contains full first and last
    if len(name_parts) >= 2:
        if name_parts[0] in norm_user and name_parts[-1] in norm_user:
            return True

    return False


def _name_matches_email_local(name: str, email: str) -> bool:
    """Check if a name matches the local part of an email."""
    local = _email_local(email)
    return _name_matches_username(name, local)


class IdentityResolver:
    """
    Maintains a registry of resolved persons and matches incoming
    entities to known identities.

    Resolution priority:
    1. Exact email match (strongest signal)
    2. Exact username match (within same domain/adapter)
    3. Name + company match (fuzzy, requires both)
    4. Name + email-local match (cross-adapter link)
    """

    def __init__(self) -> None:
        self._persons: dict[str, Person] = {}  # person_id → Person
        self._email_index: dict[str, str] = {}  # email → person_id
        self._username_index: dict[str, str] = {}  # username → person_id
        self._next_id = 1

    def _new_person_id(self) -> str:
        pid = f"person_{self._next_id:04d}"
        self._next_id += 1
        return pid

    def resolve(self, entity: Entity) -> Person | None:
        """
        Resolve an entity to a Person. Returns None if the entity has
        no identity signals (e.g., it's a task or internal artifact).

        If a matching person exists, links the entity to it.
        If not, creates a new person record.
        """
        signals = _extract_signals(entity)
        if not signals.get("emails") and not signals.get("usernames") and not signals.get("name"):
            return None

        # Try to find an existing match
        match = self._find_match(signals)

        if match:
            # Update existing person with new signals
            match.entity_ids.add(entity.entity_id)
            if signals.get("emails"):
                for email in signals["emails"]:
                    match.emails.add(email)
                    self._email_index[email] = match.person_id
            if signals.get("usernames"):
                for username in signals["usernames"]:
                    match.usernames.add(username)
                    self._username_index[username] = match.person_id
            if signals.get("company"):
                match.companies.add(signals["company"])
            if signals.get("name") and not match.canonical_name:
                match.canonical_name = signals["name"]
            return match

        # Create new person
        person = Person(
            person_id=self._new_person_id(),
            canonical_name=signals.get("name"),
            emails=signals.get("emails", set()),
            usernames=signals.get("usernames", set()),
            companies={signals["company"]} if signals.get("company") else set(),
            entity_ids={entity.entity_id},
        )
        self._persons[person.person_id] = person
        for email in person.emails:
            self._email_index[email] = person.person_id
        for username in person.usernames:
            self._username_index[username] = person.person_id

        return person

    def _find_match(self, signals: dict[str, Any]) -> Person | None:
        """Find an existing person matching these signals."""
        candidates: list[tuple[Person, int]] = []  # (person, confidence)

        # 1. Exact email match (confidence: 100)
        for email in signals.get("emails", set()):
            pid = self._email_index.get(email)
            if pid and pid in self._persons:
                candidates.append((self._persons[pid], 100))

        # 2. Exact username match (confidence: 80)
        for username in signals.get("usernames", set()):
            pid = self._username_index.get(username)
            if pid and pid in self._persons:
                candidates.append((self._persons[pid], 80))

        # 3. Name-based cross-referencing (confidence: 60-70)
        name = signals.get("name")
        if name:
            for person in self._persons.values():
                # Name matches a known username
                for username in person.usernames:
                    if _name_matches_username(name, username):
                        candidates.append((person, 70))
                        break

                # Name matches the local part of a known email
                for email in person.emails:
                    if _name_matches_email_local(name, email):
                        # Boost if company also matches
                        company = signals.get("company")
                        if company and company in person.companies:
                            candidates.append((person, 70))
                        else:
                            candidates.append((person, 60))
                        break

        # 4. Username matches email local part of known person (confidence: 65)
        for username in signals.get("usernames", set()):
            for person in self._persons.values():
                for email in person.emails:
                    if username == _email_local(email):
                        candidates.append((person, 65))
                        break

        # 5. Known person's name matches incoming username (confidence: 60)
        for username in signals.get("usernames", set()):
            for person in self._persons.values():
                if person.canonical_name and _name_matches_username(person.canonical_name, username):
                    candidates.append((person, 60))

        # 6. Incoming name matches existing email local parts (confidence: 55)
        if name:
            for person in self._persons.values():
                for username in person.usernames:
                    if _name_matches_email_local(name, f"{username}@x.com"):
                        candidates.append((person, 55))
                        break

        if not candidates:
            return None

        # Return highest-confidence match
        candidates.sort(key=lambda x: -x[1])
        return candidates[0][0]

    def enrich_entity(self, entity: Entity) -> Entity:
        """
        Resolve the entity's identity and add person metadata to attrs.
        Returns the entity (mutated in place).
        """
        person = self.resolve(entity)
        if person:
            entity.attrs["_person_id"] = person.person_id
            entity.attrs["_person_name"] = person.canonical_name
            entity.attrs["_person_entities"] = sorted(person.entity_ids - {entity.entity_id})
            if person.companies:
                entity.attrs["_person_companies"] = sorted(person.companies)
        return entity

    def enrich_all(self, entities: list[Entity]) -> list[Entity]:
        """Resolve and enrich all entities."""
        for entity in entities:
            self.enrich_entity(entity)
        return entities

    @property
    def persons(self) -> dict[str, Person]:
        return self._persons

    def get_person(self, person_id: str) -> Person | None:
        return self._persons.get(person_id)

    def find_by_email(self, email: str) -> Person | None:
        pid = self._email_index.get(email.lower())
        return self._persons.get(pid) if pid else None

    def find_by_username(self, username: str) -> Person | None:
        pid = self._username_index.get(username.lower())
        return self._persons.get(pid) if pid else None

    def summary(self) -> str:
        lines = [f"Identity resolver: {len(self._persons)} person(s)"]
        for person in self._persons.values():
            parts = [f"  {person.person_id}"]
            if person.canonical_name:
                parts.append(f'"{person.canonical_name}"')
            if person.emails:
                parts.append(f"emails={sorted(person.emails)}")
            if person.usernames:
                parts.append(f"usernames={sorted(person.usernames)}")
            if person.companies:
                parts.append(f"companies={sorted(person.companies)}")
            parts.append(f"entities={sorted(person.entity_ids)}")
            lines.append(" ".join(parts))
        return "\n".join(lines)

    def to_dict(self) -> list[dict[str, Any]]:
        return [p.to_dict() for p in self._persons.values()]
