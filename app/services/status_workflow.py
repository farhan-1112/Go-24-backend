from typing import Optional, Set, Tuple

# Transition graph adhering to PRD section 11.8
ALLOWED_TRANSITIONS = {
    "submitted": {"under_review", "rejected"},
    "under_review": {"in_progress", "rejected", "forwarded"},
    "in_progress": {"resolved", "reopened", "rejected", "forwarded"},
    "resolved": {"closed", "reopened"},
    "reopened": {"under_review", "in_progress", "rejected"},
    "rejected": {"reopened"},
    "closed": {"reopened"},
    "forwarded": set(),
}

VALID_STATUSES: Set[str] = set(ALLOWED_TRANSITIONS.keys())


def validate_status_transition(
    current_status: str,
    next_status: str,
    note: Optional[str] = None,
    has_after_photo: bool = False,
) -> Tuple[bool, Optional[str]]:
    """Validates whether a proposed complaint status transition is permitted.

    Returns (is_valid, error_reason).
    """
    curr = current_status.lower().strip()
    nxt = next_status.lower().strip()

    if curr not in VALID_STATUSES:
        return False, f"Current status '{current_status}' is unknown"

    if nxt not in VALID_STATUSES:
        return False, f"Target status '{next_status}' is unknown"

    allowed = ALLOWED_TRANSITIONS.get(curr, set())
    if nxt not in allowed:
        return (
            False,
            f"Invalid transition from '{curr}' to '{nxt}'. Allowed targets: {', '.join(sorted(allowed)) or 'None'}",
        )

    # Rejection requires mandatory reason
    if nxt == "rejected" and (not note or not note.strip()):
        return False, "Status 'rejected' requires an explanatory note or reason"

    return True, None
