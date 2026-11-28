"""The agent's one tool: create a support ticket.

Gemini reads the function name, the docstring, and the parameter names to decide
when and how to call this. Keep the docstring clear - it is the tool's manual.
"""

import json
import os
from datetime import datetime
from pathlib import Path

# Where tickets are stored. Override with the TICKETS_FILE env var so a Docker
# volume can keep them outside the container. Defaults to next to this file.
TICKETS_FILE = Path(os.environ.get("TICKETS_FILE", Path(__file__).parent / "tickets.json"))
VALID_PRIORITIES = ("low", "medium", "high")
VALID_CATEGORIES = ("database", "network", "login", "application", "other")
SERVICE_STATUSES = {"database": "degraded", "email": "operational", "api": "down"}


def _normalize_choice(value: str, allowed: tuple[str, ...], default: str) -> str:
    """Lowercase and validate an option against allowed values, falling back to default."""
    normalized = (value or "").strip().lower()
    return normalized if normalized in allowed else default


def list_tickets():
    """Read every saved ticket, newest last. Empty list if none exist yet."""
    if TICKETS_FILE.exists():
        tickets = json.loads(TICKETS_FILE.read_text(encoding="utf-8"))
        for ticket in tickets:
            if not ticket.get("category"):
                ticket["category"] = "other"
        return tickets
    return []


# Kept as an alias so older code/imports keep working.
_load_tickets = list_tickets


def create_ticket(
    title: str,
    description: str,
    priority: str = "medium",
    category: str = "other",
) -> dict:
    """Create a support ticket when the user reports a problem or error they are experiencing.

    Do NOT use this for pure status questions like "Is the database down?"; use check_service_status instead.

    Args:
        title: A short summary of the problem, e.g. "Database connection error".
        description: The full details of the problem in the user's words.
        priority: How urgent the issue is. One of "low", "medium", or "high".
        category: The problem area. You must pick one from this list based on the user's message:
            - "database": database connection, query, timeout, or data storage issues.
            - "network": Wi-Fi, VPN, DNS, firewall, or general connectivity issues.
            - "login": sign-in, password, SSO, MFA, or account access issues.
            - "application": app crashes, bugs, UI errors, or software malfunctions.
            - "other": any problem that does not fit the categories above.

    Returns:
        The saved ticket as a dictionary, including its new id.
    """
    priority = _normalize_choice(priority, VALID_PRIORITIES, "medium")
    category = _normalize_choice(category, VALID_CATEGORIES, "other")

    tickets = list_tickets()
    ticket = {
        "id": len(tickets) + 1,
        "title": title,
        "description": description,
        "priority": priority,
        "category": category,
        "status": "open",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    tickets.append(ticket)
    TICKETS_FILE.parent.mkdir(parents=True, exist_ok=True)
    TICKETS_FILE.write_text(json.dumps(tickets, indent=2), encoding="utf-8")
    return ticket


def check_service_status(service_name: str) -> dict:
    """Check the current operational status of an IT service when the user asks if a service is up, down, or degraded.

    Use this for status questions (e.g. "Is the database down?"), not for reporting broken functionality.

    Args:
        service_name: The name of the service to check, such as "database", "email", or "api".

    Returns:
        A dict with "service" and "status" ("operational", "degraded", "down", or "unknown").
    """
    key = (service_name or "").strip().lower()
    return {"service": key, "status": SERVICE_STATUSES.get(key, "unknown")}


TOOLS = {
    "create_ticket": create_ticket,
    "check_service_status": check_service_status,
}


def execute_tool(name: str, args: dict) -> dict:
    """Run a registered tool by name and return its dictionary result."""
    fn = TOOLS.get(name)
    if not fn:
        return {"error": f"Unknown tool: {name}"}
    return fn(**args)
