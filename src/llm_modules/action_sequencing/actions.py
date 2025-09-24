"""Shared action constants for the Action Sequencing modules."""
from typing import Set

ACTIONS: Set[str] = {
    "WALK",
    "OPEN",
    "CLOSE",
    "GRAB",
    "PUTIN",
    "PUTBACK",
    "SWITCHON",
    "SWITCHOFF",
}

__all__ = ["ACTIONS"]
