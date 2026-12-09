"""Showdown CLI bridge and battle protocol parser."""

from __future__ import annotations

from .bridge import BattleResult, ShowdownBridge
from .protocol import (
    BattleState,
    MoveOption,
    ObservedPokemon,
    RequestState,
    SideState,
    extract_legal_actions,
    parse_request,
)

__all__ = [
    "BattleResult",
    "BattleState",
    "MoveOption",
    "ObservedPokemon",
    "RequestState",
    "ShowdownBridge",
    "SideState",
    "extract_legal_actions",
    "parse_request",
]
