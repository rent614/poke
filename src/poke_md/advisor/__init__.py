"""Phase 4: real-time Ranked Match Advisor for Pokemon Champions Regulation M-D Singles.

Exports are resolved lazily (PEP 562) so ``python -m poke_md.advisor.ranked_advisor`` does not
pre-import the module it is about to execute (which would trigger a runpy RuntimeWarning).
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "ActionRecommendation",
    "PreviewRecommendation",
    "RankedMatchAdvisor",
    "format_preview_report",
    "format_turn_report",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import ranked_advisor

        return getattr(ranked_advisor, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + __all__)
