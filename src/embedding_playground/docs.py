"""Tiny shop/garage document bank for nearest-neighbor demos."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Doc:
    id: str
    text: str


# Fixed order — ranking tests depend on stable ids and text.
DOC_BANK: tuple[Doc, ...] = (
    Doc("brakes", "Bleed the brake lines until the fluid runs clear."),
    Doc("breaker", "Reset the breaker after the short clears."),
    Doc("radiator", "Tighten the radiator hose clamp before the next drive."),
    Doc("drain", "Snake the kitchen drain with a hanger, not a power auger."),
    Doc("tires", "Check tire pressure cold, before you roll out."),
    Doc("filter", "Swap the furnace filter every ninety days."),
    Doc("wiring", "Tape the wire nuts and tuck them into the box."),
    Doc("washer", "Top off the washer fluid before a dusty job site."),
    Doc("hinge", "A drop of oil quiets a squeaky door hinge."),
    Doc("wipers", "Worn wipers leave streaks across the windshield."),
)

DEFAULT_QUERY = "spongy brakes after a pad change — need to bleed the lines"
