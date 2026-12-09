"""Pokemon sets, teams, Showdown paste I/O and Regulation M-D validation."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

from .sp import (
    MAX_EV_PER_STAT,
    MAX_SP_PER_STAT,
    MAX_TOTAL_SP,
    NATURE_MODIFIERS,
    SHOWDOWN_STAT_LABELS,
    STATS,
    ev_to_sp,
    sp_to_ev,
    validate_sp_spread,
)

REG_MD_TEAM_SIZE = 6
REG_MD_LEVEL = 50
MAX_MOVES = 4

_LABEL_TO_STAT = {label.lower(): stat for stat, label in SHOWDOWN_STAT_LABELS.items()}
_MEGA_STONE_RE = re.compile(r"ite( [XYZ])?$")
_NOT_MEGA_STONES = {"eviolite"}

# Species whose base name itself contains a hyphen (must not be split).
_HYPHENATED_SPECIES = (
    "ho-oh", "porygon-z", "jangmo-o", "hakamo-o", "kommo-o",
    "chi-yu", "chien-pao", "ting-lu", "wo-chien", "nidoran-f", "nidoran-m",
)


def base_species(species: str) -> str:
    """Normalize a species/forme name to its base species id for the Species Clause.

    e.g. ``"Rotom-Wash" -> "rotom"``, ``"Latios-Mega" -> "latios"``, ``"Ho-Oh" -> "ho-oh"``.
    """
    name = " ".join(str(species).split()).lower()
    for hyphenated in _HYPHENATED_SPECIES:
        if name == hyphenated or name.startswith(hyphenated + "-"):
            return hyphenated
    return name.split("-", 1)[0].strip()


def _parse_stat_line(text: str) -> Dict[str, int]:
    """Parse ``"252 Atk / 4 SpD / 252 Spe"`` into ``{"atk": 252, ...}``."""
    result: Dict[str, int] = {}
    for chunk in text.split("/"):
        parts = chunk.strip().split()
        if len(parts) != 2:
            continue
        value, label = parts
        stat = _LABEL_TO_STAT.get(label.lower())
        if stat is None:
            continue
        try:
            result[stat] = int(value)
        except ValueError:
            continue
    return result


def _format_stat_line(values: Dict[str, int], skip_value: int) -> str:
    return " / ".join(
        f"{values[stat]} {SHOWDOWN_STAT_LABELS[stat]}"
        for stat in STATS
        if stat in values and values[stat] != skip_value
    )


@dataclass
class PokemonSet:
    species: str
    item: str = ""
    ability: str = ""
    moves: List[str] = field(default_factory=list)
    nature: str = "Hardy"
    sp: Dict[str, int] = field(default_factory=dict)
    ivs: Dict[str, int] = field(default_factory=dict)
    level: int = 50
    nickname: str = ""
    gender: str = ""
    role_tags: List[str] = field(default_factory=list)
    types: List[str] = field(default_factory=list)
    base_stats: Dict[str, int] = field(default_factory=dict)
    set_id: str = ""
    is_curated: bool = False

    # ------------------------------------------------------------------ helpers
    def is_mega_stone_holder(self) -> bool:
        item = (self.item or "").strip()
        if not item or item.lower() in _NOT_MEGA_STONES:
            return False
        return bool(_MEGA_STONE_RE.search(item))

    def ev_spread(self) -> Dict[str, int]:
        return {stat: sp_to_ev(int(self.sp.get(stat, 0))) for stat in STATS}

    # ------------------------------------------------------------ serialization
    def to_showdown_paste(
        self,
        include_sp_comment: bool = False,
        use_champions_sp: bool = True,
    ) -> str:
        lines: List[str] = []
        if include_sp_comment and any(self.sp.get(s, 0) for s in STATS):
            lines.append("# SP: " + _format_stat_line(
                {s: int(self.sp.get(s, 0)) for s in STATS}, skip_value=0))

        head = self.species
        if self.nickname and self.nickname != self.species:
            head = f"{self.nickname} ({self.species})"
        if self.gender in ("M", "F"):
            head += f" ({self.gender})"
        if self.item:
            head += f" @ {self.item}"
        lines.append(head)

        if self.ability:
            lines.append(f"Ability: {self.ability}")
        lines.append(f"Level: {self.level}")
        if use_champions_sp:
            spread = {s: int(self.sp.get(s, 0)) for s in STATS}
        else:
            spread = self.ev_spread()
        ev_line = _format_stat_line(spread, skip_value=0)
        if ev_line:
            lines.append(f"EVs: {ev_line}")
        if self.nature:
            lines.append(f"{self.nature} Nature")
        iv_line = _format_stat_line({s: int(v) for s, v in self.ivs.items()}, skip_value=31)
        if iv_line:
            lines.append(f"IVs: {iv_line}")
        for move in self.moves:
            lines.append(f"- {move}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "set_id": self.set_id,
            "species": self.species,
            "nickname": self.nickname,
            "gender": self.gender,
            "item": self.item,
            "ability": self.ability,
            "nature": self.nature,
            "level": self.level,
            "moves": list(self.moves),
            "sp": dict(self.sp),
            "ivs": dict(self.ivs),
            "types": list(self.types),
            "base_stats": dict(self.base_stats),
            "role_tags": list(self.role_tags),
            "is_curated": self.is_curated,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PokemonSet":
        known = {f.name for f in fields(cls)}
        kwargs = {k: copy.deepcopy(v) for k, v in data.items() if k in known}
        if "species" not in kwargs:
            raise ValueError("PokemonSet dict requires 'species'")
        if "sp" not in kwargs and isinstance(data.get("evs"), dict):
            kwargs["sp"] = {
                s: ev_to_sp(min(MAX_EV_PER_STAT, int(v)))
                for s, v in data["evs"].items() if s in STATS
            }
        kwargs.setdefault("nature", "Hardy")
        kwargs["level"] = int(kwargs.get("level", REG_MD_LEVEL))
        return cls(**kwargs)

    @classmethod
    def from_showdown_paste(cls, text: str) -> "PokemonSet":
        raw_lines = [ln.strip() for ln in text.strip().splitlines()]
        lines = [ln for ln in raw_lines if ln]
        sp_from_comment: Dict[str, int] = {}
        content: List[str] = []
        for ln in lines:
            if ln.startswith("#"):
                m = re.match(r"#\s*SPs?\s*:\s*(.*)$", ln, flags=re.IGNORECASE)
                if m:
                    sp_from_comment = _parse_stat_line(m.group(1))
                continue
            content.append(ln)
        if not content:
            raise ValueError("Empty Showdown paste")

        head = content[0]
        item = ""
        if " @ " in head:
            head, item = head.split(" @ ", 1)
            item = item.strip()
        head = head.strip()
        gender = ""
        m = re.search(r"\s\((M|F)\)$", head)
        if m:
            gender = m.group(1)
            head = head[: m.start()].strip()
        nickname = ""
        species = head
        m = re.match(r"^(.*\S)\s+\(([^()]+)\)$", head)
        if m:
            nickname, species = m.group(1).strip(), m.group(2).strip()

        pset = cls(species=species, item=item, gender=gender, nickname=nickname)
        evs: Dict[str, int] = {}
        for ln in content[1:]:
            lower = ln.lower()
            if ln.startswith("-"):
                move = ln[1:].strip()
                if move:
                    pset.moves.append(move)
            elif lower.startswith("ability:"):
                pset.ability = ln.split(":", 1)[1].strip()
            elif lower.startswith("level:"):
                pset.level = int(ln.split(":", 1)[1].strip())
            elif lower.startswith("evs:"):
                evs = _parse_stat_line(ln.split(":", 1)[1])
            elif lower.startswith("ivs:"):
                pset.ivs = _parse_stat_line(ln.split(":", 1)[1])
            elif lower.endswith(" nature"):
                pset.nature = ln[: -len(" nature")].strip().title()
            # Other lines (Tera Type, Shiny, Happiness, ...) are ignored.

        if sp_from_comment:
            pset.sp = sp_from_comment
        elif evs:
            # Showdown's Champions mod writes direct SP values (0..32, total <= 66) in the EVs line.
            # Main-series pastes use 0..252 EVs; auto-detect and convert those via ev_to_sp.
            if max(evs.values()) <= MAX_SP_PER_STAT and sum(evs.values()) <= MAX_TOTAL_SP:
                pset.sp = {s: v for s, v in evs.items() if v}
            else:
                pset.sp = {s: ev_to_sp(min(MAX_EV_PER_STAT, v)) for s, v in evs.items() if v}
        return pset

    # ---------------------------------------------------------------- validation
    def validate(self) -> List[str]:
        label = self.species or "<unknown>"
        errors: List[str] = []
        if not self.species:
            errors.append("Pokemon has no species")
        if self.level != REG_MD_LEVEL:
            errors.append(f"{label}: level must be {REG_MD_LEVEL}, got {self.level}")
        moves = [m for m in self.moves if m]
        if not 1 <= len(moves) <= MAX_MOVES:
            errors.append(f"{label}: must have 1..{MAX_MOVES} moves, got {len(moves)}")
        if len({m.strip().lower() for m in moves}) != len(moves):
            errors.append(f"{label}: duplicate moves {moves}")
        if self.nature and self.nature.title() not in NATURE_MODIFIERS:
            errors.append(f"{label}: unknown nature '{self.nature}'")
        errors.extend(f"{label}: {e}" for e in validate_sp_spread(self.sp))
        return errors


@dataclass
class Team:
    name: str
    pokemon: List[PokemonSet]
    archetype: str = ""
    notes: str = ""

    def to_showdown_paste(self) -> str:
        return "\n\n".join(p.to_showdown_paste() for p in self.pokemon) + "\n"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "archetype": self.archetype,
            "notes": self.notes,
            "pokemon": [p.to_dict() for p in self.pokemon],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Team":
        pokemon = [
            p if isinstance(p, PokemonSet) else PokemonSet.from_dict(p)
            for p in data.get("pokemon", [])
        ]
        return cls(
            name=data.get("name", "Unnamed"),
            pokemon=pokemon,
            archetype=data.get("archetype", ""),
            notes=data.get("notes", ""),
        )

    @classmethod
    def from_showdown_paste(cls, text: str, name: str = "Unnamed") -> "Team":
        blocks: List[str] = []
        current: List[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("===") and stripped.endswith("==="):
                if name == "Unnamed":
                    header = stripped.strip("=").strip()
                    header = re.sub(r"^\[[^\]]*\]\s*", "", header)
                    if header:
                        name = header
                continue
            if not stripped:
                if current:
                    blocks.append("\n".join(current))
                    current = []
                continue
            current.append(stripped)
        if current:
            blocks.append("\n".join(current))
        pokemon = [
            PokemonSet.from_showdown_paste(b)
            for b in blocks
            if any(not ln.startswith("#") for ln in b.splitlines())
        ]
        return cls(name=name, pokemon=pokemon)

    def validate_reg_md(self) -> List[str]:
        errors: List[str] = []
        if len(self.pokemon) != REG_MD_TEAM_SIZE:
            errors.append(
                f"Team must have exactly {REG_MD_TEAM_SIZE} Pokemon, got {len(self.pokemon)}"
            )
        seen_species: Dict[str, str] = {}
        seen_items: Dict[str, str] = {}
        for p in self.pokemon:
            base = base_species(p.species)
            if base in seen_species:
                errors.append(
                    f"Duplicate species: {p.species} (same as {seen_species[base]})"
                )
            else:
                seen_species[base] = p.species
            item_key = (p.item or "").strip().lower()
            if item_key:
                if item_key in seen_items:
                    errors.append(
                        f"Duplicate item: {p.item} on {p.species} and {seen_items[item_key]}"
                    )
                else:
                    seen_items[item_key] = p.species
            errors.extend(p.validate())
        return errors

    def is_valid_reg_md(self) -> bool:
        return not self.validate_reg_md()

    def mega_stone_holders(self) -> List[PokemonSet]:
        return [p for p in self.pokemon if p.is_mega_stone_holder()]


def load_meta_pool(path: Union[str, Path]) -> Tuple[List[PokemonSet], List[Team]]:
    """Load ``candidate_sets`` and ``benchmark_teams`` from a meta pool JSON file.

    Team members may be full set dicts or ``set_id`` strings referencing a candidate set.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    candidates = [PokemonSet.from_dict(d) for d in data.get("candidate_sets", [])]
    by_id = {c.set_id: c for c in candidates if c.set_id}
    teams: List[Team] = []
    for tdata in data.get("benchmark_teams", []):
        members: List[PokemonSet] = []
        for entry in tdata.get("pokemon", []):
            if isinstance(entry, str):
                if entry not in by_id:
                    raise KeyError(f"Unknown set_id '{entry}' in team '{tdata.get('name')}'")
                members.append(copy.deepcopy(by_id[entry]))
            else:
                members.append(PokemonSet.from_dict(entry))
        teams.append(Team(
            name=tdata.get("name", "Unnamed"),
            pokemon=members,
            archetype=tdata.get("archetype", ""),
            notes=tdata.get("notes", ""),
        ))
    return candidates, teams


def save_team_paste(team: Team, path: Union[str, Path]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(team.to_showdown_paste(), encoding="utf-8")


def load_species_pools(path: Union[str, Path]) -> Dict[str, Dict[str, List[str]]]:
    """Load per-species viable move/item/nature pools from a pool JSON file.

    Returns ``data["species_pools"]`` keyed by normalized species id
    (e.g. ``"heatran"``, ``"rotomwash"``), each with ``viable_moves``,
    ``viable_items`` and ``viable_natures`` lists. Returns ``{}`` if the key is absent.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    pools = data.get("species_pools", {}) if isinstance(data, dict) else {}
    return pools if isinstance(pools, dict) else {}
