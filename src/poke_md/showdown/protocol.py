"""Showdown battle protocol parser for Singles (including 6-choose-3 & Mega Evolution)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

HAZARD_MAP = {
    "Stealth Rock": "stealth_rock",
    "Spikes": "spikes",
    "Toxic Spikes": "toxic_spikes",
    "Sticky Web": "sticky_web",
}

SCREEN_MAP = {
    "Reflect": "reflect",
    "Light Screen": "light_screen",
    "Aurora Veil": "aurora_veil",
    "Tailwind": "tailwind",
}


def normalize_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def parse_hp_condition(condition: str) -> tuple[float, Optional[str], bool]:
    """Parse Showdown HP/status string like '142/185 par' or '0 fnt' or '72/100'."""
    text = condition.strip()
    if not text:
        return 1.0, None, False
    parts = text.split()
    hp_part = parts[0]
    status = parts[1] if len(parts) > 1 else None
    if hp_part == "0" or status == "fnt":
        return 0.0, "fnt", True
    if "/" in hp_part:
        num_s, den_s = hp_part.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            frac = max(0.0, min(1.0, num / den)) if den > 0 else 0.0
            return frac, status, frac <= 0.0
        except ValueError:
            return 1.0, status, False
    return 1.0, status, False


def parse_species_from_details(details: str) -> str:
    """Extract species name from Showdown details string like 'Heatran, L50, M'."""
    return details.split(",")[0].strip()


@dataclass
class ObservedPokemon:
    """Publicly observed state of one Pokemon on either side."""

    species: str
    nickname: str = ""
    hp_frac: float = 1.0
    status: Optional[str] = None
    fainted: bool = False
    active: bool = False
    revealed_moves: list[str] = field(default_factory=list)
    revealed_item: Optional[str] = None
    revealed_ability: Optional[str] = None
    is_mega: bool = False
    boosts: dict[str, int] = field(
        default_factory=lambda: {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0}
    )

    def reset_boosts(self) -> None:
        for k in self.boosts:
            self.boosts[k] = 0


@dataclass
class SideState:
    """Publicly observed state of one player's side (p1 or p2)."""

    side_id: str  # "p1" or "p2"
    player_name: str = ""
    preview_species: list[str] = field(default_factory=list)
    team: dict[str, ObservedPokemon] = field(default_factory=dict)  # key: base/ident name
    active_key: Optional[str] = None
    mega_used: bool = False
    hazards: dict[str, int] = field(
        default_factory=lambda: {"stealth_rock": 0, "spikes": 0, "toxic_spikes": 0, "sticky_web": 0}
    )
    screens: dict[str, int] = field(
        default_factory=lambda: {"reflect": 0, "light_screen": 0, "aurora_veil": 0, "tailwind": 0}
    )

    @property
    def active_pokemon(self) -> Optional[ObservedPokemon]:
        if self.active_key is None:
            return None
        return self.team.get(self.active_key)

    def alive_count(self, team_size: int = 3) -> int:
        fainted = sum(1 for p in self.team.values() if p.fainted)
        return max(0, team_size - fainted)


@dataclass
class MoveOption:
    slot: int  # 1-based move index
    move_id: str
    move_name: str
    pp: int
    max_pp: int
    disabled: bool = False
    target: str = "normal"


@dataclass
class OwnPokemonSlot:
    slot: int  # 1-based team slot in Showdown request
    ident: str
    species: str
    hp_frac: float
    hp_current: int
    hp_max: int
    status: Optional[str]
    fainted: bool
    active: bool
    stats: dict[str, int]
    moves: list[str]
    ability: str
    item: str


@dataclass
class RequestState:
    """Parsed `|request|{...}` payload for one side."""

    rqid: int
    side_id: str
    wait: bool = False
    team_preview: bool = False
    max_team_size: int = 3
    force_switch: bool = False
    trapped: bool = False
    can_mega_evo: bool = False
    moves: list[MoveOption] = field(default_factory=list)
    party: list[OwnPokemonSlot] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def active_slot(self) -> Optional[OwnPokemonSlot]:
        for mon in self.party:
            if mon.active:
                return mon
        return None


def parse_request(raw_json: str | dict[str, Any]) -> RequestState:
    """Parse a Showdown `|request|` JSON object into a structured RequestState."""
    data = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    side = data.get("side", {})
    side_id = side.get("id", "p1")
    rqid = int(data.get("rqid", 0))
    wait = bool(data.get("wait", False))
    team_preview = bool(data.get("teamPreview", False))
    max_team_size = int(data.get("maxTeamSize", 3))

    force_switch_field = data.get("forceSwitch", False)
    force_switch = bool(force_switch_field[0]) if isinstance(force_switch_field, list) and force_switch_field else bool(force_switch_field)

    party: list[OwnPokemonSlot] = []
    for idx, mon in enumerate(side.get("pokemon", []), start=1):
        condition = mon.get("condition", "100/100")
        hp_frac, status, fainted = parse_hp_condition(condition)
        hp_cur, hp_max = 0, 100
        hp_token = condition.split()[0] if condition else "0"
        if "/" in hp_token:
            try:
                hp_cur_s, hp_max_s = hp_token.split("/", 1)
                hp_cur, hp_max = int(hp_cur_s), int(hp_max_s)
            except ValueError:
                pass
        party.append(
            OwnPokemonSlot(
                slot=idx,
                ident=mon.get("ident", ""),
                species=parse_species_from_details(mon.get("details", "")),
                hp_frac=hp_frac,
                hp_current=hp_cur,
                hp_max=hp_max,
                status=status,
                fainted=fainted,
                active=bool(mon.get("active", False)),
                stats={k: int(v) for k, v in mon.get("stats", {}).items()},
                moves=[str(m) for m in mon.get("moves", [])],
                ability=str(mon.get("ability") or mon.get("baseAbility") or ""),
                item=str(mon.get("item", "")),
            )
        )

    moves: list[MoveOption] = []
    trapped = False
    can_mega = False
    active_list = data.get("active")
    if isinstance(active_list, list) and active_list:
        act = active_list[0] or {}
        trapped = bool(act.get("trapped", False) or act.get("maybeTrapped", False))
        can_mega = bool(act.get("canMegaEvo", False))
        for m_idx, mv in enumerate(act.get("moves", []), start=1):
            moves.append(
                MoveOption(
                    slot=m_idx,
                    move_id=str(mv.get("id", normalize_id(mv.get("move", "")))),
                    move_name=str(mv.get("move", "")),
                    pp=int(mv.get("pp", 1)),
                    max_pp=int(mv.get("maxpp", 1)),
                    disabled=bool(mv.get("disabled", False)),
                    target=str(mv.get("target", "normal")),
                )
            )

    return RequestState(
        rqid=rqid,
        side_id=side_id,
        wait=wait,
        team_preview=team_preview,
        max_team_size=max_team_size,
        force_switch=force_switch,
        trapped=trapped,
        can_mega_evo=can_mega,
        moves=moves,
        party=party,
        raw=data,
    )


def extract_legal_actions(req: RequestState) -> list[str]:
    """Return all legal Showdown choice strings for a non-team-preview request."""
    if req.wait or req.team_preview:
        return []

    switch_actions = [
        f"switch {mon.slot}"
        for mon in req.party
        if not mon.active and not mon.fainted
    ]
    if req.force_switch:
        return switch_actions if switch_actions else ["pass"]

    actions: list[str] = []
    for mv in req.moves:
        if not mv.disabled and mv.pp > 0:
            actions.append(f"move {mv.slot}")
            if req.can_mega_evo:
                actions.append(f"move {mv.slot} mega")

    if not actions and req.moves:
        # Struggle / fallback if all moves appear disabled
        actions.append("move 1")

    if not req.trapped:
        actions.extend(switch_actions)

    return actions if actions else ["default"]


@dataclass
class BattleState:
    """Maintains public battle state by ingesting Showdown protocol lines."""

    format_id: str = ""
    turn: int = 0
    weather: Optional[str] = None
    terrain: Optional[str] = None
    trick_room: bool = False
    team_size: int = 3
    winner: Optional[str] = None
    ended: bool = False
    sides: dict[str, SideState] = field(
        default_factory=lambda: {"p1": SideState("p1"), "p2": SideState("p2")}
    )
    last_requests: dict[str, RequestState] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)

    def get_side(self, side_id: str) -> SideState:
        return self.sides[side_id]

    def get_opponent_side(self, side_id: str) -> SideState:
        return self.sides["p2" if side_id == "p1" else "p1"]

    def _resolve_pokemon(self, ident: str, details: Optional[str] = None) -> tuple[SideState, ObservedPokemon, str]:
        # ident example: "p1a: Heatran" or "p2a: Garchomp"
        side_id = "p1" if ident.startswith("p1") else "p2"
        nickname = ident.split(": ", 1)[1].strip() if ": " in ident else ident
        side = self.sides[side_id]
        species = parse_species_from_details(details) if details else nickname

        # Prefer existing entry matched by nickname or species
        key = nickname
        if key not in side.team:
            # Check if species already exists under another nickname/key
            for existing_key, mon in side.team.items():
                if normalize_id(mon.species) == normalize_id(species) and not details:
                    key = existing_key
                    break
        if key not in side.team:
            side.team[key] = ObservedPokemon(species=species, nickname=nickname)
        elif details:
            side.team[key].species = species
        return side, side.team[key], key

    def ingest_line(self, line: str) -> None:
        """Process a single Showdown protocol line (e.g. `|move|p1a: Heatran|Magma Storm|p2a: ...`)."""
        if not line or not line.startswith("|"):
            return
        self.log.append(line)
        parts = line.split("|")
        if len(parts) < 2:
            return
        tag = parts[1]

        if tag == "player" and len(parts) >= 4:
            side_id = parts[2]
            if side_id in self.sides:
                self.sides[side_id].player_name = parts[3]

        elif tag == "teamsize" and len(parts) >= 4:
            # In 6->3, Showdown sends teamsize 6 initially and teampreview 3 later
            pass

        elif tag == "teampreview" and len(parts) >= 3:
            try:
                self.team_size = int(parts[2])
            except ValueError:
                self.team_size = 3

        elif tag == "poke" and len(parts) >= 4:
            side_id = parts[2]
            if side_id in self.sides:
                sp = parse_species_from_details(parts[3])
                self.sides[side_id].preview_species.append(sp)

        elif tag == "turn" and len(parts) >= 3:
            try:
                self.turn = int(parts[2])
            except ValueError:
                pass

        elif tag in ("switch", "drag", "replace") and len(parts) >= 5:
            side, mon, key = self._resolve_pokemon(parts[2], parts[3])
            if side.active_key and side.active_key in side.team and side.active_key != key:
                prev = side.team[side.active_key]
                prev.active = False
                prev.reset_boosts()
            hp_frac, status, fainted = parse_hp_condition(parts[4])
            mon.hp_frac = hp_frac
            mon.status = status
            mon.fainted = fainted
            mon.active = True
            side.active_key = key

        elif tag == "detailschange" and len(parts) >= 4:
            side, mon, _ = self._resolve_pokemon(parts[2], parts[3])
            if "-Mega" in mon.species:
                if not mon.is_mega:
                    # The pre-Mega ability (e.g. Intimidate) is gone; Showdown sends
                    # `detailschange` before `-mega` and any post-Mega `-ability`.
                    mon.revealed_ability = None
                mon.is_mega = True
                side.mega_used = True

        elif tag == "-mega" and len(parts) >= 4:
            side, mon, _ = self._resolve_pokemon(parts[2])
            if not mon.is_mega:
                mon.revealed_ability = None
            mon.is_mega = True
            side.mega_used = True
            if len(parts) >= 5 and parts[4]:
                mon.revealed_item = parts[4]

        elif tag == "move" and len(parts) >= 4:
            _, mon, _ = self._resolve_pokemon(parts[2])
            move_name = parts[3]
            if move_name and move_name not in mon.revealed_moves:
                mon.revealed_moves.append(move_name)

        elif tag in ("-damage", "-heal", "-sethp") and len(parts) >= 4:
            _, mon, _ = self._resolve_pokemon(parts[2])
            hp_frac, status, fainted = parse_hp_condition(parts[3])
            mon.hp_frac = hp_frac
            if status is not None or fainted:
                mon.status = status
            mon.fainted = fainted
            self._parse_from_tags(parts[4:], mon)

        elif tag == "faint" and len(parts) >= 3:
            _, mon, _ = self._resolve_pokemon(parts[2])
            mon.hp_frac = 0.0
            mon.status = "fnt"
            mon.fainted = True

        elif tag == "-status" and len(parts) >= 4:
            _, mon, _ = self._resolve_pokemon(parts[2])
            mon.status = parts[3]

        elif tag == "-curestatus" and len(parts) >= 4:
            _, mon, _ = self._resolve_pokemon(parts[2])
            mon.status = None

        elif tag == "-boost" and len(parts) >= 5:
            _, mon, _ = self._resolve_pokemon(parts[2])
            stat = parts[3]
            try:
                amt = int(parts[4])
                if stat in mon.boosts:
                    mon.boosts[stat] = max(-6, min(6, mon.boosts[stat] + amt))
            except ValueError:
                pass

        elif tag == "-unboost" and len(parts) >= 5:
            _, mon, _ = self._resolve_pokemon(parts[2])
            stat = parts[3]
            try:
                amt = int(parts[4])
                if stat in mon.boosts:
                    mon.boosts[stat] = max(-6, min(6, mon.boosts[stat] - amt))
            except ValueError:
                pass

        elif tag == "-clearboost" and len(parts) >= 3:
            _, mon, _ = self._resolve_pokemon(parts[2])
            mon.reset_boosts()

        elif tag == "-clearallboost":
            for side in self.sides.values():
                for mon in side.team.values():
                    mon.reset_boosts()

        elif tag == "-item" and len(parts) >= 4:
            _, mon, _ = self._resolve_pokemon(parts[2])
            mon.revealed_item = parts[3]

        elif tag == "-enditem" and len(parts) >= 4:
            _, mon, _ = self._resolve_pokemon(parts[2])
            mon.revealed_item = parts[3]

        elif tag == "-ability" and len(parts) >= 4:
            _, mon, _ = self._resolve_pokemon(parts[2])
            mon.revealed_ability = parts[3]

        elif tag == "-weather" and len(parts) >= 3:
            w = parts[2]
            self.weather = None if w == "none" else w

        elif tag == "-fieldstart" and len(parts) >= 3:
            effect = parts[2].replace("move: ", "")
            if "Terrain" in effect:
                self.terrain = effect
            elif "Trick Room" in effect:
                self.trick_room = True

        elif tag == "-fieldend" and len(parts) >= 3:
            effect = parts[2].replace("move: ", "")
            if "Terrain" in effect and self.terrain == effect:
                self.terrain = None
            elif "Trick Room" in effect:
                self.trick_room = False

        elif tag == "-sidestart" and len(parts) >= 4:
            side_id = "p1" if parts[2].startswith("p1") else "p2"
            effect = parts[3].replace("move: ", "")
            side = self.sides[side_id]
            if effect in HAZARD_MAP:
                hkey = HAZARD_MAP[effect]
                max_layers = 3 if hkey == "spikes" else (2 if hkey == "toxic_spikes" else 1)
                side.hazards[hkey] = min(max_layers, side.hazards[hkey] + 1)
            elif effect in SCREEN_MAP:
                side.screens[SCREEN_MAP[effect]] = 1

        elif tag == "-sideend" and len(parts) >= 4:
            side_id = "p1" if parts[2].startswith("p1") else "p2"
            effect = parts[3].replace("move: ", "")
            side = self.sides[side_id]
            if effect in HAZARD_MAP:
                side.hazards[HAZARD_MAP[effect]] = 0
            elif effect in SCREEN_MAP:
                side.screens[SCREEN_MAP[effect]] = 0

        elif tag == "win" and len(parts) >= 3:
            self.winner = parts[2]
            self.ended = True

        elif tag == "tie":
            self.winner = None
            self.ended = True

    @staticmethod
    def _parse_from_tags(extra_parts: list[str], mon: ObservedPokemon) -> None:
        for part in extra_parts:
            if part.startswith("[from] item: "):
                mon.revealed_item = part[len("[from] item: "):].strip()
            elif part.startswith("[from] ability: "):
                mon.revealed_ability = part[len("[from] ability: "):].strip()
