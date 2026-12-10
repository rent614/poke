"""Opponent belief-state tracker and lightweight competitive move database."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, Sequence

from poke_md.showdown.protocol import ObservedPokemon, normalize_id

if TYPE_CHECKING:
    from poke_md.mechanics.team import PokemonSet


@dataclass(frozen=True)
class MoveInfo:
    name: str
    move_type: str
    category: str  # "Physical", "Special", "Status"
    base_power: int
    accuracy: float = 1.0
    priority: int = 0
    tag: str = ""  # "setup", "hazard", "recovery", "pivot", "status", "protect", "screen"


# Curated competitive moves frequently seen in Champions Regulation M-D Singles
_RAW_MOVES: list[tuple[str, str, str, int, float, int, str]] = [
    # Fire
    ("Magma Storm", "Fire", "Special", 100, 0.75, 0, ""),
    ("Lava Plume", "Fire", "Special", 80, 1.0, 0, ""),
    ("Flamethrower", "Fire", "Special", 90, 1.0, 0, ""),
    ("Fire Blast", "Fire", "Special", 110, 0.85, 0, ""),
    ("Overheat", "Fire", "Special", 130, 0.9, 0, ""),
    ("Heat Wave", "Fire", "Special", 95, 0.9, 0, ""),
    ("Flare Blitz", "Fire", "Physical", 120, 1.0, 0, ""),
    ("Fire Punch", "Fire", "Physical", 75, 1.0, 0, ""),
    ("Fire Fang", "Fire", "Physical", 65, 0.95, 0, ""),
    ("Will-O-Wisp", "Fire", "Status", 0, 0.85, 0, "status"),
    ("Mystical Fire", "Fire", "Special", 75, 1.0, 0, ""),
    # Water
    ("Surf", "Water", "Special", 90, 1.0, 0, ""),
    ("Hydro Pump", "Water", "Special", 110, 0.8, 0, ""),
    ("Scald", "Water", "Special", 80, 1.0, 0, ""),
    ("Sparkling Aria", "Water", "Special", 90, 1.0, 0, ""),
    ("Water Shuriken", "Water", "Special", 75, 1.0, 1, ""),
    ("Wave Crash", "Water", "Physical", 120, 1.0, 0, ""),
    ("Liquidation", "Water", "Physical", 85, 1.0, 0, ""),
    ("Aqua Jet", "Water", "Physical", 40, 1.0, 1, ""),
    ("Flip Turn", "Water", "Physical", 60, 1.0, 0, "pivot"),
    ("Chilling Water", "Water", "Special", 50, 1.0, 0, ""),
    # Grass
    ("Grassy Glide", "Grass", "Physical", 55, 1.0, 0, ""),  # +1 only in Grassy Terrain (grounded)
    ("Wood Hammer", "Grass", "Physical", 120, 1.0, 0, ""),
    ("Energy Ball", "Grass", "Special", 90, 1.0, 0, ""),
    ("Giga Drain", "Grass", "Special", 75, 1.0, 0, ""),
    ("Leaf Storm", "Grass", "Special", 130, 0.9, 0, ""),
    ("Leech Seed", "Grass", "Status", 0, 0.9, 0, "status"),
    ("Spore", "Grass", "Status", 0, 1.0, 0, "status"),
    # Electric
    ("Thunderbolt", "Electric", "Special", 90, 1.0, 0, ""),
    ("Thunder", "Electric", "Special", 110, 0.7, 0, ""),
    ("Volt Switch", "Electric", "Special", 70, 1.0, 0, "pivot"),
    ("Electro Shot", "Electric", "Special", 130, 1.0, 0, ""),
    ("Thunder Cage", "Electric", "Special", 80, 0.9, 0, ""),
    ("Thunder Wave", "Electric", "Status", 0, 0.9, 0, "status"),
    ("Wild Charge", "Electric", "Physical", 90, 1.0, 0, ""),
    ("Discharge", "Electric", "Special", 80, 1.0, 0, ""),
    # Ice
    ("Ice Beam", "Ice", "Special", 90, 1.0, 0, ""),
    ("Blizzard", "Ice", "Special", 110, 0.7, 0, ""),
    ("Freeze-Dry", "Ice", "Special", 70, 1.0, 0, ""),
    ("Ice Spinner", "Ice", "Physical", 80, 1.0, 0, ""),
    ("Ice Shard", "Ice", "Physical", 40, 1.0, 1, ""),
    ("Icicle Crash", "Ice", "Physical", 85, 0.9, 0, ""),
    ("Avalanche", "Ice", "Physical", 60, 1.0, -4, ""),
    ("Aurora Veil", "Ice", "Status", 0, 1.0, 0, "screen"),
    # Fighting
    ("Close Combat", "Fighting", "Physical", 120, 1.0, 0, ""),
    ("Body Press", "Fighting", "Physical", 80, 1.0, 0, ""),
    ("Drain Punch", "Fighting", "Physical", 75, 1.0, 0, ""),
    ("Mach Punch", "Fighting", "Physical", 40, 1.0, 1, ""),
    ("Focus Blast", "Fighting", "Special", 120, 0.7, 0, ""),
    ("Aura Sphere", "Fighting", "Special", 80, 1.0, 0, ""),
    ("Low Kick", "Fighting", "Physical", 80, 1.0, 0, ""),
    ("Bulk Up", "Fighting", "Status", 0, 1.0, 0, "setup"),
    # Poison
    ("Sludge Bomb", "Poison", "Special", 90, 1.0, 0, ""),
    ("Sludge Wave", "Poison", "Special", 95, 1.0, 0, ""),
    ("Gunk Shot", "Poison", "Physical", 120, 0.8, 0, ""),
    ("Toxic", "Poison", "Status", 0, 0.9, 0, "status"),
    ("Toxic Spikes", "Poison", "Status", 0, 1.0, 0, "hazard"),
    # Ground
    ("Earthquake", "Ground", "Physical", 100, 1.0, 0, ""),
    ("Earth Power", "Ground", "Special", 90, 1.0, 0, ""),
    ("High Horsepower", "Ground", "Physical", 95, 0.95, 0, ""),
    ("Stomping Tantrum", "Ground", "Physical", 75, 1.0, 0, ""),
    ("Spikes", "Ground", "Status", 0, 1.0, 0, "hazard"),
    ("Bulldoze", "Ground", "Physical", 60, 1.0, 0, ""),
    # Flying
    ("Brave Bird", "Flying", "Physical", 120, 1.0, 0, ""),
    ("Hurricane", "Flying", "Special", 110, 0.7, 0, ""),
    ("Air Slash", "Flying", "Special", 75, 0.95, 0, ""),
    ("Roost", "Flying", "Status", 0, 1.0, 0, "recovery"),
    ("Defog", "Flying", "Status", 0, 1.0, 0, "hazard"),
    ("Tailwind", "Flying", "Status", 0, 1.0, 0, "screen"),
    # Psychic
    ("Psychic", "Psychic", "Special", 90, 1.0, 0, ""),
    ("Psyshock", "Psychic", "Special", 80, 1.0, 0, ""),
    ("Luster Purge", "Psychic", "Special", 95, 1.0, 0, ""),
    ("Mist Ball", "Psychic", "Special", 95, 1.0, 0, ""),
    ("Psychic Noise", "Psychic", "Special", 75, 1.0, 0, ""),
    ("Calm Mind", "Psychic", "Status", 0, 1.0, 0, "setup"),
    ("Light Screen", "Psychic", "Status", 0, 1.0, 0, "screen"),
    ("Reflect", "Psychic", "Status", 0, 1.0, 0, "screen"),
    ("Trick", "Psychic", "Status", 0, 1.0, 0, "status"),
    ("Trick Room", "Psychic", "Status", 0, 1.0, -7, "screen"),
    ("Rest", "Psychic", "Status", 0, 1.0, 0, "recovery"),
    ("Agility", "Psychic", "Status", 0, 1.0, 0, "setup"),
    # Bug
    ("First Impression", "Bug", "Physical", 90, 1.0, 2, ""),
    ("U-turn", "Bug", "Physical", 70, 1.0, 0, "pivot"),
    ("Leech Life", "Bug", "Physical", 80, 1.0, 0, ""),
    ("X-Scissor", "Bug", "Physical", 80, 1.0, 0, ""),
    ("Bug Buzz", "Bug", "Special", 90, 1.0, 0, ""),
    ("Quiver Dance", "Bug", "Status", 0, 1.0, 0, "setup"),
    ("Sticky Web", "Bug", "Status", 0, 1.0, 0, "hazard"),
    # Rock
    ("Stone Edge", "Rock", "Physical", 100, 0.8, 0, ""),
    ("Rock Slide", "Rock", "Physical", 75, 0.9, 0, ""),
    ("Rock Tomb", "Rock", "Physical", 60, 0.95, 0, ""),
    ("Power Gem", "Rock", "Special", 80, 1.0, 0, ""),
    ("Stealth Rock", "Rock", "Status", 0, 1.0, 0, "hazard"),
    # Ghost
    ("Shadow Ball", "Ghost", "Special", 80, 1.0, 0, ""),
    ("Shadow Claw", "Ghost", "Physical", 70, 1.0, 0, ""),
    ("Shadow Sneak", "Ghost", "Physical", 40, 1.0, 1, ""),
    ("Last Respects", "Ghost", "Physical", 100, 1.0, 0, ""),
    ("Poltergeist", "Ghost", "Physical", 110, 0.9, 0, ""),
    ("Hex", "Ghost", "Special", 65, 1.0, 0, ""),
    ("Curse", "Ghost", "Status", 0, 1.0, 0, "setup"),
    # Dragon
    ("Draco Meteor", "Dragon", "Special", 130, 0.9, 0, ""),
    ("Dragon Pulse", "Dragon", "Special", 85, 1.0, 0, ""),
    ("Dragon Energy", "Dragon", "Special", 140, 1.0, 0, ""),
    ("Outrage", "Dragon", "Physical", 120, 1.0, 0, ""),
    ("Dragon Claw", "Dragon", "Physical", 80, 1.0, 0, ""),
    ("Scale Shot", "Dragon", "Physical", 75, 0.9, 0, ""),
    ("Dragon Tail", "Dragon", "Physical", 60, 0.9, -6, ""),
    ("Dragon Dance", "Dragon", "Status", 0, 1.0, 0, "setup"),
    # Dark
    ("Dark Pulse", "Dark", "Special", 80, 1.0, 0, ""),
    ("Knock Off", "Dark", "Physical", 95, 1.0, 0, ""),
    ("Sucker Punch", "Dark", "Physical", 70, 1.0, 1, ""),
    ("Kowtow Cleave", "Dark", "Physical", 85, 1.0, 0, ""),
    ("Crunch", "Dark", "Physical", 80, 1.0, 0, ""),
    ("Foul Play", "Dark", "Physical", 95, 1.0, 0, ""),
    ("Parting Shot", "Dark", "Status", 0, 1.0, 0, "pivot"),
    ("Nasty Plot", "Dark", "Status", 0, 1.0, 0, "setup"),
    ("Taunt", "Dark", "Status", 0, 1.0, 0, "status"),
    ("Snarl", "Dark", "Special", 55, 0.95, 0, ""),
    # Steel
    ("Flash Cannon", "Steel", "Special", 80, 1.0, 0, ""),
    ("Make It Rain", "Steel", "Special", 120, 1.0, 0, ""),
    ("Iron Head", "Steel", "Physical", 80, 1.0, 0, ""),
    ("Heavy Slam", "Steel", "Physical", 90, 1.0, 0, ""),
    ("Bullet Punch", "Steel", "Physical", 40, 1.0, 1, ""),
    ("Iron Defense", "Steel", "Status", 0, 1.0, 0, "setup"),
    ("Metal Burst", "Steel", "Physical", 0, 1.0, 0, ""),
    # Fairy
    ("Moonblast", "Fairy", "Special", 95, 1.0, 0, ""),
    ("Dazzling Gleam", "Fairy", "Special", 80, 1.0, 0, ""),
    ("Draining Kiss", "Fairy", "Special", 50, 1.0, 0, ""),
    ("Play Rough", "Fairy", "Physical", 90, 0.9, 0, ""),
    # Normal
    ("Extreme Speed", "Normal", "Physical", 80, 1.0, 2, ""),
    ("Fake Out", "Normal", "Physical", 40, 1.0, 3, ""),
    ("Hyper Voice", "Normal", "Special", 90, 1.0, 0, ""),
    ("Body Slam", "Normal", "Physical", 85, 1.0, 0, ""),
    ("Rapid Spin", "Normal", "Physical", 50, 1.0, 0, ""),
    ("Explosion", "Normal", "Physical", 250, 1.0, 0, ""),
    ("Swords Dance", "Normal", "Status", 0, 1.0, 0, "setup"),
    ("Recover", "Normal", "Status", 0, 1.0, 0, "recovery"),
    ("Slack Off", "Normal", "Status", 0, 1.0, 0, "recovery"),
    ("Soft-Boiled", "Normal", "Status", 0, 1.0, 0, "recovery"),
    ("Protect", "Normal", "Status", 0, 1.0, 4, "protect"),
    ("Substitute", "Normal", "Status", 0, 1.0, 0, "setup"),
    ("Yawn", "Normal", "Status", 0, 1.0, 0, "status"),
    ("Whirlwind", "Normal", "Status", 0, 1.0, -6, "status"),
    ("Encore", "Normal", "Status", 0, 1.0, 0, "status"),
    ("Sleep Talk", "Normal", "Status", 0, 1.0, 0, ""),
    ("Baton Pass", "Normal", "Status", 0, 1.0, 0, "pivot"),
]

MOVE_DEX: dict[str, MoveInfo] = {
    normalize_id(m[0]): MoveInfo(*m) for m in _RAW_MOVES
}


def lookup_move_info(move_name_or_id: str) -> MoveInfo:
    """Return metadata for a move, falling back to a neutral 75 BP attack if unknown."""
    key = normalize_id(move_name_or_id)
    if key in MOVE_DEX:
        return MOVE_DEX[key]
    return MoveInfo(name=move_name_or_id, move_type="Normal", category="Physical", base_power=75)


@dataclass
class SpeciesBelief:
    """Estimated profile for an opponent Pokemon given meta priors and battle observations."""

    species: str
    types: list[str] = field(default_factory=list)
    likely_moves: list[tuple[str, float]] = field(default_factory=list)
    likely_item: Optional[str] = None
    likely_ability: Optional[str] = None
    is_mega_candidate: bool = False
    base_stats: dict[str, int] = field(default_factory=dict)


# Fallback species typing for common Champions Reg M-D threats if meta_sets is empty
FALLBACK_SPECIES_TYPES: dict[str, list[str]] = {
    "heatran": ["Fire", "Steel"],
    "heatranmega": ["Fire", "Steel"],
    "latios": ["Dragon", "Psychic"],
    "latiosmega": ["Dragon", "Psychic"],
    "latias": ["Dragon", "Psychic"],
    "latiasmega": ["Dragon", "Psychic"],
    "archaludon": ["Steel", "Dragon"],
    "garchomp": ["Dragon", "Ground"],
    "garchompmega": ["Dragon", "Ground"],
    "garchompmegaz": ["Dragon"],
    "charizard": ["Fire", "Flying"],
    "charizardmegax": ["Fire", "Dragon"],
    "charizardmegay": ["Fire", "Flying"],
    "gyarados": ["Water", "Flying"],
    "gyaradosmega": ["Water", "Dark"],
    "altaria": ["Dragon", "Flying"],
    "altariamega": ["Dragon", "Fairy"],
    "ampharos": ["Electric"],
    "ampharosmega": ["Electric", "Dragon"],
    "sceptile": ["Grass"],
    "sceptilemega": ["Grass", "Dragon"],
    "lopunny": ["Normal"],
    "lopunnymega": ["Normal", "Fighting"],
    "aggron": ["Steel", "Rock"],
    "aggronmega": ["Steel"],
    "audino": ["Normal"],
    "audinomega": ["Normal", "Fairy"],
    "pinsir": ["Bug"],
    "pinsirmega": ["Bug", "Flying"],
    "hippowdon": ["Ground"],
    "mawile": ["Steel", "Fairy"],
    "mawilemega": ["Steel", "Fairy"],
    "primarina": ["Water", "Fairy"],
    "dondozo": ["Water"],
    "tatsugiri": ["Dragon", "Water"],
    "tatsugirimega": ["Dragon", "Water"],
    "greninja": ["Water", "Dark"],
    "regieleki": ["Electric"],
    "regidrago": ["Dragon"],
    "golisopod": ["Bug", "Water"],
    "golisopodmega": ["Bug", "Steel"],
    "dragonite": ["Dragon", "Flying"],
    "kingambit": ["Dark", "Steel"],
    "gholdengo": ["Steel", "Ghost"],
    "rillaboom": ["Grass"],
    "incineroar": ["Fire", "Dark"],
    "rotomwash": ["Electric", "Water"],
    "corviknight": ["Flying", "Steel"],
    "mimikyu": ["Ghost", "Fairy"],
    "basculegion": ["Water", "Ghost"],
    "basculegionf": ["Water", "Ghost"],
}


class OpponentBeliefTracker:
    """Maintains a Bayesian-style belief distribution over opponent sets using meta priors."""

    def __init__(self, meta_sets: Optional[Sequence[PokemonSet]] = None) -> None:
        self._by_species: dict[str, list[PokemonSet]] = {}
        self._species_types: dict[str, list[str]] = dict(FALLBACK_SPECIES_TYPES)
        if meta_sets:
            for pset in meta_sets:
                key = normalize_id(pset.species)
                self._by_species.setdefault(key, []).append(pset)
                # Never overwrite base species types with a Mega-stone set's post-Mega typing
                if pset.types and not pset.is_mega_stone_holder():
                    self._species_types[key] = list(pset.types)
                elif pset.types and key not in self._species_types and not pset.is_mega_stone_holder():
                    self._species_types[key] = list(pset.types)

    def get_types(self, species: str) -> list[str]:
        key = normalize_id(species)
        if key in self._species_types:
            return list(self._species_types[key])
        # Strip "-Mega" / "-Mega-X" / "-Mega-Z" suffix to fall back to base species
        base_key = normalize_id(species.split("-Mega")[0])
        if base_key in self._species_types:
            return list(self._species_types[base_key])
        return ["Normal"]

    def estimate_from_species(self, species: str) -> SpeciesBelief:
        """Prior belief at Team Preview before any moves/items are revealed."""
        key = normalize_id(species)
        candidates = self._by_species.get(key) or self._by_species.get(normalize_id(species.split("-Mega")[0]), [])
        types = self.get_types(species)
        if not candidates:
            return SpeciesBelief(species=species, types=types)

        move_counts: dict[str, float] = {}
        item_counts: dict[str, int] = {}
        ability_counts: dict[str, int] = {}
        mega_hits = 0
        for cand in candidates:
            for mv in cand.moves:
                move_counts[mv] = move_counts.get(mv, 0.0) + 1.0
            if cand.item:
                item_counts[cand.item] = item_counts.get(cand.item, 0) + 1
            if cand.ability:
                ability_counts[cand.ability] = ability_counts.get(cand.ability, 0) + 1
            if cand.is_mega_stone_holder():
                mega_hits += 1

        n = float(len(candidates))
        likely_moves = sorted(
            ((mv, cnt / n) for mv, cnt in move_counts.items()),
            key=lambda x: x[1],
            reverse=True,
        )[:6]
        likely_item = max(item_counts.items(), key=lambda x: x[1])[0] if item_counts else None
        likely_ability = max(ability_counts.items(), key=lambda x: x[1])[0] if ability_counts else None
        base_stats = dict(candidates[0].base_stats) if candidates[0].base_stats else {}

        return SpeciesBelief(
            species=species,
            types=types,
            likely_moves=likely_moves,
            likely_item=likely_item,
            likely_ability=likely_ability,
            is_mega_candidate=mega_hits > 0,
            base_stats=base_stats,
        )

    def estimate_observed(self, mon: ObservedPokemon) -> SpeciesBelief:
        """Posterior belief conditioned on revealed moves, item, ability, and Mega status."""
        base_key = normalize_id(mon.species.split("-Mega")[0])
        candidates = self._by_species.get(normalize_id(mon.species)) or self._by_species.get(base_key, [])
        types = self.get_types(mon.species)

        if not candidates:
            return SpeciesBelief(
                species=mon.species,
                types=types,
                likely_moves=[(m, 1.0) for m in mon.revealed_moves],
                likely_item=mon.revealed_item,
                likely_ability=mon.revealed_ability,
                is_mega_candidate=mon.is_mega,
            )

        weights: list[float] = []
        rev_moves = {normalize_id(m) for m in mon.revealed_moves}
        rev_item = normalize_id(mon.revealed_item) if mon.revealed_item else ""
        rev_abil = normalize_id(mon.revealed_ability) if mon.revealed_ability else ""

        for cand in candidates:
            w = 1.0
            cand_moves = {normalize_id(m) for m in cand.moves}
            for rm in rev_moves:
                w *= 2.0 if rm in cand_moves else 0.15
            if rev_item:
                w *= 4.0 if normalize_id(cand.item) == rev_item else 0.05
            if rev_abil:
                w *= 3.0 if normalize_id(cand.ability) == rev_abil else 0.1
            if mon.is_mega:
                w *= 3.0 if cand.is_mega_stone_holder() else 0.05
            weights.append(w)

        total_w = sum(weights) or 1.0
        move_probs: dict[str, float] = {m: 1.0 for m in mon.revealed_moves}
        best_idx = max(range(len(candidates)), key=lambda i: weights[i])

        for cand, w in zip(candidates, weights):
            p = w / total_w
            for mv in cand.moves:
                if mv not in move_probs:
                    move_probs[mv] = move_probs.get(mv, 0.0) + p
                elif mv not in mon.revealed_moves:
                    move_probs[mv] += p

        likely_moves = sorted(move_probs.items(), key=lambda x: x[1], reverse=True)[:6]
        best = candidates[best_idx]

        return SpeciesBelief(
            species=mon.species,
            types=types,
            likely_moves=likely_moves,
            likely_item=mon.revealed_item or best.item or None,
            likely_ability=mon.revealed_ability or best.ability or None,
            is_mega_candidate=mon.is_mega or best.is_mega_stone_holder(),
            base_stats=dict(best.base_stats) if best.base_stats else {},
        )
