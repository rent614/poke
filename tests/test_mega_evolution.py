"""Tests for exact Mega Evolution modelling in the battle AI (Champions Reg M-D).

Covers the exported Showdown Dex (``data/champions_dex.json``), post-Mega Lv50 stat inference,
Mega abilities in the damage model, Mega timing / opponent-Mega prediction in
``TacticalSearchAgent`` and Mega-aware 6->3 Team Preview. A couple of tests compare against the
bundled Showdown and are skipped when it is not installed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from poke_md.agents.belief import MOVE_DEX, OpponentBeliefTracker, lookup_move_info
from poke_md.agents.tactical_agent import (
    TacticalSearchAgent,
    _apply_on_start,
    _estimate_damage_frac,
    _SimActor,
    _SimField,
)
from poke_md.mechanics.champions_dex import get_champions_dex, infer_mega_lv50_stats
from poke_md.mechanics.sp import calc_lv50_stats
from poke_md.mechanics.team import PokemonSet, load_meta_pool
from poke_md.mechanics.type_chart import type_effectiveness
from poke_md.showdown.protocol import BattleState, ObservedPokemon, parse_request

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "data" / "reg_md_full_dex_pool.json"
SHOWDOWN = ROOT / "third_party" / "pokemon-showdown"
HAS_SHOWDOWN = (SHOWDOWN / "dist" / "sim" / "battle.js").exists() and shutil.which("node") is not None
FORMAT_ID = "gen9championsbssregmd"
DEX = get_champions_dex()


def _bs(species: str) -> dict:
    info = DEX.get_species(species)
    assert info is not None, species
    return dict(info.base_stats)


def _slot(species: str, item: str, ability: str, nature: str, sp: dict, moves: list[str],
          *, active: bool = False, hp_frac: float = 1.0, details: str = "", fainted: bool = False) -> dict:
    st = calc_lv50_stats(_bs(species), sp, nature)
    cur = 0 if fainted else max(1, round(st["hp"] * hp_frac))
    cond = "0 fnt" if fainted else f"{cur}/{st['hp']}"
    return {
        "ident": f"p1: {species}", "details": details or f"{species}, L50, M", "condition": cond, "active": active,
        "stats": {k: st[k] for k in ("atk", "def", "spa", "spd", "spe")},
        "moves": [m.lower().replace(" ", "").replace("-", "") for m in moves],
        "baseAbility": ability, "item": item,
    }


def _mv(name: str) -> dict:
    mid = name.lower().replace(" ", "").replace("-", "")
    return {"move": name, "id": mid, "pp": 16, "maxpp": 16, "target": "normal", "disabled": False}


def _request(active: dict, moves: list[str], bench: list[dict], can_mega: bool = True) -> dict:
    return {
        "rqid": 3,
        "active": [{"canMegaEvo": can_mega, "moves": [_mv(m) for m in moves]}],
        "side": {"name": "P1", "id": "p1", "pokemon": [active] + bench},
    }


def _state(own_species: str, opp_species: str, opp_hp: int = 100, extra: tuple[str, ...] = ()) -> BattleState:
    state = BattleState(format_id=FORMAT_ID)
    for line in ("|player|p1|P1|1", "|player|p2|P2|1", "|turn|1",
                 f"|switch|p1a: {own_species}|{own_species}, L50, M|100/100",
                 f"|switch|p2a: {opp_species}|{opp_species}, L50, M|{opp_hp}/100", *extra):
        state.ingest_line(line)
    return state


def _agent(meta_sets=None, seed: int = 1) -> TacticalSearchAgent:
    agent = TacticalSearchAgent(meta_sets=meta_sets, seed=seed)
    agent.reset("p1")
    return agent


def _actor(species: str, types, *, atk=150.0, dfn=150.0, spa=150.0, spd=150.0, spe=100.0, hp=180.0,
           ability="", item="", hp_frac=1.0) -> _SimActor:
    return _SimActor(species, list(types), hp_frac, hp, atk, dfn, spa, spd, spe, ability, item, None,
                     {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0})


def _dmg(move: str, atk_types=("Normal",), def_types=("Normal",), **kw) -> float:
    return _estimate_damage_frac(lookup_move_info(move), 150.0, 150.0, list(atk_types), list(def_types), 400.0, **kw)


GARCHOMP_JOLLY = ({"hp": 2, "atk": 32, "spe": 32}, "Jolly")
_DONDOZO_FNT = {"ident": "p1: Dondozo", "details": "Dondozo, L50, M", "condition": "0 fnt", "active": False,
                "stats": {"atk": 120, "def": 165, "spa": 76, "spd": 85, "spe": 55},
                "moves": ["wavecrash", "yawn", "protect", "rest"], "baseAbility": "unaware", "item": "rockyhelmet"}


# --------------------------------------------------------------------------------------
# Exported Showdown Dex
# --------------------------------------------------------------------------------------
class TestChampionsDex(unittest.TestCase):
    def test_counts_and_pool_resolution(self) -> None:
        self.assertTrue(DEX.loaded)
        self.assertEqual(DEX.metadata["mega_stones_count"], 85)
        self.assertEqual(DEX.metadata["mega_entries_count"], 89)
        # 89 (stone, base) pairs -> 88 forms (Greninja and Greninja-Bond share Greninja-Mega)
        self.assertEqual(len(DEX.all_mega_forms()), 88)
        sets, _ = load_meta_pool(POOL)
        megas = [s for s in sets if s.is_mega_stone_holder()]
        self.assertEqual(len(megas), 86)
        for s in megas:
            with self.subTest(set=s.set_id):
                self.assertTrue(DEX.is_mega_stone(s.item))
                self.assertIsNotNone(DEX.resolve_mega_form(s.species, s.item))

    def test_champions_original_megas(self) -> None:
        cases = {
            "Garchomp-Mega-Z": (("Dragon",), "levitate", 151),
            "Heatran-Mega": (("Fire", "Steel"), "watercompaction", 67),
            "Golisopod-Mega": (("Bug", "Steel"), "toughclaws", 40),
            "Lucario-Mega-Z": (("Fighting", "Steel"), "auraguard", 151),
            "Starmie-Mega": (("Water", "Psychic"), "hugepower", 120),
            "Clefable-Mega": (("Fairy", "Flying"), "magicbounce", 70),
            "Feraligatr-Mega": (("Water", "Dragon"), "dragonize", 78),
            "Tatsugiri-Curly-Mega": (("Dragon", "Water"), "specialorder", 92),
        }
        for name, (types, ability, spe) in cases.items():
            with self.subTest(mega=name):
                info = DEX.get_mega_form(name)
                self.assertIsNotNone(info)
                self.assertEqual(info.types, types)
                self.assertEqual(info.ability_id, ability)
                self.assertEqual(info.base_stats["spe"], spe)
        # Multi-forme stone and two-stone bases
        self.assertEqual(DEX.resolve_mega_form("Tatsugiri-Droopy", "Tatsugirinite").mega_id, "tatsugiridroopymega")
        self.assertEqual(DEX.resolve_mega_form("Charizard", "Charizardite X").mega_id, "charizardmegax")
        self.assertEqual(DEX.resolve_mega_form("Charizard", "Charizardite Y").mega_id, "charizardmegay")
        self.assertEqual(DEX.resolve_mega_form("Garchomp", "Garchompite Z").mega_id, "garchompmegaz")
        self.assertIsNone(DEX.resolve_mega_form("Garchomp", "Focus Sash"))
        self.assertIsNone(DEX.resolve_mega_form("Mawile", "Garchompite"))
        self.assertFalse(DEX.is_mega_stone("Eviolite"))

    def test_every_mega_set_move_resolves_without_fallback(self) -> None:
        sets, _ = load_meta_pool(POOL)
        moves = {m for s in sets if s.is_mega_stone_holder() for m in s.moves}
        self.assertGreaterEqual(len(moves), 90)
        for m in sorted(moves):
            with self.subTest(move=m):
                self.assertIn(m.lower().replace(" ", "").replace("-", "").replace("'", ""), MOVE_DEX)
        self.assertEqual(lookup_move_info("Double-Edge").base_power, 120)
        self.assertEqual(lookup_move_info("Meteor Mash").move_type, "Steel")
        self.assertIn("punch", lookup_move_info("Meteor Mash").flags)
        self.assertEqual(lookup_move_info("High Jump Kick").move_type, "Fighting")
        self.assertEqual(lookup_move_info("Light of Ruin").category, "Special")
        self.assertEqual(lookup_move_info("Shell Smash").tag, "setup")
        self.assertIn("bite", lookup_move_info("Crunch").flags)
        self.assertTrue(lookup_move_info("Play Rough").has_secondary)

    @unittest.skipUnless(HAS_SHOWDOWN, "bundled Showdown not installed")
    def test_json_matches_live_showdown_dex(self) -> None:
        script = f"""
const path = require('path');
const {{ Dex }} = require(path.join({json.dumps(str(SHOWDOWN))}, 'dist', 'sim', 'dex'));
const dex = Dex.forFormat('{FORMAT_ID}');
const out = {{}};
for (const it of dex.items.all()) {{
  if (!it.exists || it.isNonstandard || !it.megaStone) continue;
  for (const [b, m] of Object.entries(it.megaStone)) {{
    const sp = dex.species.get(m);
    out[sp.id] = [sp.types, sp.baseStats, sp.abilities['0'], it.id, dex.species.get(b).id];
  }}
}}
console.log(JSON.stringify(out));
"""
        res = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60, check=True)
        live = json.loads(res.stdout)
        self.assertEqual(len(live), 88)
        for mega_id, (types, bs, ability, stone, base) in live.items():
            with self.subTest(mega=mega_id):
                info = DEX.get_mega_form(mega_id)
                self.assertEqual(list(info.types), types)
                self.assertEqual(info.base_stats, bs)
                self.assertEqual(info.ability, ability)
                self.assertEqual(info.stone_id, stone)
                self.assertEqual(info.base_id, base)


# --------------------------------------------------------------------------------------
# Post-Mega Lv50 stats
# --------------------------------------------------------------------------------------
class TestMegaStatInference(unittest.TestCase):
    def test_all_pool_mega_sets_exact(self) -> None:
        sets, _ = load_meta_pool(POOL)
        n = 0
        for s in sets:
            mi = DEX.resolve_mega_form(s.species, s.item)
            if mi is None:
                continue
            n += 1
            pre = calc_lv50_stats(_bs(s.species), s.sp, s.nature)
            got = infer_mega_lv50_stats(s.species, mi.mega_id, pre["hp"], pre["atk"], pre["def"],
                                        pre["spa"], pre["spd"], pre["spe"])
            with self.subTest(set=s.set_id):
                self.assertEqual(got, calc_lv50_stats(mi.base_stats, s.sp, s.nature))
        self.assertEqual(n, 86)

    def test_synthetic_stats_fall_back_without_error(self) -> None:
        got = infer_mega_lv50_stats("Heatran", "Heatran-Mega", 198, 100, 126, 189, 126, 129)
        self.assertIsNotNone(got)
        self.assertEqual(got["hp"], 198)
        self.assertLess(got["spe"], 129)  # Mega Heatran is slower (77 -> 67)
        self.assertGreater(got["spa"], 189)
        self.assertIsNone(infer_mega_lv50_stats("Missingno", "Heatran-Mega", 1, 1, 1, 1, 1, 1))


# --------------------------------------------------------------------------------------
# Damage model & Mega abilities
# --------------------------------------------------------------------------------------
class TestMegaDamageAndAbilities(unittest.TestCase):
    def _own(self, species, item, ability, nature, sp, moves, mega=True):
        req = parse_request(_request(_slot(species, item, ability, nature, sp, moves, active=True), moves, []))
        agent = _agent()
        from poke_md.showdown.protocol import SideState
        return agent._make_own_actor(req.active_slot, None, SideState("p1"), mega=mega)

    def test_mega_mawile_huge_power(self) -> None:
        moves = ["Play Rough", "Iron Head", "Sucker Punch", "Swords Dance"]
        sp = {"hp": 32, "atk": 32, "spd": 2}
        mega = self._own("Mawile", "Mawilite", "intimidate", "Adamant", sp, moves)
        base = self._own("Mawile", "Mawilite", "intimidate", "Adamant", sp, moves, mega=False)
        self.assertEqual(mega.species, "Mawile-Mega")
        self.assertEqual(mega.ability, "hugepower")
        self.assertEqual(mega.atk, 172.0)
        self.assertTrue(mega.is_mega)
        chomp = calc_lv50_stats(_bs("Garchomp"), *GARCHOMP_JOLLY)
        pr = lookup_move_info("Play Rough")
        new = _estimate_damage_frac(pr, mega.atk, chomp["def"], mega.types, ["Dragon", "Ground"], 400.0,
                                    attacker_ability=mega.ability)
        old = _estimate_damage_frac(pr, base.atk * 1.16, chomp["def"], base.types, ["Dragon", "Ground"], 400.0,
                                    attacker_ability=base.ability)
        self.assertGreater(new / old, 1.9)

    def test_mega_charizard_x_typing_and_tough_claws(self) -> None:
        x = self._own("Charizard", "Charizardite X", "blaze", "Jolly", {"hp": 2, "atk": 32, "spe": 32},
                      ["Dragon Claw", "Earthquake", "Flare Blitz", "Dragon Dance"])
        self.assertEqual(x.types, ["Fire", "Dragon"])
        self.assertEqual(x.ability, "toughclaws")
        # Contact Dragon Claw gets 1.3x, non-contact Earthquake does not
        for mv, boosted in (("Dragon Claw", True), ("Earthquake", False)):
            tc = _dmg(mv, ("Fire", "Dragon"), ("Normal",), attacker_ability="toughclaws")
            plain = _dmg(mv, ("Fire", "Dragon"), ("Normal",))
            if boosted:
                self.assertAlmostEqual(tc / plain, 1.3, delta=0.03)
            else:
                self.assertEqual(tc, plain)
        self.assertEqual(type_effectiveness("Ground", x.types), 2.0)
        self.assertEqual(type_effectiveness("Ground", ["Fire", "Flying"]), 0.0)
        # Electric: 2x on Charizard, resisted by Mega Charizard X (Dragon)
        self.assertEqual(type_effectiveness("Electric", ["Fire", "Flying"]), 2.0)
        self.assertEqual(type_effectiveness("Electric", x.types), 0.5)

    def test_mega_charizard_y_drought_same_turn(self) -> None:
        y = _actor("Charizard-Mega-Y", ["Fire", "Flying"], ability="drought")
        foe = _actor("Swampert", ["Water", "Ground"])
        fld = _SimField(None, None, False)
        _apply_on_start(y, foe, fld)
        self.assertEqual(fld.weather, "SunnyDay")
        self.assertAlmostEqual(_dmg("Flamethrower", ("Fire",), weather=fld.weather) / _dmg("Flamethrower", ("Fire",)), 1.5, delta=0.04)
        self.assertAlmostEqual(_dmg("Surf", ("Water",), weather=fld.weather) / _dmg("Surf", ("Water",)), 0.5, delta=0.02)

    def test_parental_bond_power_and_sash_bypass(self) -> None:
        pb = _dmg("Body Slam", ("Normal",), attacker_ability="parentalbond")
        plain = _dmg("Body Slam", ("Normal",))
        self.assertAlmostEqual(pb / plain, 1.25, delta=0.01)
        # Multi-hit moves don't get Parental Bond
        self.assertEqual(_dmg("Bone Rush", ("Normal",), attacker_ability="parentalbond"), _dmg("Bone Rush", ("Normal",)))
        agent = _agent()
        kanga = _actor("Kangaskhan-Mega", ["Normal"], ability="parentalbond")
        for ability, item in (("", "Focus Sash"), ("sturdy", "")):
            with self.subTest(defender=ability or item):
                target = _actor("Target", ["Normal"], ability=ability, item=item)
                agent._apply_hit(kanga, target, lookup_move_info("Double-Edge"), 1.4)
                self.assertLessEqual(target.hp_frac, 0.0)
        # Disguise absorbs the first hit, the 0.25x second hit still lands
        target = _actor("Mimikyu", ["Ghost", "Fairy"], ability="disguise")
        target.disguise_intact = True
        agent._apply_hit(kanga, target, lookup_move_info("Double-Edge"), 1.0)
        self.assertAlmostEqual(target.hp_frac, 1.0 - 0.125 - 0.2, delta=1e-9)
        # Without Parental Bond, the Sash holds
        target = _actor("Target", ["Normal"], item="Focus Sash")
        agent._apply_hit(_actor("Kangaskhan", ["Normal"]), target, lookup_move_info("Double-Edge"), 1.4)
        self.assertGreater(target.hp_frac, 0.0)

    def test_skins_change_type_and_boost(self) -> None:
        for ability, new_type, atk_types in (
            ("pixilate", "Fairy", ("Psychic", "Fairy")),
            ("aerilate", "Flying", ("Dragon", "Flying")),
            ("dragonize", "Dragon", ("Water", "Dragon")),
        ):
            with self.subTest(ability=ability):
                skinned = _dmg("Double-Edge", atk_types, ("Ghost",), attacker_ability=ability)
                self.assertGreater(skinned, 0.0)  # no longer a Normal move into Ghost
                ref = _estimate_damage_frac(
                    lookup_move_info("Double-Edge").__class__("x", new_type, "Physical", 120),
                    150.0, 150.0, list(atk_types), ["Ghost"], 400.0,
                )
                self.assertAlmostEqual(skinned / ref, 1.2, delta=0.03)
        self.assertEqual(_dmg("Double-Edge", ("Normal",), ("Ghost",)), 0.0)

    def test_thick_fat_applied_exactly_once(self) -> None:
        plain = _dmg("Flamethrower", ("Fire",), ("Grass", "Poison"))
        for ability in ("thickfat", "Thick Fat"):
            with self.subTest(ability=ability):
                self.assertAlmostEqual(
                    _dmg("Flamethrower", ("Fire",), ("Grass", "Poison"), defender_ability=ability) / plain, 0.5, delta=0.02
                )
        # Mold Breaker ignores it
        self.assertEqual(
            _dmg("Flamethrower", ("Fire",), ("Grass", "Poison"), defender_ability="thickfat", attacker_ability="moldbreaker"),
            plain,
        )

    def test_champions_original_abilities(self) -> None:
        # Mega Garchomp Z: Levitate (Ground immune) + Speed 151
        self.assertEqual(_dmg("Earthquake", ("Ground",), ("Dragon",), defender_ability="levitate"), 0.0)
        z = self._own("Garchomp", "Garchompite Z", "roughskin", "Jolly", {"hp": 2, "atk": 32, "spe": 32},
                      ["Dragon Claw", "Earthquake", "Stone Edge", "Swords Dance"])
        self.assertEqual(z.types, ["Dragon"])
        self.assertEqual(z.spe, 223.0)
        # Mega Lucario Z: Aura Guard halves contact damage only
        self.assertAlmostEqual(
            _dmg("Close Combat", ("Fighting",), ("Normal",), defender_ability="auraguard") / _dmg("Close Combat", ("Fighting",), ("Normal",)),
            0.5, delta=0.02,
        )
        self.assertEqual(_dmg("Earthquake", ("Ground",), ("Normal",), defender_ability="auraguard"), _dmg("Earthquake", ("Ground",), ("Normal",)))
        # Mega Eelektross: Eelevate = Ground immune
        self.assertEqual(_dmg("Earthquake", ("Ground",), ("Electric",), defender_ability="eelevate"), 0.0)
        # Fire Mane (Mega Pyroar) 1.5x Fire
        self.assertAlmostEqual(_dmg("Flamethrower", ("Fire",), attacker_ability="firemane") / _dmg("Flamethrower", ("Fire",)), 1.5, delta=0.04)
        self.assertEqual(_dmg("Hyper Voice", ("Fire",), attacker_ability="firemane"), _dmg("Hyper Voice", ("Fire",)))
        # Mega Sol (Mega Meganium): own moves act as if in sun
        self.assertAlmostEqual(_dmg("Flamethrower", ("Grass",), attacker_ability="megasol") / _dmg("Flamethrower", ("Grass",)), 1.5, delta=0.04)
        # Special Order (Mega Tatsugiri): SpA +1 on Mega Evolution
        tatsu = _actor("Tatsugiri-Curly-Mega", ["Dragon", "Water"], ability="specialorder")
        _apply_on_start(tatsu, _actor("Foe", ["Normal"]), _SimField(None, None, False))
        self.assertEqual(tatsu.boosts["spa"], 1)

    def test_other_mega_abilities(self) -> None:
        agent = _agent()
        # Contrary (Mega Staraptor): Close Combat raises Def / SpD
        star = _actor("Staraptor-Mega", ["Fighting", "Flying"], ability="contrary")
        agent._apply_hit(star, _actor("Foe", ["Normal"]), lookup_move_info("Close Combat"), 0.3)
        self.assertEqual((star.boosts["def"], star.boosts["spd"]), (1, 1))
        # Magic Bounce (Mega Clefable): hazards / status are reflected
        clef = _actor("Clefable-Mega", ["Fairy", "Flying"], ability="magicbounce")
        fld = _SimField(None, None, False)
        from poke_md.showdown.protocol import SideState
        for mv in ("Stealth Rock", "Will-O-Wisp"):
            with self.subTest(move=mv):
                val = agent._apply_my_status_move(lookup_move_info(mv), _actor("Me", ["Rock"]), clef, fld,
                                                  SideState("p1"), SideState("p2"))
                self.assertLessEqual(val, -100.0)
        # Trace (Mega Alakazam) copies and fires Intimidate
        zam = _actor("Alakazam-Mega", ["Psychic"], ability="trace")
        foe = _actor("Foe", ["Normal"], ability="intimidate")
        _apply_on_start(zam, foe, fld)
        self.assertEqual(zam.ability, "intimidate")
        self.assertEqual(foe.boosts["atk"], -1)
        # No Guard (Mega Pidgeot): 100% accuracy for both sides
        pidgeot = _actor("Pidgeot-Mega", ["Normal", "Flying"], ability="noguard")
        hurricane = lookup_move_info("Hurricane")
        state = _SimField(None, None, False)
        plain_pidgeot = _actor("Pidgeot", ["Normal", "Flying"], ability="keeneye")
        ratio = (agent._actor_damage(pidgeot, _actor("Foe", ["Normal"]), hurricane, state, {})
                 / agent._actor_damage(plain_pidgeot, _actor("Foe", ["Normal"]), hurricane, state, {}))
        self.assertAlmostEqual(ratio, 1.0 / hurricane.accuracy, delta=1e-6)
        # Skill Link (Mega Heracross): 2-5 hit moves always hit 5 times
        self.assertAlmostEqual(
            _dmg("Bullet Seed", ("Bug",), attacker_ability="skilllink") / _dmg("Bullet Seed", ("Bug",)), 5.0 / 3.1, delta=0.01
        )
        # Scrappy (Mega Lopunny): Fighting hits Ghost
        self.assertGreater(_dmg("High Jump Kick", ("Normal", "Fighting"), ("Ghost",), attacker_ability="scrappy"), 0.0)
        self.assertEqual(_dmg("High Jump Kick", ("Normal", "Fighting"), ("Ghost",)), 0.0)
        # Swift Swim (Mega Swampert) doubles Speed in rain
        from poke_md.agents.tactical_agent import _actor_speed
        swampert = _actor("Swampert-Mega", ["Water", "Ground"], ability="swiftswim", spe=100.0)
        self.assertEqual(_actor_speed(swampert, "RainDance"), 200.0)
        self.assertEqual(_actor_speed(swampert, None), 100.0)
        # Flag-gated power abilities
        self.assertAlmostEqual(_dmg("Crunch", ("Water",), attacker_ability="strongjaw") / _dmg("Crunch", ("Water",)), 1.5, delta=0.04)
        self.assertEqual(_dmg("Surf", ("Water",), attacker_ability="strongjaw"), _dmg("Surf", ("Water",)))
        self.assertAlmostEqual(_dmg("Water Pulse", ("Water",), attacker_ability="megalauncher") / _dmg("Water Pulse", ("Water",)), 1.5, delta=0.04)
        self.assertEqual(_dmg("Earthquake", ("Ground",), attacker_ability="sheerforce"), _dmg("Earthquake", ("Ground",)))
        self.assertGreater(_dmg("Flamethrower", ("Fire",), attacker_ability="sheerforce"), _dmg("Flamethrower", ("Fire",)))

    @unittest.skipUnless(HAS_SHOWDOWN, "bundled Showdown not installed")
    def test_prediction_within_showdown_damage_rolls(self) -> None:
        script = r"""
const path = require('path');
const sd = process.argv[2];
const { Battle } = require(path.join(sd, 'dist', 'sim', 'battle'));
const { Teams } = require(path.join(sd, 'dist', 'sim', 'teams'));
const spec = JSON.parse(process.argv[3]);
const b = new Battle({ formatid: 'gen9championsbssregmd', seed: [1, 2, 3, 4] });
b.setPlayer('p1', { name: 'a', team: Teams.pack(Teams.import(spec.attacker)) });
b.setPlayer('p2', { name: 'b', team: Teams.pack(Teams.import(spec.defender)) });
b.choose('p1', 'team 1'); b.choose('p2', 'team 1');
const src = b.p1.active[0], tgt = b.p2.active[0];
b.actions.runMegaEvo(src);
let lo = 1e9, hi = 0;
for (let i = 0; i < 300; i++) {
  const m = b.dex.getActiveMove(spec.move); m.willCrit = false;
  const d = b.actions.getDamage(src, tgt, m, true);
  if (typeof d === 'number') { lo = Math.min(lo, d); hi = Math.max(hi, d); }
}
console.log(JSON.stringify({ lo, hi }));
"""
        hippo = "Hippowdon @ Leftovers\nAbility: Sand Stream\nLevel: 50\nEVs: 32 HP / 32 Def / 2 SpD\nImpish Nature\n- Earthquake\n"
        cases = [
            ("Mawile", "Mawilite", "Intimidate", "Adamant", {"hp": 32, "atk": 32, "spd": 2}, "Play Rough",
             ["Ground"], "Hippowdon", {"hp": 32, "def": 32, "spd": 2}, "Impish", hippo),
            ("Charizard", "Charizardite X", "Blaze", "Jolly", {"hp": 2, "atk": 32, "spe": 32}, "Dragon Claw",
             ["Ground"], "Hippowdon", {"hp": 32, "def": 32, "spd": 2}, "Impish", hippo),
        ]
        sp_line = lambda sp: " / ".join(f"{v} {k.upper() if k != 'spa' else 'SpA'}" for k, v in sp.items())  # noqa: E731
        for species, stone, ability, nature, sp, move, d_types, d_species, d_sp, d_nature, d_paste in cases:
            with self.subTest(attacker=species, move=move):
                paste = (f"{species} @ {stone}\nAbility: {ability}\nLevel: 50\nEVs: "
                         + sp_line(sp).replace("ATK", "Atk").replace("DEF", "Def").replace("SPE", "Spe").replace("SPD", "SpD")
                         + f"\n{nature} Nature\n- {move}\n")
                with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
                    fh.write(script)
                res = subprocess.run(
                    ["node", fh.name, str(SHOWDOWN), json.dumps({"attacker": paste, "defender": d_paste, "move": move})],
                    capture_output=True, text=True, timeout=60, check=True,
                )
                Path(fh.name).unlink()
                roll = json.loads(res.stdout)
                mega = self._own(species, stone, ability.lower().replace(" ", ""), nature, sp, [move])
                dfn = calc_lv50_stats(_bs(d_species), d_sp, d_nature)
                mi = lookup_move_info(move)
                frac = _estimate_damage_frac(mi, mega.atk, dfn["def"], mega.types, d_types, float(dfn["hp"]),
                                             attacker_ability=mega.ability, defender_ability="sandstream")
                pred = frac * dfn["hp"]
                self.assertGreaterEqual(pred, roll["lo"] * 0.97, roll)
                self.assertLessEqual(pred, roll["hi"] * 1.03, roll)


# --------------------------------------------------------------------------------------
# Mega timing & opponent Mega prediction
# --------------------------------------------------------------------------------------
def _froslass_set(spe_sp: int) -> PokemonSet:
    return PokemonSet(species="Froslass", item="Focus Sash", ability="Cursed Body",
                      moves=["Ice Beam", "Shadow Ball", "Will-O-Wisp", "Spikes"], nature="Timid",
                      sp={"spa": 32, "spe": spe_sp}, base_stats=_bs("Froslass"))


class TestMegaTimingAndOpponent(unittest.TestCase):
    MOVES = ["Earthquake", "Dragon Claw", "Stone Edge", "Swords Dance"]

    def _garchomp_scores(self, stone: str, froslass_spe_sp: int) -> dict[str, float]:
        active = _slot("Garchomp", stone, "roughskin", "Jolly", {"hp": 2, "atk": 32, "spe": 32}, self.MOVES, active=True)
        req = parse_request(_request(active, self.MOVES, [_DONDOZO_FNT]))
        state = _state("Garchomp", "Froslass", opp_hp=50)
        return dict(_agent([_froslass_set(froslass_spe_sp)]).score_actions(state, req))

    def test_same_turn_speed_gain_from_mega(self) -> None:
        # Mega Garchomp Z: 169 -> 223 Speed outspeeds Froslass (178) this very turn
        scores = self._garchomp_scores("Garchompite Z", 32)
        self.assertGreater(scores["move 1 mega"], scores["move 1"] + 100.0, scores)

    def test_keeps_base_form_when_mega_lowers_speed(self) -> None:
        # Mega Garchomp: 169 -> 158 Speed falls behind Froslass (165)
        scores = self._garchomp_scores("Garchompite", 20)
        self.assertGreater(scores["move 1"], scores["move 1 mega"] + 50.0, scores)
        best = max(scores, key=scores.get)
        self.assertFalse(best.endswith(" mega"), scores)

    def test_prefers_mega_evolution_when_it_helps(self) -> None:
        # Heatran @ Heatranite vs Garchomp (existing behaviour must still hold)
        heatran = _slot("Heatran", "Heatranite", "flashfire", "Modest", {"hp": 32, "spa": 32, "spd": 2},
                        ["Earthquake", "Flamethrower", "Ice Beam", "Protect"], active=True)
        req = parse_request(_request(heatran, ["Earthquake", "Flamethrower", "Ice Beam", "Protect"], [_DONDOZO_FNT]))
        scores = dict(_agent().score_actions(_state("Heatran", "Garchomp"), req))
        self.assertGreater(scores["move 3 mega"], scores["move 3"])

    def test_speed_boost_and_bench_mega_opportunity_cost(self) -> None:
        agent = _agent()
        req = parse_request(_request(
            _slot("Scolipede", "Scolipite", "speedboost", "Jolly", {"hp": 2, "atk": 32, "spe": 32}, ["Protect"], active=True),
            ["Protect"],
            [_slot("Mawile", "Mawilite", "intimidate", "Adamant", {"hp": 32, "atk": 32}, ["Play Rough"])],
        ))
        from poke_md.showdown.protocol import SideState
        mega_info = DEX.resolve_mega_form("Scolipede", "Scolipite")
        alive = _actor("Scolipede-Mega", ["Bug", "Poison"], hp_frac=0.9)
        dead = _actor("Scolipede-Mega", ["Bug", "Poison"], hp_frac=0.0)
        adj_alive = agent._mega_timing_adjustment(alive, req.active_slot, mega_info, req, SideState("p2"), 3, False, False)
        adj_dead = agent._mega_timing_adjustment(dead, req.active_slot, mega_info, req, SideState("p2"), 3, False, False)
        self.assertLess(adj_dead, -40.0)  # wasting the once-per-battle Mega on a doomed Pokemon
        self.assertLess(adj_alive, 0.0)   # Speed Boost lost + bench Mega Mawile kept in reserve

    def test_doomed_mega_holder_saves_mega_for_bench(self) -> None:
        moves = ["Play Rough", "Iron Head", "Sucker Punch", "Swords Dance"]
        active = _slot("Mawile", "Mawilite", "intimidate", "Adamant", {"hp": 32, "atk": 32}, moves, active=True, hp_frac=0.05)
        bench = _slot("Charizard", "Charizardite Y", "blaze", "Timid", {"hp": 2, "spa": 32, "spe": 32},
                      ["Flamethrower", "Solar Beam", "Air Slash", "Roost"])
        req = parse_request(_request(active, moves, [bench]))
        meta = [PokemonSet(species="Dragonite", item="Choice Band", ability="Multiscale", nature="Adamant",
                           moves=["Extreme Speed", "Earthquake", "Fire Punch", "Outrage"],
                           sp={"atk": 32, "spe": 32}, base_stats=_bs("Dragonite"))]
        scores = dict(_agent(meta).score_actions(_state("Mawile", "Dragonite"), req))
        self.assertGreater(scores["move 2"], scores["move 2 mega"], scores)

    def test_opponent_mega_state_update(self) -> None:
        state = _state("Garchomp", "Mawile", extra=(
            "|-ability|p2a: Mawile|Intimidate|boost",
            "|detailschange|p2a: Mawile|Mawile-Mega, L50, M",
            "|-mega|p2a: Mawile|Mawile|Mawilite",
        ))
        opp = state.sides["p2"].active_pokemon
        self.assertTrue(opp.is_mega)
        self.assertTrue(state.sides["p2"].mega_used)
        self.assertIsNone(opp.revealed_ability)
        self.assertEqual(opp.revealed_item, "Mawilite")
        belief = OpponentBeliefTracker().estimate_observed(opp)
        self.assertEqual(belief.likely_ability, "Huge Power")
        self.assertEqual(belief.likely_mega_form, "mawilemega")
        self.assertEqual(belief.mega_prob, 1.0)
        # The tactical agent uses Mega Mawile's base stats (Atk 105, Def 125)
        agent = _agent()
        st = agent._estimate_opp_stats_exact(belief, opp)
        fb = TacticalSearchAgent._fallback_lv50_stats(DEX.get_mega_form("Mawile-Mega").base_stats)
        self.assertEqual((st["atk"], st["def"]), (fb[1], fb[2]))
        # A Trace Mega keeps the traced ability revealed after Mega Evolution
        zam = ObservedPokemon(species="Alakazam-Mega", is_mega=True, revealed_ability="Intimidate")
        self.assertEqual(OpponentBeliefTracker().estimate_observed(zam).likely_ability, "Intimidate")

    def test_opponent_may_mega_this_turn(self) -> None:
        mawile_sets = [PokemonSet(species="Mawile", item="Mawilite", ability="Intimidate", nature="Adamant",
                                  moves=["Play Rough", "Iron Head", "Sucker Punch", "Swords Dance"],
                                  sp={"hp": 32, "atk": 32}, base_stats=_bs("Mawile"))]
        agent = _agent(mawile_sets)
        state = _state("Garchomp", "Mawile")
        active = _slot("Garchomp", "Focus Sash", "roughskin", *reversed(GARCHOMP_JOLLY), self.MOVES, active=True)
        req = parse_request(_request(active, self.MOVES, [_DONDOZO_FNT], can_mega=False))
        opp_side = state.sides["p2"]
        opp_obs = opp_side.active_pokemon
        own_side = state.sides["p1"]

        def actions(mega_used: bool):
            opp_side.mega_used = mega_used
            belief = agent.belief.estimate_observed(opp_obs, opp_mega_used=mega_used)
            own = agent._make_own_actor(req.active_slot, None, own_side)
            opp = agent._make_opp_actor(opp_obs, belief, opp_side)
            return belief, agent._opp_plausible_actions(opp, belief, own, state, own_side, opp_side, req, opp_obs=opp_obs)

        belief, acts = actions(False)
        self.assertGreater(belief.mega_prob, 0.9)
        mega_acts = [a for a in acts if a[0] == "mega_move"]
        self.assertTrue(mega_acts)
        self.assertAlmostEqual(sum(w for _, _, w in acts), 1.0, places=6)
        mega_actor, mv, _ = mega_acts[0][1]
        self.assertEqual(mega_actor.ability, "Huge Power")
        self.assertEqual(mv.name, "Play Rough")
        base_dmg = max(agent._actor_damage(agent._make_opp_actor(opp_obs, belief, opp_side),
                                           agent._make_own_actor(req.active_slot, None, own_side), mv, state, {}), 1e-9)
        mega_dmg = agent._actor_damage(mega_actor, agent._make_own_actor(req.active_slot, None, own_side), mv, state, {})
        self.assertGreater(mega_dmg / base_dmg, 2.0)
        self.assertLessEqual(len(acts), 5)

        belief_used, acts_used = actions(True)
        self.assertEqual(belief_used.mega_prob, 0.0)
        self.assertFalse([a for a in acts_used if a[0] == "mega_move"])


# --------------------------------------------------------------------------------------
# 6 -> 3 Team Preview
# --------------------------------------------------------------------------------------
class TestMegaTeamPreview(unittest.TestCase):
    def _preview(self, party: list[dict]) -> dict:
        return {"rqid": 1, "teamPreview": True, "maxTeamSize": 3,
                "side": {"name": "P1", "id": "p1", "pokemon": party}}

    def test_mega_mawile_matchups_use_mega_form(self) -> None:
        mawile = _slot("Mawile", "Mawilite", "intimidate", "Adamant", {"hp": 32, "atk": 32, "spd": 2},
                       ["Play Rough", "Iron Head", "Sucker Punch", "Swords Dance"])
        req = parse_request(self._preview([mawile]))
        agent = _agent()
        for opp in ("Garchomp", "Dragonite", "Kingambit"):
            with self.subTest(opp=opp):
                base = agent._pair_matchup_score(req.party[0], opp)
                mega = agent._pair_matchup_score(req.party[0], opp, assume_own_mega=True)
                self.assertGreater(mega, base + 0.15)

    def test_mega_axis_selected_and_no_double_mega(self) -> None:
        party = [
            _slot("Mawile", "Mawilite", "intimidate", "Adamant", {"hp": 32, "atk": 32, "spd": 2},
                  ["Play Rough", "Iron Head", "Sucker Punch", "Swords Dance"]),
            _slot("Charizard", "Charizardite Y", "blaze", "Timid", {"hp": 2, "spa": 32, "spe": 32},
                  ["Flamethrower", "Solar Beam", "Air Slash", "Roost"]),
            _slot("Hippowdon", "Leftovers", "sandstream", "Impish", {"hp": 32, "def": 32, "spd": 2},
                  ["Earthquake", "Slack Off", "Stealth Rock", "Whirlwind"]),
            _slot("Rotom-Wash", "Leftovers", "levitate", "Bold", {"hp": 32, "def": 32, "spd": 2},
                  ["Hydro Pump", "Volt Switch", "Will-O-Wisp", "Protect"]),
            _slot("Corviknight", "Leftovers", "pressure", "Impish", {"hp": 32, "def": 32, "spd": 2},
                  ["Brave Bird", "Body Press", "Roost", "U-turn"]),
            _slot("Primarina", "Assault Vest", "torrent", "Modest", {"hp": 32, "spa": 32, "spd": 2},
                  ["Moonblast", "Sparkling Aria", "Ice Beam", "Flip Turn"]),
        ]
        req = parse_request(self._preview(party))
        state = BattleState(format_id=FORMAT_ID)
        for sp in ("Mawile", "Charizard", "Hippowdon", "Rotom-Wash", "Corviknight", "Primarina"):
            state.ingest_line(f"|poke|p1|{sp}, L50, M|")
        for sp in ("Garchomp", "Dragonite", "Kingambit", "Gholdengo", "Latios", "Gyarados"):
            state.ingest_line(f"|poke|p2|{sp}, L50, M|")
        state.ingest_line("|teampreview|3")
        scored = _agent().score_team_previews(state, req)
        self.assertEqual(len(scored), 60)
        best = scored[0][0].split()[1]
        self.assertFalse("1" in best and "2" in best, scored[:5])
        self.assertTrue("1" in best or "2" in best, scored[:5])  # brings exactly one Mega


if __name__ == "__main__":
    unittest.main()
