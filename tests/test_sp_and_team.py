from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from poke_md.mechanics import (  # noqa: E402
    MAX_SP_PER_STAT,
    MAX_TOTAL_SP,
    NATURE_MODIFIERS,
    STATS,
    TYPE_CHART,
    TYPES,
    PokemonSet,
    Team,
    base_species,
    calc_lv50_stat,
    calc_lv50_stats,
    ev_to_sp,
    load_meta_pool,
    save_team_paste,
    sp_spread_to_ev_dict,
    sp_to_ev,
    type_effectiveness,
    validate_sp_spread,
)

META_POOL = ROOT / "data" / "reg_md_meta_pool.json"

GARCHOMP_BASE = {"hp": 108, "atk": 130, "def": 95, "spa": 80, "spd": 85, "spe": 102}


def make_set(species: str, item: str, **kw) -> PokemonSet:
    kw.setdefault("moves", ["Protect"])
    kw.setdefault("sp", {"hp": 32, "atk": 32, "spe": 2})
    return PokemonSet(species=species, item=item, **kw)


def make_valid_team() -> Team:
    return Team(
        name="Test",
        pokemon=[
            make_set("Garchomp", "Focus Sash"),
            make_set("Heatran", "Leftovers"),
            make_set("Latios", "Latiosite"),
            make_set("Rotom-Wash", "Sitrus Berry"),
            make_set("Kingambit", "Black Glasses"),
            make_set("Primarina", "Choice Specs"),
        ],
    )


class TestSPConversion(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(MAX_SP_PER_STAT, 32)
        self.assertEqual(MAX_TOTAL_SP, 66)
        self.assertEqual(STATS, ("hp", "atk", "def", "spa", "spd", "spe"))
        self.assertEqual(len(NATURE_MODIFIERS), 25)
        self.assertEqual(NATURE_MODIFIERS["Adamant"], ("atk", "spa"))
        self.assertEqual(NATURE_MODIFIERS["Hardy"], (None, None))

    def test_sp_to_ev(self):
        self.assertEqual(sp_to_ev(0), 0)
        self.assertEqual(sp_to_ev(1), 4)
        self.assertEqual(sp_to_ev(2), 12)
        self.assertEqual(sp_to_ev(31), 244)
        self.assertEqual(sp_to_ev(32), 252)

    def test_sp_to_ev_out_of_range(self):
        for bad in (-1, 33):
            with self.assertRaises(ValueError):
                sp_to_ev(bad)

    def test_ev_to_sp(self):
        self.assertEqual(ev_to_sp(0), 0)
        self.assertEqual(ev_to_sp(3), 0)
        self.assertEqual(ev_to_sp(4), 1)
        self.assertEqual(ev_to_sp(11), 1)
        self.assertEqual(ev_to_sp(12), 2)
        self.assertEqual(ev_to_sp(252), 32)
        for bad in (-1, 253):
            with self.assertRaises(ValueError):
                ev_to_sp(bad)

    def test_round_trip_all_sp(self):
        for sp in range(MAX_SP_PER_STAT + 1):
            self.assertEqual(ev_to_sp(sp_to_ev(sp)), sp)

    def test_validate_sp_spread(self):
        self.assertEqual(validate_sp_spread({"hp": 32, "atk": 32, "spe": 2}), [])
        self.assertTrue(validate_sp_spread({"hp": 33}))
        self.assertTrue(validate_sp_spread({"hp": -1}))
        self.assertTrue(validate_sp_spread({"hp": 32, "atk": 32, "spe": 3}))
        self.assertTrue(validate_sp_spread({"speed": 10}))
        self.assertTrue(validate_sp_spread({"hp": "10"}))

    def test_sp_spread_to_ev_dict(self):
        evs = sp_spread_to_ev_dict({"atk": 32, "spe": 32, "hp": 2})
        self.assertEqual(evs, {"hp": 12, "atk": 252, "def": 0, "spa": 0, "spd": 0, "spe": 252})


class TestLv50Stats(unittest.TestCase):
    def test_garchomp_jolly_max_atk_spe(self):
        stats = calc_lv50_stats(GARCHOMP_BASE, {"atk": 32, "spe": 32, "hp": 2}, "Jolly")
        self.assertEqual(stats["hp"], 185)
        self.assertEqual(stats["atk"], 182)
        self.assertEqual(stats["spe"], 169)
        self.assertEqual(stats["spa"], 90)  # 100 * 0.9

    def test_known_values(self):
        self.assertEqual(calc_lv50_stat("hp", 108, 0), 183)
        self.assertEqual(calc_lv50_stat("atk", 130, 32, "Adamant"), 200)
        self.assertEqual(calc_lv50_stat("hp", 108, 32), 215)
        self.assertEqual(calc_lv50_stat("spe", 102, 0, "Hardy"), 122)
        self.assertEqual(calc_lv50_stat("spe", 50, 0, "Brave", iv=0), 49)  # 55*0.9

    def test_shedinja_style_low_base_hp(self):
        self.assertEqual(calc_lv50_stat("hp", 1, 0, iv=0), 61)

    def test_custom_ivs(self):
        stats = calc_lv50_stats(GARCHOMP_BASE, {}, "Hardy", ivs={"spe": 0})
        self.assertEqual(stats["spe"], 107)


class TestTypeChart(unittest.TestCase):
    def test_chart_shape(self):
        self.assertEqual(len(TYPES), 18)
        for atk in TYPES:
            self.assertEqual(set(TYPE_CHART[atk]), set(TYPES))

    def test_basic_matchups(self):
        self.assertEqual(type_effectiveness("Fire", ["Grass"]), 2.0)
        self.assertEqual(type_effectiveness("ice", ["dragon", "ground"]), 4.0)
        self.assertEqual(type_effectiveness("Fire", ["Fire", "Steel"]), 1.0)
        self.assertEqual(type_effectiveness("Ground", ["Fire", "Steel"]), 4.0)
        self.assertEqual(type_effectiveness("Dragon", ["Fairy"]), 0.0)
        self.assertEqual(type_effectiveness("Normal", ["Ghost"]), 0.0)
        self.assertEqual(type_effectiveness("Electric", ["Ground"]), 0.0)
        self.assertEqual(type_effectiveness("Poison", ["Steel"]), 0.0)
        self.assertEqual(type_effectiveness("Psychic", ["Dark"]), 0.0)
        self.assertEqual(type_effectiveness("Ground", ["Flying"]), 0.0)
        self.assertEqual(type_effectiveness("Fighting", ["Ghost"]), 0.0)
        self.assertEqual(type_effectiveness("Bug", ["Steel", "Fairy"]), 0.25)
        self.assertEqual(type_effectiveness("Water", ["Water", "Dark"]), 0.5)

    def test_unknown_type_raises(self):
        with self.assertRaises(ValueError):
            type_effectiveness("Shadow", ["Normal"])

    def test_immunity_abilities(self):
        cases = [
            ("Ground", ["Dragon", "Psychic"], "Levitate"),
            ("Ground", ["Rock"], "Earth Eater"),
            ("Fire", ["Fire", "Steel"], "Flash Fire"),
            ("Fire", ["Grass"], "Well-Baked Body"),
            ("Water", ["Ground"], "Water Absorb"),
            ("Water", ["Ground"], "Storm Drain"),
            ("Water", ["Fire"], "Dry Skin"),
            ("Electric", ["Water"], "Volt Absorb"),
            ("Electric", ["Water"], "Lightning Rod"),
            ("Electric", ["Water"], "Motor Drive"),
            ("Grass", ["Water"], "Sap Sipper"),
        ]
        for move_type, types, ability in cases:
            with self.subTest(ability=ability):
                self.assertEqual(type_effectiveness(move_type, types, ability), 0.0)
                self.assertEqual(type_effectiveness(move_type, types, ability.upper()), 0.0)

    def test_damage_modifier_abilities(self):
        self.assertEqual(type_effectiveness("Fire", ["Grass"], "Thick Fat"), 1.0)
        self.assertEqual(type_effectiveness("Ice", ["Dragon"], "thick fat"), 1.0)
        self.assertEqual(type_effectiveness("Fire", ["Steel"], "Heatproof"), 1.0)
        self.assertEqual(type_effectiveness("Ghost", ["Rock"], "Purifying Salt"), 0.5)
        self.assertEqual(type_effectiveness("Fire", ["Normal"], "Dry Skin"), 1.25)

    def test_wonder_guard(self):
        self.assertEqual(type_effectiveness("Normal", ["Bug", "Ghost"], "Wonder Guard"), 0.0)
        self.assertEqual(type_effectiveness("Water", ["Bug", "Ghost"], "Wonder Guard"), 0.0)
        self.assertEqual(type_effectiveness("Fire", ["Bug", "Ghost"], "Wonder Guard"), 2.0)

    def test_irrelevant_ability(self):
        self.assertEqual(type_effectiveness("Ground", ["Fire"], "Intimidate"), 2.0)
        self.assertEqual(type_effectiveness("Ground", ["Fire"], None), 2.0)


class TestShowdownPaste(unittest.TestCase):
    def test_round_trip(self):
        original = PokemonSet(
            species="Garchomp",
            nickname="Chompy",
            gender="F",
            item="Focus Sash",
            ability="Rough Skin",
            moves=["Earthquake", "Scale Shot", "Stealth Rock", "Swords Dance"],
            nature="Jolly",
            sp={"hp": 2, "atk": 32, "spe": 32},
            ivs={"spa": 0},
        )
        paste = original.to_showdown_paste()
        self.assertIn("Chompy (Garchomp) (F) @ Focus Sash", paste)
        self.assertIn("EVs: 2 HP / 32 Atk / 32 Spe", paste)
        self.assertIn("Jolly Nature", paste)
        self.assertIn("IVs: 0 SpA", paste)
        self.assertIn("Level: 50", paste)
        # Main-series EV export mode also round-trips cleanly
        legacy_paste = original.to_showdown_paste(use_champions_sp=False)
        self.assertIn("EVs: 12 HP / 252 Atk / 252 Spe", legacy_paste)
        self.assertEqual(PokemonSet.from_showdown_paste(legacy_paste).sp, original.sp)
        parsed = PokemonSet.from_showdown_paste(paste)
        for attr in ("species", "nickname", "gender", "item", "ability", "moves",
                     "nature", "sp", "ivs", "level"):
            self.assertEqual(getattr(parsed, attr), getattr(original, attr), attr)

    def test_sp_comment(self):
        pset = make_set("Heatran", "Leftovers", sp={"hp": 32, "spa": 31})
        paste = pset.to_showdown_paste(include_sp_comment=True)
        self.assertTrue(paste.startswith("# SP: 32 HP / 31 SpA"))
        self.assertEqual(PokemonSet.from_showdown_paste(paste).sp, {"hp": 32, "spa": 31})

    def test_parse_external_paste(self):
        text = """Latios-Mega @ Latiosite
Ability: Levitate
Tera Type: Dragon
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
- Draco Meteor
- Psyshock
"""
        pset = PokemonSet.from_showdown_paste(text)
        self.assertEqual(pset.species, "Latios-Mega")
        self.assertEqual(pset.item, "Latiosite")
        self.assertEqual(pset.sp, {"spa": 32, "spd": 1, "spe": 32})
        self.assertEqual(pset.level, 50)
        self.assertTrue(pset.is_mega_stone_holder())

    def test_team_round_trip(self):
        team = make_valid_team()
        paste = "=== [gen9championsbssregmd] My Team ===\n\n" + team.to_showdown_paste()
        parsed = Team.from_showdown_paste(paste)
        self.assertEqual(parsed.name, "My Team")
        self.assertEqual([p.to_dict() for p in parsed.pokemon],
                         [p.to_dict() for p in team.pokemon])

    def test_dict_round_trip(self):
        team = make_valid_team()
        team.archetype = "balance"
        restored = Team.from_dict(json.loads(json.dumps(team.to_dict())))
        self.assertEqual(restored, team)

    def test_mega_stone_detection(self):
        self.assertTrue(make_set("Charizard", "Charizardite X").is_mega_stone_holder())
        self.assertTrue(make_set("Mawile", "Mawilite").is_mega_stone_holder())
        self.assertFalse(make_set("Dusclops", "Eviolite").is_mega_stone_holder())
        self.assertFalse(make_set("Garchomp", "Focus Sash").is_mega_stone_holder())
        self.assertFalse(make_set("Garchomp", "").is_mega_stone_holder())

    def test_save_team_paste(self):
        team = make_valid_team()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "nested" / "team.txt"
            save_team_paste(team, out)
            self.assertEqual(out.read_text(encoding="utf-8"), team.to_showdown_paste())


class TestRegMDValidation(unittest.TestCase):
    def test_valid_team(self):
        team = make_valid_team()
        self.assertEqual(team.validate_reg_md(), [])
        self.assertTrue(team.is_valid_reg_md())

    def test_wrong_team_size(self):
        team = make_valid_team()
        team.pokemon.pop()
        errors = team.validate_reg_md()
        self.assertTrue(any("exactly 6" in e for e in errors), errors)

    def test_duplicate_species(self):
        team = make_valid_team()
        team.pokemon[5] = make_set("Garchomp", "Choice Scarf")
        errors = team.validate_reg_md()
        self.assertTrue(any("Duplicate species" in e for e in errors), errors)

    def test_duplicate_species_by_forme(self):
        team = make_valid_team()
        team.pokemon[5] = make_set("Rotom-Heat", "Choice Scarf")
        self.assertTrue(any("Duplicate species" in e for e in team.validate_reg_md()))
        self.assertEqual(base_species("Latios-Mega"), "latios")
        self.assertEqual(base_species("Ho-Oh"), "ho-oh")
        self.assertEqual(base_species("Kommo-o-Totem"), "kommo-o")

    def test_duplicate_item(self):
        team = make_valid_team()
        team.pokemon[5].item = "Leftovers"
        errors = team.validate_reg_md()
        self.assertTrue(any("Duplicate item" in e for e in errors), errors)

    def test_empty_items_not_duplicates(self):
        team = make_valid_team()
        team.pokemon[0].item = ""
        team.pokemon[1].item = ""
        self.assertTrue(team.is_valid_reg_md())

    def test_sp_total_over_66(self):
        team = make_valid_team()
        team.pokemon[0].sp = {"hp": 32, "atk": 32, "spe": 3}
        errors = team.validate_reg_md()
        self.assertTrue(any("Total SP" in e for e in errors), errors)

    def test_sp_over_32(self):
        team = make_valid_team()
        team.pokemon[0].sp = {"atk": 33}
        errors = team.validate_reg_md()
        self.assertTrue(any("0..32" in e for e in errors), errors)

    def test_moves(self):
        team = make_valid_team()
        team.pokemon[0].moves = []
        self.assertFalse(team.is_valid_reg_md())
        team.pokemon[0].moves = ["A", "B", "C", "D", "E"]
        self.assertFalse(team.is_valid_reg_md())
        team.pokemon[0].moves = ["Earthquake", "Earthquake"]
        self.assertFalse(team.is_valid_reg_md())

    def test_level(self):
        team = make_valid_team()
        team.pokemon[0].level = 100
        errors = team.validate_reg_md()
        self.assertTrue(any("level" in e for e in errors), errors)


class TestMetaPool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(META_POOL.read_text(encoding="utf-8"))
        cls.candidates, cls.teams = load_meta_pool(META_POOL)

    def test_metadata(self):
        self.assertIn("needs_showdown_validation", self.raw["metadata"])
        self.assertFalse(self.raw["metadata"]["needs_showdown_validation"])

    def test_candidate_sets(self):
        self.assertGreaterEqual(len(self.candidates), 18)
        ids = [c.set_id for c in self.candidates]
        self.assertEqual(len(ids), len(set(ids)))
        species = {base_species(c.species) for c in self.candidates}
        for required in ("heatran", "latios", "latias", "archaludon", "garchomp",
                         "hippowdon", "mawile", "primarina", "dondozo", "greninja",
                         "regieleki", "regidrago", "golisopod"):
            self.assertIn(required, species)
        for c in self.candidates:
            with self.subTest(set_id=c.set_id):
                self.assertEqual(c.validate(), [])
                self.assertEqual(set(c.base_stats), set(STATS))
                self.assertTrue(1 <= len(c.types) <= 2)
                for t in c.types:
                    self.assertIn(t, TYPES)
                self.assertTrue(c.role_tags)
                self.assertTrue(c.ability)

    def test_benchmark_teams_valid(self):
        self.assertEqual(len(self.teams), 4)
        for team in self.teams:
            with self.subTest(team=team.name):
                self.assertEqual(team.validate_reg_md(), [])
                self.assertTrue(team.archetype)

    def test_benchmark_teams_paste_round_trip(self):
        for team in self.teams:
            with self.subTest(team=team.name):
                parsed = Team.from_showdown_paste(team.to_showdown_paste(), name=team.name)
                self.assertTrue(parsed.is_valid_reg_md())
                self.assertEqual([p.sp for p in parsed.pokemon],
                                 [p.sp for p in team.pokemon])

    def test_set_id_references(self):
        data = copy.deepcopy(self.raw)
        data["benchmark_teams"] = [{
            "name": "Refs",
            "pokemon": [s["set_id"] for s in self.raw["benchmark_teams"][0]["pokemon"]],
        }]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pool.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            _, teams = load_meta_pool(path)
        self.assertTrue(teams[0].is_valid_reg_md())


if __name__ == "__main__":
    unittest.main()
