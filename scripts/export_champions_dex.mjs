#!/usr/bin/env node
/**
 * Export the Champions Reg M-D Dex (Mega forms, species, moves) from the bundled
 * Pokemon Showdown into a static JSON file used by the Python battle AI.
 *
 * Showdown (`Dex.forFormat(FORMAT_ID)`, i.e. `data/` merged with `data/mods/champions/`)
 * is the single source of truth. Re-run after `scripts/setup_showdown.sh`:
 *
 *   node scripts/export_champions_dex.mjs
 *
 * Output: data/champions_dex.json
 */

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const ROOT = process.cwd();
const SHOWDOWN_DIR = path.join(ROOT, "third_party", "pokemon-showdown");
const FORMAT_ID = process.env.FORMAT_ID || "gen9championsbssregmd";
const OUT_PATH = path.join(ROOT, "data", "champions_dex.json");

const { Dex } = require(path.join(SHOWDOWN_DIR, "dist", "sim", "dex"));
const dex = Dex.forFormat(FORMAT_ID);

const KEPT_FLAGS = ["contact", "bite", "slicing", "pulse", "punch", "bullet", "sound", "protect", "noparentalbond", "reflectable"];
const STAT_KEYS = ["hp", "atk", "def", "spa", "spd", "spe"];

function baseStats(sp) {
  const out = {};
  for (const k of STAT_KEYS) out[k] = sp.baseStats[k];
  return out;
}

function abilityList(sp) {
  return Object.values(sp.abilities).filter((a) => !!a);
}

// --- Mega table ---------------------------------------------------------------
const megaByStoneAndBase = {};
const megaByForm = {};
const megaStonesByBase = {};
let megaEntries = 0;
const stones = dex.items
  .all()
  .filter((it) => it.exists && !it.isNonstandard && it.megaStone)
  .sort((a, b) => a.id.localeCompare(b.id));

for (const item of stones) {
  for (const [baseName, megaName] of Object.entries(item.megaStone)) {
    const base = dex.species.get(baseName);
    const mega = dex.species.get(megaName);
    if (!base.exists || !mega.exists) {
      throw new Error(`Unresolvable mega entry ${item.name}: ${baseName} -> ${megaName}`);
    }
    const ability = mega.abilities["0"];
    const entry = {
      stone_id: item.id,
      stone_name: item.name,
      base_id: base.id,
      base_name: base.name,
      mega_id: mega.id,
      mega_name: mega.name,
      base_stats: baseStats(mega),
      types: [...mega.types],
      ability,
      ability_id: dex.toID(ability),
    };
    (megaByStoneAndBase[item.id] ||= {})[base.id] = entry;
    megaByForm[mega.id] = entry;
    const list = (megaStonesByBase[base.id] ||= []);
    if (!list.includes(item.id)) list.push(item.id);
    megaEntries++;
  }
}

// --- Species ------------------------------------------------------------------
const species = {};
for (const sp of dex.species.all()) {
  if (!sp.exists || sp.isNonstandard || sp.isCosmeticForme) continue;
  species[sp.id] = {
    name: sp.name,
    types: [...sp.types],
    base_stats: baseStats(sp),
    abilities: abilityList(sp),
  };
}

// --- Moves --------------------------------------------------------------------
const moves = {};
for (const mv of dex.moves.all()) {
  if (!mv.exists || mv.isNonstandard || mv.isZ || mv.isMax) continue;
  moves[mv.id] = {
    name: mv.name,
    type: mv.type,
    category: mv.category,
    bp: mv.basePower,
    acc: mv.accuracy === true ? 1.0 : mv.accuracy / 100,
    prio: mv.priority,
    flags: KEPT_FLAGS.filter((f) => mv.flags[f]),
    multihit: mv.multihit ?? null,
    has_secondary: Boolean(mv.secondary || (mv.secondaries && mv.secondaries.length > 0)),
  };
}

const out = {
  metadata: {
    format_id: FORMAT_ID,
    mega_stones_count: stones.length,
    mega_entries_count: megaEntries,
    species_count: Object.keys(species).length,
    moves_count: Object.keys(moves).length,
  },
  mega_by_stone_and_base: megaByStoneAndBase,
  mega_by_form: megaByForm,
  mega_stones_by_base: megaStonesByBase,
  species,
  moves,
};

fs.writeFileSync(OUT_PATH, JSON.stringify(out) + "\n");
console.log(`Wrote ${path.relative(ROOT, OUT_PATH)}:`, out.metadata);
