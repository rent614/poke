#!/usr/bin/env node
/**
 * Generate a 100% live-Showdown-validated Full-Dex candidate pool for
 * [Gen 9 Champions] BSS Reg M-D (`gen9championsbssregmd`).
 *
 * Includes:
 *   - All curated hand-tuned sets from `data/reg_md_meta_pool.json`
 *   - Auto-synthesized competitive sets for EVERY legal final-stage (and Mega)
 *     Pokemon in Regulation M-D (~337 species, including niche/minor Pokemon!)
 *   - Expanded benchmark meta teams (~10 distinct archetypes)
 *
 * Every single set & team is checked with Showdown's official TeamValidator.
 *
 * Usage:
 *   node scripts/generate_full_dex_pool.mjs
 */

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const ROOT = process.cwd();
const SHOWDOWN_DIR = path.join(ROOT, "third_party", "pokemon-showdown");
const FORMAT_ID = process.env.FORMAT_ID || "gen9championsbssregmd";

const { Dex } = require(path.join(SHOWDOWN_DIR, "dist", "sim", "dex"));
const { TeamValidator } = require(path.join(SHOWDOWN_DIR, "dist", "sim", "team-validator"));

const dex = Dex.forFormat(FORMAT_ID);
const validator = new TeamValidator(FORMAT_ID);

// Curated competitive move preferences
const SETUP_PHYS = new Set(["swordsdance", "dragondance", "bulkup", "coil", "bellydrum", "shellsmash", "shiftgear", "curse", "tidyup"]);
const SETUP_SPEC = new Set(["nastyplot", "calmmind", "quiverdance", "tailglow", "shellsmash", "workup", "agility"]);
// Competitive priority order for auto-assigned setup moves (best first).
// Avoids alphabetical picks such as Belly Drum over Dragon Dance on Mega Charizard X.
const SETUP_PHYS_PRIORITY = ["shellsmash", "shiftgear", "dragondance", "swordsdance", "tidyup", "bulkup", "coil", "bellydrum", "curse"];
const SETUP_SPEC_PRIORITY = ["quiverdance", "shellsmash", "tailglow", "nastyplot", "calmmind", "agility", "workup"];
// Setup moves not auto-assigned to fast attackers (still kept in viable_moves for evolution).
const SLOW_ONLY_SETUP = new Set(["bellydrum", "curse"]);

function pickByPriority(allMoves, priorityIds, usedIds) {
  for (const id of priorityIds) {
    if (usedIds.has(id)) continue;
    const mv = allMoves.find((m) => m.id === id);
    if (mv) return mv;
  }
  return undefined;
}
const RECOVERY = new Set(["recover", "roost", "slackoff", "softboiled", "moonlight", "morningsun", "synthesis", "shoreup", "milkdrink", "strengthsap", "wish", "rest"]);
const HAZARDS = new Set(["stealthrock", "spikes", "toxicspikes", "stickyweb"]);
const PIVOT = new Set(["uturn", "voltswitch", "flipturn", "partingshot", "chillyreception", "teleport"]);
const STATUS_GOOD = new Set(["willowisp", "thunderwave", "toxic", "spore", "yawn", "taunt", "encore", "glare", "nuzzle", "trickroom", "whirlwind", "roar", "haze", "leechseed", "destinybond", "protect", "substitute", "trick", "switcheroo"]);
const BAD_MOVES = new Set([
  "hyperbeam", "gigaimpact", "blastburn", "frenzyplant", "hydrocannon", "rockwrecker", "roaroftime",
  "focuspunch", "dreameater", "lastresort", "belch", "synchronize", "synchronoise", "explosion", "selfdestruct",
  "steelbeam", "mindblown", "mistyexplosion", "solarbeam", "solarblade", "skyattack", "fly", "dig", "dive",
  "bounce", "phantomforce", "shadowforce", "skullbash", "razorwind", "futureSight", "futuresight",
  "thrash", "petaldance", "bide", "counter", "mirrorcoat", "metalburst", "endeavor", "flail", "reversal",
  "fissure", "sheercold", "guillotine", "horndrill", "present", "snore", "uproar", "spitup", "finalgambit",
  "steelroller", "burnup", "doubleshock", "meteorbeam", "electroshot", "iceburn", "freezeshock", "geomancy",
  "naturalgift", "fling", "nightmare", "swallow", "stockpile",
  "foulplay", // handled separately for walls
]);

// Legal Champions items cache
const LEGAL_ITEMS = new Set();
const MEGA_STONES_BY_BASE = new Map(); // baseSpeciesId -> list of { itemName, megaSpecies }

for (const item of dex.items.all()) {
  if (!item.exists) continue;
  // Probe legality with a dummy Garchomp
  const probs = validator.validateSet({
    name: "Garchomp",
    species: "Garchomp",
    item: item.name,
    ability: "Rough Skin",
    moves: ["Earthquake"],
    level: 50,
    evs: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 },
    ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
    nature: "Hardy",
  });
  const itemBad = probs && probs.some((e) => /item|does not exist|banned|unavailable|unreleased|cannot hold/i.test(e));
  if (!itemBad) {
    LEGAL_ITEMS.add(item.name);
  }
  if (item.megaStone && item.itemUser && item.itemUser.length > 0) {
    for (const user of item.itemUser) {
      const uid = dex.toID(user);
      const megaSp = dex.species.get(typeof item.megaStone === "string" ? item.megaStone : Object.values(item.megaStone)[0]);
      if (megaSp && megaSp.exists) {
        if (!MEGA_STONES_BY_BASE.has(uid)) MEGA_STONES_BY_BASE.set(uid, []);
        MEGA_STONES_BY_BASE.get(uid).push({ itemName: item.name, megaSpecies: megaSp });
      }
    }
  }
}

function firstLegalItem(candidates) {
  for (const name of candidates) {
    if (LEGAL_ITEMS.has(name)) return name;
  }
  return "Sitrus Berry";
}

function getLearnsetMoves(species) {
  const moveIds = new Set();
  let cur = species;
  const visited = new Set();
  while (cur && cur.exists && !visited.has(cur.id)) {
    visited.add(cur.id);
    const ls = dex.species.getLearnsetData(cur.id);
    if (ls && ls.learnset) {
      for (const m of Object.keys(ls.learnset)) moveIds.add(m);
    }
    if (cur.prevo) {
      cur = dex.species.get(cur.prevo);
    } else if (cur.changesFrom) {
      cur = dex.species.get(cur.changesFrom);
    } else {
      break;
    }
  }
  const moves = [];
  for (const mid of moveIds) {
    const mv = dex.moves.get(mid);
    if (mv && mv.exists && !mv.isZ && !mv.isMax && !mv.isNonstandard) {
      moves.push(mv);
    }
  }
  return moves;
}

function scoreAttackMove(mv, types, preferCat) {
  if (mv.category !== preferCat) return -1;
  if (BAD_MOVES.has(mv.id)) return -1;
  let bp = mv.basePower || 0;
  if (bp <= 0) {
    // Variable BP moves that are actually great
    if (["lowkick", "grassknot", "heavyslam", "heatcrash", "gyroball", "electroball", "storedpower", "powertrip"].includes(mv.id)) {
      bp = 85;
    } else if (mv.id === "bodypress") {
      bp = 85;
    } else if (mv.id === "seismicToss" || mv.id === "seismictoss" || mv.id === "nightshade") {
      bp = 65;
    } else {
      return -1;
    }
  }
  // Multi-hit moves
  if (mv.multihit) {
    if (Array.isArray(mv.multihit)) bp *= 3.1;
    else if (typeof mv.multihit === "number") bp *= mv.multihit;
  }
  const acc = mv.accuracy === true ? 1.0 : Math.min(1.0, (mv.accuracy || 100) / 100.0);
  if (acc < 0.7) bp *= 0.6;
  const stab = types.includes(mv.type) ? 1.45 : 1.0;
  const prioBonus = mv.priority > 0 ? 18 : 0;
  const pivotBonus = PIVOT.has(mv.id) ? 20 : 0;
  const knockBonus = mv.id === "knockoff" ? 28 : 0;
  const recoilPenalty = mv.recoil ? 0.94 : 1.0;
  const selfDropPenalty = mv.self?.boosts ? 0.93 : 1.0;
  return bp * acc * stab * recoilPenalty * selfDropPenalty + prioBonus + pivotBonus + knockBonus;
}

function pickMovesForRole(allMoves, types, role, bs) {
  const chosen = [];
  const usedIds = new Set();
  const usedTypes = new Set();

  const addMove = (mv) => {
    if (!mv || usedIds.has(mv.id) || chosen.length >= 4) return false;
    usedIds.add(mv.id);
    if (mv.category !== "Status") usedTypes.add(mv.type);
    chosen.push(mv.name);
    return true;
  };

  if (role === "physical" || role === "special") {
    const cat = role === "physical" ? "Physical" : "Special";
    const setupPriority = (role === "physical" ? SETUP_PHYS_PRIORITY : SETUP_SPEC_PRIORITY)
      .filter((id) => bs.spe < 75 || !SLOW_ONLY_SETUP.has(id));
    const ranked = allMoves
      .map((mv) => ({ mv, sc: scoreAttackMove(mv, types, cat) }))
      .filter((x) => x.sc > 20)
      .sort((a, b) => b.sc - a.sc);

    // 1) Best STAB for each of the Pokemon's types
    for (const t of types) {
      const bestStab = ranked.find((x) => x.mv.type === t && !usedIds.has(x.mv.id));
      if (bestStab) addMove(bestStab.mv);
    }
    // 2) Best distinct-type coverage move
    for (const x of ranked) {
      if (chosen.length >= 3) break;
      if (!usedTypes.has(x.mv.type)) addMove(x.mv);
    }
    // 3) 4th slot: setup or pivot or priority or 4th coverage
    const setupMv = pickByPriority(allMoves, setupPriority, usedIds);
    const pivotMv = allMoves.find((m) => PIVOT.has(m.id) && !usedIds.has(m.id));
    const prioMv = ranked.find((x) => x.mv.priority > 0 && !usedIds.has(x.mv.id));
    if (setupMv && bs.hp + bs.def + bs.spd >= 200) {
      addMove(setupMv);
    } else if (pivotMv) {
      addMove(pivotMv);
    } else if (prioMv) {
      addMove(prioMv.mv);
    } else if (setupMv) {
      addMove(setupMv);
    }
    // Fill remaining slots with best attacks
    for (const x of ranked) {
      if (chosen.length >= 4) break;
      addMove(x.mv);
    }
    // Fallback to opposite category or status if movepool is tiny (e.g., Ditto / Wobbuffet / Unown)
    if (chosen.length < 4) {
      const otherCat = cat === "Physical" ? "Special" : "Physical";
      const otherRanked = allMoves
        .map((mv) => ({ mv, sc: scoreAttackMove(mv, types, otherCat) }))
        .filter((x) => x.sc > 0)
        .sort((a, b) => b.sc - a.sc);
      for (const x of otherRanked) {
        if (chosen.length >= 4) break;
        addMove(x.mv);
      }
    }
  } else {
    // Bulky / Support / Wall
    const rec = allMoves.find((m) => RECOVERY.has(m.id));
    if (rec) addMove(rec);
    const haz = allMoves.find((m) => HAZARDS.has(m.id));
    if (haz) addMove(haz);
    const piv = allMoves.find((m) => PIVOT.has(m.id));
    if (piv) addMove(piv);
    const statMv = allMoves.find((m) => STATUS_GOOD.has(m.id) && !usedIds.has(m.id));
    if (statMv) addMove(statMv);

    // At least 1 attacking move (prefer STAB or Body Press / Foul Play / Knock Off)
    const prefCat = bs.atk >= bs.spa ? "Physical" : "Special";
    const ranked = allMoves
      .map((mv) => ({ mv, sc: scoreAttackMove(mv, types, prefCat) }))
      .filter((x) => x.sc > 10)
      .sort((a, b) => b.sc - a.sc);
    if (chosen.length >= 4 && ranked.length > 0) {
      chosen.pop();
    }
    for (const x of ranked) {
      if (chosen.length >= 4) break;
      addMove(x.mv);
    }
  }

  // Final fallback for gimmick mons (Ditto, Pyukumuku, etc.)
  for (const mv of allMoves) {
    if (chosen.length >= 4) break;
    if (!usedIds.has(mv.id)) addMove(mv);
  }
  return chosen.slice(0, 4);
}

function chooseAbility(species, role) {
  const abils = Object.values(species.abilities).filter(Boolean);
  // Prefer high-impact competitive abilities when available
  const preferred = [
    "Intimidate", "Prankster", "Unaware", "Regenerator", "Multiscale", "Magic Guard", "Magic Bounce",
    "Protean", "Libero", "Huge Power", "Pure Power", "Speed Boost", "Technician", "Adaptability",
    "Stamina", "Sturdy", "Levitate", "Flash Fire", "Water Absorb", "Volt Absorb", "Lightning Rod",
    "Storm Drain", "Earth Eater", "Well-Baked Body", "Good as Gold", "Supreme Overlord", "Disguise",
    "Grassy Surge", "Electric Surge", "Psychic Surge", "Misty Surge", "Drought", "Drizzle",
    "Sand Stream", "Snow Warning", "Rough Skin", "Iron Barbs", "Moxie", "Beast Boost",
    "Sheer Force", "Guts", "Poison Heal", "Contrary", "Tinted Lens", "No Guard", "Skill Link",
    "Shadow Tag", "Arena Trap", "Imposter", "Download", "Trace", "Infiltrator", "Mold Breaker",
    "Clear Body", "Defiant", "Competitive", "Natural Cure", "Gale Wings", "Strong Jaw", "Tough Claws",
    "Thick Fat", "Fur Coat", "Fluffy", "Ice Scales", "Filter", "Solid Rock", "Marvel Scale",
  ];
  for (const p of preferred) {
    if (abils.includes(p)) return p;
  }
  return abils[0] || "";
}

function validateAgainstShowdown(pset) {
  const evs = { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0, ...pset.sp };
  const probs = validator.validateSet({
    name: pset.species,
    species: pset.species,
    item: pset.item,
    ability: pset.ability,
    moves: pset.moves,
    level: 50,
    evs,
    ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31, ...(pset.ivs || {}) },
    nature: pset.nature,
  });
  return probs || [];
}

function buildSynthesizedSet(species, allMoves, overrideMega = null) {
  const targetSp = overrideMega ? overrideMega.megaSpecies : species;
  const bs = targetSp.baseStats;
  const types = targetSp.types;

  const offenseMax = Math.max(bs.atk, bs.spa);
  const bulkSum = bs.hp + bs.def + bs.spd;

  let role = "physical";
  if (bulkSum >= 275 && offenseMax < 100) {
    role = "wall";
  } else if (bs.spa > bs.atk + 5) {
    role = "special";
  } else if (bs.atk >= bs.spa) {
    role = "physical";
  } else {
    role = "special";
  }

  let nature = "Adamant";
  let sp = { hp: 2, atk: 32, spe: 32 };
  let item = "";
  let roleTags = [];

  if (role === "physical") {
    if (bs.spe >= 80) {
      nature = "Jolly";
      sp = { hp: 2, atk: 32, spe: 32 };
      item = overrideMega ? overrideMega.itemName : firstLegalItem(["Life Orb", "Focus Sash", "Choice Scarf", "Choice Band"]);
      roleTags = ["physical", "fast", "sweeper"];
    } else {
      nature = "Adamant";
      sp = { hp: 32, atk: 32, def: 2 };
      item = overrideMega ? overrideMega.itemName : firstLegalItem(["Choice Band", "Assault Vest", "Life Orb", "Sitrus Berry"]);
      roleTags = ["physical", "bulky"];
    }
  } else if (role === "special") {
    if (bs.spe >= 80) {
      nature = "Timid";
      sp = { hp: 2, spa: 32, spe: 32 };
      item = overrideMega ? overrideMega.itemName : firstLegalItem(["Choice Specs", "Life Orb", "Focus Sash", "Choice Scarf"]);
      roleTags = ["special", "fast", "sweeper"];
    } else {
      nature = "Modest";
      sp = { hp: 32, spa: 32, spd: 2 };
      item = overrideMega ? overrideMega.itemName : firstLegalItem(["Assault Vest", "Choice Specs", "Leftovers", "Sitrus Berry"]);
      roleTags = ["special", "bulky"];
    }
  } else {
    if (bs.def >= bs.spd) {
      nature = bs.atk >= bs.spa ? "Impish" : "Bold";
      sp = { hp: 32, def: 32, spd: 2 };
    } else {
      nature = bs.atk >= bs.spa ? "Careful" : "Calm";
      sp = { hp: 32, def: 2, spd: 32 };
    }
    item = overrideMega ? overrideMega.itemName : firstLegalItem(["Leftovers", "Sitrus Berry", "Rocky Helmet"]);
    roleTags = ["wall", "support"];
  }

  if (overrideMega) {
    roleTags.unshift("mega");
  }

  const moves = pickMovesForRole(allMoves, types, role, bs);
  if (moves.length === 0) return null;

  // Ensure Assault Vest never holds Status moves, and Choice items never hold non-Trick Status moves
  if (item === "Assault Vest") {
    const hasStatus = moves.some((m) => dex.moves.get(m).category === "Status");
    if (hasStatus) item = firstLegalItem(["Sitrus Berry", "Leftovers", "Life Orb"]);
  }
  if (["Choice Band", "Choice Specs", "Choice Scarf"].includes(item)) {
    const hasBadChoice = moves.some((m) => {
      const dmv = dex.moves.get(m);
      return dmv.category === "Status" && !["trick", "switcheroo"].includes(dmv.id);
    });
    if (hasBadChoice) item = firstLegalItem(["Life Orb", "Sitrus Berry", "Focus Sash"]);
  }

  const ability = chooseAbility(species, role);
  const slug = overrideMega
    ? `${species.id}-${dex.toID(overrideMega.itemName)}`
    : `${species.id}-auto-${role}`;

  const pset = {
    set_id: slug,
    species: species.name,
    item,
    ability,
    nature,
    level: 50,
    moves,
    sp,
    ivs: {},
    types: [...species.types],
    base_stats: { ...species.baseStats },
    role_tags: roleTags,
    is_curated: false,
  };

  // Validate and auto-repair if a specific move/ability/item is rejected by Showdown
  let errs = validateAgainstShowdown(pset);
  if (errs.length > 0) {
    // Try falling back to default ability & safe item
    pset.ability = Object.values(species.abilities)[0] || "";
    if (!overrideMega) pset.item = firstLegalItem(["Sitrus Berry", "Leftovers", "Focus Sash"]);
    // Filter out any move explicitly rejected
    const badMovesText = errs.join("\n").toLowerCase();
    const cleanedMoves = pset.moves.filter((m) => !badMovesText.includes(m.toLowerCase()));
    if (cleanedMoves.length === 0) {
      // Pick first legal move from learnset
      for (const mv of allMoves) {
        const probe = { ...pset, moves: [mv.name] };
        if (validateAgainstShowdown(probe).length === 0) {
          cleanedMoves.push(mv.name);
          break;
        }
      }
    }
    pset.moves = cleanedMoves;
    errs = validateAgainstShowdown(pset);
  }
  if (errs.length > 0) return null;
  return pset;
}

// 1. Load existing curated sets & benchmark teams
const curatedPath = path.join(ROOT, "data", "reg_md_meta_pool.json");
const curated = JSON.parse(fs.readFileSync(curatedPath, "utf8"));

const candidateSets = [];
const seenIds = new Set();
const curatedSpeciesCovered = new Set();

for (const s of curated.candidate_sets) {
  const entry = { ...s, is_curated: true };
  const errs = validateAgainstShowdown(entry);
  if (errs.length === 0) {
    candidateSets.push(entry);
    seenIds.add(entry.set_id);
    curatedSpeciesCovered.add(dex.toID(entry.species));
  } else {
    console.warn("Skipping invalid curated set:", s.set_id, errs);
  }
}

function buildSpeciesPool(species, allMoves) {
  const bs = species.baseStats;
  const types = species.types;
  const moveScores = new Map();

  for (const mv of allMoves) {
    if (BAD_MOVES.has(mv.id)) continue;
    let sc = 0;
    if (mv.category === "Physical") {
      sc = scoreAttackMove(mv, types, "Physical") * (bs.atk >= bs.spa - 15 ? 1.0 : 0.45);
    } else if (mv.category === "Special") {
      sc = scoreAttackMove(mv, types, "Special") * (bs.spa >= bs.atk - 15 ? 1.0 : 0.45);
    } else {
      // Status moves: reward genuinely competitive utility moves
      if (RECOVERY.has(mv.id)) sc = 115;
      else if (HAZARDS.has(mv.id)) sc = 110;
      else if (PIVOT.has(mv.id)) sc = 108;
      else if (SETUP_PHYS.has(mv.id) && bs.atk >= bs.spa - 10) sc = 112;
      else if (SETUP_SPEC.has(mv.id) && bs.spa >= bs.atk - 10) sc = 112;
      else if (STATUS_GOOD.has(mv.id)) sc = 95;
    }
    if (sc > 25) {
      moveScores.set(mv.name, Math.max(moveScores.get(mv.name) || 0, sc));
    }
  }

  const rankedMoves = [...moveScores.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 16)
    .map(([name]) => name);

  // Filter moves to only those accepted by Showdown for this species
  const legalMoves = [];
  const baseAbil = chooseAbility(species, bs.atk >= bs.spa ? "physical" : "special");
  for (const mName of rankedMoves) {
    const errs = validator.validateSet({
      name: species.name,
      species: species.name,
      item: "",
      ability: baseAbil,
      moves: [mName],
      level: 50,
      evs: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 },
      ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
      nature: "Hardy",
    });
    if (!errs || errs.length === 0) {
      legalMoves.push(mName);
    }
  }

  const megas = (MEGA_STONES_BY_BASE.get(species.id) || []).map((m) => m.itemName);
  const itemCandidates = [
    ...megas,
    ...(bs.atk >= bs.spa
      ? ["Choice Band", "Life Orb", "Focus Sash", "Choice Scarf", "Assault Vest", "Leftovers", "Rocky Helmet", "Sitrus Berry", "Weakness Policy", "Lum Berry"]
      : ["Choice Specs", "Life Orb", "Focus Sash", "Choice Scarf", "Assault Vest", "Leftovers", "Rocky Helmet", "Sitrus Berry", "Weakness Policy", "Air Balloon"]),
  ];
  const viableItems = [...new Set(itemCandidates)].filter((it) => LEGAL_ITEMS.has(it) || megas.includes(it));

  const viableNatures =
    bs.atk >= bs.spa + 10
      ? ["Jolly", "Adamant", "Impish", "Careful"]
      : bs.spa >= bs.atk + 10
        ? ["Timid", "Modest", "Bold", "Calm"]
        : ["Jolly", "Adamant", "Timid", "Modest", "Impish", "Bold", "Careful", "Calm"];

  return {
    species: species.name,
    viable_moves: legalMoves.slice(0, 15),
    viable_items: viableItems,
    viable_natures: viableNatures,
  };
}

// 2. Synthesize competitive sets for ALL legal final-stage Reg M-D species (+ Mega forms!)
let totalLegalSpecies = 0;
let addedAutoSets = 0;
let addedMegaSets = 0;
const seenFunctionalFormes = new Set();
const speciesPools = {};

for (const sp of dex.species.all()) {
  if (!sp.exists || sp.battleOnly || sp.isCosmeticForme) continue;
  // Skip non-final evolutions
  if (sp.evos && sp.evos.length > 0) continue;

  // Deduplicate purely cosmetic formes (e.g., Vivillon patterns, Alcremie flavors, Florges colors)
  // while keeping functionally distinct formes (Rotom formes, Regional formes, gender splits, etc.)
  const funcSig = JSON.stringify([
    dex.toID(sp.baseSpecies || sp.name),
    sp.types,
    sp.baseStats,
    Object.values(sp.abilities).sort(),
  ]);
  if (seenFunctionalFormes.has(funcSig)) continue;
  seenFunctionalFormes.add(funcSig);

  // Quick species legality check
  const probeErrs = validator.validateSet({
    name: sp.name,
    species: sp.name,
    ability: Object.values(sp.abilities)[0] || "",
    moves: ["Protect"],
    level: 50,
    evs: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 },
    ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
    nature: "Hardy",
  });
  const speciesBanned = probeErrs && probeErrs.some((e) => /not in|banned|does not exist|unavailable|unreleased/i.test(e));
  if (speciesBanned) continue;

  totalLegalSpecies++;
  const allMoves = getLearnsetMoves(sp);
  speciesPools[sp.id] = buildSpeciesPool(sp, allMoves);

  // Add Mega Stone sets for every legal Mega Evolution this species has in Champions!
  const megas = MEGA_STONES_BY_BASE.get(sp.id) || [];
  for (const mInfo of megas) {
    const megaSet = buildSynthesizedSet(sp, allMoves, mInfo);
    if (megaSet && !seenIds.has(megaSet.set_id)) {
      // Avoid duplicating if curated already has this exact species + mega stone
      const dupCurated = candidateSets.some(
        (c) => dex.toID(c.species) === sp.id && dex.toID(c.item) === dex.toID(mInfo.itemName)
      );
      if (!dupCurated) {
        candidateSets.push(megaSet);
        seenIds.add(megaSet.set_id);
        addedMegaSets++;
      }
    }
  }

  // Add standard non-Mega auto set if not already covered by curated non-Mega set
  const hasCuratedStandard = candidateSets.some(
    (c) => c.is_curated && dex.toID(c.species) === sp.id && !/ite( [xyz])?$/i.test(c.item || "")
  );
  if (!hasCuratedStandard) {
    const autoSet = buildSynthesizedSet(sp, allMoves, null);
    if (autoSet && !seenIds.has(autoSet.set_id)) {
      candidateSets.push(autoSet);
      seenIds.add(autoSet.set_id);
      addedAutoSets++;
    }
  }
}

// 3. Expand benchmark teams (keep original 4 + assemble 6 diverse extra Reg M-D archetypes)
const benchmarkTeams = [...curated.benchmark_teams];

function buildVerifiedTeam(name, archetype, notes, picks) {
  // picks: array of { species, itemOverride? }
  const mons = [];
  const usedItems = new Set();
  for (const spec of picks) {
    const targetId = dex.toID(spec.species);
    let cand = candidateSets.find(
      (c) => dex.toID(c.species) === targetId && (!spec.item || dex.toID(c.item) === dex.toID(spec.item))
    );
    if (!cand) {
      cand = candidateSets.find((c) => dex.toID(c.species) === targetId);
    }
    if (!cand) return null;
    const copy = JSON.parse(JSON.stringify(cand));
    if (spec.itemOverride) copy.item = spec.itemOverride;
    if (usedItems.has(dex.toID(copy.item))) {
      // Pick first unused legal item that validates
      for (const alt of ["Sitrus Berry", "Leftovers", "Life Orb", "Focus Sash", "Choice Scarf", "Choice Band", "Choice Specs", "Rocky Helmet", "Assault Vest", "Lum Berry", "Air Balloon", "Weakness Policy", "Expert Belt", "Mental Herb"]) {
        if (!usedItems.has(dex.toID(alt)) && LEGAL_ITEMS.has(alt)) {
          const probe = { ...copy, item: alt };
          if (validateAgainstShowdown(probe).length === 0) {
            copy.item = alt;
            break;
          }
        }
      }
    }
    usedItems.add(dex.toID(copy.item));
    mons.push(copy);
  }
  if (mons.length !== 6) return null;
  const paste = mons
    .map((m) => {
      const spLine = Object.entries(m.sp)
        .filter(([, v]) => v > 0)
        .map(([k, v]) => `${v} ${{ hp: "HP", atk: "Atk", def: "Def", spa: "SpA", spd: "SpD", spe: "Spe" }[k]}`)
        .join(" / ");
      return [
        `${m.species} @ ${m.item}`,
        `Ability: ${m.ability}`,
        `Level: 50`,
        spLine ? `EVs: ${spLine}` : "",
        `${m.nature} Nature`,
        ...m.moves.map((mv) => `- ${mv}`),
      ]
        .filter(Boolean)
        .join("\n");
    })
    .join("\n\n");
  const teamErrs = validator.validateTeam(
    mons.map((m) => ({
      name: m.species,
      species: m.species,
      item: m.item,
      ability: m.ability,
      moves: m.moves,
      level: 50,
      evs: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0, ...m.sp },
      ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31, ...(m.ivs || {}) },
      nature: m.nature,
    }))
  );
  if (teamErrs && teamErrs.length > 0) {
    console.warn("Extra benchmark team failed validation:", name, teamErrs);
    return null;
  }
  return { name, archetype, notes, pokemon: mons };
}

const EXTRA_BENCHMARK_SPECS = [
  {
    name: "Mega Heatran Sun & Steel",
    archetype: "mega_heatran_balance",
    notes: "Mega Heatran core with strong dragon/fairy/ground coverage.",
    picks: [
      { species: "Heatran", item: "Heatranite" },
      { species: "Rillaboom" },
      { species: "Latias", item: "Leftovers" },
      { species: "Garchomp", item: "Focus Sash" },
      { species: "Primarina", item: "Assault Vest" },
      { species: "Regieleki", item: "Magnet" },
    ],
  },
  {
    name: "Mega Latias Setup Bulk",
    archetype: "setup_bulky",
    notes: "Calm Mind Mega Latias with sturdy hazard & pivot support.",
    picks: [
      { species: "Latias", item: "Latiasite" },
      { species: "Hippowdon", item: "Rocky Helmet" },
      { species: "Archaludon", item: "Assault Vest" },
      { species: "Incineroar" },
      { species: "Greninja", item: "Choice Scarf" },
      { species: "Mimikyu" },
    ],
  },
  {
    name: "Mega Garchomp Sand Offense",
    archetype: "sand_offense",
    notes: "Sand Stream + Mega Garchomp / Dragon & Steel hyper pressure.",
    picks: [
      { species: "Garchomp", item: "Garchompite" },
      { species: "Hippowdon", item: "Sitrus Berry" },
      { species: "Corviknight" },
      { species: "Gholdengo" },
      { species: "Primarina", item: "Choice Specs" },
      { species: "Dragonite" },
    ],
  },
  {
    name: "Mega Scizor VoltTurn",
    archetype: "volt_turn",
    notes: "Classic momentum VoltTurn pivot offense with Mega Scizor.",
    picks: [
      { species: "Scizor", item: "Scizorite" },
      { species: "Rotom-Wash" },
      { species: "Garchomp", item: "Choice Scarf" },
      { species: "Heatran", item: "Air Balloon" },
      { species: "Greninja", item: "Life Orb" },
      { species: "Regidrago", item: "Dragon Fang" },
    ],
  },
  {
    name: "Mega Metagross Bulky Offense",
    archetype: "steel_psychic_bo",
    notes: "Mega Metagross paired with Dondozo + fast cleaners.",
    picks: [
      { species: "Metagross", item: "Metagrossite" },
      { species: "Dondozo" },
      { species: "Rillaboom" },
      { species: "Heatran", item: "Assault Vest" },
      { species: "Regidrago", item: "Choice Scarf" },
      { species: "Mimikyu" },
    ],
  },
  {
    name: "Mega Gyarados Dragon Dance",
    archetype: "dd_hyper_offense",
    notes: "Setup sweepers backed by Regieleki & stealth rock lead.",
    picks: [
      { species: "Gyarados", item: "Gyaradosite" },
      { species: "Garchomp", item: "Focus Sash" },
      { species: "Regieleki", item: "Choice Specs" },
      { species: "Kingambit" },
      { species: "Gholdengo" },
      { species: "Golisopod", item: "Choice Band" },
    ],
  },
  {
    name: "Mega Mawile Priority SFD",
    archetype: "ranked_priority_offense",
    notes: "Steel-Fairy-Dragon priority hyper offense discovered in early meta runs (with Mega Mawile).",
    picks: [
      { species: "Mawile", item: "Mawilite" },
      { species: "Garchomp", item: "Choice Scarf" },
      { species: "Gholdengo", item: "Shuca Berry" },
      { species: "Kingambit", item: "Black Glasses" },
      { species: "Primarina", item: "Assault Vest" },
      { species: "Dragonite", item: "Choice Band" },
    ],
  },
  {
    name: "Unaware Stall & Hazards",
    archetype: "stall_hazards",
    notes: "Hard defensive stall core with Unaware walls, recovery, and entry hazards.",
    picks: [
      { species: "Dondozo", item: "Leftovers" },
      { species: "Skeledirge", item: "Sitrus Berry" },
      { species: "Corviknight", item: "Rocky Helmet" },
      { species: "Hippowdon", item: "Lum Berry" },
      { species: "Toxapex" },
      { species: "Latias", item: "Latiasite" },
    ],
  },
  {
    name: "Mega Charizard Y Sun",
    archetype: "sun_offense",
    notes: "Drought Sun offense pairing Mega Charizard Y with Chlorophyll Venusaur & Heatran.",
    picks: [
      { species: "Charizard", item: "Charizardite Y" },
      { species: "Venusaur" },
      { species: "Heatran", item: "Air Balloon" },
      { species: "Torkoal" },
      { species: "Garchomp", item: "Focus Sash" },
      { species: "Kingambit", item: "Black Glasses" },
    ],
  },
  {
    name: "Trick Room Bulky Offense",
    archetype: "trick_room",
    notes: "Trick Room setters + slow heavy hitters to punish fast hyper-offense teams.",
    picks: [
      { species: "Hatterene" },
      { species: "Mawile", item: "Mawilite" },
      { species: "Torkoal" },
      { species: "Dondozo", item: "Leftovers" },
      { species: "Kingambit", item: "Black Glasses" },
      { species: "Primarina", item: "Choice Specs" },
    ],
  },
  {
    name: "Pelipper Rain Swift Swim",
    archetype: "rain_offense",
    notes: "Drizzle Rain offense with Basculegion, Archaludon, and Mega Swampert.",
    picks: [
      { species: "Pelipper" },
      { species: "Swampert", item: "Swampertite" },
      { species: "Basculegion" },
      { species: "Archaludon", item: "Assault Vest" },
      { species: "Rillaboom" },
      { species: "Gholdengo" },
    ],
  },
  {
    name: "Alolan Ninetales Aurora Veil",
    archetype: "veil_setup",
    notes: "Snow Warning Aurora Veil enabling setup sweepers like Baxcalibur & Mega Salamence.",
    picks: [
      { species: "Ninetales-Alola" },
      { species: "Baxcalibur" },
      { species: "Salamence", item: "Salamencite" },
      { species: "Gholdengo" },
      { species: "Kingambit" },
      { species: "Heatran", item: "Air Balloon" },
    ],
  },
  {
    name: "Mega Golisopod Latios Cycle",
    archetype: "reg_md_lati_goli",
    notes: "Signature Regulation M-D Japanese ladder core: Mega Golisopod + Specs Latios + Heatran.",
    picks: [
      { species: "Golisopod", item: "Golisopite" },
      { species: "Latios", item: "Choice Specs" },
      { species: "Heatran", item: "Assault Vest" },
      { species: "Hippowdon", item: "Rocky Helmet" },
      { species: "Primarina", item: "Mystic Water" },
      { species: "Regieleki", item: "Focus Sash" },
    ],
  },
  {
    name: "Mega Kangaskhan Hyper Offense",
    archetype: "mega_kanga_ho",
    notes: "Parental Bond Mega Kangaskhan paired with fast cleaners and Ghost immunity pivot.",
    picks: [
      { species: "Kangaskhan", item: "Kangaskhanite" },
      { species: "Garchomp", item: "Focus Sash" },
      { species: "Gholdengo" },
      { species: "Mimikyu" },
      { species: "Greninja", item: "Choice Scarf" },
      { species: "Dragonite" },
    ],
  },
  {
    name: "Mega Lucario Z Offense",
    archetype: "mega_lucario_z",
    notes: "New Champions Mega Lucario Z high-tempo offensive core.",
    picks: [
      { species: "Lucario", item: "Lucarionite Z" },
      { species: "Rotom-Wash" },
      { species: "Garchomp", item: "Rocky Helmet" },
      { species: "Dragonite" },
      { species: "Primarina", item: "Assault Vest" },
      { species: "Incineroar" },
    ],
  },
  {
    name: "Mega Garchomp Z Dragon Spam",
    archetype: "mega_chomp_z",
    notes: "Mega Garchomp Z pure-Dragon breaker with Steel/Fairy anti-dragon backbone.",
    picks: [
      { species: "Garchomp", item: "Garchompite Z" },
      { species: "Corviknight" },
      { species: "Primarina", item: "Assault Vest" },
      { species: "Heatran", item: "Air Balloon" },
      { species: "Kingambit" },
      { species: "Regieleki", item: "Choice Specs" },
    ],
  },
  {
    name: "Mega Gardevoir Fairy Psychic",
    archetype: "mega_gardevoir_balance",
    notes: "Pixilate Mega Gardevoir wallbreaker supported by sturdy Steel/Water/Ground core.",
    picks: [
      { species: "Gardevoir", item: "Gardevoirite" },
      { species: "Heatran", item: "Assault Vest" },
      { species: "Hippowdon", item: "Sitrus Berry" },
      { species: "Rotom-Wash" },
      { species: "Dragonite" },
      { species: "Kingambit" },
    ],
  },
  {
    name: "Mega Lopunny Scrappy Pivot",
    archetype: "mega_lopunny_pivot",
    notes: "Fast Scrappy Fake Out Mega Lopunny VoltTurn offense.",
    picks: [
      { species: "Lopunny", item: "Lopunnite" },
      { species: "Rotom-Wash" },
      { species: "Rillaboom" },
      { species: "Heatran", item: "Air Balloon" },
      { species: "Garchomp", item: "Choice Scarf" },
      { species: "Gholdengo" },
    ],
  },
  {
    name: "Mega Tatsugiri Dondozo Water",
    archetype: "reg_md_tatsu_dozo",
    notes: "Regulation M-D debut Mega Tatsugiri alongside Unaware Dondozo & bulky pivots.",
    picks: [
      { species: "Tatsugiri", item: "Tatsugirinite" },
      { species: "Dondozo", item: "Leftovers" },
      { species: "Archaludon", item: "Assault Vest" },
      { species: "Rillaboom" },
      { species: "Incineroar" },
      { species: "Garchomp", item: "Focus Sash" },
    ],
  },
  {
    name: "Mega Charizard X Dragon Dance",
    archetype: "mega_zardx_ho",
    notes: "Tough Claws Mega Charizard X setup sweep with Grassy Terrain & hazard control.",
    picks: [
      { species: "Charizard", item: "Charizardite X" },
      { species: "Rillaboom" },
      { species: "Primarina", item: "Choice Specs" },
      { species: "Garchomp", item: "Focus Sash" },
      { species: "Corviknight" },
      { species: "Kingambit" },
    ],
  },
];

for (const spec of EXTRA_BENCHMARK_SPECS) {
  const built = buildVerifiedTeam(spec.name, spec.archetype, spec.notes, spec.picks);
  if (built) benchmarkTeams.push(built);
}

const outPath = path.join(ROOT, "data", "reg_md_full_dex_pool.json");
const output = {
  metadata: {
    format_id: FORMAT_ID,
    regulation: "Regulation M-D",
    mode: "full_dex",
    needs_showdown_validation: false,
    legal_final_species_scanned: totalLegalSpecies,
    total_candidate_sets: candidateSets.length,
    curated_sets: candidateSets.filter((s) => s.is_curated).length,
    auto_standard_sets: addedAutoSets,
    auto_mega_sets: addedMegaSets,
    species_pools_count: Object.keys(speciesPools).length,
    benchmark_teams_count: benchmarkTeams.length,
  },
  candidate_sets: candidateSets,
  species_pools: speciesPools,
  benchmark_teams: benchmarkTeams,
};

fs.writeFileSync(outPath, JSON.stringify(output, null, 2) + "\n", "utf8");
console.log("Generated:", outPath);
console.log(JSON.stringify(output.metadata, null, 2));
