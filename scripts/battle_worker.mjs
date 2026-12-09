#!/usr/bin/env node
/**
 * Persistent Pokémon Showdown worker for high-throughput battles, packing, and validation.
 *
 * Loads Showdown's Dex + BattleStream ONCE into memory and handles unlimited
 * sequential requests over newline-delimited JSON (NDJSON) on stdin/stdout.
 * Eliminates the ~1.2s per-battle Node.js startup overhead (5-15x faster!).
 */

import readline from "node:readline";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const showdownDir = process.argv[2] || path.join(process.cwd(), "third_party", "pokemon-showdown");

const sim = require(path.join(showdownDir, "dist", "sim", "index.js"));
const { BattleStream, Teams } = sim;
const { TeamValidator } = require(path.join(showdownDir, "dist", "sim", "team-validator.js"));

const validatorCache = new Map();
function getValidator(formatId) {
  let tv = validatorCache.get(formatId);
  if (!tv) {
    tv = new TeamValidator(formatId);
    validatorCache.set(formatId, tv);
  }
  return tv;
}

function send(obj) {
  process.stdout.write(JSON.stringify(obj) + "\n");
}

let activeStream = null;
let battlePumpDone = Promise.resolve();

async function startBattle(msg) {
  // Clean up any previous unfinished stream
  if (activeStream) {
    try {
      activeStream.destroy();
    } catch {
      // ignore
    }
    activeStream = null;
  }

  const stream = new BattleStream();
  activeStream = stream;

  battlePumpDone = (async () => {
    try {
      for await (const chunk of stream) {
        if (activeStream !== stream) break;
        const lines = String(chunk).replace(/\r/g, "").split("\n").filter((l) => l.length > 0);
        if (lines.length > 0) {
          send({ event: "chunk", lines });
        }
      }
      if (activeStream === stream) {
        send({ event: "done" });
      }
    } catch (err) {
      send({ event: "error", message: String(err && err.stack ? err.stack : err) });
    } finally {
      if (activeStream === stream) {
        activeStream = null;
      }
    }
  })();

  const startSpec = { formatid: msg.format };
  if (msg.seed) startSpec.seed = msg.seed;
  stream.write(`>start ${JSON.stringify(startSpec)}`);
  stream.write(`>player p1 ${JSON.stringify(msg.p1)}`);
  stream.write(`>player p2 ${JSON.stringify(msg.p2)}`);
}

const rl = readline.createInterface({
  input: process.stdin,
  crlfDelay: Infinity,
});

rl.on("line", (rawLine) => {
  const trimmed = rawLine.trim();
  if (!trimmed) return;

  let msg;
  try {
    msg = JSON.parse(trimmed);
  } catch (err) {
    send({ ok: false, error: `Invalid JSON: ${err.message}` });
    return;
  }

  try {
    if (msg.cmd === "ping") {
      send({ ok: true, pong: true });
    } else if (msg.cmd === "pack") {
      const imported = Teams.import(msg.paste || "");
      const packed = Teams.pack(imported);
      send({ ok: true, packed: packed || "" });
    } else if (msg.cmd === "validate") {
      const tv = getValidator(msg.format);
      const imported = Teams.import(msg.paste || "");
      const problems = tv.validateTeam(imported);
      if (!problems || problems.length === 0) {
        send({ ok: true, valid: true, errors: [] });
      } else {
        send({ ok: true, valid: false, errors: problems });
      }
    } else if (msg.cmd === "battle_start") {
      startBattle(msg);
    } else if (msg.cmd === "write") {
      if (activeStream) {
        activeStream.write(msg.line);
      }
    } else if (msg.cmd === "battle_abort") {
      if (activeStream) {
        try {
          activeStream.destroy();
        } catch {
          // ignore
        }
        activeStream = null;
      }
      send({ ok: true, aborted: true });
    } else if (msg.cmd === "quit") {
      rl.close();
      process.exit(0);
    } else {
      send({ ok: false, error: `Unknown cmd: ${msg.cmd}` });
    }
  } catch (err) {
    send({ ok: false, error: String(err && err.stack ? err.stack : err) });
  }
});

// Signal ready as soon as Showdown modules are loaded
send({ event: "ready" });
