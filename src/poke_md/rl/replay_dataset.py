"""Offline dataset collection for Regulation M-D imitation / offline RL.

Two data sources are supported:

1. **Self-play** via :class:`ShowdownBridge` with :class:`RecordingAgentWrapper`, which records
   the exact observations, legal masks and chosen actions of each player.
2. **Public Pokemon Showdown replays** (``replay.pokemonshowdown.com``). Public ``.log`` files do
   not contain private ``|request|`` payloads, so :func:`parse_public_replay_log` reconstructs a
   synthetic :class:`RequestState` for each side from information revealed over the whole game.
"""

from __future__ import annotations

import copy
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional, Sequence, Union

from poke_md.agents.base import BattleAgent
from poke_md.rl.encoder import StateEncoder, action_to_index, preview_to_index
from poke_md.showdown.protocol import (
    BattleState,
    MoveOption,
    ObservedPokemon,
    OwnPokemonSlot,
    RequestState,
    normalize_id,
    parse_species_from_details,
)

if TYPE_CHECKING:
    from poke_md.mechanics.team import Team
    from poke_md.showdown.bridge import ShowdownBridge

PathLike = Union[str, Path]

REPLAY_BASE_URL = "https://replay.pokemonshowdown.com"
USER_AGENT = "poke-md-research/0.1 (offline imitation dataset; polite crawler)"
_REPLAY_ID_RE = re.compile(r"^[a-z0-9]+-[0-9]+(-[a-z0-9]+pw)?$")


# ---------------------------------------------------------------------------
# Sample dataclasses
# ---------------------------------------------------------------------------
@dataclass
class PreviewSample:
    """One Team Preview (6 -> 3) decision."""

    obs: list[float]
    action_idx: int
    reward: float
    source: str = "selfplay"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PreviewSample":
        return cls(
            obs=[float(x) for x in data["obs"]],
            action_idx=int(data["action_idx"]),
            reward=float(data["reward"]),
            source=str(data.get("source", "selfplay")),
        )


@dataclass
class BattleStepSample:
    """One in-battle decision (move / mega move / switch)."""

    obs: list[float]
    legal_mask: list[bool]
    action_idx: int
    reward: float
    turn: int
    source: str = "selfplay"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BattleStepSample":
        return cls(
            obs=[float(x) for x in data["obs"]],
            legal_mask=[bool(x) for x in data["legal_mask"]],
            action_idx=int(data["action_idx"]),
            reward=float(data["reward"]),
            turn=int(data.get("turn", 0)),
            source=str(data.get("source", "selfplay")),
        )


# ---------------------------------------------------------------------------
# JSONL I/O
# ---------------------------------------------------------------------------
def save_samples_jsonl(
    samples: Iterable[Union[PreviewSample, BattleStepSample]],
    path: PathLike,
) -> Path:
    """Write samples as one JSON object per line. Parent directories are created."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.to_dict(), separators=(",", ":")) + "\n")
    return out


def _iter_jsonl(path: PathLike) -> Iterable[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_preview_samples_jsonl(path: PathLike) -> list[PreviewSample]:
    return [PreviewSample.from_dict(d) for d in _iter_jsonl(path)]


def load_battle_samples_jsonl(path: PathLike) -> list[BattleStepSample]:
    return [BattleStepSample.from_dict(d) for d in _iter_jsonl(path)]


# ---------------------------------------------------------------------------
# Self-play recording
# ---------------------------------------------------------------------------
class RecordingAgentWrapper(BattleAgent):
    """Transparent wrapper that records (obs, mask, action) of an inner agent's decisions.

    Rewards are unknown until the battle ends, so steps are kept pending until
    :meth:`finalize` is called with the final outcome.
    """

    def __init__(self, inner: BattleAgent, encoder: StateEncoder, source: str = "selfplay") -> None:
        super().__init__(name=f"Recording({inner.name})")
        self.inner = inner
        self.encoder = encoder
        self.source = source
        self._pending_preview: list[tuple[list[float], int]] = []
        self._pending_steps: list[tuple[list[float], list[bool], int, int]] = []

    def reset(self, side_id: str) -> None:
        super().reset(side_id)
        self.inner.reset(side_id)
        self._pending_preview = []
        self._pending_steps = []

    def choose_team_preview(self, state: BattleState, req: RequestState) -> str:
        cmd = self.inner.choose_team_preview(state, req)
        try:
            idx = preview_to_index(cmd)
            if idx >= 0:
                obs = self.encoder.encode_team_preview(state, req, self.side_id)
                self._pending_preview.append((obs, idx))
        except Exception:
            pass  # recording must never break the battle
        return cmd

    def choose_action(self, state: BattleState, req: RequestState) -> str:
        action = self.inner.choose_action(state, req)
        try:
            idx = action_to_index(action)
            if idx >= 0:
                mask = self.encoder.encode_legal_mask(req)
                if mask[idx]:
                    obs = self.encoder.encode_battle_state(state, req, self.side_id)
                    self._pending_steps.append((obs, mask, idx, int(state.turn)))
        except Exception:
            pass
        return action

    @property
    def num_pending(self) -> tuple[int, int]:
        return len(self._pending_preview), len(self._pending_steps)

    def finalize(self, outcome_reward: float) -> tuple[list[PreviewSample], list[BattleStepSample]]:
        """Attach the final outcome reward to all pending decisions and clear the buffer."""
        r = float(outcome_reward)
        previews = [PreviewSample(obs=o, action_idx=a, reward=r, source=self.source) for o, a in self._pending_preview]
        steps = [
            BattleStepSample(obs=o, legal_mask=m, action_idx=a, reward=r, turn=t, source=self.source)
            for o, m, a, t in self._pending_steps
        ]
        self._pending_preview = []
        self._pending_steps = []
        return previews, steps


def _outcome_rewards(winner_side: Optional[str]) -> tuple[float, float]:
    if winner_side == "p1":
        return 1.0, 0.0
    if winner_side == "p2":
        return 0.0, 1.0
    return 0.5, 0.5


def collect_selfplay_dataset(
    bridge: ShowdownBridge,
    teams: Sequence[Team],
    agent_factory: Callable[[], BattleAgent],
    encoder: StateEncoder,
    n_games: int = 40,
    num_workers: int = 4,
    seed: int = 42,
    output_dir: Optional[PathLike] = None,
) -> tuple[list[PreviewSample], list[BattleStepSample]]:
    """Run ``n_games`` self-play battles in parallel and return recorded samples.

    Winner decisions get reward ``1.0``, loser ``0.0``, ties / aborted games ``0.5``.
    Games that raise are skipped. When ``output_dir`` is given, ``preview_samples.jsonl``
    and ``battle_samples.jsonl`` are written there.
    """
    if not teams:
        raise ValueError("collect_selfplay_dataset requires at least one team")

    packed = [bridge.pack_team(t) for t in teams]  # pack once, reuse in every game
    rng = random.Random(seed)
    jobs: list[tuple[int, int, int, list[int]]] = []
    for g in range(n_games):
        i1 = rng.randrange(len(teams))
        i2 = rng.randrange(len(teams))
        battle_seed = [rng.randrange(1, 65536) for _ in range(4)]
        jobs.append((g, i1, i2, battle_seed))

    def _play(job: tuple[int, int, int, list[int]]) -> tuple[int, list[PreviewSample], list[BattleStepSample]]:
        g, i1, i2, battle_seed = job
        w1 = RecordingAgentWrapper(agent_factory(), encoder)
        w2 = RecordingAgentWrapper(agent_factory(), encoder)
        result = bridge.run_battle(
            teams[i1],
            teams[i2],
            w1,
            w2,
            seed=battle_seed,
            team1_packed=packed[i1],
            team2_packed=packed[i2],
        )
        r1, r2 = _outcome_rewards(result.winner_side)
        p1, s1 = w1.finalize(r1)
        p2, s2 = w2.finalize(r2)
        return g, p1 + p2, s1 + s2

    results: dict[int, tuple[list[PreviewSample], list[BattleStepSample]]] = {}
    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        futures = [pool.submit(_play, job) for job in jobs]
        for fut in as_completed(futures):
            try:
                g, prev, steps = fut.result()
            except Exception:
                continue
            results[g] = (prev, steps)

    preview_samples: list[PreviewSample] = []
    battle_samples: list[BattleStepSample] = []
    for g in sorted(results):  # deterministic order regardless of completion order
        preview_samples.extend(results[g][0])
        battle_samples.extend(results[g][1])

    if output_dir is not None:
        out = Path(output_dir)
        save_samples_jsonl(preview_samples, out / "preview_samples.jsonl")
        save_samples_jsonl(battle_samples, out / "battle_samples.jsonl")

    return preview_samples, battle_samples


# ---------------------------------------------------------------------------
# Public Showdown replay scraper
# ---------------------------------------------------------------------------
def _http_get(url: str, timeout: float) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return raw.decode("utf-8", errors="replace")


def _is_valid_replay_id(replay_id: str) -> bool:
    return bool(_REPLAY_ID_RE.match(replay_id))


def fetch_showdown_replay_ids(format_id: str, max_pages: int = 3, timeout: float = 10.0) -> list[str]:
    """Return public replay ids for ``format_id``. Network / parse errors end paging gracefully."""
    fmt = normalize_id(format_id)
    ids: list[str] = []
    seen: set[str] = set()
    for page in range(1, max(1, max_pages) + 1):
        url = f"{REPLAY_BASE_URL}/search.json?" + urllib.parse.urlencode({"format": fmt, "page": page})
        try:
            payload = json.loads(_http_get(url, timeout))
        except (urllib.error.URLError, OSError, ValueError):
            break
        if not isinstance(payload, list) or not payload:
            break
        new = 0
        for entry in payload:
            rid = str(entry.get("id", "")) if isinstance(entry, dict) else ""
            if rid and rid not in seen and _is_valid_replay_id(rid):
                seen.add(rid)
                ids.append(rid)
                new += 1
        if new == 0:
            break
        if page < max_pages:
            time.sleep(0.5)  # be polite to the replay server
    return ids


def fetch_showdown_replay_log(replay_id: str, timeout: float = 10.0) -> str:
    """Download the raw battle ``.log`` of a public replay. Raises ``ValueError`` on a bad id."""
    if not _is_valid_replay_id(replay_id):
        raise ValueError(f"Invalid replay id: {replay_id!r}")
    return _http_get(f"{REPLAY_BASE_URL}/{replay_id}.log", timeout)


def download_public_replays(
    format_id: str,
    output_dir: PathLike,
    max_replays: int = 50,
    max_pages: int = 5,
) -> list[Path]:
    """Download up to ``max_replays`` public logs into ``output_dir/<id>.log`` (cached on disk)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for rid in fetch_showdown_replay_ids(format_id, max_pages=max_pages)[:max_replays]:
        dest = out / f"{rid}.log"
        if dest.exists() and dest.stat().st_size > 0:
            paths.append(dest)
            continue
        try:
            text = fetch_showdown_replay_log(rid)
        except (urllib.error.URLError, OSError, ValueError):
            continue
        if "|win|" not in text and "|tie" not in text:
            continue  # unfinished / unusable battle
        dest.write_text(text, encoding="utf-8")
        paths.append(dest)
        time.sleep(0.5)
    return paths


# ---------------------------------------------------------------------------
# Public replay log parsing
# ---------------------------------------------------------------------------
_FORCED_SWITCH_ITEMS = {"ejectbutton", "ejectpack"}
_FORCED_SWITCH_ABILITIES = {"emergencyexit", "wimpout"}


def _base_key(species: str) -> str:
    return normalize_id(species.split("-Mega")[0])


def _side_of(ident: str) -> Optional[str]:
    if ident.startswith("p1"):
        return "p1"
    if ident.startswith("p2"):
        return "p2"
    return None


def _nickname_of(ident: str) -> str:
    return ident.split(": ", 1)[1].strip() if ": " in ident else ident.strip()


def _has_from_tag(parts: Sequence[str]) -> bool:
    return any(p.startswith("[from]") for p in parts)


@dataclass
class _SideKnowledge:
    """Everything a side revealed over the whole game (hindsight = the player's own knowledge)."""

    player_name: str = ""
    preview: list[str] = field(default_factory=list)
    brought: list[str] = field(default_factory=list)  # base keys in first-seen order
    species_name: dict[str, str] = field(default_factory=dict)  # base key -> display species
    nick_to_key: dict[str, str] = field(default_factory=dict)
    moves: dict[str, list[str]] = field(default_factory=dict)
    item: dict[str, str] = field(default_factory=dict)
    ability: dict[str, str] = field(default_factory=dict)


def _scan_knowledge(lines: Sequence[str]) -> tuple[dict[str, _SideKnowledge], Optional[str], bool]:
    """First pass: collect per-side teams, brought Pokemon, moves, items and the winner."""
    know = {"p1": _SideKnowledge(), "p2": _SideKnowledge()}
    winner: Optional[str] = None
    tie = False

    def key_for(ident: str) -> tuple[Optional[str], Optional[str]]:
        side = _side_of(ident)
        if side is None:
            return None, None
        return side, know[side].nick_to_key.get(_nickname_of(ident))

    for line in lines:
        try:
            parts = line.split("|")
            if len(parts) < 2:
                continue
            tag = parts[1]
            if tag == "player" and len(parts) >= 4 and parts[2] in know:
                if parts[3]:
                    know[parts[2]].player_name = parts[3]
            elif tag == "poke" and len(parts) >= 4 and parts[2] in know:
                know[parts[2]].preview.append(parse_species_from_details(parts[3]))
            elif tag in ("switch", "drag", "replace") and len(parts) >= 4:
                side = _side_of(parts[2])
                if side is None:
                    continue
                sk = know[side]
                species = parse_species_from_details(parts[3])
                key = _base_key(species)
                sk.nick_to_key[_nickname_of(parts[2])] = key
                if key not in sk.species_name or "-Mega" in sk.species_name[key]:
                    sk.species_name[key] = species.split("-Mega")[0]
                if key not in sk.brought:
                    sk.brought.append(key)
            elif tag == "move" and len(parts) >= 4:
                side, key = key_for(parts[2])
                if side is None or key is None or _has_from_tag(parts[4:]):
                    continue
                move = parts[3].strip()
                if not move or normalize_id(move) == "struggle":
                    continue
                mlist = know[side].moves.setdefault(key, [])
                if move not in mlist:
                    mlist.append(move)
            elif tag == "-mega" and len(parts) >= 5:
                side, key = key_for(parts[2])
                if side is not None and key is not None and parts[4]:
                    know[side].item[key] = parts[4]
            elif tag in ("-item", "-enditem") and len(parts) >= 4:
                side, key = key_for(parts[2])
                if side is not None and key is not None and key not in know[side].item:
                    know[side].item[key] = parts[3]
            elif tag == "-ability" and len(parts) >= 4:
                side, key = key_for(parts[2])
                if side is not None and key is not None and key not in know[side].ability:
                    know[side].ability[key] = parts[3]
            elif tag == "win" and len(parts) >= 3:
                winner = parts[2]
            elif tag == "tie":
                tie = True

            if tag in ("-damage", "-heal") and len(parts) >= 5:
                side, key = key_for(parts[2])
                if side is None or key is None:
                    continue
                for extra in parts[4:]:
                    if extra.startswith("[from] item: ") and key not in know[side].item:
                        know[side].item[key] = extra[len("[from] item: "):].strip()
                    elif extra.startswith("[from] ability: ") and key not in know[side].ability:
                        know[side].ability[key] = extra[len("[from] ability: "):].strip()
        except Exception:
            continue
    return know, winner, tie


def _preview_index_of(sk: _SideKnowledge, key: str) -> int:
    """1-based preview slot of a brought base key, or -1."""
    for i, sp in enumerate(sk.preview, start=1):
        if _base_key(sp) == key:
            return i
    # forme mismatch (e.g. preview "Rotom-*" or "Urshifu-*"): fall back to base species prefix
    for i, sp in enumerate(sk.preview, start=1):
        base = normalize_id(sp.split("-")[0])
        if base and key.startswith(base):
            return i
    return -1


def _mega_stone(item: str) -> bool:
    low = item.strip().lower()
    return bool(low) and low != "eviolite" and bool(re.search(r"ite( [xyz])?$", low))


def _synthetic_preview_request(side_id: str, sk: _SideKnowledge) -> RequestState:
    party: list[OwnPokemonSlot] = []
    for i, sp in enumerate(sk.preview[:6], start=1):
        key = _base_key(sp)
        party.append(
            OwnPokemonSlot(
                slot=i,
                ident=f"{side_id}: {sp}",
                species=sp,
                hp_frac=1.0,
                hp_current=100,
                hp_max=100,
                status=None,
                fainted=False,
                active=False,
                stats={},
                moves=[normalize_id(m) for m in sk.moves.get(key, [])[:4]],
                ability=normalize_id(sk.ability.get(key, "")),
                item=sk.item.get(key, ""),
            )
        )
    return RequestState(rqid=0, side_id=side_id, team_preview=True, max_team_size=3, party=party)


def _find_observed(state: BattleState, side_id: str, key: str) -> Optional[ObservedPokemon]:
    for mon in state.sides[side_id].team.values():
        if _base_key(mon.species) == key:
            return mon
    return None


def _synthetic_battle_request(
    state: BattleState,
    side_id: str,
    sk: _SideKnowledge,
    force_switch: bool,
) -> tuple[RequestState, Optional[str]]:
    """Build a RequestState for ``side_id`` from the public state + hindsight team knowledge.

    Returns the request and the active Pokemon's base key.
    """
    side = state.sides[side_id]
    active_obs = side.active_pokemon
    active_key = _base_key(active_obs.species) if active_obs else None

    party: list[OwnPokemonSlot] = []
    for i, key in enumerate(sk.brought[:6], start=1):
        obs = _find_observed(state, side_id, key)
        hp = obs.hp_frac if obs else 1.0
        fainted = obs.fainted if obs else False
        status = obs.status if obs and obs.status != "fnt" else None
        party.append(
            OwnPokemonSlot(
                slot=i,
                ident=f"{side_id}: {sk.species_name.get(key, key)}",
                species=obs.species if obs else sk.species_name.get(key, key),
                hp_frac=hp,
                hp_current=int(round(hp * 100)),
                hp_max=100,
                status=status,
                fainted=fainted,
                active=(key == active_key),
                stats={},
                moves=[normalize_id(m) for m in sk.moves.get(key, [])[:4]],
                ability=normalize_id(sk.ability.get(key, "")),
                item=sk.item.get(key, ""),
            )
        )

    moves: list[MoveOption] = []
    can_mega = False
    if active_key is not None and not force_switch:
        for m_idx, name in enumerate(sk.moves.get(active_key, [])[:4], start=1):
            moves.append(MoveOption(slot=m_idx, move_id=normalize_id(name), move_name=name, pp=8, max_pp=8))
        can_mega = (
            not side.mega_used
            and active_obs is not None
            and not active_obs.is_mega
            and _mega_stone(sk.item.get(active_key, ""))
        )

    req = RequestState(
        rqid=state.turn,
        side_id=side_id,
        force_switch=force_switch,
        can_mega_evo=can_mega,
        moves=moves,
        party=party,
    )
    return req, active_key


def parse_public_replay_log(
    log_text: str,
    encoder: StateEncoder,
    source: str = "showdown_replay",
) -> tuple[list[PreviewSample], list[BattleStepSample]]:
    """Convert a raw public Showdown ``.log`` into preview + battle samples for both sides.

    * The 3 brought Pokemon and the lead are inferred from switch-ins (lead = first switch).
      If fewer than 3 brought Pokemon were revealed, the preview sample for that side is skipped.
    * Each turn, a side's decision is its first non-``[from]`` move (with Mega if it Mega Evolved
      that turn) or a voluntary switch. Replacement switches after faints / pivots / Eject Button
      are recorded as forced-switch decisions. Unobservable decisions (``|cant|``, locked moves)
      are skipped.
    * Reward: winner 1.0, loser 0.0, tie 0.5. Logs without a result yield no samples.
    """
    lines = [ln.strip("\r") for ln in (log_text or "").splitlines() if ln.startswith("|")]
    know, winner, tie = _scan_knowledge(lines)

    rewards: dict[str, float]
    if tie:
        rewards = {"p1": 0.5, "p2": 0.5}
    elif winner is not None and winner == know["p1"].player_name:
        rewards = {"p1": 1.0, "p2": 0.0}
    elif winner is not None and winner == know["p2"].player_name:
        rewards = {"p1": 0.0, "p2": 1.0}
    else:
        return [], []

    preview_samples: list[PreviewSample] = []
    battle_samples: list[BattleStepSample] = []

    state = BattleState()
    preview_done = False

    # Per-turn bookkeeping
    snapshot: Optional[BattleState] = None
    acted = {"p1": True, "p2": True}  # True before turn 1: initial leads are not decisions
    pending_mega = {"p1": False, "p2": False}
    force_next = {"p1": False, "p2": False}

    def snap() -> BattleState:
        state.log.clear()  # the protocol log is not needed and would make deepcopy O(n^2)
        return copy.deepcopy(state)

    def emit_preview() -> None:
        for side_id in ("p1", "p2"):
            sk = know[side_id]
            if len(sk.preview) < 3 or len(sk.brought) < 3:
                continue
            slots = [_preview_index_of(sk, k) for k in sk.brought[:3]]
            if any(s < 0 for s in slots) or len(set(slots)) != 3:
                continue
            idx = preview_to_index("".join(str(s) for s in slots))
            if idx < 0:
                continue
            req = _synthetic_preview_request(side_id, sk)
            obs = encoder.encode_team_preview(state, req, side_id)
            preview_samples.append(PreviewSample(obs=obs, action_idx=idx, reward=rewards[side_id], source=source))

    def emit_step(snap_state: BattleState, side_id: str, action: str, force_switch: bool) -> None:
        req, _ = _synthetic_battle_request(snap_state, side_id, know[side_id], force_switch)
        idx = action_to_index(action)
        if idx < 0:
            return
        mask = encoder.encode_legal_mask(req)
        if not mask[idx]:
            return
        obs = encoder.encode_battle_state(snap_state, req, side_id)
        battle_samples.append(
            BattleStepSample(
                obs=obs,
                legal_mask=mask,
                action_idx=idx,
                reward=rewards[side_id],
                turn=int(snap_state.turn),
                source=source,
            )
        )

    def move_action(side_id: str, ident: str, move: str) -> Optional[str]:
        sk = know[side_id]
        key = sk.nick_to_key.get(_nickname_of(ident))
        if key is None:
            return None
        mlist = [normalize_id(m) for m in sk.moves.get(key, [])[:4]]
        mid = normalize_id(move)
        if mid not in mlist:
            return None
        return f"move {mlist.index(mid) + 1}" + (" mega" if pending_mega[side_id] else "")

    def switch_action(side_id: str, details: str) -> Optional[str]:
        key = _base_key(parse_species_from_details(details))
        brought = know[side_id].brought
        return f"switch {brought.index(key) + 1}" if key in brought else None

    for line in lines:
        try:
            parts = line.split("|")
            tag = parts[1] if len(parts) > 1 else ""

            if not preview_done and tag in ("start", "switch"):
                # Opponent preview species are known once all |poke| lines are in.
                emit_preview()
                preview_done = True

            if tag == "turn":
                state.ingest_line(line)
                snapshot = snap()
                acted = {"p1": False, "p2": False}
                pending_mega = {"p1": False, "p2": False}
                continue

            if tag == "switch" and len(parts) >= 4:
                side_id = _side_of(parts[2])
                if side_id is not None and state.turn >= 1:
                    active = state.sides[side_id].active_pokemon
                    forced = acted[side_id] or force_next[side_id] or (active is not None and active.fainted)
                    action = switch_action(side_id, parts[3])
                    if action is not None:
                        if forced:
                            emit_step(snap(), side_id, action, force_switch=True)
                        elif snapshot is not None:
                            emit_step(snapshot, side_id, action, force_switch=False)
                    acted[side_id] = True
                    force_next[side_id] = False

            elif tag in ("detailschange", "-mega") and len(parts) >= 4:
                side_id = _side_of(parts[2])
                if side_id is not None and (tag == "-mega" or "-Mega" in parts[3]):
                    pending_mega[side_id] = True

            elif tag == "move" and len(parts) >= 4:
                side_id = _side_of(parts[2])
                if side_id is not None and not acted[side_id] and state.turn >= 1:
                    acted[side_id] = True
                    if not _has_from_tag(parts[4:]) and snapshot is not None:
                        action = move_action(side_id, parts[2], parts[3])
                        if action is not None:
                            emit_step(snapshot, side_id, action, force_switch=False)

            elif tag == "cant" and len(parts) >= 3:
                side_id = _side_of(parts[2])
                if side_id is not None:
                    acted[side_id] = True

            elif tag == "-enditem" and len(parts) >= 4:
                side_id = _side_of(parts[2])
                if side_id is not None and normalize_id(parts[3]) in _FORCED_SWITCH_ITEMS:
                    force_next[side_id] = True

            elif tag == "-activate" and len(parts) >= 4:
                side_id = _side_of(parts[2])
                eff = normalize_id(parts[3].replace("ability:", ""))
                if side_id is not None and eff in _FORCED_SWITCH_ABILITIES:
                    force_next[side_id] = True

            state.ingest_line(line)
        except Exception:
            continue  # malformed line: skip, never crash

    return preview_samples, battle_samples


def parse_public_replay_files(
    paths: Iterable[PathLike],
    encoder: StateEncoder,
    source: str = "showdown_replay",
) -> tuple[list[PreviewSample], list[BattleStepSample]]:
    """Parse many downloaded ``.log`` files, skipping unreadable ones."""
    previews: list[PreviewSample] = []
    steps: list[BattleStepSample] = []
    for p in paths:
        try:
            text = Path(p).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        pv, st = parse_public_replay_log(text, encoder, source=source)
        previews.extend(pv)
        steps.extend(st)
    return previews, steps


__all__ = [
    "BattleStepSample",
    "PreviewSample",
    "RecordingAgentWrapper",
    "collect_selfplay_dataset",
    "download_public_replays",
    "fetch_showdown_replay_ids",
    "fetch_showdown_replay_log",
    "load_battle_samples_jsonl",
    "load_preview_samples_jsonl",
    "parse_public_replay_files",
    "parse_public_replay_log",
    "save_samples_jsonl",
]
