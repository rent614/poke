"""High-throughput Pokémon Showdown bridge with persistent Node worker pool (5-15x faster)."""

from __future__ import annotations

import atexit
import json
import queue
import re
import subprocess
import threading
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from poke_md.config import DEFAULT_FORMAT_ID, detect_reg_md_format_id
from poke_md.showdown.protocol import BattleState, RequestState, extract_legal_actions, parse_request

if TYPE_CHECKING:
    from poke_md.agents.base import BattleAgent
    from poke_md.mechanics.team import Team

_ACTIVE_BRIDGES: "weakref.WeakSet[ShowdownBridge]" = weakref.WeakSet()


@atexit.register
def _cleanup_all_bridges() -> None:
    for br in list(_ACTIVE_BRIDGES):
        try:
            br.close()
        except Exception:
            pass


@dataclass
class BattleResult:
    """Summary of a completed Showdown battle."""

    format_id: str
    winner_side: Optional[str]  # "p1", "p2", or None for tie/error
    winner_name: Optional[str]
    turns: int
    p1_remaining: int
    p2_remaining: int
    error: Optional[str] = None
    log: list[str] = field(default_factory=list)
    p1_brought: list[str] = field(default_factory=list)
    p2_brought: list[str] = field(default_factory=list)


class _PersistentWorker:
    """Single long-lived Node.js process running `scripts/battle_worker.mjs`."""

    def __init__(self, node_bin: str, worker_script: Path, showdown_dir: Path) -> None:
        self.proc = subprocess.Popen(
            [node_bin, str(worker_script), str(showdown_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(showdown_dir),
            bufsize=1,
        )
        # Wait for {"event": "ready"}
        ready = self.read_message()
        if not ready or ready.get("event") != "ready":
            err = ""
            if self.proc.stderr:
                try:
                    err = self.proc.stderr.read()
                except Exception:
                    pass
            self.close()
            raise RuntimeError(f"Persistent Showdown worker failed to start: {ready!r} {err}")

    @property
    def alive(self) -> bool:
        return self.proc.poll() is None

    def send_message(self, payload: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def read_message(self) -> Optional[dict[str, Any]]:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if line == "":
                return None
            stripped = line.strip()
            if not stripped:
                continue
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                continue

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.send_message({"cmd": "quit"})
            except Exception:
                pass
            try:
                self.proc.wait(timeout=1.5)
            except Exception:
                self.proc.kill()


def _find_worker_script(showdown_dir: Path) -> Optional[Path]:
    """Locate `scripts/battle_worker.mjs` relative to package or showdown_dir."""
    candidates = [
        Path(__file__).resolve().parents[3] / "scripts" / "battle_worker.mjs",
        showdown_dir.parent.parent / "scripts" / "battle_worker.mjs",
        Path.cwd() / "scripts" / "battle_worker.mjs",
    ]
    for p in candidates:
        if p.exists():
            return p.resolve()
    return None


class ShowdownBridge:
    """Runs battles, team packing, and team validation via persistent Showdown Node workers."""

    def __init__(
        self,
        showdown_dir: str | Path,
        format_id: Optional[str] = None,
        node_bin: str = "node",
        use_persistent_worker: bool = True,
    ) -> None:
        self.showdown_dir = Path(showdown_dir).resolve()
        self.node_bin = node_bin
        self.format_id = format_id or detect_reg_md_format_id(
            self.showdown_dir, fallback=DEFAULT_FORMAT_ID
        )
        self._worker_script = _find_worker_script(self.showdown_dir) if use_persistent_worker else None
        self._use_persistent = bool(use_persistent_worker and self._worker_script is not None)
        self._worker_pool: "queue.LifoQueue[_PersistentWorker]" = queue.LifoQueue()
        self._all_workers: list[_PersistentWorker] = []
        self._lock = threading.Lock()
        _ACTIVE_BRIDGES.add(self)

    @property
    def cli_entry(self) -> Path:
        return self.showdown_dir / "pokemon-showdown"

    @property
    def using_persistent_worker(self) -> bool:
        return self._use_persistent

    def ensure_available(self) -> None:
        if not self.cli_entry.exists():
            raise FileNotFoundError(
                f"Pokemon Showdown CLI not found at {self.cli_entry}. "
                "Run `bash scripts/setup_showdown.sh` first."
            )

    def close(self) -> None:
        """Terminate all persistent Node worker subprocesses cleanly."""
        with self._lock:
            workers = list(self._all_workers)
            self._all_workers.clear()
        for w in workers:
            try:
                w.close()
            except Exception:
                pass
        while not self._worker_pool.empty():
            try:
                self._worker_pool.get_nowait()
            except queue.Empty:
                break

    def _checkout_worker(self) -> _PersistentWorker:
        self.ensure_available()
        assert self._worker_script is not None
        while True:
            try:
                w = self._worker_pool.get_nowait()
                if w.alive:
                    return w
            except queue.Empty:
                break
        w = _PersistentWorker(self.node_bin, self._worker_script, self.showdown_dir)
        with self._lock:
            self._all_workers.append(w)
        return w

    def _return_worker(self, w: _PersistentWorker, healthy: bool = True) -> None:
        if healthy and w.alive:
            self._worker_pool.put(w)
        else:
            w.close()

    def _run_cli(self, args: list[str], stdin_text: str = "", timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
        self.ensure_available()
        return subprocess.run(
            [self.node_bin, str(self.cli_entry), *args],
            input=stdin_text,
            text=True,
            capture_output=True,
            cwd=str(self.showdown_dir),
            timeout=timeout,
            check=False,
        )

    def list_champions_formats(self) -> list[dict[str, str]]:
        """Parse Showdown's config/formats.ts and return all Champions-related formats."""
        formats_path = self.showdown_dir / "config" / "formats.ts"
        if not formats_path.exists():
            return []
        text = formats_path.read_text(encoding="utf-8", errors="ignore")
        names = re.findall(r'name:\s*["\']([^"\']+)["\']', text)
        results: list[dict[str, str]] = []
        seen: set[str] = set()
        for name in names:
            fmt_id = re.sub(r"[^a-z0-9]+", "", name.lower())
            if ("champions" in fmt_id or "regmd" in fmt_id) and fmt_id not in seen:
                seen.add(fmt_id)
                results.append({"name": name, "id": fmt_id})
        return results

    def pack_team(self, team: str | Team) -> str:
        """Convert a Team or Showdown export paste into Showdown's packed team string."""
        paste = team if isinstance(team, str) else team.to_showdown_paste()
        if self._use_persistent:
            w = self._checkout_worker()
            healthy = True
            try:
                w.send_message({"cmd": "pack", "paste": paste})
                resp = w.read_message()
                if not resp or not resp.get("ok"):
                    healthy = False
                    raise RuntimeError(f"worker pack failed: {resp}")
                return str(resp.get("packed", ""))
            except Exception:
                healthy = False
                raise
            finally:
                self._return_worker(w, healthy=healthy)

        proc = self._run_cli(["pack-team"], stdin_text=paste)
        if proc.returncode != 0:
            raise RuntimeError(f"pack-team failed: {proc.stderr.strip() or proc.stdout.strip()}")
        return proc.stdout.strip()

    def validate_team(
        self,
        team: str | Team,
        format_id: Optional[str] = None,
    ) -> tuple[bool, list[str]]:
        """Validate a Team or Showdown paste using Showdown's official format validator."""
        paste = team if isinstance(team, str) else team.to_showdown_paste()
        fmt = format_id or self.format_id
        if self._use_persistent:
            w = self._checkout_worker()
            healthy = True
            try:
                w.send_message({"cmd": "validate", "format": fmt, "paste": paste})
                resp = w.read_message()
                if not resp or not resp.get("ok"):
                    healthy = False
                    return False, [f"worker validate failed: {resp}"]
                return bool(resp.get("valid", False)), list(resp.get("errors", []))
            except Exception as exc:
                healthy = False
                return False, [str(exc)]
            finally:
                self._return_worker(w, healthy=healthy)

        proc = self._run_cli(["validate-team", fmt], stdin_text=paste)
        if proc.returncode == 0:
            return True, []
        raw_err = (proc.stderr or proc.stdout).strip()
        errors = [line.strip() for line in raw_err.splitlines() if line.strip()]
        return False, errors or [f"validate-team exited with code {proc.returncode}"]

    def validate_single_set(
        self,
        pokemon_paste: str,
        format_id: Optional[str] = None,
    ) -> tuple[bool, list[str]]:
        """Validate a single Pokemon set against Showdown, ignoring team-size count errors."""
        ok, errors = self.validate_team(pokemon_paste, format_id=format_id)
        if ok:
            return True, []
        filtered = [
            e for e in errors
            if not re.search(r"(must bring at least|must have at least|your team has only|team size)", e, re.I)
        ]
        return len(filtered) == 0, filtered

    @staticmethod
    def _fallback_choice(req: RequestState) -> str:
        if req.team_preview:
            count = min(req.max_team_size, len(req.party))
            return "team " + "".join(str(i) for i in range(1, count + 1))
        legal = extract_legal_actions(req)
        return legal[0] if legal else "default"

    @staticmethod
    def _extract_brought_species(req: RequestState, choice: str) -> list[str]:
        raw = choice.strip().lower()
        if raw.startswith("team"):
            raw = raw[4:].strip()
        digits = [int(ch) for ch in raw if ch in "123456"]
        brought: list[str] = []
        for slot in digits[: req.max_team_size]:
            if 1 <= slot <= len(req.party):
                brought.append(req.party[slot - 1].species)
        return brought

    def _run_battle_persistent(
        self,
        packed1: str,
        packed2: str,
        agent1: BattleAgent,
        agent2: BattleAgent,
        seed: Optional[list[int]],
        p1_name: str,
        p2_name: str,
        max_turns: int,
        record_log: bool,
    ) -> BattleResult:
        state = BattleState(format_id=self.format_id)
        agents = {"p1": agent1, "p2": agent2}
        for side_id, agent in agents.items():
            agent.reset(side_id=side_id)

        w = self._checkout_worker()
        healthy = True
        pending_requests: dict[str, RequestState] = {}
        last_sent_rqid: dict[str, int] = {"p1": -1, "p2": -1}
        brought_by_side: dict[str, list[str]] = {"p1": [], "p2": []}
        error_msg: Optional[str] = None

        try:
            start_msg: dict[str, Any] = {
                "cmd": "battle_start",
                "format": self.format_id,
                "p1": {"name": p1_name, "team": packed1},
                "p2": {"name": p2_name, "team": packed2},
            }
            if seed is not None:
                start_msg["seed"] = seed
            w.send_message(start_msg)

            while True:
                msg = w.read_message()
                if msg is None:
                    healthy = False
                    error_msg = "Persistent worker EOF during battle"
                    break

                ev = msg.get("event")
                if ev == "done":
                    state.ended = True
                    break
                if ev == "error":
                    healthy = False
                    error_msg = str(msg.get("message", "Worker battle error"))
                    break
                if ev != "chunk":
                    continue

                chunk = msg.get("lines", [])
                if not chunk:
                    continue

                header = chunk[0]
                if header == "update":
                    for line in chunk[1:]:
                        state.ingest_line(line)
                    if state.turn > max_turns and not state.ended:
                        error_msg = f"Exceeded max_turns ({max_turns})"
                        w.send_message({"cmd": "battle_abort"})
                        # Drain until aborted ack
                        for _ in range(16):
                            ack = w.read_message()
                            if not ack or ack.get("aborted") or ack.get("event") == "done":
                                break
                        break

                elif header == "sideupdate" and len(chunk) >= 3:
                    side_id = chunk[1].strip()
                    for line in chunk[2:]:
                        if line.startswith("|request|"):
                            payload = line[len("|request|"):].strip()
                            if not payload:
                                continue
                            req = parse_request(payload)
                            state.last_requests[side_id] = req
                            if not req.wait:
                                pending_requests[side_id] = req
                        elif line.startswith("|error|"):
                            req = state.last_requests.get(side_id)
                            if req is not None and not req.wait:
                                fb = self._fallback_choice(req)
                                w.send_message({"cmd": "write", "line": f">{side_id} {fb}"})
                                pending_requests.pop(side_id, None)

                elif header == "end":
                    if len(chunk) >= 2:
                        try:
                            end_data = json.loads(chunk[1])
                            if end_data.get("winner"):
                                state.winner = end_data["winner"]
                        except json.JSONDecodeError:
                            pass
                    state.ended = True
                    # Drain the final {"event": "done"} marker so the worker stays synchronized
                    while True:
                        tail = w.read_message()
                        if tail is None:
                            healthy = False
                            break
                        if tail.get("event") in ("done", "error"):
                            break
                    break

                if state.ended:
                    while True:
                        tail = w.read_message()
                        if tail is None:
                            healthy = False
                            break
                        if tail.get("event") in ("done", "error"):
                            break
                    break

                for side_id in list(pending_requests.keys()):
                    req = pending_requests.pop(side_id)
                    if req.rqid == last_sent_rqid.get(side_id) and req.rqid != 0:
                        continue
                    agent = agents[side_id]
                    try:
                        if req.team_preview:
                            choice = agent.choose_team_preview(state, req)
                        else:
                            choice = agent.choose_action(state, req)
                    except Exception:
                        choice = self._fallback_choice(req)
                    if not choice:
                        choice = self._fallback_choice(req)
                    if req.team_preview:
                        brought_by_side[side_id] = self._extract_brought_species(req, choice)
                    w.send_message({"cmd": "write", "line": f">{side_id} {choice}"})
                    last_sent_rqid[side_id] = req.rqid
        except Exception as exc:
            healthy = False
            error_msg = str(exc)
        finally:
            self._return_worker(w, healthy=healthy)

        winner_side: Optional[str] = None
        if state.winner == p1_name:
            winner_side = "p1"
        elif state.winner == p2_name:
            winner_side = "p2"

        return BattleResult(
            format_id=self.format_id,
            winner_side=winner_side,
            winner_name=state.winner,
            turns=state.turn,
            p1_remaining=state.sides["p1"].alive_count(state.team_size),
            p2_remaining=state.sides["p2"].alive_count(state.team_size),
            error=error_msg,
            log=state.log if record_log else [],
            p1_brought=brought_by_side["p1"],
            p2_brought=brought_by_side["p2"],
        )

    def _read_chunk(self, proc: subprocess.Popen[str]) -> Optional[list[str]]:
        assert proc.stdout is not None
        lines: list[str] = []
        while True:
            line = proc.stdout.readline()
            if line == "":
                return lines if lines else None
            stripped = line.rstrip("\r\n")
            if stripped == "":
                if lines:
                    return lines
                continue
            lines.append(stripped)

    @staticmethod
    def _send_command(proc: subprocess.Popen[str], command: str) -> None:
        assert proc.stdin is not None
        proc.stdin.write(command + "\n")
        proc.stdin.flush()

    def run_battle(
        self,
        team1: str | Team,
        team2: str | Team,
        agent1: BattleAgent,
        agent2: BattleAgent,
        seed: Optional[list[int]] = None,
        p1_name: str = "P1",
        p2_name: str = "P2",
        max_turns: int = 150,
        record_log: bool = False,
        team1_packed: Optional[str] = None,
        team2_packed: Optional[str] = None,
    ) -> BattleResult:
        """Run a full battle between two agents (uses persistent Node worker when available)."""
        self.ensure_available()
        packed1 = team1_packed if team1_packed is not None else self.pack_team(team1)
        packed2 = team2_packed if team2_packed is not None else self.pack_team(team2)

        if self._use_persistent:
            return self._run_battle_persistent(
                packed1=packed1,
                packed2=packed2,
                agent1=agent1,
                agent2=agent2,
                seed=seed,
                p1_name=p1_name,
                p2_name=p2_name,
                max_turns=max_turns,
                record_log=record_log,
            )

        # Legacy per-battle subprocess fallback
        state = BattleState(format_id=self.format_id)
        agents = {"p1": agent1, "p2": agent2}
        for side_id, agent in agents.items():
            agent.reset(side_id=side_id)

        proc = subprocess.Popen(
            [self.node_bin, str(self.cli_entry), "simulate-battle"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(self.showdown_dir),
            bufsize=1,
        )

        pending_requests: dict[str, RequestState] = {}
        last_sent_rqid: dict[str, int] = {"p1": -1, "p2": -1}
        brought_by_side: dict[str, list[str]] = {"p1": [], "p2": []}
        error_msg: Optional[str] = None

        try:
            start_spec: dict[str, Any] = {"formatid": self.format_id}
            if seed is not None:
                start_spec["seed"] = seed
            self._send_command(proc, f">start {json.dumps(start_spec)}")
            self._send_command(proc, f">player p1 {json.dumps({'name': p1_name, 'team': packed1})}")
            self._send_command(proc, f">player p2 {json.dumps({'name': p2_name, 'team': packed2})}")

            while True:
                chunk = self._read_chunk(proc)
                if chunk is None:
                    break

                header = chunk[0]
                if header == "update":
                    for line in chunk[1:]:
                        state.ingest_line(line)
                    if state.turn > max_turns and not state.ended:
                        error_msg = f"Exceeded max_turns ({max_turns})"
                        break

                elif header == "sideupdate" and len(chunk) >= 3:
                    side_id = chunk[1].strip()
                    for line in chunk[2:]:
                        if line.startswith("|request|"):
                            payload = line[len("|request|"):].strip()
                            if not payload:
                                continue
                            req = parse_request(payload)
                            state.last_requests[side_id] = req
                            if not req.wait:
                                pending_requests[side_id] = req
                        elif line.startswith("|error|"):
                            req = state.last_requests.get(side_id)
                            if req is not None and not req.wait:
                                fb = self._fallback_choice(req)
                                self._send_command(proc, f">{side_id} {fb}")
                                pending_requests.pop(side_id, None)

                elif header == "end":
                    if len(chunk) >= 2:
                        try:
                            end_data = json.loads(chunk[1])
                            if end_data.get("winner"):
                                state.winner = end_data["winner"]
                        except json.JSONDecodeError:
                            pass
                    state.ended = True
                    break

                if state.ended:
                    break

                for side_id in list(pending_requests.keys()):
                    req = pending_requests.pop(side_id)
                    if req.rqid == last_sent_rqid.get(side_id) and req.rqid != 0:
                        continue
                    agent = agents[side_id]
                    try:
                        if req.team_preview:
                            choice = agent.choose_team_preview(state, req)
                        else:
                            choice = agent.choose_action(state, req)
                    except Exception:
                        choice = self._fallback_choice(req)
                    if not choice:
                        choice = self._fallback_choice(req)
                    self._send_command(proc, f">{side_id} {choice}")
                    last_sent_rqid[side_id] = req.rqid
        finally:
            if proc.stdin:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()

        winner_side: Optional[str] = None
        if state.winner == p1_name:
            winner_side = "p1"
        elif state.winner == p2_name:
            winner_side = "p2"

        return BattleResult(
            format_id=self.format_id,
            winner_side=winner_side,
            winner_name=state.winner,
            turns=state.turn,
            p1_remaining=state.sides["p1"].alive_count(state.team_size),
            p2_remaining=state.sides["p2"].alive_count(state.team_size),
            error=error_msg,
            log=state.log if record_log else [],
            p1_brought=brought_by_side["p1"],
            p2_brought=brought_by_side["p2"],
        )
