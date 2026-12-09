"""Fast subprocess bridge to Pokémon Showdown CLI (`simulate-battle`, `validate-team`, `pack-team`)."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from poke_md.config import DEFAULT_FORMAT_ID, detect_reg_md_format_id
from poke_md.showdown.protocol import BattleState, RequestState, extract_legal_actions, parse_request

if TYPE_CHECKING:
    from poke_md.agents.base import BattleAgent
    from poke_md.mechanics.team import Team


@dataclass
class BattleResult:
    """Summary of a completed Showdown CLI battle."""

    format_id: str
    winner_side: Optional[str]  # "p1", "p2", or None for tie/error
    winner_name: Optional[str]
    turns: int
    p1_remaining: int
    p2_remaining: int
    error: Optional[str] = None
    log: list[str] = field(default_factory=list)


class ShowdownBridge:
    """Runs battles, team packing, and team validation directly via Pokémon Showdown's Node CLI."""

    def __init__(
        self,
        showdown_dir: str | Path,
        format_id: Optional[str] = None,
        node_bin: str = "node",
    ) -> None:
        self.showdown_dir = Path(showdown_dir).resolve()
        self.node_bin = node_bin
        self.format_id = format_id or detect_reg_md_format_id(
            self.showdown_dir, fallback=DEFAULT_FORMAT_ID
        )

    @property
    def cli_entry(self) -> Path:
        return self.showdown_dir / "pokemon-showdown"

    def ensure_available(self) -> None:
        if not self.cli_entry.exists():
            raise FileNotFoundError(
                f"Pokemon Showdown CLI not found at {self.cli_entry}. "
                "Run `bash scripts/setup_showdown.sh` first."
            )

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

    def _read_chunk(self, proc: subprocess.Popen[str]) -> Optional[list[str]]:
        """Read one Showdown output chunk terminated by a blank line."""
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

    @staticmethod
    def _fallback_choice(req: RequestState) -> str:
        if req.team_preview:
            count = min(req.max_team_size, len(req.party))
            return "team " + "".join(str(i) for i in range(1, count + 1))
        legal = extract_legal_actions(req)
        return legal[0] if legal else "default"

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
        """Run a full battle between two agents via `pokemon-showdown simulate-battle`."""
        self.ensure_available()
        packed1 = team1_packed if team1_packed is not None else self.pack_team(team1)
        packed2 = team2_packed if team2_packed is not None else self.pack_team(team2)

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
                            # Invalid choice error from Showdown: immediately send safe fallback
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

                # Dispatch pending choices for whichever side(s) need to act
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
        )
