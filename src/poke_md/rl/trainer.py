"""Offline RL (AWAC / Outcome-Weighted BC) and PFSP Self-Play trainers for Colab Pro GPUs."""

from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

from poke_md.agents.heuristic_agent import HeuristicAgent
from poke_md.agents.tactical_agent import TacticalSearchAgent
from poke_md.rl.encoder import StateEncoder
from poke_md.rl.models import HAS_TORCH, BattlePolicyValueNet, TeamPreviewNet, _require_torch, resolve_device

if TYPE_CHECKING:
    from poke_md.mechanics.team import PokemonSet, Team
    from poke_md.rl.replay_dataset import BattleStepSample, PreviewSample
    from poke_md.showdown.bridge import ShowdownBridge

if HAS_TORCH:
    import torch
    import torch.nn.functional as F


class OfflineRLTrainer:
    """Trains TeamPreviewNet and BattlePolicyValueNet via AWAC / advantage-weighted behavioral cloning."""

    def __init__(
        self,
        preview_model: TeamPreviewNet,
        battle_model: BattlePolicyValueNet,
        device: str = "auto",
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
    ) -> None:
        _require_torch()
        self.device = resolve_device(device)
        self.preview_model = preview_model.to(self.device)
        self.battle_model = battle_model.to(self.device)
        self.preview_opt = torch.optim.AdamW(self.preview_model.parameters(), lr=lr, weight_decay=weight_decay)
        self.battle_opt = torch.optim.AdamW(self.battle_model.parameters(), lr=lr, weight_decay=weight_decay)

    def train_preview(
        self,
        preview_samples: Sequence[PreviewSample],
        epochs: int = 15,
        batch_size: int = 64,
        awac_beta: float = 1.5,
        value_coef: float = 0.5,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Train 6->3 TeamPreviewNet using advantage-weighted imitation + win-probability regression."""
        valid = [s for s in preview_samples if s.action_idx >= 0]
        if not valid:
            return {"epochs": 0, "samples": 0, "final_loss": 0.0, "final_acc": 0.0}

        obs_t = torch.tensor([s.obs for s in valid], dtype=torch.float32, device=self.device)
        act_t = torch.tensor([s.action_idx for s in valid], dtype=torch.long, device=self.device)
        rew_t = torch.tensor([s.reward for s in valid], dtype=torch.float32, device=self.device)

        n = len(valid)
        self.preview_model.train()
        last_loss = 0.0
        last_acc = 0.0

        for ep in range(epochs):
            perm = torch.randperm(n, device=self.device)
            ep_loss = 0.0
            correct = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                x = obs_t[idx]
                y = act_t[idx]
                r = rew_t[idx]

                logits, value = self.preview_model(x)
                with torch.no_grad():
                    adv = (r - value).clamp(-2.0, 2.0)
                    weights = torch.exp(awac_beta * adv).clamp(0.1, 10.0)
                    weights = weights / (weights.mean() + 1e-8)

                ce = F.cross_entropy(logits, y, reduction="none")
                policy_loss = (ce * weights).mean()
                value_loss = F.binary_cross_entropy(value.clamp(1e-5, 1.0 - 1e-5), r)
                loss = policy_loss + value_coef * value_loss

                self.preview_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.preview_model.parameters(), 1.0)
                self.preview_opt.step()

                ep_loss += float(loss.item()) * len(idx)
                correct += int((logits.argmax(dim=-1) == y).sum().item())

            last_loss = ep_loss / n
            last_acc = correct / n
            if verbose and (ep == 0 or (ep + 1) % max(1, epochs // 5) == 0 or ep + 1 == epochs):
                print(f"[Preview Epoch {ep+1:02d}/{epochs}] loss={last_loss:.4f} acc={last_acc:.1%}")

        return {"epochs": epochs, "samples": n, "final_loss": round(last_loss, 4), "final_acc": round(last_acc, 4)}

    def train_battle(
        self,
        battle_samples: Sequence[BattleStepSample],
        epochs: int = 15,
        batch_size: int = 128,
        awac_beta: float = 1.5,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Train BattlePolicyValueNet via masked AWAC (Metamon-style offline RL)."""
        valid = [s for s in battle_samples if 0 <= s.action_idx < len(s.legal_mask) and any(s.legal_mask)]
        if not valid:
            return {"epochs": 0, "samples": 0, "final_loss": 0.0, "final_acc": 0.0}

        obs_t = torch.tensor([s.obs for s in valid], dtype=torch.float32, device=self.device)
        mask_t = torch.tensor([s.legal_mask for s in valid], dtype=torch.bool, device=self.device)
        act_t = torch.tensor([s.action_idx for s in valid], dtype=torch.long, device=self.device)
        rew_t = torch.tensor([s.reward for s in valid], dtype=torch.float32, device=self.device)
        # Ensure taken action is always unmasked in case of edge-case replay logs
        mask_t[torch.arange(len(valid), device=self.device), act_t] = True

        n = len(valid)
        self.battle_model.train()
        last_loss = 0.0
        last_acc = 0.0

        for ep in range(epochs):
            perm = torch.randperm(n, device=self.device)
            ep_loss = 0.0
            correct = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                x = obs_t[idx]
                m = mask_t[idx]
                y = act_t[idx]
                r = rew_t[idx]

                logits, value = self.battle_model(x, legal_mask=m)
                with torch.no_grad():
                    adv = (r - value).clamp(-2.0, 2.0)
                    weights = torch.exp(awac_beta * adv).clamp(0.1, 10.0)
                    weights = weights / (weights.mean() + 1e-8)

                ce = F.cross_entropy(logits, y, reduction="none")
                policy_loss = (ce * weights).mean()
                value_loss = F.binary_cross_entropy(value.clamp(1e-5, 1.0 - 1e-5), r)

                probs = F.softmax(logits, dim=-1)
                log_probs = F.log_softmax(logits, dim=-1)
                entropy = -(probs * log_probs.clamp(min=-20.0)).sum(dim=-1).mean()

                loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

                self.battle_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.battle_model.parameters(), 1.0)
                self.battle_opt.step()

                ep_loss += float(loss.item()) * len(idx)
                correct += int((logits.argmax(dim=-1) == y).sum().item())

            last_loss = ep_loss / n
            last_acc = correct / n
            if verbose and (ep == 0 or (ep + 1) % max(1, epochs // 5) == 0 or ep + 1 == epochs):
                print(f"[Battle  Epoch {ep+1:02d}/{epochs}] loss={last_loss:.4f} acc={last_acc:.1%}")

        return {"epochs": epochs, "samples": n, "final_loss": round(last_loss, 4), "final_acc": round(last_acc, 4)}

    def save_checkpoint(self, dir_path: str | Path) -> None:
        out = Path(dir_path)
        out.mkdir(parents=True, exist_ok=True)
        self.preview_model.save(out / "preview_net.pt")
        self.battle_model.save(out / "battle_net.pt")

    def load_checkpoint(self, dir_path: str | Path) -> None:
        src = Path(dir_path)
        p_path = src / "preview_net.pt"
        b_path = src / "battle_net.pt"
        if p_path.exists():
            loaded_p = TeamPreviewNet.load(p_path, map_location=self.device)
            self.preview_model.load_state_dict(loaded_p.state_dict())
        if b_path.exists():
            loaded_b = BattlePolicyValueNet.load(b_path, map_location=self.device)
            self.battle_model.load_state_dict(loaded_b.state_dict())


class PFSPTrainer:
    """Prioritized Fictitious Self-Play (PFSP) fine-tuning loop with Google Drive checkpointing."""

    def __init__(
        self,
        bridge: ShowdownBridge,
        preview_model: TeamPreviewNet,
        battle_model: BattlePolicyValueNet,
        teams: Sequence[Team],
        meta_sets: Optional[Sequence[PokemonSet]] = None,
        device: str = "auto",
        lr: float = 1e-4,
        num_workers: int = 4,
        seed: int = 42,
    ) -> None:
        _require_torch()
        self.bridge = bridge
        self.teams = list(teams)
        self.meta_sets = list(meta_sets) if meta_sets else []
        self.device = resolve_device(device)
        self.num_workers = num_workers
        self.seed = seed
        self._rng = random.Random(seed)
        self.encoder = StateEncoder(meta_sets=self.meta_sets)
        self.offline = OfflineRLTrainer(preview_model, battle_model, device=self.device, lr=lr)

        # Opponent pool tracks name -> {"winrate": float, "kind": "tactical"|"heuristic"|"snapshot", "ckpt": Path|None}
        self.opponent_pool: list[dict[str, Any]] = [
            {"name": "TacticalSearchAgent", "kind": "tactical", "winrate": 0.5, "ckpt": None},
            {"name": "HeuristicAgent", "kind": "heuristic", "winrate": 0.5, "ckpt": None},
        ]

    def _sample_pfsp_opponent(self, power: float = 2.0) -> dict[str, Any]:
        """Prioritize harder opponents (lower current learner winrate) following AlphaStar PFSP."""
        weights = [max(0.05, (1.0 - op["winrate"]) ** power) for op in self.opponent_pool]
        total = sum(weights)
        r = self._rng.uniform(0.0, total)
        acc = 0.0
        for op, w in zip(self.opponent_pool, weights):
            acc += w
            if r <= acc:
                return op
        return self.opponent_pool[-1]

    def run(
        self,
        iterations: int = 6,
        games_per_iter: int = 24,
        epochs_per_iter: int = 5,
        checkpoint_dir: str | Path = "runs/pfsp",
        verbose: bool = True,
    ) -> list[dict[str, Any]]:
        """Run iterative PFSP self-play data collection + AWAC policy/value updates."""
        from poke_md.rl.nn_agent import NeuralBattleAgent
        from poke_md.rl.replay_dataset import RecordingAgentWrapper

        ckpt_root = Path(checkpoint_dir)
        ckpt_root.mkdir(parents=True, exist_ok=True)
        history_path = ckpt_root / "pfsp_history.json"
        history: list[dict[str, Any]] = []
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))

        # Pre-pack teams once
        packed_teams = [self.bridge.pack_team(t) for t in self.teams]
        replay_preview: list[Any] = []
        replay_battle: list[Any] = []
        max_buffer = 8000

        for it in range(len(history), len(history) + iterations):
            # Snapshot current learner on CPU for thread-safe battle rollout
            learner_p_cpu = copy.deepcopy(self.offline.preview_model).to("cpu").eval()
            learner_b_cpu = copy.deepcopy(self.offline.battle_model).to("cpu").eval()

            wins = 0
            losses = 0
            ties = 0
            op_results: dict[str, list[float]] = {}

            for g in range(games_per_iter):
                op_entry = self._sample_pfsp_opponent()
                t1_idx = self._rng.randrange(len(self.teams))
                t2_idx = self._rng.randrange(len(self.teams))

                learner = NeuralBattleAgent(
                    preview_model=learner_p_cpu,
                    battle_model=learner_b_cpu,
                    meta_sets=self.meta_sets,
                    temperature=0.35,  # Exploration during self-play
                    search_rerank=False,
                    device="cpu",
                )
                rec_learner = RecordingAgentWrapper(learner, encoder=self.encoder, source=f"pfsp_it{it}")

                if op_entry["kind"] == "tactical":
                    opp_agent = TacticalSearchAgent(meta_sets=self.meta_sets, seed=self.seed + it * 100 + g)
                elif op_entry["kind"] == "heuristic":
                    opp_agent = HeuristicAgent(meta_sets=self.meta_sets, seed=self.seed + it * 100 + g)
                else:
                    snap_p = TeamPreviewNet.load(Path(op_entry["ckpt"]) / "preview_net.pt", map_location="cpu").eval()
                    snap_b = BattlePolicyValueNet.load(Path(op_entry["ckpt"]) / "battle_net.pt", map_location="cpu").eval()
                    opp_agent = NeuralBattleAgent(
                        preview_model=snap_p,
                        battle_model=snap_b,
                        meta_sets=self.meta_sets,
                        temperature=0.15,
                        search_rerank=False,
                        device="cpu",
                    )

                res = self.bridge.run_battle(
                    team1=self.teams[t1_idx],
                    team2=self.teams[t2_idx],
                    agent1=rec_learner,
                    agent2=opp_agent,
                    team1_packed=packed_teams[t1_idx],
                    team2_packed=packed_teams[t2_idx],
                )
                if res.winner_side == "p1":
                    reward = 1.0
                    wins += 1
                elif res.winner_side == "p2":
                    reward = 0.0
                    losses += 1
                else:
                    reward = 0.5
                    ties += 1

                op_results.setdefault(op_entry["name"], []).append(reward)
                ps, bs = rec_learner.finalize(reward)
                replay_preview.extend(ps)
                replay_battle.extend(bs)

            # Cap replay buffer (sliding window of recent trajectories)
            if len(replay_preview) > max_buffer:
                replay_preview = replay_preview[-max_buffer:]
            if len(replay_battle) > max_buffer * 4:
                replay_battle = replay_battle[-(max_buffer * 4) :]

            # Update opponent winrate EMA
            for op in self.opponent_pool:
                scores = op_results.get(op["name"])
                if scores:
                    obs_wr = sum(scores) / len(scores)
                    op["winrate"] = 0.6 * op["winrate"] + 0.4 * obs_wr

            p_metrics = self.offline.train_preview(replay_preview, epochs=epochs_per_iter, verbose=False)
            b_metrics = self.offline.train_battle(replay_battle, epochs=epochs_per_iter, verbose=False)

            snap_dir = ckpt_root / f"iter_{it:03d}"
            self.offline.save_checkpoint(snap_dir)
            self.offline.save_checkpoint(ckpt_root / "latest")

            self.opponent_pool.append(
                {"name": f"snapshot_{it:03d}", "kind": "snapshot", "winrate": 0.5, "ckpt": str(snap_dir)}
            )
            # Keep opponent pool bounded (Heuristic + latest 6 snapshots)
            if len(self.opponent_pool) > 7:
                self.opponent_pool = [self.opponent_pool[0]] + self.opponent_pool[-6:]

            wr = (wins + 0.5 * ties) / max(1, wins + losses + ties)
            record = {
                "iteration": it,
                "games": games_per_iter,
                "winrate": round(wr, 4),
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "preview_loss": p_metrics["final_loss"],
                "battle_loss": b_metrics["final_loss"],
            }
            history.append(record)
            history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
            if verbose:
                print(
                    f"[PFSP iter {it:02d}] W-L-T={wins}-{losses}-{ties} ({wr:.1%}) "
                    f"preview_loss={p_metrics['final_loss']:.4f} battle_loss={b_metrics['final_loss']:.4f}"
                )

        return history
