# poke-md

**Pokemon Champions「レギュレーション M-D」シングル（6 匹見せ 3 匹選出）** を対象に、
ランクマッチ上位レベルの対戦 AI と構築（チーム）最適化を **Google Colab Pro** 上で回すためのプロジェクトです。

対戦シミュレーションには [Pokemon Showdown](https://github.com/smogon/pokemon-showdown) の CLI シミュレータを使い、
Showdown 側の Reg M-D バリデータ（`config/formats.ts`）で実際に合法なチームだけを扱います。

> 注意: Showdown の Champions フォーマット ID やルールは今後のパッチで変わる場合があります。
> `ProjectConfig.detect_format_id()` が `config/formats.ts` から Reg M-D シングルの ID を自動検出し、
> 見つからない場合は `gen9championsbssregmd` にフォールバックします。

## 目標

- 6→3 選出（Team Preview）を含むシングル対戦で、ランクマッチ上位相当の勝率を出す AI
- メタ環境（ベンチマーク構築群）に対して勝率の高い 6 匹構築と Champions の SP（能力ポイント）配分を探索する Teambuilder
- Colab Pro の多コア CPU / GPU で並列シミュレーションし、Google Drive にチェックポイントを保存して切断後も再開できること

## ロードマップ

| Phase | 内容 | 主なモジュール |
|---|---|---|
| **Phase 1** | Showdown CLI シミュレータ連携 + Heuristic / Belief AI + ベンチマーク | `poke_md.showdown.bridge`, `poke_md.agents`, `poke_md.eval.runner` |
| **Phase 2** | 進化的 Teambuilder + SP 配分最適化 | `poke_md.eval.teambuilder` |
| **Phase 3** | Offline RL / 模倣学習 + PFSP（Prioritized Fictitious Self-Play）+ Team Preview（選出）NN | `poke_md.rl`（`rl` extra: `torch`, `gymnasium`, `poke-env`） |
| **Phase 4** | PSRO による構築と方策の共進化 + ランクマッチ用アドバイザー | `poke_md.eval.psro`, `poke_md.advisor.ranked_advisor` |
| **Phase 5** | ハイブリッド汎用構築探索（動的ランクマ分布 + 天敵・弱点診断 + 永続 Elo リーグ & 未知構築ホールドアウト） | `poke_md.league` |

## ディレクトリ構成

```
poke/
├── src/poke_md/            # Python パッケージ
│   ├── config.py           # ProjectConfig（Colab / ローカルのパスと format ID 検出）
│   ├── mechanics/team.py   # load_meta_pool, load_species_pools, save_team_paste
│   ├── showdown/bridge.py  # ShowdownBridge（validate_team / run_battle、永続 Node ワーカー経由）
│   ├── agents/             # RandomAgent, HeuristicAgent, ExpectimaxAgent, OpponentBeliefTracker
│   │   └── tactical_agent.py # TacticalSearchAgent（2-ply 同時手番探索 + 6→3 同時選出）
│   ├── eval/
│   │   ├── runner.py       # evaluate_matchup / evaluate_pool_matrix（勝率評価）
│   │   ├── teambuilder.py  # EvolutionaryTeamBuilder（進化的探索 + SP 配分）
│   │   └── psro.py         # PSROCoEvolver（構築 × 方策の共進化）        [Phase 4]
│   ├── rl/                 # 強化学習                                     [Phase 3]
│   │   ├── encoder.py        # StateEncoder（観測ベクトル・行動空間）
│   │   ├── replay_dataset.py # 自己対戦 / 公開リプレイからのデータセット作成
│   │   ├── models.py         # TeamPreviewNet, BattlePolicyValueNet
│   │   ├── trainer.py        # OfflineRLTrainer（BC / AWAC）, PFSPTrainer
│   │   └── nn_agent.py       # NeuralBattleAgent（方策 + 2-ply Tactical 探索で再ランク）
│   ├── advisor/
│   │   └── ranked_advisor.py # RankedMatchAdvisor（選出・行動推奨）        [Phase 4]
│   └── league/             # ハイブリッド汎用構築探索                     [Phase 5]
│                           #   UniversalTeamOptimizer / RankedLeague（Elo）/
│                           #   EmpiricalMetaGenerator（ランクマ分布生成）/ NemesisFinder（天敵・弱点診断）
│       └── sp_tuner.py     # SPOptimizer（Stage-2 Champions SP チューナー: S ライン + CRN + ホールドアウト採用ゲート）
├── data/reg_md_meta_pool.json   # 厳選候補セット（37）とベンチマーク構築（POOL_MODE="curated"）
├── data/reg_md_full_dex_pool.json  # Reg M-D 全 285 種・377 セット + species_pools + ベンチマーク 24 構築（POOL_MODE="full_dex"）
├── scripts/setup_showdown.sh    # Showdown の clone + build
├── scripts/battle_worker.mjs    # 永続 Node バトルワーカー（対戦・pack_team・validate_team を 5〜10 倍高速化）
├── scripts/generate_full_dex_pool.mjs  # full_dex プールを live Showdown で検証しつつ生成
├── notebooks/
│   ├── 01_colab_setup_and_benchmark.ipynb
│   ├── 02_colab_team_optimizer.ipynb
│   ├── 03_colab_rl_training.ipynb
│   ├── 04_colab_psro_and_advisor.ipynb
│   └── 05_colab_universal_league.ipynb
└── tests/
```

## Private リポジトリの準備（Colab Secrets）

`rent614/poke` は Private リポジトリです。Colab から clone するには GitHub の Personal Access Token を Colab Secrets に登録します。

1. GitHub → Settings → Developer settings → Personal access tokens で、`rent614/poke` の **Contents: Read** 権限（classic なら `repo`）を持つトークンを発行
2. Colab の左メニュー「🔑 シークレット」で名前 `GITHUB_TOKEN`、値にトークンを登録し、「ノートブックからのアクセス」をオン
3. 各ノートブックの「2. リポジトリの取得」セルが `userdata.get("GITHUB_TOKEN")` で自動的に認証付き URL を使います（ログ上ではトークンは `***` に伏せられます）

## Colab Pro クイックスタート

ノートブックを Colab で開いて上から順に実行するのが最短です。成果物はすべて `DRIVE_ROOT`（既定 `/content/drive/MyDrive/poke_md`）に保存されます。

| ノートブック | 内容 | 推奨ランタイム |
|---|---|---|
| `01_colab_setup_and_benchmark.ipynb` | 環境構築、format ID 検出、メタプールの検証、ベンチマーク | CPU（ハイメモリ） |
| `02_colab_team_optimizer.ipynb` | 進化的 Teambuilder + SP 配分（Drive にチェックポイント保存・再開可能） | CPU（ハイメモリ） |
| `03_colab_rl_training.ipynb` | 自己対戦 / 公開リプレイ収集 → オフライン RL → PFSP → 評価 | **GPU（L4 / A100）** |
| `04_colab_psro_and_advisor.ipynb` | PSRO 共進化（ナッシュメタ・カウンター構築）+ ランクマッチアドバイザー | CPU（ハイメモリ） |
| `05_colab_universal_league.ipynb` | **ハイブリッド汎用構築探索**（擬似ランクマ Elo リーグ + 天敵・弱点診断 + 未知 60 構築ホールドアウト検証）。過学習しない汎用構築が欲しいときの第一候補 | CPU（ハイメモリ） |

手動で行う場合は、Colab のセルに次を貼り付けます。

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
%%bash
set -e
cd /content
# Private リポジトリ: GITHUB_TOKEN を環境変数に入れておく
[ -d poke ] || git clone "https://${GITHUB_TOKEN}@github.com/rent614/poke.git" poke
cd poke && git pull --ff-only || true
pip install -q -e .
bash scripts/setup_showdown.sh          # Node.js 20+ が無ければ NodeSource から自動インストール
```

```python
from poke_md.config import ProjectConfig
from poke_md.showdown.bridge import ShowdownBridge
from poke_md.mechanics.team import load_meta_pool
from poke_md.agents import HeuristicAgent, RandomAgent
from poke_md.eval.runner import evaluate_matchup

config = ProjectConfig.for_colab(drive_root="/content/drive/MyDrive/poke_md", repo_dir="/content/poke")
fmt = config.detect_format_id()
bridge = ShowdownBridge(config.showdown_dir, fmt)

candidate_sets, benchmark_teams = load_meta_pool(config.meta_pool_path)
team_a, team_b = benchmark_teams[0], benchmark_teams[1]
stats = evaluate_matchup(
    bridge, team_a, team_b,
    agent1_factory=lambda: HeuristicAgent(),
    agent2_factory=lambda: RandomAgent(),
    n_games=20, num_workers=config.num_workers,
)
print(stats.p1_winrate, stats.avg_turns)
```

### 全約337種プール（`full_dex`）と UCB1 バンディットによるマイナーポケモン発掘

`data/reg_md_full_dex_pool.json` は Reg M-D で合法な **全約337種（マイナー・メガ含む）** の 400+ セットと、
約10アーキタイプのベンチマーク構築を収録した候補プールです。`scripts/generate_full_dex_pool.mjs` が live Showdown の
バリデータで 1 セットずつ検証しながら生成するので、Showdown 更新後は再生成してください。
読み込みは厳選プールと同じ `load_meta_pool()` で行えます。

```bash
node scripts/generate_full_dex_pool.mjs   # data/reg_md_full_dex_pool.json を再生成
```

```python
from poke_md.eval.teambuilder import EvolutionaryTeamBuilder

candidate_sets, benchmark_teams = load_meta_pool(config.full_dex_pool_path)
builder = EvolutionaryTeamBuilder(bridge, candidate_sets, benchmark_teams,
                                  sampling_mode="ucb", ucb_c=0.45)  # "uniform" で一様サンプリング
ranked = builder.run(generations=10)
builder.top_performing_sets(min_trials=2, top_k=20)  # 高勝率セット（is_curated=False がダークホース）
```

`sampling_mode="ucb"`（既定）は UCB1 バンディットで候補セットを選ぶため、未試行のマイナーポケモンにも公平に試行枠を与えつつ、
勝率の高いダークホースを自動で重点的に探索します。

ノートブック 02 / 04 では設定セルで切り替えます。

| 設定 | 値 | 内容 |
|---|---|---|
| `POOL_MODE` | `"full_dex"`（既定） / `"curated"` | 全約337種プール / 厳選37セット（full_dex が無ければ curated にフォールバック） |
| `SAMPLING_MODE`（02 のみ） | `"ucb"`（既定） / `"uniform"` | UCB1 バンディットによる全337種・マイナーポケモン発掘 / 一様サンプリング |
| `VALIDATE_CANDIDATES` | `False`（既定） / `True` | 候補セットの全件検証（Colab CPU で約60秒）。full_dex は事前検証済みなので、Showdown 更新後やプール編集時だけ `True`。ベンチマーク構築と出力する上位構築は常に検証 |

### 技 / 持ち物 / 性格 / SP の微調整ミューテーション（`species_pools`）

`data/reg_md_full_dex_pool.json` にはトップレベルの `species_pools`（任意）として、正規化した種族 ID
（例: `"heatran"`, `"rotomwash"`）ごとの候補プールを収録しています。

- `viable_moves`: その種族が Reg M-D で使える競技向けの技（10〜16 個）
- `viable_items`: 合法な Champions 持ち物（メガストーンがあればそれも含む）
- `viable_natures`: 競技向けの性格

`EvolutionaryTeamBuilder` に渡すと、ポケモンの入れ替えに加えて **技 1 枠の入れ替え・持ち物・性格・SP 配分** を
個体単位で自由に微調整し、環境メタに刺さる技や持ち物を発掘します。アイテムクローズ（持ち物の重複禁止）・メガ 1 体まで・
とつげきチョッキ持ちに変化技を入れない、といった制約はミューテーション後も常に守られます。

```python
from poke_md.mechanics.team import load_meta_pool, load_species_pools

candidate_sets, benchmark_teams = load_meta_pool(config.full_dex_pool_path)
species_pools = load_species_pools(config.full_dex_pool_path)  # キーが無ければ {}
builder = EvolutionaryTeamBuilder(bridge, candidate_sets, benchmark_teams,
                                  species_pools=species_pools,
                                  mutate_moves=True, mutate_item=True,
                                  mutate_nature=True, mutate_sp=True)
psro = PSROCoEvolver(bridge, candidate_sets, initial_meta_teams=benchmark_teams,
                     species_pools=species_pools)  # PSRO 内の進化探索にもそのまま転送
```

ノートブック 02 では設定セルの `MUTATE_MOVES` / `MUTATE_ITEM` / `MUTATE_NATURE` / `MUTATE_SP` で個別にオン・オフできます
（04 は `species_pools` を `PSROCoEvolver` に渡します）。

02 ノートブックの「5-3. 発掘された高勝率ポケモン」で `top_performing_sets()` の結果を表として表示し、厳選プール外のダークホースを強調します。

`benchmark_teams` の要素がそのまま `evaluate_matchup` に渡せない形式の場合は、ノートブック内の `as_paste()` ヘルパーのように Showdown のチームペースト文字列へ変換してください。

### 永続 Node バトルワーカー（`scripts/battle_worker.mjs`）

`ShowdownBridge(..., use_persistent_worker=True)`（既定）は、Showdown を読み込んだ Node プロセスを起動したまま再利用し、
対戦・`pack_team`・`validate_team` をそのワーカー経由で実行します。1 戦ごとに Node を起動し直すコストがなくなるため、
Colab CPU・ローカル Mac ともに約 5〜10 倍速くなります（目安。環境によって差があります）。
使い終わったら `bridge.close()` でワーカーを終了してください。

ノートブック 02 / 04 では `config.num_workers = max(2, os.cpu_count() or 2)` とし、2 コアの Colab CPU でも
2 本のワーカーで並列に対戦させます。

### 2-ply 戦術探索エージェント（`TacticalSearchAgent`）

`poke_md.agents.TacticalSearchAgent` は 1-ply の `ExpectimaxAgent` を置き換える既定の対戦 AI です
（`NeuralBattleAgent(use_tactical=True)` / `UniversalTeamOptimizer` / `SPOptimizer` の既定）。

- **2-ply 同時手番ゲーム行列**: 自分の全合法手（メガ・積み・回復・変化技・とんぼ返り・交代）× 相手の有力行動
  （上位攻撃・回復/積み・最適な交代先）を 2 ターン先まで評価し、期待値 72% + 最悪値 28% でブレンド
- **相手ステータスの厳密な Lv50 推定**: meta_sets の SP・性格から Champions の Lv50 式で実数値を計算
  （例: ようきガブリアスの S を約 138 ではなく 169 と推定）
- **メカニクス**: 天候（晴れ/雨/砂/雪）・フィールド（グラス/エレキ/サイコ/ミスト）・壁・おいかぜ・トリックルーム、
  マルチスケイル / てんねん / ばけのかわ / もふもふ等の特性、反動・吸収、グラススライダーの先制化、
  サイコフィールドの先制技無効、ふいうち失敗、であいがしら（場に出た 1 ターン目のみ）、
  倒されそうな場合の「捨て出し（無償交代）」価値
- **6→3 同時選出**: 全 20 通りの 3 体 × 先発 3 通りを、相手 6 体への同時カバー率・相性補完・先発性能で採点（メガ 2 体選出は回避）
- **ライブ Showdown ベンチマーク（24 構築）**: 対 `ExpectimaxAgent` 66.7%（非ミラー）/ 63.3%（ミラー）、
  対 `HeuristicAgent` 74.0%（非ミラー）/ 68.8%（ミラー）、約 33 games/s

```python
from poke_md.agents import TacticalSearchAgent

agent = TacticalSearchAgent(meta_sets=meta_sets)
```

## Phase 3: 強化学習（`poke_md.rl`）

`notebooks/03_colab_rl_training.ipynb` の流れです。

1. **データ収集** — `collect_selfplay_dataset(bridge, teams, agent_factory, encoder, n_games, num_workers, seed, output_dir)` で
   2-ply 教師 `TacticalSearchAgent` の自己対戦軌跡（選出サンプルとターンごとのサンプル）を JSONL に保存。
   任意で `download_public_replays(format_id, output_dir)` + `parse_public_replay_log(log_text, encoder)` により Showdown の公開リプレイも取り込み
2. **オフライン学習** — `OfflineRLTrainer(preview_model, battle_model)` の `train_preview()` / `train_battle()` で
   `TeamPreviewNet`（6→3 選出）と `BattlePolicyValueNet`（方策 + 価値）を勝敗重み付き BC / AWAC で学習
3. **PFSP** — `PFSPTrainer(...).run(iterations, games_per_iter, checkpoint_dir)` で Heuristic と過去チェックポイントを相手に自己対戦 RL
4. **評価** — `NeuralBattleAgent(preview_model, battle_model, use_tactical=True, search_rerank=True)` を `evaluate_matchup` で Tactical / Expectimax / Heuristic / Random と対戦

```python
from poke_md.rl.models import TeamPreviewNet, BattlePolicyValueNet
from poke_md.rl.nn_agent import NeuralBattleAgent

agent = NeuralBattleAgent(
    preview_model=TeamPreviewNet.load("final/preview.pt", map_location="cpu"),
    battle_model=BattlePolicyValueNet.load("final/battle.pt", map_location="cpu"),
    meta_sets=meta_sets, temperature=0.1, use_tactical=True, search_rerank=True,
)
```

学習済みモデルは `DRIVE_ROOT/runs/rl/<RL_RUN_NAME>/final/` に保存され、04 ノートブックが読み込みます。

## Phase 4: PSRO 共進化とランクマッチアドバイザー

### PSRO（`poke_md.eval.psro`）

`PSROCoEvolver` はメタ構築間の勝率行列からナッシュ均衡の混合比を求め、その混合メタに勝つカウンター構築を進化的に探索してメタへ追加します。

```python
from poke_md.eval.psro import PSROCoEvolver

psro = PSROCoEvolver(bridge, candidate_sets, initial_meta_teams=benchmark_teams,
                     agent_factory=agent_factory, population_size=10, games_per_benchmark=4)
result = psro.step(generations=3, checkpoint_dir="psro_ckpt")
result["nash_weights"], result["winrate_matrix"], result["best_counter_team"], result["best_counter_winrate"]
```

### ランクマッチアドバイザー（`poke_md.advisor.ranked_advisor`）

```python
from poke_md.advisor.ranked_advisor import RankedMatchAdvisor, format_preview_report, format_turn_report

advisor = RankedMatchAdvisor(my_team, meta_sets=meta_sets, neural_agent=None)  # 学習済みなら NeuralBattleAgent を渡す

# 6→3 選出: 相手の 6 匹から Top 5 の選出と理由
print(format_preview_report(advisor.recommend_team_preview(opponent_species, top_k=5)))

# ターンごとの推奨: 相手の型推定（Belief）と Top 3 行動
belief, recs = advisor.recommend_turn(
    own_active="Garchomp", own_hp_frac=1.0, opp_active="Dragonite", opp_hp_frac=1.0,
    own_bench=["Gholdengo", "Rotom-Wash"], opp_revealed_moves=["Extreme Speed"],
    opp_revealed_item="", opp_revealed_ability="", can_mega=False, turn=1, top_k=3,
)
print(format_turn_report(belief, recs))
```

CLI からも実行できます（引数は `--help` を参照）。

```bash
python -m poke_md.advisor.ranked_advisor --help
```

## Phase 5: ハイブリッド汎用構築探索（`poke_md.league`）

02（ベンチマーク特化）や 04（Nash メタへのカウンター）は「既知の相手」に強い構築を探すため、評価に使った相手へ過学習しがちです。
`UniversalTeamOptimizer` は次の 3 つを組み合わせ、**見たことのない相手を含むランクマッチ全体で勝ち越せる汎用構築** を探します。

- **② 動的ランクマ分布生成**（`EmpiricalMetaGenerator`）: 全種プールから使用率の偏りを再現したランクマ風構築を毎ラウンド生成してリーグへ補充。`ingest_public_replays()` で Showdown 公開リプレイの人間構築も取り込み可能
- **④ 天敵生成・弱点診断**（`NemesisFinder`）: 上位構築ごとに最も刺さる構築（Adversarial Nemesis）を探索し、受けられない攻撃タイプ・脅威ポケモンを弱点診断レポートとして出力。天敵はリーグに追加される
- **① 永続 Elo リーグ ＆ 未知 60 構築ホールドアウト検証**（`RankedLeague`）: benchmark / evolved / meta_gen / replay / nemesis の全構築を層別マッチングで戦わせて Elo を更新し、上限を超えたら下位を自動で除外。最後に探索中に一度も使わなかった 60 構築で汎化性能（`generalization_score`）を検証

```python
from poke_md.league import UniversalTeamOptimizer

optimizer = UniversalTeamOptimizer(
    bridge=bridge, candidate_sets=meta_sets, initial_teams=valid_teams, species_pools=species_pools,
    agent_factory=agent_factory, work_dir=LEAGUE_DIR, holdout_size=60, initial_meta_teams_count=60,
    opponents_per_eval=16, games_per_opponent=2, population_size=14, max_league_size=250,
    num_workers=config.num_workers, seed=42,
)
optimizer.ingest_public_replays(FORMAT_ID, max_replays=30)          # 任意
for _ in range(4):
    summary = optimizer.run_round(generations=8, nemesis_top_k=4)   # 毎ラウンド work_dir に保存
top = [e.team for e in optimizer.league.leaderboard(top_k=5)]
for h in optimizer.evaluate_holdout(top, games_per_holdout=2, nemesis_games=6):
    print(h.generalization_score, h.holdout_winrate, h.nemesis_winrate, h.weakness_report.summary_lines)
```

**いつ 05 を使うか**: ランクマッチに実際に持ち込む構築を決めるときは 05 が最適です。
`notebooks/05_colab_universal_league.ipynb` は上位構築の Showdown ペースト・Champions SP 配分・弱点診断を
`DRIVE_ROOT/runs/league/<LEAGUE_RUN_NAME>/export/`（`universal01.txt`〜`universal05.txt`, `summary.json`, `sp_tuning_report.json`）に出力します。

### Stage-2 Champions SP チューナー（`poke_md.league.sp_tuner.SPOptimizer`）

Stage 1（リーグ進化探索）で確定した上位構築について、**6 体の種族・技・持ち物・性格を固定したまま**、各スロットの SP 配分（1 能力 0〜32 / 合計 66）だけを専用に最適化します。

- **S ライン調整**: ガントレット相手の Lv50 実数値から素早さラインを集計し、`min_sp_to_outspeed()` で「抜ける最小 SP」を算出して余りを耐久へ回す。竜舞・ニトロチャージ等の積み技持ちは **+1 ライン**（×1.5）も考慮し、トリックルーム・勇敢 / 冷静型は S に振らない
- **役割別の候補配分**（`generate_sp_candidates()`）: 物理 / 特殊アタッカーは S ライン調整・耐久寄せ（bulky sweeper）、受けは HB/HD 複合耐久（`mixed_bulk_*`）、高 HP 受け（ヘイラッシャ等）は B/D 分散（`high_hp_mixed_bulk`）、AV 持ちは HB 寄せ（`av_phys_bulk` / `av_hp_def`）
- **CRN（Common Random Numbers）座標上昇**: 上位 Elo ＋ 天敵の固定ガントレット（`build_gauntlet()`）に **固定シード・先後入替** で対戦させ、1 スロットずつ候補を比較。勝ち配分の周辺は ±4 SP で局所探索
- **未知ホールドアウトによる厳格な採用ゲート**: 探索で一度も使っていないホールドアウト構築で、元の配分と調整後を同一シードで再測定し、**勝率が維持・向上したときだけ採用**（ガントレットへの過学習を防止）

```python
from poke_md.league import SPOptimizer, build_gauntlet

sp_optimizer = SPOptimizer(bridge=bridge, agent_factory=agent_factory, meta_sets=meta_sets,
                           games_per_opponent=2, max_candidates_per_slot=7, num_workers=config.num_workers)
for hr in holdout_results[:3]:
    gauntlet = build_gauntlet(optimizer.league, hr.team, nemesis_team=hr.weakness_report.nemesis_team, size=12)
    res = sp_optimizer.tune_team(hr.team, gauntlet_opponents=gauntlet, holdout_opponents=optimizer.holdout_teams,
                                 holdout_before_winrate=hr.holdout_winrate)
    if res.adopted:
        hr.team = res.final_team   # ホールドアウトで検証済みの SP 配分で出力
```

05 ノートブックでは `RUN_SP_TUNING = True`（既定）のとき 7.5 章で上位 `SP_TUNE_TOP_K` 構築を自動チューニングし、採用された配分がそのまま `universal0X.txt` に反映されます。

## ローカル開発

```bash
git clone https://github.com/rent614/poke.git poke && cd poke   # Private: gh auth login か SSH で認証
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Showdown のセットアップ（Node.js >= 20 が必要）
bash scripts/setup_showdown.sh
# 既存チェックアウトを最新化したい場合
SHOWDOWN_UPDATE=1 bash scripts/setup_showdown.sh

# テスト
python3 -m unittest discover -s tests
```

強化学習系（Phase 3 以降、`poke_md.rl` と 03 / 04 ノートブック）の依存は extra で入れます。

```bash
pip install -e ".[rl]"
```

## Showdown パッチ差分への対応

Showdown の Champions 実装は更新が速く、メタプール（`data/reg_md_meta_pool.json`）のセットが
最新のバリデータで弾かれることがあります。

- `notebooks/01_...` はすべての候補セット・ベンチマーク構築を `bridge.validate_team()` にかけ、不正なものをエラー付きで一覧表示します。
- `notebooks/02_...` は不正なセットを自動で除外し、除外理由をレポートしてから最適化を始めます（候補セットの全件検証は `VALIDATE_CANDIDATES = True` のとき）。

表示されたエラーに従って `data/reg_md_meta_pool.json` を修正するか、`node scripts/generate_full_dex_pool.mjs` で `data/reg_md_full_dex_pool.json` を再生成してください。
