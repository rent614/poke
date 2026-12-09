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
| **Phase 3** | Offline RL / 模倣学習 + PFSP（Prioritized Fictitious Self-Play）+ Team Preview（選出）NN | `poke_md` の `rl` extra（`torch`, `gymnasium`, `poke-env`） |
| **Phase 4** | PSRO による構築と方策の共進化 + ランクマッチ用アドバイザー | — |

## ディレクトリ構成

```
poke/
├── src/poke_md/            # Python パッケージ
│   ├── config.py           # ProjectConfig（Colab / ローカルのパスと format ID 検出）
│   ├── mechanics/team.py   # load_meta_pool, save_team_paste
│   ├── showdown/bridge.py  # ShowdownBridge（validate_team / run_battle）
│   ├── agents/             # RandomAgent, HeuristicAgent
│   └── eval/               # runner（勝率評価）, teambuilder（進化的探索）
├── data/reg_md_meta_pool.json   # 候補セットとベンチマーク構築
├── scripts/setup_showdown.sh    # Showdown の clone + build
├── notebooks/                   # Colab Pro 用ノートブック
└── tests/
```

## Colab Pro クイックスタート

ノートブックを Colab で開いて上から順に実行するのが最短です。

1. `notebooks/01_colab_setup_and_benchmark.ipynb` — 環境構築、format ID 検出、メタプールの検証、ベンチマーク
2. `notebooks/02_colab_team_optimizer.ipynb` — 進化的 Teambuilder（Drive にチェックポイント保存・再開可能）

手動で行う場合は、Colab のセルに次を貼り付けます。

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
%%bash
set -e
cd /content
[ -d poke ] || git clone https://github.com/rent614/poke.git poke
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

`benchmark_teams` の要素がそのまま `evaluate_matchup` に渡せない形式の場合は、ノートブック内の `as_paste()` ヘルパーのように Showdown のチームペースト文字列へ変換してください。

## ローカル開発

```bash
git clone https://github.com/rent614/poke.git poke && cd poke
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Showdown のセットアップ（Node.js >= 20 が必要）
bash scripts/setup_showdown.sh
# 既存チェックアウトを最新化したい場合
SHOWDOWN_UPDATE=1 bash scripts/setup_showdown.sh

# テスト
python3 -m unittest discover -s tests
```

強化学習系（Phase 3 以降）の依存は extra で入れます。

```bash
pip install -e ".[rl]"
```

## Showdown パッチ差分への対応

Showdown の Champions 実装は更新が速く、メタプール（`data/reg_md_meta_pool.json`）のセットが
最新のバリデータで弾かれることがあります。

- `notebooks/01_...` はすべての候補セット・ベンチマーク構築を `bridge.validate_team()` にかけ、不正なものをエラー付きで一覧表示します。
- `notebooks/02_...` は不正なセットを自動で除外し、除外理由をレポートしてから最適化を始めます。

表示されたエラーに従って `data/reg_md_meta_pool.json` を修正してください。
