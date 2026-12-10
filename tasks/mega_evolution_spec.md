# 対戦 AI（`TacticalSearchAgent`）メガシンカ精密化 設計仕様書

- **対象リポジトリ**: `/Users/onogi/dev/poke`
- **対象フォーマット**: `[Gen 9 Champions] BSS Reg M-D`（Showdown format ID: `gen9championsbssregmd`, `mod: 'champions'`, `third_party/pokemon-showdown/config/formats.ts:85-89`）
- **対象スコープ**: 対戦 AI の内部予測・探索・選出におけるメガシンカの扱い（構築探索 `teambuilder.py` やリーグ運用 `ranked_league.py` / `sp_tuner.py` のロジック自体は変更しない）
- **実装担当**: 後続実装エージェント（本仕様書に従って実装・検証する）

---

## 0. 背景と現行コードの具体的課題

実際の対戦処理は同梱の Pokemon Showdown（`third_party/pokemon-showdown`）が実行するためメガシンカは正確に動作する。しかし `TacticalSearchAgent`（`src/poke_md/agents/tactical_agent.py`）の内部予測に以下の欠陥があり、メガ軸構築の評価が大きく歪んでいる。

1. **自分のメガ手予測が一律倍率**: `_make_own_actor`（`src/poke_md/agents/tactical_agent.py:668-710`）で `mega=True` のとき `atk/spa ×1.16`、`def/spd ×1.10`、`spe ×1.08` と一律乗算している。メガ後の真の種族値・タイプ・特性を一切参照していない。
   - 例: メガクチート（攻撃 85→105＋ちからもち ×2.0）の火力を約 **1/2 に過小評価**、メガガブリアスZ（素早さ 102→151, 特攻 80→141, ドラゴン単, ふゆう）の素早さを +8% と誤認、メガペンドラー（素早さ 112→62）やメガガブリアス（102→92）の**素早さ低下**を逆に上昇と誤認。
2. **相手のメガ予測のバグと一律倍率**:
   - `_estimate_opp_stats_exact`（`src/poke_md/agents/tactical_agent.py:430-475`）で `opp_obs.is_mega` なら一律 `×1.15`（440 行）。
   - さらに 437 行で `key = normalize_id(opp_obs.species)` として `self._meta_by_species` を引くため、メガ後（例: `Mawile-Mega` → `mawilemega`）はベース種族キー `mawile` にヒットせず `_fallback_lv50_stats` に落ちる。しかも参照する `opp_belief.base_stats` はベース種族の種族値（`src/poke_md/agents/belief.py:399`）。
   - `BattleState.ingest_line`（`src/poke_md/showdown/protocol.py:363-375`）が `detailschange` / `-mega` 時に `mon.revealed_ability` をクリアしないため、メガ前に発動した特性（例: クチートの `Intimidate`）がメガ後も残り続け、`Huge Power` が無視される。
   - メガ前に相手がメガシンカしてくる可能性（今ターンのメガ＋攻撃）が行動予測に入っていない。
3. **メガタイミングの固定化**: `_simulate_cell`（`src/poke_md/agents/tactical_agent.py:1232-1233`）に `if is_mega: total_val += 18.0` の一律ボーナスがあり、温存すべき局面（S 低下、不利なタイプ変化、控えメガ温存）でも即メガしやすい。
4. **選出評価（6→3）の過小評価**: `_pair_matchup_score`（`src/poke_md/agents/tactical_agent.py:499-552`）と `score_team_previews`（554-636 行）がメガストーン持ちをメガ前の種族値・タイプ・特性で評価している。
5. **技データと特性補正の欠落・バグ**:
   - `MOVE_DEX`（`src/poke_md/agents/belief.py:26-195`）は手書き約 140 技のみで、接触・牙・斬撃・波動・パンチ・弾丸・連続技・追加効果フラグを持たず、`data/reg_md_full_dex_pool.json` のメガセットが使う 97 技のうち **33 技が未登録**（`Double-Edge`, `Meteor Mash`, `High Jump Kick`, `Light of Ruin`, `Headlong Rush`, `Glaive Rush`, `Shell Smash` 等がすべてノーマル物理威力 75 にフォールバック）。
   - `tactical_agent.py:319-320` で `toughclaws`, `sheerforce`, `sharpness`, `strongjaw` が対象外技にも一律 1.3 倍になっている。
   - `src/poke_md/mechanics/type_chart.py:57-91` の `_IMMUNITY_ABILITIES` / `_DAMAGE_MOD_ABILITIES` はスペース入りキー（`"thick fat"`, `"flash fire"` 等）だが、Showdown の `|request|` 由来の `OwnPokemonSlot.ability` はスペースなし ID（`"thickfat"`, `"flashfire"`）のため一致しない。逆にスペース入り `"Thick Fat"` が渡されると `type_chart.py:126` と `tactical_agent.py:338-339` で **0.5×0.5 = 0.25 倍に二重適用**されるバグがある。

> **注（プール件数の実測値）**: `data/reg_md_full_dex_pool.json` の実測では全 379 セット中 **86 セット**がメガストーン持ち（`PokemonSet.is_mega_stone_holder()` で確認）、24 個の `benchmark_teams` のうち **23 構築**がメガ枠を含む（うち 2 構築は 6 体中に 2 メガ枠）。Showdown `gen9championsbssregmd` の Dex 上には **85 種類のメガストーン**・**89 件の `(base, stone) -> mega` 対応**（`Greninjite`, `Meowsticite`, `Tatsugirinite` が複数フォルム対応）が存在する。

---

## 1. データ源と読み込み設計

### 1.1 正とするデータ源
- **唯一の正（Single Source of Truth）**: 同梱 Showdown（`third_party/pokemon-showdown`）の `Dex.forFormat("gen9championsbssregmd")`（`data/` および `data/mods/champions/` が自動マージされた結果）。
- Champions 独自のメガシンカ（`Garchomp-Mega-Z`, `Heatran-Mega`, `Golisopod-Mega`, `Tatsugiri-*-Mega`, `Lucario-Mega-Z`, `Starmie-Mega`, `Clefable-Mega`, `Feraligatr-Mega`, `Dragonite-Mega`, `Absol-Mega-Z`, `Raichu-Mega-X/Y` 等）および Champions 独自特性（`Dragonize`, `Aura Guard`, `Eelevate`, `Fire Mane`, `Mega Sol`, `Piercing Drill`, `Spicy Spray`, `Special Order`）はすべて `third_party/pokemon-showdown/data/` + `data/mods/champions/` に定義済み。

### 1.2 生成スクリプトと静的 JSON 出力
既存の `scripts/generate_full_dex_pool.mjs`（27-30 行で `Dex.forFormat(FORMAT_ID)` を利用）と同じパターンで、Node スクリプトを 1 本追加して静的 JSON を生成しリポジトリにコミットする。

- **新規スクリプト**: `scripts/export_champions_dex.mjs`
- **出力ファイル**: `data/champions_dex.json`（実測サイズ約 **179 KB**）
- **生成コマンド**: `node scripts/export_champions_dex.mjs`（`scripts/setup_showdown.sh` 完了後に再実行可能）

#### `data/champions_dex.json` スキーマ
```json
{
  "metadata": {
    "format_id": "gen9championsbssregmd",
    "mega_stones_count": 85,
    "mega_entries_count": 89,
    "species_count": 400,
    "moves_count": 525
  },
  "mega_by_stone_and_base": {
    "mawilite": {
      "mawile": {
        "stone_name": "Mawilite",
        "base_name": "Mawile",
        "mega_id": "mawilemega",
        "mega_name": "Mawile-Mega",
        "base_stats": {"hp": 50, "atk": 105, "def": 125, "spa": 55, "spd": 95, "spe": 50},
        "types": ["Steel", "Fairy"],
        "ability": "Huge Power",
        "ability_id": "hugepower"
      }
    },
    "tatsugirinite": {
      "tatsugiri": { "...": "Tatsugiri-Curly-Mega" },
      "tatsugiridroopy": { "...": "Tatsugiri-Droopy-Mega" },
      "tatsugiristretchy": { "...": "Tatsugiri-Stretchy-Mega" }
    }
  },
  "mega_by_form": {
    "mawilemega": {
      "stone_id": "mawilite",
      "stone_name": "Mawilite",
      "base_id": "mawile",
      "base_name": "Mawile",
      "mega_name": "Mawile-Mega",
      "base_stats": {"hp": 50, "atk": 105, "def": 125, "spa": 55, "spd": 95, "spe": 50},
      "types": ["Steel", "Fairy"],
      "ability": "Huge Power",
      "ability_id": "hugepower"
    }
  },
  "mega_stones_by_base": {
    "charizard": ["charizarditex", "charizarditey"],
    "garchomp": ["garchompite", "garchompitez"],
    "lucario": ["lucarionite", "lucarionitez"]
  },
  "species": {
    "garchomp": {
      "name": "Garchomp",
      "types": ["Dragon", "Ground"],
      "base_stats": {"hp": 108, "atk": 130, "def": 95, "spa": 80, "spd": 85, "spe": 102},
      "abilities": ["Sand Veil", "Rough Skin"]
    }
  },
  "moves": {
    "playrough": {
      "name": "Play Rough",
      "type": "Fairy",
      "category": "Physical",
      "bp": 90,
      "acc": 0.9,
      "prio": 0,
      "flags": ["contact", "protect"],
      "multihit": null,
      "has_secondary": true
    }
  }
}
```

#### Showdown からの抽出ルール（`scripts/export_champions_dex.mjs`）
1. **メガ対応表**: `dex.items.all()` のうち `item.exists && !item.isNonstandard && item.megaStone` を走査し、`Object.entries(item.megaStone)` の各 `[baseName, megaName]` について `dex.species.get(baseName)` / `dex.species.get(megaName)` から種族値・タイプ・`abilities["0"]` を取得する（全 89 件すべて `abilities` は単一、`isNonstandard` は `null`、HP 種族値変化は 0 件であることを確認済み）。
2. **種族表**: `dex.species.all()` のうち `sp.exists && !sp.isNonstandard && !sp.isCosmeticForme`（全 400 件、メガフォルムも含む）を出力する。
3. **技表**: `dex.moves.all()` のうち `mv.exists && !mv.isNonstandard && !mv.isZ && !mv.isMax`（全 525 件）を出力する。`flags` は `["contact", "bite", "slicing", "pulse", "punch", "bullet", "sound", "protect", "noparentalbond"]` に絞って軽量化する。`multihit`（数値または `[2, 5]` 配列）と `has_secondary = Boolean(mv.secondary || (mv.secondaries && mv.secondaries.length > 0))` を含める。

### 1.3 Python 側ローダ（新規モジュール `src/poke_md/mechanics/champions_dex.py`）
- `@functools.lru_cache(maxsize=1)` で `data/champions_dex.json` を**プロセス内で 1 回だけ**読み込み、不変の `ChampionsDex` インスタンスを返す（`TacticalSearchAgent.__init__` 毎にファイル読み込みしない）。
- `data/champions_dex.json` が未配置なテスト環境でもクラッシュせず空テーブルにフォールバックし、既存の `FALLBACK_SPECIES_TYPES` / `_RAW_MOVES` が引き続き機能する安全設計とする。
- 提供する主要 API（すべて引数文字列は内部で `normalize_id()` 正規化、計算量 O(1)）:
  - `get_champions_dex() -> ChampionsDex`
  - `is_mega_stone(item: str) -> bool`: `item_id in mega_by_stone_and_base`（従来の `endswith("ite")` 正規表現の置換）
  - `resolve_mega_form(species: str, item: str) -> Optional[MegaFormInfo]`: `(item_id, base_id)` で解決（`Tatsugiri` のような複数フォルム対応。`base_id` 完全一致がなければ `mega_by_stone_and_base[item_id]` の先頭フォールバックを返す）
  - `get_mega_form(mega_species: str) -> Optional[MegaFormInfo]`: `mega_by_form.get(normalize_id(mega_species))`（例: `"Charizard-Mega-X"` → `MegaFormInfo`）
  - `get_mega_forms_for_base(base_species: str) -> list[MegaFormInfo]`: ベース種族から可能なメガフォルム一覧を取得
  - `get_species(species: str) -> Optional[SpeciesInfo]`: ベース・メガ問わず全 400 種族の `types`, `base_stats`, `abilities` を取得
  - `get_move(move_name_or_id: str) -> Optional[MoveRecord]`: Showdown 由来の技データ・フラグを取得
- **`belief.py` との統合**:
  - `MoveInfo`（`src/poke_md/agents/belief.py:14-23`）にオプションフィールドを追加（後方互換を維持）:
    - `flags: frozenset[str] = frozenset()`
    - `multihit: Optional[tuple[int, int] | int] = None`
    - `has_secondary: bool = False`
  - `lookup_move_info()`（`belief.py:198-203`）はまず既存の `MOVE_DEX`（`tag` 情報付き）を参照し、`champions_dex.get_move()` の `flags` / `multihit` / `has_secondary` をマージ（モジュール初期化時に 1 回統合辞書を構築）。`MOVE_DEX` にない 385+ 技（`Double-Edge`, `Meteor Mash`, `High Jump Kick`, `Shell Smash` 等）も `champions_dex` から自動補完し、`tag` は `_SETUP_DELTAS` / 回復・設置・対面操作・状態異常・まもる・壁の判定テーブルで自動付与する。
    - **重要**: `Shell Smash`（`shellsmash`）のように `MOVE_DEX` に未登録だった積み技は `tag="setup"` を自動付与すること（未登録だと攻撃技扱いになるため）。
  - `OpponentBeliefTracker.get_types()`（`belief.py:291-299`）および `base_stats` 参照は `champions_dex.get_species()` を最優先参照する（`FALLBACK_SPECIES_TYPES` はフォールバックとして残す）。

---

## 2. 自分のメガ手の予測（実数値・タイプ・特性・行動順）

### 2.1 Showdown 実装におけるメガシンカのターン内タイミング（確認済み）
同梱 Showdown のコードを直接確認した結果、`gen9championsbssregmd`（`gen: 9`, `mod: 'champions'`）におけるターン進行は以下の順序で実行される。

1. **アクション優先順（`third_party/pokemon-showdown/sim/battle-queue.ts:182-194`）**:
   - `switch`: `order = 103`
   - `megaEvo`: `order = 104`
   - `move`: `order = 200`
   - `residual`: `order = 300`
   - すなわち **交代がすべて完了した直後、かつすべての技が発動する前** にメガシンカが実行される。
   - 相手が交代した場合、交代後の新ポケモンが場に出た状態でこちらのメガシンカとメガ後特性の `onStart`（天候・いかく・トレース・とくべつオーダー等）が発動する。
   - 双方が同ターンにメガシンカする場合、`megaEvo` 同士はメガ前素早さ順（`order: 104`）に実行される（天候上書きは遅い側が勝つ）。
2. **ステータス・タイプ・特性の即時変更（`third_party/pokemon-showdown/sim/battle-actions.ts:1956-1974`, `data/mods/champions/scripts.ts:229-294`）**:
   - `runMegaEvo` → `pokemon.formeChange(speciesid, item, true)` が即座に `setSpecies`（種族値・タイプ更新）、`detailschange`・`-mega` 送出、`setAbility`（新特性の `onStart` 即時発火）を行う。
   - 次のターン以降の `|request|` には、Showdown からメガ後の `details`・`stats`・`ability` がそのまま送られる（ライブ実行で確認済み）。
3. **同ターン内の行動順（素早さ・優先度の即時適用）（`third_party/pokemon-showdown/sim/battle.ts:2689-2733, 2992-3001`）**:
   - `megaEvo` アクション終了直後、キュー先頭が `'move'` であるとき、`this.gen >= 8` により以下が実行される:
     ```ts
     this.updateSpeed();
     for (const queueAction of this.queue.list) {
       if (queueAction.pokemon) this.getActionSpeed(queueAction);
     }
     this.queue.sort();
     ```
   - **結論**: メガシンカした**そのターンから直ちにメガ後の素早さ・メガ後特性による素早さ補正（すいすい等）・メガ後特性による優先度変化（メガジュペッタのいたずらごころ等）が行動順に適用される**。
   - ※ Gen 6 の「メガ進化ターンはメガ前 S で行動」ルールは Gen 9 Champions には適用されない。

### 2.2 メガ後実数値の正確な算出（`OwnPokemonSlot` からの逆算＋`calc_lv50_stat`）
Showdown の `|request|` の `OwnPokemonSlot`（`src/poke_md/showdown/protocol.py:119-133`）はメガ前の実数値 `hp_max` および `stats = {atk, def, spa, spd, spe}` を持つが、性格と SP 配分は直接含まない。また `BattleAgent` のインターフェース（`src/poke_md/agents/base.py:11-28`）は変更しない方針とする。

ここで Champions の実数値式（`third_party/pokemon-showdown/data/mods/champions/scripts.ts:10-40` および `src/poke_md/mechanics/sp.py:108-132` の `calc_lv50_stat`、Lv50・IV=31）は次を満たす:
- `HP = base_hp + sp_hp + 75`
- `stat = floor((base_s + sp_s + 20) * nature_mult)`（`nature_mult ∈ {0.9, 1.0, 1.1}`、`0 <= sp <= 32`、`sum(sp) <= 66`）

#### 算出アルゴリズム（`infer_mega_lv50_stats`、新規ヘルパーを `champions_dex.py` または `sp.py` に配置）
入力: `(base_species_id, mega_species_id, hp_max, atk, def, spa, spd, spe)`（ハッシュ可能なタプルで `@functools.lru_cache(maxsize=4096)` を付与）。

1. `base_bs = dex.get_species(base_species_id).base_stats`, `mega_bs = dex.get_mega_form(mega_species_id).base_stats`。
2. `hp_sp = hp_max - base_bs["hp"] - 75`（範囲 `[0, 32]` 確認）。
3. 性格の `(boosted, hindered)` 21 パターン（無補正 1 + 補正あり 20、`NATURE_MODIFIERS` の代表性格）を走査:
   - 各能力 `s ∈ ("atk", "def", "spa", "spd", "spe")` に対し、期待値 `est = round(pre[s] / mult) - base_bs[s] - 20` の近傍 `cand_sp ∈ [max(0, est-1), min(32, est+1)]` で `calc_lv50_stat(s, base_bs[s], cand_sp, nat) == pre[s]` を満たす `cand_sp` を探す。
   - 5 能力すべて一致し `hp_sp + sum(sp) <= 66` を満たす `(nat, sp)` を候補に追加する。
   - 候補が複数ある場合の優先順位: (1) `sum(sp) == 66`、(2) `sum(sp)` が大きい、(3) 下降補正が `atk` または `spa`、(4) 上昇補正先能力の `sp >= 20`。
4. 最適 `(nat, sp)` を用いて全 6 能力を **`calc_lv50_stat(s, mega_bs[s], sp[s], nat)`** で算出する（HP は `hp_max` 維持）。
   - **検証済み精度**: `data/reg_md_full_dex_pool.json` の全 86 メガセットに対して **86/86 件（100%）誤差 0（完全一致）** を確認済み。
5. **フォールバック**（単体テストの合成ステータスや IV=0 個体など、ステップ 3 で候補が 0 件の場合）:
   - 各能力ごとに性格倍率を推定（`pre[s] > base_bs[s] + 52` → `1.1`、`pre[s] < base_bs[s] + 20` → `0.9`、それ以外 `1.0`）し、`post[s] = max(1, pre[s] + round((mega_bs[s] - base_bs[s]) * est_mult))` とする。

### 2.3 `_make_own_actor` の改修（`src/poke_md/agents/tactical_agent.py:668-710`）
- `mega=True` かつ `not (obs and obs.is_mega)` の場合:
  1. `mega_info = dex.resolve_mega_form(mon.species, mon.item)` を取得。
  2. `mega_info` が存在するなら:
     - `species = mega_info.mega_name`
     - `types = list(mega_info.types)`（例: `Charizard` → `["Fire", "Dragon"]`, `Garchomp` → `["Dragon"]`, `Golisopod` → `["Bug", "Steel"]`）
     - `ability = mega_info.ability_id`（例: `Mawile` の `intimidate` → `hugepower`）
     - 実数値は `infer_mega_lv50_stats(...)` の結果を使用（旧来の `×1.16 / ×1.10 / ×1.08` は完全撤去）。
  3. `mega_info` が見つからない場合のみ安全フォールバック（現状の倍率ではなく実数値そのまま）。
- `mega=False` で既にメガ後（`obs.is_mega == True` または `mon.species` がメガフォルム）の場合:
  - Showdown から既にメガ後の `mon.stats`・`mon.species`・`mon.ability` が届いているため、そのまま使用し `types = dex.get_species(mon.species).types` を参照する。
- 素早さ補正（まひ `×0.5`、おいかぜ `×2.0`、天候特性 `×2.0`）はメガ後の `spe` とメガ後の `ability`・新天候に対して適用する。

### 2.4 メガ進化時の即時発動効果（`_apply_on_mega_start`）
`_simulate_cell` で `is_mega == True` のとき（相手が交代した場合は相手の交代処理の**後**、技実行の**前** — Showdown の `order 103 -> 104 -> 200` と一致）、ローカルコピーしたシミュレーション状態（`sim_weather`, `sim_terrain`, `m`, `o`）に対してメガ後特性の `onStart` 効果を適用する:

| メガ後特性 | `onStart` シミュレーション効果 |
|---|---|
| `drought` | `sim_weather = "SunnyDay"` |
| `drizzle` | `sim_weather = "RainDance"` |
| `sandstream` | `sim_weather = "Sandstorm"` |
| `snowwarning` | `sim_weather = "Snow"` |
| `electricsurge` | `sim_terrain = "Electric Terrain"` |
| `grassysurge` / `psychicsurge` / `mistysurge` | 対応する `sim_terrain` を設定（トレース経由含む） |
| `intimidate` | 相手が `clearbody` / `innerfocus` / `scrappy` / `oblivious` / `owntempo` / `hypercutter` / `whitesmoke` / `fullmetalbody` でなければ `o.boosts["atk"] -= 1`（`defiant` なら `+2`, `competitive` なら `spa +2`, `contrary` なら `atk +1`） |
| `specialorder`（メガシャリタツ） | `m.boosts["spa"] = min(6, m.boosts["spa"] + 1)` |
| `trace`（メガフーディン・メガニャオニクス） | 相手特性がコピー可能（`trace`, `disguise`, `imposter`, `illusion`, `commander`, `zerotohero`, `multitype`, `protosynthesis`, `quarkdrive` 等を除く）なら `m.ability = o.ability` とし、コピーした特性が上記 `onStart` 特性であれば再帰的に 1 回発動させる |

> **重要**: `sim_weather` / `sim_terrain` は `BattleState` 本体を書き換えず、`_simulate_cell` 内のローカル変数（または軽量 `_SimField(weather, terrain, trick_room)`）として `_actor_damage`・`_effective_priority`・`_turn2_continuation` に渡すこと。

---

## 3. メガ特性の網羅一覧とダメージ・状態反映設計

### 3.1 事前修正が必要な既存バグ（共有基盤）
1. **`src/poke_md/mechanics/type_chart.py:57-91, 119-127`**:
   - `_normalize_ability()` をスペース・ハイフン・アンダースコア除去（`normalize_id` 相当: `re.sub(r"[^a-z0-9]+", "", ability.lower())`）に統一し、`_IMMUNITY_ABILITIES` / `_DAMAGE_MOD_ABILITIES` のキーも ID 形式（`"flashfire"`, `"lightningrod"`, `"thickfat"` 等）に統一する。
   - `_IMMUNITY_ABILITIES` に **`"eelevate": ("Ground",)`**（メガシビルドン、`third_party/pokemon-showdown/data/abilities.ts` & `sim/pokemon.ts:isGrounded`）を追加する。
   - `type_effectiveness()` にオプション引数 `attacker_ability: Optional[str] = None` を追加し、`attacker_ability` が `"scrappy"`（メガミミロップ）または `"mindseye"` のとき `atk in ("Normal", "Fighting")` かつ `dfn == "Ghost"` を `1.0` として扱う（既存の 3 引数呼び出しとは完全後方互換）。
2. **`Thick Fat` / `Purifying Salt` の二重適用解消**:
   - `type_chart.py:72-77` の `_DAMAGE_MOD_ABILITIES` と `tactical_agent.py:338-341` で `thickfat` と `purifyingsalt` が二重に 0.5 倍されていた。
   - **方針**: `type_effectiveness()` は純粋なタイプ相性＋無効特性＋半減特性を担う設計のまま残しつつ（既存の `tests/test_sp_and_team.py` 等の単体テストを壊さないため）、`_estimate_damage_frac`（`tactical_agent.py:338-341`）側の重複する `thickfat` / `purifyingsalt` 乗算を削除する。また `eff_def_ability` が `None`（かたやぶり時）の場合は `type_effectiveness` に `defender_ability=None` を渡しているため、かたやぶりによる `Thick Fat` / `Levitate` / `Eelevate` / `Lightning Rod` 無視も自動的に正しく動く。

### 3.2 Reg M-D 全 60 メガ特性の完全一覧と扱い
`data/reg_md_full_dex_pool.json` の全 86 メガセット（Showdown `gen9championsbssregmd` 全 89 メガフォルムと完全一致）に出現する **全 60 特性** を、影響度と実装方針で分類する。

#### A. 直接ダメージ・タイプ・命中・連続攻撃・素早さ倍率に影響（最優先・すべて `_estimate_damage_frac` / `_effective_speed` / `_apply_hit` に実装）

| # | 特性（ID） | 該当メガ（プール件数） | Showdown 実装の正確な仕様 | 予測ロジックへの反映方法 |
|---|---|---|---|---|
| 1 | Huge Power (`hugepower`) | メガクチート, メガスターミー (2) | 物理攻撃実数値 ×2.0 | 既存 `tactical_agent.py:313` を維持（メガ後特性適用で有効化） |
| 2 | Pure Power (`purepower`) | メガチャーレム (1) | 物理攻撃実数値 ×2.0 | 同上 |
| 3 | Tough Claws (`toughclaws`) | メガグソクムシャ, メガリザードンX, メガプテラ, メガメタグロス, メガガメノデス (5) | **接触技（`flags: "contact"`）**のみ威力 `5325/4096`（≒1.3×） | `tactical_agent.py:319` を修正し `"contact" in move.flags` のときのみ `bp *= 1.3` |
| 4 | Adaptability (`adaptability`) | メガスピアー, メガルカリオ, メガキラフロル (3) | 一致補正 STAB 1.5 → 2.0 | 既存 `tactical_agent.py:307` を維持 |
| 5 | Parental Bond (`parentalbond`) | メガガルーラ (1) | 単発攻撃技が 2 回ヒット、2 発目は **0.25×**（`data/mods/champions/scripts.ts:382-387`）。合計 **1.25×**。タスキ/がんじょう/ばけのかわ/マルチスケイルを 1 発目で剥がす | `_estimate_damage_frac`: `not move.multihit and "noparentalbond" not in move.flags` なら合計倍率 `1.25`（防御側マルチスケイル満タン時は 1 発目 `0.5×`＋2 発目 `0.25×` = `0.75×` 相当）。`_apply_hit`: `parentalbond` ならタスキ/がんじょう/ばけのかわを貫通して 2 発目（`0.2 * dmg` = 全体 1.25 中の 0.25）を通す |
| 6 | Pixilate (`pixilate`) | メガサーナイト, メガチルタリス (2) | ノーマル技を **Fairy** 化＋威力 `4915/4096`（**1.2×**） | `_estimate_damage_frac` 冒頭で実効技タイプ `eff_type = "Fairy"`、威力 `bp *= 1.2` に変換（STAB・相性・天候すべて変換後タイプで計算） |
| 7 | Aerilate (`aerilate`) | メガカイロス, メガボーマンダ (2) | ノーマル技を **Flying** 化＋威力 **1.2×** | 同上（`eff_type = "Flying"`, `bp *= 1.2`） |
| 8 | Refrigerate (`refrigerate`) | メガオニゴーリ (1) | ノーマル技を **Ice** 化＋威力 **1.2×** | 同上（`eff_type = "Ice"`, `bp *= 1.2`） |
| 9 | Dragonize (`dragonize`) | メガオーダイル (1) | **Champions 独自**: ノーマル技を **Dragon** 化＋威力 **1.2×**（`data/abilities.ts:dragonize`） | 同上（`eff_type = "Dragon"`, `bp *= 1.2`）※ 汎用 `_SKIN_ABILITIES = {"pixilate": "Fairy", "aerilate": "Flying", "refrigerate": "Ice", "galvanize": "Electric", "dragonize": "Dragon"}` で一括処理 |
| 10 | Technician (`technician`) | メガハッサム (1) | 威力 60 以下を ×1.5 | 既存 `tactical_agent.py:267` を維持（スキン系・連続技の単発威力との順序は Showdown に合わせ、単発 `bp <= 60` に適用） |
| 11 | Sheer Force (`sheerforce`) | メガバクーダ (1) | **追加効果あり（`move.has_secondary`）**の技のみ ×1.3 | `tactical_agent.py:319` を修正し `move.has_secondary` のときのみ `bp *= 1.3` |
| 12 | Sharpness (`sharpness`) | メガアブソルZ (1) | **斬撃技（`flags: "slicing"`）**のみ **×1.5** | `tactical_agent.py:319` を修正し `"slicing" in move.flags` のとき `bp *= 1.5` |
| 13 | Strong Jaw (`strongjaw`) | メガサメハダー (1) | **牙技（`flags: "bite"`）**のみ **×1.5** | `tactical_agent.py:319` を修正し `"bite" in move.flags` のとき `bp *= 1.5` |
| 14 | Mega Launcher (`megalauncher`) | メガカメックス (1) | **波動技（`flags: "pulse"`）**のみ **×1.5** | `"pulse" in move.flags` のとき `bp *= 1.5` を追加 |
| 15 | Iron Fist (`ironfist`) | メガケケンカニ (1) | **パンチ技（`flags: "punch"`）**のみ **×1.2** | `"punch" in move.flags` のとき `bp *= 1.2` を追加 |
| 16 | Fire Mane (`firemane`) | メガカエンジシ (1) | **Champions 独自**: 炎技使用時、攻撃/特攻 ×1.5（`data/abilities.ts:firemane`） | `atk_aid == "firemane" and eff_type == "Fire"` で `abil_mult *= 1.5` |
| 17 | Fairy Aura (`fairyaura`) | メガフラエッテ (1) | 場にいる間、**自分・相手双方**のフェアリー技威力 `5448/4096`（**1.33×**） | `(atk_aid == "fairyaura" or def_aid == "fairyaura") and eff_type == "Fairy"` で `bp *= 1.33` |
| 18 | Sand Force (`sandforce`) | メガハガネール, メガガブリアス (2) | 砂嵐時に岩/地面/鋼技 ×1.3（砂ダメージ無効） | `"sand" in w and eff_type in ("Rock", "Ground", "Steel")` で `bp *= 1.3` |
| 19 | Solar Power (`solarpower`) | メガヘルガー (1) | 晴れ時に特攻 ×1.5（ターン終了時 1/8 HP 減少） | `"sun" in w and move.category == "Special"` で `abil_mult *= 1.5`、ターン終了時処理に `-0.125` 追加 |
| 20 | Mega Sol (`megasol`) | メガメガニウム (1) | **Champions 独自**: 自分の技のみ晴れ扱い（`data/abilities.ts:megasol`） | `atk_aid == "megasol"` のとき攻撃側の `eff_weather = "sunnyday"`（炎 1.5×、水 0.5×、ソーラービーム 1 ターン、こうごうせい 2/3 回復） |
| 21 | Aura Guard (`auraguard`) | メガルカリオZ (1) | **Champions 独自**: 接触技ダメージ ×0.5（`data/abilities.ts:auraguard`、`breakable`） | `def_aid == "auraguard" and eff_def_ability is not None and "contact" in move.flags` で `def_abil_mult *= 0.5` |
| 22 | Thick Fat (`thickfat`) | メガフシギバナ (1) | 炎/氷ダメージ ×0.5 | `type_chart.py` に一本化（3.1 節参照、二重適用を解消） |
| 23 | Filter (`filter`) | メガボスゴドラ (1) | 抜群ダメージ ×0.75 | 既存 `tactical_agent.py:258` を維持 |
| 24 | Multiscale (`multiscale`) | メガカイリュー (1) | HP 満タン時ダメージ ×0.5 | 既存 `tactical_agent.py:327` を維持 |
| 25 | Levitate (`levitate`) | メガラティオス, メガラティアス, メガチリーン, メガガブリアスZ, メガマフォクシー (5) | 地面無効・非接地 | 既存 `type_chart.py` & `_is_grounded` を維持 |
| 26 | Eelevate (`eelevate`) | メガシビルドン (1) | **Champions 独自**: 地面無効・非接地＋撃破時最高能力 +1（`data/abilities.ts:eelevate`） | `type_chart.py` の `_IMMUNITY_ABILITIES` と `_is_grounded` (`tactical_agent.py:162`) に `"eelevate"` を追加 |
| 27 | Lightning Rod (`lightningrod`) | メガジュカイン (1) | 電気無効（＋特攻 +1） | `type_chart.py` の ID 正規化修正で確実に有効化 |
| 28 | Bulletproof (`bulletproof`) | メガブリガロン (1) | 弾丸技（`flags: "bullet"`）無効 | `def_aid == "bulletproof" and eff_def_ability is not None and "bullet" in move.flags` なら `0.0` を返す |
| 29 | Mold Breaker (`moldbreaker`) | メガギャラドス, メガデンリュウ, メガエンブオー (3) | 防御側特性無視（ばけのかわ・がんじょう・マルチスケイル・ふゆう・オーラガード等） | 既存 `tactical_agent.py:248` を維持＋`_apply_hit` の `sturdy` / `disguise` 判定にも `moldbreaker` 無視を追加 |
| 30 | Scrappy (`scrappy`) | メガミミロップ (1) | ノーマル・格闘がゴーストに等倍ヒット＋いかく無効 | `type_effectiveness(..., attacker_ability=attacker_ability)` で処理＋いかく無効リストに追加 |
| 31 | No Guard (`noguard`) | メガピジョット, メガライチュウY, メガルチャブル (3) | 双方の技が必中 | `_actor_damage` / `_pair_matchup_score` で `atk_aid == "noguard" or def_aid == "noguard"` なら `acc = 1.0` |
| 32 | Skill Link (`skilllink`) | メガヘラクロス (1) | 2〜5 回連続技が常に 5 回ヒット | 連続技の実効威力計算: `multihit` が `[2, 5]` なら `atk_aid == "skilllink"` で `×5.0`、通常は `×3.1`（固定 2 回技は `×2.0`、固定 3 回技は `×3.0`）。ただし既存の `Scale Shot` 等、`MOVE_DEX` 側で合算済みの威力（75）を二重掛けしないよう `champions_dex.json` の単発威力（25）を基準に一本化する |
| 33 | Protean (`protean`) | メガゲッコウガ (1) | 自分の使用技タイプに変化（全攻撃技が STAB 1.5×） | `atk_aid == "protean"` なら `has_stab = True`（`stab = 1.5`） |
| 34 | Infiltrator (`infiltrator`) | メガシャンデラ (1) | 壁（リフレクター・ひかりのかべ・オーロラベール）無視 | `atk_aid == "infiltrator"` なら `screen_mult = 1.0` |
| 35 | Swift Swim (`swiftswim`) | メガラグラージ (1) | 雨時に素早さ ×2.0 | `_effective_speed()` に天候 S 倍率を追加（`swiftswim` in Rain、`chlorophyll` in Sun、`sandrush` in Sand、`slushrush` in Snow を各 ×2.0） |

#### B. 場・状態・行動選択・被弾時効果に影響（`_apply_on_mega_start` / `_apply_hit` / `_apply_my_status_move` / `_simulate_cell` / `_opp_plausible_actions` に実装）

| # | 特性（ID） | 該当メガ（プール件数） | 予測ロジックへの反映方法 |
|---|---|---|---|
| 36 | Drought (`drought`) | メガリザードンY (1) | `onStart` で `sim_weather = "SunnyDay"`（同ターンから炎 1.5× / 水 0.5× / ソーラービーム 1T / こうごうせい 2/3） |
| 37 | Sand Stream (`sandstream`) | メガバンギラス (1) | `onStart` で `sim_weather = "Sandstorm"`（同ターンから岩 SpD 1.5× / すなのちから 1.3× / ターン末非岩地鋼に 1/16 チップ） |
| 38 | Snow Warning (`snowwarning`) | メガユキノオー, メガユキメノコ (2) | `onStart` で `sim_weather = "Snow"`（同ターンから氷 Def 1.5× / ふぶき必中 / オーロラベール有効） |
| 39 | Electric Surge (`electricsurge`) | メガライチュウX (1) | `onStart` で `sim_terrain = "Electric Terrain"`（同ターンから接地電気技 1.3× / 眠り無効） |
| 40 | Intimidate (`intimidate`) | メガライボルト, メガズルズキン (2) | `onStart` で相手 Atk -1（無効特性・まけんき・あまのじゃく考慮） |
| 41 | Special Order (`specialorder`) | メガシャリタツ (1) | **Champions 独自**: `onStart` で自分 SpA +1（`data/abilities.ts:specialorder`） |
| 42 | Trace (`trace`) | メガフーディン, メガニャオニクス♂/♀ (3) | `onStart` で相手特性をコピー＋コピー先が `onStart` 特性なら即時発火（2.4 節） |
| 43 | Magic Bounce (`magicbounce`) | メガピクシー, メガヤミラミ, メガアブソル (3) | 相手が `magicbounce` のとき、設置技（ステロ/まきびし/どくびし/ねばねばネット）および対象指定変化技（おにび/でんじは/どくどく/キノコのほうし/ちょうはつ/あくび/やどりぎ/アンコール）を反射ペナルティ `-110.0` とする（`tactical_agent.py:1282-1318`）。逆に自分がメガで `magicbounce` を得るターンに相手が変化技（`hazard`/`status`）を選ぶセルでは反射ボーナス `+35.0` を与える |
| 44 | Contrary (`contrary`) | メガムクホーク, メガカラマネロ (2) | `_apply_hit`（`tactical_agent.py:852-854`）の `_SELF_DROP_MOVES` の増減符号を反転（インファイト→Def/SpD +1、ばかぢから→Atk/Def +1）。さらに `tactical_agent.py:1201-1202` の KO タイブレーク減点も `contrary` 時は適用しない |
| 45 | Speed Boost (`speedboost`) | メガバシャーモ (1) | ターン終了時（`tactical_agent.py:1180` 付近）で生存していれば `boosts["spe"] = min(6, boosts["spe"] + 1)`（Turn-2 継続評価に反映） |
| 46 | Prankster (`prankster`) | メガジュペッタ (1) | `_effective_priority`（`tactical_agent.py:175-176`）に実装済み。メガターンから即時有効（2.1 節）。追加: 相手が `"Dark" in o.types` のとき対象指定の `status` 技は無効（`-95.0`） |
| 47 | Shadow Tag (`shadowtag`) | メガゲンガー (1) | 自分が `shadowtag` かつ相手が非ゴースト・非 `shadowtag` なら `_opp_plausible_actions` の相手交代選択肢を抑止 |
| 48 | Piercing Drill (`piercingdrill`) | メガドリュウズ (1) | **Champions 独自**: 接触技がまもるを貫通して **0.25×** ダメージ（`data/mods/champions/scripts.ts:472-479`）。`_simulate_cell` の `opp_blocked` 判定に反映 |
| 49 | Unseen Fist (`unseenfist`) | メガゴルーグ (1) | Champions 仕様では `Piercing Drill` と同じく接触技がまもる貫通 **0.25×**（`data/mods/champions/abilities.ts:126-135`, `scripts.ts:472-479`） |
| 50 | Thermal Exchange (`thermalexchange`) | メガセグレイブ (1) | おにび・やけど無効（`_apply_my_status_move`: `-95.0`）、炎技被弾時かつ生存なら `defender.boosts["atk"] += 1` |
| 51 | Water Compaction (`watercompaction`) | メガヒードラン (1) | 水技被弾時かつ生存なら `defender.boosts["def"] += 2`（Turn-2 継続に反映） |
| 52 | Spicy Spray (`spicyspray`) | メガスコヴィラン (1) | **Champions 独自**: 攻撃技被弾時、攻撃側が非炎・非 `thermalexchange`・状態異常なしなら `attacker.status = "brn"`（Turn-2 継続に反映） |
| 53 | Berserk (`berserk`) | メガジジーロン (1) | 攻撃被弾で HP が `> 0.5` から `<= 0.5`（かつ生存）になったら `defender.boosts["spa"] += 1` |
| 54 | Innards Out (`innardsout`) | メガウツボット (1) | 攻撃で `defender.hp_frac` が `0` になったとき、攻撃側に `start_hp * (defender.hp_max / attacker.hp_max)` の反動ダメージを与える |
| 55 | Regenerator (`regenerator`) | メガドラミドロ (1) | 交代・対面操作技で下がる際に HP `+1/3` 回復を考慮（`_simulate_cell` のピボット時・交代評価時） |
| 56 | Defiant (`defiant`) | メガタイレーツ (1) | 既存 `tactical_agent.py:1062-1063`（いかく反応 +2 Atk）を維持 |
| 57 | Inner Focus (`innerfocus`) | メガエルレイド (1) | 既存 `tactical_agent.py:1060`（いかく無効）を維持 |

#### C. シングル戦の 2-ply 期待値計算で影響が軽微な特性（追加コスト不要・明示的に no-op 扱い）

| # | 特性（ID） | 該当メガ（プール件数） | 扱い |
|---|---|---|---|
| 58 | Shell Armor (`shellarmor`) | メガヤドラン, メガペンドラー (2) | 急所無効（本シミュレータは急所期待値を用いないため no-op で問題なし） |
| 59 | Healer (`healer`) | メガタブンネ (1) | ダブル専用（味方状態異常回復）のためシングルでは無効果 |
| 60 | Stalwart (`stalwart`) | メガエアームド (1) | 主にダブルのこのゆび無効（Champions ではみがわり貫通 `data/mods/champions/abilities.ts:110-117` があるが、2-ply 期待値では no-op で十分） |

> **補足（`Drizzle` あめふらし）**: Reg M-D のメガ 89 種に直接 `Drizzle` を持つポケモンはいないが、トレース経由や汎用化のため `onStart` テーブルには `drizzle` も含めておく。

---

## 4. 相手のメガの扱い（メガ前・メガ後）

### 4.1 状態トラッキング修正（`src/poke_md/showdown/protocol.py`）
- `BattleState.ingest_line` の `detailschange`（363-367 行）と `-mega`（369-374 行）を修正する:
  - `detailschange` で `"-Mega"` を含むフォルムに変化したとき（かつこれまで `not mon.is_mega` だったとき）:
    - `mon.is_mega = True`
    - `side.mega_used = True`
    - **`mon.revealed_ability = None`**（メガ前の `Intimidate` / `Flash Fire` 等をクリア。直後に Showdown がメガ後特性の `|-ability|` を出す場合は 442 行で正しく上書きされる）。
  - `-mega` タグ（369-374 行）で `mon.revealed_item` を設定するときも同様に、まだ `mon.is_mega` が立っていなければ `mon.revealed_ability = None` とする。
  - **注**: ライブ Showdown ログで確認済みだが、Showdown は `|detailschange|` → `|-mega|` → （必要なら）`|-ability|` / `|-weather|` の順に出力する。`detailschange` 時に 1 回だけクリアすれば、その直後の `|-ability|`（例: `Trace` や `Intimidate` や `Fairy Aura`）を誤消去しない。

### 4.2 `OpponentBeliefTracker` の拡張（`src/poke_md/agents/belief.py`）
- `SpeciesBelief`（`belief.py:207-216`）に以下を追加（デフォルト値付きで後方互換）:
  - `mega_prob: float = 0.0`（相手がこのポケモンでメガシンカし得る事後確率）
  - `likely_mega_form: Optional[str] = None`（最も確率の高いメガフォルム ID、例: `"mawilemega"`, `"charizardmegax"`, `"garchompmegaz"`）
  - `likely_mega_item: Optional[str] = None`（対応するメガストーン名）
- `estimate_observed(self, mon: ObservedPokemon, *, opp_mega_used: bool = False) -> SpeciesBelief`（`belief.py:343-400`）の改修:
  1. **メガ後（`mon.is_mega == True` または `dex.get_mega_form(mon.species)` が存在）**:
     - `mega_info = dex.get_mega_form(mon.species)` から確定情報を取得:
       - `types = list(mega_info.types)`
       - `base_stats = dict(mega_info.base_stats)`（**ベース種族値ではなくメガ後の真の種族値！**）
       - `likely_ability`: `mega_info.ability_id == "trace"` かつ `mon.revealed_ability` があれば `mon.revealed_ability`、そうでなければ **`mega_info.ability`**（全 89 メガフォルムで特性が一意に確定）。
       - `likely_item = mon.revealed_item or mega_info.stone_name`
       - `mega_prob = 1.0`, `likely_mega_form = mega_info.mega_id`
     - `candidates` は `base_key = normalize_id(mega_info.base_id)` で `self._by_species` から引き、該当メガストーン持ちセットの重みを高くして技・SP・性格の推定精度を上げる。
  2. **メガ前（`mon.is_mega == False`）**:
     - `opp_mega_used == True` の場合、相手チームは既に別のポケモンでメガ済みなので、メガストーン持ち候補セットの重みを `×0.01` に落とし、`mega_prob = 0.0`, `likely_mega_form = None` とする。
     - `mon.revealed_item` が非メガアイテム（例: こだわりスカーフ、いのちのたま、たべのこし）なら `mega_prob = 0.0`。逆にメガストーンが判明していれば `mega_prob = 1.0`。
     - 未判明かつ `not opp_mega_used` の場合:
       - ベイズ重み付け後の `mega_prob = sum(w for c, w in zip(candidates, weights) if dex.is_mega_stone(c.item)) / total_w`。
       - メガ候補の中で最大重みの `cand` から `dex.resolve_mega_form(mon.species, cand.item)` で `likely_mega_form` と `likely_mega_item` を決定する。
     - `candidates` が空（`meta_sets` 未指定時）でも `dex.get_species(mon.species)` から正確な `types` と `base_stats` を補完する。

### 4.3 相手実数値推定 `_estimate_opp_stats_exact` の改修（`src/poke_md/agents/tactical_agent.py:430-475`）
- **一律倍率 `mega_mult = 1.15` を廃止**。
- 新規オプション引数 `override_mega_form: Optional[str] = None` を追加（メガ前相手に「今ターンメガしてきた場合」の仮想 `_SimActor` を作るため）。
- 種族値の決定:
  - `target_mega = dex.get_mega_form(override_mega_form or opp_obs.species)` が存在すれば `s_bs = target_mega.base_stats`、そうでなければ `dex.get_species(opp_obs.species).base_stats`（または `opp_belief.base_stats`）。
- SP・性格の決定:
  - **`base_key = normalize_id(target_mega.base_id if target_mega else opp_obs.species.split("-Mega")[0])`** で `self._meta_by_species` を検索（従来の `opp_obs.species` 直接検索バグを修正）。
  - `target_mega` がある場合、候補セットの中で `normalize_id(ps.item) == target_mega.stone_id` に一致するセットを最優先選択し、その `sp`・`nature` を **メガ後の `s_bs`** に適用して `calc_lv50_stat` で 6 能力を算出する。
  - メタセットがない場合は `_fallback_lv50_stats(s_bs, 1.0)`（`mega_mult` 引数自体を廃止して `s_bs` 直接計算）を使う。
- 素早さ補正に天候特性（`swiftswim` / `chlorophyll` / `sandrush` / `slushrush`）を反映する。

### 4.4 メガ前相手の「今ターンメガして攻撃」分岐（`_opp_plausible_actions`）
- 相手がまだメガしておらず（`not opp_obs.is_mega`）、相手サイドもメガ未使用（`not opp_side.mega_used`）、かつ `opp_belief.mega_prob >= 0.25` かつ `opp_belief.likely_mega_form` が存在する場合:
  1. `opp_mega_actor` を構築する（`override_mega_form=opp_belief.likely_mega_form`、メガ後タイプ・メガ後特性・メガ後実数値）。
  2. 相手の今ターンメガ確率を `p_mega_now = min(0.85, opp_belief.mega_prob * 0.90)` とする（メガストーン持ちが場にいれば高確率で即メガする実戦挙動を反映）。
  3. 既存のベース形態アクション群の重みを `(1.0 - p_mega_now)` 倍にスケールする。
  4. `opp_mega_actor` 視点で最も打点の高い攻撃技 1 つ（`opp_belief.mega_prob >= 0.65` なら上位 2 つまで、ただし全体アクション数は最大 5 に制限）をタプル `("mega_move", (opp_mega_actor, mv_info, opp_mega_moves), weight)` として追加し、合計重みを `p_mega_now` に正規化する。
- `_simulate_cell` で `opp_kind == "mega_move"` のとき:
  - `opp_act` を `opp_mega_actor` に差し替え、相手のメガ `onStart`（天候・いかく・トレース・とくべつオーダー）を技実行前に適用する。
  - 双方メガの場合はメガ前 S の速い側から `onStart` を適用する（天候の上書き順を Showdown と一致させる）。
  - 行動順・ダメージ計算ともに `opp_mega_actor`（メガ後の S・タイプ・特性・実数値）で行う。
- **効果**:
  - 相手の未メガクチート対面で「メガちからもちじゃれつく」の致死圏を正しく警戒する。
  - 相手の未メガガブリアス（Z 候補）対面で「今ターンメガ Z で S151・ふゆう化」するリスクを `0.72 * exp_v + 0.28 * min_v`（`tactical_agent.py:1445`）が自然に織り込む。
  - 相手が既に別ポケモンでメガ済みなら分岐追加ゼロ（計算コスト増なし）。

---

## 5. メガするタイミングの評価設計（一律 `+18.0` の撤廃）

### 5.1 基本方針
`src/poke_md/agents/tactical_agent.py:1232-1233` の `if is_mega: total_val += 18.0` を **完全削除** する。
その代わり、以下の 2 層で「今メガする（`move K mega`）」と「今メガしない（`move K`）」を探索スコア上で直接比較する。

### 5.2 第 1 層: 2-ply 探索による直接差分（主効果、±15〜±150 pt 規模）
第 2〜4 節の正確なモデルを入れるだけで、Turn 1＋Turn 2 のシミュレーション結果に以下の戦略的価値が自動的に現れる:
- **即メガが得する局面**: 火力増で確定 1 発化（+140 KO swing）、S 上昇で先手奪取（メガガブリアスZ / メガルカリオZ / メガメタグロス / メガボーマンダ等）、耐久増・タイプ変化で確定耐え（メガギャラドスが電気 4 倍→2 倍でりゅうのまい等）、特性発動（ひでり・ちからもち・かたいツメ・おやこあい・マジックミラー・とくべつオーダー）。
- **即メガが損する局面（温存すべき局面）**:
  - **S 低下による後手化**: メガガブリアス（102→92）、メガペンドラー（112→62）、メガヒードラン（77→67）等がメガすると抜かれて倒される場合、非メガ手が自然に高スコアになる。
  - **不利なタイプ変化**: リザードン（炎/飛行・地面無効）がガブリアス対面でメガX（炎/ドラゴン・地面 2 倍）するとじしんで即死、ギャラドス（水/飛行・格闘半減・地面無効）がメガすると格闘弱点化・地面等倍化、ピクシーが電気対面でメガ（飛行追加）すると電気弱点化 → 非メガ手が自然に勝つ。
  - **不利な特性喪失**: ヒードランが炎技対面で `Flash Fire` を失って `Water Compaction` になる局面 → 非メガ手が炎無効を維持できる。

### 5.3 第 2 層: 残試合キャリーオーバー価値と 1 試合 1 回制約（タイブレーク・温存価値、-45〜+8 pt 規模）
Turn 1 で相手を倒し切った場合（`o.hp_frac <= 0` で Turn 2 継続 `t2 == 0` となるケース）や、交代・まもるを挟む場合、2-ply 探索だけでは「メガ形態を試合の残りターンに持ち越す価値」と「1 試合 1 回制約の機会費用」が見えない。そこで各ブランチ評価の末尾（`m` がシミュレーション終了時の自分の状態）に、**状態依存の `_mega_timing_adjustment`** を加算する（`is_mega == True` のときのみ）:

```python
def _mega_timing_adjustment(
    self,
    m_after: _SimActor,
    own_active: OwnPokemonSlot,
    mega_info: MegaFormInfo,
    req: RequestState,
    opp_side: SideState,
    opp_fainted: bool,
    pivoted_out: bool,
) -> float:
```

1. **控えに別の生存メガストーン持ちがいる場合の機会費用（1 試合 1 回制約）**:
   - `other_mega_hp = max((mon.hp_frac for mon in req.party if not mon.active and not mon.fainted and dex.is_mega_stone(mon.item)), default=0.0)`
   - もし `other_mega_hp > 0.0`:
     - このターンに自分が倒れる（`m_after.hp_frac <= 0.0`）なら `-45.0 * other_mega_hp`（死に出し直前の無駄メガを強く防止）。
     - 生存する場合でも `-12.0 * other_mega_hp`（控えメガ枠を消費するコスト。ただし今ターン実利が +12 pt 以上あればメガする）。
2. **生存時の残試合キャリーオーバー価値（`m_after.hp_frac > 0.0` のときのみ）**:
   - 倒れるターン（`m_after.hp_frac <= 0.0`）には **0.0**（無意味なメガへの加点なし）。
   - 生存している場合、残り相手数 `opp_rem = max(0, opp_side.alive_count(state.team_size) - (1 if opp_fainted else 0))` に対して、メガ後の恒常的ステータス強化（特に後投げ受け出しや次対面での耐久・素早さ優位）を小さく評価する:
     - `carryover = m_after.hp_frac * (4.0 + 1.5 * min(2, opp_rem))`（満タンで +4.0〜+7.0 pt 程度。旧 +18.0 の約 1/3〜1/4 であり、Turn 1/2 の実戦的な損益を絶対に覆さない大きさ）。
3. **メガ前特性の温存価値（失うと損するベース特性）**:
   - `base_aid = normalize_id(own_active.ability)`、`mega_aid = mega_info.ability_id`。
   - **かそく温存（ペンドラー等）**: `base_aid == "speedboost" and mega_aid != "speedboost"` かつ `m_after.boosts.get("spe", 0) < 2` かつ `m_after.hp_frac > 0.25` のとき `-16.0`（まもる等で S を上げてからメガする動きを誘導）。
   - **いかく再利用価値（クチート・ギャラドス・ボーマンダ等）**: `base_aid == "intimidate" and mega_aid != "intimidate"` かつ `pivoted_out`（とんぼがえり/クイックターン等で今すぐ引っ込む場合）なら `-8.0`（引っ込むなら非メガのまま温存して次サイクルでもう一度いかくを入れられる）。

> **既存単体テストとの整合性確認**: `tests/test_tactical_agent.py:159-175`（`test_prefers_mega_evolution_when_attacking`: ヒードラン @ ヒードランナイト vs ガブリアス）では、ガブリアスが非地面技を選ぶブランチでヒードランが生存しつつ 4 倍れいとうビームで撃破し、`m_after.hp_frac > 0` の `carryover`（+5.5 pt 付近）が働くため `scores["move 3 mega"] > scores["move 3"]` を自然に満たす。

---

## 6. 選出評価（6→3 Team Preview）の改修

対象: `src/poke_md/agents/tactical_agent.py:499-636`（`_pair_matchup_score` および `score_team_previews`）。

### 6.1 `_pair_matchup_score` のメガ対応
シグネチャを拡張する:
```python
def _pair_matchup_score(
    self,
    own: OwnPokemonSlot,
    opp_species: str,
    *,
    assume_own_mega: bool = False,
) -> float:
```
1. **自分側の評価能力**:
   - `assume_own_mega=True` かつ `mega_info = dex.resolve_mega_form(own.species, own.item)` が存在する場合:
     - 実数値は `infer_mega_lv50_stats(...)` で算出したメガ後 Lv50 実数値を使用。
     - タイプは `mega_info.types`、特性は `mega_info.ability_id`。
     - メガ `onStart` 効果を 1v1 評価に反映:
       - `drought` / `sandstream` / `snowwarning` / `electricsurge` → その天候/フィールド下でダメージ・S を計算。
       - `intimidate` → 相手の攻撃実数値を `2/3` 倍（相手がクリアボディ等でなければ）。
       - `specialorder`（メガシャリタツ）→ 自分の特攻実数値を `1.5` 倍。
     - 技威力・タイプ変換（スキン系・かたいツメ・ちからもち・おやこあい・てきおうりょく・スキルリンク・ノーガード等）は `_estimate_damage_frac` がそのまま自動適用する。
2. **相手側の評価能力**:
   - `opp_belief = self.belief.estimate_from_species(opp_species)` を参照。
   - `opp_belief.mega_prob >= 0.40` かつ `opp_belief.likely_mega_form` が存在する場合、ベース形態スコア `s_base` とメガ形態スコア `s_mega`（メガ後実数値・タイプ・特性＋`onStart` 反映）の両方を計算し、加重平均 `(1.0 - w) * s_base + w * s_mega`（`w = min(0.85, opp_belief.mega_prob)`）を返す。
   - これにより「相手のクチート・ガルーラ・リザードン・ガブリアス Z にメガ後基準で勝てるポケモン」を正しく選出できる。

### 6.2 `score_team_previews` の改修（`tactical_agent.py:554-636`）
1. **メガ枠判定の厳密化（569-576 行の置換）**:
   - 文字列サフィックス判定を廃止し、`mega_infos = [dex.resolve_mega_form(mon.species, mon.item) for mon in req.party]`、`is_mega_slot = [mi is not None for mi in mega_infos]` とする。
2. **2 枚のマッチアップ行列**:
   - `mat_base[i][j] = self._pair_matchup_score(mon, opp_sp, assume_own_mega=False)`（全 6 体）
   - `mat_mega[i][j] = self._pair_matchup_score(mon, opp_sp, assume_own_mega=True)`（`is_mega_slot[i]` が True のスロットのみ計算。通常 1〜2 体なのでコスト増は小さい）。
3. **3 体組合せ（`combo`）評価での適用**:
   - `mega_cnt == 1` のとき: メガ枠スロット `m_idx` には `mat_mega[m_idx]` と **メガ後タイプ `mega_infos[m_idx].types`**（`shared_hole_pen` 計算用、609-615 行）を使用する。
   - `mega_cnt >= 2` のとき: 1 試合にメガできるのは 1 体だけなので、組合せ内で最も `mat_mega - mat_base` 増分が大きい 1 体のみ `mat_mega`、残りは `mat_base` とし、既存の二重メガペナルティ `-2.5 * (mega_cnt - 1)` を維持する。
   - **一律メガボーナス `+0.18`（599 行）の削除**: `mega_pen = -2.5 * max(0, mega_cnt - 1)` のみとする（メガ後の真の実力が `mat_mega` に乗ったため、選出有利なら自然に選ばれ、6 体全員に不利なメガは無理に選出しない）。
4. **先発ボーナス `lead_bonus`（579-593 行）**:
   - メガ枠スロットはメガ後特性（`drought`, `sandstream`, `snowwarning`, `electricsurge`, `intimidate`）も先発適性チェックに含める。またメガ時に `lead_avg` / `lead_worst` は `combo` で採用された行列（メガ枠なら `mat_mega`）を参照する。

---

## 7. 他エージェント・アドバイザーへの波及と修正要否の判断

| コンポーネント | ファイル | 今回修正するか | 根拠・理由 |
|---|---|---|---|
| **共有基盤**（`ChampionsDex`, `OpponentBeliefTracker`, `BattleState`, `type_effectiveness`） | `mechanics/champions_dex.py`（新規）, `agents/belief.py`, `showdown/protocol.py`, `mechanics/type_chart.py` | **必須（実装）** | 全エージェントの共通データ・状態基盤。後方互換シグネチャを維持して改善を安全に共有する。 |
| **`TacticalSearchAgent`** | `src/poke_md/agents/tactical_agent.py` | **必須（主対象）** | `UniversalTeamOptimizer`（`ranked_league.py:353`）、`SPOptimizer`（`sp_tuner.py:524`）、`SelfPlayTrainer`（`trainer.py:219,286`）、`NeuralBattleAgent`（`nn_agent.py:70`）すべての既定 AI。 |
| **`NeuralBattleAgent`** | `src/poke_md/rl/nn_agent.py` | **変更不要（自動反映）** | デフォルト `use_tactical=True, search_rerank=True`（49-51 行）で内部に `self._tactical = TacticalSearchAgent(...)`（70 行）を持ち、推論・再ランク・フォールバックすべてで `self._tactical` を呼び出すため、`TacticalSearchAgent` の修正がそのまま効く。 |
| **`StateEncoder`** | `src/poke_md/rl/encoder.py` | **最小限（任意）** | 特徴量次元 `PREVIEW_OBS_DIM=324`（115 行）・`BATTLE_OBS_DIM=182`（125 行）を変えると既存チェックポイントと非互換になるため次元は変更しない。`OpponentBeliefTracker` / `lookup_move_info` 経由の型・技改善は自動反映される。`_is_mega_stone`（128-132 行）を `champions_dex.is_mega_stone` に差し替える程度に留める。RL 再学習時は新 `TacticalSearchAgent` を教師にすれば自動で新挙動を学習する。 |
| **`ExpectimaxAgent`** | `src/poke_md/agents/expectimax.py` | **変更不要（スコープ外）** | 1-ply の旧世代エージェントで既に `TacticalSearchAgent` に置き換え済み（`tactical_agent.py:3`）。ベンチマークの固定ベースライン兼 `tests/test_expectimax_and_guards.py` の回帰対象として挙動を保持する方が比較に有益。 |
| **`HeuristicAgent`** | `src/poke_md/agents/heuristic_agent.py` | **変更不要（スコープ外）** | Phase-1 の軽量ベースライン。同上の理由で本体ロジックは維持する（共有基盤の改善のみ自動波及）。※ `teambuilder.py:154` / `psro.py:81` のデフォルト工場は本仕様のスコープ外のため触らない。 |
| **`RankedMatchAdvisor`** | `src/poke_md/advisor/ranked_advisor.py` | **Phase 2（任意・後続）** | 現状 `HeuristicAgent`（116 行）＋固定 `_MEGA_BONUS = 14.0`（53 行）＋メガ前能力参照（194, 432 行）＋`build_turn_state` でメガ後も `act_set.species` を入れる問題（307 行）がある。構築探索・リーグ評価には無関係なため必須スコープからは分離し、別タスク（または余裕があれば最終ステップ）として内部スコアラーを `TacticalSearchAgent` ベースに切替／`build_turn_state` のメガ表記対応を行うことを推奨する。 |

---

## 8. 検証計画

既存テスト（`tests/test_tactical_agent.py`, `tests/test_expectimax_and_guards.py`, `tests/test_protocol_and_agents.py`）に合わせ、`unittest.TestCase` 形式で単体テストを追加し、さらにローカル Showdown で A/B ベンチマークを実施する。

### 8.1 単体テスト（新規 `tests/test_mega_evolution.py`）
全テストは高速（合計 < 2 秒、外部ネットワーク不要）とし、Showdown 実ダメージ照合テストのみ `third_party/pokemon-showdown/pokemon-showdown` の存在チェックで `skipUnless` 可能にする。

1. **データ整合性テスト（`TestChampionsDex`）**:
   - `data/champions_dex.json` が全 85 メガストーン・89 `(base, stone) -> mega` 対応を含み、`data/reg_md_full_dex_pool.json` の全 86 メガセットが漏れなく解決できること。
   - Champions 独自メガ（`Garchomp-Mega-Z`, `Heatran-Mega`, `Golisopod-Mega`, `Tatsugiri-Curly-Mega`, `Lucario-Mega-Z`, `Starmie-Mega`, `Clefable-Mega`, `Feraligatr-Mega`）の種族値・タイプ・特性が Showdown と一致すること。
   - `data/reg_md_full_dex_pool.json` のメガセットが持つ 97 技すべてが `lookup_move_info()` で正しく解決され、フォールバック 75 BP Normal に落ちる技が 0 件であること（`Double-Edge`, `Meteor Mash`, `High Jump Kick`, `Light of Ruin`, `Shell Smash` 等を明示アサート）。
2. **Lv50 実数値逆算テスト（`TestMegaStatInference`）**:
   - `data/reg_md_full_dex_pool.json` の全 86 メガセットについて、ベース形態の Lv50 実数値から `infer_mega_lv50_stats()` で算出したメガ後 6 実数値が、`calc_lv50_stats(mega_bs, sp, nature)` と **誤差 0（完全一致）** であること。
   - 合成ステータス（テスト用ダミー値）でも例外を出さず妥当なフォールバック値を返すこと。
3. **ダメージ計算・特性テスト（`TestMegaDamageAndAbilities`）**:
   - **メガクチート（ちからもち）のじゃれつく**: 実数値（Adamant 32 HP / 32 Atk: メガ後 Atk 172）vs ガブリアス（Jolly 2 HP / 0 Def: HP 183, Def 115）等のダメージ予測割合が、Showdown の実ダメージ乱数範囲（0.85〜1.00 倍）内に収まり、旧実装（×1.16 のみ）の約 2 倍の火力を正しく認識すること。
   - **メガリザードンX**: `Charizardite X` メガ時にタイプが `["Fire", "Dragon"]`、特性が `Tough Claws` になり、`Dragon Claw`（接触・一致・かたいツメ ×1.3）と `Earthquake`（非接触・かたいツメ不適用）の差が正確であること、電気技等倍・地面技 2 倍になること。
   - **メガリザードンY（ひでり）**: メガターンに即座に晴れが適用され、`Flamethrower` が ×1.5、相手の水技が ×0.5 になること。
   - **メガガルーラ（おやこあい）**: 単発技が 1.25× かつきあいのタスキ・がんじょう・ばけのかわを貫通して撃破できること。
   - **スキン系（メガサーナイト `Pixilate` / メガボーマンダ `Aerilate` / メガオーダイル `Dragonize`）**: `Hyper Voice` / `Double-Edge` がそれぞれ Fairy / Flying / Dragon タイプかつ 1.2×＋一致 1.5× で計算され、ゴーストタイプにも通ること。
   - **メガフシギバナ（あついしぼう）**: 炎・氷技が 0.5× であること（旧バグの 0.25× 二重適用や 1.0× 未適用にならないこと）。
   - **Champions 独自特性**: メガガブリアスZ（`Levitate` で地面無効・S151）、メガルカリオZ（`Aura Guard` で接触 0.5×・非接触 1.0×）、メガシビルドン（`Eelevate` で地面無効）、メガシャリタツ（`Special Order` で SpA +1）、メガカエンジシ（`Fire Mane` で炎 1.5×）、メガムクホーク（`Contrary` でインファイト後 Def/SpD +1）、メガピクシー（`Magic Bounce` へのステロ・おにび抑止）、メガフーディン（`Trace` コピー）、メガピジョット（`No Guard` 命中 1.0）、メガヘラクロス（`Skill Link` 5 発）、メガミミロップ（`Scrappy` 格闘がゴーストに通る）、メガラグラージ（雨下 `Swift Swim` S 2 倍）。
4. **行動順・タイミング・相手メガテスト（`TestMegaTimingAndOpponent`）**:
   - **同ターン素早さ即時反映**: メガガブリアスZ（メガ前 S169 < 相手 S190 < メガ後 S223）がメガ手を選ぶと同ターン先制撃破できると予測し、非メガ手より圧倒的に高く評価すること。
   - **S 低下時のメガ温存**: ガブリアス（メガ前 S169 > 相手 S162 > メガ後 S158）で非メガなら先制 OHKO でき、メガすると後手で OHKO される盤面で、`move K`（非メガ）が `move K mega` より高スコアになること。
   - **不利タイプ変化の温存**: リザードン @ リザードナイトX がガブリアス（じしん持ち）対面で非メガ温存を選べること、またはペンドラーが `Speed Boost` 温存で初手まもる非メガを選ぶこと。
   - **1 試合 1 回制約（控えメガ温存）**: 瀕死確定のメガ枠＋控えに満タンの別メガ枠がいるとき、無駄メガを避けること。
   - **相手メガ後の状態更新**: `|ability|p2a: Mawile|Intimidate` → `|detailschange|p2a: Mawile|Mawile-Mega, L50, M` → `|-mega|p2a: Mawile|Mawile|Mawilite` 処理後、`opp_obs.revealed_ability` がクリアされ、推定特性が `"Huge Power"`・種族値がメガクチートのものになること。
   - **相手メガ前の警戒**: `opp_side.mega_used == False` で未メガのクチート（`meta_sets` に `Mawilite` あり）と対面時、メガクチートの火力を織り込んだリスク評価になること。逆に `opp_side.mega_used == True` ならメガ分岐を出さないこと。
5. **選出テスト（`TestMegaTeamPreview`）**:
   - 6 体中にメガクチート（ベース種族値 380、メガ後ちからもち実質最強級）と通常枠がいるチームで、従来よりメガクチートの `_pair_matchup_score` が大幅に向上し、メガ軸が正当に選出されること。
   - 2 メガ枠チームでも二重メガ選出を回避すること（既存テスト維持）。
6. **ライブ Showdown 実ダメージ照合テスト（1〜2 件、Showdown 環境時実行）**:
   - `ShowdownBridge` 経由でメガクチートのじゃれつく・メガリザードンX のドラゴンクロー等の実ダメージを取得し、`_estimate_damage_frac` の予測値（期待値 0.925 倍基準）が実測ダメージの `[min_roll, max_roll]`（±3% 誤差許容）に入ることを自動検証。
7. **既存全テスト回帰**: `pytest tests/` が 100% パスすること（特に `tests/test_tactical_agent.py:159-175` の `test_prefers_mega_evolution_when_attacking` を含む）。

### 8.2 手元 Showdown での A/B ベンチマーク
検証用スクリプト（使い捨てコマンドまたは `scripts/` に検証スクリプトを置かずワンライナー/一時実行）で、**修正前（ベースライン）の `TacticalSearchAgent`（git worktree または旧クラススナップショット） vs 修正後の `TacticalSearchAgent`** を同梱 Showdown で直接対戦させる。

- **対戦セット**: `data/reg_md_full_dex_pool.json` の `benchmark_teams`（全 24 構築、うち 23 構築がメガ軸）から、代表的なメガ軸 10〜12 構築（例: メガクチート, メガリザードンX, メガリザードンY, メガガブリアスZ, メガグソクムシャ, メガガルーラ, メガサーナイト, メガミミロップ, メガシャリタツ, メガルカリオZ, メガヒードラン, メガボーマンダ）を抽出。
- **試合数と条件**:
  - (1) **ミラーマッチ A/B**: 同一メガ軸構築同士で `新 Tactical` vs `旧 Tactical`（先後入替 `swap_sides=True`、各構築 20 戦 × 10 構築 = **計 200 戦**）。
  - (2) **非ミラー（メガ軸 vs 非メガ/異メガ）A/B**: `新 Tactical`（メガ軸） vs `旧 Tactical`（別構築）および逆サイド（計 **200 戦**）。
  - (3) **メガ選出率の比較**: 23 メガ構築において、メガ枠が 6→3 で選出される割合（`p1_slot_picks`）の前後比較。
  - (4) **スループット計測**: 同一ワーカー数（例: `num_workers=4` または既定コア数）で 100 戦の `games/s` を修正前後で比較。
- **合格基準**:
  - ミラーマッチ A/B 勝率（新 Tactical 視点）: **>= 56.0%**（200 戦で 95% 信頼下限 > 50% の有意な改善。目標 58〜65%）。
  - 非ミラー A/B 勝率（新 Tactical 視点）: **>= 55.0%**。
  - 重大な勝率劣化（勝率 < 45%）を起こすメガ構築が 0 件であること。
  - エラー試合数（`MatchupStats.errors`）: **0 件**。
  - 速度: 修正前比 **85% 以上**（現状 ~33 戦/秒環境で **>= 28 戦/秒**）。

---

## 9. 速度・パフォーマンス設計（目標: 現状 ~33 戦/秒を維持、下限 >= 28 戦/秒）

`evaluate_matchup`（`src/poke_md/eval/runner.py:103-104`）は **1 試合ごとに** `agent1_factory()` / `agent2_factory()` を呼び出すため、初期化コストと 1 ターン内ホットパスの双方を徹底的に軽く保つ。

1. **Dex のモジュールレベル単一ロード**:
   - `champions_dex.json`（~179 KB）の読み込みと `MOVE_DEX` へのマージは `@functools.lru_cache(maxsize=1)` でプロセス内 1 回のみ実行（~2 ms）。`TacticalSearchAgent.__init__` / `OpponentBeliefTracker.__init__` 内で JSON パースや全技再構築を一切行わない。
2. **SP・性格逆算のプロセス横断キャッシュ**:
   - `infer_mega_lv50_stats(base_id, mega_id, hp_max, atk, dfn, spa, spd, spe)` に `@functools.lru_cache(maxsize=4096)` を付与。構築探索・ベンチマークでは同一セットが何百戦も繰り返されるため、2 回目以降は完全 O(1)（~0.2 µs）。
3. **ホットパスのループ外ホイスト（現状より高速化できる余地）**:
   - 現行 `tactical_agent.py:1036, 1041` は `_simulate_cell` の中で毎回 `_make_own_actor` と `_make_opp_actor` を作り直している（1 ターン 20〜30 回重複実行）。
   - `score_actions`（1420 行付近）で `own_actor_base`, `own_actor_mega`（`req.can_mega_evo` 時のみ）, `opp_actor_base` を 1 回だけ生成して `_simulate_cell` に渡すことで、増加分の演算コストをほぼ相殺できる。
   - `_SimActor` の複製も `_SimActor(**my_act.__dict__)`（`tactical_agent.py:1118`）ではなく明示コンストラクタ呼び出しの軽量メソッド `clone()` にするとさらに高速。
4. **相手メガ分岐の限定**:
   - `_opp_plausible_actions` の `"mega_move"` 分岐は `not opp_obs.is_mega and not opp_side.mega_used and opp_belief.mega_prob >= 0.25` のターンのみ（1 試合あたり平均 1〜2 ターン）追加し、相手アクション総数を最大 5 に抑える。
5. **Team Preview のキャッシュ**:
   - `score_team_previews` で `mat_mega` は `is_mega_slot[i]` が True のスロット（通常 1〜2 体）のみ計算する。
6. **禁止事項**:
   - `_simulate_cell`・`_estimate_damage_frac` 内で `copy.deepcopy` や正規表現コンパイルを行わない。
   - `normalize_id` は `re.sub` を呼ぶため、ホットパスでの重複呼び出しを避け、`MoveInfo` や `_SimActor` に正規化済み ID（`ability_id`, `item_id` 等）を保持するか、`@lru_cache` / ローカル変数再利用を活用する。

---

## 10. 実装タスクチェックリスト（順番付き）

実装担当エージェントは以下の順序で作業し、各ステップ完了ごとに既存テスト・新規テストのパスを確認すること。

- [ ] **Step 1: Champions Dex エクスポートスクリプトの作成と JSON 生成**
  - 新規作成: `scripts/export_champions_dex.mjs`
  - 生成出力: `data/champions_dex.json`
  - 内容: `third_party/pokemon-showdown` の `Dex.forFormat("gen9championsbssregmd")` から全 85 メガストーン / 89 `(base, stone) -> mega` 対応、全 400 種族（種族値・タイプ・特性）、全 525 技（タイプ・分類・威力・命中・優先度・flags・multihit・has_secondary）を出力する。
- [ ] **Step 2: Python 側 Dex ローダ & メガ実数値逆算ヘルパーの実装**
  - 新規作成: `src/poke_md/mechanics/champions_dex.py`
  - 変更: `src/poke_md/mechanics/__init__.py`（必要に応じて再エクスポート）
  - 内容: `MegaFormInfo`, `SpeciesInfo`, `MoveRecord`, `ChampionsDex`, `get_champions_dex()`（`lru_cache`）、および `calc_lv50_stat` を使う `infer_mega_lv50_stats()`（`lru_cache(maxsize=4096)`＋フォールバック）を実装する。
- [ ] **Step 3: 共有基盤のバグ修正とメガ対応（`type_chart.py`, `protocol.py`, `belief.py`）**
  - 変更: `src/poke_md/mechanics/type_chart.py`
    - `_normalize_ability()` を ID 正規化に統一し、スペースなし特性 ID が一致しないバグを修正。
    - `_IMMUNITY_ABILITIES` に `"eelevate": ("Ground",)` を追加。
    - `type_effectiveness()` にオプション引数 `attacker_ability: Optional[str] = None` を追加し、`scrappy` / `mindseye` に対応。
  - 変更: `src/poke_md/showdown/protocol.py`
    - `BattleState.ingest_line` の `detailschange`（363-367 行）と `-mega`（369-374 行）で初回メガ化時に `mon.revealed_ability = None` をクリア。
  - 変更: `src/poke_md/agents/belief.py`
    - `MoveInfo` に `flags`, `multihit`, `has_secondary` を追加し、`lookup_move_info()` を `champions_dex` と統合（未登録 33 メガ技＋全 525 技を補完、`Shell Smash` 等の `tag` 自動付与）。
    - `SpeciesBelief` に `mega_prob`, `likely_mega_form`, `likely_mega_item` を追加。
    - `OpponentBeliefTracker.get_types()`・`estimate_from_species()`・`estimate_observed(..., opp_mega_used=False)` を `champions_dex` ベースに拡張（メガ後の決定的種族値・特性・タイプ、メガ前の `opp_mega_used` 反映と `mega_prob` 計算）。
- [ ] **Step 4: ダメージ計算・特性・素早さの精密化（`tactical_agent.py` 前半）**
  - 変更: `src/poke_md/agents/tactical_agent.py`
  - 内容:
    - `_is_grounded` に `eelevate` を追加。
    - `_effective_speed` ヘルパーを導入し、天候素早さ特性（`swiftswim` / `chlorophyll` / `sandrush` / `slushrush`）を反映。
    - `_estimate_damage_frac` を改修: `Thick Fat` / `Purifying Salt` の二重適用を削除、スキン系 5 特性（`pixilate`, `aerilate`, `refrigerate`, `galvanize`, `dragonize`）、`toughclaws`（contact 限定）、`sheerforce`（has_secondary 限定）、`sharpness`（slicing 1.5×）、`strongjaw`（bite 1.5×）、`megalauncher`（pulse 1.5×）、`ironfist`（punch 1.2×）、`firemane`、`fairyaura`、`sandforce`、`solarpower`、`megasol`、`auraguard`、`bulletproof`、`parentalbond`（1.25×＋マルスケ考慮）、`skilllink`（連続技回数計算の単発威力一本化）、`protean`、`infiltrator`、`noguard`、`scrappy` を反映。
    - `_apply_hit` に `parentalbond` のタスキ/がんじょう/ばけのかわ貫通、`moldbreaker` によるがんじょう/ばけのかわ無視、`contrary` の自己能力変化反転、`watercompaction`・`thermalexchange`・`spicyspray`・`berserk`・`innardsout` を反映。
    - `_apply_my_status_move` に `magicbounce` 反射、`prankster` 対悪無効、`thermalexchange` やけど無効、`megasol` 回復量を反映。
- [ ] **Step 5: 自分・相手のメガ行動予測とタイミング判断（`tactical_agent.py` 後半）**
  - 変更: `src/poke_md/agents/tactical_agent.py`
  - 内容:
    - `_make_own_actor` の一律倍率（×1.16/×1.10/×1.08）を撤去し、`resolve_mega_form` + `infer_mega_lv50_stats` でメガ後実数値・タイプ・特性を構築。
    - `_estimate_opp_stats_exact` の一律倍率（×1.15）と `opp_obs.species` キー不一致バグを修正（`base_key` 検索＋メガ後種族値＋`override_mega_form` 対応）。
    - `_apply_on_mega_start` を実装し、メガターン技実行前（交代後）に天候・フィールド・いかく・トレース・とくべつオーダーをローカル `_SimField` へ適用し、同ターンからメガ後素早さ・優先度で行動順を決定。
    - `_opp_plausible_actions` に `shadowtag` 交代抑止と、条件付き相手 `"mega_move"` 分岐（`not opp_obs.is_mega and not opp_side.mega_used and opp_belief.mega_prob >= 0.25`）を追加。
    - 一律 `if is_mega: total_val += 18.0`（1232-1233 行）を削除し、第 5 節の `_mega_timing_adjustment`（控えメガ機会費用・生存時キャリーオーバー・かそく/いかく温存）を実装。
    - `speedboost` / `solarpower` のターン終了時処理と `regenerator` のピボット回復を反映。
    - `score_actions` で `own_actor_base` / `own_actor_mega` / `opp_actor_base` をループ外にホイストし、`_SimActor.clone()` で高速化。
- [ ] **Step 6: 6→3 選出評価のメガ対応（`tactical_agent.py` Team Preview）**
  - 変更: `src/poke_md/agents/tactical_agent.py`
  - 内容:
    - `_pair_matchup_score(..., assume_own_mega=...)` に自分メガ後実数値・タイプ・特性・`onStart` および相手メガ候補の加重評価を実装。
    - `score_team_previews` で `mat_base` / `mat_mega` の 2 行列を使い分け、メガ後タイプでの防御シナジー計算・先発ボーナス反映・`+0.18` 一律メガボーナス削除を実装。
- [ ] **Step 7: （任意・軽量）`StateEncoder` のメガストーン判定共通化**
  - 変更: `src/poke_md/rl/encoder.py`（128-132 行の `_is_mega_stone` を `champions_dex.is_mega_stone` に委譲。観測次元 324 / 182 は変更しない）。
- [ ] **Step 8: 単体テストの作成と全テスト実行**
  - 新規作成: `tests/test_mega_evolution.py`（8.1 節の全ケース）
  - 実行: `pytest tests/`（既存テスト＋新規テストすべてパスを確認）。
- [ ] **Step 9: ローカル Showdown A/B ベンチマークと速度検証**
  - 修正前 vs 修正後の `TacticalSearchAgent` でミラー 200 戦・非ミラー 200 戦・メガ選出率・`games/s` を計測し、8.2 節の合格基準（ミラー >= 56%、非ミラー >= 55%、エラー 0、>= 28 戦/秒）を確認する。
- [ ] **Step 10: （Phase 2・任意後続タスク）`RankedMatchAdvisor` のメガ対応**
  - 変更（別タスク可）: `src/poke_md/advisor/ranked_advisor.py`（`HeuristicAgent` 依存・`_MEGA_BONUS = 14.0`・`build_turn_state` のメガ後種族名解決を見直し）。
