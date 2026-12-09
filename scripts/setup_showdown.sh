#!/usr/bin/env bash
# Pokemon Showdown をローカル (または Colab) にセットアップする冪等スクリプト。
#
# Usage:
#   bash scripts/setup_showdown.sh [TARGET_DIR]
#
#   TARGET_DIR  既定: third_party/pokemon-showdown
#
# 環境変数:
#   SHOWDOWN_REPO      clone 元 (既定: https://github.com/smogon/pokemon-showdown.git)
#   SHOWDOWN_UPDATE=1  既存チェックアウトを origin の最新に更新する
#   NODE_MIN_MAJOR     必要な Node.js メジャーバージョン (既定: 20)
#   AUTO_INSTALL_NODE=0  Node が古い場合でも自動インストールしない
set -euo pipefail

TARGET_DIR="${1:-third_party/pokemon-showdown}"
SHOWDOWN_REPO="${SHOWDOWN_REPO:-https://github.com/smogon/pokemon-showdown.git}"
NODE_MIN_MAJOR="${NODE_MIN_MAJOR:-20}"
AUTO_INSTALL_NODE="${AUTO_INSTALL_NODE:-1}"

log() { printf '\033[1;34m[setup_showdown]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[setup_showdown] WARN:\033[0m %s\n' "$*" >&2; }
die() { printf '\033[1;31m[setup_showdown] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

node_major() {
  if command -v node >/dev/null 2>&1; then
    node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0
  else
    echo 0
  fi
}

is_root() { [ "$(id -u)" -eq 0 ]; }

install_node() {
  # 1) nvm が使えればそれを優先
  local nvm_dir="${NVM_DIR:-$HOME/.nvm}"
  if [ -s "$nvm_dir/nvm.sh" ]; then
    log "nvm で Node.js ${NODE_MIN_MAJOR} をインストールします"
    # shellcheck disable=SC1091
    . "$nvm_dir/nvm.sh"
    nvm install "$NODE_MIN_MAJOR"
    nvm use "$NODE_MIN_MAJOR"
    return 0
  fi

  # 2) Debian/Ubuntu (Google Colab) なら NodeSource
  if command -v apt-get >/dev/null 2>&1; then
    local sudo_cmd=""
    if ! is_root; then
      if command -v sudo >/dev/null 2>&1; then sudo_cmd="sudo"; else return 1; fi
    fi
    log "NodeSource から Node.js ${NODE_MIN_MAJOR}.x をインストールします (Colab / Debian 系)"
    curl -fsSL "https://deb.nodesource.com/setup_${NODE_MIN_MAJOR}.x" | $sudo_cmd bash -
    $sudo_cmd apt-get install -y nodejs
    hash -r
    return 0
  fi

  return 1
}

# ---------------------------------------------------------------------------
# 1. Node.js >= NODE_MIN_MAJOR
# ---------------------------------------------------------------------------
current_major="$(node_major)"
if [ "$current_major" -lt "$NODE_MIN_MAJOR" ]; then
  if [ "$current_major" -eq 0 ]; then
    warn "Node.js が見つかりません"
  else
    warn "Node.js $(node --version) は古すぎます (>= ${NODE_MIN_MAJOR} が必要)"
  fi
  if [ "$AUTO_INSTALL_NODE" = "1" ] && install_node; then
    current_major="$(node_major)"
  fi
  if [ "$current_major" -lt "$NODE_MIN_MAJOR" ]; then
    die "Node.js >= ${NODE_MIN_MAJOR} を用意してください。
  - nvm:        curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash && nvm install ${NODE_MIN_MAJOR}
  - Colab/Ubuntu: curl -fsSL https://deb.nodesource.com/setup_${NODE_MIN_MAJOR}.x | sudo bash - && sudo apt-get install -y nodejs
  - macOS:      brew install node@${NODE_MIN_MAJOR}"
  fi
fi
log "Node.js $(node --version) / npm $(npm --version)"

command -v git >/dev/null 2>&1 || die "git が必要です"

# ---------------------------------------------------------------------------
# 2. Clone (depth 1) / optional update
# ---------------------------------------------------------------------------
if [ -d "$TARGET_DIR/.git" ]; then
  log "既存の Showdown チェックアウトを使用: $TARGET_DIR"
  if [ "${SHOWDOWN_UPDATE:-0}" = "1" ]; then
    log "origin の最新に更新します (SHOWDOWN_UPDATE=1)"
    git -C "$TARGET_DIR" fetch --depth 1 origin
    git -C "$TARGET_DIR" reset --hard FETCH_HEAD
  fi
elif [ -e "$TARGET_DIR" ] && [ -n "$(ls -A "$TARGET_DIR" 2>/dev/null)" ]; then
  die "$TARGET_DIR は存在しますが git リポジトリではありません。削除してから再実行してください。"
else
  log "clone: $SHOWDOWN_REPO -> $TARGET_DIR"
  mkdir -p "$(dirname "$TARGET_DIR")"
  git clone --depth 1 "$SHOWDOWN_REPO" "$TARGET_DIR"
fi
log "Showdown commit: $(git -C "$TARGET_DIR" rev-parse --short HEAD)"

# ---------------------------------------------------------------------------
# 3. npm install
# ---------------------------------------------------------------------------
cd "$TARGET_DIR"

LOCK_HASH_FILE="node_modules/.poke_md_lock_hash"
lock_hash=""
if [ -f package-lock.json ]; then
  lock_hash="$( (sha256sum package-lock.json 2>/dev/null || shasum -a 256 package-lock.json) | cut -d' ' -f1)"
fi

if [ -d node_modules ] && [ -n "$lock_hash" ] && [ -f "$LOCK_HASH_FILE" ] \
   && [ "$(cat "$LOCK_HASH_FILE")" = "$lock_hash" ]; then
  log "node_modules は最新です (npm install をスキップ)"
else
  if [ -f package-lock.json ]; then
    log "npm ci --omit=dev"
    if ! npm ci --omit=dev --no-audit --no-fund; then
      warn "npm ci に失敗したため npm install にフォールバックします"
      npm install --omit=dev --no-audit --no-fund
    fi
  else
    log "npm install --omit=dev"
    npm install --omit=dev --no-audit --no-fund
  fi
  [ -n "$lock_hash" ] && echo "$lock_hash" > "$LOCK_HASH_FILE"
fi

# ---------------------------------------------------------------------------
# 4. Build (dist/)
# ---------------------------------------------------------------------------
log "Showdown をビルドします (dist/)"
if node -e 'process.exit(require("./package.json").scripts && require("./package.json").scripts.build ? 0 : 1)'; then
  npm run build
else
  node build
fi
[ -d dist ] || die "ビルド後に dist/ が見つかりません"

# 疎通確認: pokemon-showdown CLI が起動できること
if [ -x ./pokemon-showdown ]; then
  ./pokemon-showdown --help >/dev/null 2>&1 || warn "./pokemon-showdown --help の実行に失敗しました"
fi

# ---------------------------------------------------------------------------
# 5. Champions / Reg M-D format IDs
# ---------------------------------------------------------------------------
FORMATS_TS="config/formats.ts"
[ -f "$FORMATS_TS" ] || die "$FORMATS_TS が見つかりません"

log "config/formats.ts 内の Champions / Reg M-D フォーマット:"
FORMATS_TS="$FORMATS_TS" node -e '
const fs = require("fs");
const text = fs.readFileSync(process.env.FORMATS_TS, "utf8");
const toID = s => s.toLowerCase().replace(/[^a-z0-9]+/g, "");
const re = /name:\s*["\x27`]([^"\x27`]+)["\x27`]/g;
const seen = new Set();
let m, count = 0;
while ((m = re.exec(text))) {
  const name = m[1];
  const id = toID(name);
  if (seen.has(id)) continue;
  seen.add(id);
  const isChampions = id.includes("champions");
  const isMD = id.includes("regmd") || id.includes("regulationmd");
  if (!isChampions && !isMD) continue;
  const doubles = /vgc|doubles/.test(id);
  const tag = isMD && !doubles && /bss|singles/.test(id) ? "  <== Reg M-D Singles" : "";
  console.log(`  ${id.padEnd(44)} ${name}${tag}`);
  count++;
}
if (!count) console.log("  (該当なし: formats.ts に Champions / Reg M-D が見つかりません。poke_md は gen9championsbssregmd にフォールバックします)");
'

log "完了: $(pwd)"
