#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# clean.sh - プロジェクトのキャッシュ・一時ファイルを削除
# Usage: bash scripts/clean.sh [--dry-run]
# ============================================================

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DRY_RUN=false

if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=true
    echo "[dry-run] 削除対象を表示します（実際には削除しません）"
    echo
fi

removed=0

remove_target() {
    local target="$1"
    if [[ -e "$target" ]]; then
        if $DRY_RUN; then
            echo "  [削除予定] $target"
        else
            rm -rf "$target"
            echo "  [削除] $target"
        fi
        removed=$((removed + 1))
    fi
}

# --- ruff ---
echo "== ruff キャッシュ =="
remove_target "$REPO_ROOT/.ruff_cache"

# --- pytest ---
echo "== pytest キャッシュ =="
remove_target "$REPO_ROOT/.pytest_cache"
remove_target "$REPO_ROOT/.coverage"

# --- カバレッジレポート ---
echo "== カバレッジレポート =="
remove_target "$REPO_ROOT/htmlcov"

# --- パッケージビルド成果物 ---
echo "== パッケージビルド成果物 =="
remove_target "$REPO_ROOT/ai_rxd.egg-info"

# --- Jupyter チェックポイント ---
echo "== Jupyter チェックポイント =="
while IFS= read -r -d '' dir; do
    remove_target "$dir"
done < <(find "$REPO_ROOT" -path "$REPO_ROOT/.venv" -prune -o \
    -type d -name ".ipynb_checkpoints" -print0 2>/dev/null)

# --- __pycache__ (.venv 除外) ---
echo "== __pycache__ =="
while IFS= read -r -d '' dir; do
    remove_target "$dir"
done < <(find "$REPO_ROOT" -path "$REPO_ROOT/.venv" -prune -o \
    -type d -name "__pycache__" -print0 2>/dev/null)

# --- *.pyc (.venv 除外) ---
echo "== *.pyc ファイル =="
while IFS= read -r -d '' f; do
    remove_target "$f"
done < <(find "$REPO_ROOT" -path "$REPO_ROOT/.venv" -prune -o \
    -type f -name "*.pyc" -print0 2>/dev/null)

# --- サマリ ---
echo
if $DRY_RUN; then
    echo "合計 $removed 件が削除対象です。実行するには --dry-run を外してください。"
else
    echo "完了: $removed 件を削除しました。"
fi
