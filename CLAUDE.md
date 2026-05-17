# CLAUDE.md

## プロジェクト概要

AWS SageMaker 上で画像分類モデル（TensorFlow/Keras）をファインチューニングする ML パイプライン。

## 開発環境ルール

- パッケージ管理は `uv` を使用（`pip` 禁止）
- `run_sagemaker_train.py` はローカルから実行しない（SageMaker ジョブは手動起動）
- テスト実行: `uv run pytest tests/ -v`
- カバレッジ: `uv run pytest tests/ --cov --cov-report=term-missing`

## 二層構造

- `<repo-root>/`: ローカル開発用（`pyproject.toml`、`.env`、`tests/`、`tools/dataprep/` 等）
- `<repo-root>/training_job/`: SageMaker `source_dir` としてコンテナに転送される範囲。**`.env` はコンテナに転送されない**

## Weights and Biases

### WandB 管理対象

Config
- ハイパーパラメータ
- メタデータ（例：`architecture: efficientnetv2_b0`, `dataset` 等）

Metrics
- Epoch 毎の結果
    - train/loss
    - train/accuracy
    - train/top5_accuracy
    - val/loss
    - val/accuracy
    - val/top5_accuracy
- Summary
    - best_val_accuracy
    - final_val_accuracy
    - confusion_matrix

Artifacts
- モデルファイル

## ディレクトリ構成

```
<repo-root>/
├── training_job/                   # SageMaker source_dir (コンテナ転送境界)
│   ├── configs/                    # YAML 学習設定ファイル
│   │   ├── default.yaml            # 共通テンプレート設定
│   │   └── stanfordcars.yaml
│   ├── src/                        # コアロジック
│   │   ├── config.py               # Pydantic v2 設定スキーマ (YAML + CLI 引数バリデーション)
│   │   ├── core/
│   │   │   └── registry.py         # 汎用 Registry 基盤 (重複検知付き)
│   │   ├── data/                   # データセットローダー (@register_dataset)
│   │   │   ├── _builder_common.py  # tf.data パイプライン共通ビルダー
│   │   │   ├── _validator.py       # データセット整合性チェック
│   │   │   ├── registry.py         # データセット Registry
│   │   │   └── stanfordcars.py
│   │   ├── engine/                 # 学習・評価・エクスポートエンジン
│   │   │   ├── environment.py      # SageMaker 環境変数解決・GPU/分散設定
│   │   │   ├── evaluator.py        # モデル評価 (accuracy, confusion matrix)
│   │   │   ├── exporter.py         # 特徴抽出 SavedModel エクスポート (TF Hub 互換)
│   │   │   └── trainer.py          # 学習ループ (コールバック・チェックポイント管理)
│   │   └── models/                 # モデル定義 (@register_model)
│   │       ├── efficientnet.py     # EfficientNet 転移学習ヘッド構築
│   │       └── registry.py         # モデル Registry
│   ├── tools/
│   │   └── train.py                # 学習エントリーポイント (SageMaker から呼ばれる)
│   ├── run_sagemaker_train.py      # SageMaker Training Job 起動スクリプト
│   └── requirements.txt            # コンテナ用依存ライブラリ
├── tools/                          # ローカル実行ユーティリティ
│   ├── crop_images.py              # 画像クロップ CLI
│   ├── upload_to_s3.py             # S3 アップロード CLI
│   ├── verify_exported_model.py    # エクスポート済み SavedModel の検証スクリプト
│   └── dataprep/                   # データ準備パッケージ
│       ├── config.py               # クロップ・アップロード共通設定
│       ├── crop.py                 # 画像クロップ処理
│       ├── image_io.py             # 画像読み書きヘルパー
│       └── s3.py                   # S3 操作ヘルパー
├── tests/                          # テストスイート (uv run pytest tests/ -v)
│   ├── conftest.py                 # 共通フィクスチャ (パス設定・ダミー画像生成)
│   ├── unit/                       # ユニットテスト
│   └── integration/                # 統合テスト
├── notebooks/                      # EDA ノートブック
├── docs/                           # ドキュメント
├── scripts/
│   └── clean.sh                    # キャッシュ・一時ファイル削除
├── data/                           # ローカルデータ (Git管理外)
├── pyproject.toml
├── uv.lock
├── Makefile
├── .env.example
├── .env
└── .gitignore
```
