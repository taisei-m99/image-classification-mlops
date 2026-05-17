# mlops

AWS SageMaker + WandB を使った画像分類モデルのファインチューニングパイプライン  
データ準備（crop・S3 アップロード）から SageMaker 学習ジョブ起動・実験管理までをカバーする

<br>

## 各作業に対する実施手順

### 1. 環境セットアップ

パッケージのインストール
```bash
make setup
```

環境変数の設定
```bash
cp .env.example .env
# .env ファイルを編集して設定
```

必要な環境変数:
- `SAGEMAKER_ROLE_ARN`
- `S3_BUCKET_NAME`
- `S3_DATASET_PREFIX`
- `WANDB_API_KEY`
- `WANDB_ENTITY`

### 2. データ準備

前提として実施しておく必要があること
- 事前にモデル訓練に利用する画像データを収集する
- データを train / val / test に分割し、`data/<データセット名>/original/` 配下に配置する

任意：訓練に前処理を適用したデータを利用したい場合に実施可能
  -> `data/<データセット名>/preprocessed/` に前処理データが格納される
```bash
make crop DATASET=<データセット名>
```

S3 にデータをアップロード
```bash
make upload-dry DATASET=<データセット名> # アップロード対象のファイルの確認のみ
make upload DATASET=<データセット名> # original, processed を S3 にアップロード（既に存在していればスキップ）
```

### 3. EDA（探索的データ分析）

任意：収集したデータの分布確認や、訓練前後でデータセットに対して分析を行う場合に実施可能
```bash
make eda  # JupyterLab が起動するので、notebooks/ 配下のノートブックを開く
```

### 4. モデル訓練・評価

モデル訓練用の設定ファイルの作成・編集
  -> `training_job/configs/default.yaml` から `<データセット名>.yaml` を作成し、内容を編集する

モデル訓練（SageMaker ジョブ実行）
```bash
make train CONFIG=configs/<データセット名>.yaml

# wandb にタグ付与したい場合はスクリプトを直接実行する（この場合 baseline と v1 というタグが付く）
cd training_job && uv run python run_sagemaker_train.py \
--config configs/stanfordcars.yaml --wandb-tags baseline v1
```

<br>

## 実行コマンド

主要な操作は `make` コマンドで実行する:

```bash
make setup                          # uv sync --native-tls
make lint                           # ruff リンター実行
make format                         # ruff フォーマッター実行
make test                           # テスト実行
make coverage                       # カバレッジ付きテスト
make clean                          # キャッシュ削除
make train                          # SageMaker 学習ジョブ起動 (CONFIG=configs/xxx.yaml)
make crop                           # 画像の center crop (DATASET=stanfordcars SIZE=1800)
make upload                         # データセットを S3 にアップロード (DATASET=stanfordcars)
make upload-dry                     # アップロードの dry-run 確認
make eda                            # JupyterLab 起動（EDA 用）
```
