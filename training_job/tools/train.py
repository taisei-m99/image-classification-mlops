import argparse
import logging
import os

import wandb

# モジュールインポートによる Registry 登録
from src.config import TrainingConfig
from src.data.registry import get_dataset_builder
from src.engine import trainer
from src.engine.environment import set_global_seed, setup_gpus
from src.engine.evaluator import evaluate_and_report
from src.models.registry import get_model_builder

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser()

    # モデル・データセット選択
    parser.add_argument("--dataset", type=str, default="stanfordcars")
    parser.add_argument("--model", type=str, default="efficientnetv2_b0")

    # SageMaker がこの引数を渡すため、パースエラー回避のために受け取る
    parser.add_argument("--model_dir", type=str, default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))

    # ハイパーパラメータ（アンダースコア命名に統一）
    parser.add_argument("--img_size", type=int, nargs=2, default=[224, 224])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--warmup_epochs", type=int, default=1)
    parser.add_argument("--base_lr", type=float, default=3e-4)
    parser.add_argument("--finetune_lr", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--mixup_alpha", type=float, default=0.2)
    parser.add_argument("--mixup_prob", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early_stopping_patience", type=int, default=5)
    parser.add_argument("--reduce_lr_patience", type=int, default=3)

    return parser.parse_args()


def init_wandb(config: TrainingConfig) -> None:
    """WandB を初期化する。失敗時はオフラインモードにフォールバック"""
    wandb_tags_str = os.environ.get("WANDB_TAGS", "")
    wandb_tags = [tag.strip() for tag in wandb_tags_str.split(",") if tag.strip()]

    run_config = config.to_wandb_config()

    settings = wandb.Settings(sagemaker_disable=True)

    try:
        wandb.init(
            entity=os.environ.get("WANDB_ENTITY"),
            project=os.environ.get("WANDB_PROJECT"),
            group=os.environ.get("WANDB_GROUP"),
            name=os.environ.get("WANDB_NAME"),
            job_type=os.environ.get("WANDB_JOB_TYPE"),
            notes=os.environ.get("WANDB_NOTES"),
            tags=wandb_tags,
            config=run_config,
            settings=settings,
        )
    except Exception:
        logger.warning("WandB initialization failed. Falling back to offline mode.", exc_info=True)
        wandb.init(mode="offline", config=run_config, settings=settings)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    args = parse_args()

    # Pydantic でハイパーパラメータをバリデーション
    config = TrainingConfig.from_args(args)
    hp = config.hyperparameters

    init_wandb(config)

    try:
        set_global_seed(hp.seed)
        setup_gpus()

        model_dir = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
        # SageMaker は data_channels の各チャネルに SM_CHANNEL_<NAME> を設定する
        # 対応: train（必須）、val（省略可）、test（val にフォールバック）
        train_dir = os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train")
        val_dir = os.environ.get("SM_CHANNEL_VAL")
        test_dir = os.environ.get("SM_CHANNEL_TEST", "/opt/ml/input/data/test")

        # val チャネル未指定時は test を val として使用 (2チャネル後方互換)
        if val_dir is None:
            val_dir = test_dir
            test_dir = None

        # 学習前のデータバリデーション
        from pathlib import Path

        from src.data._validator import validate_data

        channels = {"train": Path(train_dir)}
        if val_dir is not None:
            channels["val"] = Path(val_dir)
        if test_dir is not None:
            channels["test"] = Path(test_dir)

        validation_result = validate_data(channels=channels, batch_size=hp.batch_size)
        for issue in validation_result.issues:
            log_fn = logger.error if issue.severity.value == "CRITICAL" else logger.warning
            log_fn("[%s] %s", issue.severity.value, issue.message)

        if validation_result.has_critical:
            raise RuntimeError("Data validation failed with CRITICAL issues.")

        logger.info(validation_result.summary())

        # Registry からデータセットとモデルを構築
        dataset_builder = get_dataset_builder(config.dataset)
        model_builder = get_model_builder(config.model)

        logger.info("Building dataset: %s", config.dataset)
        train_ds, val_ds, test_ds, class_names, num_classes = dataset_builder(
            train_dir=train_dir,
            val_dir=val_dir,
            img_size=tuple(hp.img_size),
            batch_size=hp.batch_size,
            seed=hp.seed,
            mixup_alpha=hp.mixup_alpha,
            mixup_prob=hp.mixup_prob,
            test_dir=test_dir,
        )
        logger.info("Num classes: %d", num_classes)

        logger.info("Building model: %s", config.model)
        input_shape = (hp.img_size[0], hp.img_size[1], 3)
        model, base = model_builder(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout_rate=hp.dropout,
        )

        logger.info("Starting training...")
        final_model_path = trainer.train_with_finetuning(
            model=model,
            base=base,
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=hp.epochs,
            warmup_epochs=hp.warmup_epochs,
            base_lr=hp.base_lr,
            finetune_lr=hp.finetune_lr,
            model_dir=model_dir,
            freeze_batch_norm=True,
            weight_decay=hp.weight_decay,
            early_stopping_patience=hp.early_stopping_patience,
            reduce_lr_patience=hp.reduce_lr_patience,
        )

        logger.info("Evaluating model...")
        eval_ds = test_ds if test_ds is not None else val_ds
        metrics = evaluate_and_report(model, eval_ds, class_names)
        logger.info("Evaluation metrics: %s", metrics)
        logger.info("Final model saved to: %s", final_model_path)

    except Exception:
        logger.exception("Training failed")
        raise
    finally:
        wandb.finish()

    # 推論システム用の特徴抽出 SavedModel をエクスポート
    # エクスポート失敗時に学習成果物を失わないよう、学習フローから分離
    try:
        from src.engine.exporter import export_feature_extractor

        export_dir = os.path.join(model_dir, "exported_savedmodel")
        export_feature_extractor(
            model_path=final_model_path,
            export_dir=export_dir,
        )
        logger.info("Exported SavedModel to: %s", export_dir)
    except Exception:
        logger.exception("Export failed, but training artifacts are preserved")


if __name__ == "__main__":
    main()
