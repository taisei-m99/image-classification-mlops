import argparse
import logging
import os
from datetime import datetime

import boto3
import sagemaker
import yaml
from dotenv import find_dotenv, load_dotenv
from sagemaker.inputs import TrainingInput
from sagemaker.tensorflow import TensorFlow

from src.config import TrainingConfig

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--wandb-tags", nargs="*", help="Space-separated list of tags for WandB")
    return parser.parse_args()


def validate_env_vars() -> dict[str, str]:
    """必須環境変数をバリデーションして返す"""
    required_vars = [
        "WANDB_API_KEY",
        "WANDB_ENTITY",
        "SAGEMAKER_ROLE_ARN",
        "S3_BUCKET_NAME",
        "S3_DATASET_PREFIX",
    ]
    env = {}
    missing = []
    for var in required_vars:
        value = os.environ.get(var)
        if not value:
            missing.append(var)
        else:
            env[var] = value

    if missing:
        raise OSError(f"Required environment variables are not set: {', '.join(missing)}. Please check your .env file.")
    return env


def load_yaml(config_path: str) -> dict:
    """YAML 設定ファイルを読み込む"""
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    load_dotenv(find_dotenv())
    args = parse_args()

    # 環境変数バリデーション
    env = validate_env_vars()

    # Pydantic で設定を読み込みバリデーション
    raw_config = load_yaml(args.config)
    config = TrainingConfig.from_yaml(raw_config)

    # WandB 設定
    wandb_project = f"{config.wandb.project_task}-{config.dataset}"
    wandb_group = config.wandb.group
    wandb_tags_list = args.wandb_tags if args.wandb_tags else []
    wandb_tags = ",".join(wandb_tags_list)

    # SageMaker セッション
    boto_session = boto3.Session(region_name="ap-northeast-1")
    sagemaker_session = sagemaker.Session(boto_session=boto_session)

    # S3 データパス
    s3_bucket = env["S3_BUCKET_NAME"]
    s3_dataset_prefix = env["S3_DATASET_PREFIX"]
    base_s3_uri = f"s3://{s3_bucket}/{s3_dataset_prefix}"

    # source_dir: training_job/ ディレクトリ（コンテナ転送境界、親の .env を除外）
    source_dir = os.path.dirname(os.path.abspath(__file__))
    entry_point = "tools/train.py"

    # 一意なジョブ名
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    safe_group_name = wandb_group.replace("_", "-")
    job_name = f"{config.model.replace('_', '-')}-{safe_group_name}-{timestamp}"

    # S3 出力パス
    base_uri = f"s3://{s3_bucket}/exp/{wandb_project}/"

    # Pydantic 経由のハイパーパラメータ（Single Source of Truth）
    hyperparameters = config.to_sagemaker_hyperparameters()

    estimator = TensorFlow(
        entry_point=entry_point,
        source_dir=source_dir,
        role=env["SAGEMAKER_ROLE_ARN"],
        instance_type="ml.g4dn.xlarge",
        instance_count=1,
        framework_version="2.12",
        py_version="py310",
        sagemaker_session=sagemaker_session,
        base_job_name=config.dataset,
        hyperparameters=hyperparameters,
        output_path=base_uri,
        code_location=base_uri,
        environment={
            "WANDB_API_KEY": env["WANDB_API_KEY"],
            "WANDB_ENTITY": env["WANDB_ENTITY"],
            "WANDB_PROJECT": wandb_project,
            "WANDB_GROUP": wandb_group,
            "WANDB_NAME": job_name,
            "WANDB_JOB_TYPE": "training",
            "WANDB_NOTES": f"Job: {job_name}",
            "WANDB_TAGS": wandb_tags,
            "WANDB_SAGEMAKER_DISABLE": "true",
        },
    )

    inputs = {ch: TrainingInput(s3_data=f"{base_s3_uri}/{ch}/", input_mode="FastFile") for ch in config.data_channels}

    logger.info("Starting training job: %s", job_name)
    logger.info("WandB tracking - Project: %s, Group: %s, Tags: %s", wandb_project, wandb_group, wandb_tags)

    estimator.fit(inputs=inputs, job_name=job_name)
    logger.info("Training job submitted.")


if __name__ == "__main__":
    main()
