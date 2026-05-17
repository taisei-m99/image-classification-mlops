# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#     "tensorflow>=2.19.0",
#     "numpy",
# ]
# ///
"""エクスポート済み SavedModel が推論システム要件を満たすか検証する

ローカル環境から実行:
    uv run --python 3.13 tools/verify_exported_model.py /path/to/exported_savedmodel

推論環境（TF 2.19.0 + tensorflow-hub 0.16.1）から実行:
    python tools/verify_exported_model.py /path/to/exported_savedmodel

チェック項目:
  - SavedModel フォーマット (saved_model.pb + variables/)
  - 入力形状 (None, 224, 224, 3)
  - 出力形状 (batch, 1280)
  - KerasLayer ロード + 単一テンソル呼び出し（tensorflow-hub 利用可能時）
    tf.saved_model.load フォールバック（tensorflow-hub 未インストール時）
"""

import argparse
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf

try:
    from tensorflow_hub import KerasLayer
    _HAS_TF_HUB = True
except ImportError:
    _HAS_TF_HUB = False

EXPECTED_FEATURE_DIM = 1280
INPUT_SHAPE = (224, 224, 3)


def _load_model(model_dir: str):
    """モデルをロードする。tensorflow-hub があれば KerasLayer、なければ tf.saved_model.load を使用。"""
    if _HAS_TF_HUB:
        return KerasLayer(model_dir), "KerasLayer"
    else:
        loaded = tf.saved_model.load(model_dir)
        return loaded, "tf.saved_model.load"


def check_savedmodel_files(model_dir: str) -> bool:
    """AC1: saved_model.pb と variables/ が存在するか。"""
    pb = os.path.isfile(os.path.join(model_dir, "saved_model.pb"))
    var_dir = os.path.isdir(os.path.join(model_dir, "variables"))
    return pb and var_dir


def verify(model_dir: str) -> tuple[list[str], str]:
    """全検証チェックを実行する。(失敗メッセージのリスト, ロード方式) を返す。"""
    failures = []

    # AC1: SavedModel フォーマット
    if not check_savedmodel_files(model_dir):
        failures.append("AC1 FAIL: saved_model.pb or variables/ not found")
        return failures, "N/A"

    # AC6 + AC5: モデルロード（TF バージョン互換性を暗黙的にテスト）
    try:
        model, load_method = _load_model(model_dir)
    except Exception as e:
        failures.append(f"AC6 FAIL: model load failed: {e}")
        return failures, "N/A"

    # AC2: 入力形状 - ダミー [0, 1] 入力を生成
    dummy_input = tf.random.uniform([1, *INPUT_SHAPE], minval=0.0, maxval=1.0)
    try:
        output = model(dummy_input)
    except Exception as e:
        failures.append(f"AC2 FAIL: model call with shape {dummy_input.shape} failed: {e}")
        return failures, load_method

    # AC3: 出力形状 (batch, 1280)
    if output.shape != (1, EXPECTED_FEATURE_DIM):
        failures.append(
            f"AC3 FAIL: expected output shape (1, {EXPECTED_FEATURE_DIM}), "
            f"got {tuple(output.shape)}"
        )

    # AC6: 推論システムが期待する numpy 抽出が動作するか
    try:
        vector = output.numpy()[0]
        if vector.shape != (EXPECTED_FEATURE_DIM,):
            failures.append(
                f"AC6 FAIL: .numpy()[0] shape expected ({EXPECTED_FEATURE_DIM},), "
                f"got {vector.shape}"
            )
    except Exception as e:
        failures.append(f"AC6 FAIL: .numpy()[0] extraction failed: {e}")

    # サニティチェック: ベクトル値が有限であること
    if np.any(np.isnan(vector)) or np.any(np.isinf(vector)):
        failures.append("SANITY FAIL: output contains NaN or Inf values")

    # 可変バッチサイズ
    batch_input = tf.random.uniform([3, *INPUT_SHAPE], minval=0.0, maxval=1.0)
    try:
        batch_output = model(batch_input)
        if batch_output.shape != (3, EXPECTED_FEATURE_DIM):
            failures.append(
                f"AC2 FAIL: batch input shape (3, 224, 224, 3) produced "
                f"output {tuple(batch_output.shape)}, expected (3, {EXPECTED_FEATURE_DIM})"
            )
    except Exception as e:
        failures.append(f"AC2 FAIL: variable batch call failed: {e}")

    return failures, load_method


def main():
    parser = argparse.ArgumentParser(
        description="Verify exported SavedModel meets inference system requirements."
    )
    parser.add_argument("model_dir", help="Path to exported_savedmodel directory")
    args = parser.parse_args()

    if not os.path.isdir(args.model_dir):
        print(f"ERROR: directory not found: {args.model_dir}")
        sys.exit(1)

    print(f"Verifying: {args.model_dir}")
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Loader: {'KerasLayer (tensorflow-hub)' if _HAS_TF_HUB else 'tf.saved_model.load (tensorflow-hub not available)'}")
    print()

    failures, load_method = verify(args.model_dir)

    if failures:
        print("=== VERIFICATION FAILED ===")
        for f in failures:
            print(f"  {f}")
        sys.exit(1)
    else:
        print("=== ALL CHECKS PASSED ===")
        print(f"  AC1: SavedModel format OK")
        print(f"  AC2: Input (None, 224, 224, 3) OK")
        print(f"  AC3: Output (batch, {EXPECTED_FEATURE_DIM}) OK")
        print(f"  AC5: TF {tf.__version__} compat OK")
        print(f"  AC6: {load_method} load + call OK")
        sys.exit(0)


if __name__ == "__main__":
    main()
