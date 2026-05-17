"""汎用 Registry クラスに基づくデータセット Registry"""

from src.core.registry import Registry

_registry = Registry("Dataset")

register_dataset = _registry.register
get_dataset_builder = _registry.get
list_datasets = _registry.list
