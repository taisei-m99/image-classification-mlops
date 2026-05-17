"""汎用 Registry クラスに基づくモデル Registry"""

from src.core.registry import Registry

_registry = Registry("Model")

register_model = _registry.register
get_model_builder = _registry.get
list_models = _registry.list
