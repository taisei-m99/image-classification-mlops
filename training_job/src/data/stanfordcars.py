from src.data._builder_common import build_image_classification_datasets
from src.data.registry import register_dataset


@register_dataset("stanfordcars")
def build_datasets(**kwargs):
    """StanfordCars データセットビルダー。共通パイプラインに委譲。"""
    return build_image_classification_datasets(**kwargs)
