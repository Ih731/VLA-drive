from .nuscenes_dataset import CustomNuScenesDataset

try:
    from .nuscenes_dataset_v2 import CustomNuScenesDatasetV2
except Exception:
    # Optional DD3D/detectron2 dependency is unavailable.
    CustomNuScenesDatasetV2 = None

from .builder import custom_build_dataset
__all__ = [
    'CustomNuScenesDataset',
]

if CustomNuScenesDatasetV2 is not None:
    __all__.append('CustomNuScenesDatasetV2')
