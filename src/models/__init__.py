from .pct import PCTCls
from .point_transformer import PointTransformerCls
from .pointnet import PointNet

__all__ = ["PointNet", "PointTransformerCls", "PCTCls", "build_model"]


def build_model(model_type: str, num_classes: int):
    """Factory to instantiate a supported point-cloud classifier."""
    if model_type == "pointnet":
        return PointNet(num_classes=num_classes)
    if model_type == "point_transformer":
        return PointTransformerCls(num_classes=num_classes)
    if model_type == "pct":
        return PCTCls(num_classes=num_classes)
    raise ValueError(f"Unknown model_type: {model_type!r}. Choose from 'pointnet', 'point_transformer', 'pct'.")
