"""Model factories and ImageNet weight identifiers."""
from torch import nn
from torchvision.models import (
    ConvNeXt_Base_Weights,
    ConvNeXt_Large_Weights,
    ConvNeXt_Tiny_Weights,
    EfficientNet_B3_Weights,
    Swin_V2_T_Weights,
)

from src.classification.transfer_learning_model import (
    create_convnext_base_binary_model,
    create_convnext_large_binary_model,
    create_convnext_tiny_binary_model,
    create_efficientnet_b3_binary_model,
    create_swin_v2_tiny_binary_model,
)


TIMM_MODELS = {
    "efficientnetv2_b3": "tf_efficientnetv2_b3.in1k",
    "convnextv2_pico": "convnextv2_pico.fcmae_ft_in1k",
    "convnextv2_atto": "convnextv2_atto.fcmae_ft_in1k",
    "mobilevit_s": "mobilevit_s.cvnets_in1k",
    "mobilenetv3_large": "mobilenetv3_large_100.ra_in1k",
}

TORCHVISION_BINARY_MODELS = {
    "convnext_large": create_convnext_large_binary_model,
    "convnext_tiny": create_convnext_tiny_binary_model,
    "convnext_base": create_convnext_base_binary_model,
    "efficientnet_b3": create_efficientnet_b3_binary_model,
    "swin_v2_tiny": create_swin_v2_tiny_binary_model,
}


IMAGENET_WEIGHTS = {
    **TIMM_MODELS,
    "convnext_base": str(ConvNeXt_Base_Weights.DEFAULT),
    "convnext_large": str(ConvNeXt_Large_Weights.DEFAULT),
    "convnext_tiny": str(ConvNeXt_Tiny_Weights.DEFAULT),
    "efficientnet_b3": str(EfficientNet_B3_Weights.DEFAULT),
    "swin_v2_tiny": str(Swin_V2_T_Weights.DEFAULT),
}


def create_model(model_name: str, pretrained: bool = True, *, num_classes: int = 1,
                 dropout: float | None = 0.3) -> nn.Module:
    if model_name in TIMM_MODELS:
        import timm
        return timm.create_model(TIMM_MODELS[model_name], pretrained=pretrained,
                                 num_classes=num_classes, drop_rate=dropout or 0.0)
    if num_classes != 1:
        raise ValueError(f"{model_name} uses a separate five-grade factory")
    if model_name not in TORCHVISION_BINARY_MODELS:
        available_models = ", ".join(TORCHVISION_BINARY_MODELS.keys())
        raise ValueError(
            f"Unknown MODEL_NAME: {model_name}. "
            f"Available models: {available_models}"
        )

    return TORCHVISION_BINARY_MODELS[model_name](pretrained=pretrained)
