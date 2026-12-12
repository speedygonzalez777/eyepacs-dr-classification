"""Inference-only routing to an independent DR0/DR1 Lens Detail specialist."""
import math

import torch
from torch import nn

from src.classification.detail_dr01 import LensDetailDR01, LensDetailFinetune, load_detail_dr01
from src.classification.lens_net import LENSNet
from src.classification.result_paths import resolve_result_path


MODEL_NAME = "lens_dual_tiny_dr01_hierarchy"
MODEL_NAME_1024 = "lens_dual_tiny_dr01_hierarchy_1024"
HIERARCHY_PRESETS = {MODEL_NAME: 768, MODEL_NAME_1024: 1024}


class LensDR01Hierarchy(nn.Module):
    def __init__(self, global_branch, detail_branch, threshold):
        super().__init__()
        if not math.isfinite(threshold) or not 0 <= threshold <= math.nextafter(1., math.inf):
            raise ValueError("Invalid local DR0/DR1 threshold.")
        self.global_branch = global_branch
        self.detail_branch = detail_branch
        self.threshold = threshold
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.inference_mode()
    def forward(self, global_image, detail_image=None, support=None):
        labels = self.global_branch(global_image).argmax(dim=1)
        routed = (labels < 2).nonzero(as_tuple=True)[0]
        if not routed.numel():
            return labels
        if detail_image is None:
            raise ValueError("Detail images are required when LensNet-Tiny predicts DR0 or DR1.")
        mask = None if support is None else support.index_select(0, routed)
        score = self.detail_branch(detail_image.index_select(0, routed), mask)
        if score.size(1) == 5:
            score = score[:, 1].double() - score[:, 0].double()
        else:
            score = score[:, 0].double()
        return labels.index_copy(0, routed, (score.sigmoid() >= self.threshold).long())


def load_lens_dr01_hierarchy(path, device="cpu", *, specialist_checkpoint=None, threshold=None):
    """Load both frozen branches and the specialist threshold from a single bundle."""
    bundle = torch.load(resolve_result_path(path), weights_only=True, map_location="cpu")
    if bundle.get("model_name") not in HIERARCHY_PRESETS or bundle.get("version") != 1:
        raise ValueError("Unknown Lens DR0/DR1 hierarchy bundle.")
    global_model = LENSNet("lens_tiny", **bundle["global_architecture"])
    if bundle["original_detail"]:
        detail = LensDetailDR01()
        detail.classifier = nn.Linear(256, 5)
    else:
        detail = LensDetailFinetune(bundle["local_dropout"])
    detail.encoder.to(memory_format=torch.channels_last)
    model = LensDR01Hierarchy(global_model, detail, bundle["threshold"])
    model.load_state_dict(bundle["state_dict"], strict=True)
    model.detail_image_size = bundle.get("detail_image_size", HIERARCHY_PRESETS[bundle["model_name"]])
    if specialist_checkpoint is not None:
        detail, specialist = load_detail_dr01(specialist_checkpoint)
        if bundle.get("split_sha256") and specialist.get("split_sha256") != bundle["split_sha256"]:
            raise ValueError("The replacement specialist was trained with a different dataset split.")
        model = LensDR01Hierarchy(model.global_branch, detail, .5 if threshold is None else threshold)
        model.detail_image_size = specialist.get("image_size", 768)
    elif threshold is not None:
        raise ValueError("Provide a replacement specialist checkpoint to override its threshold.")
    return model.to(device).eval()
