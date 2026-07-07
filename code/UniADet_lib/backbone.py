import os
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from . import clip_model_load
from .clip_components import LayerNorm, Transformer
from .clip_transform import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    kind: str
    model_name: str
    default_image_size: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    patch_size: int | None = None


_BACKBONE_SPECS: Dict[str, BackboneSpec] = {
    "ViT-B/32": BackboneSpec("ViT-B/32", "clip", "ViT-B/32", 518, OPENAI_DATASET_MEAN, OPENAI_DATASET_STD, 32),
    "ViT-B/16": BackboneSpec("ViT-B/16", "clip", "ViT-B/16", 518, OPENAI_DATASET_MEAN, OPENAI_DATASET_STD, 16),
    "ViT-L/14": BackboneSpec("ViT-L/14", "clip", "ViT-L/14", 518, OPENAI_DATASET_MEAN, OPENAI_DATASET_STD, 14),
    "ViT-L/14@336px": BackboneSpec("ViT-L/14@336px", "clip", "ViT-L/14@336px", 518, OPENAI_DATASET_MEAN, OPENAI_DATASET_STD, 14),
}


def available_models() -> List[str]:
    return list(_BACKBONE_SPECS.keys())


def resolve_backbone_spec(name: str) -> BackboneSpec:
    if name not in _BACKBONE_SPECS:
        raise RuntimeError(f"Unsupported backbone {name}; available models = {available_models()}")
    return _BACKBONE_SPECS[name]


def get_backbone_data_config(name: str, image_size: int | None = None) -> Dict[str, Union[str, int, Tuple[float, ...]]]:
    spec = resolve_backbone_spec(name)
    return {
        "name": spec.name,
        "kind": spec.kind,
        "model_name": spec.model_name,
        "image_size": image_size or spec.default_image_size,
        "mean": spec.mean,
        "std": spec.std,
        "patch_size": spec.patch_size,
    }


class CLIPVisionBackbone(nn.Module):
    def __init__(self, input_resolution: int, patch_size: int, width: int, layers: int):
        super().__init__()
        self.input_resolution = input_resolution
        self.patch_size = patch_size
        self.embed_dim = width
        self.total_layers = layers
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size, bias=False)
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        num_patches = (input_resolution // patch_size) ** 2
        self.positional_embedding = nn.Parameter(scale * torch.randn(num_patches + 1, width))
        self.ln_pre = LayerNorm(width)
        self.transformer = Transformer(width, layers, width // 64)
        self.ln_post = LayerNorm(width)

    @property
    def dtype(self) -> torch.dtype:
        return self.conv1.weight.dtype

    def _interpolate_positional_embedding(self, token_count: int) -> torch.Tensor:
        base_side = int((self.positional_embedding.shape[0] - 1) ** 0.5)
        new_side = int((token_count - 1) ** 0.5)
        if base_side == new_side:
            return self.positional_embedding.unsqueeze(0)
        class_pos = self.positional_embedding[:1, :].unsqueeze(0)
        patch_pos = self.positional_embedding[1:, :].reshape(1, base_side, base_side, -1).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(new_side, new_side), mode="bilinear", align_corners=False)
        patch_pos = patch_pos.reshape(1, self.embed_dim, new_side * new_side).permute(0, 2, 1)
        return torch.cat([class_pos, patch_pos], dim=1)

    def encode_image(self, image: torch.Tensor, feature_list: List[int]):
        x = self.conv1(image.type(self.dtype))
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        class_token = self.class_embedding.unsqueeze(0).expand(x.shape[0], -1).unsqueeze(1).to(x.dtype)
        x = torch.cat([class_token, x], dim=1)
        x = x + self._interpolate_positional_embedding(x.shape[1]).to(x.dtype)
        x = self.ln_pre(x).permute(1, 0, 2)
        _, out_tokens = self.transformer.forward_dispatch(x, feature_list)

        cls_tokens, patch_tokens = [], []
        for tokens in out_tokens:
            tokens = self.ln_post(tokens.permute(1, 0, 2))
            cls_tokens.append(tokens[:, 0, :])
            patch_tokens.append(tokens[:, 1:, :])
        return {"cls_tokens": cls_tokens, "patch_tokens": patch_tokens, "patch_start_idx": 1}


def _load_clip_state_dict(name: str, download_root: Union[str, None] = None) -> dict:
    if name in clip_model_load._MODELS:
        model_path = clip_model_load._download(clip_model_load._MODELS[name], download_root or os.path.expanduser("~/.cache/clip"))
    elif os.path.isfile(name):
        model_path = name
    else:
        raise RuntimeError(f"Model {name} not found; available models = {available_models()}")

    with open(model_path, "rb") as opened_file:
        try:
            jit_model = torch.jit.load(opened_file, map_location="cpu").eval()
            state_dict = jit_model.state_dict()
        except RuntimeError:
            opened_file.seek(0)
            state_dict = torch.load(opened_file, map_location="cpu")

    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    if next(iter(state_dict.items()))[0].startswith("module"):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    return state_dict


def _freeze_model(model: nn.Module):
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def load_clip_backbone(name: str, device: Union[str, torch.device] = "cpu", download_root: Union[str, None] = None):
    state_dict = _load_clip_state_dict(name, download_root=download_root)
    if "visual.proj" not in state_dict:
        raise RuntimeError("Only CLIP ViT backbones are supported by this clean UniADet baseline.")

    vision_width = state_dict["visual.conv1.weight"].shape[0]
    vision_layers = len([key for key in state_dict if key.startswith("visual.") and key.endswith(".attn.in_proj_weight")])
    vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
    grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
    image_resolution = vision_patch_size * grid_size

    model = CLIPVisionBackbone(image_resolution, vision_patch_size, vision_width, vision_layers)
    vision_state_dict = {key[len("visual."):]: value for key, value in state_dict.items() if key.startswith("visual.")}
    vision_state_dict.pop("proj", None)
    incompatible = model.load_state_dict(vision_state_dict, strict=False)
    if incompatible.unexpected_keys:
        warnings.warn(f"Unexpected CLIP vision keys ignored: {incompatible.unexpected_keys}")
    if incompatible.missing_keys:
        warnings.warn(f"Missing CLIP vision keys during load: {incompatible.missing_keys}")
    model.to(device)
    return _freeze_model(model)


def load_backbone(name: str, device: Union[str, torch.device] = "cpu", image_size: int | None = None):
    spec = resolve_backbone_spec(name)
    if spec.kind != "clip":
        raise RuntimeError(f"Clean baseline only supports CLIP backbones, got {name}")
    return load_clip_backbone(spec.model_name, device=device)
