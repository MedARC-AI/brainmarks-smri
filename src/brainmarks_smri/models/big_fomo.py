"""BIG-FOMO (FOMO-MRI/BIG-FOMO-{B,L,H,g}): MAE-pretrained Primus/Eva ViTs over 8^3 patches.

Pretrained with asparagus on FOMO3M (2.8M scans; it includes FOMO300K, ADNI, A4/LEARN and OASIS-3,
so most of our eval cohorts): RAS, native spacing, no skull stripping, z-scored over the whole
volume, random 160^3 crops. Upstream evaluation z-scores, pads with the volume minimum and takes
the centre 160^3 crop at native spacing. We resample to 1 mm (trilinear) for simplicity and
consistency with other models, and centre the crop on the brain-mask centroid. A 160 mm crop keeps
~99% of the brain (93% worst over 420 masks; it clips the frontal and occipital poles of long
heads).

Global: mean of one block's tokens after the final norm (asparagus' linear probe reads the last
block; the paper's attentive probe, blocks 16-19 of L). Dense: the same tokens on the 20^3 grid.

The encoder is asparagus `primus_mae`'s, built from `dynamic_network_architectures` (same Eva and
PatchEmbed). Asparagus flattens tokens in (h w d) order, not DNA's (w h d).
"""

from typing import Any

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dynamic_network_architectures.building_blocks.eva import Eva
from dynamic_network_architectures.building_blocks.patch_encode_decode import PatchEmbed
from einops import rearrange
from huggingface_hub import hf_hub_download
from nibabel.affines import apply_affine
from scipy import ndimage
from timm.layers import RotaryEmbeddingCat

from brainmarks_smri.models.base import (
    EmbeddingOutput,
    ImageInput,
    capture_block_outputs,
    register_model,
    resolve_depth,
)

IMG_SIZE = (160, 160, 160)
SPACING = 1.0
PATCH_SIZE = (8, 8, 8)
GRID_SIZE = (20, 20, 20)
# size: (HF revision, embed dim, depth, heads)
SIZES = {
    "B": ("39055fb40d12e4e5c0f3ed5edbdf50954bd16099", 792, 12, 12),
    "L": ("a9914f0172b3303d835bd8efeac0c3fd15a2b73e", 1056, 24, 16),
    "H": ("85fca0b311ecfb48b6ed79f9ba8c8d74491f807c", 1248, 32, 16),
    "g": ("e8462114fbb00f05223056630f4d6e683d95d521", 1584, 32, 24),
}
# feature depth in blocks per size, picked on open dev: 11/12 (B), 5/6 (L), 3/4 (H, g)
GLOBAL_DEPTHS = {"B": 11, "L": 20, "H": 24, "g": 24}
DENSE_DEPTHS = {"B": 11, "L": 20, "H": 24, "g": 24}


class RotaryEmbeddingCat3D(RotaryEmbeddingCat):
    """timm>=1.0.23 sizes the cached table for 2D grids; rebuild it at its real size."""

    def _init_buffers(self) -> None:
        self.pos_embed = self._get_pos_embed_values(self.feat_shape)


class BigFomo(nn.Module):
    patch_size = PATCH_SIZE

    def __init__(
        self,
        embed_dim: int,
        depth: int,
        num_heads: int,
        name: str = "big_fomo",
        global_depth: int | float | None = None,
        dense_depth: int | float | None = None,
    ):
        super().__init__()
        self.name = name
        self.embed_dim = embed_dim
        self.global_depth = resolve_depth(global_depth, depth)
        self.dense_depth = resolve_depth(dense_depth, depth)
        # names match the checkpoint's `model.*` keys
        self.embed = PatchEmbed(PATCH_SIZE, 1, embed_dim)
        self.encoder_eva = Eva(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            ref_feat_shape=GRID_SIZE,
            num_reg_tokens=0,
            use_rot_pos_emb=True,
            use_abs_pos_emb=True,
            mlp_ratio=4 * 2 / 3,
            init_values=0.1,
            scale_attn_inner=True,
            rope_impl=RotaryEmbeddingCat3D,
        )
        self.requires_grad_(False)
        self.eval()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def transform(self, sample: ImageInput) -> dict[str, Any]:
        image: nib.Nifti1Image = sample["image"]
        image = nib.funcs.squeeze_image(nib.Nifti1Image(image.dataobj, image.affine, image.header))
        data = np.nan_to_num(image.get_fdata(dtype=np.float32))

        # brain centre in world mm
        mask = sample.get("brain_mask")
        if mask is None:
            mask = data > data.mean()
        else:
            mask = np.asarray(mask.dataobj).reshape(data.shape) > 0
        centre = apply_affine(image.affine, ndimage.center_of_mass(mask))

        # as asparagus: z-score over the whole native volume, pad with its minimum
        data = (data - data.mean()) / max(data.std(), 1e-8)
        fill = float(data.min())

        canonical = nib.as_closest_canonical(nib.Nifti1Image(data, image.affine))
        volume = torch.from_numpy(np.ascontiguousarray(canonical.dataobj, dtype=np.float32))
        volume, affine = resize_to_spacing(volume, canonical.affine, SPACING)
        volume, input_affine = crop_or_pad(volume, affine, centre, IMG_SIZE, fill)
        return {"volume": volume, "input_affine": input_affine}

    @torch.inference_mode()
    def forward_embeddings(
        self, samples: list[dict[str, Any]], return_dense: bool = False
    ) -> list[EmbeddingOutput]:
        volumes = torch.stack([sample["volume"] for sample in samples])[:, None].to(self.device)
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            patches = self.embed(volumes)
            tokens = rearrange(patches, "b c w h d -> b (h w d) c")
            depths = (self.global_depth, self.dense_depth)
            with capture_block_outputs(self.encoder_eva.blocks, depths) as block_outputs:
                tokens, _ = self.encoder_eva(tokens)
            features = {depth: self.encoder_eva.norm(x) for depth, x in block_outputs.items()}
            features[len(self.encoder_eva.blocks)] = tokens
        width, height, depth = GRID_SIZE
        pattern = "b (h w d) c -> b w h d c"
        global_grids = rearrange(
            features[self.global_depth].float(), pattern, w=width, h=height, d=depth
        )
        dense_grids = rearrange(
            features[self.dense_depth].float(), pattern, w=width, h=height, d=depth
        )

        outputs = []
        for sample, global_grid, dense_grid in zip(samples, global_grids, dense_grids):
            output = EmbeddingOutput(
                global_embedding=global_grid.mean((0, 1, 2)),
                dense_embedding=None,
                dense_affine=None,
                dense_mask=None,
            )
            if return_dense:
                output["dense_embedding"] = dense_grid
                output["dense_affine"] = sample["input_affine"]
            outputs.append(output)
        return outputs


def load_big_fomo(
    size: str, global_depth: int | float | None = None, dense_depth: int | float | None = None
) -> BigFomo:
    revision, embed_dim, depth, num_heads = SIZES[size]
    path = hf_hub_download(
        f"FOMO-MRI/BIG-FOMO-{size}", f"BIG-FOMO-{size}_FOMO3M.ckpt", revision=revision
    )
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    state = {
        key.removeprefix("model."): value
        for key, value in state.items()
        if key.startswith(("model.embed.", "model.encoder_eva."))
    }
    model = BigFomo(
        embed_dim,
        depth,
        num_heads,
        name=f"big_fomo_{size.lower()}",
        global_depth=global_depth,
        dense_depth=dense_depth,
    )
    model.load_state_dict(state)
    return model


@register_model
def big_fomo_b(
    global_depth: int | float | None = GLOBAL_DEPTHS["B"],
    dense_depth: int | float | None = DENSE_DEPTHS["B"],
) -> BigFomo:
    return load_big_fomo("B", global_depth, dense_depth)


@register_model
def big_fomo_l(
    global_depth: int | float | None = GLOBAL_DEPTHS["L"],
    dense_depth: int | float | None = DENSE_DEPTHS["L"],
) -> BigFomo:
    return load_big_fomo("L", global_depth, dense_depth)


@register_model
def big_fomo_h(
    global_depth: int | float | None = GLOBAL_DEPTHS["H"],
    dense_depth: int | float | None = DENSE_DEPTHS["H"],
) -> BigFomo:
    return load_big_fomo("H", global_depth, dense_depth)


@register_model
def big_fomo_g(
    global_depth: int | float | None = GLOBAL_DEPTHS["g"],
    dense_depth: int | float | None = DENSE_DEPTHS["g"],
) -> BigFomo:
    return load_big_fomo("g", global_depth, dense_depth)


def resize_to_spacing(
    volume: torch.Tensor, affine: np.ndarray, spacing: float
) -> tuple[torch.Tensor, np.ndarray]:
    """Resize along the voxel axes to `spacing` mm voxels (trilinear, align_corners=False).

    Returns the volume and its voxel -> world mm affine.
    """
    scale = np.linalg.norm(affine[:3, :3], axis=0) / spacing
    volume = F.interpolate(
        volume[None, None],
        scale_factor=tuple(scale),
        mode="trilinear",
        align_corners=False,
        recompute_scale_factor=False,
    )[0, 0]
    # output voxel i samples input voxel (i + 0.5) / scale - 0.5
    resized_to_input = np.diag([*(1 / scale), 1.0])
    resized_to_input[:3, 3] = 0.5 / scale - 0.5
    return volume, affine @ resized_to_input


def crop_or_pad(
    volume: torch.Tensor,
    affine: np.ndarray,
    centre: np.ndarray,
    size: tuple[int, int, int],
    fill: float,
) -> tuple[torch.Tensor, np.ndarray]:
    """The `size` box of `volume` centred on the world point `centre`, `fill` outside the volume.

    Returns the box and its voxel -> world mm affine.
    """
    centre_voxel = apply_affine(np.linalg.inv(affine), centre)
    start = np.round(centre_voxel - (np.array(size) - 1) / 2).astype(int)
    box = volume.new_full(size, fill)
    source = []
    target = []
    for axis in range(3):
        low = max(start[axis], 0)
        high = max(min(start[axis] + size[axis], volume.shape[axis]), low)
        source.append(slice(low, high))
        target.append(slice(low - start[axis], high - start[axis]))
    box[tuple(target)] = volume[tuple(source)]
    box_to_volume = np.eye(4)
    box_to_volume[:3, 3] = start
    return box, affine @ box_to_volume
