"""BIG-FOMO (FOMO-MRI/BIG-FOMO-{B,L,H,g}): MAE-pretrained Primus (EVA-02) ViTs over 8^3 patches.

Pretrained on FOMO3M (2.8M minimally preprocessed scans) as random 160^3 crops at native
resolution: RAS, no resampling, registration or skull stripping, z-scored over the whole volume
and padded with `volume.min()` (asparagus).

Preprocessing matches the paper and upstream `CPU_clsreg_val_test_transforms_crop` /
`CPU_seg_test_transforms`: RAS at native resolution (no resampling), whole-volume z-score
(`volume_wise_znorm`), padded with `volume.min()` (`Torch_Pad(pad_value="min")`), and centre
160^3 crop of the image array (`Torch_CenterCrop`). `brain_mask` and `mni_affine` are ignored.

Global (`return_dense=False`): mean over all 20^3 final-normed tokens of the centre 160^3 crop
(matching upstream `asp_linear_probe` and the brainmarks-smri last-layer standard).

Dense (`return_dense=True`): 50%-overlap 160^3 sliding windows over the whole volume, as upstream
`BaseNet.sliding_window_predict`, with the volume padded to multiples of 8 so windows are
patch-aligned. Tokens are flattened in upstream's h-major order (`b c w h d -> b (h w d) c`, i.e.
`b c x y z -> b (y x z) c`, `asparagus.functional.tokens.spatial_to_tokens`), un-permuted back to
`(x, y, z, C)` and averaged over overlaps. Tokens that lie entirely in padding are dropped via
`dense_mask`.

The encoder is asparagus `PrimusMAE.embed` + `encoder_eva` (gardening_tools Eva), built from
`dynamic_network_architectures`, which has the same parameter names; with timm>=1.0.23 its 3D RoPE
needs the nnfoundation_vit workaround.
"""

from typing import Any

import nibabel as nib
import numpy as np
import torch
from dynamic_network_architectures.building_blocks.eva import Eva
from dynamic_network_architectures.building_blocks.patch_encode_decode import PatchEmbed
from einops import rearrange
from huggingface_hub import hf_hub_download
from torch import nn

from brainmarks_smri.models.base import EmbeddingOutput, ImageInput, register_model
from brainmarks_smri.models.nnfoundation_vit import RotaryEmbeddingCat3D

IMG_SIZE = (160, 160, 160)
PATCH_SIZE = (8, 8, 8)
# size: (revision, embed_dim, depth, num_heads)
SIZES = {
    "B": ("39055fb40d12e4e5c0f3ed5edbdf50954bd16099", 792, 12, 12),
    "L": ("a9914f0172b3303d835bd8efeac0c3fd15a2b73e", 1056, 24, 16),
    "H": ("85fca0b311ecfb48b6ed79f9ba8c8d74491f807c", 1248, 32, 16),
    "g": ("e8462114fbb00f05223056630f4d6e683d95d521", 1584, 32, 24),
}


def sliding_window_steps(shape: tuple[int, int, int]) -> list[list[int]]:
    """Patch-aligned 50%-overlap 160^3 window starts, as upstream `get_steps_for_sliding_window`."""
    steps_per_axis = []
    for size, window, patch in zip(shape, IMG_SIZE, PATCH_SIZE):
        assert size >= window and size % patch == 0, (
            f"expected >= {window} and multiple of {patch}, got {shape}"
        )
        stride = window // 2  # 80 voxels = 10 patches
        final = size - window
        steps = list(range(0, final, stride))
        steps.append(final)
        steps_per_axis.append(steps)
    return steps_per_axis


class BigFomo(nn.Module):
    name = "big_fomo"
    patch_size = PATCH_SIZE

    def __init__(
        self,
        embed_dim: int,
        depth: int,
        num_heads: int,
        max_batch_size: int = 4,
        name: str = "big_fomo",
    ):
        super().__init__()
        self.name = name
        self.embed_dim = embed_dim
        self.grid_size = tuple(size // patch for size, patch in zip(IMG_SIZE, PATCH_SIZE))
        self.max_batch_size = max_batch_size
        # names match the checkpoint's `model.embed.` / `model.encoder_eva.`
        self.embed = PatchEmbed(PATCH_SIZE, 1, embed_dim)
        self.encoder_eva = Eva(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            ref_feat_shape=self.grid_size,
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
        # RAS at native resolution: no resampling, registration or skull stripping
        canonical = nib.as_closest_canonical(image)
        data = np.nan_to_num(canonical.get_fdata(dtype=np.float32))
        volume = torch.from_numpy(np.ascontiguousarray(data))

        # as asparagus (`volume_wise_znorm`): z-score over the whole volume
        volume = (volume - volume.mean()) / volume.std(correction=0).clamp_min(1e-8)

        # pad with volume.min() as upstream `Torch_Pad(pad_value="min")`, split evenly with the odd
        # voxel at the end, to at least 160^3 and to multiples of 8 for patch-aligned windows
        shape = np.array(volume.shape)
        window = np.array(IMG_SIZE)
        patch = np.array(PATCH_SIZE)
        padded_shape = np.maximum(window, -(-shape // patch) * patch)
        pad_start = (padded_shape - shape) // 2
        image_end = pad_start + shape
        padded = volume.new_full(tuple(int(s) for s in padded_shape), float(volume.min()))
        padded[
            pad_start[0] : image_end[0], pad_start[1] : image_end[1], pad_start[2] : image_end[2]
        ] = volume

        # centre 160^3 crop of the image array as upstream `Torch_Pad` + `Torch_CenterCrop`
        crop_offset = np.where(shape >= window, pad_start + (shape - window) // 2, 0)

        padded_to_canonical = np.eye(4)
        padded_to_canonical[:3, 3] = -pad_start
        return {
            "volume": padded,
            "input_affine": canonical.affine @ padded_to_canonical,
            "crop_offset": tuple(int(c) for c in crop_offset),
            "image_box": (tuple(int(c) for c in pad_start), tuple(int(c) for c in image_end)),
        }

    def encode(self, volumes: torch.Tensor) -> torch.Tensor:
        """(B, 1, 160, 160, 160) -> (B, 8000, C) final-normed tokens in h-major `(y x z)` order."""
        # upstream `asparagus.functional.tokens.spatial_to_tokens`: `b c w h d -> b (h w d) c`
        tokens = rearrange(self.embed(volumes), "b c x y z -> b (y x z) c")
        tokens, _ = self.encoder_eva(tokens)
        return tokens

    def _center_crop(self, sample: dict[str, Any]) -> torch.Tensor:
        vol = sample["volume"]
        ox, oy, oz = sample.get("crop_offset", (0, 0, 0))
        ix, iy, iz = IMG_SIZE
        return vol[ox : ox + ix, oy : oy + iy, oz : oz + iz]

    @torch.inference_mode()
    def forward_embeddings(
        self, samples: list[dict[str, Any]], return_dense: bool = False
    ) -> list[EmbeddingOutput]:
        if not return_dense:
            outputs = []
            for chunk_start in range(0, len(samples), self.max_batch_size):
                chunk = samples[chunk_start : chunk_start + self.max_batch_size]
                volumes = torch.stack([self._center_crop(s) for s in chunk])[:, None].to(
                    self.device
                )
                with torch.autocast(
                    self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
                ):
                    tokens = self.encode(volumes)
                tokens = tokens.float()
                for sample_tokens in tokens:
                    outputs.append(
                        EmbeddingOutput(
                            global_embedding=sample_tokens.mean(0),
                            dense_embedding=None,
                            dense_affine=None,
                            dense_mask=None,
                        )
                    )
            return outputs

        # Dense: patch-aligned 50%-overlap 160^3 sliding windows over each padded volume
        px, py, pz = PATCH_SIZE
        gx, gy, gz = self.grid_size
        ix, iy, iz = IMG_SIZE
        canvases: list[torch.Tensor] = []
        counts: list[torch.Tensor] = []
        windows: list[tuple[int, int, int, int]] = []
        for sample_idx, sample in enumerate(samples):
            shape = tuple(int(s) for s in sample["volume"].shape)
            grid_shape = (shape[0] // px, shape[1] // py, shape[2] // pz)
            canvases.append(
                torch.zeros((*grid_shape, self.embed_dim), dtype=torch.float32, device=self.device)
            )
            counts.append(torch.zeros(grid_shape, dtype=torch.float32, device=self.device))
            xs_list, ys_list, zs_list = sliding_window_steps(shape)
            for xs in xs_list:
                for ys in ys_list:
                    for zs in zs_list:
                        windows.append((sample_idx, xs, ys, zs))

        for chunk_start in range(0, len(windows), self.max_batch_size):
            chunk = windows[chunk_start : chunk_start + self.max_batch_size]
            batch = torch.stack(
                [
                    samples[si]["volume"][xs : xs + ix, ys : ys + iy, zs : zs + iz]
                    for si, xs, ys, zs in chunk
                ]
            )[:, None].to(self.device)
            with torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
            ):
                tokens = self.encode(batch)
            tokens = tokens.float()  # (B, 8000, C) in `(y x z)` order
            # inverse of `spatial_to_tokens` (upstream `tokens_to_spatial`, channel-last)
            spatial = rearrange(tokens, "b (y x z) c -> b x y z c", x=gx, y=gy, z=gz)
            for (si, xs, ys, zs), patch_grid in zip(chunk, spatial):
                tx, ty, tz = xs // px, ys // py, zs // pz
                canvases[si][tx : tx + gx, ty : ty + gy, tz : tz + gz] += patch_grid
                counts[si][tx : tx + gx, ty : ty + gy, tz : tz + gz] += 1.0

        outputs = []
        for sample, canvas, count in zip(samples, canvases, counts):
            dense = canvas / count[..., None]
            # drop tokens that lie entirely in padding
            dense_mask = torch.zeros(dense.shape[:3], dtype=torch.bool, device=self.device)
            (x0, y0, z0), (x1, y1, z1) = sample["image_box"]
            dense_mask[
                x0 // px : -(-x1 // px), y0 // py : -(-y1 // py), z0 // pz : -(-z1 // pz)
            ] = True
            outputs.append(
                EmbeddingOutput(
                    global_embedding=dense.reshape(-1, self.embed_dim).mean(0),
                    dense_embedding=dense,
                    dense_affine=sample["input_affine"],
                    dense_mask=dense_mask,
                )
            )
        return outputs


def load_big_fomo(size: str, max_batch_size: int = 4) -> BigFomo:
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
        max_batch_size=max_batch_size,
        name=f"big_fomo_{size.lower()}",
    )
    model.load_state_dict(state)
    return model


@register_model
def big_fomo_b(max_batch_size: int = 4) -> BigFomo:
    return load_big_fomo("B", max_batch_size)


@register_model
def big_fomo_l(max_batch_size: int = 4) -> BigFomo:
    return load_big_fomo("L", max_batch_size)


@register_model
def big_fomo_h(max_batch_size: int = 4) -> BigFomo:
    return load_big_fomo("H", max_batch_size)


@register_model
def big_fomo_g(max_batch_size: int = 4) -> BigFomo:
    return load_big_fomo("g", max_batch_size)
