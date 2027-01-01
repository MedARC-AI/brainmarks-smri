"""nnFoundationCNN (MIC-DKFZ/nnFoundationCNN): an MAE-pretrained ResEnc-L CNN encoder.

Pretrained on 2.1M CT, MRI and PET volumes with nnssl (`noresample` plan, median spacing 1 mm,
crop to the nonzero bounding box, z-score over it without a mask, 192^3 patch size). We match
`nnfoundation_vit`: sample a 192^3 grid at 1 mm along the image's RAS axes (zeros outside the
nonzero box), snapped to image voxels so 1 mm scans are not interpolated, centred on the brain
mask centroid (else `data > data.mean()`). Deviations: nnU-Net reads arrays with SimpleITK as
stored and resamples with cubic splines; we orient the grid to RAS and use trilinear interpolation.

Global: the means of all 6 stage outputs, concatenated (1120 dims), as for OpenMind SimCLR and
AMAES (same encoder). Upstream classification (`MIC-DKFZ/image_classification`) reads the last
stage alone (`global_depth=6`, 320 dims). Dense: stage `dense_depth` (default 4: 256 ch, stride 8,
a 24^3 grid on 192^3 input).
"""

from typing import Any

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder
from huggingface_hub import hf_hub_download
from nibabel.affines import apply_affine
from scipy import ndimage

from brainmarks_smri.models.base import EmbeddingOutput, ImageInput, register_model, resolve_depth

REPO_ID = "MIC-DKFZ/nnFoundationCNN"
REVISION = "59034bb60e53e615df9a388c1551611f40ecc551"
CHECKPOINT = "checkpoint_final.pth"
IMG_SIZE = (192, 192, 192)
SPACING = 1.0
STAGE_CHANNELS = (32, 64, 128, 256, 320, 320)
STAGE_STRIDES = (1, 2, 4, 8, 16, 32)
# global: None, concat of all stage means; dense: stage 4 (stride 8), matching AMAES / OpenMind.
GLOBAL_DEPTH = None
DENSE_DEPTH = 4


def resenc_l_encoder(n_blocks_per_stage: tuple[int, ...] = (1, 3, 4, 6, 6, 6)) -> ResidualEncoder:
    """The ResEnc-L encoder of nnssl / nnFoundationCNN, returning all 6 stage outputs."""
    n_stages = len(STAGE_CHANNELS)
    return ResidualEncoder(
        input_channels=1,
        n_stages=n_stages,
        features_per_stage=list(STAGE_CHANNELS),
        conv_op=nn.Conv3d,
        kernel_sizes=[[3, 3, 3]] * n_stages,
        strides=[[1, 1, 1]] + [[2, 2, 2]] * (n_stages - 1),
        n_blocks_per_stage=list(n_blocks_per_stage),
        conv_bias=True,
        norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        return_skips=True,
    )


class NNFoundationCNN(nn.Module):
    name = "nnfoundation_cnn"

    def __init__(
        self,
        encoder: ResidualEncoder,
        img_size: tuple[int, int, int] = IMG_SIZE,
        max_batch_size: int = 8,
        global_depth: int | float | None = GLOBAL_DEPTH,
        dense_depth: int | float | None = DENSE_DEPTH,
    ):
        super().__init__()
        self.encoder = encoder
        self.img_size = img_size
        self.max_batch_size = max_batch_size
        # None: concatenate all stages
        self.global_depth = None
        self.embed_dim = sum(STAGE_CHANNELS)
        if global_depth is not None:
            self.global_depth = resolve_depth(global_depth, len(STAGE_CHANNELS))
            self.embed_dim = STAGE_CHANNELS[self.global_depth - 1]
        self.dense_depth = resolve_depth(dense_depth, len(STAGE_CHANNELS))
        self.patch_size = (STAGE_STRIDES[self.dense_depth - 1],) * 3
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

        # as nnssl: crop to the nonzero bounding box, z-score over it
        nonzero = data != 0
        nonzero_box = []
        for axis in range(3):
            other_axes = tuple(other for other in range(3) if other != axis)
            present = np.flatnonzero(nonzero.any(other_axes))
            nonzero_box.append(slice(present[0], present[-1] + 1))
        nonzero_box = tuple(nonzero_box)
        box = data[nonzero_box]
        box = (box - box.mean()) / max(box.std(), 1e-8)

        # RAS axes of the image (keeps any obliquity) at SPACING mm, centred on the brain
        directions = np.zeros((3, 3))
        for image_axis, (ras_axis, flip) in enumerate(nib.io_orientation(image.affine)):
            column = image.affine[:3, image_axis]
            directions[:, int(ras_axis)] = flip * column / np.linalg.norm(column)
        input_affine = np.eye(4)
        input_affine[:3, :3] = directions * SPACING
        input_affine[:3, 3] = centre - input_affine[:3, :3] @ ((np.array(self.img_size) - 1) / 2)
        # snap the grid to image voxels, so that 1 mm images are not interpolated
        start_voxel = np.round(apply_affine(np.linalg.inv(image.affine), input_affine[:3, 3]))
        input_affine[:3, 3] = apply_affine(image.affine, start_voxel)

        # model input voxel -> image voxel, then -> box voxel
        sampling_affine = np.linalg.inv(image.affine) @ input_affine
        sampling_affine[:3, 3] -= [axis_box.start for axis_box in nonzero_box]
        volume = ndimage.affine_transform(
            box,
            sampling_affine[:3, :3],
            sampling_affine[:3, 3],
            output_shape=self.img_size,
            order=1,
        )
        return {"volume": torch.from_numpy(volume.astype(np.float32)), "input_affine": input_affine}

    @torch.inference_mode()
    def forward_embeddings(
        self, samples: list[dict[str, Any]], return_dense: bool = False
    ) -> list[EmbeddingOutput]:
        outputs = []
        for chunk_start in range(0, len(samples), self.max_batch_size):
            chunk = samples[chunk_start : chunk_start + self.max_batch_size]
            volumes = torch.stack([sample["volume"] for sample in chunk])[:, None].to(self.device)
            with torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
            ):
                stages = self.encoder(volumes)  # (B, C, X, Y, Z) per stage
            if self.global_depth is None:
                global_stages = stages
            else:
                global_stages = [stages[self.global_depth - 1]]
            global_embeddings = torch.cat(
                [stage.float().mean((2, 3, 4)) for stage in global_stages], dim=1
            )

            for index, sample in enumerate(chunk):
                output = EmbeddingOutput(
                    global_embedding=global_embeddings[index],
                    dense_embedding=None,
                    dense_affine=None,
                    dense_mask=None,
                )
                if return_dense:
                    dense = stages[self.dense_depth - 1][index].float()
                    output["dense_embedding"] = dense.permute(1, 2, 3, 0)
                    output["dense_affine"] = sample["input_affine"]
                outputs.append(output)
        return outputs


@register_model
def nnfoundation_cnn(
    checkpoint: str = CHECKPOINT,
    revision: str = REVISION,
    max_batch_size: int = 8,
    global_depth: int | float | None = GLOBAL_DEPTH,
    dense_depth: int | float | None = DENSE_DEPTH,
) -> NNFoundationCNN:
    """Load the ResEnc-L encoder from the nnssl checkpoint on the HF hub (public)."""
    path = hf_hub_download(REPO_ID, checkpoint, revision=revision)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["network_weights"]
    state = {
        key.removeprefix("encoder."): value
        for key, value in state.items()
        if key.startswith("encoder.")
    }
    encoder = resenc_l_encoder()
    encoder.load_state_dict(state)
    return NNFoundationCNN(
        encoder,
        max_batch_size=max_batch_size,
        global_depth=global_depth,
        dense_depth=dense_depth,
    )
