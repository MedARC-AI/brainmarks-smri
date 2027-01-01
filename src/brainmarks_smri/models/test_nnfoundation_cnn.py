import nibabel as nib
import numpy as np
import pytest
import torch
from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
from huggingface_hub import hf_hub_download
from nibabel.affines import apply_affine
from scipy import ndimage

from brainmarks_smri.models import create_model, list_models
from brainmarks_smri.models.nnfoundation_cnn import (
    CHECKPOINT,
    IMG_SIZE,
    REPO_ID,
    REVISION,
    SPACING,
    STAGE_CHANNELS,
    NNFoundationCNN,
    nnfoundation_cnn,
    resenc_l_encoder,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="full size is slow on CPU")


@pytest.fixture(scope="module")
def model() -> NNFoundationCNN:
    torch.manual_seed(0)
    # one block per stage keeps the CPU forward cheap
    return NNFoundationCNN(resenc_l_encoder(n_blocks_per_stage=(1,) * 6))


@pytest.fixture(scope="module")
def small_model() -> NNFoundationCNN:
    torch.manual_seed(0)
    return NNFoundationCNN(resenc_l_encoder(n_blocks_per_stage=(1,) * 6), img_size=(64, 64, 64))


def make_head(
    zooms: tuple[float, float, float] = (1.2, 1.0, 1.5),
    blob_world: tuple[float, float, float] | None = None,
) -> nib.Nifti1Image:
    """An ellipsoid 'head' stored LPI, centred on world 0.

    Noisy by default. With `blob_world`, noise-free with a dark 5 mm ball at that point.
    """
    zooms = np.array(zooms)
    shape = tuple(np.round(np.array([180.0, 220.0, 165.0]) / zooms).astype(int))
    affine = np.diag([-zooms[0], -zooms[1], -zooms[2], 1.0])
    affine[:3, 3] = zooms * (np.array(shape) - 1) / 2
    world = apply_affine(affine, np.indices(shape).reshape(3, -1).T).reshape(*shape, 3)
    inside = ((world / [70.0, 90.0, 70.0]) ** 2).sum(-1) < 1
    data = np.where(inside, 100.0, 0.0)
    if blob_world is None:
        data += np.random.default_rng(0).normal(0, 5, shape)
    else:
        near_blob = np.linalg.norm(world - np.array(blob_world), axis=-1) < 5
        data[near_blob] = 0.0
    return nib.Nifti1Image(data.astype(np.float32), affine)


def test_registered():
    assert "nnfoundation_cnn" in list_models()


@pytest.mark.parametrize("zooms", [(1.0, 1.0, 1.0), (1.2, 1.0, 1.5)])
def test_dense_affine_locates_blob(model: NNFoundationCNN, zooms):
    blob = (20.0, -30.0, 15.0)
    image = make_head(zooms, blob_world=blob)
    sample = model.transform({"image": image})
    input_affine = sample["input_affine"]
    volume = sample["volume"].float().numpy()
    assert volume.shape == IMG_SIZE
    assert sample["volume"].dtype == torch.float32

    # noise-free, so the nonzero box is the head's and the z-score threshold follows from it
    data = image.get_fdata()
    box = data[ndimage.find_objects((data != 0).astype(int))[0]]
    threshold = (50 - box.mean()) / box.std()
    dark, num_labels = ndimage.label(volume < threshold)
    # the blob (~520 voxels) is the only small dark component
    sizes = ndimage.sum_labels(np.ones_like(dark), dark, range(1, num_labels + 1))
    small = np.flatnonzero(sizes < 2000) + 1
    assert len(small) == 1
    found = apply_affine(input_affine, np.argwhere(dark == small[0]).mean(0))
    assert np.linalg.norm(found - blob) < 1.0, found
    # 1 mm, RAS
    np.testing.assert_allclose(input_affine[:3, :3], np.eye(3), atol=1e-6)


def test_one_mm_is_not_interpolated(model: NNFoundationCNN):
    image = make_head((1.0, 1.0, 1.0))
    sample = model.transform({"image": image})
    data = image.get_fdata(dtype=np.float32)
    zscored = (data - data.mean()) / data.std()

    input_voxels = np.indices(IMG_SIZE).reshape(3, -1).T[::997]
    image_voxels = apply_affine(np.linalg.inv(image.affine) @ sample["input_affine"], input_voxels)
    np.testing.assert_allclose(image_voxels, np.round(image_voxels), atol=1e-6)
    image_voxels = np.round(image_voxels).astype(int)
    inside = ((image_voxels >= 0) & (image_voxels < data.shape)).all(1)
    assert inside.mean() > 0.5
    expected = zscored[tuple(image_voxels[inside].T)]
    actual = sample["volume"].float().numpy()[tuple(input_voxels[inside].T)]
    np.testing.assert_allclose(actual, expected, atol=2e-3, rtol=2e-3)
    assert (sample["volume"][tuple(input_voxels[~inside].T)] == 0).all()


def test_centred_on_brain_mask(model: NNFoundationCNN):
    image = make_head()
    world = apply_affine(image.affine, np.indices(image.shape).reshape(3, -1).T)
    brain_centre = np.array([10.0, 20.0, -15.0])
    brain = np.linalg.norm(world - brain_centre, axis=-1).reshape(image.shape) < 30
    brain_mask = nib.Nifti1Image(brain.astype(np.uint8), image.affine)

    sample = model.transform({"image": image, "brain_mask": brain_mask})
    grid_centre = apply_affine(sample["input_affine"], (np.array(IMG_SIZE) - 1) / 2)
    # snapped to image voxels of up to 1.5 mm
    assert np.abs(grid_centre - brain_centre).max() <= 0.75 + 1e-6, grid_centre


def test_forward_embeddings(small_model: NNFoundationCNN):
    samples = [
        small_model.transform({"image": make_head(zooms)})
        for zooms in [(1.0,) * 3, (1.2, 1.0, 1.5)]
    ]
    batched = small_model.forward_embeddings(samples, return_dense=True)
    small_model.max_batch_size = 1
    try:
        chunked = small_model.forward_embeddings(samples, return_dense=True)
    finally:
        small_model.max_batch_size = 8

    assert small_model.embed_dim == sum(STAGE_CHANNELS) == 1120
    assert small_model.patch_size == (8, 8, 8)
    assert len(batched) == 2
    for sample, output, alone in zip(samples, batched, chunked):
        assert output["global_embedding"].shape == (1120,)
        assert output["global_embedding"].dtype == torch.float32
        assert output["dense_embedding"].shape == (8, 8, 8, 256)
        assert output["dense_embedding"].dtype == torch.float32
        assert output["dense_mask"] is None
        assert output["dense_affine"] is sample["input_affine"]

        with torch.inference_mode():
            stages = small_model.encoder(sample["volume"][None, None])
        expected_global = torch.cat([stage[0].mean((1, 2, 3)) for stage in stages])
        torch.testing.assert_close(output["global_embedding"], expected_global)
        torch.testing.assert_close(output["dense_embedding"], stages[3][0].permute(1, 2, 3, 0))
        torch.testing.assert_close(output["global_embedding"], alone["global_embedding"])
        torch.testing.assert_close(output["dense_embedding"], alone["dense_embedding"])

    assert not torch.allclose(batched[0]["global_embedding"], batched[1]["global_embedding"])
    assert small_model.forward_embeddings(samples)[0]["dense_embedding"] is None


def test_depths(small_model: NNFoundationCNN):
    sample = small_model.transform({"image": make_head()})
    with torch.inference_mode():
        stages = small_model.encoder(sample["volume"][None, None])

    depth_model = NNFoundationCNN(
        small_model.encoder, img_size=(64, 64, 64), global_depth=0.5, dense_depth=3
    )
    assert depth_model.embed_dim == 128
    assert depth_model.patch_size == (4, 4, 4)
    output = depth_model.forward_embeddings([sample], return_dense=True)[0]
    assert output["dense_embedding"].shape == (16, 16, 16, 128)
    torch.testing.assert_close(output["global_embedding"], stages[2][0].mean((1, 2, 3)))
    torch.testing.assert_close(output["dense_embedding"], stages[2][0].permute(1, 2, 3, 0))

    # upstream MIC-DKFZ/image_classification pools the last stage alone (320 dims)
    last_stage = NNFoundationCNN(
        small_model.encoder, img_size=(64, 64, 64), global_depth=6, dense_depth=None
    )
    assert last_stage.embed_dim == 320
    assert last_stage.patch_size == (32, 32, 32)
    last_output = last_stage.forward_embeddings([sample], return_dense=True)[0]
    assert last_output["dense_embedding"].shape == (2, 2, 2, 320)
    torch.testing.assert_close(last_output["global_embedding"], stages[5][0].mean((1, 2, 3)))
    torch.testing.assert_close(last_output["dense_embedding"], stages[5][0].permute(1, 2, 3, 0))


def test_pretrained_keys_and_cpu_reference():
    path = hf_hub_download(REPO_ID, CHECKPOINT, revision=REVISION)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    plan = checkpoint["nnssl_adaptation_plan"]
    assert plan["architecture_plans"]["arch_class_name"] == "ResEncL"
    assert tuple(plan["recommended_downstream_patchsize"]) == IMG_SIZE
    config = plan["pretrain_plan"]["configurations"]["noresample"]
    assert tuple(config["patch_size"]) == IMG_SIZE
    assert config["normalization_schemes"] == ["ZScoreNormalization"]
    assert config["use_mask_for_norm"] == [False]
    assert plan["pretrain_plan"]["original_median_spacing_after_transp"] == [SPACING] * 3

    state = checkpoint["network_weights"]
    encoder_keys = {key.removeprefix("encoder.") for key in state if key.startswith("encoder.")}
    other_keys = {key for key in state if not key.startswith("encoder.")}
    assert encoder_keys == set(resenc_l_encoder().state_dict())
    assert {key.split(".")[0] for key in other_keys} == {"decoder"}

    model = create_model("nnfoundation_cnn")
    assert model.name == "nnfoundation_cnn"
    assert model.img_size == IMG_SIZE
    assert model.embed_dim == 1120
    assert model.patch_size == (8, 8, 8)
    assert sum(param.numel() for param in model.parameters()) == pytest.approx(90.3e6, rel=0.01)

    # check loaded weights on CPU at a smaller spatial grid against DKFZ's ResidualEncoderUNet
    reference = ResidualEncoderUNet(
        input_channels=1,
        n_stages=6,
        features_per_stage=list(STAGE_CHANNELS),
        conv_op=torch.nn.Conv3d,
        kernel_sizes=[[3, 3, 3]] * 6,
        strides=[[1, 1, 1]] + [[2, 2, 2]] * 5,
        n_blocks_per_stage=[1, 3, 4, 6, 6, 6],
        num_classes=1,
        n_conv_per_stage_decoder=[1, 1, 1, 1, 1],
        conv_bias=True,
        norm_op=torch.nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=torch.nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        deep_supervision=False,
    ).eval()
    reference.load_state_dict(state, strict=True)

    model.img_size = (64, 64, 64)
    sample = model.transform({"image": make_head()})
    output = model.forward_embeddings([sample], return_dense=True)[0]
    assert output["global_embedding"].shape == (1120,)
    assert output["global_embedding"].dtype == torch.float32
    assert output["dense_embedding"].shape == (8, 8, 8, 256)
    assert output["dense_embedding"].dtype == torch.float32
    assert torch.isfinite(output["global_embedding"]).all()
    assert torch.isfinite(output["dense_embedding"]).all()

    with torch.inference_mode():
        ref_stages = reference.encoder(sample["volume"][None, None])
    ref_global = torch.cat([stage[0].mean((1, 2, 3)) for stage in ref_stages])
    torch.testing.assert_close(output["global_embedding"], ref_global, atol=0, rtol=0)
    torch.testing.assert_close(
        output["dense_embedding"], ref_stages[3][0].permute(1, 2, 3, 0), atol=0, rtol=0
    )


@requires_cuda
def test_pretrained():
    model = nnfoundation_cnn().cuda()
    samples = [
        model.transform({"image": make_head(zooms)}) for zooms in [(1.0,) * 3, (1.2, 1.0, 1.5)]
    ]
    batched = model.forward_embeddings(samples, return_dense=True)
    for sample, output in zip(samples, batched):
        assert output["global_embedding"].shape == (1120,)
        assert output["dense_embedding"].shape == (24, 24, 24, 256)
        assert torch.isfinite(output["global_embedding"]).all()
        assert torch.isfinite(output["dense_embedding"]).all()
        alone = model.forward_embeddings([sample])[0]
        torch.testing.assert_close(
            output["global_embedding"], alone["global_embedding"], atol=0.05, rtol=0.05
        )
