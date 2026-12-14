import nibabel as nib
import numpy as np
import pytest
import torch
from nibabel.affines import apply_affine
from scipy import ndimage

from brainmarks_smri.models.big_fomo import GRID_SIZE, IMG_SIZE, SIZES, BigFomo, big_fomo_l

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="full size is slow")

_, EMBED_DIM, DEPTH, NUM_HEADS = SIZES["L"]


@pytest.fixture(scope="module")
def shallow_model() -> BigFomo:
    # depth 0: no attention blocks, so a token is a function of its own patch
    torch.manual_seed(0)
    return BigFomo(EMBED_DIM, depth=0, num_heads=NUM_HEADS)


@pytest.fixture(scope="module")
def small_model() -> BigFomo:
    torch.manual_seed(0)
    return BigFomo(EMBED_DIM, depth=1, num_heads=NUM_HEADS)


def make_head(
    zooms: tuple[float, float, float] = (1.2, 1.0, 1.5),
    blob_world: tuple[float, float, float] | None = None,
    size_mm: tuple[float, float, float] = (180.0, 220.0, 165.0),
) -> nib.Nifti1Image:
    """An ellipsoid 'head' stored LPI, centred on world 0.

    Noisy by default. With `blob_world`, noise-free with a dark 5 mm ball at that point.
    """
    zooms = np.array(zooms)
    shape = tuple(np.round(np.array(size_mm) / zooms).astype(int))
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


@pytest.mark.parametrize("zooms", [(1.0, 1.0, 1.0), (1.2, 1.0, 1.5)])
def test_dense_affine_locates_blob(shallow_model: BigFomo, zooms):
    blob = (20.0, -30.0, 15.0)
    sample = shallow_model.transform({"image": make_head(zooms, blob_world=blob)})
    volume = sample["volume"].numpy()
    input_affine = sample["input_affine"]
    assert volume.shape == IMG_SIZE

    # 1 mm, axes along RAS
    np.testing.assert_allclose(input_affine[:3, :3], np.eye(3), atol=1e-6)
    # the blob is the only dark component that doesn't touch the volume border
    dark, _ = ndimage.label(volume < (volume.max() + volume.min()) / 2)
    edges = [dark[[0, -1]], dark[:, [0, -1]], dark[:, :, [0, -1]]]
    border = set(np.concatenate([edge.ravel() for edge in edges])) | {0}
    interior = [label for label in np.unique(dark) if label not in border]
    assert len(interior) == 1
    found = apply_affine(input_affine, np.argwhere(dark == interior[0]).mean(0))
    assert np.linalg.norm(found - blob) < 1.0, found


def test_crop_centred_on_brain_mask(shallow_model: BigFomo):
    image = make_head()
    world = apply_affine(image.affine, np.indices(image.shape).reshape(3, -1).T)
    brain_centre = np.array([10.0, 25.0, -5.0])
    brain = np.linalg.norm(world - brain_centre, axis=-1) < 40
    brain_mask = nib.Nifti1Image(brain.reshape(image.shape).astype(np.uint8), image.affine)
    sample = shallow_model.transform({"image": image, "brain_mask": brain_mask})

    crop_centre = apply_affine(sample["input_affine"], (np.array(IMG_SIZE) - 1) / 2)
    assert np.abs(crop_centre - brain_centre).max() <= 1.0, crop_centre


def test_zscore_and_padding(shallow_model: BigFomo):
    # 1 mm and smaller than the crop on two axes, so the crop is the z-scored image padded
    image = make_head(zooms=(1.0, 1.0, 1.0), size_mm=(120.0, 200.0, 100.0))
    sample = shallow_model.transform({"image": image})
    volume = sample["volume"].numpy()
    data = image.get_fdata(dtype=np.float32)
    zscored = (data - data.mean()) / data.std()

    input_voxels = np.indices(IMG_SIZE).reshape(3, -1).T
    image_voxels = apply_affine(np.linalg.inv(image.affine) @ sample["input_affine"], input_voxels)
    np.testing.assert_allclose(image_voxels, np.round(image_voxels), atol=1e-6)
    image_voxels = np.round(image_voxels).astype(int)
    inside = ((image_voxels >= 0) & (image_voxels < data.shape)).all(1)
    assert inside.sum() == 120 * 160 * 100

    expected = zscored[tuple(image_voxels[inside].T)]
    np.testing.assert_allclose(volume[tuple(input_voxels[inside].T)], expected, atol=1e-4)
    # padded with the z-scored minimum, as asparagus' Torch_Pad
    assert (volume[tuple(input_voxels[~inside].T)] == zscored.min()).all()


def test_token_order(shallow_model: BigFomo):
    sample = shallow_model.transform({"image": make_head()})
    output = shallow_model.forward_embeddings([sample], return_dense=True)[0]
    dense = output["dense_embedding"]
    assert dense.shape == (*GRID_SIZE, EMBED_DIM)

    # asparagus flattens (h w d): token index (y * 20 + x) * 20 + z for grid cell (x, y, z)
    volume = sample["volume"]
    eva = shallow_model.encoder_eva
    width, height, depth = GRID_SIZE
    for x, y, z in [(0, 0, 0), (12, 3, 19), (2, 17, 5)]:
        patch = volume[8 * x : 8 * x + 8, 8 * y : 8 * y + 8, 8 * z : 8 * z + 8]
        token = shallow_model.embed(patch[None, None]).reshape(EMBED_DIM)
        token = eva.norm(token + eva.pos_embed[0, (y * width + x) * depth + z])
        torch.testing.assert_close(dense[x, y, z], token, atol=1e-4, rtol=1e-4)


def test_forward_embeddings(small_model: BigFomo):
    samples = [
        small_model.transform({"image": make_head(zooms)})
        for zooms in [(1.0, 1.0, 1.0), (1.2, 1.0, 1.5)]
    ]
    outputs = small_model.forward_embeddings(samples, return_dense=True)
    assert len(outputs) == 2
    for sample, output in zip(samples, outputs):
        assert output["global_embedding"].shape == (EMBED_DIM,)
        assert output["dense_embedding"].shape == (*GRID_SIZE, EMBED_DIM)
        assert output["dense_mask"] is None
        assert output["dense_affine"] is sample["input_affine"]
        torch.testing.assert_close(
            output["global_embedding"], output["dense_embedding"].mean((0, 1, 2))
        )

        alone = small_model.forward_embeddings([sample])[0]
        assert alone["dense_embedding"] is None
        torch.testing.assert_close(
            alone["global_embedding"], output["global_embedding"], atol=1e-4, rtol=1e-4
        )
    assert not torch.allclose(outputs[0]["global_embedding"], outputs[1]["global_embedding"])


def test_pretrained_keys():
    model = big_fomo_l()  # strict load of embed.* and encoder_eva.*
    assert model.name == "big_fomo_l"
    assert model.embed_dim == EMBED_DIM
    assert len(model.encoder_eva.blocks) == DEPTH
    assert sum(param.numel() for param in model.parameters()) == pytest.approx(330.7e6, rel=0.01)


@requires_cuda
def test_pretrained():
    model = big_fomo_l().cuda()
    samples = [
        model.transform({"image": make_head(zooms)}) for zooms in [(1.0,) * 3, (1.2, 1.0, 1.5)]
    ]
    batched = model.forward_embeddings(samples, return_dense=True)
    for sample, output in zip(samples, batched):
        assert torch.isfinite(output["dense_embedding"]).all()
        alone = model.forward_embeddings([sample])[0]
        torch.testing.assert_close(
            output["global_embedding"], alone["global_embedding"], atol=0.05, rtol=0.05
        )
