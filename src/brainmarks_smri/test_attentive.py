import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit

from brainmarks_smri.attentive import (
    AttentivePoolHead,
    LogisticAttentiveProbeCV,
    RidgeAttentiveProbeCV,
    standardize_tokens,
)
from brainmarks_smri.probes import sample_tokens


def test_padding_gets_no_attention():
    torch.manual_seed(0)
    head = AttentivePoolHead(16, 2, embed_dim=64)
    tokens = torch.randn(3, 10, 16)
    padded = torch.cat([tokens, torch.zeros(3, 5, 16)], dim=1)
    torch.testing.assert_close(head(tokens), head(padded))


def test_standardize_keeps_padding():
    tokens = torch.randn(20, 12, 8) * 3 + 1
    tokens[:, 9:] = 0
    standardized, mean, std = standardize_tokens(tokens)
    real = tokens.ne(0).any(dim=-1)
    assert standardized[~real].eq(0).all()
    torch.testing.assert_close(standardized[real].mean(dim=0), torch.zeros(8), atol=1e-5, rtol=0)
    torch.testing.assert_close(standardize_tokens(tokens, mean, std)[0], standardized)


def planted_tokens(n: int = 240) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokens with the target added along one channel of one token at a random position."""
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randn(n, 16, 8, generator=generator)
    targets = torch.randn(n, generator=generator)
    positions = torch.randint(0, 16, (n,), generator=generator)
    tokens[torch.arange(n), positions, 0] += 6 * targets
    return tokens, targets


def test_estimators_learn_planted_signal():
    tokens, targets = planted_tokens()
    groups = np.arange(len(tokens))
    kwargs = dict(
        learning_rates=(1e-3, 1e-2),
        embed_dim=64,
        cv=GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0),
        total_steps=100,
        warmup_steps=10,
    )
    train, test = slice(0, 180), slice(180, None)

    labels = np.where(targets.numpy() > 0, "high", "low")
    classifier = LogisticAttentiveProbeCV(**kwargs).fit(tokens[train], labels[train], groups[train])
    accuracy = (classifier.predict(tokens[test]) == labels[test]).mean()
    assert accuracy > 0.7

    regressor = RidgeAttentiveProbeCV(**kwargs).fit(
        tokens[train], targets[train].numpy(), groups[train]
    )
    predictions = regressor.predict(tokens[test])
    assert np.corrcoef(predictions.numpy(), targets[test].numpy())[0, 1] > 0.6


def test_sample_tokens_brain_cells():
    # 20^3 grid of 8 mm patches on a 1 mm input; brain is a ball of radius 60 mm
    output = {
        "dense_embedding": torch.randn(20, 20, 20, 4),
        "dense_mask": None,
        "dense_affine": np.eye(4),
    }
    ijk = np.stack(np.meshgrid(*[np.arange(160)] * 3, indexing="ij"), axis=-1)
    brain_mask = torch.from_numpy(np.linalg.norm(ijk - 80, axis=-1) < 60)
    generator = torch.Generator().manual_seed(0)
    tokens, n_brain = sample_tokens(output, brain_mask, np.eye(4), (8, 8, 8), 16.0, 384, generator)
    ball_cells = 4 / 3 * np.pi * 60**3 / 16**3
    assert abs(n_brain - ball_cells) < 0.1 * ball_cells
    assert tokens.shape == (384, 4)
    assert tokens[:n_brain].ne(0).any(dim=-1).all()
    assert tokens[n_brain:].eq(0).all()
