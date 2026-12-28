"""Attentive probes on frozen tokens: a grid of attention-pooling heads over learning rate and
weight decay, trained in parallel with AdamW, picked by held-out loss.

Adapted from CAPI's `eval_classification.py` (facebookresearch/capi).
"""

import copy
import logging
import math
from itertools import product

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from sklearn.model_selection import BaseCrossValidator, BaseShuffleSplit, GroupShuffleSplit
from torch import Tensor

logger = logging.getLogger(__name__)

# 1e-6 to 1e-1 in third decades
LEARNING_RATES = tuple(float(10**exponent) for exponent in np.linspace(-6, -1, 16))
WEIGHT_DECAYS = (0.05,)


class AttentivePoolHead(nn.Module):
    """One learned query attends over the tokens; a linear layer maps the pooled vector to outputs."""

    def __init__(self, in_dim: int, out_dim: int, embed_dim: int = 512, head_dim: int = 64):
        super().__init__()
        self.num_heads = embed_dim // head_dim
        self.query = nn.Parameter(torch.empty(embed_dim))
        self.kv = nn.Linear(in_dim, 2 * embed_dim)
        self.linear = nn.Linear(embed_dim, out_dim)
        nn.init.trunc_normal_(self.query, std=0.02)
        nn.init.trunc_normal_(self.kv.weight, std=0.02)
        nn.init.zeros_(self.kv.bias)
        nn.init.trunc_normal_(self.linear.weight, std=0.02)
        nn.init.zeros_(self.linear.bias)

    def forward(self, tokens: Tensor) -> Tensor:
        """(B, L, in_dim) -> (B, out_dim). All-zero tokens are padding and get no attention."""
        batch_size = tokens.shape[0]
        attend = tokens.ne(0).any(dim=-1)  # (B, L)
        query = rearrange(self.query, "(h d) -> 1 h 1 d", h=self.num_heads)
        query = query.expand(batch_size, -1, -1, -1)
        keys, values = rearrange(
            self.kv(tokens), "b n (two h d) -> two b h n d", two=2, h=self.num_heads
        )
        pooled = F.scaled_dot_product_attention(
            query, keys, values, attn_mask=attend[:, None, None, :]
        )  # (B, h, 1, d)
        return self.linear(rearrange(pooled, "b h 1 d -> b (h d)"))


def fit_attentive_probe(
    features: Tensor,
    targets: Tensor,
    loss: str,
    out_dim: int,
    learning_rates: tuple[float, ...] = LEARNING_RATES,
    weight_decays: tuple[float, ...] = WEIGHT_DECAYS,
    class_weights: Tensor | None = None,
    embed_dim: int = 512,
    batch_size: int = 64,
    total_steps: int = 500,
    warmup_steps: int = 50,
    min_lr: float = 0.0,
    clip_grad: float = 1.0,
    seed: int = 0,
) -> list[AttentivePoolHead]:
    """Train one head per (learning rate, weight decay), in that product order.

    `features` (n, L, D) should be standardized, with all-zero padding tokens (see
    `standardize_tokens`). `targets` are class ids (n,) for loss
    "cross_entropy", or (n, out_dim) floats for "mse". All heads share the init and the batches.
    """
    device = features.device
    use_amp = device.type == "cuda"
    torch.manual_seed(seed)
    first_head = AttentivePoolHead(features.shape[-1], out_dim, embed_dim).to(device)
    grid = list(product(learning_rates, weight_decays))
    heads = [copy.deepcopy(first_head) for _ in grid]

    param_groups = []
    for head, (learning_rate, weight_decay) in zip(heads, grid):
        decay = [param for name, param in head.named_parameters() if not name.endswith("bias")]
        no_decay = [param for name, param in head.named_parameters() if name.endswith("bias")]
        param_groups.append(
            {"params": decay, "base_lr": learning_rate, "weight_decay": weight_decay}
        )
        param_groups.append({"params": no_decay, "base_lr": learning_rate, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(param_groups, lr=0.0, fused=use_amp)
    # same compiled code for every fit; eager on CPU
    compute_losses = torch.compile(grid_losses) if use_amp else grid_losses

    n_samples = len(features)
    batch_size = min(batch_size, n_samples)
    # on the device, so that batches need no host sync
    generator = torch.Generator(device=device).manual_seed(seed)
    order = torch.randperm(n_samples, generator=generator, device=device)
    position = 0
    for step in range(total_steps):
        # linear warmup, then cosine decay to min_lr
        if step < warmup_steps:
            schedule = (step + 1) / warmup_steps
        else:
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            schedule = 0.5 * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = min_lr + (group["base_lr"] - min_lr) * schedule

        # epochs of shuffled batches
        if position + batch_size > n_samples:
            order = torch.randperm(n_samples, generator=generator, device=device)
            position = 0
        batch_ids = order[position : position + batch_size]
        position += batch_size
        losses = compute_losses(
            heads, features[batch_ids], targets[batch_ids], loss, class_weights, use_amp
        )
        # heads have separate parameters, so the sum trains each on its own loss
        losses.sum().backward()
        for head in heads:
            nn.utils.clip_grad_norm_(head.parameters(), clip_grad)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if (step + 1) % 200 == 0 or step + 1 == total_steps:
            losses = losses.detach()
            logger.info(
                f"step {step + 1}/{total_steps}: train loss min {losses.min():.4f}, "
                f"median {losses.nanmedian():.4f}, {int(losses.isnan().sum())} diverged"
            )
    for head in heads:
        head.eval()
    return heads


def grid_losses(
    heads: list[AttentivePoolHead],
    features: Tensor,
    targets: Tensor,
    loss: str,
    class_weights: Tensor | None,
    use_amp: bool,
) -> Tensor:
    """(n_heads,) losses of the heads on one batch."""
    with torch.autocast(features.device.type, dtype=torch.bfloat16, enabled=use_amp):
        outputs = [head(features) for head in heads]
    return torch.stack(
        [head_loss(output.float(), targets, loss, class_weights) for output in outputs]
    )


def head_loss(
    outputs: Tensor, targets: Tensor, loss: str, class_weights: Tensor | None = None
) -> Tensor:
    if loss == "cross_entropy":
        return F.cross_entropy(outputs, targets, weight=class_weights)
    if loss == "mse":
        return F.mse_loss(outputs, targets)
    raise ValueError(f"unknown loss {loss!r}")


@torch.inference_mode()
def predict_heads(
    heads: list[AttentivePoolHead], features: Tensor, batch_size: int = 128
) -> Tensor:
    """(n_heads, n, out_dim) float32 outputs."""
    use_amp = features.device.type == "cuda"
    outputs = []
    for start in range(0, len(features), batch_size):
        batch_features = features[start : start + batch_size]
        with torch.autocast(features.device.type, dtype=torch.bfloat16, enabled=use_amp):
            outputs.append(torch.stack([head(batch_features).float() for head in heads]))
    return torch.cat(outputs, dim=1)


def standardize_tokens(
    tokens: Tensor, mean: Tensor | None = None, std: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """Per-channel standardized (n, L, D) tokens, and the mean and std
    (computed over the real tokens unless given). All-zero padding tokens stay zero."""
    real = tokens.ne(0).any(dim=-1)
    if mean is None or std is None:
        real_tokens = tokens[real]
        mean = real_tokens.mean(dim=0)
        std = real_tokens.std(dim=0, correction=0).clamp_min(1e-6)
    standardized = (tokens - mean) / std
    standardized[~real] = 0
    return standardized, mean, std


class AttentiveProbeCV:
    """Shared fit for the attentive probes; subclasses set the loss and the target encoding.

    Features are standardized per channel over all real tokens passed to `fit`. The grid point with the
    lowest validation loss, averaged over the `cv` splits, is refit on all of `fit`'s samples, or
    with `refit=False` the head from the single split is kept.
    """

    loss: str

    def __init__(
        self,
        learning_rates: tuple[float, ...] = LEARNING_RATES,
        weight_decays: tuple[float, ...] = WEIGHT_DECAYS,
        cv: BaseCrossValidator | BaseShuffleSplit = GroupShuffleSplit(
            n_splits=1, test_size=0.2, random_state=0
        ),
        refit: bool = True,
        embed_dim: int = 512,
        batch_size: int = 64,
        total_steps: int = 500,
        warmup_steps: int = 50,
        min_lr: float = 0.0,
        seed: int = 0,
    ):
        self.learning_rates = learning_rates
        self.weight_decays = weight_decays
        self.cv = cv
        self.refit = refit
        self.embed_dim = embed_dim
        self.batch_size = batch_size
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr = min_lr
        self.seed = seed

    def fit(
        self, features: Tensor, targets: np.ndarray, groups: np.ndarray | None = None
    ) -> "AttentiveProbeCV":
        """`features` (n, L, D) tokens, all-zero for padding, on the device to fit on."""
        features, self.feature_mean_, self.feature_std_ = standardize_tokens(features)
        encoded = self._encode_targets(targets).to(features.device)
        class_weights = self._class_weights(encoded)
        fit_kwargs = dict(
            loss=self.loss,
            out_dim=self.out_dim_,
            class_weights=class_weights,
            embed_dim=self.embed_dim,
            batch_size=self.batch_size,
            total_steps=self.total_steps,
            warmup_steps=self.warmup_steps,
            min_lr=self.min_lr,
            seed=self.seed,
        )
        grid = list(product(self.learning_rates, self.weight_decays))

        splits = list(self.cv.split(np.zeros(len(features)), groups=groups))
        assert self.refit or len(splits) == 1, "refit=False needs a single split"
        cv_loss = np.zeros((len(splits), len(grid)))
        for split_id, (train_ids, val_ids) in enumerate(splits):
            train_ids = torch.as_tensor(train_ids, device=features.device)
            val_ids = torch.as_tensor(val_ids, device=features.device)
            heads = fit_attentive_probe(
                features[train_ids],
                encoded[train_ids],
                learning_rates=self.learning_rates,
                weight_decays=self.weight_decays,
                **fit_kwargs,
            )
            outputs = predict_heads(heads, features[val_ids])
            val_targets = encoded[val_ids]
            for head_id, head_outputs in enumerate(outputs):
                # unweighted, like sklearn's neg_log_loss scoring
                cv_loss[split_id, head_id] = float(head_loss(head_outputs, val_targets, self.loss))
        # diverged heads never win
        self.cv_loss_ = np.nan_to_num(cv_loss.mean(axis=0), nan=np.inf)
        best = int(np.argmin(self.cv_loss_))
        self.learning_rate_, self.weight_decay_ = grid[best]

        if self.refit:
            (self.head_,) = fit_attentive_probe(
                features,
                encoded,
                learning_rates=(self.learning_rate_,),
                weight_decays=(self.weight_decay_,),
                **fit_kwargs,
            )
        else:
            self.head_ = heads[best]
        return self

    def decision_function(self, features: Tensor) -> Tensor:
        features, _, _ = standardize_tokens(features, self.feature_mean_, self.feature_std_)
        return predict_heads([self.head_], features)[0]

    def _encode_targets(self, targets: np.ndarray) -> Tensor:
        raise NotImplementedError

    def _class_weights(self, encoded: Tensor) -> Tensor | None:
        return None


class LogisticAttentiveProbeCV(AttentiveProbeCV):
    """Classification: cross-entropy with balanced class weights; picked by unweighted log loss."""

    loss = "cross_entropy"

    def _encode_targets(self, targets: np.ndarray) -> Tensor:
        self.classes_, class_ids = np.unique(targets, return_inverse=True)
        self.out_dim_ = len(self.classes_)
        return torch.as_tensor(class_ids, dtype=torch.long)

    def _class_weights(self, encoded: Tensor) -> Tensor:
        # as sklearn's class_weight="balanced": n / (n_classes * count)
        counts = torch.bincount(encoded, minlength=self.out_dim_).float()
        return len(encoded) / (self.out_dim_ * counts)

    def predict_proba(self, features: Tensor) -> Tensor:
        return torch.softmax(self.decision_function(features), dim=1)

    def predict(self, features: Tensor) -> np.ndarray:
        return self.classes_[self.predict_proba(features).argmax(dim=1).cpu().numpy()]


class RidgeAttentiveProbeCV(AttentiveProbeCV):
    """Regression: MSE on standardized targets; picked by validation MSE."""

    loss = "mse"

    def _encode_targets(self, targets: np.ndarray) -> Tensor:
        targets = torch.as_tensor(np.asarray(targets, dtype=np.float32))
        self.univariate_ = targets.ndim == 1
        if self.univariate_:
            targets = targets[:, None]
        self.target_mean_ = targets.mean(dim=0)
        self.target_std_ = targets.std(dim=0, correction=0).clamp_min(1e-6)
        self.out_dim_ = targets.shape[1]
        return (targets - self.target_mean_) / self.target_std_

    def predict(self, features: Tensor) -> Tensor:
        outputs = self.decision_function(features).cpu()
        predictions = outputs * self.target_std_ + self.target_mean_
        return predictions[:, 0] if self.univariate_ else predictions
