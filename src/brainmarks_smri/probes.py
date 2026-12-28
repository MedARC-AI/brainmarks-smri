"""Probes on frozen embeddings: embed the task's samples once; for each fold, fit on the other
folds and predict it; score the pooled predictions. Linear probes for every task type; attentive
probes on token sets for classification and regression.
"""

import logging
import math
import time
from collections.abc import Iterator
from typing import Any, TypedDict

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import Tensor
from torch.utils.data import DataLoader, Subset

from brainmarks_smri.attentive import LogisticAttentiveProbeCV, RidgeAttentiveProbeCV
from brainmarks_smri.logistic import TorchLogisticRegressionCV
from brainmarks_smri.metrics import (
    auroc,
    average_precision,
    bootstrap_ci,
    dice,
    pearson_r,
    voxel_auroc,
)
from brainmarks_smri.models.base import EmbeddingOutput, ImageInput, Model
from brainmarks_smri.tasks import Task

SEED = 0
LOGISTIC_CS = np.logspace(-4, 4, 9)
RIDGE_ALPHAS = np.logspace(-2, 6, 9)
SEGMENTATION_ALPHAS = (1e1, 1e2, 1e3, 1e4, 1e5)
SEGMENTATION_THRESHOLDS = torch.logspace(-3, -0.1, 30)
ATTENTIVE_LEARNING_RATES = np.logspace(-6, -1, 16)
ATTENTIVE_WEIGHT_DECAYS = (0.05,)
# fraction of training participants held out to tune the segmentation penalty and threshold
HOLDOUT_FRACTION = 0.2
# below this many training participants, tune by inner k-fold CV over participants instead
MIN_HOLDOUT_PARTICIPANTS = 100
INNER_FOLDS = 5
MAX_NEGATIVE_RATIO = 10.0
# Logit for voxels without a prediction (dropped tokens, outside the model input): sigmoid ~ 2e-9.
BACKGROUND_LOGIT = -20.0
# attentive probe tokens: up to this many cells of this size, drawn from cells at least this much
# brain
ATTENTIVE_CELL_MM = 16.0
ATTENTIVE_N_TOKENS = 384
BRAIN_CELL_FRACTION = 0.5

logger = logging.getLogger(__name__)


class ImageInfo(TypedDict):
    brain_mask: Tensor  # bool, on the image grid
    affine: np.ndarray  # (4, 4) image voxel -> world mm


def probe_classification(
    model: Model, task: Task, batch_size: int, num_workers: int
) -> dict[str, Any]:
    embeddings, targets = global_embeddings(model, task, task.ids, batch_size, num_workers)
    class_index = {value: ii for ii, value in enumerate(task.classes)}
    labels = np.array([class_index[sample_targets[task.target]] for sample_targets in targets])
    n_folds = int(task.folds.max()) + 1

    probabilities = np.zeros((len(labels), len(task.classes)))
    fold_Cs = []
    fit_start = time.perf_counter()
    for fold in range(n_folds):
        in_fold = task.folds == fold
        # predict_proba columns are the classes seen in training
        n_train_classes = len(np.unique(labels[~in_fold]))
        assert n_train_classes == len(task.classes), f"{task.name}: a class is missing from train"
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegressionCV(
                Cs=LOGISTIC_CS,
                l1_ratios=(0.0,),
                scoring="neg_log_loss",
                # so that argmax is a sensible decision for balanced accuracy
                class_weight="balanced",
                max_iter=1000,
                use_legacy_attributes=False,
            ),
        )
        classifier.fit(embeddings[~in_fold], labels[~in_fold])
        probabilities[in_fold] = classifier.predict_proba(embeddings[in_fold])
        fold_Cs.append(float(classifier[-1].C_))
    logger.info(
        f"fit {n_folds} logistic regression probes in {time.perf_counter() - fit_start:.0f}s"
    )
    scored = task.folds >= 0
    labels = labels[scored]
    probabilities = probabilities[scored]
    predictions = probabilities.argmax(axis=1)

    metrics = {
        "auroc": auroc(labels, probabilities),
        "auroc_ci": bootstrap_ci(auroc, labels, probabilities, seed=SEED),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "balanced_accuracy_ci": bootstrap_ci(
            balanced_accuracy_score, labels, predictions, seed=SEED
        ),
    }
    eval_samples = []
    scored_targets = [targets[ii] for ii in np.flatnonzero(scored)]
    for sample_targets, fold, sample_probabilities in zip(
        scored_targets, task.folds[scored], probabilities
    ):
        record = {key: sample_targets[key] for key in ("participant_id", "session_id", task.target)}
        record["fold"] = int(fold)
        record["probabilities"] = dict(zip(task.classes, sample_probabilities.tolist()))
        eval_samples.append(record)
    return {
        "classes": task.classes,
        "n_samples": len(task.ids),
        "n_folds": n_folds,
        "hyperparameters": {"C": fold_Cs},
        "metrics": metrics,
        "eval_samples": eval_samples,
    }


def probe_classification_attentive(
    model: Model, task: Task, batch_size: int, num_workers: int
) -> dict[str, Any]:
    device = next(model.parameters()).device
    tokens, targets = token_embeddings(
        model, task, task.ids, batch_size, num_workers, ATTENTIVE_CELL_MM, ATTENTIVE_N_TOKENS
    )
    tokens = tokens.to(device)
    class_index = {value: ii for ii, value in enumerate(task.classes)}
    labels = np.array([class_index[sample_targets[task.target]] for sample_targets in targets])
    participants = np.array([sample_targets["participant_id"] for sample_targets in targets])
    n_folds = int(task.folds.max()) + 1

    probabilities = np.zeros((len(labels), len(task.classes)))
    fold_hyperparameters = {"learning_rate": [], "weight_decay": [], "cv_loss": []}
    for fold in range(n_folds):
        in_fold = task.folds == fold
        # predict_proba columns are the classes seen in training
        n_train_classes = len(np.unique(labels[~in_fold]))
        assert n_train_classes == len(task.classes), f"{task.name}: a class is missing from train"
        classifier = LogisticAttentiveProbeCV(
            learning_rates=ATTENTIVE_LEARNING_RATES,
            weight_decays=ATTENTIVE_WEIGHT_DECAYS,
            cv=GroupKFold(n_splits=INNER_FOLDS),
            seed=SEED,
        )
        in_fold_rows = torch.as_tensor(in_fold, device=device)
        fit_start = time.perf_counter()
        classifier.fit(tokens[~in_fold_rows], labels[~in_fold], participants[~in_fold])
        logger.info(
            f"fold {fold}: fit attentive probe in {time.perf_counter() - fit_start:.0f}s "
            f"(lr {classifier.learning_rate_:.1e})"
        )
        probabilities[in_fold] = classifier.predict_proba(tokens[in_fold_rows]).cpu().numpy()
        fold_hyperparameters["learning_rate"].append(classifier.learning_rate_)
        fold_hyperparameters["weight_decay"].append(classifier.weight_decay_)
        fold_hyperparameters["cv_loss"].append(classifier.cv_loss_.tolist())
    scored = task.folds >= 0
    labels = labels[scored]
    probabilities = probabilities[scored]
    predictions = probabilities.argmax(axis=1)

    metrics = {
        "auroc": auroc(labels, probabilities),
        "auroc_ci": bootstrap_ci(auroc, labels, probabilities, seed=SEED),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "balanced_accuracy_ci": bootstrap_ci(
            balanced_accuracy_score, labels, predictions, seed=SEED
        ),
    }
    eval_samples = []
    scored_targets = [targets[ii] for ii in np.flatnonzero(scored)]
    for sample_targets, fold, sample_probabilities in zip(
        scored_targets, task.folds[scored], probabilities
    ):
        record = {key: sample_targets[key] for key in ("participant_id", "session_id", task.target)}
        record["fold"] = int(fold)
        record["probabilities"] = dict(zip(task.classes, sample_probabilities.tolist()))
        eval_samples.append(record)
    return {
        "classes": task.classes,
        "n_samples": len(task.ids),
        "n_folds": n_folds,
        "hyperparameters": fold_hyperparameters,
        "metrics": metrics,
        "eval_samples": eval_samples,
    }


def probe_regression(model: Model, task: Task, batch_size: int, num_workers: int) -> dict[str, Any]:
    embeddings, targets = global_embeddings(model, task, task.ids, batch_size, num_workers)
    values = np.array([sample_targets[task.target] for sample_targets in targets], dtype=float)
    n_folds = int(task.folds.max()) + 1

    predictions = np.zeros(len(values))
    fold_alphas = []
    fit_start = time.perf_counter()
    for fold in range(n_folds):
        in_fold = task.folds == fold
        regressor = make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))
        regressor.fit(embeddings[~in_fold], values[~in_fold])
        predictions[in_fold] = regressor.predict(embeddings[in_fold])
        fold_alphas.append(float(regressor[-1].alpha_))
    logger.info(f"fit {n_folds} ridge regression probes in {time.perf_counter() - fit_start:.0f}s")
    scored = task.folds >= 0
    values = values[scored]
    predictions = predictions[scored]

    metrics = {
        "mae": float(mean_absolute_error(values, predictions)),
        "mae_ci": bootstrap_ci(mean_absolute_error, values, predictions, seed=SEED),
        "r": pearson_r(values, predictions),
        "r_ci": bootstrap_ci(pearson_r, values, predictions, seed=SEED),
        "r2": float(r2_score(values, predictions)),
        "r2_ci": bootstrap_ci(r2_score, values, predictions, seed=SEED),
    }
    eval_samples = []
    scored_targets = [targets[ii] for ii in np.flatnonzero(scored)]
    for sample_targets, fold, prediction in zip(scored_targets, task.folds[scored], predictions):
        record = {key: sample_targets[key] for key in ("participant_id", "session_id", task.target)}
        record["fold"] = int(fold)
        record["prediction"] = float(prediction)
        eval_samples.append(record)
    return {
        "n_samples": len(task.ids),
        "n_folds": n_folds,
        "hyperparameters": {"alpha": fold_alphas},
        "metrics": metrics,
        "eval_samples": eval_samples,
    }


def probe_regression_attentive(
    model: Model, task: Task, batch_size: int, num_workers: int
) -> dict[str, Any]:
    device = next(model.parameters()).device
    tokens, targets = token_embeddings(
        model, task, task.ids, batch_size, num_workers, ATTENTIVE_CELL_MM, ATTENTIVE_N_TOKENS
    )
    tokens = tokens.to(device)
    values = np.array([sample_targets[task.target] for sample_targets in targets], dtype=float)
    participants = np.array([sample_targets["participant_id"] for sample_targets in targets])
    n_folds = int(task.folds.max()) + 1

    predictions = np.zeros(len(values))
    fold_hyperparameters = {"learning_rate": [], "weight_decay": [], "cv_loss": []}
    for fold in range(n_folds):
        in_fold = task.folds == fold
        regressor = RidgeAttentiveProbeCV(
            learning_rates=ATTENTIVE_LEARNING_RATES,
            weight_decays=ATTENTIVE_WEIGHT_DECAYS,
            cv=GroupKFold(n_splits=INNER_FOLDS),
            seed=SEED,
        )
        in_fold_rows = torch.as_tensor(in_fold, device=device)
        fit_start = time.perf_counter()
        regressor.fit(tokens[~in_fold_rows], values[~in_fold], participants[~in_fold])
        logger.info(
            f"fold {fold}: fit attentive probe in {time.perf_counter() - fit_start:.0f}s "
            f"(lr {regressor.learning_rate_:.1e})"
        )
        predictions[in_fold] = regressor.predict(tokens[in_fold_rows]).numpy()
        fold_hyperparameters["learning_rate"].append(regressor.learning_rate_)
        fold_hyperparameters["weight_decay"].append(regressor.weight_decay_)
        fold_hyperparameters["cv_loss"].append(regressor.cv_loss_.tolist())
    scored = task.folds >= 0
    values = values[scored]
    predictions = predictions[scored]

    metrics = {
        "mae": float(mean_absolute_error(values, predictions)),
        "mae_ci": bootstrap_ci(mean_absolute_error, values, predictions, seed=SEED),
        "r": pearson_r(values, predictions),
        "r_ci": bootstrap_ci(pearson_r, values, predictions, seed=SEED),
        "r2": float(r2_score(values, predictions)),
        "r2_ci": bootstrap_ci(r2_score, values, predictions, seed=SEED),
    }
    eval_samples = []
    scored_targets = [targets[ii] for ii in np.flatnonzero(scored)]
    for sample_targets, fold, prediction in zip(scored_targets, task.folds[scored], predictions):
        record = {key: sample_targets[key] for key in ("participant_id", "session_id", task.target)}
        record["fold"] = int(fold)
        record["prediction"] = float(prediction)
        eval_samples.append(record)
    return {
        "n_samples": len(task.ids),
        "n_folds": n_folds,
        "hyperparameters": fold_hyperparameters,
        "metrics": metrics,
        "eval_samples": eval_samples,
    }


def probe_segmentation(
    model: Model, task: Task, batch_size: int, num_workers: int
) -> dict[str, Any]:
    device = next(model.parameters()).device
    features, labels, groups, samples = segmentation_embeddings(
        model, task, task.ids, batch_size, num_workers
    )
    participants = np.array([sample["participant_id"] for sample in samples])
    n_folds = int(task.folds.max()) + 1

    subject_metrics = {
        "dice": np.full(len(samples), np.nan),
        "voxel_auroc": np.full(len(samples), np.nan),
        "average_precision": np.full(len(samples), np.nan),
    }
    # label share within the brain: the chance level of average precision
    prevalence = np.full(len(samples), np.nan)
    fold_hyperparameters = {
        "alpha": [],
        "threshold": [],
        "cv_dice": [],
        "n_iter": [],
        "cv_n_iter": [],
    }
    for fold in range(n_folds):
        in_fold = task.folds == fold
        train_rows = ~np.isin(groups, participants[in_fold])
        n_train_participants = len(np.unique(groups[train_rows]))
        # the penalty and threshold are tuned on held-out participants; few training
        # participants make one holdout too noisy
        if n_train_participants < MIN_HOLDOUT_PARTICIPANTS:
            cv = GroupKFold(n_splits=INNER_FOLDS)
        else:
            cv = GroupShuffleSplit(n_splits=1, test_size=HOLDOUT_FRACTION, random_state=SEED)
        classifier = TorchLogisticRegressionCV(
            alphas=SEGMENTATION_ALPHAS,
            thresholds=SEGMENTATION_THRESHOLDS,
            cv=cv,
            max_negative_ratio=MAX_NEGATIVE_RATIO,
            seed=SEED,
        )
        train_rows_tensor = torch.as_tensor(train_rows)
        fit_start = time.perf_counter()
        classifier.fit(
            features[train_rows_tensor].to(device),
            labels[train_rows_tensor].to(device),
            groups[train_rows],
        )
        logger.info(
            f"fold {fold}: fit segmentation probe in {time.perf_counter() - fit_start:.0f}s"
        )
        fold_hyperparameters["alpha"].append(classifier.alpha_)
        fold_hyperparameters["threshold"].append(classifier.threshold_)
        # best CV Dice over thresholds, per alpha
        fold_hyperparameters["cv_dice"].append(classifier.cv_dice_.max(dim=1).values.tolist())
        # l-bfgs iterations of the refit, and per alpha the most over inner splits
        fold_hyperparameters["n_iter"].append(classifier.n_iter_)
        fold_hyperparameters["cv_n_iter"].append(classifier.cv_n_iter_.max(axis=0).tolist())

        for position in np.flatnonzero(in_fold):
            sample = samples[position]
            sample_features = features[sample["token_rows"]].to(device)
            probabilities = segmentation_probabilities(
                classifier, sample_features, sample, model.patch_size
            )
            target = sample[task.target].to(device)
            brain = sample["brain_mask"].to(device)
            predicted = probabilities >= classifier.threshold_
            subject_metrics["dice"][position] = dice(predicted, target)
            # ranking metrics within the brain, where the background is not trivial
            brain_probabilities = probabilities[brain]
            brain_target = target[brain]
            subject_metrics["voxel_auroc"][position] = voxel_auroc(
                brain_probabilities, brain_target
            )
            subject_metrics["average_precision"][position] = average_precision(
                brain_probabilities, brain_target
            )
            prevalence[position] = float(brain_target.float().mean())
    scored = task.folds >= 0
    metrics = {}
    for name, values in subject_metrics.items():
        values = values[scored]
        metrics[name] = float(np.nanmean(values))
        metrics[f"{name}_ci"] = bootstrap_ci(np.nanmean, values, seed=SEED)

    eval_samples = []
    for position in np.flatnonzero(scored):
        sample = samples[position]
        record = {key: sample[key] for key in ("participant_id", "session_id")}
        record["fold"] = int(task.folds[position])
        for name, values in subject_metrics.items():
            record[name] = float(values[position])
        record["prevalence"] = float(prevalence[position])
        eval_samples.append(record)
    return {
        "label_values": task.label_values,
        "n_samples": len(task.ids),
        "n_folds": n_folds,
        "hyperparameters": fold_hyperparameters,
        "metrics": metrics,
        "eval_samples": eval_samples,
    }


def compute_embeddings(
    model: Model,
    task: Task,
    ids: np.ndarray,
    batch_size: int,
    num_workers: int,
    return_dense: bool = False,
    log_every: int = 20,
) -> Iterator[tuple[EmbeddingOutput, ImageInfo, dict[str, Any]]]:
    """Yield `(embedding output, image info, targets)` for each sample of `task.dataset` in `ids`.

    Image info is of the image the model sees, after the task's transform.
    """
    model_transform = getattr(model, "transform", None)

    # runs in the loader workers; outputs are not collated
    def transform_batch(batch: list[tuple[ImageInput, dict[str, Any]]]) -> list[tuple]:
        transformed = []
        for image_input, targets in batch:
            if task.transform is not None:
                image_input = task.transform(image_input)
            image_info: ImageInfo = {
                "brain_mask": torch.from_numpy(
                    np.asanyarray(image_input["brain_mask"].dataobj) > 0
                ),
                "affine": image_input["image"].affine,
            }
            if model_transform is not None:
                image_input = model_transform(image_input)
            transformed.append((image_input, image_info, targets))
        return transformed

    # smaller batches for small passes, so that every worker gets one
    batch_size = min(batch_size, math.ceil(len(ids) / max(num_workers, 1)))
    loader = DataLoader(
        Subset(task.dataset, ids),
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=transform_batch,
        # fork, so the model's transform is not pickled into the workers
        multiprocessing_context="fork" if num_workers > 0 else None,
    )
    n_done = 0
    loader_seconds = 0.0
    model_seconds = 0.0
    start = time.perf_counter()
    loader_start = time.perf_counter()
    for batch_id, batch in enumerate(loader):
        loader_seconds += time.perf_counter() - loader_start
        image_inputs = [image_input for image_input, _, _ in batch]
        image_infos = [image_info for _, image_info, _ in batch]
        targets = [sample_targets for _, _, sample_targets in batch]
        batch_start = time.perf_counter()
        with torch.inference_mode():
            outputs = model.forward_embeddings(image_inputs, return_dense)
        # GPU work is async; wait for it so that it counts as model time
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        model_seconds += time.perf_counter() - batch_start
        n_done += len(batch)
        if (batch_id + 1) % log_every == 0 or batch_id + 1 == len(loader):
            elapsed = time.perf_counter() - start
            # the rest of the elapsed time is the caller's, between yields
            logger.info(
                f"embedded {n_done}/{len(ids)} in {elapsed:.0f}s "
                f"({n_done / elapsed:.2f} samples/s, data {loader_seconds:.0f}s, "
                f"model {model_seconds:.0f}s)"
            )
        yield from zip(outputs, image_infos, targets)
        loader_start = time.perf_counter()


def global_embeddings(
    model: Model, task: Task, ids: np.ndarray, batch_size: int, num_workers: int
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """(n, D) global embeddings, and the targets of each sample."""
    embeddings = []
    targets = []
    for output, _, sample_targets in compute_embeddings(model, task, ids, batch_size, num_workers):
        embeddings.append(output["global_embedding"].cpu().numpy())
        targets.append(sample_targets)
    return np.stack(embeddings), targets


def segmentation_embeddings(
    model: Model, task: Task, ids: np.ndarray, batch_size: int, num_workers: int
) -> tuple[Tensor, Tensor, np.ndarray, list[dict[str, Any]]]:
    """Features of the tokens the model kept, their patch voxel labels and participants, and
    each sample's targets with its `brain_mask`, `affine`, `token_rows`, `dense_mask` and
    `dense_affine`."""
    all_features = []
    all_labels = []
    all_groups = []
    samples = []
    n_rows = 0
    px, py, pz = model.patch_size
    embeddings = compute_embeddings(model, task, ids, batch_size, num_workers, return_dense=True)
    for output, image_info, targets in embeddings:
        dense = output["dense_embedding"]  # (X, Y, Z, D)
        grid_shape = dense.shape[:3]
        input_shape = (grid_shape[0] * px, grid_shape[1] * py, grid_shape[2] * pz)
        if output["dense_mask"] is not None:
            kept = output["dense_mask"].to(dense.device)
        else:
            kept = torch.ones(grid_shape, dtype=torch.bool, device=dense.device)

        mask = targets[task.target].to(dense.device)
        input_to_label = np.linalg.inv(image_info["affine"]) @ output["dense_affine"]
        mask = resample(mask[None].float(), input_to_label, input_shape, "nearest")[0] > 0.5
        patch_labels = rearrange(
            mask, "(x px) (y py) (z pz) -> x y z (px py pz)", px=px, py=py, pz=pz
        )

        n_kept = int(kept.sum())
        all_features.append(dense[kept].half().cpu())  # (n_kept, D)
        all_labels.append(patch_labels[kept].cpu())  # (n_kept, n_patch_voxels)
        all_groups.extend([targets["participant_id"]] * n_kept)
        # copies out of the loader's shared memory, which these would otherwise hold
        targets[task.target] = targets[task.target].clone()
        targets["brain_mask"] = image_info["brain_mask"].clone()
        targets["affine"] = image_info["affine"]
        targets["token_rows"] = slice(n_rows, n_rows + n_kept)
        targets["dense_mask"] = kept.cpu()
        targets["dense_affine"] = output["dense_affine"]
        samples.append(targets)
        n_rows += n_kept
    return torch.cat(all_features), torch.cat(all_labels), np.array(all_groups), samples


def token_embeddings(
    model: Model,
    task: Task,
    ids: np.ndarray,
    batch_size: int,
    num_workers: int,
    cell_mm: float,
    n_tokens: int,
) -> tuple[Tensor, list[dict[str, Any]]]:
    """(n, n_tokens, D) brain token sets on `cell_mm` cells, zero padded (see
    `sample_tokens`), and the targets of each sample."""
    generator = torch.Generator().manual_seed(SEED)
    all_tokens = []
    all_targets = []
    n_brain_cells = []
    embeddings = compute_embeddings(model, task, ids, batch_size, num_workers, return_dense=True)
    for output, image_info, targets in embeddings:
        tokens, n_brain = sample_tokens(
            output,
            image_info["brain_mask"],
            image_info["affine"],
            model.patch_size,
            cell_mm,
            n_tokens,
            generator,
        )
        all_tokens.append(tokens)
        all_targets.append(targets)
        n_brain_cells.append(n_brain)
    n_short = sum(n_brain < n_tokens for n_brain in n_brain_cells)
    logger.info(
        f"{cell_mm:g} mm cells: median {np.median(n_brain_cells):.0f} brain cells; "
        f"{n_short}/{len(ids)} samples have fewer than {n_tokens}"
    )
    return torch.stack(all_tokens), all_targets


def sample_tokens(
    output: EmbeddingOutput,
    brain_mask: Tensor,
    affine: np.ndarray,
    patch_size: tuple[int, int, int],
    cell_mm: float,
    n_tokens: int,
    generator: torch.Generator,
) -> tuple[Tensor, int]:
    """(n_tokens, D) tokens of one sample, and its number of brain cells.

    The dense grid is interpolated to `cell_mm` cells along the model's own axes, and the brain
    mask is resampled onto it. At most `n_tokens` brain cells are drawn at random; the rest is
    all-zero padding.
    """
    dense = output["dense_embedding"]  # (X, Y, Z, D)
    device = dense.device
    grid_shape = np.array(dense.shape[:3])
    if output["dense_mask"] is not None:
        kept = output["dense_mask"].to(device).float()
    else:
        kept = torch.ones(tuple(grid_shape), device=device)

    patch_mm = np.linalg.norm(output["dense_affine"][:3, :3], axis=0) * np.array(patch_size)
    cell_shape = tuple(int(n) for n in np.maximum(np.round(grid_shape * patch_mm / cell_mm), 1))
    # area averages when every axis shrinks, else trilinear
    if all(cells <= size for cells, size in zip(cell_shape, grid_shape)):
        interpolate_kwargs = dict(size=cell_shape, mode="area")
    else:
        interpolate_kwargs = dict(size=cell_shape, mode="trilinear", align_corners=False)
    # features and the kept mask together, so dropped tokens do not count as zeros
    weighted = rearrange(dense * kept[..., None], "x y z d -> 1 d x y z")
    weighted = F.interpolate(weighted, **interpolate_kwargs)[0]
    weight = F.interpolate(kept[None, None], **interpolate_kwargs)[0, 0]
    features = rearrange(weighted / weight.clamp_min(1e-6), "d x y z -> (x y z) d")
    valid = weight.flatten() > 0

    # brain share of each cell: mask -> model input voxels -> cell averages
    px, py, pz = patch_size
    input_shape = (grid_shape[0] * px, grid_shape[1] * py, grid_shape[2] * pz)
    input_to_image = np.linalg.inv(affine) @ output["dense_affine"]
    brain = resample(brain_mask.to(device)[None].float(), input_to_image, input_shape, "bilinear")
    fraction = F.interpolate(brain[None], size=cell_shape, mode="area").flatten()

    brain_ids = torch.nonzero(valid & (fraction >= BRAIN_CELL_FRACTION)).cpu()[:, 0]
    assert len(brain_ids) > 0, "no brain cells"
    chosen = brain_ids[torch.randperm(len(brain_ids), generator=generator)[:n_tokens]]
    tokens = torch.zeros(n_tokens, features.shape[-1])
    tokens[: len(chosen)] = features[chosen.to(device)].cpu()
    return tokens, len(brain_ids)


def segmentation_probabilities(
    classifier: TorchLogisticRegressionCV,
    features: Tensor,
    sample: dict[str, Any],
    patch_size: tuple[int, int, int],
) -> Tensor:
    """Probabilities on the label image grid of one sample, from its kept token features."""
    px, py, pz = patch_size
    kept = sample["dense_mask"].to(features.device)
    n_patch_voxels = px * py * pz
    # dropped tokens predict background
    logits = torch.full(
        (*kept.shape, n_patch_voxels), BACKGROUND_LOGIT, device=features.device
    )  # (X, Y, Z, n_patch_voxels)
    logits[kept] = classifier.decision_function(features)
    logits = rearrange(logits, "x y z (px py pz) -> (x px) (y py) (z pz)", px=px, py=py, pz=pz)

    label_to_input = np.linalg.inv(sample["dense_affine"]) @ sample["affine"]
    label_shape = sample["brain_mask"].shape
    # shifted so that voxels outside the model input grid get BACKGROUND_LOGIT
    shifted = logits[None] - BACKGROUND_LOGIT
    logits = resample(shifted, label_to_input, label_shape, "bilinear")[0]
    logits = logits + BACKGROUND_LOGIT
    return torch.sigmoid(logits)


def resample(volume: Tensor, matrix: np.ndarray, output_shape: tuple, mode: str) -> Tensor:
    """Sample `volume` (C, X, Y, Z) at `matrix @ [i, j, k, 1]` for each output voxel; 0 outside."""
    axes = [torch.arange(n, device=volume.device, dtype=torch.float32) for n in output_shape]
    coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    matrix = torch.as_tensor(matrix, device=volume.device, dtype=torch.float32)
    coords = coords @ matrix[:3, :3].T + matrix[:3, 3]
    # grid_sample wants (x, y, z) = (last, middle, first) axis, normalized to [-1, 1]
    sizes = torch.tensor(volume.shape[1:], device=volume.device, dtype=torch.float32)
    coords = 2 * coords / (sizes - 1).clamp_min(1) - 1
    grid = coords.flip(-1)[None]
    resampled = F.grid_sample(
        volume[None], grid, mode=mode, padding_mode="zeros", align_corners=True
    )
    return resampled[0]
