"""HW3 diagnostics which require locally held Bengali.AI competition data."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .hw2_evaluate import KEY, PREDICTIONS, SEEDS
from .metric import score_frame, slice_scores
from .splits import fold_indices
from .utils import COMPONENTS, RAW_H, RAW_W, load_json, resolve


def error_flags(frame):
    return (frame[COMPONENTS].to_numpy() != frame[PREDICTIONS].to_numpy()).any(axis=1)


def ink_from_parquet(raw_dir):
    """Use the original crop preprocessing to measure each official scan, one shard at a time."""
    from .data import crop_resize, read_parquet_images

    parts = []
    for path in sorted(raw_dir.glob("train_image_data_*.parquet")):
        ids, images = read_parquet_images(path)
        density = np.fromiter((crop_resize(image)[1]["ink_frac"] for image in images),
                              dtype=np.float64, count=len(images))
        parts.append(pd.DataFrame({"image_id": ids, "ink_frac": density}))
        print(f"{path.name}: measured ink density for {len(ids)} images", flush=True)
        del images
    if not parts:
        raise ValueError(f"No training image shards in {raw_dir}")
    return pd.concat(parts, ignore_index=True)


def ink_analysis(folds, val, ink):
    if not ink.image_id.is_unique:
        raise ValueError("Duplicate image IDs in the processed index")
    density = folds.image_id.map(ink.set_index("image_id").ink_frac)
    if not density.between(0, 1).all():
        raise ValueError("Missing or invalid ink fraction")
    tables = []
    for fold, frame in val.items():
        train = density.iloc[fold_indices(folds, fold)["train"]]
        q1, q3 = train.quantile([.25, .75])
        if q1 >= q3:
            raise ValueError("The training density quartiles coincide")
        mapped = frame.image_id.map(pd.Series(density.to_numpy(), index=folds.image_id))
        bands = np.select([mapped <= q1, mapped <= q3], ["low", "middle"], default="high")
        for (part, band), group in frame.assign(band=bands).groupby(["slice", "band"]):
            tables.append(dict(fold=fold, slice=part, band=band, q25_train=q1, q75_train=q3, n=len(group),
                               roots=group.grapheme_root.nunique(), score=score_frame(group)["score"],
                               triple_errors=int(error_flags(group).sum())))
    detail = pd.DataFrame(tables)
    groups = detail.groupby(["slice", "band"])
    report = groups.agg(folds=("fold", "nunique"), n=("n", "sum"), min_roots=("roots", "min"),
                        max_roots=("roots", "max"), score=("score", "mean"), triple_errors=("triple_errors", "sum"))
    if len(report) != 6 or not report.folds.eq(len(val)).all():
        raise ValueError("At least one density band is empty on validation")
    report["triple_error_fraction"] = report.triple_errors / report.n
    return detail, report.reset_index()


def plot_ink(detail, out):
    bands = ["low", "middle", "high"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.35), sharey=True, layout="constrained")
    for ax, (part, title, color) in zip(axes, [
        ("id", "Знакомые графемы · ID", "#176b67"), ("ood", "Невиданные графемы · OOD", "#b05832")
    ]):
        values = detail[detail["slice"] == part].pivot(index="band", columns="fold", values="score").loc[bands]
        ax.plot(range(3), values, color="#bfc5c6", linewidth=1, alpha=.8, marker=".")
        ax.plot(range(3), values.mean(axis=1), color=color, linewidth=2.5, marker="o")
        ax.set(title=title, xticks=range(3), xticklabels=["Низкая", "Средняя", "Высокая"])
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Взвешенный macro-recall")
    fig.supxlabel("Доля пикселей со штрихами", fontsize=10)
    fig.savefig(out / "ink_density.png", dpi=150)
    plt.close(fig)


def raw_gallery(raw_dir, examples, out):
    """Read pixel columns only for row groups containing the four examples."""
    import pyarrow.parquet as pq
    from .data import crop_resize

    selected = set(examples.image_id)
    raw = {}
    for shard in sorted(raw_dir.glob("train_image_data_*.parquet")):
        parquet = pq.ParquetFile(shard)
        for group in range(parquet.num_row_groups):
            ids = parquet.read_row_group(group, columns=["image_id"]).column(0).to_pylist()
            indices = [i for i, image_id in enumerate(ids) if image_id in selected]
            if not indices:
                continue
            pixels = np.empty((len(indices), RAW_H*RAW_W), dtype="uint8")
            for left in range(0, pixels.shape[1], 512):
                cols = [str(x) for x in range(left, min(left+512, pixels.shape[1]))]
                table = parquet.read_row_group(group, columns=cols).take(indices)
                pixels[:, left:left+len(cols)] = np.column_stack([col.to_numpy() for col in table.columns])
            for i, img in zip(indices, pixels):
                if ids[i] in raw:
                    raise ValueError(f"Duplicate raw example {ids[i]}")
                raw[ids[i]] = img.reshape(RAW_H, RAW_W)
    if set(raw) != selected:
        raise ValueError(f"Missing raw examples: {sorted(selected-set(raw))}")
    fig, axes = plt.subplots(len(examples), 2, figsize=(6, 2.35*len(examples)), layout="constrained")
    for (left, right), row in zip(axes, examples.itertuples()):
        image = raw[row.image_id]
        crop, _ = crop_resize(image)
        left.imshow(image, cmap="gray", vmin=0, vmax=255)
        right.imshow(crop, cmap="gray", vmin=0, vmax=255)
        left.set_title(f"{row.image_id} · исходное")
        right.set_title(f"Кроп 128×128 · {row.annotation} → {row.prediction}")
        left.axis("off")
        right.axis("off")
    fig.savefig(out / "raw_crop.png", dpi=145)
    plt.close(fig)


def analyze_labels(split, runs, flags, cases, args, out):
    labels = pd.read_csv(resolve(args.train_csv), usecols=["image_id", "grapheme", *COMPONENTS])
    if not labels.image_id.is_unique or set(labels.image_id) != set(split.image_id):
        raise ValueError("Official labels and the archived split must cover the same unique images")
    folds = split.merge(labels, on="image_id", validate="one_to_one", sort=False)
    by_id = labels.set_index("image_id")
    val, rows = {}, []
    truth_by_run = {}
    for (fold, seed), pred in runs.items():
        frame = pred.reset_index().join(by_id, on="image_id", validate="many_to_one")
        scores = slice_scores(frame)
        stored = load_json(f"results/hw2/both/fold{fold}_seed{seed}/metrics.json")
        for name, actual in scores.items():
            if not np.isclose(stored[name], actual, rtol=0, atol=1e-12):
                raise ValueError(f"Published HW2 metric differs for {fold}/{seed}/{name}")
        if seed == 42:
            val[fold] = frame
        if fold == 0:
            truth_by_run[seed] = pd.Series(error_flags(frame), index=pd.MultiIndex.from_frame(frame[KEY]))
    for row in cases.itertuples():
        triple = by_id.loc[row.image_id, COMPONENTS].tolist()
        if "/".join(map(str, triple)) != row.annotation:
            raise ValueError(f"Official label and published gallery disagree: {row.image_id}")
    examples_train = []
    for fold, frame in val.items():
        train = folds.iloc[fold_indices(folds, fold)["train"]]
        train_counts = train.groupby(COMPONENTS).size()
        for case in cases[cases.fold == fold].itertuples():
            truth = tuple(by_id.loc[case.image_id, COMPONENTS])
            prediction = tuple(runs[fold, 42].loc[(case.image_id, case.slice), PREDICTIONS])
            examples_train.append(dict(image_id=case.image_id, fold=fold, slice=case.slice,
                                       train_true_triple=int(train_counts.get(truth, 0)),
                                       train_predicted_triple=int(train_counts.get(prediction, 0))))
        for part, group in frame.groupby("slice"):
            cons, pred = group.consonant_diacritic, group.pred_consonant_diacritic
            masks = {"root_59_to_81": (group.grapheme_root == 59) & (group.pred_grapheme_root == 81),
                     "missing_consonant": (cons != 0) & (pred == 0),
                     "added_consonant": (cons == 0) & (pred != 0)}
            if part == "ood":
                seen = pd.MultiIndex.from_arrays([group[p] for p in PREDICTIONS]).isin(train_counts.index)
                masks["wrong_known_triple"] = error_flags(group) & seen
            for kind, mask in masks.items():
                rows.append(dict(fold=fold, slice=part, pattern=kind, n=len(group), errors=int(mask.sum())))
    pd.DataFrame(rows).to_csv(out / "pattern_counts.csv", index=False)
    pd.DataFrame(examples_train).to_csv(out / "examples_train_support.csv", index=False)
    accuracy = []
    for seed in SEEDS:
        table = flags[["triple"]].rename(columns={"triple": "disagreement"}).join(
            truth_by_run[seed].rename("error"), validate="one_to_one").reset_index()
        for (part, disagrees), group in table.groupby(["slice", "disagreement"]):
            accuracy.append(dict(seed=seed, slice=part, disagreement=disagrees, n=len(group),
                                 errors=int(group.error.sum()), error_fraction=group.error.mean()))
    pd.DataFrame(accuracy).to_csv(out / "seed_correctness.csv", index=False, float_format="%.9f")
    if args.image_index:
        ink = pd.read_csv(resolve(args.image_index), usecols=["image_id", "ink_frac"])
    elif args.raw_dir:
        ink = ink_from_parquet(resolve(args.raw_dir))
    if args.image_index or args.raw_dir:
        detail, bands = ink_analysis(folds, val, ink)
        detail.to_csv(out / "ink_per_fold.csv", index=False, float_format="%.9f")
        bands.to_csv(out / "ink.csv", index=False, float_format="%.9f")
        plot_ink(detail, out)
    if args.raw_dir:
        raw_gallery(resolve(args.raw_dir), cases, out)
