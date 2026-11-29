"""Reproduce the HW3 analysis of the fixed HW2 P2P + GDA model."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .hw2_evaluate import FOLDS, GRID, KEY, PREDICTIONS, SEEDS
from .splits import fold_indices
from .utils import COMPONENTS, N_CLASSES, SHORT, load_json, resolve

# Published HW1 gallery panel, ID and annotation (root/vowel/consonant).
# The corresponding HW2 prediction is read independently from the OOF archive.
CASES = [
    (0, 0, "Train_37124", (59, 4, 0), "Путаница корней"),
    (1, 3, "Train_169558", (115, 2, 2), "Пропуск диакритика"),
    (1, 1, "Train_47926", (108, 2, 0), "Лишний диакритик"),
    (2, 0, "Train_176132", (20, 3, 0), "Подмена знакомой тройкой"),
]
PARTS = ("id", "ood")
HEAD_NAMES = ["Корень", "Гласный", "Согласный", "Вся тройка"]


def triple_text(values):
    return "/".join(map(str, values))


def read_runs(assignments, results, split_hash):
    runs, scores = {}, []
    for fold, seed in GRID:
        path = results / "both" / f"fold{fold}_seed{seed}"
        meta = load_json(path / "metrics.json")
        if (meta["experiment"], meta["fold"], meta["seed"], meta["folds_sha256"]) != (
            "hw2_both", fold, seed, split_hash
        ):
            raise ValueError(f"Run or split mismatch: {path}")
        indices = fold_indices(assignments, fold)
        expected = pd.concat([assignments.iloc[indices[f"val_{part}"]][["image_id"]].assign(slice=part)
                              for part in PARTS], ignore_index=True)
        keys = pd.MultiIndex.from_frame(expected[KEY])
        data = pd.read_csv(path / "preds.csv.gz", usecols=KEY + PREDICTIONS).set_index(KEY, verify_integrity=True)
        if len(data) != len(keys) or not keys.isin(data.index).all():
            raise ValueError(f"Image IDs or slices differ from the archived split: {path}")
        for component, pred in zip(COMPONENTS, PREDICTIONS):
            if not pd.api.types.is_integer_dtype(data[pred]) or not data[pred].between(0, N_CLASSES[component]-1).all():
                raise ValueError(f"Invalid prediction in {path}: {pred}")
        runs[fold, seed] = data.reindex(keys)[PREDICTIONS]
        scores.append(dict(fold=fold, seed=seed, **{s: meta[s+"_score"] for s in ("id", "ood", "main")}))
    return runs, pd.DataFrame(scores)


def seed_stability(runs):
    """Join by (image_id, slice). A disagreement is any difference among the three seeds."""
    base = runs[0, SEEDS[0]]
    arrays = []
    for seed in SEEDS:
        run = runs[0, seed]
        if not run.index.is_unique or not base.index.is_unique or len(run) != len(base) or not base.index.isin(run.index).all():
            raise ValueError("Seed comparison requires identical unique validation keys")
        arrays.append(run.reindex(base.index)[PREDICTIONS].to_numpy())
    values = np.stack(arrays)
    changed = (values != values[0]).any(axis=0)
    flags = pd.DataFrame(changed, columns=[SHORT[c] for c in COMPONENTS], index=base.index)
    flags["triple"] = changed.any(axis=1)
    rows = []
    for part in PARTS:
        group = flags.xs(part, level="slice")
        for name in flags.columns:
            rows.append(dict(slice=part, component=name, n=len(group), disagree=int(group[name].sum()),
                             fraction=group[name].mean()))
    return flags, pd.DataFrame(rows)


def archived_slices(results, scores):
    archive = load_json(results / "summary.json")
    diag = archive["diagnostics"]["both"]
    means = scores[scores.seed == 42][list(PARTS)].mean()
    slices = []
    for part in PARTS:
        data = diag[part]
        n = data["n"]
        err = data["errors"]
        slices.append(dict(slice=part, observations=n, fold_mean_score=means[part],
                           **{f"{k}_errors": err[k]["errors"] for k in ("root", "vowel", "consonant", "triple")},
                           triple_error_fraction=err["triple"]["errors"]/n))
    context = load_json(results / "diagnostics.json")["ood_root_by_context"]
    context = pd.DataFrame([dict(train_graphemes=group, fold_root_pairs=r["fold_root_pairs"],
                                ood_images=r["ood_images"], root_recall=r["recall"]["both"])
                            for group, r in context.items()])
    if context.ood_images.sum() != diag["ood"]["n"]:
        raise ValueError("Context table does not cover all OOD observations")
    total, novel = diag["ood"], diag["ood_unseen_truth"]
    triples = []
    for seen in (False, True):
        n = total["n"] - novel["n"] if seen else novel["n"]
        row = {"true_triple_seen_in_train": seen, "ood_images": n}
        for name in ("root", "vowel", "consonant", "triple"):
            new_errors = novel["errors"][name]["errors"]
            count = total["errors"][name]["errors"] - new_errors if seen else new_errors
            if not 0 <= count <= n:
                raise ValueError("Inconsistent counts for OOD samples sharing a train triple")
            row[name+"_errors"] = count
            row[name+"_error_fraction"] = count / n
        triples.append(row)
    return pd.DataFrame(slices), context, pd.DataFrame(triples)


def matched_representations(runs):
    """Same handwriting evaluated in two distinct fold models under the ID and OOD protocols."""
    primary = pd.concat([runs[f, 42].reset_index().assign(fold=f) for f in FOLDS], ignore_index=True)
    paired = primary[primary["slice"] == "id"].merge(primary[primary["slice"] == "ood"], on="image_id",
                                                       suffixes=("_id", "_ood"), validate="one_to_one")
    if (paired.fold_id == paired.fold_ood).any():
        raise ValueError("An image cannot be ID and OOD in the same fold")
    changed = np.column_stack([paired[p+"_id"] != paired[p+"_ood"] for p in PREDICTIONS])
    rows = []
    for name, flags in zip([SHORT[c] for c in COMPONENTS] + ["triple"], [*changed.T, changed.any(axis=1)]):
        rows.append(dict(component=name, n=len(paired), disagree=int(flags.sum()), fraction=flags.mean()))
    return pd.DataFrame(rows)


def gallery(runs, root, out):
    old = list(load_json(root / "results/summary.json")["gallery_cases"].values())
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 7.3), layout="constrained")
    source = Image.open(root / "reports/figures/res_error_gallery.png")
    if source.size != (1296, 1053):
        raise ValueError("Unexpected dimensions of the published gallery")
    records = []
    for ax, (row, col, image_id, truth, title) in zip(axes.flat, CASES):
        part = "ood" if row == 2 else "id"
        example = old[row][col]
        if example["image_id"] != image_id:
            raise ValueError(f"Gallery manifest and figure disagree for {image_id}")
        matching = [(fold, run.loc[(image_id, part)].to_numpy(dtype=int)) for (fold, seed), run in runs.items()
                    if seed == 42 and (image_id, part) in run.index]
        if len(matching) != 1:
            raise ValueError(f"Ambiguous validation fold for {image_id}")
        fold, pred = matching[0]
        if tuple(pred) == truth or any(example[p] != val for p, val in zip(PREDICTIONS, pred)):
            raise ValueError(f"The chosen HW1 failure does not persist in HW2: {image_id}")
        left, top = [183, 463, 743, 1023][col], [102, 441, 780][row]
        ax.imshow(source.crop((left, top, left+260, top+260)), cmap="gray")
        ax.set(xticks=[], yticks=[])
        ax.set_title(f"{title}\n{image_id}  ·  {part.upper()}  ·  фолд {fold}", fontsize=10)
        ax.set_xlabel(f"Метка {triple_text(truth)}     Модель {triple_text(pred)}", fontsize=10)
        records.append(dict(image_id=image_id, fold=fold, slice=part, pattern=title,
                            annotation=triple_text(truth), prediction=triple_text(pred)))
    fig.savefig(out / "errors.png", dpi=145)
    plt.close(fig)
    return pd.DataFrame(records)


def plot_stability(scores, disagreements, out):
    fig, (ax, bar) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    fold0 = scores[scores.fold == 0].set_index("seed").loc[list(SEEDS)]
    for name, color in zip(("id", "main", "ood"), ("#176b67", "#394455", "#b05832")):
        ax.plot(list(SEEDS), fold0[name], marker="o", lw=2, color=color, label=name.upper())
    ax.set(xlabel="Seed обучения", ylabel="Значение метрики", xticks=list(SEEDS), ylim=(.84, 1),
           title="Качество на фолде 0")
    ax.legend(ncol=3, loc="lower center", fontsize=8)
    pivot = disagreements.pivot(index="component", columns="slice", values="fraction").loc[
        ["root", "vowel", "consonant", "triple"]]
    y = np.arange(len(pivot))
    for shift, part, color in [(-.18, "id", "#176b67"), (.18, "ood", "#b05832")]:
        bars = bar.barh(y+shift, 100*pivot[part], height=.34, color=color, label=part.upper())
        bar.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    bar.set(yticks=y, yticklabels=HEAD_NAMES, xlabel="Изображения с расхождением, %",
            title="Разные ответы хотя бы у двух seed", xlim=(0, 30))
    bar.invert_yaxis()
    bar.legend()
    for panel in (ax, bar):
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "robustness.png", dpi=150)
    plt.close(fig)


def analyze(root, out):
    split_path = root / "splits/folds.csv"
    split = pd.read_csv(split_path)
    if not split.image_id.is_unique:
        raise ValueError("Fold assignments must identify unique images")
    results = root / "results/hw2"
    runs, scores = read_runs(split, results, hashlib.sha256(split_path.read_bytes()).hexdigest())
    flags, disagreement = seed_stability(runs)
    slices, context, triples = archived_slices(results, scores)
    out.mkdir(parents=True, exist_ok=True)
    cases = gallery(runs, root, out)
    for name, table in [("scores", scores), ("seed_disagreement", disagreement), ("id_ood", slices),
                        ("root_context", context), ("ood_triples", triples),
                        ("paired_id_ood", matched_representations(runs)), ("examples", cases)]:
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.9f")
    plot_stability(scores, disagreement, out)
    return split, runs, flags, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/hw3")
    parser.add_argument("--train-csv", help="Official train.csv for independent metric and error checks")
    parser.add_argument("--image-index", help="train_128_index.csv containing ink_frac")
    parser.add_argument("--raw-dir", help="Official directory with train_image_data_*.parquet for paired gallery")
    args = parser.parse_args()
    if (args.image_index or args.raw_dir) and not args.train_csv:
        parser.error("--image-index and --raw-dir require --train-csv")
    out = resolve(args.out)
    split, runs, flags, cases = analyze(resolve("."), out)
    if args.train_csv:
        from .hw3_data import analyze_labels
        analyze_labels(split, runs, flags, cases, args, out)
    print(f"HW3 results: {out}")


if __name__ == "__main__":
    main()
