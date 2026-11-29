import numpy as np
import pandas as pd
import pytest

from bengali.hw2_evaluate import KEY, PREDICTIONS
from bengali.hw3 import seed_stability
from bengali.hw3_data import ink_analysis
from bengali.utils import COMPONENTS


def test_seed_disagreements_are_paired_by_image_and_slice():
    base = pd.DataFrame({"image_id": ["a", "b", "c"], "slice": ["id", "ood", "ood"],
                         **{name: [0, 1, 2] for name in PREDICTIONS}}).set_index(KEY)
    one = base.copy()
    one.loc[("b", "ood"), PREDICTIONS[0]] = 2
    two = base.copy()
    two.loc[("b", "ood"), PREDICTIONS[1]] = 2
    runs = {(0, 42): base, (0, 43): one.iloc[::-1], (0, 44): two}
    _, table = seed_stability(runs)
    rates = table.set_index(["slice", "component"]).fraction
    assert rates["id", "triple"] == 0
    assert rates["ood", "triple"] == rates["ood", "root"] == rates["ood", "vowel"] == .5
    assert rates["ood", "consonant"] == 0
    runs[0, 43] = one.iloc[:-1]
    with pytest.raises(ValueError, match="identical"):
        seed_stability(runs)


def test_ink_quartiles_use_only_training_rows_and_match_by_id():
    # Training rows have densities .1, .2, .3, .4; each validation slice spans all three bands.
    ids = [f"i{x}" for x in range(10)]
    split = pd.DataFrame({"image_id": ids, "id_fold": [1]*4+[0]*3+[1]*3,
                          "ood_group": [-1]*7+[0]*3})
    ink = pd.DataFrame({"image_id": ids, "ink_frac": [.1,.2,.3,.4,.05,.21,.99,.05,.21,.99]})
    frame = pd.DataFrame({"image_id": ids[4:], "slice": ["id"]*3+["ood"]*3,
                          **{c: [0]*6 for c in COMPONENTS}, **{p: [0]*6 for p in PREDICTIONS}})
    frame.loc[5, PREDICTIONS[0]] = 1
    detail, bands = ink_analysis(split, {0: frame.iloc[::-1]}, ink.iloc[::-1])
    np.testing.assert_allclose(detail.q25_train, .175)
    np.testing.assert_allclose(detail.q75_train, .325)
    assert bands.n.sum() == 6
    high = bands.set_index(["slice","band"]).loc[("ood","high")]
    assert high.triple_errors == 1 and high.score == .5
    with pytest.raises(ValueError, match="Missing or invalid"):
        ink_analysis(split,{0: frame},ink.iloc[1:])


def test_raw_gallery_reads_selected_rows_by_id(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from bengali import data, hw3_data

    monkeypatch.setattr(hw3_data, "RAW_H", 12)
    monkeypatch.setattr(hw3_data, "RAW_W", 14)
    monkeypatch.setattr(data, "RAW_H", 12)
    monkeypatch.setattr(data, "RAW_W", 14)
    fields = {"image_id": ["i3", "i0", "i2", "i1"]}
    fields.update({str(i): np.array([i, i+1, i+2, i+3], dtype=np.uint8) for i in range(168)})
    pq.write_table(pa.table(fields), tmp_path/"train_image_data_0.parquet", row_group_size=2)
    examples = pd.DataFrame({"image_id": ["i1", "i0"], "annotation": ["1/0/0"]*2, "prediction": ["2/0/0"]*2})
    hw3_data.raw_gallery(tmp_path, examples, tmp_path)
    assert (tmp_path/"raw_crop.png").stat().st_size > 1000
    ink = hw3_data.ink_from_parquet(tmp_path).set_index("image_id")
    for offset, image_id in enumerate(fields["image_id"]):
        image = (np.arange(168, dtype="uint8") + offset).reshape(12, 14)
        _, stats = data.crop_resize(image)
        assert ink.loc[image_id, "ink_frac"] == stats["ink_frac"]


def test_official_labels_are_joined_by_id_and_separate_agreement_from_accuracy(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from bengali import hw3_data
    from bengali.metric import slice_scores

    ids = ["a", "b", "c", "train"]
    split = pd.DataFrame({"image_id": ids, "id_fold": [0, 1, 1, 1], "ood_group": [-1, 0, 0, -1]})
    labels = pd.DataFrame({"image_id": ids, "grapheme": ["u", "v", "w", "x"],
                           **{c: [0, 1, 2, 0] for c in COMPONENTS}})
    labels.iloc[::-1].to_csv(tmp_path / "train.csv", index=False)
    predictions = pd.DataFrame({"image_id": ids[:3], "slice": ["id", "ood", "ood"],
                                **{p: [0, 0, 2] for p in PREDICTIONS}}).set_index(KEY)
    corrected = predictions.copy()
    corrected.loc[("b", "ood")] = [1, 1, 1]
    runs = {(0, 42): predictions, (0, 43): corrected.iloc[::-1], (0, 44): predictions}
    metrics = {seed: slice_scores(run.reset_index().merge(labels, on="image_id")) for (_, seed), run in runs.items()}
    monkeypatch.setattr(hw3_data, "load_json", lambda p: metrics[int(p.split("seed")[1].split("/")[0])])
    flags, _ = seed_stability(runs)
    examples = pd.DataFrame({"image_id": ["b"], "annotation": ["1/1/1"], "fold": [0], "slice": ["ood"]})
    args = SimpleNamespace(train_csv=tmp_path/"train.csv", image_index=None, raw_dir=None)
    hw3_data.analyze_labels(split, runs, flags, examples, args, tmp_path)
    rates = pd.read_csv(tmp_path/"seed_correctness.csv").set_index(["seed", "slice", "disagreement"])
    assert rates.loc[(42, "ood", True), "error_fraction"] == 1
    assert rates.loc[(43, "ood", True), "error_fraction"] == 0
    assert rates.loc[(44, "ood", False), "error_fraction"] == 0
    counts = pd.read_csv(tmp_path/"pattern_counts.csv").set_index(["slice", "pattern"])
    assert counts.loc[("ood", "wrong_known_triple"), "errors"] == 1
    support = pd.read_csv(tmp_path / "examples_train_support.csv")
    assert support.loc[0, "train_true_triple"] == 0
    assert support.loc[0, "train_predicted_triple"] == 1
