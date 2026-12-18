import pandas as pd

from readmission import data
from readmission.features import split_xy
from readmission.train import grouped_split


def test_none_is_read_as_text_not_missing(raw_sample):
    assert (raw_sample["max_glu_serum"] == "None").any()
    assert raw_sample["max_glu_serum"].notna().all()
    assert raw_sample["A1Cresult"].notna().all()


def test_question_mark_is_missing(raw_sample):
    assert raw_sample["race"].isna().any() or raw_sample["medical_specialty"].isna().any()


def test_clean_turns_none_into_not_tested(raw_sample, mappings):
    df = data.clean(raw_sample, mappings)
    for col in ["max_glu_serum", "A1Cresult"]:
        assert "None" not in set(df[col])
        assert "NotTested" in set(df[col])
    assert df.isna().sum().sum() == 0


def test_clean_drops_death_and_hospice(raw_sample, mappings):
    eol = data.end_of_life_codes(mappings)
    assert set(eol) == {"11", "13", "14", "19", "20", "21"}
    n_eol = raw_sample["discharge_disposition_id"].isin(eol).sum()
    assert n_eol > 0
    df = data.clean(raw_sample, mappings)
    assert len(df) == len(raw_sample) - n_eol
    assert "discharge_disposition_id" not in df.columns
    assert "readmitted" not in df.columns and set(df["readmit_30"]) <= {0, 1}


def test_icd9_groups():
    cases = {
        "428": "Circulatory", "250.83": "Diabetes", "486": "Respiratory", "V57": "Other",
        "820": "Injury", "715": "Musculoskeletal", "599": "Genitourinary", "174": "Neoplasms",
        "785": "Circulatory", "780": "Other",
    }  # fmt: skip
    for code, group in cases.items():
        assert data.icd9_group(code) == group
    assert data.icd9_group(float("nan")) == "Missing"


def test_age_num_is_band_midpoint(raw_sample, mappings):
    df = data.clean(raw_sample, mappings)
    pairs = df[["age", "age_num"]].drop_duplicates()
    for band, num in pairs.itertuples(index=False):
        assert num == int(band[1 : band.index("-")]) + 5


def test_split_never_shares_a_patient(raw_sample, mappings):
    df = data.clean(raw_sample, mappings)
    assert df["patient_nbr"].duplicated().any(), "fixture should contain repeat patients"
    X, y, groups = split_xy(df)
    train_idx, test_idx = grouped_split(X, y, groups)
    assert not set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
    assert len(train_idx) + len(test_idx) == len(df)


def test_group_rare():
    s = pd.Series(["a"] * 98 + ["b", "c"])
    assert set(data.group_rare(s, min_share=0.05)) == {"a", "Other"}
