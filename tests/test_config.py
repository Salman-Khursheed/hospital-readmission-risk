from readmission import config


def test_root_is_repo_folder():
    assert (config.ROOT / "pyproject.toml").is_file()
    assert (config.ROOT / "notebooks").is_dir()


def test_paths_sit_under_root():
    for path in (config.DATA_RAW, config.MODELS, config.ASSETS, config.THRESHOLD_JSON):
        assert path.is_relative_to(config.ROOT)


def test_fixed_settings():
    assert config.SEED == 42
    assert config.TARGET == "readmit_30"
    assert "patient_nbr" in config.ID_COLUMNS
