import pytest

from uahybrid.config import AppConfig, load_config, save_config


def test_load_default_yaml():
    cfg = load_config()
    assert isinstance(cfg, AppConfig)
    assert cfg.grid_3d.res_xy_m == 30.0
    assert cfg.grid_3d.res_z_m == 15.0
    assert cfg.mavlink.mode == "GUIDED"
    assert cfg.sensors.profile == "standard_imu_baro_gnss"
    assert cfg.sensors.has_optical_flow is False


def test_save_and_load_roundtrip(tmp_path):
    cfg = load_config()
    out = tmp_path / "custom.yaml"
    save_config(cfg, out)
    reloaded = load_config(out)
    assert reloaded == cfg


def test_unknown_config_key_raises(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("wind:\n  nonexistent_param: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config keys"):
        load_config(bad)


def test_unknown_section_raises(tmp_path):
    bad = tmp_path / "bad_sec.yaml"
    bad.write_text("mystery_section:\n  foo: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config sections"):
        load_config(bad)
