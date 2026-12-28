"""The config file and the code must agree, since the study is described by one and run by
the other."""

import tomllib

from claimvariance import primary
from claimvariance.evaluator import ATTEMPTS, Settings
from claimvariance.prompts import METHODS
from claimvariance.protocol import ROOT

CONFIG = tomllib.loads((ROOT / "experiments/configs/design.toml").read_text())


def test_run_settings():
    settings = Settings()
    assert CONFIG["seed"] == settings.seed
    assert CONFIG["runs"] == {
        "methods": list(METHODS),
        "splits": settings.splits,
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "attempts": ATTEMPTS,
    }


def test_analysis_settings():
    config = CONFIG["primary"]
    assert ("primary", config["method"], config["cost_unit"], config["budget"]) == (
        primary.ANALYSES[0]
    )
    assert config["max_missing_questions"] == primary.MAX_MISSING
    assert config["margin"] == primary.MARGIN
    assert config["margins_reported"] == list(primary.MARGINS)
    others = [[method, unit, budget] for _, method, unit, budget in primary.ANALYSES[1:]]
    assert CONFIG["secondary"]["noise_ratios"] == others
