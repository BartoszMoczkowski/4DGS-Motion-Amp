from hex_deform_eval.report import verdict


def _direct():
    return {"direct_hexplane_short_seed0": {"recovery_pass": True}}


def test_known_motion_pending_is_inconclusive():
    data = {"direct": _direct(), "known_motion": None, "end_to_end": {}}

    assert "INCONCLUSIVE" in verdict(data)


def test_known_motion_failure_blocks_training_attribution():
    data = {
        "direct": _direct(),
        "known_motion": {"housing_error_ratio": 1.0001},
        "end_to_end": {},
    }

    assert verdict(data).startswith("4DGS/OBSERVATION")


def test_controlled_failure_with_passing_oracles_is_photometric():
    data = {
        "direct": _direct(),
        "known_motion": {"housing_error_ratio": 0.99},
        "end_to_end": {"E1_native_short20": {"recovery_pass": False}},
    }

    assert verdict(data).startswith("PHOTOMETRIC OPTIMIZATION")


def test_controlled_pass_requires_factor_restoration():
    data = {
        "direct": _direct(),
        "known_motion": {"housing_error_ratio": 0.99},
        "end_to_end": {"E1_native_short20": {"recovery_pass": True}},
    }

    assert verdict(data).startswith("TRAINING")
