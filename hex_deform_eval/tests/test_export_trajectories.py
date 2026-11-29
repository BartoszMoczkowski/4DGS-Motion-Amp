import json

import numpy as np

from hex_deform_eval.export_trajectories import reference_times


def test_real_reference_times_match_training_convention(tmp_path):
    offsets = {
        "fps": 20.0,
        "frame_count": 3,
        "reference_camera": "cam01",
        "exposure_s": 0.01,
        "offsets_s": {"cam01": 0.02},
        "drift_s_per_s": {"cam01": 0.1},
    }
    (tmp_path / "offsets.json").write_text(json.dumps(offsets))

    result = reference_times(tmp_path)

    expected_physical = np.asarray([0.025, 0.080, 0.135])
    assert np.allclose(result["reference_physical"], expected_physical)
    assert np.allclose(result["reference_normalized"], expected_physical * 20 / 3)
