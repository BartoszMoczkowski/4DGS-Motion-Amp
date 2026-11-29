import json

import numpy as np

from hex_deform_eval.subset import housing_mask


def test_housing_mask_uses_all_moving_mesh_labels(tmp_path):
    camera = "cam01"
    (tmp_path / camera).mkdir()
    segmentation = np.asarray([[0, 14, 15], [18, 7, 2]], dtype=np.uint32)
    np.save(tmp_path / camera / "frame_00001_instseg.npy", segmentation)
    info = {
        "idToLabels": {
            "0": "BACKGROUND",
            "7": "/World/Prop_Box_04/Cube_008",
            "14": "/World/MovingHousing/mesh_Hardware_SatinSteel",
            "15": "/World/MovingHousing/mesh_Barrel_BlackenedMetal",
            "18": "/World/MovingHousing/mesh_Housing_DarkSteel",
        }
    }
    (tmp_path / camera / "frame_00001_instseg_info.json").write_text(json.dumps(info))

    mask = housing_mask(tmp_path, camera, 1)

    assert mask.tolist() == [[False, True, True], [True, False, False]]


def test_housing_mask_rejects_missing_labels(tmp_path):
    camera = "cam01"
    (tmp_path / camera).mkdir()
    np.save(tmp_path / camera / "frame_00001_instseg.npy", np.zeros((1, 1), dtype=np.uint32))
    (tmp_path / camera / "frame_00001_instseg_info.json").write_text(
        json.dumps({"idToLabels": {"0": "BACKGROUND"}})
    )

    try:
        housing_mask(tmp_path, camera, 1)
    except ValueError as error:
        assert "No MovingHousing" in str(error)
    else:
        raise AssertionError("Missing housing labels must fail loudly")
