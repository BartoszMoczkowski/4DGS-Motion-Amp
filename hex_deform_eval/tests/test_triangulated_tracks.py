import numpy as np

from hex_deform_eval.triangulated_tracks import triangulate_dlt


def test_triangulate_dlt_recovers_point_from_two_projections():
    focal = 1.0
    width, height = 2000, 1000
    p0 = np.array([
        [focal, 0, 0, 0],
        [0, focal, 0, 0],
        [0, 0, 1, 0],
    ])
    p1 = np.array([
        [focal, 0, 0, -focal],
        [0, focal, 0, 0],
        [0, 0, 1, 0],
    ])
    point = np.array([1.0, 2.0, 5.0])
    uv0 = np.array([1200.0, 700.0])
    uv1 = np.array([1000.0, 700.0])

    recovered = triangulate_dlt(
        np.array([uv0, uv1]),
        np.array([p0, p1]),
        np.array([True, True]),
        np.array([[width, height], [width, height]]),
    )

    assert np.allclose(recovered, point, atol=1e-8)
