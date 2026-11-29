import cv2
import numpy as np

from hex_deform_eval.roi_background import (
    compute_flow_evidence,
    construct_roi,
    convex_hull_roi,
    fit_flow_phasors,
    make_blend_mask,
    refine_roi,
)


def test_flow_phasor_uses_exact_nonuniform_times():
    rng = np.random.default_rng(4)
    times = np.sort(rng.uniform(0, 20, 1024))
    frequency = 5.690745121784875
    signal = 3.0 * np.cos(2 * np.pi * frequency * times)
    flow = np.zeros((len(times), 4, 5, 2), dtype=np.float32)
    flow[..., 0] = signal[:, None, None]

    target, offband = fit_flow_phasors(flow, times, frequency, 2.0)

    assert np.allclose(target, 3.0, atol=1e-5)
    assert np.max(offband) < 0.2


def test_dense_flow_localizes_translating_texture():
    rng = np.random.default_rng(12)
    base = rng.integers(0, 256, (96, 128), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 1.0)
    patch = base[30:66, 45:76].copy()
    base[30:66, 45:76] = 32
    times = np.arange(40) / 20.0
    frames = []
    for index in range(len(times)):
        shift = int(round(3 * np.sin(2 * np.pi * 2 * times[index])))
        frame = base.copy()
        moving_patch = cv2.warpAffine(patch, np.float32([[1, 0, shift], [0, 1, 0]]), (31, 36))
        frame[30:66, 45 + shift:76 + shift] = moving_patch
        frames.append(frame.astype(np.float32))

    evidence = compute_flow_evidence(
        frames,
        times,
        frequency=2.0,
        offband_frequency=7.0,
        pair_steps=(1, 2),
        pair_stride=2,
    )

    moving = evidence["energy"][30:66, 35:94]
    border = np.concatenate([evidence["energy"][:15].ravel(), evidence["energy"][-15:].ravel()])
    assert np.median(moving) > np.percentile(border, 95)
    assert np.mean(evidence["valid_fraction"][30:66, 35:94]) > 0.5


def test_static_exposure_flicker_does_not_create_flow():
    rng = np.random.default_rng(3)
    base = rng.integers(0, 256, (64, 64), dtype=np.uint8).astype(np.float32)
    times = np.arange(20) / 20.0
    frames = [np.clip(base + 8 * np.sin(2 * np.pi * 4 * time), 0, 255) for time in times]

    evidence = compute_flow_evidence(frames, times, 4.0, pair_stride=2)

    assert np.percentile(evidence["energy"], 99) < 0.05
    assert np.percentile(evidence["target"], 99) < 0.05


def test_roi_safety_margin_covers_motion_envelope():
    prior = np.zeros((96, 128), dtype=np.float32)
    prior[35:61, 45:76] = 1.0
    energy = prior.copy()
    target = prior.copy()
    valid = np.ones_like(prior)

    roi = construct_roi(prior, energy, target, valid, native_scale=1.0, safety_px=8)

    assert roi[43:53, 37:84].all()
    assert roi[27:69, 50:71].all()
    assert roi[10, 10] == 0
    assert roi[48, 37] == 1
    assert roi[48, 83] == 1


def test_blend_mask_is_solid_inside_and_feathered_outside():
    roi = np.zeros((41, 41), dtype=np.uint8)
    roi[12:29, 12:29] = 1

    blend = make_blend_mask(roi, feather_px=4)

    assert blend[20, 20] == 1
    assert blend[0, 0] == 0
    assert 0 < blend[20, 10] < 1
    assert np.all((blend >= 0) & (blend <= 1))



def test_native_refinement_closes_open_and_enclosed_holes_additively():
    roi = np.zeros((101, 101), dtype=np.uint8)
    roi[10:91, 10:91] = 1
    roi[30:45, 35:60] = 0
    roi[60:72, 55:91] = 0

    refined = refine_roi(roi, closing_radius_px=12)

    assert refined[37, 45] == 1
    assert refined[65, 70] == 1
    assert np.all(refined[roi == 1] == 1)
    assert refined[0, 0] == 0



def test_convex_hull_fills_large_concave_chunk_additively():
    roi = np.zeros((101, 101), dtype=np.uint8)
    roi[10:91, 10:35] = 1
    roi[10:91, 66:91] = 1
    roi[10:35, 10:91] = 1

    refined = convex_hull_roi(roi)

    assert refined[55, 50] == 1
    assert np.all(refined[roi == 1] == 1)
    assert refined[0, 0] == 0
