import numpy as np
import pytest
from skimage import data
import cv2

from similarity import DUPLICATE_THRESHOLD, compare_images, mse_score, phash_score
from similarity.pipeline import FALLBACK_CAP, draw_matches, draw_overlay
from similarity.preprocessing import decode_image
from evaluation.make_dataset import crop, jpeg, rotate, scale


@pytest.fixture(scope="module")
def astronaut():
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)


@pytest.fixture(scope="module")
def coffee():
    return cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2BGR)


def test_identical_scores_high(astronaut):
    res = compare_images(astronaut, astronaut)
    assert res.aligned
    assert res.score > 90


@pytest.mark.parametrize("fn", [
    lambda im: rotate(im, 25),
    lambda im: scale(im, 0.5),
    lambda im: crop(im, 0.7),
    lambda im: jpeg(im, 20),
])
def test_transformed_copy_is_similar(astronaut, fn):
    res = compare_images(astronaut, fn(astronaut))
    assert res.aligned
    assert res.score >= DUPLICATE_THRESHOLD


def test_unrelated_scores_low(astronaut, coffee):
    res = compare_images(astronaut, coffee)
    assert res.score < 20


def test_fallback_on_blank_image(astronaut):
    blank = np.full_like(astronaut, 128)
    res = compare_images(astronaut, blank)
    assert not res.aligned
    assert res.score <= 20


def test_baselines_range(astronaut, coffee):
    for f in (mse_score, phash_score):
        assert 0 <= f(astronaut, coffee) <= 100
        assert f(astronaut, astronaut) == pytest.approx(100)


def test_low_texture_image_is_still_aligned():
    clock = cv2.cvtColor(data.clock(), cv2.COLOR_GRAY2BGR)
    res = compare_images(clock, rotate(clock, 25))
    assert res.aligned
    assert res.score >= DUPLICATE_THRESHOLD


def test_identical_flat_images_score_100():
    blank = np.full((120, 160, 3), 200, np.uint8)
    assert compare_images(blank, blank.copy()).score == 100


def test_fallback_can_never_reach_the_duplicate_threshold():
    assert FALLBACK_CAP < DUPLICATE_THRESHOLD


@pytest.mark.parametrize("payload", [b"", b"this is not an image"])
def test_bad_upload_raises_value_error(payload):
    with pytest.raises(ValueError):
        decode_image(payload)


def test_visualisations(astronaut, coffee):
    good = compare_images(astronaut, rotate(astronaut, 25))
    assert draw_matches(good).ndim == 3
    assert draw_overlay(good).shape == good.img_a.shape
    assert draw_overlay(compare_images(astronaut, coffee)) is None


def test_black_corners_do_not_count_as_colour(astronaut):
    assert compare_images(astronaut, rotate(astronaut, 25)).hist_corr > 0.9
