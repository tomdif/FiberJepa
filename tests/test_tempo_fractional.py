import math

import pytest
import torch

from experiments.tempo.fractional import adjust, coverage, edges, sensor
from experiments.tempo.vision_audit import MODES, REPORT, audit
from experiments.transfer.records import read


def test_sensor_rejects_neutral_pixels_and_separates_blue():
    image = torch.tensor(
        [[[[220, 220, 220], [145, 163, 180], [30, 75, 200], [200, 209, 218]]]], dtype=torch.uint8
    )
    p, b = coverage(image)
    assert p[0, 0, 0] == b[0, 0, 0] == 0
    assert b[0, 0, 1] > 0.99 and p[0, 0, 1] == 0
    assert p[0, 0, 2] > 0.99 and b[0, 0, 2] < 0.02
    assert 0.49 < b[0, 0, 3] < 0.54
    assert (p + b <= 1).all()


def example():
    boxes = torch.tensor([1.0, 0.0, 0.0, -9.0, 24.0, 6.0, 0.0, 9.0, 6.0, 12.0, 0.0]).repeat(2, 1)
    y, x = torch.meshgrid(torch.arange(224) - 111.5, torch.arange(224) - 111.5, indexing="ij")
    top = (x.abs() < 24) & ((y + 9).abs() < 6)
    stem = (x.abs() < 6) & ((y - 9).abs() < 12)
    return boxes, (top | stem)[None].float().repeat(2, 1, 1)


def test_straight_side_slope_corrects_both_directions():
    boxes, mask = example()
    angle = math.radians(2)
    z = torch.tensor([37.0, 29.0, 111.5, 111.5, math.cos(angle), math.sin(angle)]).repeat(2, 1)
    z[1, 5] *= -1
    new = adjust(mask, z, edges(boxes))
    assert torch.equal(new[:, :4], z[:, :4])
    assert new[:, 5].abs().max() < 0.005
    empty = adjust(mask * 0, z, edges(boxes))
    torch.testing.assert_close(empty, z)


@pytest.mark.parametrize("name", MODES)
def test_reference_frame_and_batch_independence(name):
    geometry, mask = example()
    im = torch.full((*mask.shape, 3), 245, dtype=torch.uint8)
    im[mask.bool()] = torch.tensor([145, 163, 180], dtype=torch.uint8)
    im[:, 26:32, 34:40] = torch.tensor([30, 75, 200], dtype=torch.uint8)
    method = sensor("cpu", name)
    method.calibrate(im, geometry)
    ref = method(im)
    changed = im.clone()
    changed[1] = changed[1].roll(7, 1)
    probe = method(changed)
    assert torch.isfinite(probe).all()
    torch.testing.assert_close(probe[0], ref[0])
    torch.testing.assert_close(probe[:, 4:].norm(dim=1), torch.ones(2))
    assert abs(float(probe[1, 2] - probe[0, 2]) - 7) < 0.001


def test_optical_summary_detects_corruption():
    data = read(REPORT)
    audit(data)
    data["edge"]["all"]["measurements"]["finger_px"][0] += 0.01
    with pytest.raises(ValueError, match="pooled mean"):
        audit(data)
