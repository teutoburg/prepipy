# -*- coding: utf-8 -*-
"""Tests for reading and applying mask files."""

import numpy as np
import pytest

from prepipy.framework import Band, Frame
from prepipy.masking import get_mask

from .conftest import SHAPE

CIRCLE = """\
center:
  mode: {mode}
  type: circ
  coords:
    - [83.5, -5.38]
  size:
    angle: 80
    unit: arcsec
"""


@pytest.fixture
def frame(images, header):
    return Frame(images["R"], Band("R"), header)


@pytest.mark.parametrize("mode", ["limit", "exclude"])
def test_circle(tmp_path, frame, mode):
    fname = tmp_path / "mask.yml"
    fname.write_text(CIRCLE.format(mode=mode), "utf-8")
    mask = get_mask(fname, frame)
    assert mask.shape == SHAPE
    assert mask.dtype == bool
    # Radius of 80 arcsec is 10 pixels
    inside = mask if mode == "limit" else ~mask
    assert inside.sum() == pytest.approx(np.pi * 10**2, rel=.05)
