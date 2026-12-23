# -*- coding: utf-8 -*-
"""Shared fixtures: small synthetic FITS images and matching config files."""

import matplotlib
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

matplotlib.use("Agg")

SHAPE = (40, 60)  # (ny, nx), deliberately not square
BANDS = {"R": 3., "G": 2., "B": 1., "X": .5}  # name: wavelength

BANDS_YML = "\n".join(
    f"Band_{name}:\n    name: {name}\n    inst: CAM\n    tele: SCOPE\n"
    f"    wave: {wave}" for name, wave in BANDS.items())

CONFIG_YML = """\
!Configurator
general: !GeneralConfigurator
  filenames: ${{image_name}}_${{band_name}}.fits
  hdu: {hdu}
process: !ProcessConfigurator
  grey_mode: normal
  rgb_adjust: True
  alpha: 1.2
  gamma_lum: 1.5
figures: !FiguresConfigurator
  figsize: [3, 5.6]
use_bands: [Band_R, Band_G, Band_B, Band_X]
combinations:
  - [R, G, B]
  - [G, B, X]
"""


@pytest.fixture
def header():
    """Header with a simple WCS, 8 arcsec per pixel."""
    coords = WCS(naxis=2)
    coords.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    coords.wcs.crval = [83.5, -5.38]
    coords.wcs.crpix = [SHAPE[1] / 2, SHAPE[0] / 2]
    coords.wcs.cdelt = [-8 / 3600, 8 / 3600]
    return coords.to_header()


@pytest.fixture
def images():
    """One float32 image per band: noisy sky plus a few Gaussian sources."""
    rng = np.random.default_rng(42)
    y, x = np.indices(SHAPE)
    result = {}
    for band in BANDS:
        image = rng.normal(10., 1., SHAPE)
        for _ in range(8):
            x_0, y_0 = rng.uniform(0, SHAPE[1]), rng.uniform(0, SHAPE[0])
            dist = (x - x_0)**2 + (y - y_0)**2
            image += rng.uniform(20, 200) * np.exp(-dist / rng.uniform(4, 40))
        result[band] = image.astype(np.float32)
    return result


@pytest.fixture
def fits_dir(tmp_path, images, header):
    """Folder containing one FITS file per band."""
    path = tmp_path / "input"
    path.mkdir()
    for band, image in images.items():
        fits.writeto(path / f"src_{band}.fits", image, header)
    return path


@pytest.fixture
def config_files(tmp_path):
    """Paths to main config and bands config files."""
    config, bands = tmp_path / "config.yml", tmp_path / "bands.yml"
    config.write_text(CONFIG_YML.format(hdu=0), "utf-8")
    bands.write_text(BANDS_YML, "utf-8")
    return config, bands
