# -*- coding: utf-8 -*-
"""End-to-end tests running the rgbcombo command line script.

Note that ``main()`` logs any exception rather than raising it, so these tests
need to check for the expected output files.
"""

import sys
from importlib.metadata import entry_points

import numpy as np
import pytest
from astropy.io import fits
from PIL import Image

from prepipy.rgbcombo import main

from .conftest import CONFIG_YML, SHAPE

JPEGS = {"src_img_RGB.jpeg", "src_img_GBX.jpeg"}


@pytest.fixture
def run(tmp_path, fits_dir, config_files, monkeypatch):
    """Run rgbcombo, return dict of output file names and their content."""
    # Script creates a log folder and looks for config files in the CWD
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    def _run(*args, input_path=fits_dir, outname="output", use_config=True):
        out = tmp_path / outname
        argv = ["rgbcombo", str(input_path), "src", "-o", str(out), *args]
        if use_config:
            argv += ["-c", str(config_files[0]), "-b", str(config_files[1])]
        monkeypatch.setattr(sys, "argv", argv)
        main()
        return {path.name: path.read_bytes() for path in out.iterdir()}
    return _run


def test_entry_point():
    script, = entry_points(group="console_scripts", name="rgbcombo")
    assert script.load() is main


def test_default(run, tmp_path):
    assert set(run()) == JPEGS
    for name in JPEGS:
        with Image.open(tmp_path / "output" / name) as img:
            assert img.size == SHAPE[::-1]
            assert np.asarray(img).std() > 5  # not just a blank image


def test_description(run):
    output = run("-d")
    assert set(output) == JPEGS | {"src_img_RGB.html", "src_img_GBX.html"}
    html = output["src_img_RGB.html"].decode("utf-8")
    assert "8.0 arcsec" in html
    assert "Band R band at 3.0" in html


def test_fits_dump(run, tmp_path):
    dumps = {f"{band}_stretched.fits" for band in "RGBX"}
    assert set(run("-f")) == JPEGS | dumps
    for name in dumps:
        data = fits.getdata(tmp_path / "output" / name)
        assert data.shape == SHAPE
        assert data.dtype == ">f4"


def test_partial(run, tmp_path):
    names = {f"{band}_partial.fits" for band in "RGBX"}
    assert set(run("-p")) == names
    for name in names:
        data = fits.getdata(tmp_path / "output" / name)
        assert (data.min(), data.max()) == (0., 1.)


def test_masking(run, tmp_path):
    mask = tmp_path / "mask.yml"
    mask.write_text("center:\n  mode: limit\n  type: circ\n"
                    "  coords: [[83.5, -5.38]]\n"
                    "  size: {angle: 80, unit: arcsec}\n", "utf-8")
    masked = run("--masking", str(mask), outname="masked")
    assert set(masked) == JPEGS
    assert masked != run(outname="unmasked")


def test_integer_input(run, tmp_path, images, header):
    path = tmp_path / "integer"
    path.mkdir()
    for band, image in images.items():
        fits.writeto(path / f"src_{band}.fits", (image * 50).astype("int16"),
                     header)
    assert set(run(input_path=path)) == JPEGS


def test_multiprocessing_same_output(run):
    expected = run("-f", outname="sequential")
    assert set(expected) > JPEGS
    assert run("-f", "-mm", outname="parallel") == expected


@pytest.mark.parametrize("args", [(), ("-mm",)])
def test_configured_hdu_is_used(run, tmp_path, images, header, config_files,
                                args):
    expected = run("-p", outname="expected")
    assert len(expected) == 4
    path = tmp_path / "multi"
    path.mkdir()
    for band, image in images.items():
        fits.HDUList([fits.PrimaryHDU(image[::-1]),
                      fits.ImageHDU(image, header)]
                     ).writeto(path / f"src_{band}.fits")
    config_files[0].write_text(CONFIG_YML.format(hdu=1), "utf-8")
    output = run("-p", *args, input_path=path)
    assert set(output) == set(expected)
    for name, content in output.items():
        np.testing.assert_array_equal(
            fits.HDUList.fromstring(content)[0].data,
            fits.HDUList.fromstring(expected[name])[0].data)


@pytest.mark.parametrize("args", [(), ("-mm",)])
def test_missing_file_skips_combination(run, fits_dir, args):
    (fits_dir / "src_X.fits").unlink()
    assert set(run(*args)) == {"src_img_RGB.jpeg"}


@pytest.mark.xfail(strict=True, reason="Fallback for missing bands file is "
                   "never used, because Band.from_yaml_file is a generator.")
def test_rgb_option_without_config_files(run):
    output = run("--rgb", "R", "--rgb", "G", "--rgb", "B", use_config=False)
    assert set(output) == {"src_img_RGB.jpeg"}
