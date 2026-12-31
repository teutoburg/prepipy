# -*- coding: utf-8 -*-
"""End-to-end tests running the rgbcombo command line script.

Note that ``main()`` logs any exception rather than raising it and returns an
exit code instead.
"""

import subprocess
import sys
from importlib.metadata import entry_points

import numpy as np
import pytest
from astropy.io import fits
from PIL import Image

from prepipy.framework import JPEGPicture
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

    def _run(*args, input_path=fits_dir, outname="output", use_config=True,
             exit_code=0):
        out = tmp_path / outname
        argv = ["rgbcombo", str(input_path), "src", "-o", str(out), *args]
        if use_config:
            argv += ["-c", str(config_files[0]), "-b", str(config_files[1])]
        monkeypatch.setattr(sys, "argv", argv)
        assert main() == exit_code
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


def test_without_wcs(run, tmp_path, fits_dir, images, capsys):
    run(outname="reference")
    for band, image in images.items():
        fits.writeto(fits_dir / f"src_{band}.fits", image, overwrite=True)
    assert set(run()) == JPEGS
    assert "assuming pixel alignment" in capsys.readouterr().out
    for name in JPEGS:
        with Image.open(tmp_path / "reference" / name) as expected:
            with Image.open(tmp_path / "output" / name) as actual:
                np.testing.assert_array_equal(actual, expected)


def test_missing_wcs_still_checks_known_scales(run, fits_dir, images, capsys):
    fits.writeto(fits_dir / "src_R.fits", images["R"], overwrite=True)
    fits.setval(fits_dir / "src_B.fits", "CDELT1", value=-16 / 3600)
    assert not run(exit_code=1)
    assert "distinct pixel scales" in capsys.readouterr().out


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


@pytest.fixture
def sky_mask(tmp_path):
    mask = tmp_path / "mask.yml"
    mask.write_text("center:\n  mode: limit\n  type: circ\n"
                    "  coords: [[83.5, -5.38]]\n"
                    "  size: {angle: 80, unit: arcsec}\n", "utf-8")
    return str(mask)


def test_masking(run, sky_mask):
    masked = run("--masking", sky_mask, outname="masked")
    assert set(masked) == JPEGS
    assert masked != run(outname="unmasked")


@pytest.mark.parametrize("option", ["-d", "--masking"])
def test_sky_options_require_wcs(run, fits_dir, images, capsys, option, sky_mask):
    fits.writeto(fits_dir / "src_R.fits", images["R"], overwrite=True)
    args = [option, sky_mask] if option == "--masking" else [option]
    assert not run(*args, exit_code=1)
    assert "require celestial WCS" in capsys.readouterr().out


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


def test_rgb_option_without_config_files(run):
    output = run("--rgb", "R", "--rgb", "G", "--rgb", "B", use_config=False)
    assert set(output) == {"src_img_RGB.jpeg"}


def test_config_without_optional_sections(run, config_files):
    config_files[0].write_text(
        "!Configurator\nuse_bands: [Band_R, Band_G, Band_B]\n"
        "combinations:\n  - [R, G, B]\n", "utf-8")
    assert set(run()) == {"src_img_RGB.jpeg"}


HTMLS = {"src_img_RGB.html", "src_img_GBX.html"}
STRETCHED = {f"{band}_stretched.fits" for band in "RGBX"}
PARTIAL = {f"{band}_partial.fits" for band in "RGBX"}


@pytest.mark.parametrize("option, args, expected", [
    ("description: True", (), JPEGS | HTMLS),
    ("description: yes", (), JPEGS | HTMLS),
    ("description: False", (), JPEGS),
    ("description: no", (), JPEGS),
    ("description: False", ("-d",), JPEGS | HTMLS),
    ("fits_dump: True", (), JPEGS | STRETCHED),
    ("fits_dump: True", ("-d",), JPEGS | STRETCHED | HTMLS),
    ("partial: True", (), PARTIAL)])
def test_general_options_from_config(run, config_files, option, args,
                                     expected):
    config = CONFIG_YML.format(hdu=0).replace("  hdu:", f"  {option}\n  hdu:")
    config_files[0].write_text(config, "utf-8")
    assert set(run(*args)) == expected


@pytest.mark.parametrize("option, args, called", [
    ("0", (), False), ("1", (), False), ("2", (), True), ("no", (), False),
    ("0", ("-mm",), True), ("2", ("-m",), False)])
def test_multiprocess_from_config(run, config_files, monkeypatch, option, args,
                                  called):
    calls = []
    original = JPEGPicture.add_fits_frames_mp

    def _spy(*args):
        calls.append(args)
        return original(*args)
    monkeypatch.setattr(JPEGPicture, "add_fits_frames_mp", _spy)

    config = CONFIG_YML.format(hdu=0).replace(
        "  hdu:", f"  multiprocess: {option}\n  hdu:")
    config_files[0].write_text(config, "utf-8")
    assert set(run(*args)) == JPEGS
    assert bool(calls) == called


@pytest.mark.parametrize("yes, no", [("True", "False"), ("yes", "no")])
def test_yes_no_in_config(run, config_files, yes, no):
    config = CONFIG_YML.format(hdu=0)
    config_files[0].write_text(config.replace("adjust: True", f"adjust: {yes}"),
                               "utf-8")
    adjusted = run(outname="adjusted")
    config_files[0].write_text(config.replace("adjust: True", f"adjust: {no}"),
                               "utf-8")
    not_adjusted = run(outname="not_adjusted")
    assert set(adjusted) == set(not_adjusted) == JPEGS
    assert adjusted != not_adjusted


@pytest.mark.parametrize("args", [(), ("-mm",), ("-p",)])
def test_no_input_files_fails(run, tmp_path, args):
    path = tmp_path / "empty"
    path.mkdir()
    assert not run(*args, input_path=path, exit_code=1)


def test_all_combinations_skipped_fails(run, fits_dir):
    (fits_dir / "src_B.fits").unlink()  # used in both combinations
    assert not run(exit_code=1)


def test_no_combinations_fails(run):
    assert not run(use_config=False, exit_code=1)


def test_unexpected_error_fails(run, fits_dir):
    (fits_dir / "src_R.fits").write_bytes(b"This is not a FITS file.")
    assert not run(exit_code=1)


def test_exit_code_of_script(tmp_path):
    """Check actual process, as main() only returns the exit code."""
    args = [sys.executable, "-m", "prepipy.rgbcombo", str(tmp_path), "src",
            "--rgb", "R", "-o", str(tmp_path / "output")]
    assert subprocess.run(args, cwd=tmp_path).returncode == 1
