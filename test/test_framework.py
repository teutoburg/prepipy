# -*- coding: utf-8 -*-
"""Tests for the Band, Frame and Picture classes."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.io import fits
from PIL import Image
from ruamel.yaml import YAML

from prepipy.framework import (Band, BandExistsError, FileTypeError, Frame,
                               JPEGPicture, Picture)

from .conftest import BANDS, SHAPE


def yaml_float(value):
    """Get value the way it comes out of a config file (float subclass)."""
    result = YAML().load(f"value: {value}")["value"]
    assert type(result) is not float
    return result


@pytest.fixture
def picture(images, header):
    pic = JPEGPicture("src")
    for name, wave in BANDS.items():
        pic.add_frame(images[name].copy(), Band(name, name, wave),
                      header.copy())
    return pic


class TestBand:
    def test_from_yaml_file(self, config_files):
        bands = list(Band.from_yaml_file(config_files[1]))
        assert [band.name for band in bands] == list(BANDS)
        assert bands[0].printname == "Band R"
        assert bands[0].wavelength == 3.
        assert bands[0].meta_set

    def test_use_bands_filters(self, config_files):
        bands = list(Band.from_yaml_file(config_files[1], ["Band_G"]))
        assert [band.name for band in bands] == ["G"]

    def test_minimal_band_has_placeholders(self):
        assert not Band("foo").meta_set


class TestFrame:
    @pytest.mark.parametrize("dtype, expected", [
        ("uint8", "float32"), ("int16", "float32"), (">i2", "float32"),
        ("uint16", "float32"), ("int32", "float64"), ("int64", "float64"),
        ("float32", "float32"), ("float64", "float64")])
    def test_image_is_float(self, dtype, expected):
        data = np.arange(100).reshape(10, 10).astype(dtype)
        frame = Frame(data, Band("foo"))
        assert frame.image.dtype == expected
        np.testing.assert_array_equal(frame.image, np.arange(100.).reshape(10, 10))

    def test_integer_input_not_modified(self):
        data = np.zeros((20, 20), dtype="int16")
        data[3, 3] = 1000
        frame = Frame(data, Band("foo"), clip=1)
        assert frame.image.max() < 1000
        assert data[3, 3] == 1000

    @pytest.mark.parametrize("nanmode, expected",
                             [("max", 3.), ("median", 2.)])
    def test_nans_replaced(self, nanmode, expected):
        data = np.array([[1., 2.], [3., np.nan]])
        frame = Frame(data, Band("foo"), clip=0, nanmode=nanmode)
        assert frame.image[1, 1] == expected

    @pytest.mark.parametrize("kwargs", [{"clip": -1}, {"nanmode": "bogus"}])
    def test_invalid_clip_options(self, kwargs):
        with pytest.raises(ValueError):
            Frame(np.ones((3, 3)), Band("foo"), **kwargs)

    def test_from_fits_reads_requested_hdu(self, tmp_path):
        fname = tmp_path / "multi.fits"
        fits.HDUList([fits.PrimaryHDU(np.full((5, 5), 1.)),
                      fits.ImageHDU(np.full((5, 5), 2.))]).writeto(fname)
        assert (Frame.from_fits(fname, Band("foo")).image == 1.).all()
        assert (Frame.from_fits(fname, Band("foo"), 1).image == 2.).all()

    def test_normalize(self, images):
        frame = Frame(images["R"], Band("R"))
        frame.normalize()
        assert frame.image.min() == 0.
        assert frame.image.max() == 1.

    def test_pixel_scale(self, images, header):
        frame = Frame(images["R"], Band("R"), header)
        assert frame.pixel_scale.to_value("arcsec") == pytest.approx(8.)

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_stiff_stretch_preserves_dtype(self, dtype):
        # numpy 2 promotes to float64 unless parameters are plain floats
        params = {"gamma": yaml_float(2.25), "a": yaml_float(3.),
                  "b": yaml_float(.05), "i_t": yaml_float(.001)}
        image = np.linspace(0, 1, 50, dtype=dtype)
        assert Frame.stiff_stretch(image).dtype == dtype
        assert Frame.stiff_stretch(image, "prepipy2").dtype == dtype
        assert Frame.stiff_stretch(image, **params).dtype == dtype

    def test_stiff_stretch_power_law(self):
        image = np.linspace(0, 1, 50)
        stretched = Frame.stiff_stretch(image, "power-law", gamma=2., a=1.,
                                        b=0., i_t=0.)
        np.testing.assert_allclose(stretched, np.sqrt(image))

    def test_stiff_stretch_invalid_mode(self):
        with pytest.raises(KeyError):
            Frame.stiff_stretch(np.ones(3), "bogus")

    def test_display_3d(self, images, monkeypatch):
        monkeypatch.setattr(plt, "show", lambda: None)
        Frame(images["R"], Band("R")).display_3d()
        assert plt.gca().name == "3d"
        plt.close("all")


class TestPicture:
    def test_duplicate_band_raises(self, picture, images):
        with pytest.raises(BandExistsError):
            picture.add_frame(images["R"], picture.bands[0])

    def test_only_fits_supported(self, tmp_path):
        with pytest.raises(FileTypeError):
            Picture().add_frame_from_file(tmp_path / "image.png", "foo")

    def test_from_cube(self):
        cube = np.arange(24).reshape(2, 3, 4)
        pic = Picture.from_cube(cube, ["a", "b"])
        assert [band.name for band in pic.bands] == ["a", "b"]
        np.testing.assert_array_equal(pic.cube, cube)

    def test_from_cube_invalid(self):
        with pytest.raises(TypeError):
            Picture.from_cube(np.ones((3, 3)))
        with pytest.raises(IndexError):
            Picture.from_cube(np.ones((2, 3, 3)), ["a"])

    def test_center(self, picture):
        assert picture.center == [SHAPE[1] // 2, SHAPE[0] // 2]
        # Center is 1 pixel (8 arcsec) off the reference pixel (1-based)
        assert picture.center_coords == pytest.approx((83.5, -5.38), abs=.003)


class TestRGB:
    def test_select_channels(self, picture):
        channels = picture.select_rgb_channels(["R", "G", "B"])
        assert [chnl.band.name for chnl in channels] == ["R", "G", "B"]
        # Default is to work on copies
        assert channels[0].image is not picture.frames[0].image

    @pytest.mark.parametrize("bands", [["R", "R", "G"], list("RGBXY")])
    def test_select_channels_invalid(self, picture, bands):
        with pytest.raises(ValueError):
            picture.select_rgb_channels(bands)

    def test_wrong_wavelength_order(self, picture):
        with pytest.raises(UserWarning):
            picture.select_rgb_channels(["B", "G", "R"])

    def test_processing_preserves_float32(self, picture):
        picture.select_rgb_channels(["R", "G", "B"])
        picture.stretch_rgb_channels("stiff", stiff_mode="prepipy2",
                                     grey_level=yaml_float(.3))
        picture.adjust_rgb(yaml_float(1.2), yaml_float(1.5))
        picture.equalize("mean", offset=yaml_float(.1), norm=True)
        for channel in picture.rgb_channels:
            assert channel.image.dtype.type is np.float32
            assert np.isfinite(channel.image).all()

    def test_rgb_cube(self, picture):
        picture.select_rgb_channels(["R", "G", "B"])
        cube = picture.get_rgb_cube()
        assert cube.shape == (3, *SHAPE)
        assert cube.max() == 1.
        cube = picture.get_rgb_cube("0-255", "xyc")
        assert cube.shape == (*SHAPE, 3)
        assert cube.dtype == np.uint8
        assert cube.max() == 255

    def test_save_pil(self, tmp_path, header):
        # Each channel is bright in a different corner (FITS: origin at bottom)
        pic = JPEGPicture("src")
        corners = {"R": np.s_[:16, :16], "G": np.s_[:16, -16:],
                   "B": np.s_[-16:, :16]}
        for band, corner in corners.items():
            data = np.zeros((48, 64), dtype="float32")
            data[corner] = 1.
            pic.add_frame(data, Band(band), header, clip=0)
        pic.select_rgb_channels(["R", "G", "B"])
        fname = tmp_path / "test.jpeg"
        pic.save_pil(fname, quality=95)

        with Image.open(fname) as img:
            assert img.format == "JPEG"
            assert img.mode == "RGB"
            assert img.size == (64, 48)
            assert b"CRVAL1" in img.info["comment"]
            # Image origin is at the top, so vertically flipped
            assert np.argmax(img.getpixel((4, 44))) == 0
            assert np.argmax(img.getpixel((60, 44))) == 1
            assert np.argmax(img.getpixel((4, 4))) == 2
            assert max(img.getpixel((60, 4))) < 10
