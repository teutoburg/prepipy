# -*- coding: utf-8 -*-
"""Tests for loading config files."""

import pytest

from prepipy.configuration import Configurator, ProcessConfigurator, yaml


@pytest.mark.parametrize("section", ["", "figures:\n", "process:\n",
                                     "use_bands:\n"])
def test_missing_or_empty_sections_use_defaults(section):
    config = yaml.load("!Configurator\n" + section + "combinations: [[a, b]]")
    assert config == Configurator(combinations=[["a", "b"]])


def test_partial_section():
    config = yaml.load("!Configurator\nprocess: !ProcessConfigurator\n"
                       "  alpha: 1.5\n  rgb_adjust: False\n")
    assert config.process == ProcessConfigurator(alpha=1.5)


def test_defaults_not_shared():
    first, second = yaml.load("!Configurator {}"), yaml.load("!Configurator {}")
    first.combinations.append(["a"])
    assert second.combinations == []
