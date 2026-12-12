"""Level 1 — Unit tests: Abstract contracts.

Fast, isolated validation of base-class invariants.
"""
import pytest

from data.base.source import DataSource
from representation.base.builder import TransitionBuilder
from representation.base.extractor import GameExtractor
from representation.base.imputer import ImputationBuilder
from representation.base.models import TransitionModel
from simulation.base.engine import Simulator


def test_data_source_is_abstract():
    with pytest.raises(TypeError):
        DataSource()


def test_transition_builder_is_abstract():
    with pytest.raises(TypeError):
        TransitionBuilder()


def test_game_extractor_is_abstract():
    with pytest.raises(TypeError):
        GameExtractor()


def test_imputation_builder_is_abstract():
    with pytest.raises(TypeError):
        ImputationBuilder()


def test_transition_model_is_abstract():
    with pytest.raises(TypeError):
        TransitionModel("t", "g", "o")


def test_simulator_is_abstract():
    with pytest.raises(TypeError):
        Simulator()
