"""Reaction Context and Interpretable Template Evidence."""

__version__ = "1.0.2"


def __getattr__(name):
    if name == "Predictor":
        from .model import Predictor

        return Predictor
    raise AttributeError(name)
