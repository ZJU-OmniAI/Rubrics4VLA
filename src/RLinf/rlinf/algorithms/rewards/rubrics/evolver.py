"""Legacy import path for model.evolver."""

import sys

from model import evolver as _implementation


def __getattr__(name):
    return getattr(_implementation, name)


# Share module state with callers that patch the original import path.
sys.modules[__name__] = _implementation
