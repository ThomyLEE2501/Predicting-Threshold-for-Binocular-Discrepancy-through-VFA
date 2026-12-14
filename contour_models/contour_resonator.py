"""Two-factor resonator for a supplied gap with real signs or unit phasors."""
from dataclasses import dataclass

import numpy as np


TIE_TOLERANCE = 1e-8
MAX_ROUNDS = 8


def top(scores):
    """Keep every maximum within the same tolerance used for exhaustive scoring."""
    return tuple(np.flatnonzero(scores.max() - scores <= TIE_TOLERANCE).tolist())


@dataclass(frozen=True)
class State:
    destinations: tuple[int, ...]
    shapes: tuple[int, ...]


@dataclass(frozen=True)
class Recovery:
    status: str
    history: tuple[State, ...]

    @property
    def rounds(self):
        return len(self.history) - 1

    @property
    def choices(self):
        """A tie in each factor represents every combination of the retained values."""
        if self.status != "stable":
            return ()
        state = self.history[-1]
        return tuple((d, s) for d in state.destinations for s in state.shapes)


def recover(observation, destinations, shapes, max_rounds=MAX_ROUNDS):
    """Alternate unbinding with selection of the strongest dictionary matches.

    Multiplying by the conjugate removes a factor from a clean product.
    For signs this is identical to multiplying by the factor itself.
    For tied estimates, use the mean of their vectors, giving each equal weight.
    Each comparison has the same scale as a dot product with a unit-length product.
    """
    dtype = complex if any(np.iscomplexobj(a) for a in (observation, destinations, shapes)) else float
    observation = np.asarray(observation, dtype=dtype)
    if observation.ndim != 1 or not observation.size or not np.isfinite(observation).all():
        raise ValueError("Expected a finite, nonempty observation vector")
    if max_rounds < 1:
        raise ValueError("At least one round is required")
    destinations = np.asarray(destinations, dtype=dtype)
    shapes = np.asarray(shapes, dtype=dtype)
    for codes in (destinations, shapes):
        if (codes.ndim != 2 or not len(codes) or codes.shape[1] != observation.size
                or not np.allclose(abs(codes), 1., atol=1e-12, rtol=0)):
            raise ValueError("Each dictionary must have matching-length unit-magnitude entries")

    signal = observation / np.sqrt(observation.size)
    state = State(tuple(range(len(destinations))), tuple(range(len(shapes))))
    history = [state]
    for _ in range(max_rounds):
        shape = shapes[list(state.shapes)].mean(axis=0)
        tips = top((destinations.conj() @ (signal * shape.conj())).real)
        destination = destinations[list(tips)].mean(axis=0)
        bends = top((shapes.conj() @ (signal * destination.conj())).real)
        updated = State(tips, bends)
        history.append(updated)
        if updated == state:
            return Recovery("stable", tuple(history))
        if updated in history[:-1]:
            return Recovery("cycle", tuple(history))
        state = updated
    return Recovery("limit", tuple(history))
