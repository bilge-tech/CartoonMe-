"""Filter application and undo history for a single uploaded photo."""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from utils.image_utils import validate_rgb


@dataclass
class Edit:
    name: str
    parameters: dict
    image: np.ndarray
    processing_seconds: float = 0.0
    starts_new_stack: bool = False


MAX_HISTORY = 25


@dataclass
class EditingSession:
    original: np.ndarray
    history: list[Edit] = field(default_factory=list)

    def __post_init__(self):
        validate_rgb(self.original)

    @classmethod
    def restore(cls, saved):
        """Rebind saved session data to the current classes after a code reload."""
        if type(saved) is cls and all(type(edit) is Edit for edit in saved.history):
            return saved

        history = [
            Edit(
                name=edit.name,
                parameters=edit.parameters,
                image=edit.image,
                processing_seconds=getattr(edit, "processing_seconds", 0.0),
                # Older sessions always applied filters in sequence.
                starts_new_stack=getattr(edit, "starts_new_stack", False),
            )
            for edit in saved.history
        ]
        return cls(saved.original, history)

    @property
    def current(self):
        return self.history[-1].image if self.history else self.original

    @property
    def applied_filters(self):
        """Return the steps that produced the current image."""
        for index in range(len(self.history) - 1, -1, -1):
            if self.history[index].starts_new_stack:
                return self.history[index:]
        return self.history

    def apply(self, selected_filter, parameters, *, stack=False):
        # Isolate session pixels even if a teammate's filter mutates its input.
        source = self.current if stack else self.original
        working = source.copy()
        started = perf_counter()
        result = selected_filter.apply(working, **parameters)
        elapsed = perf_counter() - started
        validate_rgb(result)
        if not result.flags.owndata:
            result = result.copy()
        self.history.append(Edit(
            selected_filter.metadata["name"], parameters.copy(), result, elapsed,
            starts_new_stack=not stack,
        ))
        if len(self.history) > MAX_HISTORY:
            del self.history[:-MAX_HISTORY]

    def undo(self):
        if self.history:
            self.history.pop()

    def reset(self):
        self.history.clear()
