"""Eager dispatch calls this hook once after a native kernel returns its result."""
from contextvars import ContextVar

active = ContextVar("active_gradient_tape", default=None)


def record(op, args, result):
    tape = active.get()
    if tape is not None:
        watched = tuple(a in tape.tracked for a in args)
        if any(watched):
            tape.records.append((op, args, result, watched))
            tape.tracked.add(result)
