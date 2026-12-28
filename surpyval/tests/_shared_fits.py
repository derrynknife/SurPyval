"""A fit made once for all that ask for the same one, within a test."""

import contextvars
import copy
import functools
import pickle
import warnings

import numpy as np


def _unset(var):
    """What the context variable gives where nothing has set it."""
    try:
        return contextvars.Context().run(var.get)
    except LookupError:
        return None


def _settings():
    """What a fit can depend on besides its arguments: the package's own
    settings (its context variables) and numpy's handling of errors; and the
    lists among the settings, in which a fit notes what it has to say."""
    values, lists = {"errors": np.geterr()}, {}
    for var, value in contextvars.copy_context().items():
        if var.name.startswith(("numpy", "decimal")):
            continue
        if value is _unset(var):
            # (one that a fit has set, and set back to what it is unless set)
            continue
        values[var.name] = value
        if isinstance(value, list):
            lists[var.name] = value
    return sorted(values.items()), lists


def _global_draws():
    name, words, *rest = np.random.get_state()
    return (name, words.tobytes(), *rest)


def once(fit):
    """``fit``, a function or a method, called once per exact set of
    arguments and settings: the same bytes when pickled. Where the arguments
    differ in any bit, or cannot be pickled, it is called.

    A repeated call gives what the first gave: the result, as a new object
    with the attributes the first had when it was made, or the same refusal;
    and the same warnings. A call that drew from numpy's global generator is
    not kept.

    It is for a test that compares two ways to one answer, whose question is
    whether both come to the same fit (from data in two spellings, or from a
    model and its restored copy) and not whether the same fit gives the same
    twice."""
    kept: dict = {}

    @functools.wraps(fit)
    def shared(*args, **kwargs):
        settings, lists = _settings()
        try:
            key = pickle.dumps((args, sorted(kwargs.items()), settings))
        except Exception:
            return fit(*args, **kwargs)
        if key not in kept:
            before = _global_draws()
            lengths = {name: len(noted) for name, noted in lists.items()}
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                try:
                    out, refusal = fit(*args, **kwargs), None
                except Exception as error:
                    out, refusal = None, error
            notes = {}
            for name, noted in lists.items():
                # (given with the answer, below)
                notes[name] = noted[lengths[name] :]
                del noted[lengths[name] :]
            answer = copy.copy(out), refusal, said, notes
            if _global_draws() == before:
                kept[key] = answer
        else:
            answer = kept[key]
        out, refusal, said, notes = answer
        for name, noted in lists.items():
            noted.extend(notes[name])
        for w in said:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        if refusal is not None:
            raise refusal.with_traceback(None)
        return copy.copy(out)

    return shared
