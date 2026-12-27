"""The error of a method that a model has by name and cannot answer.

SurPyval refuses with a ``ValueError`` that says what to use instead
(principle 2). A method that a family shares and one of its models does not
carry (``hf`` of a point mass, ``phi`` of an additive model, ``diagnose`` of
a model with no checks yet) used to raise ``NotImplementedError``, which
``except ValueError`` does not catch.
"""


class NotAvailable(ValueError, NotImplementedError):
    """What was asked for is not available for this model. A ``ValueError``,
    as every refusal is, and a ``NotImplementedError``, which it was before,
    so that code that catches either still works.

    Examples
    --------
    >>> import surpyval as sp
    >>> try:
    ...     sp.ExactEventTime.from_params([3.0]).hf(2.0)
    ... except ValueError as error:
    ...     print(str(error).split(":")[0])
    ExactEventTime has no hazard rate
    """
