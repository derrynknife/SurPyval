"""``surpyval.<name>`` for a name that is not there: the error says which
subpackage has it, if one does."""

import pytest

import surpyval


@pytest.mark.parametrize(
    "name, home",
    [
        ("Vine", "surpyval.multivariate"),
        ("SplineNHPP", "surpyval.recurrent"),
        ("logrank_design", "surpyval.test_planning"),
        ("load_lung", "surpyval.datasets"),
    ],
)
def test_a_name_from_a_subpackage_says_where_it_is(name, home):
    with pytest.raises(AttributeError, match=f"it is in {home} "):
        getattr(surpyval, name)


def test_an_import_of_one_says_so_too():
    with pytest.raises(ImportError, match="it is in surpyval.multivariate "):
        from surpyval import Vine  # noqa: F401


@pytest.mark.parametrize("name", ["Weibul", "Callable", "_private"])
def test_a_name_that_is_nowhere_says_so(name):
    with pytest.raises(AttributeError) as raised:
        getattr(surpyval, name)
    assert str(raised.value).endswith(f"has no attribute {name!r}")
