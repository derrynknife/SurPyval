"""The suite's ``monkeypatch`` (``conftest.py``): a patch on an object that
every test shares leaves nothing behind."""

import pytest

import surpyval as sp
from surpyval.univariate.competing_risks._assembly import shares_evaluations


def test_a_patched_method_of_an_instance_is_taken_off_again(monkeypatch):
    own = dict(vars(sp.Gamma))
    model = sp.Gamma.from_params([3.0, 0.5])
    before = model.sf(2.0)
    assert shares_evaluations(model)
    monkeypatch.setattr(sp.Gamma, "sf", lambda x, *params: 0.25)
    assert sp.Gamma.sf(2.0, 3.0, 0.5) == 0.25
    monkeypatch.undo()
    # pytest's own leaves the bound method on the instance
    assert vars(sp.Gamma) == own
    assert model.sf(2.0) == before
    assert shares_evaluations(model)


def test_a_later_patch_of_the_class_reaches_the_instance(monkeypatch):
    """A test that made ``fit`` raise on the class failed after one that
    had patched ``sp.Weibull.fit``."""

    def fail(self, *args, **kwargs):
        raise ValueError("no fit today")

    with monkeypatch.context() as patch:
        patch.setattr(sp.Weibull, "fit", None)
        patch.setattr(sp.Weibull, "fit", fail)
        assert sp.Weibull.fit is fail
    assert "fit" not in vars(sp.Weibull)
    monkeypatch.setattr(type(sp.Weibull), "fit", fail)
    with pytest.raises(ValueError, match="no fit today"):
        sp.Weibull.fit([1, 2, 3])


def test_a_constant_of_the_class_is_taken_off_again(monkeypatch):
    own = dict(vars(sp.GeneralizedF))
    monkeypatch.setattr(sp.GeneralizedF, "_GG_EDGE_P", 0.5)
    assert sp.GeneralizedF._GG_EDGE_P == 0.5
    monkeypatch.undo()
    assert vars(sp.GeneralizedF) == own


def test_an_attribute_of_the_instance_is_put_back(monkeypatch):
    name = sp.Gamma.name
    monkeypatch.setattr(sp.Gamma, "name", "Other")
    assert sp.Gamma.name == "Other"
    monkeypatch.undo()
    assert sp.Gamma.name == name and "name" in vars(sp.Gamma)


def test_a_property_goes_through_its_setter(monkeypatch):
    class Dial:
        turned = 0

        @property
        def level(self):
            return self.turned

        @level.setter
        def level(self, value):
            self.turned = value

    dial = Dial()
    monkeypatch.setattr(dial, "level", 7)
    assert dial.turned == 7 and "level" not in vars(dial)
    monkeypatch.undo()
    assert dial.level == 0


def test_classes_modules_and_names_are_patched_as_pytest_does(monkeypatch):
    kind, fit_best = type(sp.Gamma), sp.fit_best
    sf = kind.sf
    monkeypatch.setattr(kind, "sf", None)
    monkeypatch.setattr(sp, "fit_best", None)
    monkeypatch.setattr("surpyval.Weibull", None)
    monkeypatch.setattr(sp.Gamma, "no_such_name", 1, raising=False)
    assert kind.sf is None and sp.fit_best is None and sp.Weibull is None
    monkeypatch.undo()
    assert kind.sf is sf and sp.fit_best is fit_best
    assert sp.Weibull is not None
    assert not hasattr(sp.Gamma, "no_such_name")
    with pytest.raises(AttributeError, match="no_such_name"):
        monkeypatch.setattr(sp.Gamma, "no_such_name", 1)
