"""What keeps a value and takes its slopes away, on the pytensor of PyMC 5.

There PyMC takes pytensor's own ``disconnected_grad`` and ``zero_grad`` off
again before it differentiates a model, and the slopes they were to hide come
back. (PyMC 6 leaves them on.) Imported only where it is needed: it imports
pytensor."""

from typing import Any

from pytensor.gradient import disconnected_type
from pytensor.scalar.basic import UnaryScalarOp, same_out
from pytensor.tensor.elemwise import Elemwise


class Still(UnaryScalarOp):
    """``x``, and no way back to it for a gradient. (JAX, which takes its
    own derivatives of the value, runs it as ``jnp.positive``, that is
    ``x``.)"""

    nfunc_spec = ("positive", 1, 1)

    def impl(self, x: Any) -> Any:
        return x

    def connection_pattern(self, node: Any) -> Any:
        return [[False]]

    def grad(self, inputs: Any, output_gradients: Any) -> Any:
        return [disconnected_type()]

    def c_code(
        self, node: Any, name: Any, inputs: Any, outputs: Any, sub: Any
    ) -> str:
        return f"{outputs[0]} = {inputs[0]};"


still = Elemwise(Still(same_out, name="still"))
