Trial of the search for the best Uniform on any rows (docs/proofs/uniform_any.rst). Not part of the package.

- `ref.py`: the log-likelihood worked out from the definition, and random rows.
- `t1.py`: that formula beside the package's own.
- `bb.py`: triangles in u = 1/(b - a), v = -a/(b - a), with a ceiling on each.
- `t2.py`: the search beside many random starts.

The ceilings hold. About half of the random samples are not finished after
60,000 triangles: near the best place the triangles do not go, and no use is
made yet of Theorem 9 there. The places at the edges and the limits (b without
end, a without end, a at the end of a window) are not tried on their own.
