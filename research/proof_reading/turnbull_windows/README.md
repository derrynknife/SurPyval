# Review of the check for a few windows closed on both sides

Scripts behind the review of `Turnbull`'s `maximum_check()` for censored units
truncated on both sides. They want `PYTHONPATH` set to the checkout to look at.

- `data.py` writes the samples (`data.pkl`; the seed was fixed first).
- `fit.py WHICH OUT [check]` fits them; `cmp.py` compares the results `dev0`
  and `new0` of two checkouts.
- `probe.py SEED`, `probe2.py`: what must hold of the least masses, the limit
  of the boxes, what is said to exist, and the second order.
- `mut.py`, `mut2.py`: break the code in a copy (put its path in place of
  `CHECKOUT_TO_BREAK`) and run the tests, and the probes.
- `edge.py`, `rest.py`, `msg.py`: restored models, weights, messages.
- `t.py`: time, with the pieces, rows and boxes.
- Second look: `many.py` (a window for each unit), `why.py` (where a search
  ended), `peak.py` (is it another peak?), `part.py`, `sum2.py` (the answers).
- Third look: `mut3.py` breaks what was new in it.
