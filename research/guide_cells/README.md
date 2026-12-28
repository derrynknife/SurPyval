# The cells of the guide pages, with two versions

- `cells.py TREE OUT PAGE`: runs the `jupyter-execute` cells of `TREE/docs/PAGE`
  in one namespace, with `TREE` on `PYTHONPATH`, and writes what each prints,
  shows, draws, raises and says on stderr.
- `cmpcells.py OUT1 OUT2`: the cells whose words, first six digits, figures or
  warnings differ, and any stderr or error that the page does not mark.
