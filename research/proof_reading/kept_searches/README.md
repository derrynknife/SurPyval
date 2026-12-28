# Searches kept by the tests of the spellings (#2520)

`plantplug.py` is a pytest plugin (`-p plantplug`, with `PLANT` and `LOG` in
the environment) that plants a fault in one spelling of a likelihood-ratio
bound only. `tok.py` compares the tokens of two regions.

At c14f7c39b another likelihood is found in 32 of 54 cases; in the other 22
the search does not finish in the test's 20 s, before the change as after it.
