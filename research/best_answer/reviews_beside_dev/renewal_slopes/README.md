# The bounds of the repair models' parameters with the likelihood's slopes

Run from the folder above a folder `rs` that holds these scripts. `run.py OUT PART OF N` gives
every bound of random fits, `cmp.py` compares `rs/rs.*.jl` with `rs/rsb.*.jl`, and `slopes.py`
has the slopes beside differences, near and far from the fit.

`prof.py J ...` has the profile about the ends that differ (samples 65, 89, 104, 125, 145, 205 and 234;
2050 is the upper end of `beta` of 205).
