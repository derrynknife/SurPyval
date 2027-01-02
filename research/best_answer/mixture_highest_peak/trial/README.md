# A first trial: no two-Weibull mixture beats the best peak found

A quick trial, not read by anybody and not part of the package.

`bb.c` bounds the log-likelihood of a mixture of two Weibulls on exact failures over boxes of the four parameters (log scale `a` and shape `b` of each part) for every weight, and halves the boxes until each bound is no more than `eps` above the value given.

With `y` the log of an age and `c = a b`, the log of a part's density is `log b + z - exp(z)`, `z = b y - c`: concave in `(b, c)`, so below its tangent plane. The box is a trapezium in `(b, c)`. With the planes in place of the logs the sum over the units is convex in the two parts' `(b, c)`, so it is highest at one of the 16 corners. For the weight: for any positive `m_i`, `sum log f_i <= sum log m_i - N + max(sum q1_i / m_i, sum q2_i / m_i)`.

Build: `gcc -O3 -march=native -fno-math-errno -shared -fPIC bb.c -o bb.so -lm`. Then `run.py 80 50 0.1 2e6`, `more.py`, `hard.py 0`, `hard.py 1`.

Shapes up to 50, `eps` 0.1: done in 1.3 to 2.3 million boxes, 2 to 19 seconds, on 80, 20, 40, 40 and 50 failures. Not done on 10 failures, where a part shrunk onto one failure is higher than the best peak at shapes below 50 already, nor for shapes up to 1,000 within 4 million boxes. Asked with a value 0.5 too low it does not finish, as it should.

Rounding is not allowed for.
