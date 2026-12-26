# How a proof is written here

A fit is called proven on the strength of a written proof, never on the number
of samples tried. Samples look for mistakes, in the proof and in the code.

Each area has a page `docs/proofs/<area>.rst`, with `:orphan:` as its first line
until it is linked. The pattern is `docs/Proofs That a Fit Has a Solution.rst`.
Use its lemmas by name where they serve, and don't repeat them.

## Four statements for each model

1. **Existence.** The condition on the data under which there is a best answer,
   and the proof that there is none without it. Where only one side is proven,
   say "enough" and name the data left open.
2. **How many peaks.** The most that the measure can have on any data, as one
   of:
   - *one*, with the proof (concave in some coordinates, or a slope that
     changes sign once along a path that every peak lies on);
   - *at most k*, with the proof (for one free number: the sign changes of the
     slope, by Rolle, by the degree of a polynomial, or by total positivity);
   - *more than one, the most not known*, with data that have the peaks;
   - *no limit*, with a family of data whose number of peaks grows.

   Say how many of the peaks can be equally good.
3. **Convergence.** A climb reaches the best answer from any start. It follows
   where only one point has a slope of zero and the points as good as the start
   are a closed and bounded set. Where it is false, say so in one sentence.
4. **The fit in hand.** The ceiling over every parameter value that the code
   works out, as a theorem: what is bounded, on which regions, why the regions
   cover everything, and how rounding is bounded.

## Rules

- State every hypothesis. Name every case, above all each way to the edge of
  the parameter range.
- A reader can check each step with pencil and paper.
- A step that rests on a computation (a cover by boxes, enclosures) is marked as
  one, with what is enclosed and by what.
- A step that is believed and not proven is written as "not proven", in its
  place.
- The page does not mention samples. What only samples support is "open" in the
  record.
- Plain words, British spelling.

## Reading one

The mathematics first, by hand, step by step, with a verdict on it alone. Then
the code: does it do what the theorem says? Data are for the second question.

For the code, start without data. Put each line that computes a bound beside its
line in the theorem, and compare them factor by factor: the number of units, the
weights, the signs, which end of an interval. One ceiling had left out the number
of units. Hundreds of samples agreed with it, as the likelihood bends less than its
bound; writing the proof out beside the code showed it.

Help the reader: a file `theorem_to_code.md` in the area's folder, with one row for
each bound: the theorem's line, the function and line that compute it, and what
could differ (units, weights, signs, ends).

Test each bound by itself: take a region, take members inside it, and see that none
is above the bound. A fit that is right cannot show that a ceiling is wrong, so
samples of whole fits say little about it.

The same for each other statement that a proof leans on, above all "it only falls
from here on": test it alone. One such line was wrong, and a test of the ceiling and that
line together had passed.

## Is it the theorem's likelihood?

A theorem speaks of one likelihood: a law, a link, a set of rows, coefficients that
are free. A user can fit another one under the same name: a penalty, a custom link,
bounds on a coefficient, a value held fixed, weights that are not whole, a window,
an offset. A claim made from the data alone ("no best answer", "one peak") is then
about a model nobody fitted. So

- at the head of each function that makes a claim, ask for every hypothesis of its
  theorem; where one is not met the answer is "not known", never the theorem's;
- a law is known by its class and not by its name: a user's own `Weibull` with
  another density is another law (one shared function asks that for every model);
- the page names, for each theorem, which of these it allows;
- one test for each: a fit that breaks one hypothesis, and the claim is not made.

## The best law at an edge

"There is a best answer" is often shown by a member that is at least as good as
every edge. The edge's own height is then a ceiling, and a search on a grid gives
a floor: it can stop short, and a best answer is claimed where there is none. So

- "there is one" needs a height for each edge that is proven to be no lower than
  the truth: a formula, a concave search with its gap, or the boxes;
- "there is none" needs an edge that is higher than a ceiling over every member.

Where the edge has a formula, the two still need two numbers. An allowance for
rounding that raises the edge is safe for "there is one" and wrong for "there is
none": it refuses data that have a best answer. So one number that is surely not too
low, one that is surely not too high, and between them "not known". Test with a sample
a hair to each side, and with ages that are nearly equal and large.

## Rounding

- A fit may say "verified" on an allowance for rounding that is an estimate. The
  page says so once, in plain words. Where interval arithmetic gives the same
  number, it has the last word.
- A refusal, or "there is none", needs more: decided in fractions or in intervals,
  or with a margin far beyond any rounding. Close to the edge the answer is "not
  known".
