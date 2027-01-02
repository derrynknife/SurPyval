import numpy as np
import numpy.typing as npt


def rank_adjust(
    t: npt.ArrayLike, c: npt.ArrayLike | None = None
) -> npt.NDArray:
    """
    Currently limited to only Mean Order Number
    Room to expand to:
    Modal Order Number, and
    Median Order Number
    Uses mean order statistic to conduct rank adjustment
    For further reading see:
    http://reliawiki.org/index.php/Parameter_Estimation
    Above reference provides excellent explanation of how this method is
    derived this function currently assumes good input

    Examples
    --------
    Times must be sorted. The censored items (``c == 1``) get no rank,
    and each failure after one is pushed up to its mean order number:

    >>> from surpyval.univariate.nonparametric.rank_adjust import rank_adjust
    >>> rank_adjust([1, 2, 3, 4, 5], [0, 1, 0, 0, 1])
    array([1.  ,  nan, 2.25, 3.5 ,  nan])
    """
    t = np.asarray(t)
    # Total items in test/population
    N = len(t)
    # Preallocate adjusted ranks array
    ranks = np.zeros(N)

    c = np.zeros(N) if c is None else np.asarray(c)

    # Rank adjustment for [right] censored data
    # PMON - "Previous Mean Order Number"
    # NIPBSS - "Number of Items Before Present Suspended Set"
    PMON: float = 0
    for i in range(0, N):
        if c[i] == 0:
            NIBPSS = N - i
            ranks[i] = PMON + (N + 1 - PMON) / (1 + NIBPSS)
            PMON = ranks[i]
        elif c[i] == 1:
            ranks[i] = np.nan
        else:
            # ERROR
            raise ValueError("Censoring flag must be 0 or 1 with rank_adjust")
    return ranks
