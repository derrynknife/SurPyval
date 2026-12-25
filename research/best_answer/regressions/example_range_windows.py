"""Part 7: part 2's example, which the slope leaves open, and the same units if the sixty-first had to fail by 90 to be known of"""
import time
import range_windows as rw
rows = [(1.5, 80, 1.5)]*20+[(33, None, 12)]*100+[(11, 30, 11), (61, 61, 1.5)]
for name, un in (("no window ends", [(s, e, l, None, 0) for s, e, l in rows]), ("the exact failure in a window that ends at 90", [(s, e, l, 90 if s == e else None, 0) for s, e, l in rows]), ("all who failed in windows that end at 90", [(s, e, l, None if e is None else 90, 0) for s, e, l in rows])):
    t = time.time(); print(name+":", rw.groups(un, True), "%.1f s" % (time.time()-t))
