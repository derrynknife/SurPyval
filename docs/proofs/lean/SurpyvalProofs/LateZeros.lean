import SurpyvalProofs.LateEntry

/-!
# Zeros split off

Theorem 7 of `docs/proofs/weibull_direct_late.rst`. With *zero inflation* a unit has failed at the age 0 with the chance `f0`, and else follows a law: the chance to run beyond an age is `(1 - f0) S(x)`. The data are `z` zeros, and rows of failures at
known ages above 0 and units still running, watched from 0 or from a later age on. `ziChance` is their likelihood, and `lawChance` that of the law alone on the rows that are not zeros.

* `zeros_split`: the one is `f0 ^ z (1 - f0) ^ ns` times the other, `ns` the number of units watched from 0 that were not zeros;
* `zeros_best_iff`: so the best answers are `f0 = z / (z + ns)` with the best ones of the law on those rows, whatever the law is.

The likelihood is written as a product and not as a sum of logs, so that shares of 0 and 1, whose likelihood is 0, are among those that it is compared with.
-/

open Real

namespace Surpyval.LateZeros

/-- A law of ages: its chance to live longer than an age, and its density. -/
structure Law where
  S : ℝ → ℝ
  f : ℝ → ℝ
  S_nonneg : ∀ x, 0 ≤ S x
  f_nonneg : ∀ x, 0 ≤ f x
  start : S 0 = 1

/-- What is seen of a row that is a failure at a known age or a unit still running: the density, or the chance to live longer. -/
def Law.seen (F : Law) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => F.f x
  | .running x => F.S x
  | _ => 0

/-- What a row has by the law alone, given that the unit had lived to its entry. -/
noncomputable def Law.row (F : Law) (row : Row) : ℝ := F.seen row / F.S row.l

/-- The likelihood of the law alone. -/
noncomputable def lawChance (F : Law) (rows : List Row) : ℝ := (rows.map fun row => F.row row ^ row.n).prod

/-- What a row has with the share `f0` of zeros: all but the zeros follow the law. One watched from 0 is seen whatever happens, one that entered later only if it ran to then. -/
noncomputable def ziRow (F : Law) (f0 : ℝ) (row : Row) : ℝ :=
  if row.l = 0 then (1 - f0) * F.seen row else (1 - f0) * F.seen row / ((1 - f0) * F.S row.l)

/-- The likelihood with `z` zeros. -/
noncomputable def ziChance (F : Law) (f0 z : ℝ) (rows : List Row) : ℝ := f0 ^ z * (rows.map fun row => ziRow F f0 row ^ row.n).prod

/-- The units watched from 0. -/
noncomputable def fromZero (rows : List Row) : ℝ := (rows.map fun row => if row.l = 0 then row.n else 0).sum

lemma seen_nonneg (F : Law) (row : Row) : 0 ≤ F.seen row := by
  unfold Law.seen; split
  exacts [F.f_nonneg _, F.S_nonneg _, le_rfl]

lemma row_nonneg (F : Law) (row : Row) : 0 ≤ F.row row := div_nonneg (seen_nonneg F row) (F.S_nonneg _)

lemma lawChance_nonneg (F : Law) (rows : List Row) : 0 ≤ lawChance F rows := by
  refine List.prod_nonneg fun a ha => ?_
  obtain ⟨row, -, rfl⟩ := List.mem_map.mp ha
  exact rpow_nonneg (row_nonneg F row) _

lemma fromZero_nonneg {rows : List Row} (hn : ∀ row ∈ rows, 0 < row.n) : 0 ≤ fromZero rows := by
  refine List.sum_nonneg fun a ha => ?_
  obtain ⟨row, hr, rfl⟩ := List.mem_map.mp ha
  split_ifs
  exacts [(hn row hr).le, le_rfl]

/-- **Theorem 7, the split**, for a share below 1. -/
theorem zeros_split (F : Law) {f0 : ℝ} (h1 : f0 < 1) (z : ℝ) {rows : List Row} (hn : ∀ row ∈ rows, 0 < row.n) :
    ziChance F f0 z rows = f0 ^ z * (1 - f0) ^ fromZero rows * lawChance F rows := by
  have p : 0 < 1 - f0 := by linarith
  unfold ziChance
  rw [mul_assoc]; congr 1
  induction rows with
  | nil => simp [fromZero, lawChance]
  | cons row rows ih =>
    have ih := ih fun r hr => hn r (List.mem_cons_of_mem _ hr)
    have e1 : fromZero (row :: rows) = (if row.l = 0 then row.n else 0) + fromZero rows := by unfold fromZero; rw [List.map_cons, List.sum_cons]
    have e2 : lawChance F (row :: rows) = F.row row ^ row.n * lawChance F rows := by unfold lawChance; rw [List.map_cons, List.prod_cons]
    rw [List.map_cons, List.prod_cons, ih, e1, e2, rpow_add p]
    have key : ziRow F f0 row ^ row.n = (1 - f0) ^ (if row.l = 0 then row.n else 0) * F.row row ^ row.n := by
      unfold ziRow Law.row
      split_ifs with hl
      · rw [hl, F.start, div_one, mul_rpow p.le (seen_nonneg F row)]
      · rw [rpow_zero, one_mul, mul_div_mul_left _ _ p.ne']
    rw [key]; ring

/-- With a share of 1 the likelihood is 0, if some unit watched from 0 was no zero. -/
lemma all_zeros (F : Law) (z : ℝ) {rows : List Row} (hn : ∀ row ∈ rows, 0 < row.n) (hs : ∃ row ∈ rows, row.l = 0) : ziChance F 1 z rows = 0 := by
  obtain ⟨row, hr, hl⟩ := hs
  unfold ziChance
  rw [List.prod_eq_zero, mul_zero]
  refine List.mem_map.mpr ⟨row, hr, ?_⟩
  unfold ziRow
  rw [ite_eq_left hl, sub_self, zero_mul, zero_rpow (hn row hr).ne']

/-- `f ^ z (1 - f) ^ s` is highest at `z / (z + s)`, and there alone. -/
lemma share_best {z s : ℝ} (hz : 0 < z) (hs : 0 < s) {f : ℝ} (h0 : 0 ≤ f) (h1 : f ≤ 1) (hne : f ≠ z / (z + s)) :
    f ^ z * (1 - f) ^ s < (z / (z + s)) ^ z * (1 - z / (z + s)) ^ s := by
  have hN : 0 < z + s := by linarith
  have g0 : 0 < z / (z + s) := by positivity
  have g1 : 0 < 1 - z / (z + s) := by rw [one_sub_div hN.ne']; simp only [add_sub_cancel_left]; positivity
  have pos : 0 < (z / (z + s)) ^ z * (1 - z / (z + s)) ^ s := by positivity
  rcases h0.eq_or_lt with rfl | f0
  · rw [zero_rpow hz.ne', zero_mul]; exact pos
  rcases h1.eq_or_lt with rfl | f1
  · rw [sub_self, zero_rpow hs.ne', mul_zero]; exact pos
  have p1 : 0 < 1 - f := by linarith
  have s0 : 0 < s / (z + s) := div_pos hs hN
  -- the weighted mean of two logs is below the log of the mean
  have w : z / (z + s) + s / (z + s) = 1 := by field_simp
  have e1 : 1 - z / (z + s) = s / (z + s) := by linarith
  have hx : f / (z / (z + s)) ≠ (1 - f) / (s / (z + s)) := by
    intro he
    apply hne
    rw [div_eq_div_iff (by positivity) (by positivity)] at he
    field_simp at he
    rw [eq_div_iff hN.ne']; linarith
  have c := strictConcaveOn_log_Ioi.2 (show f / (z / (z + s)) ∈ Set.Ioi 0 from div_pos f0 g0) (show (1 - f) / (s / (z + s)) ∈ Set.Ioi 0 from div_pos p1 s0) hx g0
    s0 w
  simp only [smul_eq_mul] at c
  have e2 : z / (z + s) * (f / (z / (z + s))) + s / (z + s) * ((1 - f) / (s / (z + s))) = 1 := by field_simp; ring
  rw [e2, log_one, log_div f0.ne' g0.ne', log_div p1.ne' s0.ne'] at c
  rw [← log_lt_log_iff (mul_pos (rpow_pos_of_pos f0 z) (rpow_pos_of_pos p1 s)) pos, log_mul (rpow_pos_of_pos f0 z).ne' (rpow_pos_of_pos p1 s).ne', log_mul (rpow_pos_of_pos g0 z).ne' (rpow_pos_of_pos g1 s).ne', log_rpow f0, log_rpow p1, log_rpow g0, log_rpow g1, e1]
  have := mul_lt_mul_of_pos_left c hN
  field_simp at this ⊢
  linarith

/-- **Theorem 7.** `L` is a family of laws, with any parameters. Of `z` zeros and rows of which one at least was watched from 0, a share `f0` and a member `t` are a best answer exactly if `f0 = z / (z + ns)` and `t` is a best one on the rows that are no zeros. -/
theorem zeros_best_iff {Θ : Type*} (L : Θ → Law) {z : ℝ} (hz : 0 < z) {rows : List Row} (hn : ∀ row ∈ rows, 0 < row.n) (hs : ∃ row ∈ rows, row.l = 0)
    (some : ∃ t, 0 < lawChance (L t) rows) {f0 : ℝ} (h0 : 0 ≤ f0) (h1 : f0 ≤ 1) (t : Θ) :
    (∀ f0' t', 0 ≤ f0' → f0' ≤ 1 → ziChance (L t') f0' z rows ≤ ziChance (L t) f0 z rows) ↔
      f0 = z / (z + fromZero rows) ∧ ∀ t', lawChance (L t') rows ≤ lawChance (L t) rows := by
  have ns : 0 < fromZero rows := by
    obtain ⟨row, hr, hl⟩ := hs
    have : (if row.l = 0 then row.n else 0) ≤ fromZero rows := List.single_le_sum (fun a ha => by
      obtain ⟨r, hr, rfl⟩ := List.mem_map.mp ha
      split_ifs
      exacts [(hn r hr).le, le_rfl]) _ (List.mem_map_of_mem hr)
    rw [ite_eq_left hl] at this
    exact (hn row hr).trans_le this
  set s := fromZero rows
  set g := z / (z + s) with hg
  have g0 : 0 < g := by positivity
  have g1 : g < 1 := by rw [hg, div_lt_one (by positivity)]; linarith
  have top : 0 < g ^ z * (1 - g) ^ s := mul_pos (rpow_pos_of_pos g0 _) (rpow_pos_of_pos (by linarith) _)
  -- the split holds for a share of 1 as well: both are 0
  have split : ∀ (t : Θ) (f : ℝ), f ≤ 1 → ziChance (L t) f z rows = f ^ z * (1 - f) ^ s * lawChance (L t) rows := fun t f hf => by
    rcases hf.lt_or_eq with hf | rfl
    · exact zeros_split _ hf z hn
    · rw [all_zeros _ z hn hs, sub_self, zero_rpow ns.ne', mul_zero, zero_mul]
  have le : ∀ f, 0 ≤ f → f ≤ 1 → f ^ z * (1 - f) ^ s ≤ g ^ z * (1 - g) ^ s := fun f a b => by
    by_cases e : f = g
    · rw [e]
    · exact (share_best hz ns a b e).le
  constructor
  · intro best
    obtain ⟨t0, ht0⟩ := some
    have b0 := best g t0 g0.le g1.le
    rw [split t0 g g1.le, split t f0 h1] at b0
    have pt : 0 < lawChance (L t) rows := by
      by_contra hcon
      have : lawChance (L t) rows = 0 := le_antisymm (not_lt.mp hcon) (lawChance_nonneg _ _)
      rw [this, mul_zero] at b0
      exact absurd (mul_pos top ht0) (not_lt.mpr b0)
    have ef : f0 = g := by
      by_contra hne
      have b1 := best g t g0.le g1.le
      rw [split t g g1.le, split t f0 h1] at b1
      exact absurd (mul_lt_mul_of_pos_right (share_best hz ns h0 h1 hne) pt) (not_lt.mpr b1)
    refine ⟨ef, fun t' => ?_⟩
    have b2 := best g t' g0.le g1.le
    rw [split t' g g1.le, split t f0 h1, ef] at b2
    exact le_of_mul_le_mul_left b2 top
  · rintro ⟨rfl, best⟩ f' t' a b
    rw [split t' f' b, split t g g1.le]
    exact mul_le_mul (le f' a b) (best t') (lawChance_nonneg _ _) top.le

end Surpyval.LateZeros

#print axioms Surpyval.LateZeros.zeros_split
#print axioms Surpyval.LateZeros.zeros_best_iff
