import SurpyvalProofs.LateZeros

/-!
# A limited share, with all running units at one age

Theorem 8 (a), (b) and (c) of `docs/proofs/weibull_direct_late.rst`. A share `p` of the units can fail at all, with the chance `F(x) = 1 - S(x)` by the age `x`. There are failures at known ages up to `T`, `r` of them, and `m` units still running, all
at `T`. `shareChance` is the likelihood, `failedChance` that of the failures alone given that they failed by `T`, and `counts q = q ^ r (1 - q) ^ m`.

* `share_split` (a): the first is `counts (p F(T))` times the second;
* `share_best_iff` (a): at a given law the best share is `(r / N) / F(T)` if that is at most 1, and else 1, and no other;
* `share_from_failures` (b): if a law is the best one for the failures alone, and has `F(T) ≥ r / N`, it is the best answer, with that share;
* `share_below_one` (c): if the plain fit expects more failures by `T` than there were, a share below 1 is better than 1.
-/

open Real

namespace Surpyval.LateShare

open LateZeros

/-- The failures: their ages and weights. -/
abbrev Failures := List (ℝ × ℝ)

/-- `r` of the page. -/
noncomputable def number (D : Failures) : ℝ := (D.map Prod.snd).sum

/-- The chance to have failed by `T`. -/
def Law.by (F : Law) (T : ℝ) : ℝ := 1 - F.S T

/-- The likelihood with the share `p`: a failure at `x` has the density `p f(x)`, a unit running at `T` the chance `1 - p F(T)`. -/
noncomputable def shareChance (F : Law) (p : ℝ) (D : Failures) (T m : ℝ) : ℝ := (D.map fun d => (p * F.f d.1) ^ d.2).prod * (1 - p * Law.by F T) ^ m

/-- The likelihood of the failures alone, given that they failed by `T`. -/
noncomputable def failedChance (F : Law) (D : Failures) (T : ℝ) : ℝ := (D.map fun d => (F.f d.1 / Law.by F T) ^ d.2).prod

/-- `exp (B q)` of the page. -/
noncomputable def counts (r m q : ℝ) : ℝ := q ^ r * (1 - q) ^ m

variable {D : Failures} (hD : ∀ d ∈ D, 0 < d.2) {T m : ℝ}

lemma by_le_one (F : Law) (T : ℝ) : Law.by F T ≤ 1 := by unfold Law.by; linarith [F.S_nonneg T]

include hD in
/-- **Theorem 8 (a), the split.** -/
theorem share_split (F : Law) (hF : 0 < Law.by F T) {p : ℝ} (hp : 0 ≤ p) :
    shareChance F p D T m = counts (number D) m (p * Law.by F T) * failedChance F D T := by
  have key : (D.map fun d => (p * F.f d.1) ^ d.2).prod = (p * Law.by F T) ^ number D * failedChance F D T := by
    induction D with
    | nil => simp [number, failedChance]
    | cons d D ih =>
      have ih := ih fun d hd => hD d (List.mem_cons_of_mem _ hd)
      have hd := hD d List.mem_cons_self
      have q0 : 0 ≤ p * Law.by F T := mul_nonneg hp hF.le
      have nn : 0 ≤ number D := List.sum_nonneg fun a ha => by
        obtain ⟨d', hd', rfl⟩ := List.mem_map.mp ha
        exact (hD d' (List.mem_cons_of_mem _ hd')).le
      have e1 : number (d :: D) = d.2 + number D := by unfold number; rw [List.map_cons, List.sum_cons]
      have e2 : failedChance F (d :: D) T = (F.f d.1 / Law.by F T) ^ d.2 * failedChance F D T := by unfold failedChance; rw [List.map_cons, List.prod_cons]
      have e3 : p * F.f d.1 = p * Law.by F T * (F.f d.1 / Law.by F T) := by field_simp
      rw [List.map_cons, List.prod_cons, ih, e1, e2, rpow_add_of_nonneg q0 hd.le nn, e3, mul_rpow q0 (div_nonneg (F.f_nonneg _) hF.le)]
      ring
  unfold shareChance counts
  rw [key]; ring

lemma failedChance_nonneg (F : Law) (hF : 0 < Law.by F T) (D : Failures) : 0 ≤ failedChance F D T := by
  refine List.prod_nonneg fun a ha => ?_
  obtain ⟨d, -, rfl⟩ := List.mem_map.mp ha
  exact rpow_nonneg (div_nonneg (F.f_nonneg _) hF.le) _

variable {r : ℝ} (hr : 0 < r) (hm : 0 < m)

include hr hm

lemma counts_le {q : ℝ} (h0 : 0 ≤ q) (h1 : q ≤ 1) : counts r m q ≤ counts r m (r / (r + m)) := by
  by_cases e : q = r / (r + m)
  · rw [e]
  · exact (share_best hr hm h0 h1 e).le

/-- `counts` rises up to `r / N`. -/
lemma counts_rise {q q' : ℝ} (h0 : 0 ≤ q) (h : q < q') (h1 : q' ≤ r / (r + m)) : counts r m q < counts r m q' := by
  have hN : 0 < r + m := by linarith
  have g1 : r / (r + m) < 1 := by rw [div_lt_one hN]; linarith
  have q'0 : 0 < q' := h0.trans_lt h
  have pos' : 0 < counts r m q' := mul_pos (rpow_pos_of_pos q'0 _) (rpow_pos_of_pos (by linarith) _)
  rcases h0.eq_or_lt with rfl | q0
  · unfold counts at pos' ⊢; rw [zero_rpow hr.ne', zero_mul]; exact pos'
  rcases h1.eq_or_lt with rfl | h1
  · exact share_best hr hm q0.le (h.trans g1).le h.ne
  -- the log is strictly concave
  have conc : StrictConcaveOn ℝ (Set.Ioo (0:ℝ) 1) fun q => r * log q + m * log (1 - q) := by
    have c1 : StrictConcaveOn ℝ (Set.Ioo (0:ℝ) 1) fun q => r * log q := by
      refine ⟨convex_Ioo 0 1, fun x hx y hy hxy a b ha hb hab => ?_⟩
      have := strictConcaveOn_log_Ioi.2 (show x ∈ Set.Ioi 0 from hx.1) (show y ∈ Set.Ioi 0 from hy.1) hxy ha hb hab
      simp only [smul_eq_mul] at this ⊢
      nlinarith
    have c2 : ConcaveOn ℝ (Set.Ioo (0:ℝ) 1) fun q => m * log (1 - q) := by
      refine ⟨convex_Ioo 0 1, fun x hx y hy a b ha hb hab => ?_⟩
      have := strictConcaveOn_log_Ioi.concaveOn.2 (show 1 - x ∈ Set.Ioi 0 from sub_pos.mpr hx.2) (show 1 - y ∈ Set.Ioi 0 from sub_pos.mpr hy.2) ha hb hab
      simp only [smul_eq_mul] at this ⊢
      have e : a * (1 - x) + b * (1 - y) = 1 - (a * x + b * y) := by linear_combination hab
      rw [e] at this
      have := mul_le_mul_of_nonneg_left this hm.le
      linarith
    exact c1.add_concaveOn c2
  set g := r / (r + m) with hg
  have hq : q ∈ Set.Ioo (0:ℝ) 1 := ⟨q0, by linarith⟩
  have hgI : g ∈ Set.Ioo (0:ℝ) 1 := ⟨by linarith, g1⟩
  have w : 0 < g - q := by linarith
  have c := conc.2 hq hgI (by linarith : q ≠ g) (show 0 < (g - q') / (g - q) from div_pos (by linarith) w) (show 0 < (q' - q) / (g - q) from div_pos (by linarith) w) (by field_simp; ring)
  simp only [smul_eq_mul] at c
  have e : (g - q') / (g - q) * q + (q' - q) / (g - q) * g = q' := by field_simp; ring
  rw [e] at c
  have lg : ∀ q, 0 < q → q < 1 → log (counts r m q) = r * log q + m * log (1 - q) := fun q a b => by
    unfold counts; rw [log_mul (rpow_pos_of_pos a _).ne' (rpow_pos_of_pos (by linarith) _).ne', log_rpow a, log_rpow (by linarith)]
  have posq : 0 < counts r m q := mul_pos (rpow_pos_of_pos q0 _) (rpow_pos_of_pos (by linarith) _)
  have top := log_le_log posq (counts_le hr hm q0.le (by linarith : q ≤ 1))
  rw [← hg, lg q q0 (by linarith), lg g hgI.1 hgI.2] at top
  rw [← log_lt_log_iff posq pos', lg q q0 (by linarith), lg q' q'0 (by linarith)]
  have k := mul_le_mul_of_nonneg_left top (show 0 ≤ (q' - q) / (g - q) from div_nonneg (by linarith) w.le)
  have k2 : (g - q') / (g - q) + (q' - q) / (g - q) = 1 := by field_simp; ring
  have k3 : (g - q') / (g - q) * (r * log q + m * log (1 - q)) + (q' - q) / (g - q) * (r * log q + m * log (1 - q)) = r * log q + m * log (1 - q) := by rw [← add_mul, k2, one_mul]
  linarith

omit hr
include hD

/-- **Theorem 8 (a), the best share** of a given law: `(r / N) / F(T)`, or 1 if that is more. -/
theorem share_best_iff (F : Law) (hF : 0 < Law.by F T) (hr : 0 < number D) (some : 0 < failedChance F D T) {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    (∀ p', 0 ≤ p' → p' ≤ 1 → shareChance F p' D T m ≤ shareChance F p D T m) ↔ p = min (number D / (number D + m) / Law.by F T) 1 := by
  set r := number D
  set g := r / (r + m)
  set B := Law.by F T with hB
  have g0 : 0 < g := by positivity
  have B1 : B ≤ 1 := by_le_one F T
  have eq : ∀ p', 0 ≤ p' → shareChance F p' D T m = counts r m (p' * B) * failedChance F D T := fun p' hp' => share_split hD F hF hp'
  -- a share that is not that one is worse
  have worse : ∀ p', 0 ≤ p' → p' ≤ 1 → p' ≠ min (g / B) 1 → counts r m (p' * B) < counts r m (min (g / B) 1 * B) := fun p' a b hne => by
    rcases le_total (g / B) 1 with hle | hle
    · rw [min_eq_left hle] at hne ⊢
      rw [div_mul_cancel₀ _ hF.ne']
      refine share_best hr hm (mul_nonneg a hF.le) (by nlinarith) fun e => hne ?_
      rw [eq_div_iff hF.ne']; exact e
    · rw [min_eq_right hle] at hne ⊢
      have : B ≤ g := by rwa [one_le_div hF] at hle
      exact counts_rise hr hm (mul_nonneg a hF.le) (mul_lt_mul_of_pos_right (lt_of_le_of_ne b hne) hF) (by linarith)
  have m0 : 0 ≤ min (g / B) 1 := le_min (by positivity) zero_le_one
  constructor
  · intro best
    by_contra hne
    have b1 := best _ m0 (min_le_right _ _)
    rw [eq _ m0, eq p h0] at b1
    exact absurd (mul_lt_mul_of_pos_right (worse p h0 h1 hne) some) (not_lt.mpr b1)
  · rintro rfl p' a b
    rw [eq _ m0, eq p' a]
    by_cases e : p' = min (g / B) 1
    · rw [e]
    · exact mul_le_mul_of_nonneg_right (worse p' a b e).le some.le

variable {Θ : Type*} (L : Θ → Law) (hL : ∀ t, 0 < Law.by (L t) T)

include hL

/-- **Theorem 8 (b).** The best law of the failures alone, if it has `F(T) ≥ r / N`, is a best answer with the share `(r / N) / F(T)`. -/
theorem share_from_failures (hr : 0 < number D) {t : Θ} (best : ∀ t', failedChance (L t') D T ≤ failedChance (L t) D T)
    (hF : number D / (number D + m) ≤ Law.by (L t) T) {t' : Θ} {p' : ℝ} (h0 : 0 ≤ p') (h1 : p' ≤ 1) :
    shareChance (L t') p' D T m ≤ shareChance (L t) (number D / (number D + m) / Law.by (L t) T) D T m := by
  have g0 : 0 < number D / (number D + m) := by positivity
  rw [share_split hD (L t') (hL t') h0, share_split hD (L t) (hL t) (div_nonneg g0.le (hL t).le), div_mul_cancel₀ _ (hL t).ne']
  have q0 : 0 ≤ p' * Law.by (L t') T := mul_nonneg h0 (hL t').le
  have q1 : p' * Law.by (L t') T ≤ 1 := by nlinarith [by_le_one (L t') T, hL t']
  refine mul_le_mul (counts_le hr hm q0 q1) (best t') (failedChance_nonneg _ (hL t') _) ?_
  have : number D / (number D + m) ≤ 1 := by rw [div_le_one (by positivity)]; linarith
  exact mul_nonneg (rpow_nonneg g0.le _) (rpow_nonneg (by linarith) _)

/-- **Theorem 8 (c).** If a member, the plain fit for one, has `F(T) > r / N`, then with the same law the share `(r / N) / F(T)`, which is below 1, is more likely than the share 1. -/
theorem share_below_one (hr : 0 < number D) {t : Θ} (some : 0 < failedChance (L t) D T) (h6 : number D / (number D + m) < Law.by (L t) T) :
    number D / (number D + m) / Law.by (L t) T < 1 ∧ shareChance (L t) 1 D T m < shareChance (L t) (number D / (number D + m) / Law.by (L t) T) D T m := by
  have g0 : 0 < number D / (number D + m) := by positivity
  refine ⟨by rwa [div_lt_one (hL t)], ?_⟩
  rw [share_split hD (L t) (hL t) zero_le_one, share_split hD (L t) (hL t) (div_nonneg g0.le (hL t).le), div_mul_cancel₀ _ (hL t).ne', one_mul]
  exact mul_lt_mul_of_pos_right (share_best hr hm (hL t).le (by_le_one _ _) h6.ne') some

end Surpyval.LateShare

#print axioms Surpyval.LateShare.share_split
#print axioms Surpyval.LateShare.share_best_iff
#print axioms Surpyval.LateShare.share_from_failures
#print axioms Surpyval.LateShare.share_below_one
