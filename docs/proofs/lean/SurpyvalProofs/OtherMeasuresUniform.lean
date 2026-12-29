import SurpyvalProofs.DirectSpacingsFit
import SurpyvalProofs.RidgeConcave

/-!
# The Uniform by spacings

**Theorem 9** of `docs/proofs/other_measures.rst`, for failures alone. A member is `(a, b)` with `a` before the first and `b` after the last failure: with an end at a failure, or inside, the product of spacings is 0.

* `uniform_spacings_best`: with the range `r > 0` the one best answer reaches `r / (N - 1)` beyond the first and the last age.
* `uniform_spacings_none`, `uniform_spacings_line`: all failures at one age: none if there are two or more, and a line of them for one.
-/

open Real Set

namespace Surpyval.OtherMeasuresUniform

open DirectSpacingsFit

variable {d : Data}

/-- The distribution function and the density of a Uniform on `[a, b]`, at ages in it. -/
noncomputable def F (a b x : ℝ) : ℝ := (x - a) / (b - a)
noncomputable def f (a b _x : ℝ) : ℝ := 1 / (b - a)

/-- The number of failures. -/
def number (d : Data) : ℕ := ∑ j, d.n j

/-- The members under which the data are possible. -/
def Around (d : Data) : Set (ℝ × ℝ) := {p | p.1 < d.x 0 ∧ d.x (Fin.last d.k) < p.2}

lemma first_le_last (d : Data) : d.x 0 ≤ d.x (Fin.last d.k) := d.ordered.monotone (Fin.zero_le _)

/-- The measure: the room before and after, and the width once for each of `N + 1` terms. -/
lemma uniform_measure [IsEmpty d.C] {p : ℝ × ℝ} (hp : p ∈ Around d) :
    d.measure (F p.1 p.2) (f p.1 p.2) = log (d.x 0 - p.1) + log (p.2 - d.x (Fin.last d.k)) - (number d + 1) * log (p.2 - p.1) + ∑ j : Fin d.k, log (d.x j.succ - d.x j.castSucc) := by
  obtain ⟨h1, h2⟩ := hp
  have w : 0 < p.2 - p.1 := by linarith [first_le_last d]
  have e1 : ∀ j : Fin d.k, log (F p.1 p.2 (d.x j.succ) - F p.1 p.2 (d.x j.castSucc)) = log (d.x j.succ - d.x j.castSucc) - log (p.2 - p.1) := fun j => by
    have : 0 < d.x j.succ - d.x j.castSucc := sub_pos.2 (d.ordered Fin.castSucc_lt_succ)
    rw [← log_div this.ne' w.ne']; congr 1; unfold F; field_simp; ring
  have e2 : 1 - F p.1 p.2 (d.x (Fin.last d.k)) = (p.2 - d.x (Fin.last d.k)) / (p.2 - p.1) := by unfold F; field_simp; ring
  have e3 : ∑ j, ((d.n j : ℝ) - 1) = number d - (d.k + 1) := by
    rw [Finset.sum_sub_distrib, number]; simp
  unfold Data.measure
  rw [Finset.sum_congr rfl fun j _ => e1 j, e2, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  simp only [f, F, one_div, log_inv, ← Finset.sum_mul, e3, Finset.univ_eq_empty, Finset.sum_empty]
  rw [log_div (sub_pos.2 h1).ne' w.ne', log_div (sub_pos.2 h2).ne' w.ne']; ring

/-- Three shares of a width: two rooms and the range, with the weights 1, 1 and `M`. -/
lemma three_shares {p q r M : ℝ} (hp : 0 < p) (hq : 0 < q) (hr : 0 < r) (hM : 0 < M) :
    log p + log q - (M + 2) * log (r + p + q) ≤ 2 * log (r / M) - (M + 2) * log (r + r / M + r / M) ∧ (log p + log q - (M + 2) * log (r + p + q) = 2 * log (r / M) - (M + 2) * log (r + r / M + r / M) → p = r / M ∧ q = r / M) := by
  set w := r + p + q with hw
  have w0 : 0 < w := by positivity
  set m := r / M with hm
  have m0 : 0 < m := by positivity
  set W := r + m + m with hW
  have W0 : 0 < W := by positivity
  have eW : W = m * (M + 2) := by rw [hW, hm]; field_simp; ring
  have er : r = m * M := by rw [hm]; field_simp
  -- each share over the best one
  have a := log_le_sub_one_of_pos (show 0 < p * W / (w * m) by positivity)
  have b := log_le_sub_one_of_pos (show 0 < q * W / (w * m) by positivity)
  have c := log_le_sub_one_of_pos (show 0 < W / w by positivity)
  have split : ∀ {x : ℝ}, 0 < x → log (x * W / (w * m)) = log x + log W - (log w + log m) := fun hx => by rw [log_div (by positivity) (by positivity), log_mul hx.ne' W0.ne', log_mul w0.ne' m0.ne']
  rw [split hp] at a
  rw [split hq] at b
  rw [log_div W0.ne' w0.ne'] at c
  have c' := mul_le_mul_of_nonneg_left c hM.le
  have z : p * W / (w * m) - 1 + (q * W / (w * m) - 1) + M * (W / w - 1) = 0 := by
    have : p + q = w - m * M := by rw [← er, hw]; ring
    rw [eW]; field_simp; linear_combination (M + 2) * this
  refine ⟨by linarith, fun h => ?_⟩
  have eq1 : p * W / (w * m) = 1 := by
    by_contra hne
    have := log_lt_sub_one_of_pos (show 0 < p * W / (w * m) by positivity) hne
    rw [split hp] at this; linarith
  have eq2 : q * W / (w * m) = 1 := by
    by_contra hne
    have := log_lt_sub_one_of_pos (show 0 < q * W / (w * m) by positivity) hne
    rw [split hq] at this; linarith
  rw [div_eq_one_iff_eq (by positivity), eW] at eq1 eq2
  have e1 : p * (M + 2) = w := mul_right_cancel₀ m0.ne' (by linarith)
  have e2 : q * (M + 2) = w := mul_right_cancel₀ m0.ne' (by linarith)
  have hpq : p = q := mul_right_cancel₀ (show M + 2 ≠ 0 by positivity) (e1.trans e2.symm)
  have : p = m := by
    rw [hw, er, hpq] at e2
    rw [hpq]; exact mul_right_cancel₀ hM.ne' (by linarith)
  exact ⟨this, hpq ▸ this⟩

lemma number_ge (d : Data) : d.k + 1 ≤ number d := by
  have := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => d.some_failed j
  simpa [number] using this

/-- **Theorem 9** of other_measures.rst. For a Uniform on `N` failures alone, not all at one age, there is exactly one best answer by spacings: with the range `r` it reaches `r / (N - 1)` beyond the first and the last age. -/
theorem uniform_spacings_best [IsEmpty d.C] (h : 1 ≤ d.k) :
    let m := (d.x (Fin.last d.k) - d.x 0) / (number d - 1)
    let best : ℝ × ℝ := (d.x 0 - m, d.x (Fin.last d.k) + m)
    best ∈ Around d ∧ ∀ p ∈ Around d, p ≠ best → d.measure (F p.1 p.2) (f p.1 p.2) < d.measure (F best.1 best.2) (f best.1 best.2) := by
  intro m best
  have r0 : 0 < d.x (Fin.last d.k) - d.x 0 := sub_pos.2 (d.ordered (by rw [Fin.lt_def]; simp only [Fin.val_zero, Fin.val_last]; omega))
  have M0 : (0:ℝ) < number d - 1 := by
    have : ((1:ℕ):ℝ) < number d := by exact_mod_cast (show 1 < number d by have := number_ge d; omega)
    simpa using this
  have m0 : 0 < m := div_pos r0 M0
  have hb : best ∈ Around d := ⟨by simp only [best]; linarith, by simp only [best]; linarith⟩
  refine ⟨hb, fun p hp hne => ?_⟩
  obtain ⟨h1, h2⟩ := three_shares (sub_pos.2 hp.1) (sub_pos.2 hp.2) r0 M0
  rw [uniform_measure hp, uniform_measure hb]
  have e1 : d.x (Fin.last d.k) - d.x 0 + (d.x 0 - p.1) + (p.2 - d.x (Fin.last d.k)) = p.2 - p.1 := by ring
  have e2 : d.x (Fin.last d.k) - d.x 0 + m + m = best.2 - best.1 := by simp only [best]; ring
  have e3 : d.x 0 - best.1 = m := by simp only [best]; ring
  have e4 : best.2 - d.x (Fin.last d.k) = m := by simp only [best]; ring
  rw [e1, show (number d : ℝ) - 1 + 2 = number d + 1 by ring] at h1 h2
  change _ ≤ 2 * log m - (number d + 1) * log (d.x (Fin.last d.k) - d.x 0 + m + m) at h1
  change _ = 2 * log m - (number d + 1) * log (d.x (Fin.last d.k) - d.x 0 + m + m) → d.x 0 - p.1 = m ∧ p.2 - d.x (Fin.last d.k) = m at h2
  rw [e2] at h1 h2
  rw [e3, e4]
  have : log (d.x 0 - p.1) + log (p.2 - d.x (Fin.last d.k)) - (number d + 1) * log (p.2 - p.1) ≠ 2 * log m - (number d + 1) * log (best.2 - best.1) := fun h => hne (by
    obtain ⟨a, b⟩ := h2 h
    ext
    · simp only [best]; linarith
    · simp only [best]; linarith)
  have := lt_of_le_of_ne h1 this
  linarith

/-- After Theorem 9: with two or more failures, all at one age, there is no best Uniform. -/
theorem uniform_spacings_none [IsEmpty d.C] (h : d.k = 0) (hn : 2 ≤ d.n 0) : ¬∃ p, Highest (fun p : ℝ × ℝ => d.measure (F p.1 p.2) (f p.1 p.2)) (Around d) p := by
  rintro ⟨p, hp, hm⟩
  have hl : Fin.last d.k = 0 := by ext; simp [h]
  have hN : (2:ℝ) ≤ number d := by
    have : d.n 0 ≤ number d := Finset.single_le_sum (f := d.n) (fun _ _ => Nat.zero_le _) (Finset.mem_univ 0)
    exact_mod_cast hn.trans this
  obtain ⟨h1, h2⟩ := hp
  rw [hl] at h2
  -- both rooms halved
  set q : ℝ × ℝ := (d.x 0 - (d.x 0 - p.1) / 2, d.x 0 + (p.2 - d.x 0) / 2) with hq
  have hq' : q ∈ Around d := ⟨by simp only [hq]; linarith, by rw [hl]; simp only [hq]; linarith⟩
  have := hm q hq'
  simp only at this
  rw [uniform_measure hq', uniform_measure ⟨h1, by rw [hl]; exact h2⟩, hl] at this
  have e1 : d.x 0 - q.1 = (d.x 0 - p.1) / 2 := by simp only [hq]; ring
  have e2 : q.2 - d.x 0 = (p.2 - d.x 0) / 2 := by simp only [hq]; ring
  have e3 : q.2 - q.1 = (p.2 - p.1) / 2 := by simp only [hq]; ring
  rw [e1, e2, e3, log_div (by linarith) two_ne_zero, log_div (by linarith) two_ne_zero, log_div (by linarith) two_ne_zero] at this
  have l2 := log_pos one_lt_two
  nlinarith

/-- After Theorem 9: with one failure, at `x`, every member with as much room before `x` as after it is a best answer. -/
theorem uniform_spacings_line [IsEmpty d.C] (h : d.k = 0) (hn : d.n 0 = 1) {t : ℝ} (ht : 0 < t) : Highest (fun p : ℝ × ℝ => d.measure (F p.1 p.2) (f p.1 p.2)) (Around d) (d.x 0 - t, d.x 0 + t) := by
  have hl : Fin.last d.k = 0 := by ext; simp [h]
  have hN : number d = 1 := by
    unfold number
    rw [Finset.sum_eq_single 0 (fun j _ hj => absurd (by ext; have := j.2; simp only [Fin.val_zero]; omega) hj) (by simp), hn]
  have hin : ((d.x 0 - t, d.x 0 + t) : ℝ × ℝ) ∈ Around d := ⟨by simp only; linarith, by rw [hl]; simp only; linarith⟩
  refine ⟨hin, fun p hp => ?_⟩
  simp only
  rw [uniform_measure hp, uniform_measure hin, hl, hN]
  obtain ⟨h1, h2⟩ := hp
  rw [hl] at h2
  set a := d.x 0 - p.1
  set b := p.2 - d.x 0
  have a0 : 0 < a := sub_pos.2 h1
  have b0 : 0 < b := sub_pos.2 h2
  have e : p.2 - p.1 = a + b := by ring
  have key : log (4 * (a * b)) ≤ log ((a + b) ^ 2) := log_le_log (by positivity) (by nlinarith [sq_nonneg (a - b)])
  rw [log_mul (by norm_num) (by positivity), log_mul a0.ne' b0.ne', log_pow, show (4:ℝ) = 2 ^ 2 by norm_num, log_pow] at key
  have e2 : d.x 0 + t - (d.x 0 - t) = 2 * t := by ring
  rw [e, e2, show d.x 0 - (d.x 0 - t) = t by ring, show d.x 0 + t - d.x 0 = t by ring, log_mul two_ne_zero ht.ne']
  push_cast at key ⊢
  linarith

end Surpyval.OtherMeasuresUniform

#print axioms Surpyval.OtherMeasuresUniform.uniform_spacings_best
#print axioms Surpyval.OtherMeasuresUniform.uniform_spacings_none
#print axioms Surpyval.OtherMeasuresUniform.uniform_spacings_line
