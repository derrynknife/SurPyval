import SurpyvalProofs.TruncatedFour

/-!
# The three lemmas of truncated.rst

**Lemmas 1, 2 and 3** of `docs/proofs/truncated.rst`, as they are said there: what a range or a failure at a known time can have of
its window. The first two are for any density; the third is for the members of the page's families. The other files have sharper
or handier forms of them (`loses_left`, `loses_right`, `Tame.beside`).
-/

open Real Set MeasureTheory

namespace Surpyval.TruncatedLemmas

open TruncatedDefinitions TruncatedRates TruncatedFour

/-- The times from `p` to `q`, both included. -/
def between (p q : EReal) : Set ℝ := {y | p ≤ y ∧ (y : EReal) ≤ q}

lemma measurable_between (p q : EReal) : MeasurableSet (between p q) :=
  (measurableSet_le measurable_const measurable_coe_real_ereal).inter (measurableSet_le measurable_coe_real_ereal measurable_const)

variable {f : ℝ → ℝ} {l r : EReal} {c rho : ℝ}

/-- **Lemma 1, part 1**, of truncated.rst. Where the log of a density falls by at least `rho` a unit after `c`, a range that starts at `p`, after `c`, has at
most the share `exp (-rho (p - c))` of its window. -/
theorem range_far_out (h0 : ∀ y, 0 ≤ f y) (hi : IntegrableOn f (between l r)) (hl : l ≤ c)
    (hf : ∀ x y : ℝ, c ≤ x → x ≤ y → (y : EReal) ≤ r → f y ≤ exp (-(rho * (y - x))) * f x) {p : ℝ} {q : EReal} (hp : c < p) (hq : q ≤ r) :
    ∫ y in between p q, f y ≤ exp (-(rho * (p - c))) * ∫ y in between l r, f y := by
  have mE := measurable_between p q
  have mF := measurable_between l r
  have hg : Integrable ((between l r).indicator f) := hi.integrable_indicator mF
  have hsub : between p q ⊆ between l r := fun y hy => ⟨hl.trans ((EReal.coe_le_coe_iff.mpr hp.le).trans hy.1), hy.2.trans hq⟩
  calc ∫ y in between p q, f y = ∫ y, (between p q).indicator f y := (integral_indicator mE).symm
    _ ≤ ∫ y, exp (-(rho * (p - c))) * (between l r).indicator f (y - (p - c)) := by
      refine integral_mono ((hi.mono_set hsub).integrable_indicator mE) ((hg.comp_sub_right (p - c)).const_mul _) fun y => ?_
      by_cases hy : y ∈ between p q
      · have h1 : p ≤ y := EReal.coe_le_coe_iff.mp hy.1
        have h2 : y - (p - c) ∈ between l r := ⟨hl.trans (EReal.coe_le_coe_iff.mpr (by linarith)), (EReal.coe_le_coe_iff.mpr (by linarith)).trans (hy.2.trans hq)⟩
        rw [indicator_of_mem hy, indicator_of_mem h2]
        have := hf (y - (p - c)) y (by linarith) (by linarith) (hy.2.trans hq)
        rwa [sub_sub_cancel] at this
      · rw [indicator_of_notMem hy]
        exact mul_nonneg (exp_pos _).le (indicator_nonneg (fun x _ => h0 x) _)
    _ = exp (-(rho * (p - c))) * ∫ y in between l r, f y := by
      rw [integral_const_mul, integral_sub_right_eq_self (fun y => (between l r).indicator f y), integral_indicator mF]

/-- **Lemma 2** of truncated.rst. If on a stretch of the length `delta` of the window the log of the density is at least that at `y` less `C`, the density at
`y` is at most `exp C / delta` times the chance of the window. -/
theorem beside_a_stretch (h0 : ∀ y, 0 ≤ f y) (hi : IntegrableOn f (between l r)) {u delta C y : ℝ} (hd : 0 < delta) (hs : Icc u (u + delta) ⊆ between l r)
    (hf : ∀ x ∈ Icc u (u + delta), exp (-C) * f y ≤ f x) : f y ≤ exp C / delta * ∫ x in between l r, f x := by
  have h1 : ∫ _ in Icc u (u + delta), exp (-C) * f y ≤ ∫ x in between l r, f x := by
    refine (setIntegral_mono_on (integrableOn_const (by simp)) (hi.mono_set hs) measurableSet_Icc hf).trans ?_
    exact setIntegral_mono_set hi (.of_forall h0) (.of_forall hs)
  rw [setIntegral_const, smul_eq_mul, volume_real_Icc_of_le (by linarith), add_sub_cancel_left] at h1
  have e : exp C * exp (-C) = 1 := by rw [← exp_add]; simp
  calc f y = exp C / delta * (delta * (exp (-C) * f y)) := by field_simp; linear_combination (-f y) * e
    _ ≤ _ := mul_le_mul_of_nonneg_left h1 (by positivity)

/-- **Lemma 1, part 2**, of truncated.rst: the same for a failure at the known time `p`. -/
theorem known_far_out (h0 : ∀ y, 0 ≤ f y) (hi : IntegrableOn f (between l r)) (hl : l ≤ c) (hr0 : 0 ≤ rho)
    (hf : ∀ x y : ℝ, c ≤ x → x ≤ y → (y : EReal) ≤ r → f y ≤ exp (-(rho * (y - x))) * f x) {p : ℝ} (hp : c < p) (hr : (p : EReal) ≤ r) :
    f p ≤ 2 / (p - c) * exp (-(rho * (p - c) / 2)) * ∫ y in between l r, f y := by
  have hd : 0 < (p - c) / 2 := by linarith
  have := beside_a_stretch (C := -(rho * (p - c) / 2)) (y := p) (u := c) h0 hi hd
    (fun x hx => ⟨hl.trans (EReal.coe_le_coe_iff.mpr hx.1), (EReal.coe_le_coe_iff.mpr (by linarith [hx.2])).trans hr⟩) fun x hx => by
      have h1 := hf x p hx.1 (by linarith [hx.2]) hr
      have h2 : exp (-(rho * (p - x))) ≤ exp (-(rho * (p - c) / 2)) := exp_le_exp.mpr (by nlinarith [hx.2])
      have h3 := h1.trans (mul_le_mul_of_nonneg_right h2 (h0 x))
      have e : exp (- -(rho * (p - c) / 2)) * exp (-(rho * (p - c) / 2)) = 1 := by rw [← exp_add]; simp
      calc _ ≤ exp (- -(rho * (p - c) / 2)) * (exp (-(rho * (p - c) / 2)) * f x) := by gcongr
        _ = f x := by linear_combination f x * e
  refine this.trans_eq ?_
  field_simp

/-- **Lemma 3** of truncated.rst. A failure at the known time `y`, at or after the mode (`0 ≤ a y + b`), in a window from `l`: its density over the chance of its window
is at most `K max (a, 1 / (y - l))`, `K` the density at the mode over the lesser of those at `-1` and `1`. Without a start of the window the
bound is `K a`. -/
theorem known_after_mode (F : Family) {a b y : ℝ} (ha : 0 < a) (hm : 0 ≤ a * y + b) {l r : EReal} (hl : l < y) (hr : (y : EReal) ≤ r) :
    F.law.dens a b y / F.law.chance a b l r ≤ F.law.f 0 / min (F.law.f (-1)) (F.law.f 1) * max a (if l = ⊥ then 0 else 1 / (y - l.toReal)) := by
  set L := F.law with hL
  have hT : Tame L := F.tame
  have w := L.chance_pos ha b (hl.trans_le hr)
  have p0 := L.pos 0
  have p1 := L.pos (-1)
  have pm : 0 < min (L.f (-1)) (L.f 1) := lt_min p1 (L.pos 1)
  -- the constant of the stretch against the page's
  have hK : 1 ≤ L.f 0 / min (L.f (-1)) (L.f 1) * min 1 (L.f (-1) / L.f 0) := by
    have h1 : min (L.f (-1)) (L.f 1) ≤ L.f 0 := (min_le_left _ _).trans (f_le_top hT _)
    rw [div_mul_eq_mul_div, le_div_iff₀ pm, one_mul, mul_min_of_nonneg _ _ p0.le]
    refine le_min (by rwa [mul_one]) ?_
    rw [mul_div_cancel₀ _ p0.ne']; exact min_le_left _ _
  rw [div_le_iff₀ w]
  -- a stretch before `y` of the length `t / a`
  have key : ∀ m : ℝ, 0 < m → a ≤ m → l ≤ ((y - 1 / m : ℝ) : EReal) → L.dens a b y ≤ L.f 0 / min (L.f (-1)) (L.f 1) * m * L.chance a b l r := fun m hm0 ham hlm => by
    have h1 := hT.beside_least (z := a * y + b) (t := a / m) hm (by positivity) ((div_le_one hm0).mpr ham)
    have h2 : L.F (a * y + b) - L.F (a * y + b - a / m) ≤ L.chance a b l r := by
      have h3 := (L.upTo_strictMono ha b).monotone hlm
      have h4 := (L.upTo_strictMono ha b).monotone hr
      rw [Law.upTo_coe, show a * (y - 1 / m) + b = a * y + b - a / m by ring] at h3
      rw [Law.upTo_coe] at h4
      unfold Law.chance; linarith
    have pf := L.pos (a * y + b)
    have hq : 0 < L.f 0 / min (L.f (-1)) (L.f 1) * m := by positivity
    calc L.dens a b y = 1 * L.dens a b y := (one_mul _).symm
      _ ≤ L.f 0 / min (L.f (-1)) (L.f 1) * min 1 (L.f (-1) / L.f 0) * L.dens a b y := mul_le_mul_of_nonneg_right hK (L.dens_pos ha b y).le
      _ = L.f 0 / min (L.f (-1)) (L.f 1) * m * (min 1 (L.f (-1) / L.f 0) * L.f (a * y + b) * (a / m)) := by unfold Law.dens; field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_left (h1.trans h2) hq.le
  induction l with
  | bot => simpa [max_eq_left ha.le] using key a ha le_rfl bot_le
  | top => exact absurd hl not_top_lt
  | coe l =>
    have hly := EReal.coe_lt_coe_iff.mp hl
    simp only [EReal.coe_ne_bot, ite_false, EReal.toReal_coe]
    have hm0 : 0 < max a (1 / (y - l)) := lt_max_of_lt_left ha
    refine key _ hm0 (le_max_left _ _) (EReal.coe_le_coe_iff.mpr ?_)
    have := one_div_le_one_div_of_le (by have : 0 < y - l := by linarith
                                         positivity) (le_max_right a (1 / (y - l)))
    rw [one_div_one_div] at this; linarith

end Surpyval.TruncatedLemmas

#print axioms Surpyval.TruncatedLemmas.range_far_out
#print axioms Surpyval.TruncatedLemmas.known_far_out
#print axioms Surpyval.TruncatedLemmas.beside_a_stretch
#print axioms Surpyval.TruncatedLemmas.known_after_mode
