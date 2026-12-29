import SurpyvalProofs.LargerFamiliesMomentsRest

/-!
Theorem 5 of larger_families.rst, one row that is a range: at the best ends with the slopes held, the densities at the ends are what the slopes say,
and Lemma 7 bounds the mean that Lemma 4 asks for.
-/

open Real Set MeasureTheory intervalIntegral Filter Topology
open Surpyval.LargerFamiliesNormalShape Surpyval.LargerFamiliesMoments Surpyval.LargerFamiliesMomentsRest Surpyval.LargerFamiliesMiddle
open Surpyval.LargerFamiliesStirling

namespace Surpyval.LargerFamiliesHeld

/-- What the rows are that are no failure at a known age. -/
inductive Kind where
  | running | failedBy | between

/-- The ends that such a range can have within `[-R, R]`; an open end is at `R` or at `-R`. -/
def Kind.ends (R : ℝ) : Kind → Set (ℝ × ℝ)
  | .running => {e | -R ≤ e.1 ∧ e.1 ≤ R ∧ e.2 = R}
  | .failedBy => {e | e.1 = -R ∧ -R ≤ e.2 ∧ e.2 ≤ R}
  | .between => {e | -R ≤ e.1 ∧ e.1 ≤ e.2 ∧ e.2 ≤ R}

/-- The larger of the bounds of Lemma 7 that the slopes `m` allow is at most `M`, at the shape `q`: as the program has them. -/
def Kind.Below (m : ℝ × ℝ) (q M : ℝ) : Kind → Prop
  | .running => boundC q ≤ M ∧ boundR (-m.1) q ≤ M
  | .failedBy => boundC q ≤ M ∧ m.2 * q < 1 ∧ boundL m.2 q ≤ M
  | .between => boundC q ≤ M ∧
      (m.1 + m.2 ≤ 0 → boundR (-m.1) q ≤ M ∨ q / m.2 < 1 ∧ ((-m.1 - m.2 + 1 / m.2) / (1 - q / m.2)) ^ 4 ≤ M) ∧
      (0 ≤ m.1 + m.2 → m.2 * q < 1 ∧ boundL m.2 q ≤ M ∨
        q * (m.2 - -m.1 + 1 / -m.1) < 1 ∧ (m.2 - -m.1 + 1 / -m.1) ^ 4 / (1 - q * (m.2 - -m.1 + 1 / -m.1)) ^ 2 ≤ M)

/-- The slopes have the signs they have: the chance of a range falls as it begins later, and rises as it ends later. -/
def Kind.Signs (m : ℝ × ℝ) : Kind → Prop
  | .running => m.1 < 0 ∧ m.2 = 0
  | .failedBy => m.1 = 0 ∧ 0 < m.2
  | .between => m.1 < 0 ∧ 0 < m.2

variable {Q q M R : ℝ} {m : ℝ × ℝ}

/-! ## The bounds rise with the shape -/

lemma boundC_mono (h0 : 0 < Q) (hq : Q ≤ q) (hq1 : q ≤ 1 / 4) : boundC Q ≤ boundC q := by
  have q0 : 0 < q := h0.trans_le hq
  have a1 : 0 < 1 - q ^ 2 := by nlinarith
  have a2 : 0 < 1 - 2 * q ^ 2 := by nlinarith
  have s : Q ^ 2 ≤ q ^ 2 := pow_le_pow_left₀ h0.le hq 2
  refine max_le_max (by gcongr) (div_le_div₀ (by positivity) (by gcongr) (by positivity) ?_)
  exact mul_le_mul (by linarith) (by linarith) a2.le (by linarith)

lemma boundR_mono {h : ℝ} (hh : 0 ≤ h) (h0 : 0 < Q) (hq : Q ≤ q) : boundR h Q ≤ boundR h q := by
  have q0 : 0 < q := h0.trans_le hq
  have b2 : bound2 h Q ≤ bound2 h q := by unfold bound2; gcongr
  have p2 : 0 ≤ bound2 h Q := by unfold bound2; positivity
  have b3 : bound3 h Q ≤ bound3 h q := by unfold bound3; gcongr
  have p3 : 0 ≤ bound3 h Q := by unfold bound3; positivity
  unfold boundR; gcongr

lemma boundL_mono {h : ℝ} (hh : 0 ≤ h) (h0 : 0 < Q) (hq : Q ≤ q) (hq1 : q ≤ 1 / 4) (hp : h * q < 1) : boundL h Q ≤ boundL h q := by
  have q0 : 0 < q := h0.trans_le hq
  have a1 : 0 < 1 - q ^ 2 := by nlinarith
  have a2 : 0 < 1 - 2 * q ^ 2 := by nlinarith
  have s : Q ^ 2 ≤ q ^ 2 := pow_le_pow_left₀ h0.le hq 2
  have hp' : h * Q ≤ h * q := mul_le_mul_of_nonneg_left hq hh
  have p0 : 0 < 1 - h * q := by linarith
  have p1 : 1 - h * q ≤ 1 - h * Q := by linarith
  have p2 : (1 - h * q) ^ 2 ≤ (1 - h * Q) ^ 2 := pow_le_pow_left₀ p0.le p1 2
  have d : (1 - q ^ 2) * (1 - 2 * q ^ 2) ≤ (1 - Q ^ 2) * (1 - 2 * Q ^ 2) := mul_le_mul (by linarith) (by linarith) a2.le (by linarith)
  have hQ' : 0 < 1 - h * Q := p0.trans_le p1
  have f1 : (3 + 2 * Q ^ 2) / ((1 - Q ^ 2) * (1 - 2 * Q ^ 2)) ≤ (3 + 2 * q ^ 2) / ((1 - q ^ 2) * (1 - 2 * q ^ 2)) :=
    div_le_div₀ (by positivity) (by linarith) (by positivity) d
  have f2 : h * Q / (1 - h * Q) ≤ h * q / (1 - h * q) := div_le_div₀ (by positivity) hp' p0 p1
  have f3 : h * Q / (1 - h * Q) ^ 2 ≤ h * q / (1 - h * q) ^ 2 := div_le_div₀ (by positivity) hp' (by positivity) p2
  have f4 : (h * Q + 3 * h ^ 2 + h ^ 4) / (1 - h * Q) ^ 2 ≤ (h * q + 3 * h ^ 2 + h ^ 4) / (1 - h * q) ^ 2 :=
    div_le_div₀ (by positivity) (by linarith) (by positivity) p2
  have n1 : 0 ≤ h * Q / (1 - h * Q) := by positivity
  have n2 : 0 ≤ h * Q / (1 - h * Q) ^ 2 := by positivity
  unfold boundL
  refine add_le_add (mul_le_mul f1 (by linarith) (by linarith) (by positivity)) f4

/-! ## The slopes at the best ends -/

lemma slope_left {G : ℝ → ℝ} {g x a : ℝ} (hd : HasDerivAt G g x) (ha : a < x) (h : ∀ s ∈ Ioo a x, G s ≤ G x) : 0 ≤ g := by
  have h1 := (hasDerivWithinAt_iff_tendsto_slope' (s := Iio x) (by simp)).1 hd.hasDerivWithinAt
  refine ge_of_tendsto h1 ?_
  filter_upwards [Ioo_mem_nhdsLT ha] with s hs
  rw [slope_def_field]
  exact div_nonneg_of_nonpos (by linarith [h s hs]) (by linarith [hs.2])

lemma slope_right {G : ℝ → ℝ} {g x b : ℝ} (hd : HasDerivAt G g x) (hb : x < b) (h : ∀ s ∈ Ioo x b, G s ≤ G x) : g ≤ 0 := by
  have h1 := (hasDerivWithinAt_iff_tendsto_slope' (s := Ioi x) (by simp)).1 hd.hasDerivWithinAt
  refine le_of_tendsto h1 ?_
  filter_upwards [Ioo_mem_nhdsGT hb] with s hs
  rw [slope_def_field]
  exact div_nonpos_of_nonpos_of_nonneg (by linarith [h s hs]) (by linarith [hs.1])

lemma deriv_end (hQ : 0 < Q) (e : ℝ × ℝ) : HasDerivAt (fun s => held fw m Q (e.1, s))
    ((gw Q e.2 - m.2 * ∫ t in e.1..e.2, gw Q t) * exp (-(m.1 * e.1 + m.2 * e.2))) e.2 := by
  have hg := gw_cont hQ.ne'
  have h1 : HasDerivAt (fun s => ∫ t in e.1..s, gw Q t) (gw Q e.2) e.2 := intervalIntegral.integral_hasDerivAt_right (ii hg _ _)
    hg.stronglyMeasurable.stronglyMeasurableAtFilter hg.continuousAt
  have h2 : HasDerivAt (fun s => exp (-(m.1 * e.1 + m.2 * s))) (exp (-(m.1 * e.1 + m.2 * e.2)) * -m.2) e.2 := by
    refine HasDerivAt.exp ?_
    have : HasDerivAt (fun s => m.1 * e.1 + m.2 * s) m.2 e.2 := by simpa using ((hasDerivAt_id e.2).const_mul m.2).const_add (m.1 * e.1)
    exact this.neg
  exact (h1.mul h2).congr_deriv (by ring)

lemma deriv_begin (hQ : 0 < Q) (e : ℝ × ℝ) : HasDerivAt (fun s => held fw m Q (s, e.2))
    ((-gw Q e.1 - m.1 * ∫ t in e.1..e.2, gw Q t) * exp (-(m.1 * e.1 + m.2 * e.2))) e.1 := by
  have hg := gw_cont hQ.ne'
  have h1 : HasDerivAt (fun s => ∫ t in s..e.2, gw Q t) (-gw Q e.1) e.1 := intervalIntegral.integral_hasDerivAt_left (ii hg _ _)
    hg.stronglyMeasurable.stronglyMeasurableAtFilter hg.continuousAt
  have h2 : HasDerivAt (fun s => exp (-(m.1 * s + m.2 * e.2))) (exp (-(m.1 * e.1 + m.2 * e.2)) * -m.1) e.1 := by
    refine HasDerivAt.exp ?_
    have : HasDerivAt (fun s => m.1 * s + m.2 * e.2) m.1 e.1 := by simpa using ((hasDerivAt_id e.1).const_mul m.1).add_const (m.2 * e.2)
    exact this.neg
  exact (h1.mul h2).congr_deriv (by ring)

/-- What the best ends say of the densities there. -/
lemma best_ends (hQ : 0 < Q) {k : Kind} {e : ℝ × ℝ} (he : e ∈ k.ends R) (hlt : e.1 < e.2)
    (hmax : ∀ e' ∈ k.ends R, held fw m Q e' ≤ held fw m Q e) :
    (k ≠ .failedBy → (-m.1 * (∫ t in e.1..e.2, gw Q t) ≤ gw Q e.1 ∧ (-R < e.1 → gw Q e.1 ≤ -m.1 * ∫ t in e.1..e.2, gw Q t))) ∧
      (k ≠ .running → (m.2 * (∫ t in e.1..e.2, gw Q t) ≤ gw Q e.2 ∧ (e.2 < R → gw Q e.2 ≤ m.2 * ∫ t in e.1..e.2, gw Q t))) := by
  have x0 := exp_pos (-(m.1 * e.1 + m.2 * e.2))
  have sg : ∀ {z : ℝ}, 0 ≤ z * exp (-(m.1 * e.1 + m.2 * e.2)) → 0 ≤ z := fun h => nonneg_of_mul_nonneg_left h x0
  have sg' : ∀ {z : ℝ}, z * exp (-(m.1 * e.1 + m.2 * e.2)) ≤ 0 → z ≤ 0 := fun h => by
    by_contra! hz; exact absurd (mul_pos hz x0) (not_lt.2 h)
  constructor
  · intro hk
    have mem : ∀ s, -R ≤ s → s < e.2 → (s, e.2) ∈ k.ends R := by
      intro s hs hs2
      cases k with
      | failedBy => exact absurd rfl hk
      | running => obtain ⟨-, -, h3⟩ := he; exact ⟨hs, by simp only; linarith, h3⟩
      | between => obtain ⟨-, -, h3⟩ := he; exact ⟨hs, hs2.le, h3⟩
    have hR : -R ≤ e.1 := by
      cases k with
      | failedBy => exact absurd rfl hk
      | running => exact he.1
      | between => exact he.1
    constructor
    · have := sg' (slope_right (deriv_begin (m := m) hQ e) hlt fun s hs => hmax _ (mem s (hR.trans hs.1.le) hs.2))
      linarith
    · intro h
      have := sg (slope_left (deriv_begin (m := m) hQ e) h fun s hs => hmax _ (mem s hs.1.le (hs.2.trans hlt)))
      linarith
  · intro hk
    have mem : ∀ s, s ≤ R → e.1 < s → (e.1, s) ∈ k.ends R := by
      intro s hs hs2
      cases k with
      | running => exact absurd rfl hk
      | failedBy => obtain ⟨h1, -, -⟩ := he; exact ⟨h1, by simp only; linarith, hs⟩
      | between => obtain ⟨h1, -, -⟩ := he; exact ⟨h1, hs2.le, hs⟩
    have hR : e.2 ≤ R := by
      cases k with
      | running => exact absurd rfl hk
      | failedBy => exact he.2.2
      | between => exact he.2.2
    constructor
    · have := sg (slope_left (deriv_end (m := m) hQ e) hlt fun s hs => hmax _ (mem s (hs.2.le.trans hR) hs.1))
      linarith
    · intro h
      have := sg' (slope_right (deriv_end (m := m) hQ e) h fun s hs => hmax _ (mem s hs.2.le (hlt.trans hs.1)))
      linarith

/-- **Lemma 7** as Theorem 5 uses it: at every shape up to `q ≤ 1/4`, at the best ends there with the slopes held, the mean is at most `M`. -/
theorem ggamma_held_fourth (hQ : 0 < Q) (hQq : Q ≤ q) (hq1 : q ≤ 1 / 4) (hR : 0 < R) {k : Kind} (hs : k.Signs m) (hM : k.Below m q M)
    {e : ℝ × ℝ} (he : e ∈ k.ends R) (hlt : e.1 < e.2) (hmax : ∀ e' ∈ k.ends R, held fw m Q e' ≤ held fw m Q e) :
    ∫ t in e.1..e.2, fourth Q t * gw Q t ≤ M * ∫ t in e.1..e.2, gw Q t := by
  have hQ1 : Q ≤ 1 / 4 := hQq.trans hq1
  have I0 := area_pos hQ.ne' hlt
  obtain ⟨b1, b2⟩ := best_ends hQ he hlt hmax
  have center : boundC q ≤ M → e.1 ≤ 0 → 0 ≤ e.2 → ∫ t in e.1..e.2, fourth Q t * gw Q t ≤ M * ∫ t in e.1..e.2, gw Q t := fun h h1 h2 =>
    (ggamma_fourth_about hQ hQ1 h1 h2).trans (mul_le_mul_of_nonneg_right ((boundC_mono hQ hQq hq1).trans h) I0.le)
  have right : m.1 < 0 → boundR (-m.1) q ≤ M → 0 ≤ e.1 → gw Q e.1 ≤ -m.1 * (∫ t in e.1..e.2, gw Q t) →
      ∫ t in e.1..e.2, fourth Q t * gw Q t ≤ M * ∫ t in e.1..e.2, gw Q t := fun hn h h1 h2 =>
    (ggamma_fourth_right hQ h1 hlt h2).trans (mul_le_mul_of_nonneg_right ((boundR_mono (by linarith) hQ hQq).trans h) I0.le)
  have left : 0 < m.2 → m.2 * q < 1 → boundL m.2 q ≤ M → e.2 ≤ 0 → gw Q e.2 ≤ m.2 * (∫ t in e.1..e.2, gw Q t) →
      ∫ t in e.1..e.2, fourth Q t * gw Q t ≤ M * ∫ t in e.1..e.2, gw Q t := fun hp h3 h h1 h2 =>
    (ggamma_fourth_left hQ hQ1 h1 hlt h2 (by nlinarith)).trans
      (mul_le_mul_of_nonneg_right ((boundL_mono hp.le hQ hQq hq1 h3).trans h) I0.le)
  cases k with
  | running =>
    obtain ⟨c1, c2⟩ := hM
    obtain ⟨-, -, e2⟩ := he
    rcases le_total e.1 0 with h | h
    · exact center c1 h (by rw [e2]; exact hR.le)
    · exact right hs.1 c2 h ((b1 (by simp)).2 (by linarith))
  | failedBy =>
    obtain ⟨c1, c2, c3⟩ := hM
    obtain ⟨e1, -, -⟩ := he
    rcases le_total 0 e.2 with h | h
    · exact center c1 (by rw [e1]; linarith) h
    · exact left hs.2 c2 c3 h ((b2 (by simp)).2 (by linarith))
  | between =>
    obtain ⟨c1, c2, c3⟩ := hM
    obtain ⟨n1, n2⟩ := hs
    obtain ⟨a1, a2⟩ := b1 (by simp)
    obtain ⟨a3, a4⟩ := b2 (by simp)
    rcases le_total 0 e.1 with h | h
    · -- to the right of 0
      have a2 := a2 (by linarith)
      have hsum : m.1 + m.2 ≤ 0 := by
        -- the density falls
        have hf : gw Q e.2 ≤ gw Q e.1 := by
          have : AntitoneOn (gw Q) (Ici 0) := antitoneOn_of_deriv_nonpos (convex_Ici 0) (gw_cont hQ.ne').continuousOn
            (fun t _ => (hasDeriv_gw hQ.ne' t).differentiableAt.differentiableWithinAt) fun t ht => by
              rw [(hasDeriv_gw hQ.ne' t).deriv]
              exact mul_nonpos_of_nonpos_of_nonneg ((lam_sign hQ t).1 (interior_subset ht)) (gw_pos Q t).le
          exact this (mem_Ici.2 h) (mem_Ici.2 (h.trans hlt.le)) hlt.le
        have := le_of_mul_le_mul_right (a3.trans (hf.trans a2)) I0
        linarith
      rcases c2 hsum with c | ⟨c, c'⟩
      · exact right n1 c h a2
      · have hd : Q / m.2 ≤ q / m.2 := div_le_div_of_nonneg_right hQq n2.le
        refine (ggamma_fourth_after hQ h hlt n2 (hd.trans_lt c) a2 a3).trans (mul_le_mul_of_nonneg_right (le_trans ?_ c') I0.le)
        have : 0 < 1 / m.2 := by positivity
        exact pow_le_pow_left₀ (div_nonneg (by linarith) (by linarith))
          (div_le_div_of_nonneg_left (by linarith) (by linarith) (by linarith)) 4
    rcases le_total e.2 0 with h' | h'
    · have a4 := a4 (by linarith)
      have hsum : 0 ≤ m.1 + m.2 := by
        have hf : gw Q e.1 ≤ gw Q e.2 := by
          have : MonotoneOn (gw Q) (Iic 0) := monotoneOn_of_deriv_nonneg (convex_Iic 0) (gw_cont hQ.ne').continuousOn
            (fun t _ => (hasDeriv_gw hQ.ne' t).differentiableAt.differentiableWithinAt) fun t ht => by
              rw [(hasDeriv_gw hQ.ne' t).deriv]
              exact mul_nonneg ((lam_sign hQ t).2 (interior_subset ht)) (gw_pos Q t).le
          exact this (mem_Iic.2 h) (mem_Iic.2 h') hlt.le
        have := le_of_mul_le_mul_right (a1.trans (hf.trans a4)) I0
        linarith
      rcases c3 hsum with ⟨c, c'⟩ | ⟨c, c'⟩
      · exact left n2 c c' h' a4
      · have n1' : 0 < -m.1 := by linarith
        have p : 0 < m.2 - -m.1 + 1 / -m.1 := by have : 0 < 1 / -m.1 := by positivity
                                                 linarith
        have hd : Q * (m.2 - -m.1 + 1 / -m.1) ≤ q * (m.2 - -m.1 + 1 / -m.1) := mul_le_mul_of_nonneg_right hQq p.le
        refine (ggamma_fourth_before hQ h' hlt n1' (hd.trans_lt c) a4 a1).trans (mul_le_mul_of_nonneg_right (le_trans ?_ c') I0.le)
        exact div_le_div_of_nonneg_left (by positivity) (pow_pos (by linarith) 2) (pow_le_pow_left₀ (by linarith) (by linarith) 2)
    · exact center c1 h h'

end Surpyval.LargerFamiliesHeld

#print axioms Surpyval.LargerFamiliesHeld.ggamma_held_fourth
