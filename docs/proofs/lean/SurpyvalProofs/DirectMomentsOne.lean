import Mathlib
import SurpyvalProofs.DirectMomentsLaws
import SurpyvalProofs.DirectMomentsWeibull
import SurpyvalProofs.DirectMomentsLogLogistic

/-!
# One member for each mean and variance: the seven families

`docs/proofs/direct_moments_and_spacings.rst`, Theorem 7, for the Weibull, LogLogistic, LogNormal, Normal, Logistic, Gumbel and GumbelLEV. The other families are in `DirectMomentsOthers.lean` and
`DirectMomentsCounts.lean`.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.DirectMomentsOne

open Surpyval.DirectMomentsLaws Surpyval.DirectMomentsCurve Surpyval.DirectSpacingsFit

/-- `P` gives a law for each of the parameters for which `ok` holds. For just the pairs `(m, v)` named there is a member with
the mean `m` and the variance `v`; it is `found m v`, and there is no other. -/
def OneMember {T : Type*} (P : T → Measure ℝ) (ok : T → Prop) (pairs : ℝ → ℝ → Prop) (found : ℝ → ℝ → T) : Prop :=
  ∀ m v, 0 < v → ((∃ t, ok t ∧ Moments (P t) m v) ↔ pairs m v) ∧
    (pairs m v → ok (found m v) ∧ Moments (P (found m v)) m v ∧ ∀ t, ok t → Moments (P t) m v → t = found m v)

/-- From formulas for the two moments. -/
lemma one_member {T : Type*} {P : T → Measure ℝ} {ok : T → Prop} {pairs : ℝ → ℝ → Prop} {found : ℝ → ℝ → T}
    (mu nu : T → ℝ) (h1 : ∀ t, ok t → Moments (P t) (mu t) (nu t))
    (h2 : ∀ t, ok t → 0 < nu t → pairs (mu t) (nu t) ∧ t = found (mu t) (nu t))
    (h3 : ∀ m v, 0 < v → pairs m v → ok (found m v) ∧ mu (found m v) = m ∧ nu (found m v) = v) : OneMember P ok pairs found := by
  intro m v hv
  have back : ∀ t, ok t → Moments (P t) m v → mu t = m ∧ nu t = v := fun t ht hm =>
    ⟨(h1 t ht).mean.symm.trans hm.mean, (h1 t ht).var.symm.trans hm.var⟩
  have there : pairs m v → Moments (P (found m v)) m v := fun hp => by
    obtain ⟨a1, a2, a3⟩ := h3 m v hv hp
    have := h1 _ a1
    rwa [a2, a3] at this
  refine ⟨⟨?_, fun hp => ⟨_, (h3 m v hv hp).1, there hp⟩⟩, fun hp => ⟨(h3 m v hv hp).1, there hp, ?_⟩⟩
  · rintro ⟨t, ht, hm⟩
    obtain ⟨b1, b2⟩ := back t ht hm
    have := (h2 t ht (b2 ▸ hv)).1
    rwa [b1, b2] at this
  · intro t ht hm
    obtain ⟨b1, b2⟩ := back t ht hm
    have := (h2 t ht (b2 ▸ hv)).2
    rwa [b1, b2] at this

/-! ## The Weibull and the LogLogistic -/

open Classical in
/-- The root of `G t = c`. -/
noncomputable def rootG (c : ℝ) : ℝ := if h : 0 < c then (DirectMomentsWeibull.one_root h).choose else 1

lemma rootG_spec {c : ℝ} (hc : 0 < c) : 0 < rootG c ∧ G (rootG c) = c ∧ ∀ t, 0 < t → G t = c → t = rootG c := by
  have h := (DirectMomentsWeibull.one_root hc).choose_spec
  rw [rootG, dite_eq_left hc]
  exact ⟨h.1.1, h.1.2, fun t h1 h2 => h.2 t ⟨h1, h2⟩⟩

/-- **Theorem 7** of direct_moments_and_spacings.rst for the Weibull, by its scale and shape: `1 / beta` is the root of Theorem 1. -/
theorem weibull_one_member : OneMember (fun t : ℝ × ℝ => law Weibull (log t.1) (1 / t.2)) (fun t => 0 < t.1 ∧ 0 < t.2) (fun m _ => 0 < m)
    (fun m v => (m / Gamma (1 + rootG (log (1 + v / m ^ 2))), 1 / rootG (log (1 + v / m ^ 2)))) := by
  have key : ∀ {a t : ℝ}, 0 < a → 0 < t → log (1 + a ^ 2 * (Gamma (1 + 2 * t) - Gamma (1 + t) ^ 2) / (a * Gamma (1 + t)) ^ 2) = G t := fun {a t} ha ht => by
    have g1 := Gamma_pos_of_pos (by linarith : 0 < 1 + t)
    have g2 := Gamma_pos_of_pos (by linarith : 0 < 1 + 2 * t)
    have : 1 + a ^ 2 * (Gamma (1 + 2 * t) - Gamma (1 + t) ^ 2) / (a * Gamma (1 + t)) ^ 2 = Gamma (1 + 2 * t) / Gamma (1 + t) ^ 2 := by
      field_simp; ring
    rw [this, log_div g2.ne' (by positivity), log_pow, G]; norm_num
  refine one_member (fun t => t.1 * Gamma (1 + 1 / t.2)) (fun t => t.1 ^ 2 * (Gamma (1 + 2 * (1 / t.2)) - Gamma (1 + 1 / t.2) ^ 2))
    (fun t ht => weibull_moments ht.1 ht.2) ?_ ?_
  · rintro ⟨a, b⟩ ⟨ha, hb⟩ -
    simp only at ha hb ⊢
    have hb' : 0 < 1 / b := by positivity
    have g1 := Gamma_pos_of_pos (by linarith : 0 < 1 + 1 / b)
    rw [key ha hb']
    have := (rootG_spec (G_pos hb')).2.2 _ hb' rfl
    rw [← this]
    refine ⟨by positivity, ?_⟩
    rw [one_div_one_div, mul_div_cancel_right₀ _ g1.ne']
  · intro m v hv hm
    have hc : 0 < log (1 + v / m ^ 2) := log_pos (by have : 0 < v / m ^ 2 := by positivity
                                                     linarith)
    obtain ⟨r0, r1, -⟩ := rootG_spec hc
    set t := rootG (log (1 + v / m ^ 2))
    have g1 := Gamma_pos_of_pos (by linarith : 0 < 1 + t)
    have g2 := Gamma_pos_of_pos (by linarith : 0 < 1 + 2 * t)
    simp only [one_div_one_div]
    refine ⟨⟨by positivity, by positivity⟩, div_mul_cancel₀ _ g1.ne', ?_⟩
    have e : Gamma (1 + 2 * t) = Gamma (1 + t) ^ 2 * (1 + v / m ^ 2) := by
      have h : log (Gamma (1 + 2 * t)) = log (Gamma (1 + t) ^ 2 * (1 + v / m ^ 2)) := by
        rw [log_mul (by positivity) (by positivity), log_pow, ← r1, G]; push_cast; ring
      exact log_injOn_pos (mem_Ioi.2 g2) (mem_Ioi.2 (by positivity)) h
    rw [e]; field_simp; ring

open DirectMomentsTangent in
/-- `P` at the square of an angle: the variance over the mean square of a LogLogistic with the shape `π / w`. -/
lemma P_sq {w : ℝ} (h0 : 0 < w) (h1 : w < π / 2) :
    P (w ^ 2) = (2 * w / sin (2 * w) - (w / sin w) ^ 2) / (2 * w / sin (2 * w)) := by
  have hs : 0 < sin w := sin_pos_of_pos_of_lt_pi h0 (by linarith [pi_pos])
  have hc : 0 < cos w := cos_pos_of_mem_Ioo ⟨by linarith [pi_pos], h1⟩
  rw [P, ite_eq_right (by positivity), sqrt_sq h0.le, cot_eq_cos_div_sin, sin_two_mul]
  field_simp

open Classical in
/-- The root of `P s = p`. -/
noncomputable def rootP (p : ℝ) : ℝ := if h : 0 < p ∧ p < 1 then (DirectMomentsLogLogistic.one_root h.1 h.2).choose else 1

lemma rootP_spec {p : ℝ} (h0 : 0 < p) (h1 : p < 1) : 0 < rootP p ∧ rootP p < π ^ 2 / 4 ∧ DirectMomentsTangent.P (rootP p) = p ∧
    ∀ s, 0 < s → s < π ^ 2 / 4 → DirectMomentsTangent.P s = p → s = rootP p := by
  have h := (DirectMomentsLogLogistic.one_root h0 h1).choose_spec
  rw [rootP, dite_eq_left ⟨h0, h1⟩]
  exact ⟨h.1.1, h.1.2.1, h.1.2.2, fun t a1 a2 a3 => h.2 t ⟨a1, a2, a3⟩⟩

/-- **Theorem 7** of direct_moments_and_spacings.rst for the LogLogistic, by its scale and shape: `(π / beta)²` is the root of Theorem 3. Among all its shapes, those of 2 and less
have no variance. -/
theorem loglogistic_one_member : OneMember (fun t : ℝ × ℝ => law LogLogistic (log t.1) (1 / t.2)) (fun t => 0 < t.1 ∧ 0 < t.2) (fun m _ => 0 < m)
    (fun m v => (m * sin (√(rootP (v / (m ^ 2 + v)))) / √(rootP (v / (m ^ 2 + v))), π / √(rootP (v / (m ^ 2 + v))))) := by
  -- for the shapes above 2 first
  have big : OneMember (fun t : ℝ × ℝ => law LogLogistic (log t.1) (1 / t.2)) (fun t => 0 < t.1 ∧ 2 < t.2) (fun m _ => 0 < m)
      (fun m v => (m * sin (√(rootP (v / (m ^ 2 + v)))) / √(rootP (v / (m ^ 2 + v))), π / √(rootP (v / (m ^ 2 + v))))) := by
    have angle : ∀ {b : ℝ}, 2 < b → 0 < π / b ∧ π / b < π / 2 := fun {b} hb =>
      ⟨by have := pi_pos; positivity, div_lt_div_of_pos_left pi_pos two_pos hb⟩
    refine one_member (fun t => t.1 * ((π / t.2) / sin (π / t.2)))
      (fun t => t.1 ^ 2 * (2 * (π / t.2) / sin (2 * (π / t.2)) - ((π / t.2) / sin (π / t.2)) ^ 2))
      (fun t ht => loglogistic_moments ht.1 ht.2) ?_ ?_
    · rintro ⟨a, b⟩ ⟨ha, hb⟩ hv
      simp only at ha hb hv ⊢
      obtain ⟨w0, w1⟩ := angle hb
      set w := π / b with hw
      have hs : 0 < sin w := sin_pos_of_pos_of_lt_pi w0 (by linarith [pi_pos])
      have hs2 : 0 < sin (2 * w) := sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
      have hv' : 0 < 2 * w / sin (2 * w) - (w / sin w) ^ 2 := by
        by_contra h
        have := mul_nonpos_of_nonneg_of_nonpos (sq_nonneg a) (not_lt.1 h)
        linarith
      have hp : a ^ 2 * (2 * w / sin (2 * w) - (w / sin w) ^ 2) /
          ((a * (w / sin w)) ^ 2 + a ^ 2 * (2 * w / sin (2 * w) - (w / sin w) ^ 2)) = DirectMomentsTangent.P (w ^ 2) := by
        rw [P_sq w0 w1]
        have : (a * (w / sin w)) ^ 2 + a ^ 2 * (2 * w / sin (2 * w) - (w / sin w) ^ 2) = a ^ 2 * (2 * w / sin (2 * w)) := by ring
        rw [this, mul_div_mul_left _ _ (by positivity)]
      have hP0 : 0 < DirectMomentsTangent.P (w ^ 2) := by rw [P_sq w0 w1]; positivity
      have hP1 : DirectMomentsTangent.P (w ^ 2) < 1 := by
        rw [P_sq w0 w1, div_lt_one (by positivity)]
        have : 0 < (w / sin w) ^ 2 := by positivity
        linarith
      have hr := (rootP_spec hP0 hP1).2.2.2 (w ^ 2) (by positivity)
        (by rw [show π ^ 2 / 4 = (π / 2) ^ 2 by ring]; gcongr) rfl
      rw [hp, ← hr, sqrt_sq w0.le]
      refine ⟨by positivity, ?_⟩
      ext
      · simp only; field_simp
      · simp only [hw]; field_simp
    · intro m v hv hm
      have hp0 : 0 < v / (m ^ 2 + v) := by positivity
      have hp1 : v / (m ^ 2 + v) < 1 := by rw [div_lt_one (by positivity)]; nlinarith [sq_pos_of_pos hm]
      obtain ⟨r0, r1, r2, -⟩ := rootP_spec hp0 hp1
      set w := √(rootP (v / (m ^ 2 + v))) with hw
      have w0 : 0 < w := sqrt_pos.2 r0
      have w1 : w < π / 2 := by
        rw [hw, sqrt_lt' (by positivity)]; calc _ < π ^ 2 / 4 := r1
                                              _ = _ := by ring
      have hs : 0 < sin w := sin_pos_of_pos_of_lt_pi w0 (by linarith [pi_pos])
      have hs2 : 0 < sin (2 * w) := sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
      have e : π / (π / w) = w := by field_simp
      rw [← sq_sqrt r0.le, ← hw, P_sq w0 w1] at r2
      simp only [e]
      refine ⟨⟨by positivity, ?_⟩, by field_simp, ?_⟩
      · rw [lt_div_iff₀ w0]; linarith
      · rw [div_eq_div_iff (by positivity) (by positivity)] at r2
        have h3 : (2 * w / sin (2 * w)) * m ^ 2 = (w / sin w) ^ 2 * (m ^ 2 + v) := by linarith
        have h4 : 2 * w / sin (2 * w) = (w / sin w) ^ 2 * (m ^ 2 + v) / m ^ 2 := by rw [eq_div_iff (by positivity)]; exact h3
        rw [h4]; field_simp; ring
  -- the others have no moments
  intro m v hv
  obtain ⟨h1, h2⟩ := big m v hv
  have none : ∀ t : ℝ × ℝ, 0 < t.1 ∧ 0 < t.2 → Moments (law LogLogistic (log t.1) (1 / t.2)) m v → 0 < t.1 ∧ 2 < t.2 := fun t ht hm =>
    ⟨ht.1, by by_contra h; exact loglogistic_no_moments ht.2 (not_lt.1 h) hm⟩
  refine ⟨⟨fun ⟨t, ht, hm⟩ => h1.1 ⟨t, none t ht hm, hm⟩, fun hp => ?_⟩, fun hp => ?_⟩
  · obtain ⟨t, ht, hm⟩ := h1.2 hp
    exact ⟨t, ⟨ht.1, by linarith [ht.2]⟩, hm⟩
  · obtain ⟨a1, a2, a3⟩ := h2 hp
    exact ⟨⟨a1.1, by linarith [a1.2]⟩, a2, fun t ht hm => a3 t (none t ht hm) hm⟩

/-! ## The five others -/

/-- **Theorem 7** of direct_moments_and_spacings.rst for the LogNormal. -/
theorem lognormal_one_member : OneMember (fun t : ℝ × ℝ => law LogNormal t.1 t.2) (fun t => 0 < t.2) (fun m _ => 0 < m)
    (fun m v => (log m - log (1 + v / m ^ 2) / 2, √(log (1 + v / m ^ 2)))) := by
  refine one_member (fun t => exp (t.1 + t.2 ^ 2 / 2)) (fun t => exp (t.1 + t.2 ^ 2 / 2) ^ 2 * (exp (t.2 ^ 2) - 1))
    (fun t _ => lognormal_moments t.1 t.2) ?_ ?_
  · rintro ⟨mu, s⟩ hs -
    simp only at hs ⊢
    have e : 1 + exp (mu + s ^ 2 / 2) ^ 2 * (exp (s ^ 2) - 1) / exp (mu + s ^ 2 / 2) ^ 2 = exp (s ^ 2) := by
      have := exp_pos (mu + s ^ 2 / 2); field_simp; ring
    rw [e, log_exp, log_exp, sqrt_sq hs.le]
    refine ⟨exp_pos _, ?_⟩
    ext
    · simp
    · rfl
  · intro m v hv hm
    have h1 : 0 < v / m ^ 2 := by positivity
    have hl : 0 < log (1 + v / m ^ 2) := log_pos (by linarith)
    simp only
    rw [sq_sqrt hl.le, sub_add_cancel, exp_log hm, exp_log (by linarith)]
    exact ⟨sqrt_pos.2 hl, rfl, by field_simp; ring⟩

/-- **Theorem 7** of direct_moments_and_spacings.rst for the Normal. -/
theorem normal_one_member : OneMember (fun t : ℝ × ℝ => law DirectSpacingsFit.Normal t.1 t.2) (fun t => 0 < t.2) (fun _ _ => True)
    (fun m v => (m, √v)) := by
  refine one_member (fun t => t.1) (fun t => t.2 ^ 2) (fun t _ => normal_moments t.1 t.2) ?_ ?_
  · rintro ⟨mu, s⟩ hs -
    exact ⟨trivial, by simp only [sqrt_sq (le_of_lt hs)]⟩
  · exact fun m v hv _ => ⟨sqrt_pos.2 hv, rfl, sq_sqrt hv.le⟩

/-- A place and a spread that the two moments give. -/
lemma place_spread {P : ℝ × ℝ → Measure ℝ} {k q : ℝ} (hq : 0 < q) (h : ∀ mu s, Moments (P (mu, s)) (mu + k * s) (s ^ 2 * (π ^ 2 / q))) :
    OneMember P (fun t => 0 < t.2) (fun _ _ => True) (fun m v => (m - k * (√(q * v) / π), √(q * v) / π)) := by
  have hp := pi_pos
  refine one_member (fun t => t.1 + k * t.2) (fun t => t.2 ^ 2 * (π ^ 2 / q)) (fun t _ => h t.1 t.2) ?_ ?_
  · rintro ⟨mu, s⟩ hs -
    simp only at hs ⊢
    have : √(q * (s ^ 2 * (π ^ 2 / q))) / π = s := by
      rw [show q * (s ^ 2 * (π ^ 2 / q)) = (s * π) ^ 2 by field_simp, sqrt_sq (by positivity)]; field_simp
    rw [this]
    refine ⟨trivial, ?_⟩
    ext
    · simp
    · rfl
  · intro m v hv _
    refine ⟨by positivity, by simp, ?_⟩
    simp only
    rw [div_pow, sq_sqrt (by positivity)]; field_simp

/-- **Theorem 7** of direct_moments_and_spacings.rst for the Logistic. -/
theorem logistic_one_member : OneMember (fun t : ℝ × ℝ => law Logistic t.1 t.2) (fun t => 0 < t.2) (fun _ _ => True)
    (fun m v => (m, √(3 * v) / π)) := by
  have := place_spread (P := fun t : ℝ × ℝ => law Logistic t.1 t.2) (k := 0) (q := 3) (by norm_num)
    (fun mu s => by simpa using logistic_moments mu s)
  simpa using this

/-- **Theorem 7** of direct_moments_and_spacings.rst for the Gumbel. -/
theorem gumbel_one_member : OneMember (fun t : ℝ × ℝ => law Gumbel t.1 t.2) (fun t => 0 < t.2) (fun _ _ => True)
    (fun m v => (m + eulerMascheroniConstant * (√(6 * v) / π), √(6 * v) / π)) := by
  have := place_spread (P := fun t : ℝ × ℝ => law Gumbel t.1 t.2) (k := -eulerMascheroniConstant) (q := 6) (by norm_num)
    (fun mu s => by simpa [sub_eq_add_neg] using gumbel_moments mu s)
  simpa using this

/-- **Theorem 7** of direct_moments_and_spacings.rst for the GumbelLEV. -/
theorem gumbel_lev_one_member : OneMember (fun t : ℝ × ℝ => law GumbelLEV t.1 t.2) (fun t => 0 < t.2) (fun _ _ => True)
    (fun m v => (m - eulerMascheroniConstant * (√(6 * v) / π), √(6 * v) / π)) :=
  place_spread (P := fun t : ℝ × ℝ => law GumbelLEV t.1 t.2) (k := eulerMascheroniConstant) (q := 6) (by norm_num) gumbel_lev_moments

end Surpyval.DirectMomentsOne

#print axioms Surpyval.DirectMomentsOne.weibull_one_member
#print axioms Surpyval.DirectMomentsOne.loglogistic_one_member
#print axioms Surpyval.DirectMomentsOne.lognormal_one_member
#print axioms Surpyval.DirectMomentsOne.normal_one_member
#print axioms Surpyval.DirectMomentsOne.logistic_one_member
#print axioms Surpyval.DirectMomentsOne.gumbel_one_member
#print axioms Surpyval.DirectMomentsOne.gumbel_lev_one_member
