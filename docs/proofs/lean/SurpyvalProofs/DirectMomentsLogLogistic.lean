import Mathlib
import SurpyvalProofs.DirectMomentsTangent

/-!
# A LogLogistic from a mean and a variance, in four steps

`docs/proofs/direct_moments_and_spacings.rst`, Theorems 3 and 4, and what is said there of a shape near 2. `step p` is one step of the page (and of
`_loglogistic_moments` in the package), `start p` where it starts.
-/

open Real Set Filter Topology

namespace Surpyval.DirectMomentsLogLogistic

open Surpyval.DirectMomentsTangent

/-- Where the steps start. -/
noncomputable def start (p : ℝ) : ℝ := min (3 * p) (π ^ 2 / 4)

/-- One step. -/
noncomputable def step (p s : ℝ) : ℝ := s - (P s - p) / deriv P s

/-- After `k` steps. -/
noncomputable def after (p : ℝ) (k : ℕ) : ℝ := (step p)^[k] (start p)

lemma quarter_lt : π ^ 2 / 4 < π ^ 2 := by have : 0 < π ^ 2 := by positivity
                                           linarith

lemma deriv_P {s : ℝ} (h0 : 0 < s) (hs : s < π ^ 2) : deriv P s = P1 s := (hasDerivAt_P h0 hs).deriv

lemma P_mono : StrictMonoOn P (Ico 0 (π ^ 2)) := loglogistic_moment_curve.2.1
lemma P_convex : ConvexOn ℝ (Ico 0 (π ^ 2)) P := loglogistic_moment_curve.2.2.1.convexOn

/-- What falls to 0 is not below it before. -/
lemma fall {f f' : ℝ → ℝ} {a b : ℝ} (hb : f b = 0) (hf : ∀ x ∈ Icc a b, HasDerivAt f (f' x) x)
    (hp : ∀ x ∈ Icc a b, f' x ≤ 0) {x : ℝ} (hx : x ∈ Icc a b) : 0 ≤ f x := by
  have : AntitoneOn f (Icc a b) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc a b) (fun y hy => (hf y hy).continuousAt.continuousWithinAt)
      (fun y hy => (hf y (interior_subset hy)).differentiableAt.differentiableWithinAt) fun y hy => ?_
    rw [(hf y (interior_subset hy)).deriv]
    exact hp y (interior_subset hy)
  simpa [hb] using this hx ⟨hx.1.trans hx.2, le_rfl⟩ hx.2

/-- The tangent at `s`, and how far below `P` it is before `s`. -/
lemma tangent {r s : ℝ} (hr : 0 < r) (hrs : r ≤ s) (hs : s < π ^ 2) :
    0 ≤ P r - (P s + P1 s * (r - s)) ∧ P r - (P s + P1 s * (r - s)) ≤ P2 s / 2 * (s - r) ^ 2 := by
  have hd : ∀ x ∈ Icc r s, 0 < x ∧ x < π ^ 2 := fun x hx => ⟨hr.trans_le hx.1, hx.2.trans_lt hs⟩
  have m1 : ∀ x ∈ Icc r s, P1 x ≤ P1 s := fun x hx => by
    have := fall (f := fun x => P1 s - P1 x) (f' := fun x => -P2 x) (a := r) (b := s) (sub_self _)
      (fun x hx => (hasDerivAt_P1 (hd x hx).2).const_sub _) (fun x hx => neg_nonpos.2 (P2_pos (hd x hx).2).le) hx
    linarith
  have m2 : ∀ x ∈ Icc r s, P1 s - P1 x ≤ P2 s * (s - x) := fun x hx => by
    have := fall (f := fun x => P2 s * (s - x) - (P1 s - P1 x)) (f' := fun x => -P2 s + P2 x) (a := r) (b := s) (by ring)
      (fun x hx => ((((hasDerivAt_id x).const_sub s).const_mul (P2 s)).sub
        ((hasDerivAt_P1 (hd x hx).2).const_sub (P1 s))).congr_deriv (by simp))
      (fun x hx => by
        rcases hx.2.eq_or_lt with rfl | h
        · simp
        · linarith [P2_mono h hs]) hx
    linarith
  constructor
  · refine fall (f := fun x => P x - (P s + P1 s * (x - s))) (f' := fun x => P1 x - P1 s) (a := r) (b := s) (by ring)
      (fun x hx => ((hasDerivAt_P (hd x hx).1 (hd x hx).2).sub
        ((((hasDerivAt_id x).sub_const s).const_mul (P1 s)).const_add (P s))).congr_deriv (by simp))
      (fun x hx => by linarith [m1 x hx]) ⟨le_rfl, hrs⟩
  · have := fall (f := fun x => P2 s / 2 * (s - x) ^ 2 - (P x - (P s + P1 s * (x - s))))
      (f' := fun x => (P1 s - P1 x) - P2 s * (s - x)) (a := r) (b := s) (by ring)
      (fun x hx => ((((((hasDerivAt_id x).const_sub s).pow 2).const_mul (P2 s / 2)).sub
        ((hasDerivAt_P (hd x hx).1 (hd x hx).2).sub
        ((((hasDerivAt_id x).sub_const s).const_mul (P1 s)).const_add (P s))))).congr_deriv (by simp; ring))
      (fun x hx => by linarith [m2 x hx]) ⟨le_rfl, hrs⟩
    linarith

/-- The chord from 0 is not below `P`. -/
lemma chord {r s : ℝ} (hr : 0 ≤ r) (hrs : r ≤ s) (h0 : 0 < s) (hs : s < π ^ 2) : P r ≤ r / s * P s := by
  have h := P_convex.2 (⟨le_rfl, by positivity⟩ : (0 : ℝ) ∈ Ico 0 (π ^ 2)) (⟨h0.le, hs⟩ : s ∈ Ico 0 (π ^ 2))
    (sub_nonneg.2 ((div_le_one h0).2 hrs)) (by positivity : 0 ≤ r / s) (by ring)
  simp only [smul_eq_mul, mul_zero, zero_add, P_zero] at h
  rwa [div_mul_cancel₀ _ h0.ne'] at h

/-- The line from 0 with the slope 1/3 is not above it. -/
lemma third_le {s : ℝ} (h0 : 0 < s) (hs : s < π ^ 2) : s / 3 ≤ P s := by
  have h := P_convex.le_slope_of_hasDerivWithinAt_Ioi (x := 0) (y := s) ⟨le_rfl, by positivity⟩ ⟨h0.le, hs⟩ h0
    ((loglogistic_moment_curve.2.2.2.2.2.1).mono Ioi_subset_Ici_self)
  rw [slope_def_field, P_zero, sub_zero, sub_zero, le_div_iff₀ h0] at h
  linarith

variable {p ss : ℝ}

lemma one_root (h0 : 0 < p) (h1 : p < 1) : ∃! s, 0 < s ∧ s < π ^ 2 / 4 ∧ P s = p := by
  have hq := quarter_lt
  obtain ⟨s, hs, e⟩ := intermediate_value_Icc (by positivity : (0 : ℝ) ≤ π ^ 2 / 4)
    (continuousOn_P.mono fun x hx => ⟨hx.1, hx.2.trans_lt hq⟩)
    (show p ∈ Icc (P 0) (P (π ^ 2 / 4)) from ⟨by rw [P_zero]; exact h0.le, by rw [P_end]; exact h1.le⟩)
  have hs0 : 0 < s := lt_of_le_of_ne hs.1 fun h => by rw [← h, P_zero] at e; exact h0.ne e
  have hs1 : s < π ^ 2 / 4 := lt_of_le_of_ne hs.2 fun h => by rw [h, P_end] at e; exact h1.ne' e
  exact ⟨s, ⟨hs0, hs1, e⟩, fun t ht => P_mono.injOn ⟨ht.1.le, ht.2.1.trans hq⟩ ⟨hs0.le, hs1.trans hq⟩ (ht.2.2.trans e.symm)⟩

/-- A step goes down, does not pass the root, and squares what is left. -/
lemma step_spec (h0 : 0 < ss) (h1 : ss < π ^ 2 / 4) (hP : P ss = p) {s : ℝ} (hle : ss ≤ s) (hs : s ≤ π ^ 2 / 4) :
    step p s ≤ s ∧ ss ≤ step p s ∧ step p s / ss - 1 ≤ (s / ss - 1) ^ 2 / 3 := by
  have hq := quarter_lt
  have hsp := h0.trans_le hle
  have hs' := hs.trans_lt hq
  have hd := P1_pos hs'
  obtain ⟨t1, t2⟩ := tangent h0 hle hs'
  have hm := P_mono.monotoneOn ⟨h0.le, h1.trans hq⟩ ⟨hsp.le, hs'⟩ hle
  rw [hP] at t1 t2 hm
  have e : step p s = s - (P s - p) / P1 s := by rw [step, deriv_P hsp hs']
  have a1 : 0 ≤ (P s - p) / P1 s := div_nonneg (sub_nonneg.2 hm) hd.le
  have a2 : (P s - p) / P1 s ≤ s - ss := by rw [div_le_iff₀ hd]; linarith
  have a3 : step p s - ss ≤ P2 s / (2 * P1 s) * (s - ss) ^ 2 := by
    have : s - (P s - p) / P1 s - ss = (p - (P s + P1 s * (ss - s))) / P1 s := by field_simp; ring
    rw [e, this, div_le_iff₀ hd]
    refine t2.trans_eq ?_
    field_simp
  refine ⟨by rw [e]; linarith, by rw [e]; linarith, ?_⟩
  have a4 : P2 s / (2 * P1 s) ≤ 4 / (3 * π ^ 2) := by
    have h := P2_le hs'
    have hg : 3 * π ^ 2 / 4 ≤ π ^ 2 - s := by linarith
    have hg0 : 0 < π ^ 2 - s := sub_pos.2 hs'
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    rw [le_div_iff₀ hg0] at h
    have := mul_le_mul_of_nonneg_left hg (P2_pos hs').le
    nlinarith
  have a5 : step p s - ss ≤ 4 / (3 * π ^ 2) * (s - ss) ^ 2 := a3.trans (by gcongr)
  have e1 : step p s / ss - 1 = (step p s - ss) / ss := by field_simp
  have e2 : s / ss - 1 = (s - ss) / ss := by field_simp
  rw [e1, e2, div_le_iff₀ h0]
  refine a5.trans ?_
  have : 4 / (3 * π ^ 2) ≤ 1 / (3 * ss) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]; linarith
  calc _ ≤ 1 / (3 * ss) * (s - ss) ^ 2 := by gcongr
    _ = _ := by field_simp

/-- **Theorem 3** of direct_moments_and_spacings.rst (four steps). For every `p` between 0 and 1 there is exactly one root of `P s = p` in `(0, π² / 4)`. The steps
from `start p` never rise and never pass it; what is left after a step, as a part of the root, is at most a third
of the square of that before; and after 0 to 4 steps it is at most these numbers. -/
theorem loglogistic_moment_steps (h0 : 0 < p) (h1 : p < 1) :
    ∃ ss, (0 < ss ∧ ss < π ^ 2 / 4 ∧ P ss = p ∧ ∀ s, 0 < s → s < π ^ 2 / 4 → P s = p → s = ss) ∧
      (∀ k, after p (k + 1) ≤ after p k) ∧ (∀ k, ss ≤ after p k) ∧
      (∀ k, after p (k + 1) / ss - 1 ≤ (after p k / ss - 1) ^ 2 / 3) ∧
      after p 0 / ss - 1 ≤ 0.216 ∧ after p 1 / ss - 1 ≤ 0.0156 ∧ after p 2 / ss - 1 ≤ 8.1e-5 ∧
      after p 3 / ss - 1 ≤ 2.2e-9 ∧ after p 4 / ss - 1 ≤ 1.7e-18 := by
  obtain ⟨ss, ⟨hs0, hs1, hP⟩, hu⟩ := one_root h0 h1
  have hq := quarter_lt
  have hs : ∀ k, after p (k + 1) = step p (after p k) := fun k => Function.iterate_succ_apply' _ _ _
  have hin : ∀ k, ss ≤ after p k ∧ after p k ≤ π ^ 2 / 4 := by
    intro k
    induction k with
    | zero =>
      refine ⟨le_min ?_ hs1.le, min_le_right _ _⟩
      have := third_le hs0 (hs1.trans hq)
      rw [hP] at this; linarith
    | succ k ih =>
      rw [hs]
      have := step_spec hs0 hs1 hP ih.1 ih.2
      exact ⟨this.2.1, this.1.trans ih.2⟩
  have hstep := fun k => step_spec hs0 hs1 hP (hin k).1 (hin k).2
  have num : ∀ k a, after p k / ss - 1 ≤ a → after p (k + 1) / ss - 1 ≤ a ^ 2 / 3 := fun k a h => by
    have hn : 0 ≤ after p k / ss - 1 := sub_nonneg.2 ((one_le_div hs0).2 (hin k).1)
    rw [hs]
    exact (hstep k).2.2.trans (by gcongr)
  have hpi : (9.869 : ℝ) < π ^ 2 := by nlinarith [pi_gt_d4]
  have e0 : after p 0 / ss - 1 ≤ 0.21594 := by
    have hc := chord hs0.le hs1.le (by positivity) hq
    rw [P_end, hP, mul_one] at hc
    have h3 : after p 0 ≤ 3 * p := min_le_left _ _
    have : after p 0 / ss ≤ 12 / π ^ 2 := by
      rw [div_le_div_iff₀ hs0 (by positivity)]
      rw [le_div_iff₀ (by positivity)] at hc
      nlinarith
    have h12 : 12 / π ^ 2 ≤ 1.21594 := by
      rw [div_le_iff₀ (by positivity)]; nlinarith
    linarith
  have e1 := num 0 _ e0
  have e2 := num 1 _ e1
  have e3 := num 2 _ e2
  have e4 := num 3 _ e3
  refine ⟨ss, ⟨hs0, hs1, hP, fun s a b c => hu s ⟨a, b, c⟩⟩, fun k => hs k ▸ (hstep k).1, fun k => (hin k).1,
    fun k => hs k ▸ (hstep k).2.2, ?_, ?_, ?_, ?_, ?_⟩
  · exact e0.trans (by norm_num)
  · exact e1.trans (by norm_num)
  · exact e2.trans (by norm_num)
  · exact e3.trans (by norm_num)
  · exact e4.trans (by norm_num)

/-! ## What rounding does -/

lemma P1_end : P1 (π ^ 2 / 4) = 1 / 2 := by
  have hq := quarter_lt
  have hr : √(π ^ 2 / 4) = π / 2 := by
    rw [show π ^ 2 / 4 = (π / 2) ^ 2 by ring, sqrt_sq (by positivity)]
  have hs : HasDerivAt (fun s => √s) (1 / (2 * √(π ^ 2 / 4))) (π ^ 2 / 4) := hasDerivAt_sqrt (by positivity)
  have hsin : sin (√(π ^ 2 / 4)) ≠ 0 := by rw [hr, sin_pi_div_two]; exact one_ne_zero
  have h : HasDerivAt (fun s => 1 - √s * (cos √s / sin √s)) (1 / 2) (π ^ 2 / 4) := by
    refine ((hs.mul ((hs.cos).div hs.sin hsin)).const_sub 1).congr_deriv ?_
    simp only [Pi.div_apply, hr, cos_pi_div_two, sin_pi_div_two]
    field_simp
    ring
  refine (hasDerivAt_P (by positivity) hq).unique (h.congr_of_eventuallyEq ?_)
  filter_upwards [Ioi_mem_nhds (by positivity : 0 < π ^ 2 / 4)] with s hs
  rw [P, ite_eq_right (ne_of_gt (mem_Ioi.1 hs)), cot_eq_cos_div_sin]

/-- `s P' ≤ (π² / 8) P` up to `π² / 4`, where the two are the same: `(π² / 8) P - s P'` is concave. -/
lemma slope_most {s : ℝ} (h0 : 0 < s) (hs : s ≤ π ^ 2 / 4) : s * P1 s ≤ π ^ 2 / 8 * P s := by
  have hq := quarter_lt
  set l := π ^ 2 / 8 with hl
  have hl2 : l < 2 := by rw [hl]; nlinarith [pi_lt_d2, pi_pos]
  have hl1 : 1 < l := by rw [hl]; nlinarith [pi_gt_three]
  let D : ℝ → ℝ := fun s => l * P s - s * P1 s
  have hD : ∀ s ∈ Ioo 0 (π ^ 2 / 4), HasDerivAt D ((l - 1) * P1 s - s * P2 s) s := fun s hs => by
    have h' := hs.2.trans hq
    exact (((hasDerivAt_P hs.1 h').const_mul l).sub ((hasDerivAt_id s).mul (hasDerivAt_P1 h'))).congr_deriv (by simp; ring)
  have cont : ContinuousOn D (Icc 0 (π ^ 2 / 4)) := by
    have c0 : ContinuousOn P (Icc 0 (π ^ 2 / 4)) := continuousOn_P.mono fun x hx => ⟨hx.1, hx.2.trans_lt hq⟩
    have c1 : ContinuousOn P1 (Icc 0 (π ^ 2 / 4)) := fun x hx =>
      (hasDerivAt_P1 (hx.2.trans_lt hq)).continuousAt.continuousWithinAt
    exact (continuousOn_const.mul c0).sub (continuousOn_id.mul c1)
  -- term by term its slope falls
  have term : ∀ (n : ℕ) (x y : ℝ), 0 < x → x ≤ y → y < π ^ 2 / 4 →
      (l - 1) * p1 n y - y * p2 n y ≤ (l - 1) * p1 n x - x * p2 n x := by
    intro n x y hx hxy hy
    have hN := N_pos n
    have g1 := gap (n := n) (hxy.trans_lt (hy.trans hq))
    have g2 := gap (n := n) (hy.trans hq)
    have h : AntitoneOn (fun x => (l - 1) * p1 n x - x * p2 n x) (Icc x y) := by
      have hd : ∀ z ∈ Icc x y, HasDerivAt (fun x => (l - 1) * p1 n x - x * p2 n x)
          ((l - 1) * p2 n z - (p2 n z + z * (6 * N n / (N n - z) ^ 4))) z := fun z hz => by
        have hz' : z < π ^ 2 := hz.2.trans_lt (hy.trans hq)
        have hg := (gap (n := n) hz').ne'
        have h2 : HasDerivAt (p2 n) (6 * N n / (N n - z) ^ 4) z := by
          have h := ((((hasDerivAt_id z).const_sub (N n)).pow 3).inv (pow_ne_zero 3 hg)).const_mul (2 * N n)
          refine h.congr_deriv ?_
          simp only [id, Pi.pow_apply]
          field_simp
          push_cast
          ring
        exact (((hasDerivAt_p1 hz').const_mul _).sub ((hasDerivAt_id z).mul h2)).congr_deriv (by simp)
      refine antitoneOn_of_deriv_nonpos (convex_Icc x y) (fun z hz => (hd z hz).continuousAt.continuousWithinAt)
        (fun z hz => (hd z (interior_subset hz)).differentiableAt.differentiableWithinAt) fun z hz => ?_
      have hz' := interior_subset hz
      rw [(hd z hz').deriv]
      have a1 := p2_pos (n := n) (hz'.2.trans_lt (hy.trans hq))
      have a2 := gap (n := n) (hz'.2.trans_lt (hy.trans hq))
      have a3 : 0 ≤ z * (6 * N n / (N n - z) ^ 4) := mul_nonneg (hx.le.trans hz'.1) (by positivity)
      nlinarith
    exact h ⟨le_rfl, hxy⟩ ⟨hxy, le_rfl⟩ hxy
  have sumD : ∀ x, 0 < x → x < π ^ 2 / 4 →
      HasSum (fun n => 2 * ((l - 1) * p1 n x - x * p2 n x)) ((l - 1) * P1 x - x * P2 x) := fun x _ hx => by
    have h' := hx.trans hq
    have := (((summable_p1 h').hasSum.mul_left (l - 1)).sub ((summable_p2 h').hasSum.mul_left x)).mul_left 2
    rwa [show 2 * ((l - 1) * ∑' n, p1 n x - x * ∑' n, p2 n x) = (l - 1) * P1 x - x * P2 x by
      rw [P1, P2]; ring] at this
  have conc : ConcaveOn ℝ (Icc 0 (π ^ 2 / 4)) D := by
    refine AntitoneOn.concaveOn_of_deriv (convex_Icc _ _) cont ?_ ?_
    · rw [interior_Icc]; exact fun x hx => (hD x hx).differentiableAt.differentiableWithinAt
    · rw [interior_Icc]
      intro x hx y hy hxy
      rw [(hD x hx).deriv, (hD y hy).deriv]
      exact hasSum_le (fun n => by have := term n x y hx.1 hxy hy.2; linarith) (sumD y hy.1 hy.2) (sumD x hx.1 hx.2)
  have e0 : D 0 = 0 := by simp [D, P_zero]
  have e1 : D (π ^ 2 / 4) = 0 := by simp only [D, P_end, P1_end, hl]; ring
  have h := conc.ge_on_segment (x := 0) (y := π ^ 2 / 4) ⟨le_rfl, by positivity⟩ ⟨by positivity, le_rfl⟩
    (z := s) (by rw [segment_eq_Icc (by positivity)]; exact ⟨h0.le, hs⟩)
  rw [e0, e1, min_self] at h
  simp only [D] at h
  linarith

/-- **Theorem 4** of direct_moments_and_spacings.rst: the slope of the log of the root by the log of `p` is between `8 / π²` and 1. `root` is any function that
gives the roots. -/
theorem loglogistic_moment_root_slope {root : ℝ → ℝ}
    (hr : ∀ p, 0 < p → p < 1 → 0 < root p ∧ root p < π ^ 2 / 4 ∧ P (root p) = p) (h0 : 0 < p) (h1 : p < 1) :
    ∃ q, HasDerivAt (fun l => log (root (exp l))) q (log p) ∧ 8 / π ^ 2 ≤ q ∧ q ≤ 1 := by
  have hq := quarter_lt
  obtain ⟨hp, hp1, he⟩ := hr p h0 h1
  have hd1 := P1_pos (hp1.trans hq)
  have mono : StrictMonoOn root (Ioo 0 1) := by
    intro x hx y hy hxy
    by_contra h
    obtain ⟨a1, a2, a3⟩ := hr x hx.1 hx.2
    obtain ⟨b1, b2, b3⟩ := hr y hy.1 hy.2
    have := P_mono.monotoneOn ⟨b1.le, b2.trans hq⟩ ⟨a1.le, a2.trans hq⟩ (not_lt.1 h)
    rw [b3, a3] at this
    exact absurd hxy (not_lt.2 this)
  have cont : ContinuousAt root p := by
    refine mono.continuousAt_of_image_mem_nhds (Ioo_mem_nhds h0 h1) ?_
    refine mem_of_superset (Ioo_mem_nhds hp hp1) fun t ht => ?_
    have ht' : t ∈ Ico 0 (π ^ 2) := ⟨ht.1.le, ht.2.trans hq⟩
    have g0 : 0 < P t := by have := third_le ht.1 ht'.2; linarith [ht.1]
    have g1 : P t < 1 := by
      have := P_mono ht' ⟨by positivity, hq⟩ ht.2
      rwa [P_end] at this
    obtain ⟨c1, c2, c3⟩ := hr _ g0 g1
    exact ⟨P t, ⟨g0, g1⟩, P_mono.injOn ⟨c1.le, c2.trans hq⟩ ht' c3⟩
  have hd : HasDerivAt root (P1 (root p))⁻¹ p :=
    HasDerivAt.of_local_left_inverse cont (hasDerivAt_P hp (hp1.trans hq)) hd1.ne'
      (by filter_upwards [Ioo_mem_nhds h0 h1] with y hy using (hr y hy.1 hy.2).2.2)
  have hd' : HasDerivAt (fun l => log (root (exp l))) ((P1 (root p))⁻¹ * p / root p) (log p) := by
    have := (HasDerivAt.comp (log p) (by rwa [exp_log h0]) (hasDerivAt_exp (log p))).log
      (by simpa [exp_log h0] using hp.ne')
    simpa [Function.comp_def, exp_log h0] using this
  refine ⟨_, hd', ?_, ?_⟩
  · have h := slope_most hp hp1.le
    rw [he] at h
    rw [div_le_div_iff₀ (by positivity) hp, inv_mul_eq_div, div_mul_eq_mul_div, le_div_iff₀ hd1]
    linarith
  · have h := P_convex.slope_le_of_hasDerivAt (x := 0) (y := root p) ⟨le_rfl, by positivity⟩ ⟨hp.le, hp1.trans hq⟩ hp
      (hasDerivAt_P hp (hp1.trans hq))
    rw [slope_def_field, P_zero, sub_zero, sub_zero, he, div_le_iff₀ hp] at h
    rw [div_le_one hp, inv_mul_le_iff₀ hd1]
    exact h

/-- What direct_moments_and_spacings.rst says of a shape near 2: with the root for `p` the shape `π / √s` is at least `(8 / π²) (1 - p)` above 2. -/
theorem loglogistic_shape_above_two (h0 : 0 < ss) (h1 : ss < π ^ 2 / 4) (hP : P ss = p) :
    8 / π ^ 2 * (1 - p) ≤ π / √ss - 2 := by
  have hq := quarter_lt
  have h := (tangent h0 h1.le hq).1
  rw [hP, P_end, P1_end] at h
  have hr : 0 < √ss := sqrt_pos.2 h0
  have hsq := sq_sqrt h0.le
  set y := 8 / π ^ 2 * (1 - p) with hy
  have hy1 : ss ≤ π ^ 2 / 4 * (1 - y) := by
    have : π ^ 2 / 4 * (1 - y) = π ^ 2 / 4 - 2 * (1 - p) := by rw [hy]; field_simp; ring
    linarith
  have hy0 : 0 ≤ y := by
    have : p < 1 := by
      have := P_mono ⟨h0.le, h1.trans hq⟩ ⟨by positivity, hq⟩ h1
      rwa [P_end, hP] at this
    have := sub_pos.2 this
    positivity
  have key : (2 + y) * √ss ≤ π := by
    refine abs_le_of_sq_le_sq' ?_ pi_pos.le |>.2
    rw [mul_pow, hsq]
    have : (2 + y) ^ 2 * (1 - y) ≤ 4 := by nlinarith [sq_nonneg y, mul_nonneg hy0 (sq_nonneg y)]
    calc (2 + y) ^ 2 * ss ≤ (2 + y) ^ 2 * (π ^ 2 / 4 * (1 - y)) := by gcongr
      _ = π ^ 2 / 4 * ((2 + y) ^ 2 * (1 - y)) := by ring
      _ ≤ π ^ 2 / 4 * 4 := by gcongr
      _ = π ^ 2 := by ring
  rw [le_sub_iff_add_le, le_div_iff₀ hr]
  linarith

end Surpyval.DirectMomentsLogLogistic

#print axioms Surpyval.DirectMomentsLogLogistic.loglogistic_moment_steps
#print axioms Surpyval.DirectMomentsLogLogistic.loglogistic_moment_root_slope
#print axioms Surpyval.DirectMomentsLogLogistic.loglogistic_shape_above_two
