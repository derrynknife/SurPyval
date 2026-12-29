import SurpyvalProofs.LargerFamiliesPrekopa

/-!
Lemma 4 of larger_families.rst, as Theorem 5 uses it, without a derivative under an integral. A range of `t` with ends that move, and a log
density `f (Q, t)` that is not jointly concave: how much the log of its integral, at the best ends, bends in `Q`.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesPrekopa

namespace Surpyval.LargerFamiliesMiddle

/-! ## Concave from the middles of short stretches -/

/-- A lower semicontinuous function on an interval that is at every point above the mean of its values a little to both sides is concave. -/
theorem concave_of_middles {S : Set ℝ} (hS : Convex ℝ S) {F : ℝ → ℝ} (lsc : LowerSemicontinuousOn F S)
    (h : ∀ c ∈ S, ∃ d > 0, ∀ t, 0 < t → t < d → F (c - t) + F (c + t) < 2 * F c) : ConcaveOn ℝ S F := by
  refine LinearOrder.concaveOn_of_lt hS fun b hb a ha hab t s ht hs hts => ?_
  have hsub : Icc a b ⊆ S := hS.ordConnected.out ha hb
  set k := (F b - F a) / (b - a) with hk
  have hd : b - a ≠ 0 := by linarith
  have hFb : F b = F a + k * (b - a) := by rw [hk]; field_simp; ring
  set g : ℝ → ℝ := fun x => F x + (-(F a) - k * (x - a)) with hg
  by_contra! hneg
  simp only [smul_eq_mul] at hneg
  have hx₀ : t * b + s * a ∈ Icc a b := by
    have := convex_Icc a b (right_mem_Icc.2 hab.le) (left_mem_Icc.2 hab.le) ht.le hs.le hts
    simpa using this
  have hg₀ : g (t * b + s * a) < 0 := by
    simp only [hg]
    rw [hFb] at hneg
    obtain rfl : s = 1 - t := by linarith
    nlinarith
  have glsc : LowerSemicontinuousOn g (Icc a b) :=
    (lsc.mono hsub).add (show ContinuousOn (fun x => -(F a) - k * (x - a)) (Icc a b) by fun_prop).lowerSemicontinuousOn
  obtain ⟨c, hc, hmin⟩ := glsc.exists_isMinOn ⟨_, hx₀⟩ isCompact_Icc
  have hcneg : g c < 0 := (hmin hx₀).trans_lt hg₀
  have ga : g a = 0 := by simp only [hg]; ring
  have gb : g b = 0 := by simp only [hg]; rw [hFb]; ring
  have hca : a < c := lt_of_le_of_ne hc.1 fun h => by rw [← h] at hcneg; linarith
  have hcb : c < b := lt_of_le_of_ne hc.2 fun h => by rw [h] at hcneg; linarith
  obtain ⟨d, hd0, hmid⟩ := h c (hsub hc)
  set e := min (d / 2) (min (c - a) (b - c)) with he
  have he0 : 0 < e := lt_min (by linarith) (lt_min (by linarith) (by linarith))
  have e1 : e < d := (min_le_left _ _).trans_lt (by linarith)
  have e2 : e ≤ c - a := (min_le_right _ _).trans (min_le_left _ _)
  have e3 : e ≤ b - c := (min_le_right _ _).trans (min_le_right _ _)
  have h1 : g c ≤ g (c - e) := hmin (show c - e ∈ Icc a b from ⟨by linarith, by linarith⟩)
  have h2 : g c ≤ g (c + e) := hmin (show c + e ∈ Icc a b from ⟨by linarith, by linarith⟩)
  have h3 := hmid e he0 e1
  simp only [hg] at h1 h2
  linarith

/-! ## A log density in two variables -/

/-- What is asked of `f (Q, t)` for `Q` in an open interval `S`: its first and second derivatives along every line, continuous, and strictly
concave in `t`. -/
structure Smooth (S : Set ℝ) (f a b c : ℝ × ℝ → ℝ) : Prop where
  /-- it is continuous -/
  cont : ContinuousOn f (S ×ˢ univ)
  /-- along a line it has a first derivative, and that the second derivative `a u² + 2 b u v + c v²` -/
  line : ∀ Q t u v : ℝ, ∃ g : ℝ → ℝ, ∀ s, Q + s * u ∈ S → HasDerivAt (fun s => f (Q + s * u, t + s * v)) (g s) s ∧
    HasDerivAt g (a (Q + s * u, t + s * v) * u ^ 2 + 2 * b (Q + s * u, t + s * v) * (u * v) + c (Q + s * u, t + s * v) * v ^ 2) s
  ca : ContinuousOn a (S ×ˢ univ)
  cb : ContinuousOn b (S ×ˢ univ)
  cc : ContinuousOn c (S ×ˢ univ)
  neg : ∀ p ∈ S ×ˢ (univ : Set ℝ), c p < 0

variable {S : Set ℝ} {f a b c : ℝ × ℝ → ℝ}

/-- `h_QQ - h_Qt² / h_tt`, the most that `f` bends along a line on which `Q` moves by 1. -/
noncomputable def most (a b c : ℝ × ℝ → ℝ) (p : ℝ × ℝ) : ℝ := a p - b p ^ 2 / c p

lemma most_cont (h : Smooth S f a b c) : ContinuousOn (most a b c) (S ×ˢ univ) :=
  h.ca.sub ((h.cb.pow 2).div h.cc fun p hp => (h.neg p hp).ne)

/-- Near a shape `Q₀`, on a finite stretch of `t`, `f` less `(Q - Q₀)² β(t) / 2` is concave along lines, with a polynomial `β` that is little
above `most`. -/
lemma concave_near (hO : IsOpen S) (h : Smooth S f a b c) {Q₀ R e : ℝ} (hQ : Q₀ ∈ S) (he : 0 < e) :
    ∃ β : ℝ → ℝ, Continuous β ∧ ∃ d > 0, (∀ Q, |Q - Q₀| < d → Q ∈ S ∧ ∀ t ∈ Icc (-R) R, β t ≤ most a b c (Q, t) + 2 * e) ∧
      (∀ Q, |Q - Q₀| < d → ConcaveOn ℝ (Icc (-R) R) fun t => f (Q, t) - (Q - Q₀) ^ 2 * β t / 2) ∧
      ∀ τ, 0 < τ → τ < d → ∀ x ∈ Icc (-R) R, ∀ y ∈ Icc (-R) R,
        (f (Q₀ - τ, x) - τ ^ 2 * β x / 2 + (f (Q₀ + τ, y) - τ ^ 2 * β y / 2)) / 2 ≤ f (Q₀, (x + y) / 2) := by
  have hO' : IsOpen (S ×ˢ (univ : Set ℝ)) := hO.prod isOpen_univ
  -- the polynomial
  have hcB : ContinuousOn (fun t : ℝ => most a b c (Q₀, t) + e) (Icc (-R) R) := by
    refine ((most_cont h).comp (by fun_prop) fun t _ => ⟨hQ, mem_univ t⟩).add continuousOn_const
  obtain ⟨P, hP⟩ := exists_polynomial_near_of_continuousOn (-R) R _ hcB (e / 2) (by linarith)
  have hP1 : ∀ t ∈ Icc (-R) R, most a b c (Q₀, t) + e / 2 < P.eval t ∧ P.eval t < most a b c (Q₀, t) + 3 / 2 * e := fun t ht => by
    have := abs_lt.1 (hP t ht); constructor <;> linarith
  -- the two conditions, near `Q₀`
  have at_pt : ∀ {φ : ℝ × ℝ → ℝ}, ContinuousOn φ (S ×ˢ univ) → ∀ t, ContinuousAt φ (Q₀, t) := fun hφ t =>
    hφ.continuousAt (hO'.mem_nhds ⟨hQ, mem_univ t⟩)
  let A : ℝ × ℝ → ℝ := fun p => a p - P.eval p.2
  let B : ℝ × ℝ → ℝ := fun p => b p - (p.1 - Q₀) * P.derivative.eval p.2
  let C : ℝ × ℝ → ℝ := fun p => c p - (p.1 - Q₀) ^ 2 * P.derivative.derivative.eval p.2 / 2
  have pc : ∀ q : Polynomial ℝ, ∀ t : ℝ, ContinuousAt (fun p : ℝ × ℝ => q.eval p.2) (Q₀, t) := fun q t =>
    (q.continuous.comp continuous_snd).continuousAt
  have fst : ∀ t : ℝ, ContinuousAt (fun p : ℝ × ℝ => p.1 - Q₀) (Q₀, t) := fun t => (continuous_fst.sub continuous_const).continuousAt
  have hA : ∀ t, ContinuousAt A (Q₀, t) := fun t => (at_pt h.ca t).sub (pc P t)
  have hB : ∀ t, ContinuousAt B (Q₀, t) := fun t => (at_pt h.cb t).sub ((fst t).mul (pc _ t))
  have hC : ∀ t, ContinuousAt C (Q₀, t) := fun t => (at_pt h.cc t).sub ((((fst t).pow 2).mul (pc _ t)).div_const 2)
  have near : ∀ᶠ Q in 𝓝 Q₀, ∀ t ∈ Icc (-R) R, C (Q, t) < 0 ∧ 0 < A (Q, t) * C (Q, t) - B (Q, t) ^ 2 ∧ P.eval t < most a b c (Q, t) + 2 * e := by
    refine isCompact_Icc.eventually_forall_of_forall_eventually fun t ht => ?_
    have hc0 := h.neg (Q₀, t) ⟨hQ, mem_univ t⟩
    have v1 : C (Q₀, t) < 0 := by simp only [C]; simpa using hc0
    have v2 : 0 < A (Q₀, t) * C (Q₀, t) - B (Q₀, t) ^ 2 := by
      have := (hP1 t ht).1
      simp only [A, B, C, most, sub_self, zero_mul, sub_zero] at this ⊢
      have e1 : (a (Q₀, t) - b (Q₀, t) ^ 2 / c (Q₀, t)) * c (Q₀, t) = a (Q₀, t) * c (Q₀, t) - b (Q₀, t) ^ 2 := by
        field_simp [hc0.ne]
      have e2 := mul_lt_mul_of_neg_right this hc0
      have e3 : e / 2 * c (Q₀, t) < 0 := mul_neg_of_pos_of_neg (by linarith) hc0
      norm_num
      nlinarith
    have v3 : P.eval t < most a b c (Q₀, t) + 2 * e := by have := (hP1 t ht).2; linarith
    have c2 : ContinuousAt (fun p => A p * C p - B p ^ 2) (Q₀, t) := ((hA t).mul (hC t)).sub ((hB t).pow 2)
    have c3 : ContinuousAt (fun p : ℝ × ℝ => most a b c p + 2 * e - P.eval p.2) (Q₀, t) :=
      ((at_pt (most_cont h) t).add continuousAt_const).sub (pc P t)
    filter_upwards [(hC t).eventually_lt continuousAt_const v1, continuousAt_const.eventually_lt c2 v2,
      continuousAt_const.eventually_lt c3 (show (0 : ℝ) < _ by linarith)] with p q1 q2 q3
    exact ⟨q1, q2, by linarith⟩
  obtain ⟨d, hd0, hd⟩ := Metric.eventually_nhds_iff.1 (near.and (hO.mem_nhds hQ))
  refine ⟨fun t => P.eval t, P.continuous, d, hd0, fun Q hQd => ?_, fun Q hQd => ?_, fun τ hτ hτd x hx y hy => ?_⟩
  · have := hd (show dist Q Q₀ < d by rwa [Real.dist_eq])
    exact ⟨this.2, fun t ht => (this.1 t ht).2.2.le⟩
  · -- at one shape
    obtain ⟨n1, n2⟩ := hd (show dist Q Q₀ < d by rwa [Real.dist_eq])
    obtain ⟨g, hg⟩ := h.line Q 0 0 1
    simp only [mul_zero, add_zero, mul_one, zero_add] at hg
    have d1 : ∀ s, HasDerivAt (fun t => f (Q, t) - (Q - Q₀) ^ 2 * P.eval t / 2) (g s - (Q - Q₀) ^ 2 * P.derivative.eval s / 2) s := fun s =>
      (hg s n2).1.sub (((P.hasDerivAt s).const_mul _).div_const 2)
    have d2 : ∀ s, HasDerivAt (fun s => g s - (Q - Q₀) ^ 2 * P.derivative.eval s / 2) (C (Q, s)) s := fun s =>
      ((hg s n2).2.sub (((P.derivative.hasDerivAt s).const_mul _).div_const 2)).congr_deriv (by simp only [C]; ring)
    exact concaveOn_of_hasDerivWithinAt2_nonpos (convex_Icc _ _) (fun s _ => (d1 s).continuousAt.continuousWithinAt)
      (fun s _ => (d1 s).hasDerivWithinAt) (fun s _ => (d2 s).hasDerivWithinAt) fun s hs => (n1 s (interior_subset hs)).1.le
  -- along the line from `(Q₀ - τ, x)` to `(Q₀ + τ, y)`
  set v := (y - x) / 2 with hv
  set t₀ := (x + y) / 2 with ht₀
  obtain ⟨g, hg⟩ := h.line Q₀ t₀ τ v
  have ins : ∀ s ∈ Icc (-1 : ℝ) 1, |Q₀ + s * τ - Q₀| < d ∧ t₀ + s * v ∈ Icc (-R) R := by
    intro s hs
    constructor
    · rw [add_sub_cancel_left, abs_mul, abs_of_pos hτ]
      have := mul_le_mul_of_nonneg_right (abs_le.2 hs) hτ.le
      linarith
    · have e1 : t₀ + s * v = (1 - s) / 2 * x + (1 + s) / 2 * y := by rw [ht₀, hv]; ring
      rw [e1]
      exact convex_Icc (-R) R hx hy (show 0 ≤ (1 - s) / 2 by linarith [hs.2]) (show 0 ≤ (1 + s) / 2 by linarith [hs.1]) (by ring)
  have hdS := fun s hs => hd (show dist (Q₀ + s * τ) Q₀ < d by rw [Real.dist_eq]; exact (ins s hs).1)
  -- the function on it, and its second derivative
  let φ : ℝ → ℝ := fun s => f (Q₀ + s * τ, t₀ + s * v) - (s * τ) ^ 2 * P.eval (t₀ + s * v) / 2
  let φ' : ℝ → ℝ := fun s => g s - (2 * s * τ ^ 2 * P.eval (t₀ + s * v) + s ^ 2 * τ ^ 2 * (P.derivative.eval (t₀ + s * v) * v)) / 2
  have hl : ∀ s : ℝ, HasDerivAt (fun s => t₀ + s * v) v s := fun s => by simpa using ((hasDerivAt_id s).mul_const v).const_add t₀
  have hp : ∀ (q : Polynomial ℝ) (s : ℝ), HasDerivAt (fun s => q.eval (t₀ + s * v)) (q.derivative.eval (t₀ + s * v) * v) s := fun q s =>
    HasDerivAt.comp (h₂ := fun z => q.eval z) s (q.hasDerivAt (t₀ + s * v)) (hl s)
  have d1 : ∀ s ∈ Icc (-1 : ℝ) 1, HasDerivAt φ (φ' s) s := by
    intro s hs
    have hsq : HasDerivAt (fun s : ℝ => (s * τ) ^ 2) (2 * s * τ ^ 2) s :=
      (((hasDerivAt_id s).mul_const τ).pow 2).congr_deriv (by simp only [id]; push_cast; ring)
    refine ((hg s (hdS s hs).2).1.sub ((hsq.mul (hp P s)).div_const 2)).congr_deriv ?_
    simp only [φ']; ring
  have d2 : ∀ s ∈ Icc (-1 : ℝ) 1, HasDerivAt φ' (A (Q₀ + s * τ, t₀ + s * v) * τ ^ 2 + 2 * B (Q₀ + s * τ, t₀ + s * v) * (τ * v) +
      C (Q₀ + s * τ, t₀ + s * v) * v ^ 2) s := by
    intro s hs
    have h1 : HasDerivAt (fun s : ℝ => 2 * s * τ ^ 2) (2 * τ ^ 2) s := by
      simpa using ((hasDerivAt_id s).const_mul 2).mul_const (τ ^ 2)
    have h2 : HasDerivAt (fun s : ℝ => s ^ 2 * τ ^ 2) (2 * s * τ ^ 2) s :=
      ((hasDerivAt_pow 2 s).mul_const (τ ^ 2)).congr_deriv (by push_cast; ring)
    refine ((hg s (hdS s hs).2).2.sub (((h1.mul (hp P s)).add (h2.mul ((hp P.derivative s).mul_const v))).div_const 2)).congr_deriv ?_
    simp only [A, B, C]; ring
  have conc : ConcaveOn ℝ (Icc (-1 : ℝ) 1) φ := by
    refine concaveOn_of_hasDerivWithinAt2_nonpos (convex_Icc _ _) (fun s hs => (d1 s hs).continuousAt.continuousWithinAt)
      (fun s hs => (d1 s (interior_subset hs)).hasDerivWithinAt) (fun s hs => (d2 s (interior_subset hs)).hasDerivWithinAt) fun s hs => ?_
    have hs' := interior_subset hs
    obtain ⟨q1, q2, -⟩ := (hdS s hs').1 _ (ins s hs').2
    set A' := A (Q₀ + s * τ, t₀ + s * v)
    set B' := B (Q₀ + s * τ, t₀ + s * v)
    set C' := C (Q₀ + s * τ, t₀ + s * v)
    have e1 : C' * (A' * τ ^ 2 + 2 * B' * (τ * v) + C' * v ^ 2) = (C' * v + B' * τ) ^ 2 + (A' * C' - B' ^ 2) * τ ^ 2 := by ring
    by_contra! hpos
    have e2 := mul_neg_of_neg_of_pos q1 hpos
    rw [e1] at e2
    have : 0 ≤ (C' * v + B' * τ) ^ 2 + (A' * C' - B' ^ 2) * τ ^ 2 := by positivity
    linarith
  have := conc.2 (x := -1) (y := 1) ⟨le_rfl, by norm_num⟩ ⟨by norm_num, le_rfl⟩ (show (0 : ℝ) ≤ 1 / 2 by norm_num)
    (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
  simp only [smul_eq_mul, φ] at this
  have e1 : Q₀ + -1 * τ = Q₀ - τ := by ring
  have e2 : Q₀ + 1 * τ = Q₀ + τ := by ring
  have e3 : t₀ + -1 * v = x := by rw [ht₀, hv]; ring
  have e4 : t₀ + 1 * v = y := by rw [ht₀, hv]; ring
  have e5 : (1 / 2 * -1 + 1 / 2 * 1 : ℝ) = 0 := by norm_num
  rw [e1, e2, e3, e4, e5] at this
  simp only [zero_mul, add_zero] at this
  nlinarith

/-! ## The best ends of a range -/

/-- The integral over the range `[e₁, e₂]`, times `exp (-(m₁ e₁ + m₂ e₂))`: the log of it is the row's term less the held slopes times the ends. -/
noncomputable def held (f : ℝ × ℝ → ℝ) (m : ℝ × ℝ) (Q : ℝ) (e : ℝ × ℝ) : ℝ :=
  (∫ t in e.1..e.2, exp (f (Q, t))) * exp (-(m.1 * e.1 + m.2 * e.2))

/-- The highest value over the ends in `P`. -/
noncomputable def best (f : ℝ × ℝ → ℝ) (m : ℝ × ℝ) (P : Set (ℝ × ℝ)) (Q : ℝ) : ℝ := sSup (held f m Q '' P)

variable {m : ℝ × ℝ} {P : Set (ℝ × ℝ)} {R K : ℝ}

lemma held_eq (hf : ContinuousOn f (S ×ˢ univ)) (x : ↥(S ×ˢ (univ : Set (ℝ × ℝ)))) : held f m x.1.1 x.1.2 =
    ((∫ t in (0 : ℝ)..x.1.2.2, exp (f (x.1.1, t))) - ∫ t in (0 : ℝ)..x.1.2.1, exp (f (x.1.1, t))) * exp (-(m.1 * x.1.2.1 + m.2 * x.1.2.2)) := by
  have hc : Continuous fun t => exp (f (x.1.1, t)) :=
    continuous_exp.comp (hf.comp_continuous (by fun_prop : Continuous fun t : ℝ => (x.1.1, t)) fun t => ⟨x.2.1, mem_univ t⟩)
  rw [held, intervalIntegral.integral_interval_sub_left (hc.intervalIntegrable _ _) (hc.intervalIntegrable _ _)]

lemma held_cont (hf : ContinuousOn f (S ×ˢ univ)) : ContinuousOn (fun p : ℝ × (ℝ × ℝ) => held f m p.1 p.2) (S ×ˢ univ) := by
  rw [continuousOn_iff_continuous_restrict]
  have h1 : Continuous (Function.uncurry fun (x : ↥(S ×ˢ (univ : Set (ℝ × ℝ)))) (t : ℝ) => exp (f (x.1.1, t))) :=
    continuous_exp.comp (hf.comp_continuous (by fun_prop : Continuous fun p : ↥(S ×ˢ (univ : Set (ℝ × ℝ))) × ℝ => (p.1.1.1, p.2))
      fun p => ⟨p.1.2.1, mem_univ _⟩)
  have h2 : Continuous fun x : ↥(S ×ˢ (univ : Set (ℝ × ℝ))) => ∫ t in (0 : ℝ)..x.1.2.2, exp (f (x.1.1, t)) :=
    intervalIntegral.continuous_parametric_intervalIntegral_of_continuous h1 (by fun_prop)
  have h3 : Continuous fun x : ↥(S ×ˢ (univ : Set (ℝ × ℝ))) => ∫ t in (0 : ℝ)..x.1.2.1, exp (f (x.1.1, t)) :=
    intervalIntegral.continuous_parametric_intervalIntegral_of_continuous h1 (by fun_prop)
  have h4 : Continuous fun x : ↥(S ×ˢ (univ : Set (ℝ × ℝ))) => exp (-(m.1 * x.1.2.1 + m.2 * x.1.2.2)) := by fun_prop
  exact ((h2.sub h3).mul h4).congr fun x => (held_eq hf x).symm

lemma slice_cont (hf : ContinuousOn f (S ×ˢ univ)) {Q : ℝ} (hQ : Q ∈ S) : Continuous fun t => f (Q, t) :=
  hf.comp_continuous (by fun_prop) fun t => ⟨hQ, mem_univ t⟩

lemma held_pos (hf : ContinuousOn f (S ×ˢ univ)) {Q : ℝ} (hQ : Q ∈ S) {e : ℝ × ℝ} (he : e.1 < e.2) : 0 < held f m Q e :=
  mul_pos (intervalIntegral.intervalIntegral_pos_of_pos ((slice_cont hf hQ).rexp.intervalIntegrable _ _) (fun _ => exp_pos _) he) (exp_pos _)

/-- There are best ends, and between them is a stretch. -/
lemma exists_best (hf : ContinuousOn f (S ×ˢ univ)) (hP : IsCompact P) (hle : ∀ e ∈ P, e.1 ≤ e.2) (hne : ∃ e ∈ P, e.1 < e.2) {Q : ℝ} (hQ : Q ∈ S) :
    ∃ e ∈ P, e.1 < e.2 ∧ (∀ e' ∈ P, held f m Q e' ≤ held f m Q e) ∧ best f m P Q = held f m Q e := by
  obtain ⟨e₀, he₀, h₀⟩ := hne
  have hc : ContinuousOn (held f m Q) P :=
    ((held_cont hf).comp_continuous (f := fun e => (Q, e)) (by fun_prop) fun e => ⟨hQ, mem_univ e⟩).continuousOn
  obtain ⟨e, he, hmax⟩ := hP.exists_isMaxOn ⟨e₀, he₀⟩ hc
  have hmax : ∀ e' ∈ P, held f m Q e' ≤ held f m Q e := fun e' he' => hmax he'
  refine ⟨e, he, lt_of_le_of_ne (hle e he) fun h => ?_, hmax, ?_⟩
  · have h1 := (held_pos (m := m) hf hQ h₀).trans_le (hmax _ he₀)
    rw [held, h, intervalIntegral.integral_same, zero_mul] at h1
    exact lt_irrefl _ h1
  · exact IsGreatest.csSup_eq ⟨⟨e, he, rfl⟩, by rintro _ ⟨e', he', rfl⟩; exact hmax e' he'⟩

lemma le_best (hf : ContinuousOn f (S ×ˢ univ)) (hP : IsCompact P) (hle : ∀ e ∈ P, e.1 ≤ e.2) (hne : ∃ e ∈ P, e.1 < e.2) {Q : ℝ} (hQ : Q ∈ S)
    {e : ℝ × ℝ} (he : e ∈ P) : held f m Q e ≤ best f m P Q := by
  obtain ⟨e₀, -, -, hmax, hb⟩ := exists_best (m := m) hf hP hle hne hQ
  rw [hb]; exact hmax e he

/-- Jensen's inequality for the exponential, in the form used here. -/
lemma mean_exp {g β : ℝ → ℝ} (hg : Continuous g) (hβ : Continuous β) {x y κ θ : ℝ} (hxy : x < y) (hθ : 0 ≤ θ)
    (hm : ∫ t in x..y, β t * exp (g t) ≤ κ * ∫ t in x..y, exp (g t)) :
    exp (-(θ * κ)) * ∫ t in x..y, exp (g t) ≤ ∫ t in x..y, exp (g t - θ * β t) := by
  have ci : ∀ {φ : ℝ → ℝ}, Continuous φ → IntervalIntegrable φ volume x y := fun h => h.intervalIntegrable _ _
  have h1 : ∫ t in x..y, exp (-(θ * κ)) * ((1 + θ * κ) * exp (g t) - θ * (β t * exp (g t))) ≤ ∫ t in x..y, exp (g t - θ * β t) := by
    refine intervalIntegral.integral_mono_on hxy.le (ci (by fun_prop)) (ci (by fun_prop)) fun t _ => ?_
    have := add_one_le_exp (θ * κ - θ * β t)
    have e : exp (g t - θ * β t) = exp (-(θ * κ)) * (exp (g t) * exp (θ * κ - θ * β t)) := by rw [← exp_add, ← exp_add]; congr 1; ring
    rw [e]
    refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
    nlinarith [mul_le_mul_of_nonneg_left this (exp_pos (g t)).le]
  refine le_trans ?_ h1
  rw [intervalIntegral.integral_const_mul]
  refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
  rw [intervalIntegral.integral_sub (ci (by fun_prop)) (ci (by fun_prop)), intervalIntegral.integral_const_mul,
    intervalIntegral.integral_const_mul]
  nlinarith [mul_le_mul_of_nonneg_left hm hθ]

/-- **Lemma 4** of larger_families.rst as it is used. The ends of a range are in a convex and compact set `P` of ends within `[-R, R]`, with the
slopes `m` held. If at every shape `Q` and at the best ends there the mean of `most = h_QQ - h_Qt² / h_tt` over the range, by the density `e^f`, is
at most `K`, then the log of the best is concave less `K Q² / 2`: its second derivative is at most `K`. -/
theorem families_range_bend (hO : IsOpen S) (hS : Convex ℝ S) (h : Smooth S f a b c) (hP : IsCompact P) (hPc : Convex ℝ P)
    (hPR : ∀ e ∈ P, -R ≤ e.1 ∧ e.1 ≤ e.2 ∧ e.2 ≤ R) (hne : ∃ e ∈ P, e.1 < e.2)
    (hK : ∀ Q ∈ S, ∀ e ∈ P, e.1 < e.2 → (∀ e' ∈ P, held f m Q e' ≤ held f m Q e) →
      ∫ t in e.1..e.2, most a b c (Q, t) * exp (f (Q, t)) ≤ K * ∫ t in e.1..e.2, exp (f (Q, t))) :
    ConcaveOn ℝ S fun Q => log (best f m P Q) - K * Q ^ 2 / 2 := by
  have hle : ∀ e ∈ P, e.1 ≤ e.2 := fun e he => (hPR e he).2.1
  -- a little more than `K`
  have more : ∀ K' > K, ConcaveOn ℝ S fun Q => log (best f m P Q) - K' * Q ^ 2 / 2 := by
    intro K' hK'
    refine concave_of_middles hS (fun Q₀ hQ₀ y hy => ?_) fun q hq => ?_
    · obtain ⟨e, he, hlt, -, hb⟩ := exists_best (m := m) h.cont hP hle hne hQ₀
      have hc : ContinuousOn (fun Q => log (held f m Q e) - K' * Q ^ 2 / 2) S := by
        have h1 : ContinuousOn (fun Q => held f m Q e) S := (held_cont h.cont).comp (f := fun Q => (Q, e)) (by fun_prop) fun Q hQ => ⟨hQ, mem_univ e⟩
        exact (h1.log fun Q hQ => (held_pos h.cont hQ hlt).ne').sub (by fun_prop)
      simp only [hb] at hy
      have := (hc Q₀ hQ₀).eventually (lt_mem_nhds hy)
      filter_upwards [this, self_mem_nhdsWithin] with Q h1 hQ
      refine h1.trans_le (sub_le_sub_right (log_le_log (held_pos h.cont hQ hlt) (le_best h.cont hP hle hne hQ he)) _)
    · set ε := (K' - K) / 4 with hε
      have hε0 : 0 < ε := by rw [hε]; linarith
      obtain ⟨β, hβ, d, hd, near, conc, mid⟩ := concave_near (R := R) hO h hq hε0
      refine ⟨d, hd, fun τ hτ hτd => ?_⟩
      have n1 : |q - τ - q| < d := by rw [show q - τ - q = -τ by ring, abs_neg, abs_of_pos hτ]; exact hτd
      have n2 : |q + τ - q| < d := by rw [show q + τ - q = τ by ring, abs_of_pos hτ]; exact hτd
      obtain ⟨S1, b1⟩ := near _ n1
      obtain ⟨S2, b2⟩ := near _ n2
      obtain ⟨e₁, he₁, l1, max1, B1⟩ := exists_best (m := m) h.cont hP hle hne S1
      obtain ⟨e₂, he₂, l2, max2, B2⟩ := exists_best (m := m) h.cont hP hle hne S2
      -- one side
      have side : ∀ Q ∈ S, (∀ t ∈ Icc (-R) R, β t ≤ most a b c (Q, t) + 2 * ε) → ∀ e ∈ P, e.1 < e.2 →
          (∀ e' ∈ P, held f m Q e' ≤ held f m Q e) → exp (-(τ ^ 2 / 2 * (K + 2 * ε))) * ∫ t in e.1..e.2, exp (f (Q, t)) ≤
            ∫ t in e.1..e.2, exp (f (Q, t) - τ ^ 2 / 2 * β t) := by
        intro Q hQ hb e he hlt hmax
        have fc := slice_cont h.cont hQ
        have mc := slice_cont (most_cont h) hQ
        refine mean_exp fc hβ hlt (by positivity) ?_
        have h1 : ∫ t in e.1..e.2, β t * exp (f (Q, t)) ≤ ∫ t in e.1..e.2, (most a b c (Q, t) * exp (f (Q, t)) + 2 * ε * exp (f (Q, t))) := by
          refine intervalIntegral.integral_mono_on hlt.le ((hβ.mul fc.rexp).intervalIntegrable _ _)
            (((mc.mul fc.rexp).add (continuous_const.mul fc.rexp)).intervalIntegrable _ _) fun t ht => ?_
          have := mul_le_mul_of_nonneg_right (hb t ⟨(hPR e he).1.trans ht.1, ht.2.trans (hPR e he).2.2⟩) (exp_pos (f (Q, t))).le
          linarith
        have i1 : IntervalIntegrable (fun t => most a b c (Q, t) * exp (f (Q, t))) volume e.1 e.2 := (mc.mul fc.rexp).intervalIntegrable _ _
        have i2 : IntervalIntegrable (fun t => 2 * ε * exp (f (Q, t))) volume e.1 e.2 := (continuous_const.mul fc.rexp).intervalIntegrable _ _
        rw [intervalIntegral.integral_add i1 i2, intervalIntegral.integral_const_mul] at h1
        have := hK Q hQ e he hlt hmax
        linarith
      have s1 := side _ S1 b1 e₁ he₁ l1 max1
      have s2 := side _ S2 b2 e₂ he₂ l2 max2
      -- the two at the middle
      set e₀ : ℝ × ℝ := ((e₁.1 + e₂.1) / 2, (e₁.2 + e₂.2) / 2) with he₀
      have hm₀ : e₀ ∈ P := by
        have := hPc he₁ he₂ (show (0 : ℝ) ≤ 1 / 2 by norm_num) (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
        have e : (1 / 2 : ℝ) • e₁ + (1 / 2 : ℝ) • e₂ = e₀ := by
          ext <;> simp only [he₀, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul] <;> ring
        rwa [e] at this
      let F : ℝ → ℝ × ℝ → ℝ → ℝ := fun Q e => indicator (Icc e.1 e.2) fun t => exp (f (Q, t) - (Q - q) ^ 2 * β t / 2)
      have Fc : ∀ Q ∈ S, Continuous fun t => exp (f (Q, t) - (Q - q) ^ 2 * β t / 2) := fun Q hQ =>
        ((slice_cont h.cont hQ).sub ((continuous_const.mul hβ).div_const 2)).rexp
      have Fi : ∀ Q ∈ S, ∀ e, Integrable (F Q e) := fun Q hQ e => (Fc Q hQ).integrableOn_Icc.integrable_indicator measurableSet_Icc
      have F0 : ∀ Q e t, 0 ≤ F Q e t := fun Q e t => indicator_nonneg (fun _ _ => (exp_pos _).le) t
      have Fb : ∀ Q ∈ S, ∀ e, BddAbove (range (F Q e)) := by
        intro Q hQ e
        obtain ⟨M, hM⟩ := (isCompact_Icc (a := e.1) (b := e.2)).bddAbove_image (Fc Q hQ).continuousOn
        refine ⟨max M 0, ?_⟩
        rintro _ ⟨t, rfl⟩
        by_cases ht : t ∈ Icc e.1 e.2
        · simp only [F, indicator_of_mem ht]; exact (hM ⟨t, ht, rfl⟩).trans (le_max_left _ _)
        · simp only [F, indicator_of_notMem ht]; exact le_max_right _ _
      have Fl : ∀ Q, |Q - q| < d → ∀ e ∈ P, LogConcave (F Q e) := by
        intro Q hQ e he
        refine ⟨F0 Q e, fun x y s t hs ht hst => ?_⟩
        by_cases hx : x ∈ Icc e.1 e.2
        swap
        · simp only [F, indicator_of_notMem hx]; rw [zero_rpow hs.ne', zero_mul]; exact F0 Q e _
        by_cases hy : y ∈ Icc e.1 e.2
        swap
        · simp only [F, indicator_of_notMem hy]; rw [zero_rpow ht.ne', mul_zero]; exact F0 Q e _
        have hxy := convex_Icc e.1 e.2 hx hy hs.le ht.le hst
        simp only [F, indicator_of_mem hx, indicator_of_mem hy, indicator_of_mem hxy]
        rw [← exp_mul, ← exp_mul, ← exp_add, exp_le_exp]
        have in' : ∀ z ∈ Icc e.1 e.2, z ∈ Icc (-R) R := fun z hz => ⟨(hPR e he).1.trans hz.1, hz.2.trans (hPR e he).2.2⟩
        have := (conc Q hQ).2 (in' x hx) (in' y hy) hs.le ht.le hst
        simp only [smul_eq_mul] at this ⊢
        linarith
      have key := families_prekopa_line (h := F q e₀) (Fl _ n1 e₁ he₁) (Fl _ n2 e₂ he₂) (F0 q e₀) (Fb _ S1 e₁) (Fb _ S2 e₂)
        (Fi _ S1 e₁) (Fi _ S2 e₂) (Fi _ hq e₀) (show (0 : ℝ) < 1 / 2 by norm_num) (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num) fun x y => by
          by_cases hx : x ∈ Icc e₁.1 e₁.2
          swap
          · simp only [F, indicator_of_notMem hx]; rw [zero_rpow (by norm_num), zero_mul]; exact F0 q e₀ _
          by_cases hy : y ∈ Icc e₂.1 e₂.2
          swap
          · simp only [F, indicator_of_notMem hy]; rw [zero_rpow (by norm_num), mul_zero]; exact F0 q e₀ _
          have hxy : 1 / 2 * x + 1 / 2 * y ∈ Icc e₀.1 e₀.2 := by
            simp only [he₀]; constructor <;> linarith [hx.1, hx.2, hy.1, hy.2]
          simp only [F, indicator_of_mem hx, indicator_of_mem hy, indicator_of_mem hxy]
          rw [← exp_mul, ← exp_mul, ← exp_add, exp_le_exp]
          have := mid τ hτ hτd x ⟨(hPR e₁ he₁).1.trans hx.1, hx.2.trans (hPR e₁ he₁).2.2⟩ y
            ⟨(hPR e₂ he₂).1.trans hy.1, hy.2.trans (hPR e₂ he₂).2.2⟩
          have e1 : (1 / 2 * x + 1 / 2 * y : ℝ) = (x + y) / 2 := by ring
          have e2 : q - τ - q = -τ := by ring
          have e3 : q + τ - q = τ := by ring
          rw [e1, e2, e3, sub_self]
          norm_num
          linarith
      -- the integrals
      have Fint : ∀ Q e, e.1 ≤ e.2 → ∫ t, F Q e t = ∫ t in e.1..e.2, exp (f (Q, t) - (Q - q) ^ 2 * β t / 2) := fun Q e hle => by
        rw [integral_indicator measurableSet_Icc, integral_Icc_eq_integral_Ioc, ← intervalIntegral.integral_of_le hle]
      rw [Fint _ _ l1.le, Fint _ _ l2.le, Fint _ _ (hle e₀ hm₀)] at key
      have i1 : ∫ t in e₁.1..e₁.2, exp (f (q - τ, t) - (q - τ - q) ^ 2 * β t / 2) = ∫ t in e₁.1..e₁.2, exp (f (q - τ, t) - τ ^ 2 / 2 * β t) := by
        congr 1; ext t; congr 1; ring
      have i2 : ∫ t in e₂.1..e₂.2, exp (f (q + τ, t) - (q + τ - q) ^ 2 * β t / 2) = ∫ t in e₂.1..e₂.2, exp (f (q + τ, t) - τ ^ 2 / 2 * β t) := by
        congr 1; ext t; congr 1; ring
      have i0 : ∫ t in e₀.1..e₀.2, exp (f (q, t) - (q - q) ^ 2 * β t / 2) = ∫ t in e₀.1..e₀.2, exp (f (q, t)) := by
        congr 1; ext t; congr 1; ring
      rw [i1, i2, i0] at key
      set I1 := ∫ t in e₁.1..e₁.2, exp (f (q - τ, t)) with hI1
      set I2 := ∫ t in e₂.1..e₂.2, exp (f (q + τ, t)) with hI2
      set I0 := ∫ t in e₀.1..e₀.2, exp (f (q, t)) with hI0
      have p1 : 0 < I1 := intervalIntegral.intervalIntegral_pos_of_pos ((slice_cont h.cont S1).rexp.intervalIntegrable _ _) (fun _ => exp_pos _) l1
      have p2 : 0 < I2 := intervalIntegral.intervalIntegral_pos_of_pos ((slice_cont h.cont S2).rexp.intervalIntegrable _ _) (fun _ => exp_pos _) l2
      have l0 : e₀.1 < e₀.2 := by simp only [he₀]; linarith
      have p0 : 0 < I0 := intervalIntegral.intervalIntegral_pos_of_pos ((slice_cont h.cont hq).rexp.intervalIntegrable _ _) (fun _ => exp_pos _) l0
      set x := exp (-(τ ^ 2 / 2 * (K + 2 * ε))) with hx
      have x0 : 0 < x := exp_pos _
      have all : (x * I1) ^ (1 / 2 : ℝ) * (x * I2) ^ (1 / 2 : ℝ) ≤ I0 :=
        (mul_le_mul (rpow_le_rpow (by positivity) s1 (by norm_num)) (rpow_le_rpow (by positivity) s2 (by norm_num)) (by positivity)
          (rpow_nonneg ((by positivity : 0 ≤ x * I1).trans s1) _)).trans key
      have L := log_le_log (by positivity) all
      rw [log_mul (by positivity) (by positivity), log_rpow (by positivity), log_rpow (by positivity), log_mul x0.ne' p1.ne',
        log_mul x0.ne' p2.ne', hx, log_exp] at L
      have L0 := log_le_log (held_pos (m := m) h.cont hq l0) (le_best (m := m) h.cont hP hle hne hq hm₀)
      rw [B1, B2]
      rw [held, log_mul p0.ne' (exp_pos _).ne', log_exp] at L0
      rw [held, held, log_mul p1.ne' (exp_pos _).ne', log_mul p2.ne' (exp_pos _).ne', log_exp, log_exp]
      have hττ : 0 < τ ^ 2 := by positivity
      have hdiff : 0 < τ ^ 2 * (K' - K - 2 * ε) := mul_pos hττ (by rw [hε]; linarith)
      simp only [he₀] at L0
      nlinarith
  refine ⟨hS, fun x hx y hy s t hs ht hst => ?_⟩
  simp only [smul_eq_mul]
  set D := |((s * x + t * y) ^ 2 - s * x ^ 2 - t * y ^ 2) / 2| with hD
  have hD0 : 0 ≤ D := abs_nonneg _
  refine le_of_forall_pos_le_add fun e he => ?_
  have := (more (K + e / (D + 1)) (by have : 0 < e / (D + 1) := by positivity
                                      linarith)).2 hx hy hs ht hst
  simp only [smul_eq_mul] at this
  have h2 : e / (D + 1) * -(((s * x + t * y) ^ 2 - s * x ^ 2 - t * y ^ 2) / 2) ≤ e := by
    calc _ ≤ e / (D + 1) * (D + 1) := mul_le_mul_of_nonneg_left ((neg_le_abs _).trans (by linarith)) (by positivity)
      _ = e := div_mul_cancel₀ e (by positivity)
  linarith

end Surpyval.LargerFamiliesMiddle

#print axioms Surpyval.LargerFamiliesMiddle.concave_of_middles
#print axioms Surpyval.LargerFamiliesMiddle.families_range_bend
