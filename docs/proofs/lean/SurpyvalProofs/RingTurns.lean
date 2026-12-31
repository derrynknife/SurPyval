import Mathlib

/-!
# Turns round 0, and the zeros inside a loop

What `docs/proofs/turning_count.rst` calls the argument principle, for the two loops that the page goes round: an ellipse
`μ + h cosh (s + i θ)` and a circle. A function that is analytic on what the loop holds, and not 0 on the loop, turns round 0
along the loop as many times as it has zeros inside, each as often as it counts (`turns_eq_zeros`).
-/

open Set Filter Topology Complex
open scoped Real

namespace Surpyval.RingTurns

/-- `f` turns round 0 `n` times as `θ` goes from 0 to `2 π`: along it a continuous log of `f` grows by `2 π i n`. -/
def Turns (f : ℝ → ℂ) (n : ℤ) : Prop :=
  ∃ L : ℝ → ℂ, Continuous L ∧ (∀ θ, exp (L θ) = f θ) ∧ L (2 * π) - L 0 = n * (2 * π * I)

lemma log_along {X : Type*} [TopologicalSpace X] [SimplyConnectedSpace X] [LocallyPathConnectedSpace X] {f : X → ℂ} (hf : Continuous f)
    (h0 : ∀ x, f x ≠ 0) : ∃ L : X → ℂ, Continuous L ∧ ∀ x, exp (L x) = f x := by
  obtain ⟨x₀⟩ : Nonempty X := inferInstance
  obtain ⟨L, ⟨-, hL⟩, -⟩ := isCoveringMapOn_exp.existsUnique_continuousMap_lifts ⟨f, hf⟩ (exp_log (h0 x₀)) (fun x => h0 x)
  exact ⟨L, L.continuous, fun x => congrFun hL x⟩

/-- Two continuous logs of one function differ by a number. -/
lemma logs_differ {X : Type*} [TopologicalSpace X] [PreconnectedSpace X] {L L' : X → ℂ} (hL : Continuous L) (hL' : Continuous L')
    (h : ∀ x, exp (L x) = exp (L' x)) (x y : X) : L x - L' x = L y - L' y := by
  have := isCoveringMap_exp.eq_of_comp_eq (g₂ := fun x => L' x + (L y - L' y)) hL (hL'.add continuous_const)
    (funext fun x => Subtype.ext (show exp (L x) = exp (L' x + (L y - L' y)) by rw [exp_add, exp_sub, h y, div_self (exp_ne_zero _), mul_one, h x])) y (by ring)
  rw [congrFun this x]; ring

lemma Turns.unique {f : ℝ → ℂ} {n m : ℤ} (h : Turns f n) (h' : Turns f m) : n = m := by
  obtain ⟨L, cL, eL, dL⟩ := h
  obtain ⟨M, cM, eM, dM⟩ := h'
  have := logs_differ cL cM (fun θ => by rw [eL, eM]) (2 * π) 0
  have e : (n : ℂ) * (2 * π * I) = m * (2 * π * I) := by rw [← dL, ← dM]; linear_combination this
  exact_mod_cast mul_right_cancel₀ two_pi_I_ne_zero e

lemma Turns.mul {f g : ℝ → ℂ} {n m : ℤ} (h : Turns f n) (h' : Turns g m) : Turns (fun θ => f θ * g θ) (n + m) := by
  obtain ⟨L, cL, eL, dL⟩ := h
  obtain ⟨M, cM, eM, dM⟩ := h'
  exact ⟨fun θ => L θ + M θ, cL.add cM, fun θ => by rw [exp_add, eL, eM], by push_cast; linear_combination dL + dM⟩

/-- A loop `γ` about the set `D`, all that is used of it: `D` is compact and in one piece; a function that is continuous and not 0 on
`D` does not turn along `γ`; and the distance from a point of `D` that is not on `γ` turns once. -/
structure Loop (D : Set ℂ) (γ : ℝ → ℂ) : Prop where
  compact : IsCompact D
  one_piece : IsPreconnected D
  on : ∀ θ, γ θ ∈ D
  cont : Continuous γ
  fill : ∀ g : ℂ → ℂ, ContinuousOn g D → (∀ z ∈ D, g z ≠ 0) → Turns (fun θ => g (γ θ)) 0
  once : ∀ z ∈ D, (∀ θ, γ θ ≠ z) → Turns (fun θ => γ θ - z) 1

/-- A loop that can be drawn together inside `D` to a line that is gone along and back. -/
lemma fill_of {D : Set ℂ} {γ : ℝ → ℂ} {Φ : ℝ × ℝ → ℂ} (hΦ : Continuous Φ) (inside : ∀ p, Φ p ∈ D) (closed : ∀ t, Φ (t, 2 * π) = Φ (t, 0))
    (back : ∀ θ, Φ (0, 2 * π - θ) = Φ (0, θ)) {t : ℝ} (edge : ∀ θ, Φ (t, θ) = γ θ) (g : ℂ → ℂ) (hg : ContinuousOn g D)
    (h0 : ∀ z ∈ D, g z ≠ 0) : Turns (fun θ => g (γ θ)) 0 := by
  obtain ⟨L, cL, eL⟩ := log_along (hg.comp_continuous hΦ inside) fun p => h0 _ (inside p)
  refine ⟨fun θ => L (t, θ), by fun_prop, fun θ => by rw [eL, Function.comp, edge], ?_⟩
  have a := logs_differ (L := fun t => L (t, 2 * π)) (L' := fun t => L (t, 0)) (by fun_prop) (by fun_prop)
    (fun t => by simp only [eL, Function.comp, closed]) t 0
  have b := logs_differ (L := fun θ => L (0, 2 * π - θ)) (L' := fun θ => L (0, θ)) (by fun_prop) (by fun_prop)
    (fun θ => by simp only [eL, Function.comp, back]) 0 π
  simp only [sub_zero, show 2 * π - π = π by ring, sub_self] at a b
  simp only [a, b]; simp

section zeros

variable {D : Set ℂ} {γ : ℝ → ℂ} {f : ℂ → ℂ}

lemma order_finite (E : Loop D γ) (hf : AnalyticOnNhd ℂ f D) (h0 : f (γ 0) ≠ 0) {z : ℂ} (hz : z ∈ D) : analyticOrderAt f z ≠ ⊤ := by
  refine hf.analyticOrderAt_ne_top_of_isPreconnected E.one_piece (E.on 0) hz ?_
  rw [((hf _ (E.on 0)).analyticOrderAt_eq_zero).mpr h0]; simp

lemma zeros_finite (E : Loop D γ) (hf : AnalyticOnNhd ℂ f D) (h0 : f (γ 0) ≠ 0) : {z | z ∈ D ∧ f z = 0}.Finite := by
  by_contra inf
  obtain ⟨z, hz, acc⟩ := Set.Infinite.exists_accPt_of_subset_isCompact inf E.compact fun z hz => hz.1
  refine order_finite E hf h0 hz (analyticOrderAt_eq_top.mpr ((hf z hz).frequently_zero_iff_eventually_zero.mp ?_))
  exact (accPt_iff_frequently_nhdsNE.mp acc).mono fun y hy => hy.2

lemma dslope_analytic {z₀ : ℂ} {z : ℂ} (hf : AnalyticAt ℂ f z) : AnalyticAt ℂ (dslope f z₀) z := by
  obtain ⟨s, hs, hd⟩ := hf.exists_mem_nhds_analyticOnNhd
  obtain ⟨u, us, ou, zu⟩ := mem_nhds_iff.mp hs
  by_cases e : z = z₀
  · subst e
    exact ((differentiableOn_dslope (ou.mem_nhds zu)).mpr (hd.mono us).differentiableOn).analyticAt (ou.mem_nhds zu)
  · refine AnalyticAt.congr ?_ (dslope_eventuallyEq_slope_of_ne f e).symm
    have : slope f z₀ = fun w => (w - z₀)⁻¹ * (f w - f z₀) := by ext w; rw [slope_def_module, smul_eq_mul]
    rw [this]
    exact ((analyticAt_id.sub analyticAt_const).inv (sub_ne_zero.mpr e)).mul (hf.sub analyticAt_const)

lemma turns_of_sum (E : Loop D γ) (Z : Finset ℂ) (n : ℕ) : ∀ f : ℂ → ℂ, AnalyticOnNhd ℂ f D → (∀ θ, f (γ θ) ≠ 0) → (∀ z ∈ Z, z ∈ D) →
    (∀ z ∈ D, f z = 0 → z ∈ Z) → ∑ z ∈ Z, analyticOrderNatAt f z = n → Turns (fun θ => f (γ θ)) n := by
  induction n with
  | zero =>
    intro f hf h0 ZD all sum
    refine E.fill f hf.continuousOn fun z hz e => ?_
    have := (Finset.sum_eq_zero_iff.mp sum) z (all z hz e)
    have a := (hf z hz).analyticOrderAt_ne_zero.mpr e
    rw [← Nat.cast_analyticOrderNatAt (order_finite E hf (h0 0) hz), this] at a
    exact a rfl
  | succ n ih =>
    intro f hf h0 ZD all sum
    obtain ⟨z₀, hz₀, ne⟩ : ∃ z ∈ Z, analyticOrderNatAt f z ≠ 0 := by
      by_contra! hc
      rw [Finset.sum_eq_zero hc] at sum; omega
    have fz : f z₀ = 0 := apply_eq_zero_of_analyticOrderNatAt_ne_zero ne
    have eq : ∀ z, f z = (z - z₀) * dslope f z₀ z := fun z => by
      have := sub_smul_dslope f z₀ z
      rw [smul_eq_mul, fz, sub_zero] at this; exact this.symm
    have hg : AnalyticOnNhd ℂ (dslope f z₀) D := fun z hz => dslope_analytic (hf z hz)
    have g0 : ∀ θ, dslope f z₀ (γ θ) ≠ 0 := fun θ e => h0 θ (by rw [eq, e, mul_zero])
    have fe : f = (fun z => z - z₀) * dslope f z₀ := funext eq
    have ord : ∀ z ∈ Z, analyticOrderNatAt f z = (if z = z₀ then 1 else 0) + analyticOrderNatAt (dslope f z₀) z := fun z hz => by
      have la : AnalyticAt ℂ (fun z => z - z₀) z := analyticAt_id.sub analyticAt_const
      have lo : analyticOrderAt (fun z => z - z₀) z = if z = z₀ then 1 else 0 := by
        split_ifs with e
        · subst e; exact analyticOrderAt_id_sub_const_self
        · exact analyticOrderAt_id_sub_const_of_ne e
      have := analyticOrderNatAt_mul la (hg z (ZD z hz)) (by rw [lo]; split_ifs <;> simp) (order_finite E hg (g0 0) (ZD z hz))
      rw [← fe] at this
      rw [this]; congr 1
      rw [analyticOrderNatAt, lo]; split_ifs <;> rfl
    have sum' : ∑ z ∈ Z, analyticOrderNatAt (dslope f z₀) z = n := by
      rw [Finset.sum_congr rfl ord, Finset.sum_add_distrib, Finset.sum_ite_eq' Z z₀, ite_eq_left hz₀] at sum; omega
    have one := E.once z₀ (ZD z₀ hz₀) fun θ e => h0 θ (by rw [e, fz])
    have rest := ih _ hg g0 ZD (fun z hz e => all z hz (by rw [eq, e, mul_zero])) sum'
    have := one.mul rest
    convert this using 2
    · exact eq _
    · push_cast; ring

/-- **The argument principle** for a loop. A function that is analytic on what the loop holds and not 0 on the loop has finitely many zeros
there, and turns round 0 along the loop as many times as they are, each as often as it counts. -/
theorem turns_eq_zeros (E : Loop D γ) (hf : AnalyticOnNhd ℂ f D) (h0 : ∀ θ, f (γ θ) ≠ 0) :
    ∃ Z : Finset ℂ, (∀ z, z ∈ Z ↔ z ∈ D ∧ f z = 0) ∧ (∀ z ∈ Z, 1 ≤ analyticOrderNatAt f z) ∧
      Turns (fun θ => f (γ θ)) ((∑ z ∈ Z, analyticOrderNatAt f z : ℕ) : ℤ) := by
  have fin := zeros_finite E hf (h0 0)
  refine ⟨fin.toFinset, fun z => by simp, fun z hz => ?_, turns_of_sum E _ _ f hf h0 (fun z hz => by simp at hz; exact hz.1) (fun z hz e => by simp [hz, e]) rfl⟩
  simp only [Finite.mem_toFinset, mem_ofPred_eq] at hz
  have a := (hf z hz.1).analyticOrderAt_ne_zero.mpr hz.2
  rw [← Nat.cast_analyticOrderNatAt (order_finite E hf (h0 0) hz.1)] at a
  exact Nat.one_le_iff_ne_zero.mpr fun e => a (by rw [e]; rfl)

end zeros

/-! ## The two loops -/

/-- The ellipse about `μ`: `μ + h cosh (s + i θ)`. -/
noncomputable def ring (μ h s θ : ℝ) : ℂ := μ + h * cosh (s + θ * I)

/-- What it holds, with the edge. -/
noncomputable def inRing (μ h s : ℝ) : Set ℂ := (fun w : ℂ => μ + h * cosh w) '' {w | |w.re| ≤ s}

lemma one_sub_exp_slit {w : ℂ} (h : 0 < w.re) : 1 - exp (-w) ∈ slitPlane := by
  refine Or.inl ?_
  have a : ‖exp (-w)‖ < 1 := by rw [norm_exp, neg_re]; exact Real.exp_lt_one_iff.mpr (by linarith)
  have b := (re_le_norm (exp (-w))).trans_lt a
  rw [sub_re, one_re]; linarith

lemma ring_loop (μ : ℝ) {h s : ℝ} (hh : 0 < h) (hs : 0 < s) : Loop (inRing μ h s) (ring μ h s) where
  compact := by
    have : inRing μ h s = (fun p : ℝ × ℝ => (μ : ℂ) + h * cosh (p.1 + p.2 * I)) '' (Icc (-s) s ×ˢ Icc 0 (2 * π)) := by
      ext z; constructor
      · rintro ⟨w, hw, rfl⟩
        obtain ⟨y, hy, k, hk⟩ : ∃ y ∈ Ico 0 (2 * π), ∃ k : ℤ, w.im = y + k * (2 * π) := by
          refine ⟨toIcoMod Real.two_pi_pos 0 w.im, by simpa using toIcoMod_mem_Ico Real.two_pi_pos 0 w.im, toIcoDiv Real.two_pi_pos 0 w.im, ?_⟩
          have := toIcoMod_add_toIcoDiv_zsmul Real.two_pi_pos 0 w.im
          rw [zsmul_eq_mul] at this; exact this.symm
        refine ⟨(w.re, y), ⟨abs_le.mp hw, hy.1, hy.2.le⟩, ?_⟩
        have : w = (w.re + y * I) + k * (2 * π * I) := by
          conv_lhs => rw [← re_add_im w, hk]
          push_cast; ring
        simp only
        conv_rhs => rw [this]
        simp only [Complex.cosh, neg_add, exp_add, exp_int_mul_two_pi_mul_I, ← neg_mul, ← Int.cast_neg, mul_one]
      · rintro ⟨⟨x, y⟩, ⟨hx, -⟩, rfl⟩
        exact ⟨x + y * I, by simpa [abs_le] using hx, rfl⟩
    rw [this]
    exact (isCompact_Icc.prod isCompact_Icc).image (by fun_prop)
  one_piece := by
    refine IsPreconnected.image ?_ _ (by fun_prop)
    have : {w : ℂ | |w.re| ≤ s} = re ⁻¹' Icc (-s) s := by ext w; simp [abs_le]
    rw [this]
    exact ((convex_Icc (-s) s).linear_preimage reLm).isPreconnected
  on θ := ⟨s + θ * I, by simp [abs_of_pos hs], rfl⟩
  cont := by unfold ring; fun_prop
  fill g hg h0 := by
    have inside : ∀ p : ℝ × ℝ, (μ : ℂ) + h * cosh ((max 0 (min p.1 s) : ℝ) + p.2 * I) ∈ inRing μ h s := fun p => by
      have : |max 0 (min p.1 s)| ≤ s := by rw [abs_of_nonneg (le_max_left _ _)]; exact max_le hs.le (min_le_right _ _)
      exact ⟨(max 0 (min p.1 s) : ℝ) + p.2 * I, by simpa using this, rfl⟩
    have around : ∀ v : ℂ, cosh (v + 2 * π * I) = cosh v := fun v => by
      simp only [Complex.cosh, neg_add, exp_add, exp_neg, exp_two_pi_mul_I, mul_one, inv_one]
    refine fill_of (Φ := fun p : ℝ × ℝ => (μ : ℂ) + h * cosh ((max 0 (min p.1 s) : ℝ) + p.2 * I)) (by fun_prop) inside (fun t => ?_) (fun θ => ?_) (t := s) (fun θ => ?_) g hg h0
    · simp only
      rw [← around ((max 0 (min t s) : ℝ) + ((0 : ℝ) : ℂ) * I)]; congr 3; push_cast; ring
    · simp only [min_eq_left hs.le, max_self, ofReal_zero, zero_add]
      rw [← cosh_neg, ← around (-(((2 * π - θ : ℝ) : ℂ) * I))]; congr 3; push_cast; ring
    · simp only [min_self, max_eq_right hs.le]; rfl
  once := by
    rintro _ ⟨w, hw, rfl⟩ off
    have hw : |w.re| ≤ s := hw
    have lt : |w.re| < s := by
      refine lt_of_le_of_ne hw fun e => ?_
      rcases abs_choice w.re with a | a
      · refine off w.im ?_
        simp only [ring]; rw [← e, a, re_add_im]
      · refine off (-w.im) ?_
        simp only [ring]; rw [← e, a, ← cosh_neg]
        congr 3; conv_rhs => rw [← re_add_im w]
        push_cast; ring
    have lt := abs_lt.mp lt
    have p : ∀ θ : ℝ, 0 < ((s : ℂ) + θ * I + w).re := fun θ => by simp; linarith
    have m : ∀ θ : ℝ, 0 < ((s : ℂ) + θ * I - w).re := fun θ => by simp; linarith
    refine ⟨fun θ => Real.log (h / 2) + (s + θ * I) + log (1 - exp (-(s + θ * I + w))) + log (1 - exp (-(s + θ * I - w))), ?_, fun θ => ?_, ?_⟩
    · refine ((by fun_prop : Continuous fun θ : ℝ => ((Real.log (h / 2) : ℝ) : ℂ) + (s + θ * I)).add ?_).add ?_
      · exact Continuous.clog (by fun_prop) fun θ => one_sub_exp_slit (p θ)
      · exact Continuous.clog (by fun_prop) fun θ => one_sub_exp_slit (m θ)
    · rw [exp_add, exp_add, exp_add, exp_log (slitPlane_ne_zero (one_sub_exp_slit (p θ))), exp_log (slitPlane_ne_zero (one_sub_exp_slit (m θ))),
        ← ofReal_exp, Real.exp_log (by positivity)]
      simp only [ring, Complex.cosh, neg_add, neg_sub, exp_add, exp_sub, exp_neg]
      have := exp_ne_zero (s : ℂ); have := exp_ne_zero (θ * I); have := exp_ne_zero w
      push_cast; field_simp; ring
    · have e : ∀ v : ℂ, exp (-(s + ((2 * π : ℝ) : ℂ) * I + v)) = exp (-(s + ((0 : ℝ) : ℂ) * I + v)) := fun v => by
        rw [show -((s : ℂ) + ((2 * π : ℝ) : ℂ) * I + v) = -(s + ((0 : ℝ) : ℂ) * I + v) - 2 * π * I by push_cast; ring, exp_sub, exp_two_pi_mul_I, div_one]
      simp only [sub_eq_add_neg, e]; push_cast; ring

/-- A circle. -/
lemma circle_loop (c : ℂ) {r : ℝ} (hr : 0 < r) : Loop (Metric.closedBall c r) fun θ : ℝ => c + r * exp (θ * I) where
  compact := isCompact_closedBall c r
  one_piece := (convex_closedBall c r).isPreconnected
  on θ := by simp [norm_exp_ofReal_mul_I, abs_of_pos hr]
  cont := by fun_prop
  fill g hg h0 := by
    have inside : ∀ p : ℝ × ℝ, c + (max 0 (min p.1 r) : ℝ) * exp (p.2 * I) ∈ Metric.closedBall c r := fun p => by
      have : |max 0 (min p.1 r)| ≤ r := by rw [abs_of_nonneg (le_max_left _ _)]; exact max_le hr.le (min_le_right _ _)
      simpa [norm_exp_ofReal_mul_I] using this
    refine fill_of (Φ := fun p : ℝ × ℝ => c + (max 0 (min p.1 r) : ℝ) * exp (p.2 * I)) (by fun_prop) inside (fun t => ?_) (fun θ => ?_) (t := r) (fun θ => ?_) g hg h0
    · simp only [ofReal_mul, ofReal_ofNat, exp_two_pi_mul_I, ofReal_zero, zero_mul, exp_zero]
    · simp [min_eq_left hr.le]
    · simp only [min_self, max_eq_right hr.le]
  once := by
    intro z hz off
    have lt : ‖z - c‖ < r := by
      refine lt_of_le_of_ne (by simpa [dist_eq_norm] using hz) fun e => off (z - c).arg ?_
      rw [← e, norm_mul_exp_arg_mul_I]; ring
    have r0 : (r : ℂ) ≠ 0 := ofReal_ne_zero.mpr hr.ne'
    have slit : ∀ θ : ℝ, 1 - (z - c) / r * exp (-(θ * I)) ∈ slitPlane := fun θ => by
      refine Or.inl ?_
      have a : ‖(z - c) / r * exp (-(θ * I))‖ < 1 := by
        rw [norm_mul, norm_div, norm_real, Real.norm_of_nonneg hr.le, ← neg_mul, ← ofReal_neg, norm_exp_ofReal_mul_I, mul_one]
        exact (div_lt_one hr).mpr lt
      have b := (re_le_norm _).trans_lt a
      rw [sub_re, one_re]; linarith
    refine ⟨fun θ => Real.log r + θ * I + log (1 - (z - c) / r * exp (-(θ * I))), ?_, fun θ => ?_, ?_⟩
    · exact (by fun_prop : Continuous fun θ : ℝ => ((Real.log r : ℝ) : ℂ) + θ * I).add (Continuous.clog (by fun_prop) slit)
    · rw [exp_add, exp_add, exp_log (slitPlane_ne_zero (slit θ)), ← ofReal_exp, Real.exp_log hr, exp_neg]
      have := exp_ne_zero (θ * I)
      field_simp; ring
    · have : exp (-(((2 * π : ℝ) : ℂ) * I)) = exp (-(((0 : ℝ) : ℂ) * I)) := by
        rw [exp_neg, exp_neg]; push_cast; rw [exp_two_pi_mul_I, zero_mul, exp_zero]
      simp only [this]; push_cast; ring

end Surpyval.RingTurns
