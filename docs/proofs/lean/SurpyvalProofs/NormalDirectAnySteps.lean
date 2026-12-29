import SurpyvalProofs.NormalDirectRate
import SurpyvalProofs.NormalDirectLook

/-!
# Halved Newton steps where the third slope is bounded by the 3/2 power of the second

For any `Fall` of `NormalDirectSteps.lean` with `|q'''| ≤ Λ q''^(3/2)` along every line (`Fall.Tame`), as `docs/proofs/normal_direct_any.rst` has it: the second slope falls no faster than `e^(-Λ t)`, which is what Theorem 1 of that page needs; and steps that are never cut at `b = 0` go to the lowest
point, without a word on what `G` does near `b = 0` (part (4) of the proof of its Theorem 2, by another way).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.NormalDirectSteps

variable {m : Type*} [Fintype m] {S : Fall m} {θ θs h : m → ℝ} {Λ : ℝ}

/-- The third slope along any line is at most `Λ` times the 3/2 power of the second. -/
def Fall.Tame (S : Fall m) (Λ : ℝ) : Prop :=
  ∀ θ ∈ S.Dom, ∀ h, ∃ c, HasDerivAt (fun t : ℝ => h ⬝ᵥ (S.H (θ + t • h) *ᵥ h)) c 0 ∧ |c| ≤ Λ * √(h ⬝ᵥ (S.H θ *ᵥ h)) ^ 3

/-- One over the root of the second slope changes at a rate of at most `Λ / 2`. -/
lemma Fall.Smooth.root_moves (hS : S.Smooth) (hT : S.Tame Λ) (h0 : h ≠ 0) {T : ℝ} (hD : ∀ t ∈ Icc 0 T, θ + t • h ∈ S.Dom) {t : ℝ} (ht : t ∈ Icc 0 T) :
    |1 / √(h ⬝ᵥ (S.H (θ + t • h) *ᵥ h)) - 1 / √(h ⬝ᵥ (S.H θ *ᵥ h))| ≤ Λ / 2 * t := by
  set q : ℝ → ℝ := fun t => h ⬝ᵥ (S.H (θ + t • h) *ᵥ h) with hq
  have pos : ∀ t ∈ Icc 0 T, 0 < q t := fun t ht => hS.quad_pos (hD t ht) h0
  have d : ∀ t ∈ Icc 0 T, ∃ e, HasDerivAt (fun t => 1 / √(q t)) e t ∧ |e| ≤ Λ / 2 := fun t ht => by
    obtain ⟨c, hc, hb⟩ := hT _ (hD t ht) h
    have b : HasDerivAt (fun s : ℝ => s - t) 1 t := (hasDerivAt_id t).sub_const t
    have c' := HasDerivAt.comp t (h₂ := fun s : ℝ => h ⬝ᵥ (S.H (θ + t • h + s • h) *ᵥ h)) (by rw [sub_self]; exact hc) b
    rw [mul_one] at c'
    have dq : HasDerivAt q c t := c'.congr_of_eventuallyEq (Eventually.of_forall fun s => by
      simp only [hq, Function.comp]; rw [show θ + t • h + (s - t) • h = θ + s • h by module])
    have p := pos t ht
    have r := sqrt_pos.2 p
    have dr := (dq.sqrt p.ne').inv r.ne'
    refine ⟨_, dr.congr_of_eventuallyEq (Eventually.of_forall fun s => by simp [one_div]), ?_⟩
    have e : -(c / (2 * √(q t))) / √(q t) ^ 2 = -(c / (2 * √(q t) ^ 3)) := by field_simp
    rw [e, abs_neg, abs_div, abs_of_pos (show 0 < 2 * √(q t) ^ 3 by positivity), div_le_iff₀ (by positivity)]
    calc |c| ≤ Λ * √(q t) ^ 3 := hb
      _ = _ := by ring
  choose! e he hb using d
  have sub : Icc 0 t ⊆ Icc 0 T := Icc_subset_Icc le_rfl ht.2
  have k := (convex_Icc (0 : ℝ) t).norm_image_sub_le_of_norm_hasDerivWithin_le (f := fun t => 1 / √(q t)) (f' := e) (C := Λ / 2) (fun x hx => (he x (sub hx)).hasDerivWithinAt)
    (fun x hx => by rw [Real.norm_eq_abs]; exact hb x (sub hx)) (left_mem_Icc.2 ht.1) (right_mem_Icc.2 ht.1)
  simp only [hq, zero_smul, add_zero, sub_zero, Real.norm_eq_abs, abs_of_nonneg ht.1] at k
  exact k

/-- So the second slope falls no faster than `e^(-Λ t)`, along a line with `|h| = 1`. -/
lemma Fall.Smooth.slow_line (hS : S.Smooth) (hT : S.Tame Λ) (h1 : S.len θ h = 1) {T : ℝ} (hD : ∀ t ∈ Icc 0 T, θ + t • h ∈ S.Dom) {t : ℝ} (ht : t ∈ Icc 0 T) :
    exp (-(Λ * t)) ≤ h ⬝ᵥ (S.H (θ + t • h) *ᵥ h) := by
  have h0 : h ≠ 0 := fun e => by rw [e] at h1; simp [Fall.len] at h1
  have k := (abs_le.1 (hS.root_moves hT h0 hD ht)).2
  have p := hS.quad_pos (hD t ht) h0
  rw [show √(h ⬝ᵥ (S.H θ *ᵥ h)) = 1 from h1, div_one] at k
  set q := h ⬝ᵥ (S.H (θ + t • h) *ᵥ h)
  have r := sqrt_pos.2 p
  have a : 1 / √q ≤ exp (Λ * t / 2) := by linarith [add_one_le_exp (Λ * t / 2)]
  have b : exp (-(Λ * t / 2)) ≤ √q := by
    rw [Real.exp_neg, inv_eq_one_div]
    rw [div_le_iff₀ r] at a
    rwa [div_le_iff₀ (exp_pos _), mul_comm]
  have := pow_le_pow_left₀ (exp_pos _).le b 2
  rw [sq_sqrt p.le, ← Real.exp_natCast_mul] at this
  refine le_trans (le_of_eq ?_) this
  congr 1; push_cast; ring

/-- Near the lowest value is near the lowest point. -/
lemma Fall.Smooth.near_of_low (hS : S.Smooth) (hs : S.Lowest θs) {ε : ℝ} (hε : 0 < ε) : ∃ δ > 0, ∀ θ ∈ S.Dom, S.G θ < S.G θs + δ → ‖θ - θs‖ < ε := by
  rcases subsingleton_or_nontrivial (m → ℝ) with hsub | hnon
  · exact ⟨1, one_pos, fun θ _ _ => by rw [Subsingleton.elim (θ - θs) 0, norm_zero]; exact hε⟩
  obtain ⟨r, hr, hball⟩ := Metric.nhds_basis_closedBall.mem_iff.1 (S.isOpen_dom.mem_nhds hs.1)
  set ρ := min r (ε / 2) with hρd
  have hρ : 0 < ρ := lt_min hr (half_pos hε)
  have hball' : Metric.closedBall θs ρ ⊆ S.Dom := (Metric.closedBall_subset_closedBall (min_le_left _ _)).trans hball
  obtain ⟨q, hq, hmin⟩ := (isCompact_sphere θs ρ).exists_isMinOn (NormedSpace.sphere_nonempty.2 hρ.le) (hS.cG.mono (Metric.sphere_subset_closedBall.trans hball'))
  have hqD := hball' (Metric.sphere_subset_closedBall hq)
  have hqs : q ≠ θs := fun e => by rw [e] at hq; simp at hq; exact hρ.ne hq
  have up : S.G θs < S.G q := by
    refine lt_of_le_of_ne (hs.2 q hqD) fun e => hqs ?_
    exact (hS.one_lowest hs ⟨hqD, fun θ' h' => e ▸ hs.2 θ' h'⟩).symm
  refine ⟨S.G q - S.G θs, sub_pos.2 up, fun θ hθ hc => ?_⟩
  by_contra hfar
  have L0 : ρ < ‖θ - θs‖ := by linarith [min_le_right r (ε / 2), not_lt.1 hfar]
  have L1 : 0 < ‖θ - θs‖ := hρ.trans L0
  set s := ρ / ‖θ - θs‖ with hsd
  have s0 : 0 < s := div_pos hρ L1
  have s1 : s ≤ 1 := (div_le_one L1).2 L0.le
  have on : (1 - s) • θs + s • θ ∈ Metric.sphere θs ρ := by
    rw [mem_sphere_iff_norm, show (1 - s) • θs + s • θ - θs = s • (θ - θs) by module, norm_smul, Real.norm_of_nonneg s0.le, hsd]
    field_simp
  have a := hmin on
  have b := hS.strictConvexOn.convexOn.2 hs.1 hθ (sub_nonneg.2 s1) s0.le (by ring)
  simp only [smul_eq_mul, mem_ofPred_eq] at a b
  have low := hs.2 θ hθ
  nlinarith

variable [DecidableEq m]

/-- The step is *cut*: the whole of it would bring `b` to 0 or below. -/
def Fall.Cut (S : Fall m) (θ : m → ℝ) : Prop := S.edge ∧ S.v ⬝ᵥ (θ + S.dir θ) ≤ 0

lemma Fall.uncut_mem (h : ¬ S.Cut θ) : θ + S.dir θ ∈ S.Dom := fun hE => not_le.1 fun h' => h ⟨hE, h'⟩

/-- A step that is not cut brings `G` down by at least `min(0.45 λ², λ / Λ) / 20`. -/
lemma Fall.Smooth.uncut_falls (hS : S.Smooth) (hΛ : 0 < Λ) (hT : S.Tame Λ) (hθ : θ ∈ S.Dom) (hc : ¬ S.Cut θ) (h0 : 0 < S.dec2 θ) :
    S.G (S.newton θ) ≤ S.G θ - min (0.45 * S.dec2 θ) (√(S.dec2 θ) / Λ) / 20 := by
  set s := S.dir θ with hsd
  set l := √(S.dec2 θ) with hl
  have l0 : 0 < l := sqrt_pos.2 h0
  have l2 : l ^ 2 = S.dec2 θ := sq_sqrt h0.le
  have s0 : s ≠ 0 := fun e => by
    have := hS.dec2_quad hθ; rw [← hsd, e] at this; simp at this; linarith
  have mem : ∀ t ∈ Icc (0 : ℝ) 1, θ + t • s ∈ S.Dom := fun t ht => S.line_mem hθ (S.uncut_mem hc) ht.1 ht.2
  set τ := min 0.45 (1 / (Λ * l)) with hτ
  have τ0 : 0 < τ := lt_min (by norm_num) (by positivity)
  have τ1 : τ ≤ 0.45 := min_le_left _ _
  have τ2 : Λ * l * τ ≤ 1 := by
    have := mul_le_mul_of_nonneg_left (min_le_right 0.45 (1 / (Λ * l))) (show 0 ≤ Λ * l by positivity)
    rwa [mul_one_div, div_self (by positivity)] at this
  -- the second slope is at most `4 λ²` up to there
  have small : ∀ t ∈ Icc 0 τ, s ⬝ᵥ (S.H (θ + t • s) *ᵥ s) ≤ 4 * S.dec2 θ := fun t ht => by
    have ht1 : t ∈ Icc (0 : ℝ) 1 := ⟨ht.1, ht.2.trans (τ1.trans (by norm_num))⟩
    have k := (abs_le.1 (hS.root_moves hT s0 mem ht1)).1
    rw [hS.dec2_quad hθ, ← hl] at k
    have p := hS.quad_pos (mem t ht1) s0
    set q := s ⬝ᵥ (S.H (θ + t • s) *ᵥ s)
    have r := sqrt_pos.2 p
    have a : Λ / 2 * t ≤ 1 / (2 * l) := by
      rw [le_div_iff₀ (by positivity)]
      have := mul_le_mul_of_nonneg_left ht.2 (show 0 ≤ Λ * l by positivity)
      linarith
    have b : 1 / (2 * l) ≤ 1 / √q := by
      have e : 1 / l = 1 / (2 * l) + 1 / (2 * l) := by field_simp; norm_num
      linarith
    have c := (one_div_le_one_div (by positivity) r).1 b
    have := pow_le_pow_left₀ r.le c 2
    rw [sq_sqrt p.le, mul_pow, l2] at this
    linarith
  -- so every length up to `τ` is enough
  have enough : ∀ r, 0 < r → r ≤ τ → S.Enough θ r := fun r hr hrτ => by
    have sub : ∀ t ∈ Icc 0 r, t ∈ Icc 0 τ ∧ t ∈ Icc (0 : ℝ) 1 := fun t ht => ⟨⟨ht.1, ht.2.trans hrτ⟩, ⟨ht.1, ht.2.trans (hrτ.trans (τ1.trans (by norm_num)))⟩⟩
    have a1 : AntitoneOn (fun t : ℝ => S.g (θ + t • s) ⬝ᵥ s - 4 * S.dec2 θ * t) (Icc 0 r) := by
      have dd : ∀ t ∈ Icc 0 r, HasDerivAt (fun t : ℝ => S.g (θ + t • s) ⬝ᵥ s - 4 * S.dec2 θ * t) (s ⬝ᵥ (S.H (θ + t • s) *ᵥ s) - 4 * S.dec2 θ) t := fun t ht =>
        ((hS.line2 (mem t (sub t ht).2) s).sub ((hasDerivAt_id t).const_mul (4 * S.dec2 θ))).congr_deriv (by rw [mul_one])
      refine antitoneOn_of_deriv_nonpos (convex_Icc 0 r) (fun t ht => (dd t ht).continuousAt.continuousWithinAt) (fun t ht => (dd t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
      rw [(dd t (interior_subset ht)).deriv]; linarith [small t (sub t (interior_subset ht)).1]
    have slope : ∀ t ∈ Icc 0 r, S.g (θ + t • s) ⬝ᵥ s ≤ -S.dec2 θ + 4 * S.dec2 θ * t := fun t ht => by
      have := a1 (left_mem_Icc.2 hr.le) ht ht.1
      simp only [zero_smul, add_zero, mul_zero, sub_zero] at this
      rw [hsd, S.dec2_eq, ← hsd] at this; linarith
    have a2 : AntitoneOn (fun t : ℝ => S.G (θ + t • s) - (-S.dec2 θ * t + 2 * S.dec2 θ * t ^ 2)) (Icc 0 r) := by
      have dd : ∀ t ∈ Icc 0 r, HasDerivAt (fun t : ℝ => S.G (θ + t • s) - (-S.dec2 θ * t + 2 * S.dec2 θ * t ^ 2)) (S.g (θ + t • s) ⬝ᵥ s - (-S.dec2 θ + 4 * S.dec2 θ * t)) t := fun t ht => by
        have b := ((hasDerivAt_id t).const_mul (-S.dec2 θ)).add ((hasDerivAt_pow 2 t).const_mul (2 * S.dec2 θ))
        refine ((hS.line1 (mem t (sub t ht).2)).sub b).congr_deriv ?_
        push_cast; ring
      refine antitoneOn_of_deriv_nonpos (convex_Icc 0 r) (fun t ht => (dd t ht).continuousAt.continuousWithinAt) (fun t ht => (dd t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
      rw [(dd t (interior_subset ht)).deriv]; linarith [slope t (interior_subset ht)]
    have := a2 (left_mem_Icc.2 hr.le) (right_mem_Icc.2 hr.le) hr.le
    simp only [zero_smul, add_zero, mul_zero, sub_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow] at this
    show S.G (θ + r • S.dir θ) ≤ _
    rw [← hsd]
    have r2 : r ≤ 0.45 := hrτ.trans τ1
    have : 2 * S.dec2 θ * r ^ 2 ≤ 0.9 * (r * S.dec2 θ) := by nlinarith [mul_pos hr h0]
    linarith
  obtain ⟨-, p, fall⟩ := hS.newton_spec hθ
  -- the length is more than half of `τ`
  have len : τ / 2 ≤ S.stepLen θ := by
    have first : S.firstLen θ = 1 := ite_eq_right hc
    rcases (hS.halved_spec hθ (S.firstLen_spec hθ).1).2 with h1 | ⟨no, -⟩
    · rw [Fall.stepLen, h1, pow_zero, div_one, first]; linarith
    · by_contra hlt
      exact no (enough _ (by unfold Fall.stepLen at p; linarith) (by unfold Fall.stepLen at hlt; linarith))
  have e : min (0.45 * S.dec2 θ) (l / Λ) = τ * S.dec2 θ := by
    rw [hτ, min_mul_of_nonneg _ _ h0.le, ← l2]; congr 1; field_simp
  rw [e]
  have := mul_le_mul_of_nonneg_right len h0.le
  linarith

/-- Steps that are never cut go to the lowest point. -/
theorem Fall.Smooth.uncut_seq (hS : S.Smooth) (hΛ : 0 < Λ) (hT : S.Tame Λ) (hs : S.Lowest θs) {x : ℕ → m → ℝ} (h0 : x 0 ∈ S.Dom) (hx : ∀ i, x (i + 1) = S.newton (x i)) (hc : ∀ i, ¬ S.Cut (x i)) :
    (∀ i, x i ∈ S.Dom) ∧ Tendsto x atTop (𝓝 θs) := by
  have mem : ∀ i, x i ∈ S.Dom := fun i => by
    induction i with
    | zero => exact h0
    | succ i ih => rw [hx]; exact (hS.newton_spec ih).1
  refine ⟨mem, ?_⟩
  let f : ℕ → ℝ := fun i => min (0.45 * S.dec2 (x i)) (√(S.dec2 (x i)) / Λ)
  have f0 : ∀ i, 0 ≤ f i := fun i => le_min (mul_nonneg (by norm_num) (hS.dec2_nonneg (mem i))) (div_nonneg (sqrt_nonneg _) hΛ.le)
  have step : ∀ i, S.G (x (i + 1)) ≤ S.G (x i) - f i / 20 := fun i => by
    rw [hx]
    rcases (hS.dec2_nonneg (mem i)).eq_or_lt with h | h
    · have : f i = 0 := by simp only [f]; rw [← h]; simp
      rw [this]
      obtain ⟨-, -, c⟩ := hS.newton_spec (mem i)
      rw [← h] at c; linarith
    · exact hS.uncut_falls hΛ hT (mem i) (hc i) h
  have anti : Antitone fun i => S.G (x i) := antitone_nat_of_succ_le fun i => by have := step i; have := f0 i; linarith
  have hl := tendsto_atTop_ciInf anti ⟨S.G θs, by rintro _ ⟨i, rfl⟩; exact hs.2 _ (mem i)⟩
  -- `λ` goes to 0
  have hf : Tendsto f atTop (𝓝 0) := by
    have d := (hl.sub ((tendsto_add_atTop_iff_nat 1).2 hl)).const_mul 20
    rw [sub_self, mul_zero] at d
    exact squeeze_zero f0 (fun i => by have := step i; linarith) d
  have hdec : Tendsto (fun i => S.dec (x i) * Λ) atTop (𝓝 0) := by
    have key : ∀ i, S.dec (x i) = √(S.dec2 (x i)) := fun i => rfl
    rw [Metric.tendsto_atTop]
    intro ε hε
    obtain ⟨N, hN⟩ := (Metric.tendsto_atTop.1 hf) (min (0.45 * (ε / Λ) ^ 2) (ε / Λ / Λ)) (lt_min (by positivity) (by positivity))
    refine ⟨N, fun i hi => ?_⟩
    have h := hN i hi
    rw [Real.dist_eq, sub_zero, abs_of_nonneg (f0 i)] at h
    rw [Real.dist_eq, sub_zero, key, abs_of_nonneg (mul_nonneg (sqrt_nonneg _) hΛ.le), ← lt_div_iff₀ hΛ]
    by_contra hge
    have hge := not_lt.1 hge
    have h2 : (ε / Λ) ^ 2 ≤ S.dec2 (x i) := by
      have := pow_le_pow_left₀ (by positivity) hge 2
      rwa [sq_sqrt (hS.dec2_nonneg (mem i))] at this
    refine absurd h (not_lt.2 (le_min ?_ ?_))
    · exact (min_le_left _ _).trans (by linarith)
    · exact (min_le_right _ _).trans (div_le_div_of_nonneg_right hge hΛ.le)
  -- so `G` goes to its lowest value
  have off : ∀ᶠ i in atTop, S.G (x i) - S.G θs ≤ offBy (S.dec (x i) * Λ) / Λ ^ 2 := by
    filter_upwards [hdec.eventually (gt_mem_nhds one_pos)] with i hi
    by_cases e : x i = θs
    · rw [e, sub_self]
      have z : S.dec θs = 0 := by rw [Fall.dec, hS.slope_lowest hs]; simp [Fall.reach]
      rw [z]; simp [offBy]
    · have hH := hS.pos _ (mem i)
      set h := θs - x i with hh
      have h0 : h ≠ 0 := sub_ne_zero.2 (Ne.symm e)
      have p := S.len_pos hH h0
      have a : S.len (x i) ((S.len (x i) h)⁻¹ • h) = 1 := by rw [S.len_smul _ h (inv_nonneg.2 p.le), inv_mul_cancel₀ p.ne']
      have b : S.len (x i) h • ((S.len (x i) h)⁻¹ • h) = h := by rw [smul_smul, mul_inv_cancel₀ p.ne', one_smul]
      have dom : ∀ t ∈ Icc 0 (S.len (x i) h), x i + t • ((S.len (x i) h)⁻¹ • h) ∈ S.Dom := fun t ht => by
        rw [smul_smul]
        refine S.line_mem (mem i) (by rw [hh, add_sub_cancel]; exact hs.1) (mul_nonneg ht.1 (inv_nonneg.2 p.le)) ?_
        rw [← div_eq_mul_inv, div_le_one p]; exact ht.2
      have := hS.off_along (mem i) hΛ hi a p.le fun t ht => ⟨dom t ht, hS.slow_line hT a dom ht⟩
      rwa [b, hh, add_sub_cancel] at this
  have lim : Tendsto (fun i => offBy (S.dec (x i) * Λ) / Λ ^ 2) atTop (𝓝 0) := by
    have c : ContinuousAt offBy 0 := by
      unfold offBy
      have : ContinuousAt (fun u : ℝ => 1 - u) 0 := by fun_prop
      exact continuousAt_id.add (this.mul (this.log (by norm_num)))
    have z : offBy 0 = 0 := by simp [offBy]
    have := (c.tendsto.comp hdec).div_const (Λ ^ 2)
    rwa [z, zero_div] at this
  rw [Metric.tendsto_atTop]
  intro ε hε
  obtain ⟨δ, hδ, near⟩ := hS.near_of_low hs hε
  obtain ⟨N, hN⟩ := eventually_atTop.1 (off.and (lim.eventually (gt_mem_nhds hδ)))
  refine ⟨N, fun i hi => ?_⟩
  obtain ⟨a, b⟩ := hN i hi
  rw [dist_eq_norm]
  exact near _ (mem i) (by linarith)

end Surpyval.NormalDirectSteps

#print axioms Surpyval.NormalDirectSteps.Fall.Smooth.slow_line
#print axioms Surpyval.NormalDirectSteps.Fall.Smooth.uncut_seq
