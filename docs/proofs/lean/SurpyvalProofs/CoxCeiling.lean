import SurpyvalProofs.CoxSubcohort
import SurpyvalProofs.CoxFits

/-!
# The ceiling behind "verified"

`docs/proofs/cox.rst`, Theorem 7: from the slope and the information where a search stopped, how far the highest value can be
above, and that there is one best answer; for Breslow's, Efron's and Kalbfleisch and Prentice's ties, for the fits of
Theorem 4, and for Self-Prentice's form.
-/

open Real Set Filter Topology Matrix
open Surpyval.CoxHill Surpyval.CoxLogSum Surpyval.CoxEvents Surpyval.CoxExact Surpyval.CoxRows Surpyval.CoxSubcohort

namespace Surpyval.CoxCeiling

/-! ## On a line -/

/-- the height of the ceiling over `rho²`, for `y = lam rho`: highest where `e^(-s) = 1 - y` -/
lemma top_value {y s : ℝ} (hy : y < 1) : y * s - (exp (-s) + s - 1) ≤ y + (1 - y) * log (1 - y) := by
  have h0 : 0 < 1 - y := by linarith
  have h1 := add_one_le_exp (-s - log (1 - y))
  rw [exp_sub, exp_log h0, le_div_iff₀ h0] at h1
  linarith

/-- The step of the proof: a function whose second derivative starts at -1, whose slope starts at most at `lam` and whose
third derivative is at most `rho` times the second in size is below the curve of the page. -/
lemma line_bound {q q1 q2 q3 : ℝ → ℝ} {lam rho : ℝ} (hr : 0 < rho)
    (hq : ∀ t, HasDerivAt q (q1 t) t ∧ HasDerivAt q1 (q2 t) t ∧ HasDerivAt q2 (q3 t) t ∧ |q3 t| ≤ rho * -q2 t)
    (h2 : q2 0 = -1) (h1 : q1 0 ≤ lam) {t : ℝ} (ht : 0 ≤ t) :
    q t - q 0 ≤ lam * t - (exp (-(rho * t)) + rho * t - 1) / rho ^ 2 := by
  have hE : ∀ t : ℝ, HasDerivAt (fun t => exp (-(rho * t))) (-rho * exp (-(rho * t))) t := fun t => by
    have := ((hasDerivAt_id t).const_mul rho).neg.exp
    exact this.congr_deriv (by simp; ring)
  -- `-q2 ≥ e^(-rho t)`
  have s1 : ∀ t : ℝ, 0 ≤ t → exp (-(rho * t)) ≤ -q2 t := fun t ht => by
    have hm : Monotone fun t => -q2 t * exp (rho * t) := by
      refine monotone_of_hasDerivAt_nonneg (f' := fun t => (-q3 t - rho * q2 t) * exp (rho * t)) (fun t => ?_) fun t => ?_
      · have he := ((hasDerivAt_id t).const_mul rho).exp
        exact ((hq t).2.2.1.neg.mul he).congr_deriv (by simp; ring)
      · have := (abs_le.mp (hq t).2.2.2).2
        exact mul_nonneg (by linarith) (exp_pos _).le
    have h := hm ht
    simp only [h2, neg_neg, mul_zero, exp_zero, mul_one] at h
    rw [exp_neg, inv_le_iff_one_le_mul₀ (exp_pos _)]; exact h
  -- the slope
  have s2 : ∀ t : ℝ, 0 ≤ t → q1 t ≤ lam - (1 - exp (-(rho * t))) / rho := fun t ht => by
    have hm : AntitoneOn (fun t => q1 t + (1 - exp (-(rho * t))) / rho) (Ici 0) := by
      have hd : ∀ t, HasDerivAt (fun t => q1 t + (1 - exp (-(rho * t))) / rho) (q2 t + exp (-(rho * t))) t := fun t =>
        ((hq t).2.1.add (((hE t).const_sub 1).div_const rho)).congr_deriv (by field_simp)
      refine antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun t _ => (hd t).continuousAt.continuousWithinAt)
        (fun t _ => (hd t).differentiableAt.differentiableWithinAt) fun t ht => ?_
      rw [interior_Ici] at ht
      rw [(hd t).deriv]; linarith [s1 t (le_of_lt ht)]
    have h := hm (mem_Ici.mpr le_rfl) (mem_Ici.mpr ht) ht
    simp only [mul_zero, neg_zero, exp_zero, sub_self, zero_div, add_zero] at h
    linarith
  -- the height
  have hm : AntitoneOn (fun t => q t - (lam * t - (exp (-(rho * t)) + rho * t - 1) / rho ^ 2)) (Ici 0) := by
    have hd : ∀ t, HasDerivAt (fun t => q t - (lam * t - (exp (-(rho * t)) + rho * t - 1) / rho ^ 2))
        (q1 t - (lam - (1 - exp (-(rho * t))) / rho)) t := fun t => by
      have a1 := (hasDerivAt_id t).const_mul lam
      have a2 := (((hE t).add ((hasDerivAt_id t).const_mul rho)).sub_const 1).div_const (rho ^ 2)
      refine ((hq t).1.sub (a1.sub a2)).congr_deriv ?_
      field_simp; ring
    refine antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun t _ => (hd t).continuousAt.continuousWithinAt)
      (fun t _ => (hd t).differentiableAt.differentiableWithinAt) fun t ht => ?_
    rw [interior_Ici] at ht
    rw [(hd t).deriv]; linarith [s2 t (le_of_lt ht)]
  have h := hm (mem_Ici.mpr le_rfl) (mem_Ici.mpr ht) ht
  simp only [mul_zero, neg_zero, exp_zero, add_zero, sub_self, zero_div, sub_zero] at h
  linarith

/-! ## Functions with a third derivative in hand -/

/-- Along the line from `y` in the direction `d` the function has three derivatives, the third at most `r` times the second in
size, and the second at most 0. -/
def Tame {p : ℕ} (F : (Fin p → ℝ) → ℝ) (r : ℝ) (y d : Fin p → ℝ) : Prop :=
  ∃ q1 q2 q3 : ℝ → ℝ, ∀ t : ℝ, HasDerivAt (fun t : ℝ => F (y + t • d)) (q1 t) t ∧ HasDerivAt q1 (q2 t) t ∧
    HasDerivAt q2 (q3 t) t ∧ |q3 t| ≤ r * -q2 t

variable {ι κ : Type*} [Fintype κ] {p : ℕ}

/-- "A third central moment is in size at most the variance times the range." -/
lemma tame_logSum {lin : (Fin p → ℝ) →L[ℝ] ℝ} {c : κ → ℝ} {a : κ → ι → ℝ} {φ : ι → (Fin p → ℝ) →L[ℝ] ℝ} {R : Finset ι}
    (hR : R.Nonempty) (hc : ∀ k, 0 ≤ c k) (ha : ∀ k, ∀ i ∈ R, 0 < a k i) {r : ℝ} {d : Fin p → ℝ}
    (hr : ∀ i ∈ R, ∀ j ∈ R, φ i d - φ j d ≤ r) (y : Fin p → ℝ) : Tame (logSumTerm lin c a φ R) r y d := by
  refine ⟨_, _, _, fun t => ⟨(logSumTerm_deriv hR ha y d t).1, (logSumTerm_deriv hR ha y d t).2,
    (HasDerivAt.fun_sum (u := Finset.univ) fun k _ =>
      (logSum_deriv3 hR (ha k) (fun i => φ i y) (fun i => φ i d) t).const_mul (c k)).fun_neg, ?_⟩⟩
  rw [abs_neg, neg_neg, Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => ?_)
  rw [abs_mul, abs_of_nonneg (hc k)]
  calc _ ≤ c k * (r * _) := mul_le_mul_of_nonneg_left (third_le hR (ha k) _ hr) (hc k)
    _ = _ := by ring

lemma tame_sum {F : κ → (Fin p → ℝ) → ℝ} {r : ℝ} {y d : Fin p → ℝ} (h : ∀ k, Tame (F k) r y d) :
    Tame (fun b => ∑ k, F k b) r y d := by
  choose q1 q2 q3 hq using h
  refine ⟨fun t => ∑ k, q1 k t, fun t => ∑ k, q2 k t, fun t => ∑ k, q3 k t, fun t =>
    ⟨HasDerivAt.fun_sum fun k _ => (hq k t).1, HasDerivAt.fun_sum fun k _ => (hq k t).2.1,
      HasDerivAt.fun_sum fun k _ => (hq k t).2.2.1, ?_⟩⟩
  rw [← Finset.sum_neg_distrib, Finset.mul_sum]
  exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => (hq k t).2.2.2)

/-! ## The ceiling -/

/-- What is known where the search stopped: `g` is the slope of `F` at `b`, `I` minus its second derivative there, which has an
inverse, and `I⁻¹ = K Kᵀ`. (Then `I` is positive definite.) -/
structure Stopped (F : (Fin p → ℝ) → ℝ) (b g : Fin p → ℝ) (I K : Matrix (Fin p) (Fin p) ℝ) : Prop where
  slope : ∀ d, HasDerivAt (fun t : ℝ => F (b + t • d)) (g ⬝ᵥ d) 0
  second : ∀ d, HasDerivAt (deriv fun t : ℝ => F (b + t • d)) (-(d ⬝ᵥ I *ᵥ d)) 0
  inverse : IsUnit I.det
  root : I⁻¹ = K * Kᵀ

/-- the page's `λ = |Kᵀ g|` -/
noncomputable def slopeLength (g : Fin p → ℝ) (K : Matrix (Fin p) (Fin p) ℝ) : ℝ := √((Kᵀ *ᵥ g) ⬝ᵥ (Kᵀ *ᵥ g))

/-- The ceiling for any concave function with these derivatives, whose `Answers` are known. -/
theorem ceiling_general {F : (Fin p → ℝ) → ℝ} {level never : (Fin p → ℝ) → Prop} (hA : Answers F level never)
    (hconc : ConcaveOn ℝ univ F) (hcont : Continuous F) {b g : Fin p → ℝ} {I K : Matrix (Fin p) (Fin p) ℝ}
    (hs : Stopped F b g I K) {rho : ℝ} (hrho : 0 < rho) (htame : ∀ u, u ⬝ᵥ u = 1 → Tame F rho b (K *ᵥ u))
    (hy : slopeLength g K * rho < 1) :
    (∃! best, Best F best) ∧ ∀ y, F y ≤ F b + (slopeLength g K * rho +
      (1 - slopeLength g K * rho) * log (1 - slopeLength g K * rho)) / rho ^ 2 := by
  set lam := slopeLength g K with hlam
  have hKI : Kᵀ * I * K = 1 := by
    have h1 : K * (Kᵀ * I) = 1 := by rw [← Matrix.mul_assoc, ← hs.root, nonsing_inv_mul I hs.inverse]
    exact mul_eq_one_comm.mp h1
  have hKI' : K * (Kᵀ * I) = 1 := by rw [← Matrix.mul_assoc, ← hs.root, nonsing_inv_mul I hs.inverse]
  -- along one line
  have hline : ∀ u, u ⬝ᵥ u = 1 → ∀ t : ℝ, 0 ≤ t →
      F (b + t • (K *ᵥ u)) - F b ≤ lam * t - (exp (-(rho * t)) + rho * t - 1) / rho ^ 2 := by
    intro u hu t ht
    obtain ⟨q1, q2, q3, hq⟩ := htame u hu
    have hd1 : deriv (fun t : ℝ => F (b + t • (K *ᵥ u))) = q1 := funext fun t => (hq t).1.deriv
    have h2 : q2 0 = -1 := by
      have h3 := hs.second (K *ᵥ u)
      rw [hd1] at h3
      rw [(hq 0).2.1.unique h3]
      have : (K *ᵥ u) ⬝ᵥ I *ᵥ (K *ᵥ u) = u ⬝ᵥ (Kᵀ * I * K) *ᵥ u := by
        rw [← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec u Kᵀ, vecMul_transpose]
      rw [this, hKI, one_mulVec, hu]
    have h1 : q1 0 ≤ lam := by
      rw [(hq 0).1.unique (hs.slope _)]
      have h3 : g ⬝ᵥ K *ᵥ u = (Kᵀ *ᵥ g) ⬝ᵥ u := by rw [dotProduct_mulVec, mulVec_transpose]
      rw [h3]
      refine le_sqrt_of_sq_le ?_
      have h4 := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (Kᵀ *ᵥ g) u
      have h5 : ∀ v : Fin p → ℝ, ∑ i, v i ^ 2 = v ⬝ᵥ v := fun v => Finset.sum_congr rfl fun i _ => by ring
      rw [h5, h5, hu, mul_one] at h4
      exact h4
    have := line_bound (q := fun t : ℝ => F (b + t • (K *ᵥ u))) hrho hq h2 h1 ht
    simpa using this
  -- every place is on such a line
  have hplace : ∀ d : Fin p → ℝ, d ≠ 0 → ∃ (u : Fin p → ℝ) (t0 : ℝ), u ⬝ᵥ u = 1 ∧ 0 < t0 ∧ t0 • (K *ᵥ u) = d := by
    intro d hd
    set v := (Kᵀ * I) *ᵥ d with hv
    have hKv : K *ᵥ v = d := by rw [hv, mulVec_mulVec, hKI', one_mulVec]
    have hv0 : 0 < v ⬝ᵥ v := by
      refine lt_of_le_of_ne (Finset.sum_nonneg fun i _ => mul_self_nonneg _) fun h => hd ?_
      rw [← hKv, dotProduct_self_eq_zero.mp h.symm, mulVec_zero]
    refine ⟨(√(v ⬝ᵥ v))⁻¹ • v, √(v ⬝ᵥ v), ?_, sqrt_pos.mpr hv0, ?_⟩
    · rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← mul_inv, mul_self_sqrt hv0.le,
        inv_mul_cancel₀ hv0.ne']
    · rw [mulVec_smul, smul_smul, mul_inv_cancel₀ (sqrt_pos.mpr hv0).ne', one_smul, hKv]
  have hheight : ∀ t : ℝ, lam * t - (exp (-(rho * t)) + rho * t - 1) / rho ^ 2 ≤
      (lam * rho + (1 - lam * rho) * log (1 - lam * rho)) / rho ^ 2 := fun t => by
    have h := top_value (s := rho * t) hy
    rw [le_div_iff₀ (by positivity)]
    calc _ = lam * rho * (rho * t) - (exp (-(rho * t)) + rho * t - 1) := by field_simp
      _ ≤ _ := h
  have hfall : ∀ d : Fin p → ℝ, d ≠ 0 → Tendsto (fun t : ℝ => F (b + t • d)) atTop atBot := by
    intro d hd
    obtain ⟨u, t0, hu, ht0, rfl⟩ := hplace d hd
    have hc : 0 < (1 - lam * rho) / rho * t0 := mul_pos (div_pos (by linarith) hrho) ht0
    refine tendsto_atBot_mono' atTop ?_ (tendsto_atBot_add_const_left atTop (F b + 1 / rho ^ 2)
      (tendsto_id.atTop_mul_const_of_neg (neg_neg_of_pos hc)))
    filter_upwards [eventually_ge_atTop 0] with t ht
    have h1 := hline u hu (t * t0) (by positivity)
    rw [smul_smul]
    have h2 : lam * (t * t0) - (exp (-(rho * (t * t0))) + rho * (t * t0) - 1) / rho ^ 2 =
        1 / rho ^ 2 + t * -((1 - lam * rho) / rho * t0) - exp (-(rho * (t * t0))) / rho ^ 2 := by field_simp; ring
    have h3 : 0 < exp (-(rho * (t * t0))) / rho ^ 2 := by positivity
    simp only [id]; linarith
  constructor
  · -- a highest point, and only one
    have hbest : ∃ best, Best F best := by
      have h1 : ConcaveOn ℝ univ fun y => F (b + y) := by
        have := hconc.translate_right b
        simpa [Function.comp_def] using this
      obtain ⟨c, hc⟩ := exists_highest h1 (hcont.comp (continuous_const.add continuous_id)) ⊥
        (fun d hd x => by rw [(Submodule.mem_bot ℝ).mp hd, add_zero]) fun d hd => by
          simpa using hfall d fun h => hd ((Submodule.mem_bot ℝ).mpr h)
      exact ⟨b + c, fun y => by simpa using hc (y - b)⟩
    refine (hA.one hbest).mpr fun d hd => ?_
    by_contra hne
    obtain ⟨c, hc⟩ := hbest
    -- along a level direction a best answer stays best, and so does every multiple of it
    have hstay : ∀ n : ℕ, Best F (c + (n : ℝ) • d) := fun n => by
      induction n with
      | zero => simpa using hc
      | succ n ih =>
        refine (hA.all _ ih _).mpr ?_
        have : c + ((n + 1 : ℕ) : ℝ) • d - (c + (n : ℝ) • d) = d := by push_cast; rw [add_smul, one_smul]; abel
        rwa [this]
    -- half way between them and `b` the function is bounded below
    have h2 := (hfall d hne).comp (tendsto_natCast_atTop_atTop.atTop_div_const (two_pos : (0 : ℝ) < 2))
    have hmid : ∀ n : ℕ, (F (b + (b - c)) + F c) / 2 ≤ F (b + ((n : ℝ) / 2) • d) := fun n => by
      have h3 := hconc.2 (mem_univ (b + (b - c))) (mem_univ (c + (n : ℝ) • d)) (by norm_num : (0 : ℝ) ≤ 1 / 2)
        (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
      have h4 : (1 / 2 : ℝ) • (b + (b - c)) + (1 / 2 : ℝ) • (c + (n : ℝ) • d) = b + ((n : ℝ) / 2) • d := by
        ext j; simp only [Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]; ring
      have h5 : F (c + (n : ℝ) • d) = F c := le_antisymm (hc _) (hstay n c)
      rw [h4, h5] at h3
      simp only [smul_eq_mul] at h3; linarith
    obtain ⟨n, hn⟩ := (h2.eventually (eventually_lt_atBot ((F (b + (b - c)) + F c) / 2))).exists
    exact absurd (hmid n) (not_le.mpr hn)
  · intro y
    by_cases hd : y - b = 0
    · have h1 := hheight 0
      rw [sub_eq_zero.mp hd]
      simp only [mul_zero, neg_zero, exp_zero, add_zero, sub_self, zero_div] at h1
      linarith
    · obtain ⟨u, t0, hu, ht0, he⟩ := hplace _ hd
      have h1 := hline u hu t0 ht0.le
      rw [he, add_sub_cancel] at h1
      linarith [hheight t0]

/-! ## The partial likelihoods -/

section events
variable [DecidableEq ι]

/-- the range of the sums of two groups of as many rows -/
lemma group_range {A B : Finset ι} (hcard : A.card = B.card) {v : ι → ℝ} {r m : ℝ} (hm : (A.card : ℝ) ≤ m) (hr0 : 0 ≤ r)
    (hr : ∀ i ∈ A, ∀ j ∈ B, v i - v j ≤ r) : ∑ i ∈ A, v i - ∑ i ∈ B, v i ≤ m * r := by
  rcases A.eq_empty_or_nonempty with rfl | hA
  · rw [Finset.card_empty] at hcard hm
    rw [Finset.card_eq_zero.mp hcard.symm]
    simp only [Finset.sum_empty, sub_zero]; exact mul_nonneg (by simpa using hm) hr0
  · have hB : B.Nonempty := by rw [← Finset.card_pos, ← hcard]; exact hA.card_pos
    obtain ⟨j, hj, hmin⟩ := B.exists_min_image v hB
    have h1 : ∑ i ∈ A, v i ≤ A.card * (v j + r) := by
      rw [← nsmul_eq_mul]; exact Finset.sum_le_card_nsmul _ _ _ fun i hi => by linarith [hr i hi j hj]
    have h2 : A.card * v j ≤ ∑ i ∈ B, v i := by
      rw [hcard, ← nsmul_eq_mul]; exact Finset.card_nsmul_le_sum _ _ _ hmin
    have h3 := mul_le_mul_of_nonneg_right hm hr0
    linarith

/-- `rho0` is at least every difference `uᵀ Kᵀ (z i - z j)`, for every `u` of length 1. The page's `ρ` is the smallest such number,
times `m` for Kalbfleisch and Prentice's ties, `m` the most deaths at one event; the package takes a larger one. -/
def Spread (z : ι → Fin p → ℝ) (K : Matrix (Fin p) (Fin p) ℝ) (rho0 : ℝ) : Prop :=
  ∀ u : Fin p → ℝ, u ⬝ᵥ u = 1 → ∀ i j, u ⬝ᵥ Kᵀ *ᵥ (z i - z j) ≤ rho0

omit [DecidableEq ι] in
lemma spread_dir {z : ι → Fin p → ℝ} {K : Matrix (Fin p) (Fin p) ℝ} {rho0 : ℝ} (h : Spread z K rho0) {u : Fin p → ℝ}
    (hu : u ⬝ᵥ u = 1) (i j : ι) : lp (z i) (K *ᵥ u) - lp (z j) (K *ᵥ u) ≤ rho0 := by
  have h1 := h u hu i j
  rw [dotProduct_mulVec, vecMul_transpose, dotProduct_comm, sub_dotProduct] at h1
  rwa [lp_apply, lp_apply]

omit [Fintype κ] in
lemma tame_shared {κ' : Type*} [Fintype κ'] {e : Event ι} {z : ι → Fin p → ℝ} {w : ι → ℝ} {c : κ' → ℝ} {a : κ' → ι → ℝ}
    (hc : ∀ k, 0 ≤ c k) (ha : ∀ k, ∀ i ∈ e.R, 0 < a k i) {r : ℝ} {d : Fin p → ℝ} (hr : ∀ i ∈ e.R, ∀ j ∈ e.R, lp (z i) d - lp (z j) d ≤ r)
    (y : Fin p → ℝ) : Tame (sharedTerm (fun i => lp (z i)) e w c a) r y d := by
  rw [sharedTerm_eq]; exact tame_logSum e.R_some hc ha hr y

/-- **Theorem 7** of cox.rst for the sums of Theorem 4 in the form of Breslow's and Efron's terms (`fits_shared`): that is
`FineGray`, and the case-cohort samples. -/
theorem ceiling_shared {share : κ → Type*} [∀ k, Fintype (share k)] [∀ k, Nonempty (share k)] {e : κ → Event ι}
    {z : ι → Fin p → ℝ} {w : ι → ℝ} {c : ∀ k, share k → ℝ} {a : ∀ k, share k → ι → ℝ}
    (hw : ∀ k, ∀ i ∈ (e k).D, 0 < w i) (hc : ∀ k s, 0 < c k s) (ha : ∀ k s, ∀ i ∈ (e k).R, 0 < a k s i)
    (hsum : ∀ k, ∑ s, c k s = ∑ i ∈ (e k).D, w i) {F : (Fin p → ℝ) → ℝ}
    (hF : F = fun b => ∑ k, sharedTerm (fun i => lp (z i)) (e k) w (c k) (a k) b)
    {b g : Fin p → ℝ} {I K : Matrix (Fin p) (Fin p) ℝ} (hs : Stopped F b g I K) {rho : ℝ} (hrho : 0 < rho)
    (hsp : Spread z K rho) (hy : slopeLength g K * rho < 1) :
    (∃! best, Best F best) ∧ ∀ y, F y ≤ F b + (slopeLength g K * rho +
      (1 - slopeLength g K * rho) * log (1 - slopeLength g K * rho)) / rho ^ 2 := by
  subst hF
  have hterm := fun k => shared_is_term (φ := fun i => lp (z i)) (hw k) (hc k) (ha k) (hsum k)
  exact ceiling_general (CoxFits.fits_shared hw hc ha hsum) (Term.sum hterm).concave (Term.sum hterm).cont hs hrho
    (fun u hu => tame_sum fun k => tame_shared (fun s => (hc k s).le) (ha k) (fun i _ j _ => spread_dir hsp hu i j) b) hy

/-- the term of one event, not with the exact ties -/
lemma tame_tie {ties : Ties} (hties : ties ≠ .exact) {e : Event ι} {z : ι → Fin p → ℝ} {w : ι → ℝ} (hw : ∀ i, 0 < w i) {r m : ℝ}
    {d : Fin p → ℝ} (hr0 : 0 ≤ r) (hr : ∀ i ∈ e.R, ∀ j ∈ e.R, lp (z i) d - lp (z j) d ≤ r) (hm1 : 1 ≤ m)
    (hm : ties = .kalbfleischPrentice → (e.D.card : ℝ) ≤ m) (y : Fin p → ℝ) : Tame (tieTerm ties z w e) (m * r) y d := by
  have hr' : ∀ i ∈ e.R, ∀ j ∈ e.R, lp (z i) d - lp (z j) d ≤ m * r := fun i hi j hj => (hr i hi j hj).trans (by nlinarith)
  have hcard : (0 : ℝ) < e.D.card := Nat.cast_pos.mpr (Finset.card_pos.mpr e.some)
  cases ties with
  | breslow =>
    have h1 : tieTerm .breslow z w e = sharedTerm (fun i => lp (z i)) e w (fun _ : Unit => ∑ i ∈ e.D, w i) fun _ => w := by
      funext y; simp [tieTerm, breslow, sharedTerm]
    rw [h1]
    exact tame_shared (fun _ => Finset.sum_nonneg fun i _ => (hw i).le) (fun _ i _ => hw i) hr' y
  | efron =>
    have h1 : tieTerm .efron z w e = sharedTerm (fun i => lp (z i)) e w (fun _ : Fin e.D.card => (∑ i ∈ e.D, w i) / e.D.card)
        (fun k i => (if i ∈ e.D then 1 - (k : ℝ) / e.D.card else 1) * w i) := rfl
    rw [h1]
    refine tame_shared (fun _ => div_nonneg (Finset.sum_nonneg fun i _ => (hw i).le) hcard.le) (fun k i _ => ?_) hr' y
    refine mul_pos ?_ (hw i)
    split_ifs
    · have : (k : ℝ) < e.D.card := Nat.cast_lt.mpr k.2
      rw [sub_pos, div_lt_one hcard]; exact this
    · exact one_pos
  | kalbfleischPrentice =>
    show Tame (kalbfleischPrentice (fun i => lp (z i)) e) _ _ _
    rw [kp_eq]
    refine tame_logSum groups_some (fun _ => zero_le_one) (fun _ _ _ => one_pos) (fun A hA B hB => ?_) y
    have hA' := (Finset.mem_powersetCard.mp hA).2
    have hB' := (Finset.mem_powersetCard.mp hB).2
    rw [ofGroup_apply, ofGroup_apply]
    exact group_range (hA'.trans hB'.symm) (by rw [hA']; exact hm rfl) hr0
      fun i hi j hj => hr i ((Finset.mem_powersetCard.mp hA).1 hi) j ((Finset.mem_powersetCard.mp hB).1 hj)
  | exact => exact absurd rfl hties

/-- Theorem 7 for any events, by three ways of ties, with a smaller `ρ`: the differences `uᵀ Kᵀ (z i - z j)` of rows that are at risk at
one event are enough. -/
theorem ceiling_at_risk {ties : Ties} (hties : ties ≠ .exact) {e : κ → Event ι} {z : ι → Fin p → ℝ} {w : ι → ℝ}
    (hw : ∀ i, 0 < w i) {F : (Fin p → ℝ) → ℝ} (hF : F = fun b => ∑ k, tieTerm ties z w (e k) b)
    {b g : Fin p → ℝ} {I K : Matrix (Fin p) (Fin p) ℝ} (hs : Stopped F b g I K) {rho0 m : ℝ} (hrho : 0 < rho0)
    (hsp : ∀ u : Fin p → ℝ, u ⬝ᵥ u = 1 → ∀ k, ∀ i ∈ (e k).R, ∀ j ∈ (e k).R, u ⬝ᵥ Kᵀ *ᵥ (z i - z j) ≤ rho0)
    (hm1 : 1 ≤ m) (hm : ties = .kalbfleischPrentice → ∀ k, ((e k).D.card : ℝ) ≤ m) {rho : ℝ}
    (hr : rho = m * rho0) (hy : slopeLength g K * rho < 1) :
    (∃! best, Best F best) ∧ ∀ y, F y ≤ F b + (slopeLength g K * rho +
      (1 - slopeLength g K * rho) * log (1 - slopeLength g K * rho)) / rho ^ 2 := by
  subst hF hr
  have hterm := terms_sum fun k => tie_term (ties := ties) (z := z) (e := e k) fun i _ => hw i
  refine ceiling_general (answers_of_terms fun k => tie_term (ties := ties) (z := z) (e := e k) fun i _ => hw i) hterm.concave
    hterm.cont hs (by positivity) (fun u hu => tame_sum fun k => tame_tie hties hw hrho.le (fun i hi j hj => ?_) hm1
      (fun h => hm h k) b) hy
  have h1 := hsp u hu k i hi j hj
  rw [dotProduct_mulVec, vecMul_transpose, dotProduct_comm, sub_dotProduct] at h1
  rwa [lp_apply, lp_apply]

/-- Theorem 7 for any events, by three ways of ties: matched sets are such. -/
theorem ceiling_ties {ties : Ties} (hties : ties ≠ .exact) {e : κ → Event ι} {z : ι → Fin p → ℝ} {w : ι → ℝ}
    (hw : ∀ i, 0 < w i) {F : (Fin p → ℝ) → ℝ} (hF : F = fun b => ∑ k, tieTerm ties z w (e k) b)
    {b g : Fin p → ℝ} {I K : Matrix (Fin p) (Fin p) ℝ} (hs : Stopped F b g I K) {rho0 m : ℝ} (hrho : 0 < rho0)
    (hsp : Spread z K rho0) (hm1 : 1 ≤ m) (hm : ties = .kalbfleischPrentice → ∀ k, ((e k).D.card : ℝ) ≤ m) {rho : ℝ}
    (hr : rho = m * rho0) (hy : slopeLength g K * rho < 1) :
    (∃! best, Best F best) ∧ ∀ y, F y ≤ F b + (slopeLength g K * rho +
      (1 - slopeLength g K * rho) * log (1 - slopeLength g K * rho)) / rho ^ 2 :=
  ceiling_at_risk hties hw hF hs hrho (fun u hu _ i _ j _ => hsp u hu i j) hm1 hm hr hy

/-- **Theorem 7** of cox.rst for the partial likelihood of rows by Breslow's, Efron's and Kalbfleisch and Prentice's ties: if
`y = λ ρ < 1` there is one best answer, and the likelihood is nowhere above its value where the search stopped by more than
`(y + (1 - y) log (1 - y)) / ρ²`. -/
theorem ceiling_rows [Fintype ι] {σ : Type*} {r : Rows ι σ p} {ties : Ties} (hties : ties ≠ .exact) {w : ι → ℝ}
    (hw : ∀ i, 0 < w i) {b g : Fin p → ℝ} {I K : Matrix (Fin p) (Fin p) ℝ} (hs : Stopped (r.logLik ties w) b g I K)
    {rho0 m : ℝ} (hrho : 0 < rho0) (hsp : Spread r.z K rho0) (hm1 : 1 ≤ m)
    (hm : ties = .kalbfleischPrentice → ∀ k, ((r.event k).D.card : ℝ) ≤ m) {rho : ℝ} (hr : rho = m * rho0)
    (hy : slopeLength g K * rho < 1) :
    (∃! best, Best (r.logLik ties w) best) ∧ ∀ y, r.logLik ties w y ≤ r.logLik ties w b + (slopeLength g K * rho +
      (1 - slopeLength g K * rho) * log (1 - slopeLength g K * rho)) / rho ^ 2 :=
  ceiling_ties hties hw rfl hs hrho hsp hm1 hm hr hy

/-- Theorem 7 for the rows of several strata with the covariates taken about a place of each stratum's own, which is how the package has
it for `CoxAalen` in groups: `ρ` is the widest difference between two rows of ONE stratum. The likelihood is that with Breslow's ties for
`CoxAalen`, whose equations are its slope (`CoxSamples.lean`). -/
theorem ceiling_within_strata [Fintype ι] {σ : Type*} {r : Rows ι σ p} {ties : Ties} (hties : ties ≠ .exact) {w : ι → ℝ}
    (hw : ∀ i, 0 < w i) {b g : Fin p → ℝ} {I K : Matrix (Fin p) (Fin p) ℝ} (hs : Stopped (r.logLik ties w) b g I K)
    {rho0 m : ℝ} (hrho : 0 < rho0)
    (hsp : ∀ u : Fin p → ℝ, u ⬝ᵥ u = 1 → ∀ i j, r.stratum i = r.stratum j → u ⬝ᵥ Kᵀ *ᵥ (r.z i - r.z j) ≤ rho0)
    (hm1 : 1 ≤ m) (hm : ties = .kalbfleischPrentice → ∀ k, ((r.event k).D.card : ℝ) ≤ m) {rho : ℝ} (hr : rho = m * rho0)
    (hy : slopeLength g K * rho < 1) :
    (∃! best, Best (r.logLik ties w) best) ∧ ∀ y, r.logLik ties w y ≤ r.logLik ties w b + (slopeLength g K * rho +
      (1 - slopeLength g K * rho) * log (1 - slopeLength g K * rho)) / rho ^ 2 :=
  ceiling_at_risk hties hw rfl hs hrho
    (fun u hu _ i hi j hj => hsp u hu i j ((Rows.mem_R.mp hi).1.trans (Rows.mem_R.mp hj).1.symm)) hm1 hm hr hy

/-- **Theorem 7** of cox.rst for Self-Prentice's form. -/
theorem ceiling_subcohort {s : Compared ι κ p} {b g : Fin p → ℝ} {I K : Matrix (Fin p) (Fin p) ℝ}
    (hs : Stopped (pseudo s) b g I K) {rho : ℝ} (hrho : 0 < rho) (hsp : Spread s.z K rho) (hy : slopeLength g K * rho < 1) :
    (∃! best, Best (pseudo s) best) ∧ ∀ y, pseudo s y ≤ pseudo s b + (slopeLength g K * rho +
      (1 - slopeLength g K * rho) * log (1 - slopeLength g K * rho)) / rho ^ 2 := by
  refine ceiling_general subcohort_answers pseudo_concave pseudo_cont hs hrho (fun u hu => ?_) hy
  rw [pseudo_eq]
  exact tame_sum fun k => tame_logSum (s.some k) (fun _ => zero_le_one) (fun _ => s.a_pos k)
    (fun i _ j _ => spread_dir hsp hu i j) b

end events

end Surpyval.CoxCeiling

#print axioms Surpyval.CoxCeiling.ceiling_shared
#print axioms Surpyval.CoxCeiling.ceiling_ties
#print axioms Surpyval.CoxCeiling.ceiling_rows
#print axioms Surpyval.CoxCeiling.ceiling_within_strata
#print axioms Surpyval.CoxCeiling.ceiling_subcohort
