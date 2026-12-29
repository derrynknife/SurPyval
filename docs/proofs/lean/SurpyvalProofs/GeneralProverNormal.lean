import SurpyvalProofs.GeneralProverFunctions
import SurpyvalProofs.NormalDirectLaw

/-!
# The log of the normal chance

Lemma 3 of `docs/proofs/general_prover.rst` for `log Φ`. `bell / allArea` is the density of the normal law and `area t / allArea = Φ(t)`; `ratio t` is `Φ' / Φ`, `psiBend t` minus the second derivative of `log Φ` (`NormalDirectLaw.lean`), and `hazN t` the hazard, 1 over the ratio of Mills (`NormalHazard.lean`).

* `logPhi_known`: the ranges of the derivatives hold what the prover's rules ask of a function; `logPhi_moves`: where the function and its derivatives rise and fall.
* The value at a number: `mills_fraction`, the continued fraction, one depth below and the next above; `mills_moves` for a `t` beyond which the code gives only an end; `mills_near`, the sum of 40 terms from 0 to 2; `phi_parts`, how the code puts them together.
-/

open Set Filter Topology Real

namespace Surpyval.GeneralProver

open Surpyval.NormalDirectLaw

/-! ## The function -/

/-- `Φ`, with 0 and 1 at the two infinities. -/
noncomputable def phiX : EReal → ENNReal := fun t => if t = ⊥ then 0 else if t = ⊤ then 1 else ENNReal.ofReal (area t.toReal / allArea)

lemma phiX_real (t : ℝ) : phiX t = ENNReal.ofReal (area t / allArea) := by simp [phiX]

lemma phi_lt_one (t : ℝ) : area t / allArea < 1 := (div_lt_one allArea_pos).mpr (area_lt_all t)

lemma phi_pos (t : ℝ) : 0 < area t / allArea := div_pos (area_pos t) allArea_pos

lemma phiX_mono : Monotone phiX := fun s t h => by
  induction s with
  | bot => simp [phiX]
  | top => rw [top_le_iff.mp h]
  | coe s =>
    induction t with
    | bot => exact absurd h (by simp)
    | top => rw [phiX_real, show phiX ⊤ = 1 by simp [phiX]]; exact ENNReal.ofReal_le_one.mpr (phi_lt_one s).le
    | coe t => rw [phiX_real, phiX_real]; exact ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right (area_strictMono.monotone (by exact_mod_cast h)) allArea_pos.le)

lemma phiX_cont : Continuous phiX := by
  have up : Tendsto (fun t : ℝ => phiX t) atTop (𝓝 1) := by
    have := (area_atTop.div_const allArea)
    rw [div_self allArea_pos.ne'] at this
    simpa [phiX_real] using ENNReal.tendsto_ofReal this
  have down : Tendsto (fun t : ℝ => phiX t) atBot (𝓝 0) := by
    have k : Tendsto (fun t : ℝ => area t) atBot (𝓝 0) := by
      have := tailN_atTop.comp tendsto_neg_atBot_atTop
      refine this.congr fun t => ?_
      simp only [Function.comp, tailN]; rw [area_neg]; ring
    have := k.div_const allArea
    rw [zero_div] at this
    simpa [phiX_real] using ENNReal.tendsto_ofReal this
  refine continuous_iff_continuousAt.mpr fun t => ?_
  induction t with
  | bot =>
    have z : phiX ⊥ = 0 := by simp [phiX]
    rw [ContinuousAt, z, tendsto_order]
    refine ⟨fun a h => absurd h (by simp), fun a h => ?_⟩
    obtain ⟨T, hT⟩ := (down.eventually (gt_mem_nhds h)).exists
    filter_upwards [gt_mem_nhds (EReal.bot_lt_coe T)] with s hs using (phiX_mono hs.le).trans_lt hT
  | top =>
    have z : phiX ⊤ = 1 := by simp [phiX]
    rw [ContinuousAt, z, tendsto_order]
    refine ⟨fun a h => ?_, fun a h => ?_⟩
    · obtain ⟨T, hT⟩ := (up.eventually (lt_mem_nhds h)).exists
      filter_upwards [lt_mem_nhds (EReal.coe_lt_top T)] with s hs using hT.trans_le (phiX_mono hs.le)
    · exact Eventually.of_forall fun s => (phiX_mono le_top).trans_lt (by rw [z]; exact h)
  | coe t =>
    refine EReal.isOpenEmbedding_coe.continuousAt_iff.mp ?_
    refine ContinuousAt.congr (f := fun s : ℝ => ENNReal.ofReal (area s / allArea)) ?_ (Eventually.of_forall fun s => (phiX_real s).symm)
    exact ENNReal.continuous_ofReal.continuousAt.comp ((hasDeriv_area t).continuousAt.div_const _)

/-- `log Φ(t)`. -/
noncomputable def logPhiX (t : EReal) : EReal := ENNReal.log (phiX t)

lemma logPhiX_real (t : ℝ) : logPhiX t = (log (area t / allArea) : ℝ) := by
  rw [logPhiX, phiX_real, ENNReal.log_ofReal_of_pos (phi_pos t)]

/-- **Lemma 3 of general_prover.rst for** `log Φ`: `P` holds its slope `Φ' / Φ` and `P₂` its second derivative. -/
theorem logPhi_known {V P P₂ : Span} {turn : Prop} (hP : ∀ t : ℝ, V.has t → P.has (ratio t : EReal)) (hP₂ : ∀ t : ℝ, V.has t → P₂.has ((-psiBend t : ℝ) : EReal)) (l : Live P) (l₂ : Live P₂) (far : V.has ⊤ → P.has 0 ∧ P₂.has 0) : Known turn logPhiX V P P₂ := by
  refine known_inside (h := fun t => log (area t / allArea)) (d := ratio) (e := fun t => -psiBend t) ?_ (fun t _ => Eventually.of_forall logPhiX_real) (fun t ht => ⟨?_, hP t ht⟩) (fun t ht => ⟨hasDeriv_ratio t, hP₂ t ht⟩) ?_ l l₂ fun c hc hi _ h2 => ?_
  · exact (ENNReal.continuous_log.comp phiX_cont).continuousOn
  · have := (hasDeriv_psi t).neg
    simp only [neg_neg] at this
    exact this.congr_of_eventuallyEq (Eventually.of_forall fun s => by simp [psi])
  · have : Continuous ratio := continuous_iff_continuousAt.mpr fun t => (hasDeriv_ratio t).continuousAt
    exact (this.mul (continuous_id.add this)).neg.continuousOn
  · rcases hi with rfl | rfl
    · exact far hc
    · exact absurd (by simp [logPhiX, phiX]) h2

/-- **Where they rise and fall**: `log Φ` rises, its slope falls and its second derivative rises. -/
theorem logPhi_moves : Monotone (fun t => log (area t / allArea)) ∧ Antitone ratio ∧ Monotone fun t => -psiBend t := by
  refine ⟨fun s t h => log_le_log (phi_pos s) (div_le_div_of_nonneg_right (area_strictMono.monotone h) allArea_pos.le), fun s t h => ?_, fun s t h => ?_⟩
  · rw [ratio_eq, ratio_eq]; exact hazN_mono.monotone (neg_le_neg h)
  · have := hazN_slope_mono.monotone (neg_le_neg h)
    show -psiBend s ≤ -psiBend t
    rw [psiBend, psiBend, ratio_eq, ratio_eq, left_eq, left_eq]; linarith

/-! ## The continued fraction -/

/-- `J 0` is the bell curve, `J 1` the area above `t`, and `J (n + 2)` what the step by parts makes of the two before: `J (n + 1)` is the integral of `(s - t) ^ n / n!` times the bell curve above `t`. -/
noncomputable def J : ℕ → ℝ → ℝ
  | 0 => bell
  | 1 => tailN
  | n + 2 => fun t => (J n t - t * J (n + 1) t) / (n + 1)

lemma J_step (n : ℕ) (t : ℝ) : J n t = t * J (n + 1) t + (n + 1) * J (n + 2) t := by
  have : (n + 1 : ℝ) ≠ 0 := by positivity
  rw [J]; field_simp; ring

lemma J_slope : ∀ n t, HasDerivAt (J (n + 1)) (-J n t) t
  | 0, t => hasDeriv_tailN t
  | 1, t => by
    have h := ((hasDeriv_bell t).sub ((hasDerivAt_id t).mul (hasDeriv_tailN t))).div_const ((0:ℕ) + 1 : ℝ)
    refine h.congr_deriv ?_
    simp [J]
  | n + 2, t => by
    have h := ((J_slope n t).sub ((hasDerivAt_id t).mul (J_slope (n + 1) t))).div_const ((n + 1 : ℕ) + 1 : ℝ)
    refine h.congr_deriv ?_
    have := J_step n t
    have p : ((n + 1 : ℕ) + 1 : ℝ) ≠ 0 := by positivity
    rw [div_eq_iff p, this]; push_cast; simp only [id]; ring

lemma J_far : ∀ n j : ℕ, Tendsto (fun t => t ^ j * J n t) atTop (𝓝 0)
  | 0, j => by
    have h := bell_over (f := fun _ => 0) tendsto_const_nhds
    have k : Tendsto (fun t : ℝ => t ^ j * exp (-t)) atTop (𝓝 0) := tendsto_pow_mul_exp_neg_atTop_nhds_zero j
    refine squeeze_zero' ?_ ?_ k
    · filter_upwards [eventually_ge_atTop 0] with t ht using mul_nonneg (pow_nonneg ht _) (bell_pos t).le
    · filter_upwards [eventually_ge_atTop 2] with t ht
      refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (pow_nonneg (by linarith) _)
      nlinarith
  | 1, j => by
    refine squeeze_zero' ?_ ?_ (J_far 0 j)
    · filter_upwards [eventually_ge_atTop 0] with t ht using mul_nonneg (pow_nonneg ht _) (tailN_pos t).le
    · filter_upwards [eventually_ge_atTop 1] with t ht
      refine mul_le_mul_of_nonneg_left ((tailN_far (by linarith)).2.1.le.trans ?_) (pow_nonneg (by linarith) _)
      exact mul_le_of_le_one_right (bell_pos t).le ((div_le_one (by linarith)).mpr ht)
  | n + 2, j => by
    have := ((J_far n j).sub (J_far (n + 1) (j + 1))).div_const ((n : ℝ) + 1)
    simp only [sub_zero, zero_div] at this
    refine this.congr fun t => ?_
    rw [J]; ring

lemma J_pos : ∀ n t, 0 < J n t
  | 0, t => bell_pos t
  | n + 1, t => pos_of_falls (a := t - 1) (fun x _ => J_slope n x) (fun x _ => neg_neg_of_pos (J_pos n x)) (by simpa using J_far (n + 1) 0) t (by linarith)

/-- What the code works out from the inside: `t + k / (t + (k + 1) / (t + ...))`, cut after `n` steps. -/
noncomputable def cutFraction (t : ℝ) : ℕ → ℕ → ℝ
  | 0, _ => t
  | n + 1, k => t + (k + 1) / cutFraction t n (k + 1)

lemma cutFraction_pos {t : ℝ} (ht : 0 < t) : ∀ n k, 0 < cutFraction t n k
  | 0, _ => ht
  | n + 1, k => add_pos ht (div_pos (by positivity) (cutFraction_pos ht n (k + 1)))

/-- Cut after an even number of steps it is too small, after an odd number too large. -/
lemma cutFraction_sides {t : ℝ} (ht : 0 < t) : ∀ n k, (Even n → cutFraction t n k < J k t / J (k + 1) t) ∧ (Odd n → J k t / J (k + 1) t < cutFraction t n k) := by
  have step : ∀ k, J k t / J (k + 1) t = t + (k + 1) / (J (k + 1) t / J (k + 2) t) := fun k => by
    have a := (J_pos (k + 1) t).ne'; have b := (J_pos (k + 2) t).ne'
    rw [div_eq_iff a, J_step k t]; field_simp
  intro n
  induction n with
  | zero =>
    refine fun k => ⟨fun _ => ?_, fun h => absurd h (by decide)⟩
    rw [step k, cutFraction]
    have := div_pos (show (0:ℝ) < k + 1 by positivity) (div_pos (J_pos (k + 1) t) (J_pos (k + 2) t))
    linarith
  | succ n ih =>
    refine fun k => ⟨fun h => ?_, fun h => ?_⟩
    · have o : Odd n := by rcases Nat.even_or_odd n with e | o; exacts [absurd h (Nat.not_even_iff_odd.mpr e.add_one), o]
      rw [step k, cutFraction]
      exact add_lt_add_right (div_lt_div_of_pos_left (by positivity) (div_pos (J_pos _ t) (J_pos _ t)) ((ih (k + 1)).2 o)) t
    · have o : Even n := by rcases Nat.even_or_odd n with e | o; exacts [e, absurd h (Nat.not_odd_iff_even.mpr o.add_one)]
      rw [step k, cutFraction]
      exact add_lt_add_right (div_lt_div_of_pos_left (by positivity) (cutFraction_pos ht n _) ((ih (k + 1)).1 o)) t

/-- **The continued fraction of Laplace**: `hazN t - t` is 1 over a number `K` between the fraction cut at two depths next to each other, and `hazN t` is `t + 1 / K`. -/
theorem mills_fraction {t : ℝ} (ht : 0 < t) (n : ℕ) : ∃ K, min (cutFraction t n 1) (cutFraction t (n + 1) 1) < K ∧ K < max (cutFraction t n 1) (cutFraction t (n + 1) 1) ∧ 0 < K ∧ hazN t - t = 1 / K := by
  have a := J_pos 1 t; have b := J_pos 2 t
  refine ⟨J 1 t / J 2 t, ?_, ?_, div_pos a b, ?_⟩
  · rcases Nat.even_or_odd n with e | o
    · exact (min_le_left _ _).trans_lt ((cutFraction_sides ht n 1).1 e)
    · exact (min_le_right _ _).trans_lt ((cutFraction_sides ht (n + 1) 1).1 o.add_one)
  · rcases Nat.even_or_odd n with e | o
    · exact ((cutFraction_sides ht (n + 1) 1).2 e.add_one).trans_le (le_max_right _ _)
    · exact ((cutFraction_sides ht n 1).2 o).trans_le (le_max_left _ _)
  · have s := J_step 0 t
    have e0 : J 0 t = bell t := rfl
    have e1 : J 1 t = tailN t := rfl
    rw [one_div_div, hazN, ← e0, ← e1, s]; field_simp; push_cast; ring

/-- Both `1 / hazN t` and `hazN t - t` fall as `t` grows, and they are above 0: so beyond some `t` they are between 0 and what they are there. -/
theorem mills_moves : Antitone (fun t => 1 / hazN t) ∧ Antitone (fun t => hazN t - t) ∧ ∀ t, 0 < 1 / hazN t ∧ 0 < hazN t - t :=
  ⟨fun _ _ h => one_div_le_one_div_of_le (hazN_pos _) (hazN_mono.monotone h),
    antitone_of_hasDerivAt_nonpos (fun t => (hasDeriv_hazN t).sub (hasDerivAt_id t)) fun t => by have := (hazN_slope t).2; simp only [Pi.zero_apply]; linarith,
    fun t => ⟨one_div_pos.mpr (hazN_pos t), sub_pos.mpr (lt_hazN t)⟩⟩

/-! ## The sum near 0 -/

/-- `t ^ (2 k + 1) / (1 · 3 ⋯ (2 k + 1))` -/
noncomputable def oddTerm (t : ℝ) : ℕ → ℝ
  | 0 => t
  | k + 1 => oddTerm t k * t * t / (2 * (k + 1) + 1)

lemma oddTerm_nonneg {t : ℝ} (ht : 0 ≤ t) : ∀ k, 0 ≤ oddTerm t k
  | 0 => ht
  | k + 1 => div_nonneg (mul_nonneg (mul_nonneg (oddTerm_nonneg ht k) ht) ht) (by positivity)

lemma oddTerm_slope : ∀ k t, HasDerivAt (fun t => oddTerm t (k + 1)) (t * oddTerm t k) t ∧ t * (t * oddTerm t k) = (2 * (k + 1) + 1) * oddTerm t (k + 1)
  | 0, t => by
    refine ⟨?_, by simp only [oddTerm]; field_simp⟩
    have h := (((hasDerivAt_id t).mul (hasDerivAt_id t)).mul (hasDerivAt_id t)).div_const (2 * ((0:ℕ) + 1) + 1 : ℝ)
    refine h.congr_deriv ?_
    simp [oddTerm]; ring
  | k + 1, t => by
    refine ⟨?_, by simp only [oddTerm]; push_cast; field_simp⟩
    have h := (((oddTerm_slope k t).1.mul (hasDerivAt_id t)).mul (hasDerivAt_id t)).div_const (2 * ((k + 1 : ℕ) + 1) + 1 : ℝ)
    refine h.congr_deriv ?_
    have := (oddTerm_slope k t).2
    have p : (2 * ((k + 1 : ℕ) + 1) + 1 : ℝ) ≠ 0 := by positivity
    rw [div_eq_iff p]; push_cast; simp only [id, Pi.mul_apply]
    linear_combination t * this

/-- The bell curve times the sum of the first `n + 1` terms. -/
lemma sum_slope (n : ℕ) (t : ℝ) : HasDerivAt (fun t => bell t * ∑ k ∈ Finset.range (n + 1), oddTerm t k) (bell t * (1 - t * oddTerm t n)) t := by
  induction n with
  | zero =>
    refine ((hasDeriv_bell t).mul (hasDerivAt_id t)).congr_of_eventuallyEq (Eventually.of_forall fun s => by simp [oddTerm]) |>.congr_deriv ?_
    simp [oddTerm]; ring
  | succ n ih =>
    have h := ih.add ((hasDeriv_bell t).mul (oddTerm_slope n t).1)
    refine (h.congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)).congr_deriv ?_
    · simp only [Pi.add_apply, Pi.mul_apply]; rw [Finset.sum_range_succ _ (n + 1)]; ring
    · ring

/-- **Near 0**, from 0 to 2: 1 over the hazard is `1 / (2 φ(t))` less a number between the sum of the first 40 terms and that sum and a tenth of the last of them. -/
theorem mills_near {t : ℝ} (h0 : 0 ≤ t) (h2 : t ≤ 2) : ∃ s, ∑ k ∈ Finset.range 40, oddTerm t k ≤ s ∧ s ≤ ∑ k ∈ Finset.range 40, oddTerm t k + 0.1 * oddTerm t 39 ∧ 1 / hazN t = 1 / (2 * (bell t / allArea)) - s := by
  have half : area 0 = allArea / 2 := by have := area_neg 0; rw [neg_zero] at this; linarith
  have b := bell_pos t
  refine ⟨(area t - area 0) / bell t, ?_, ?_, ?_⟩
  · rw [le_div_iff₀ b]
    have m : MonotoneOn (fun t => area t - bell t * ∑ k ∈ Finset.range 40, oddTerm t k) (Icc 0 2) :=
      monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc _ _) (fun x _ => ((hasDeriv_area x).sub (sum_slope 39 x)).continuousAt.continuousWithinAt) (fun x _ => ((hasDeriv_area x).sub (sum_slope 39 x)).hasDerivWithinAt) fun x hx => by
        rw [interior_Icc] at hx
        have := mul_nonneg (bell_pos x).le (mul_nonneg hx.1.le (oddTerm_nonneg hx.1.le 39)); linarith
    have := m ⟨le_rfl, by norm_num⟩ ⟨h0, h2⟩ h0
    have z : ∀ k, oddTerm 0 k = 0 := fun k => by cases k <;> simp [oddTerm]
    simp only [z, Finset.sum_const_zero, mul_zero, sub_zero] at this; linarith
  · rw [div_le_iff₀ b]
    have d := fun x : ℝ => ((sum_slope 39 x).add (((hasDeriv_bell x).mul (oddTerm_slope 38 x).1).const_mul 0.1)).sub (hasDeriv_area x)
    have m := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc (0:ℝ) 2) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).hasDerivWithinAt) fun x hx => by
        rw [interior_Icc] at hx
        have o := oddTerm_nonneg hx.1.le 39
        have e := (oddTerm_slope 38 x).2
        have p : 0 ≤ 0.1 * (x * oddTerm x 38) - 1.1 * (x * oddTerm x 39) := by
          have q : 0 ≤ x * (0.1 * (x * oddTerm x 38) - 1.1 * (x * oddTerm x 39)) := by
            have : x * (0.1 * (x * oddTerm x 38) - 1.1 * (x * oddTerm x 39)) = oddTerm x 39 * (0.1 * 79 - 1.1 * x ^ 2) := by
              push_cast at e; linear_combination 0.1 * e
            rw [this]; exact mul_nonneg o (by nlinarith [hx.1, hx.2])
          exact nonneg_of_mul_nonneg_right q hx.1
        have := mul_nonneg (bell_pos x).le p
        nlinarith
    have := m ⟨le_rfl, by norm_num⟩ ⟨h0, h2⟩ h0
    have z : ∀ k, oddTerm 0 k = 0 := fun k => by cases k <;> simp [oddTerm]
    simp only [Pi.sub_apply, Pi.add_apply, Pi.mul_apply, z, Finset.sum_const_zero, mul_zero, zero_add, zero_sub] at this
    nlinarith
  · have := (tailN_pos t).ne'; have := allArea_pos.ne'; have := b.ne'
    rw [half, hazN, tailN]; field_simp; ring

/-- **How the code puts them together**, with `R = 1 / hazN |z|` and `φ` the density: for `z < 0` it is `Φ = φ R` with the slope `1 / R` and minus the second derivative `(1 / R) (1 / R - |z|)`; for `z ≥ 0` it is `Φ = 1 - φ R`, `φ / (1 - φ R)` and `h (h + z)`. -/
theorem phi_parts (z : ℝ) : (z ≤ 0 → area z / allArea = bell z / allArea * (1 / hazN |z|) ∧ ratio z = hazN |z| ∧ psiBend z = hazN |z| * (hazN |z| - |z|)) ∧
    (0 ≤ z → area z / allArea = 1 - bell z / allArea * (1 / hazN |z|) ∧ ratio z = bell z / allArea / (1 - bell z / allArea * (1 / hazN |z|)) ∧ psiBend z = ratio z * (ratio z + z)) := by
  have A := allArea_pos.ne'; have B := (bell_pos z).ne'
  refine ⟨fun h => ?_, fun h => ?_⟩
  · rw [abs_of_nonpos h]
    refine ⟨?_, ratio_eq z, by rw [psiBend, ratio_eq, left_eq]⟩
    rw [← ratio_eq, ratio]; have := (area_pos z).ne'; field_simp
  · rw [abs_of_nonneg h]
    have e : area z / allArea = 1 - bell z / allArea * (1 / hazN z) := by
      have := (tailN_pos z).ne'
      rw [hazN]; field_simp; rw [tailN]; ring
    refine ⟨e, ?_, by rw [psiBend, left]; ring⟩
    rw [← e, ratio]; have := (area_pos z).ne'; field_simp

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.logPhi_known
#print axioms Surpyval.GeneralProver.logPhi_moves
#print axioms Surpyval.GeneralProver.mills_fraction
#print axioms Surpyval.GeneralProver.mills_moves
#print axioms Surpyval.GeneralProver.mills_near
#print axioms Surpyval.GeneralProver.phi_parts
