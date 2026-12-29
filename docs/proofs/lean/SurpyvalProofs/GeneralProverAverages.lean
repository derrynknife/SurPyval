import SurpyvalProofs.GeneralProverFunctions

/-!
# The two averages: `log (1 + t) / t` and `(1 - e ^ (-t)) / t`

Lemma 3 of `docs/proofs/general_prover.rst` for them. `avg m g t` is the integral of `s ^ m * g (s t)` over `s` from 0 to 1. The first function is `avg 0` of `1 / (1 + x)`, for `t > -1`, the second that of `e ^ (-x)`; the derivative of `avg m g` is `avg (m + 1) g'` (`avg_slope`).

* `log1p_ratio_moves`, `exp_ratio_moves`: the function falls, its slope rises and its second derivative falls.
* `log1p_ratio_far`, `exp_ratio_far`: what the code works out at a number away from 0; `log1p_ratio_near`, `exp_ratio_near`: the 18 terms of the power series at `|t| ≤ 1 / 16`, and how far off they are at most.
* `expRatio_known`, `log1pRatio_known`: the ranges of the derivatives hold what the prover's rules ask of a function.
-/

open Set Filter Topology Real MeasureTheory

namespace Surpyval.GeneralProver

/-- `∫ s ^ m g (s t) ds` over `s` from 0 to 1. -/
noncomputable def avg (m : ℕ) (g : ℝ → ℝ) (t : ℝ) : ℝ := ∫ s in (0:ℝ)..1, s ^ m * g (s * t)

variable {I : Set ℝ} {g g' : ℝ → ℝ} {m : ℕ} {t : ℝ}

/-- An open set that holds with a number all between it and 0. -/
structure Star (I : Set ℝ) : Prop where
  op : IsOpen I
  star : ∀ t ∈ I, ∀ s ∈ Icc (0:ℝ) 1, s * t ∈ I

lemma uicc01 : uIcc (0:ℝ) 1 = Icc 0 1 := uIcc_of_le zero_le_one

lemma avg_int (h : Star I) (hg : ContinuousOn g I) (ht : t ∈ I) : IntervalIntegrable (fun s => s ^ m * g (s * t)) volume 0 1 := by
  refine ContinuousOn.intervalIntegrable ?_
  rw [uicc01]
  exact (continuousOn_id.pow m).mul (hg.comp (continuousOn_id.mul continuousOn_const) fun s hs => h.star t ht s hs)

/-- **Differentiated under the integral.** -/
lemma avg_slope (h : Star I) (hg : ContDiffOn ℝ 1 g I) (d : ∀ x ∈ I, HasDerivAt g (g' x) x) (ht : t ∈ I) : HasDerivAt (avg m g) (avg (m + 1) g' t) t := by
  have k := intervalIntegral.hasFDerivAt_integral_of_contDiffOn (μ := volume) (f := fun t s : ℝ => s ^ m * g (s * t)) (a := 0) (b := 1) (h.op.mem_nhds ht) (by
    rw [uicc01]
    refine ContDiffOn.mul (contDiff_snd.pow m).contDiffOn ?_
    exact hg.comp (contDiff_snd.mul contDiff_fst).contDiffOn fun z hz => h.star _ hz.1 _ hz.2)
  have e : (∫ s in (0:ℝ)..1, fderiv ℝ (fun t => s ^ m * g (s * t)) t) = avg (m + 1) g' t • (1 : ℝ →L[ℝ] ℝ) := by
    refine Eq.trans ?_ (intervalIntegral.integral_smul_const (μ := volume) (a := 0) (b := 1) (fun s : ℝ => s ^ (m + 1) * g' (s * t)) (1 : ℝ →L[ℝ] ℝ))
    refine intervalIntegral.integral_congr fun s hs => ?_
    rw [uicc01] at hs
    have a : HasDerivAt (fun t => s ^ m * g (s * t)) (s ^ (m + 1) * g' (s * t)) t := by
      have := ((d _ (h.star t ht s hs)).comp t ((hasDerivAt_id t).const_mul s)).const_mul (s ^ m)
      refine this.congr_deriv ?_; ring
    rw [a.hasFDerivAt.fderiv]
    ext; simp
  rw [e] at k
  exact k.hasDerivAt.congr_deriv (by simp)

/-- By parts: the ways in which the code has the next derivative from the one before. -/
lemma avg_parts (h : Star I) (cg : ContinuousOn g I) (cg' : ContinuousOn g' I) (d : ∀ x ∈ I, HasDerivAt g (g' x) x) (ht : t ∈ I) : t * avg (m + 1) g' t + (m + 1) * avg m g t = g t := by
  have k : ∫ s in (0:ℝ)..1, (t * (s ^ (m + 1) * g' (s * t)) + (m + 1) * (s ^ m * g (s * t))) = 1 ^ (m + 1) * g (1 * t) - 0 ^ (m + 1) * g (0 * t) := by
    refine intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun s => s ^ (m + 1) * g (s * t)) (fun s hs => ?_) (((avg_int h cg' ht).const_mul t).add ((avg_int h cg ht).const_mul _))
    rw [uicc01] at hs
    have := (hasDerivAt_pow (m + 1) s).mul ((d _ (h.star t ht s hs)).comp s ((hasDerivAt_id s).mul_const t))
    refine this.congr_deriv ?_
    simp only [Function.comp, id, Nat.add_sub_cancel]; push_cast; ring
  rw [intervalIntegral.integral_add ((avg_int h cg' ht).const_mul t) ((avg_int h cg ht).const_mul _), intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul] at k
  simpa [avg] using k

lemma avg_whole (h : Star I) (cg' : ContinuousOn g' I) (d : ∀ x ∈ I, HasDerivAt g (g' x) x) (ht : t ∈ I) : t * avg 0 g' t = g t - g 0 := by
  have k : ∫ s in (0:ℝ)..1, t * (s ^ 0 * g' (s * t)) = g (1 * t) - g (0 * t) := by
    refine intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun s => g (s * t)) (fun s hs => ?_) ((avg_int h cg' ht).const_mul t)
    rw [uicc01] at hs
    refine ((d _ (h.star t ht s hs)).comp s ((hasDerivAt_id s).mul_const t)).congr_deriv ?_
    simp; ring
  rw [intervalIntegral.integral_const_mul] at k
  simpa [avg] using k

lemma avg_falls (h : Star I) (cg : ContinuousOn g I) (anti : AntitoneOn g I) : AntitoneOn (avg m g) I := fun a ha b hb hab =>
  intervalIntegral.integral_mono_on zero_le_one (avg_int h cg hb) (avg_int h cg ha) fun s hs =>
    mul_le_mul_of_nonneg_left (anti (h.star a ha s hs) (h.star b hb s hs) (mul_le_mul_of_nonneg_left hab hs.1)) (pow_nonneg hs.1 m)

lemma avg_rises (h : Star I) (cg : ContinuousOn g I) (mono : MonotoneOn g I) : MonotoneOn (avg m g) I := fun a ha b hb hab =>
  intervalIntegral.integral_mono_on zero_le_one (avg_int h cg ha) (avg_int h cg hb) fun s hs =>
    mul_le_mul_of_nonneg_left (mono (h.star a ha s hs) (h.star b hb s hs) (mul_le_mul_of_nonneg_left hab hs.1)) (pow_nonneg hs.1 m)

/-- The power series of the average from that of the function, and how far off it is. -/
lemma avg_near (h : Star I) (cg : ContinuousOn g I) {n : ℕ} {a : ℕ → ℝ} {E ρ : ℝ} (hI : Icc (-ρ) ρ ⊆ I) (ht : |t| ≤ ρ) (near : ∀ x, |x| ≤ ρ → |g x - ∑ j ∈ Finset.range n, a j * x ^ j| ≤ E * |x| ^ n) :
    |avg m g t - ∑ j ∈ Finset.range n, a j / (j + m + 1) * t ^ j| ≤ E / (n + m + 1) * |t| ^ n := by
  have pint : ∀ k : ℕ, ∫ s in (0:ℝ)..1, s ^ k = 1 / (k + 1) := fun k => by rw [integral_pow]; simp
  have tI : t ∈ I := hI (abs_le.mp ht)
  have p : ∑ j ∈ Finset.range n, a j / (j + m + 1) * t ^ j = ∫ s in (0:ℝ)..1, s ^ m * ∑ j ∈ Finset.range n, a j * (s * t) ^ j := by
    have e : ∀ s : ℝ, s ^ m * ∑ j ∈ Finset.range n, a j * (s * t) ^ j = ∑ j ∈ Finset.range n, (a j * t ^ j) * s ^ (j + m) := fun s => by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
    simp_rw [e]
    rw [intervalIntegral.integral_finsetSum fun j _ => (Continuous.intervalIntegrable (by fun_prop) _ _)]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [intervalIntegral.integral_const_mul, pint]; push_cast; ring
  have ci : IntervalIntegrable (fun s : ℝ => s ^ m * ∑ j ∈ Finset.range n, a j * (s * t) ^ j) volume 0 1 := Continuous.intervalIntegrable (by fun_prop) _ _
  rw [p, avg, ← intervalIntegral.integral_sub (avg_int h cg tI) ci]
  have q : E / (n + m + 1) * |t| ^ n = ∫ s in (0:ℝ)..1, (E * |t| ^ n) * s ^ (n + m) := by
    rw [intervalIntegral.integral_const_mul, pint]; push_cast; ring
  rw [q, ← Real.norm_eq_abs]
  refine intervalIntegral.norm_integral_le_of_norm_le zero_le_one (Eventually.of_forall fun s hs => ?_) (Continuous.intervalIntegrable (by fun_prop) _ _)
  have s0 := hs.1.le
  have st : |s * t| ≤ ρ := by
    rw [abs_mul, abs_of_nonneg s0]
    exact (mul_le_of_le_one_left (abs_nonneg _) hs.2).trans ht
  rw [← mul_sub, Real.norm_eq_abs, abs_mul, abs_of_nonneg (pow_nonneg s0 m)]
  refine (mul_le_mul_of_nonneg_left (near _ st) (pow_nonneg s0 m)).trans_eq ?_
  rw [abs_mul, abs_of_nonneg s0]; ring

/-! ## `(1 - e ^ (-t)) / t` -/

lemma star_univ : Star (univ : Set ℝ) := ⟨isOpen_univ, fun _ _ _ _ => mem_univ _⟩

/-- `e ^ (-x)` -/
noncomputable def fall (x : ℝ) : ℝ := exp (-x)

/-- `- e ^ (-x)` -/
noncomputable def minusFall (x : ℝ) : ℝ := -exp (-x)

lemma fall_slope (x : ℝ) : HasDerivAt fall (minusFall x) x := by
  refine ((hasDerivAt_id x).neg.exp).congr_deriv ?_
  simp [minusFall]

lemma fall_slope' (x : ℝ) : HasDerivAt minusFall (fall x) x := (fall_slope x).neg.congr_deriv (by simp [minusFall, fall])

lemma fall_cont : Continuous fall := by unfold fall; fun_prop
lemma minusFall_cont : Continuous minusFall := by unfold minusFall; fun_prop
lemma minusFall_smooth : ContDiff ℝ 1 minusFall := by unfold minusFall; fun_prop
lemma fall_smooth : ContDiff ℝ 1 fall := by unfold fall; fun_prop
lemma fall_anti : Antitone fall := fun _ _ h => exp_le_exp.mpr (neg_le_neg h)

/-- The function with its first two derivatives. -/
noncomputable def expRatio : ℕ → ℝ → ℝ
  | 0 => avg 0 fall
  | 1 => avg 1 minusFall
  | _ => avg 2 fall

lemma expRatio_slope (t : ℝ) : HasDerivAt (expRatio 0) (expRatio 1 t) t ∧ HasDerivAt (expRatio 1) (expRatio 2 t) t :=
  ⟨avg_slope star_univ fall_smooth.contDiffOn (fun x _ => fall_slope x) (mem_univ t), avg_slope star_univ minusFall_smooth.contDiffOn (fun x _ => fall_slope' x) (mem_univ t)⟩

/-- **Lemma 3 of general_prover.rst for** `(1 - e ^ (-t)) / t`, where it rises and falls. -/
theorem exp_ratio_moves : Antitone (expRatio 0) ∧ Monotone (expRatio 1) ∧ Antitone (expRatio 2) :=
  ⟨antitoneOn_univ.mp (avg_falls star_univ fall_cont.continuousOn (fall_anti.antitoneOn _)), monotoneOn_univ.mp (avg_rises star_univ minusFall_cont.continuousOn fun _ _ _ _ h => neg_le_neg (fall_anti h)), antitoneOn_univ.mp (avg_falls star_univ fall_cont.continuousOn (fall_anti.antitoneOn _))⟩

/-- Its value away from 0, as the code has it: each from the one before. -/
theorem exp_ratio_far {t : ℝ} (ht : t ≠ 0) : expRatio 0 t = (1 - exp (-t)) / t ∧ expRatio 1 t = (exp (-t) - expRatio 0 t) / t ∧ expRatio 2 t = (-exp (-t) - 2 * expRatio 1 t) / t := by
  have a := avg_whole star_univ fall_cont.continuousOn (fun x _ => fall_slope' x) (mem_univ t)
  have b := avg_parts (m := 0) star_univ fall_cont.continuousOn minusFall_cont.continuousOn (fun x _ => fall_slope x) (mem_univ t)
  have c := avg_parts (m := 1) star_univ minusFall_cont.continuousOn fall_cont.continuousOn (fun x _ => fall_slope' x) (mem_univ t)
  have f0 : minusFall 0 = -1 := by simp [minusFall]
  refine ⟨?_, ?_, ?_⟩ <;> rw [eq_div_iff ht] <;> simp only [expRatio]
  · rw [f0] at a; simp only [minusFall] at a ⊢; linarith
  · push_cast at b; simp only [zero_add] at b; simp only [fall] at b ⊢; linarith
  · push_cast at c; simp only [minusFall] at c ⊢; linarith

lemma fall_near {x : ℝ} (h : |x| ≤ 1 / 16) : |fall x - ∑ j ∈ Finset.range 18, (-1) ^ j / (j.factorial : ℝ) * x ^ j| ≤ 1 * |x| ^ 18 := by
  have := Real.exp_bound (x := -x) (by rw [abs_neg]; linarith) (n := 18) (by norm_num)
  rw [abs_neg] at this
  have e : ∑ j ∈ Finset.range 18, (-x) ^ j / (j.factorial : ℝ) = ∑ j ∈ Finset.range 18, (-1) ^ j / (j.factorial : ℝ) * x ^ j := Finset.sum_congr rfl fun j _ => by rw [neg_pow]; ring
  rw [e] at this
  refine this.trans ?_
  rw [mul_comm]
  refine mul_le_mul_of_nonneg_right ?_ (by positivity)
  norm_num [Nat.factorial]

/-- **Near 0**: the first 18 terms of the power series of the function (`m = 0`), its slope (1) and its second derivative (2) are off by at most `|t| ^ 18`. -/
theorem exp_ratio_near {t : ℝ} (h : |t| ≤ 1 / 16) {m : ℕ} (hm : m ≤ 2) : |expRatio m t - ∑ j ∈ Finset.range 18, (-1) ^ (j + m) / (j.factorial * (j + m + 1) : ℝ) * t ^ j| ≤ |t| ^ 18 := by
  have key : ∀ (m : ℕ) (G : ℝ → ℝ) (σ : ℝ), σ = 1 ∨ σ = -1 → Continuous G → (∀ x, G x = σ * fall x) → |avg m G t - ∑ j ∈ Finset.range 18, σ * ((-1) ^ j / (j.factorial : ℝ)) / (j + m + 1) * t ^ j| ≤ |t| ^ 18 := fun m G σ hσ cG hG => by
    refine (avg_near (E := 1) star_univ cG.continuousOn (subset_univ _) h fun x hx => ?_).trans ?_
    · have := fall_near hx
      have s : |σ| = 1 := by rcases hσ with rfl | rfl <;> simp
      have e : σ * fall x - ∑ j ∈ Finset.range 18, σ * ((-1) ^ j / (j.factorial : ℝ)) * x ^ j = σ * (fall x - ∑ j ∈ Finset.range 18, (-1) ^ j / (j.factorial : ℝ) * x ^ j) := by
        rw [mul_sub, Finset.mul_sum]; congr 1; exact Finset.sum_congr rfl fun j _ => by ring
      rw [hG, e, abs_mul, s, one_mul]; exact this
    · refine mul_le_of_le_one_left (by positivity) ?_
      rw [div_le_one (by positivity)]; push_cast; linarith [(Nat.cast_nonneg m : (0:ℝ) ≤ m)]
  have sums : ∀ (m : ℕ) (σ : ℝ), σ = (-1) ^ m → ∑ j ∈ Finset.range 18, σ * ((-1) ^ j / (j.factorial : ℝ)) / (j + m + 1) * t ^ j = ∑ j ∈ Finset.range 18, (-1) ^ (j + m) / (j.factorial * (j + m + 1) : ℝ) * t ^ j := fun m σ hσ => Finset.sum_congr rfl fun j _ => by
    rw [hσ, pow_add]; have : (j.factorial : ℝ) ≠ 0 := by positivity
    have : (j + m + 1 : ℝ) ≠ 0 := by positivity
    field_simp
  interval_cases m
  · have := key 0 fall 1 (Or.inl rfl) fall_cont fun x => (one_mul _).symm; rw [sums 0 1 (by simp)] at this; exact this
  · have := key 1 minusFall (-1) (Or.inr rfl) minusFall_cont fun x => (neg_one_mul _).symm; rw [sums 1 (-1) (by simp)] at this; exact this
  · have := key 2 fall 1 (Or.inl rfl) fall_cont fun x => (one_mul _).symm; rw [sums 2 1 (by simp)] at this; exact this

/-! ## `log (1 + t) / t` -/

lemma star_from : Star (Ioi (-1 : ℝ)) := ⟨isOpen_Ioi, fun t ht s hs => by
  have a : -1 < t := ht
  show -1 < s * t
  rcases le_or_gt 0 t with h | h
  · linarith [mul_nonneg hs.1 h]
  · nlinarith [hs.2]⟩

/-- `m! / (1 + x) ^ (m + 1)` with the sign of `(-1) ^ m`: the derivatives of `1 / (1 + x)`. -/
noncomputable def recip (m : ℕ) (x : ℝ) : ℝ := (-1) ^ m * m.factorial / (1 + x) ^ (m + 1)

lemma recip_slope (m : ℕ) {x : ℝ} (hx : x ∈ Ioi (-1 : ℝ)) : HasDerivAt (recip m) (recip (m + 1) x) x := by
  have p : 1 + x ≠ 0 := by have : -1 < x := hx; linarith
  have := (((hasDerivAt_id x).const_add 1).pow (m + 1)).inv (pow_ne_zero _ p) |>.const_mul ((-1 : ℝ) ^ m * m.factorial)
  refine (this.congr_of_eventuallyEq (Eventually.of_forall fun y => by simp [recip, div_eq_mul_inv])).congr_deriv ?_
  simp only [recip, id, Nat.add_sub_cancel, Nat.factorial_succ, Pi.pow_apply]; push_cast
  field_simp; ring

lemma recip_smooth (m : ℕ) : ContDiffOn ℝ 1 (recip m) (Ioi (-1)) := fun x hx => by
  have p : (1 + x) ^ (m + 1) ≠ 0 := pow_ne_zero _ (by have : -1 < x := hx; linarith)
  have c : ContDiffAt ℝ 1 (fun y : ℝ => (1 + y) ^ (m + 1)) x := by fun_prop
  exact (ContDiffAt.div (contDiffAt_const (c := (-1 : ℝ) ^ m * m.factorial)) c p).contDiffWithinAt

/-- The function with its derivatives. -/
noncomputable def logRatio (m : ℕ) : ℝ → ℝ := avg m (recip m)

lemma logRatio_slope (m : ℕ) {t : ℝ} (ht : t ∈ Ioi (-1 : ℝ)) : HasDerivAt (logRatio m) (logRatio (m + 1) t) t :=
  avg_slope star_from (recip_smooth m) (fun _ hx => recip_slope m hx) ht

/-- **Lemma 3 of general_prover.rst for** `log (1 + t) / t`, where it rises and falls. -/
theorem log1p_ratio_moves : AntitoneOn (logRatio 0) (Ioi (-1)) ∧ MonotoneOn (logRatio 1) (Ioi (-1)) ∧ AntitoneOn (logRatio 2) (Ioi (-1)) := by
  have s : ∀ m : ℕ, ∀ a ∈ Ioi (-1 : ℝ), ∀ b ∈ Ioi (-1 : ℝ), a ≤ b → 1 / (1 + b) ^ (m + 1) ≤ 1 / (1 + a) ^ (m + 1) := fun m a ha b _ hab => by
    have p : 0 < 1 + a := by have : -1 < a := ha; linarith
    exact one_div_le_one_div_of_le (pow_pos p _) (pow_le_pow_left₀ p.le (by linarith) _)
  refine ⟨avg_falls star_from (recip_smooth 0).continuousOn fun a ha b hb hab => ?_, avg_rises star_from (recip_smooth 1).continuousOn fun a ha b hb hab => ?_, avg_falls star_from (recip_smooth 2).continuousOn fun a ha b hb hab => ?_⟩
  · simpa [recip] using s 0 a ha b hb hab
  · have := s 1 a ha b hb hab
    simp only [recip]; norm_num at this ⊢; rw [neg_div, neg_div]; simpa using this
  · have := s 2 a ha b hb hab
    simp only [recip]; norm_num [Nat.factorial] at this ⊢; rw [div_eq_mul_inv, div_eq_mul_inv]; linarith

/-- Its value away from 0, as the code has it. -/
theorem log1p_ratio_far {t : ℝ} (h1 : -1 < t) (ht : t ≠ 0) : logRatio 0 t = log (1 + t) / t ∧ logRatio 1 t = (1 / (1 + t) - logRatio 0 t) / t ∧ logRatio 2 t = (-(1 / (1 + t)) ^ 2 - 2 * logRatio 1 t) / t := by
  have d : ∀ x ∈ Ioi (-1 : ℝ), HasDerivAt (fun x => log (1 + x)) (recip 0 x) x := fun x hx => by
    refine (((hasDerivAt_id x).const_add 1).log (by have : -1 < x := hx; simp only [id]; linarith)).congr_deriv ?_
    simp [recip]
  have a := avg_whole star_from (recip_smooth 0).continuousOn d h1
  have b := avg_parts (m := 0) star_from (recip_smooth 0).continuousOn (recip_smooth 1).continuousOn (fun _ hx => recip_slope 0 hx) h1
  have c := avg_parts (m := 1) star_from (recip_smooth 1).continuousOn (recip_smooth 2).continuousOn (fun _ hx => recip_slope 1 hx) h1
  have p : 1 + t ≠ 0 := by linarith
  have r0 : recip 0 t = 1 / (1 + t) := by simp [recip]
  have r1 : recip 1 t = -(1 / (1 + t)) ^ 2 := by simp [recip]; field_simp
  refine ⟨?_, ?_, ?_⟩ <;> rw [eq_div_iff ht] <;> simp only [logRatio]
  · simp at a; linarith
  · rw [r0] at b; push_cast at b; simp only [zero_add] at b; linarith
  · rw [r1] at c; push_cast at c; simp only [one_add_one_eq_two] at c; linarith

lemma recip_near {x : ℝ} (h : |x| ≤ 1 / 16) {m : ℕ} (hm : m ≤ 2) : |recip m x - ∑ j ∈ Finset.range 18, (-1) ^ (j + m) * ((j + m).descFactorial m : ℝ) * x ^ j| ≤ 600 * |x| ^ 18 := by
  obtain ⟨h1, h2⟩ := abs_le.mp h
  have p : 0 < 1 + x := by linarith
  have x2 : 0 ≤ x ^ 2 := sq_nonneg x
  have fin : ∀ (e : ℝ) (n : ℕ), |e| ≤ 450 → n ≤ 3 → |x ^ 18 * e / (1 + x) ^ n| ≤ 600 * |x| ^ 18 := fun e n he hn => by
    have q : (15 / 16 : ℝ) ^ 3 ≤ (1 + x) ^ n := by
      calc (15 / 16 : ℝ) ^ 3 ≤ (15 / 16) ^ n := pow_le_pow_of_le_one (by norm_num) (by norm_num) hn
        _ ≤ _ := pow_le_pow_left₀ (by norm_num) (by linarith) n
    rw [abs_div, abs_mul, abs_pow, abs_of_pos (pow_pos p n), div_le_iff₀ (pow_pos p n)]
    have x0 : 0 ≤ |x| ^ 18 := by positivity
    have a := mul_le_mul_of_nonneg_left he x0
    have b := mul_le_mul_of_nonneg_left q (mul_nonneg (show (0:ℝ) ≤ 600 by norm_num) x0)
    nlinarith
  interval_cases m
  · have e : recip 0 x - ∑ j ∈ Finset.range 18, (-1) ^ (j + 0) * ((j + 0).descFactorial 0 : ℝ) * x ^ j = x ^ 18 * 1 / (1 + x) ^ 1 := by
      simp only [recip, Finset.sum_range_succ, Finset.sum_range_zero]; norm_num; field_simp; ring
    rw [e]; exact fin 1 1 (by norm_num) (by norm_num)
  · have e : recip 1 x - ∑ j ∈ Finset.range 18, (-1) ^ (j + 1) * ((j + 1).descFactorial 1 : ℝ) * x ^ j = x ^ 18 * (-(19 + 18 * x)) / (1 + x) ^ 2 := by
      simp only [recip, Finset.sum_range_succ, Finset.sum_range_zero]; norm_num [Nat.descFactorial]; field_simp; ring
    rw [e]; exact fin _ 2 (abs_le.mpr ⟨by linarith, by linarith⟩) (by norm_num)
  · have e : recip 2 x - ∑ j ∈ Finset.range 18, (-1) ^ (j + 2) * ((j + 2).descFactorial 2 : ℝ) * x ^ j = x ^ 18 * (380 + 720 * x + 342 * x ^ 2) / (1 + x) ^ 3 := by
      simp only [recip, Finset.sum_range_succ, Finset.sum_range_zero]; norm_num [Nat.descFactorial, Nat.factorial]; field_simp; ring
    rw [e]; exact fin _ 3 (abs_le.mpr ⟨by linarith, by nlinarith⟩) (by norm_num)

/-- **Near 0**: the first 18 terms, for the function (`m = 0`), its slope (1) and its second derivative (2), are off by at most `64 |t| ^ 18`. The coefficient is that of the `m`-th derivative of the sum of `(-t) ^ k / (k + 1)`. -/
theorem log1p_ratio_near {t : ℝ} (h : |t| ≤ 1 / 16) {m : ℕ} (hm : m ≤ 2) : |logRatio m t - ∑ j ∈ Finset.range 18, (-1) ^ (j + m) * ((j + m).descFactorial m : ℝ) / (j + m + 1) * t ^ j| ≤ 64 * |t| ^ 18 := by
  refine (avg_near (E := 600) star_from (recip_smooth m).continuousOn (fun x hx => by show -1 < x; linarith [hx.1]) h fun x hx => recip_near hx hm).trans ?_
  refine mul_le_mul_of_nonneg_right ?_ (by positivity)
  rw [div_le_iff₀ (by positivity)]; push_cast; linarith [(Nat.cast_nonneg m : (0:ℝ) ≤ m)]

/-! ## For the prover -/

/-- `(1 - e ^ (-t)) / t`, infinity at minus infinity and 0 at infinity. -/
noncomputable def expRatioX (t : EReal) : EReal := if t = ⊥ then ⊤ else if t = ⊤ then 0 else (expRatio 0 t.toReal : ℝ)

lemma expRatioX_real (t : ℝ) : expRatioX t = (expRatio 0 t : ℝ) := by simp [expRatioX]

lemma expRatioX_cont : Continuous expRatioX := by
  have low : ∀ t : ℝ, t < 0 → -t / 2 ≤ expRatio 0 t := fun t ht => by
    rw [(exp_ratio_far ht.ne).1, le_div_iff_of_neg ht]
    have := quadratic_le_exp_of_nonneg (x := -t) (by linarith); nlinarith
  have high : ∀ t : ℝ, 0 < t → 0 ≤ expRatio 0 t ∧ expRatio 0 t ≤ 1 / t := fun t ht => by
    rw [(exp_ratio_far ht.ne').1]
    have a : exp (-t) ≤ 1 := exp_le_one_iff.mpr (by linarith)
    exact ⟨div_nonneg (by linarith) ht.le, div_le_div_of_nonneg_right (by linarith [exp_pos (-t)]) ht.le⟩
  refine continuous_iff_continuousAt.mpr fun t => ?_
  induction t with
  | bot =>
    have z : expRatioX ⊥ = ⊤ := by simp [expRatioX]
    rw [ContinuousAt, z, EReal.tendsto_nhds_top_iff_real]
    intro c
    filter_upwards [gt_mem_nhds (EReal.bot_lt_coe (min (-1) (-2 * c - 2)))] with s hs
    induction s with
    | bot => rw [z]; exact EReal.coe_lt_top c
    | top => exact absurd hs (by simp)
    | coe s =>
      have hs : s < min (-1) (-2 * c - 2) := by exact_mod_cast hs
      rw [expRatioX_real]
      have a := hs.trans_le (min_le_left _ _); have b := hs.trans_le (min_le_right _ _)
      exact_mod_cast (show c < -s / 2 by linarith).trans_le (low s (by linarith))
  | top =>
    have z : expRatioX ⊤ = 0 := by simp [expRatioX]
    rw [ContinuousAt, z, tendsto_order]
    refine ⟨fun a ha => ?_, fun a ha => ?_⟩
    · filter_upwards [lt_mem_nhds (EReal.coe_lt_top 1)] with s hs
      induction s with
      | bot => exact absurd hs (by simp)
      | top => rw [z]; exact ha
      | coe s =>
        have hs : 1 < s := by exact_mod_cast hs
        rw [expRatioX_real]; exact ha.trans_le (by exact_mod_cast (high s (by linarith)).1)
    · obtain ⟨c, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp ha
      have c0 : 0 < c := by exact_mod_cast h1
      filter_upwards [lt_mem_nhds (EReal.coe_lt_top (1 / c))] with s hs
      induction s with
      | bot => exact absurd hs (by simp)
      | top => rw [z]; exact ha
      | coe s =>
        have hs : 1 / c < s := by exact_mod_cast hs
        have s0 : 0 < s := (one_div_pos.mpr c0).trans hs
        rw [expRatioX_real]
        refine lt_of_le_of_lt ?_ h2
        exact_mod_cast (high s s0).2.trans (by rw [div_le_iff₀ s0]; rw [div_lt_iff₀ c0] at hs; linarith)
  | coe t =>
    refine EReal.isOpenEmbedding_coe.continuousAt_iff.mp ?_
    refine ContinuousAt.congr (f := fun s : ℝ => (expRatio 0 s : EReal)) ?_ (Eventually.of_forall fun s => (expRatioX_real s).symm)
    exact continuous_coe_real_ereal.continuousAt.comp (expRatio_slope t).1.continuousAt

/-- **Lemma 3 of general_prover.rst for** `(1 - e ^ (-t)) / t`: `P` holds its slope and `P₂` its second derivative. -/
theorem expRatio_known {V P P₂ : Span} {turn : Prop} (hP : ∀ t : ℝ, V.has t → P.has (expRatio 1 t : EReal)) (hP₂ : ∀ t : ℝ, V.has t → P₂.has (expRatio 2 t : EReal)) (l : Live P) (l₂ : Live P₂) (far : V.has ⊤ → P.has 0 ∧ P₂.has 0) : Known turn expRatioX V P P₂ := by
  refine known_inside (h := expRatio 0) (d := expRatio 1) (e := expRatio 2) expRatioX_cont.continuousOn (fun t _ => Eventually.of_forall expRatioX_real) (fun t ht => ⟨(expRatio_slope t).1, hP t ht⟩) (fun t ht => ⟨(expRatio_slope t).2, hP₂ t ht⟩) ?_ l l₂ fun c hc hi h1 _ => ?_
  · exact (continuous_iff_continuousAt.mpr fun t => (avg_slope star_univ fall_smooth.contDiffOn (fun x _ => fall_slope x) (mem_univ t)).continuousAt).continuousOn
  · rcases hi with rfl | rfl
    · exact far hc
    · exact absurd (by simp [expRatioX]) h1

/-- `log (1 + t) / t` on numbers. -/
noncomputable def logRatioX (t : EReal) : EReal := (logRatio 0 t.toReal : ℝ)

/-- **For** `log (1 + t) / t`, on a range above -1 with two ends. (On one that reaches below -1 the code says nothing; no fit's search has one that reaches -1.) -/
theorem log1pRatio_known {V P P₂ : Span} {turn : Prop} (above : ((-1 : ℝ) : EReal) < V.lo) (below : V.hi < ⊤) (hP : ∀ t : ℝ, V.has t → P.has (logRatio 1 t : EReal)) (hP₂ : ∀ t : ℝ, V.has t → P₂.has (logRatio 2 t : EReal)) (l : Live P) (l₂ : Live P₂) : Known turn logRatioX V P P₂ := by
  have fin : ∀ c, V.has c → c ≠ ⊤ ∧ c ≠ ⊥ := fun c hc => ⟨(hc.2.trans_lt below).ne, ((bot_le.trans_lt above).trans_le hc.1).ne'⟩
  have inI : ∀ t : ℝ, V.has t → t ∈ Ioi (-1 : ℝ) := fun t ht => by have := above.trans_le ht.1; exact_mod_cast this
  refine known_inside (h := logRatio 0) (d := logRatio 1) (e := logRatio 2) ?_ (fun t _ => Eventually.of_forall fun s => by simp [logRatioX]) (fun t ht => ⟨logRatio_slope 0 (inI t ht), hP t ht⟩) (fun t ht => ⟨logRatio_slope 1 (inI t ht), hP₂ t ht⟩) (fun t ht => (logRatio_slope 2 (inI t ht)).continuousAt.continuousWithinAt) l l₂ fun c hc hi _ _ => ?_
  · intro c hc
    have a := fin c hc
    lift c to ℝ using a
    refine ContinuousAt.continuousWithinAt ?_
    refine EReal.isOpenEmbedding_coe.continuousAt_iff.mp ?_
    refine ContinuousAt.congr (f := fun s : ℝ => (logRatio 0 s : EReal)) ?_ (Eventually.of_forall fun s => by simp [logRatioX])
    exact continuous_coe_real_ereal.continuousAt.comp (logRatio_slope 0 (inI c hc)).continuousAt
  · rcases hi with rfl | rfl
    · exact absurd rfl (fin _ hc).1
    · exact absurd rfl (fin _ hc).2

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.exp_ratio_moves
#print axioms Surpyval.GeneralProver.exp_ratio_far
#print axioms Surpyval.GeneralProver.exp_ratio_near
#print axioms Surpyval.GeneralProver.log1p_ratio_moves
#print axioms Surpyval.GeneralProver.log1p_ratio_far
#print axioms Surpyval.GeneralProver.log1p_ratio_near
#print axioms Surpyval.GeneralProver.expRatio_known
#print axioms Surpyval.GeneralProver.log1pRatio_known
