import SurpyvalProofs.AdditiveHighest

/-!
# Growth models with covariates: failures at known times

Theorem 1 of `docs/proofs/growth_covariates.rst` (`growth_covariates_best_iff`, `growth_covariates_one_best`). An item with the covariates `z` has events at the rate `h(t) e ^ (α + s u(t) + β ⬝ᵥ z)` with `s > 0`, for the three models of the page (`Line`). What was watched is made of stretches
of time, each of one item, and every event is at the end of a stretch (`GrowthData`; `n i` is how many are at the end of the stretch `i`, as weights). The parameters are `(α, s, β)`, and those with `s = 0` are the limiting processes.
-/

open Real Set Filter Topology Matrix MeasureTheory

namespace Surpyval.GrowthCovariatesModel

/-! ## The model -/

/-- The three models whose rate is `h(t) e ^ (α + s u(t))`. -/
inductive Line where
  | goelOkumoto | yamadaDelayedS | rayleighDefects

noncomputable def Line.h : Line → ℝ → ℝ
  | goelOkumoto, _ => 1
  | yamadaDelayedS, t | rayleighDefects, t => t

noncomputable def Line.u : Line → ℝ → ℝ
  | goelOkumoto, t | yamadaDelayedS, t => -t
  | rayleighDefects, t => -t ^ 2 / 2

/-- The parameters: `α`, `s` and `β`. -/
abbrev Par (p : ℕ) := ℝ × ℝ × (Fin p → ℝ)

/-- The stretches of time watched, from `a` to `b`, with the covariates `z` and the number `n` of events at `b`. -/
structure GrowthData (ι : Type*) (p : ℕ) where
  a : ι → ℝ
  b : ι → ℝ
  n : ι → ℝ
  z : ι → Fin p → ℝ

variable {ι : Type*} {p : ℕ}

/-- The data make sense: stretches of a length above 0, from the time 0 on, and an event at least. -/
structure GrowthData.Legal (D : GrowthData ι p) : Prop where
  start : ∀ i, 0 ≤ D.a i
  long : ∀ i, D.a i < D.b i
  n_nonneg : ∀ i, 0 ≤ D.n i
  some_event : ∃ i, 0 < D.n i

/-- The exponent `α + s u(t) + β ⬝ᵥ z`, linear in the parameters. -/
noncomputable def expo (M : Line) (z : Fin p → ℝ) (t : ℝ) : Par p →ₗ[ℝ] ℝ where
  toFun v := v.1 + v.2.1 * M.u t + v.2.2 ⬝ᵥ z
  map_add' v w := by simp only [Prod.fst_add, Prod.snd_add, add_dotProduct]; ring
  map_smul' c v := by simp only [Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul, RingHom.id_apply]; ring

lemma expo_apply (M : Line) (z : Fin p → ℝ) (t : ℝ) (v : Par p) : expo M z t v = v.1 + v.2.1 * M.u t + v.2.2 ⬝ᵥ z := rfl

/-- The log-likelihood: the log of the rate at each event, less the rate summed over all that was watched. -/
noncomputable def covLik [Fintype ι] (M : Line) (D : GrowthData ι p) (v : Par p) : ℝ :=
  ∑ i, D.n i * (log (M.h (D.b i)) + expo M (D.z i) (D.b i) v) - ∑ i, ∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t v)

/-- A best fit of the model, `s > 0`. -/
def IsCovBest [Fintype ι] (M : Line) (D : GrowthData ι p) (v : Par p) : Prop := 0 < v.2.1 ∧ ∀ w : Par p, 0 < w.2.1 → covLik M D w ≤ covLik M D v

/-- A best fit of the limiting process, `s = 0`. -/
def IsLimitBest [Fintype ι] (M : Line) (D : GrowthData ι p) (v : Par p) : Prop := v.2.1 = 0 ∧ ∀ w : Par p, w.2.1 = 0 → covLik M D w ≤ covLik M D v

/-- The slope of the log-likelihood in `s`. -/
noncomputable def slopeInS [Fintype ι] (M : Line) (D : GrowthData ι p) (v : Par p) : ℝ :=
  ∑ i, D.n i * M.u (D.b i) - ∑ i, ∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t v) * M.u t

/-! ## Facts of the three models -/

lemma Line.h_continuous (M : Line) : Continuous M.h := by cases M <;> unfold Line.h <;> fun_prop

lemma Line.u_continuous (M : Line) : Continuous M.u := by cases M <;> unfold Line.u <;> fun_prop

lemma Line.h_pos (M : Line) {t : ℝ} (ht : 0 < t) : 0 < M.h t := by cases M <;> simp only [Line.h] <;> first | exact one_pos | exact ht

lemma Line.h_nonneg (M : Line) {t : ℝ} (ht : 0 ≤ t) : 0 ≤ M.h t := by cases M <;> simp only [Line.h] <;> first | exact zero_le_one | exact ht

lemma Line.u_lt (M : Line) {s t : ℝ} (hs : 0 ≤ s) (h : s < t) : M.u t < M.u s := by
  cases M <;> simp only [Line.u]
  · linarith
  · linarith
  · nlinarith

lemma expo_continuous (M : Line) (z : Fin p → ℝ) : Continuous fun q : Par p × ℝ => expo M z q.2 q.1 := by
  simp only [expo_apply]
  have h1 : Continuous fun q : Par p × ℝ => q.1.2.2 ⬝ᵥ z := continuous_fst.snd.snd.dotProduct continuous_const
  exact (continuous_fst.fst.add (continuous_fst.snd.fst.mul (M.u_continuous.comp continuous_snd))).add h1

lemma rate_continuous (M : Line) (z : Fin p → ℝ) (v : Par p) : Continuous fun t => M.h t * exp (expo M z t v) :=
  M.h_continuous.mul (continuous_exp.comp ((expo_continuous M z).comp (Continuous.prodMk_right v)))

variable [Fintype ι] {M : Line} {D : GrowthData ι p}

lemma covLik_continuous (M : Line) (D : GrowthData ι p) : Continuous (covLik M D) := by
  unfold covLik
  refine Continuous.sub (continuous_finsetSum _ fun i _ => ?_) (continuous_finsetSum _ fun i _ => ?_)
  · exact continuous_const.mul (continuous_const.add (expo M (D.z i) (D.b i)).continuous_of_finiteDimensional)
  · refine intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' (f := fun v t => M.h t * exp (expo M (D.z i) t v)) ?_ _ _
    exact (M.h_continuous.comp continuous_snd).mul (continuous_exp.comp (expo_continuous M (D.z i)))

omit [Fintype ι] in
/-- The part of a stretch is not below 0. -/
lemma watched_nonneg (hD : D.Legal) (v : Par p) (i : ι) : 0 ≤ ∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t v) :=
  intervalIntegral.integral_nonneg (hD.long i).le fun _ ht => mul_nonneg (M.h_nonneg ((hD.start i).trans ht.1)) (exp_pos _).le

omit [Fintype ι] in
/-- If one exponent is nowhere above another in a stretch, and below it somewhere, less is watched away. -/
lemma watched_lt (hD : D.Legal) (i : ι) {f g : ℝ → ℝ} (hf : Continuous f) (hg : Continuous g) (hle : ∀ t ∈ Icc (D.a i) (D.b i), f t ≤ g t) (hlt : ∃ t ∈ Icc (D.a i) (D.b i), 0 < t ∧ f t < g t) :
    ∫ t in D.a i..D.b i, M.h t * f t < ∫ t in D.a i..D.b i, M.h t * g t := by
  obtain ⟨c, hc, hc0, hcl⟩ := hlt
  exact intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt (hD.long i) (M.h_continuous.mul hf).continuousOn (M.h_continuous.mul hg).continuousOn
    (fun t ht => mul_le_mul_of_nonneg_left (hle t ⟨ht.1.le, ht.2⟩) (M.h_nonneg ((hD.start i).trans ht.1.le))) ⟨c, hc, mul_lt_mul_of_pos_left hcl (M.h_pos hc0)⟩

lemma expo_cont_t (M : Line) (z : Fin p → ℝ) (v : Par p) : Continuous fun t => expo M z t v := (expo_continuous M z).comp (Continuous.prodMk_right v)

omit [Fintype ι] in
/-- An exponent that is not 0 at some time of a stretch is not 0 at one after 0. -/
lemma nonzero_later (hD : D.Legal) (i : ι) {f : ℝ → ℝ} (hf : Continuous f) (h : ∃ t ∈ Icc (D.a i) (D.b i), f t ≠ 0) : ∃ t ∈ Icc (D.a i) (D.b i), 0 < t ∧ f t ≠ 0 := by
  obtain ⟨t, ht, hne⟩ := h
  rcases ((hD.start i).trans ht.1).eq_or_lt with h0 | h0
  · subst h0
    have ha : D.a i = 0 := le_antisymm ht.1 (hD.start i)
    have h1 : ∀ᶠ s in 𝓝[>] (0 : ℝ), f s ≠ 0 := (hf.tendsto 0).eventually_ne hne |>.filter_mono nhdsWithin_le_nhds
    have hb : 0 < D.b i := ha ▸ hD.long i
    obtain ⟨s, h2, h3⟩ := (h1.and (Ioo_mem_nhdsGT hb)).exists
    exact ⟨s, ⟨by rw [ha]; exact h3.1.le, h3.2.le⟩, h3.1, h2⟩
  · exact ⟨t, ht, h0, hne⟩

/-! ## The planes above the log-likelihood -/

/-- What the log-likelihood gains along `d` from `v0`, to the first order. -/
noncomputable def firstOrder (M : Line) (D : GrowthData ι p) (v0 d : Par p) : ℝ :=
  ∑ i, D.n i * expo M (D.z i) (D.b i) d - ∑ i, ∫ t in D.a i..D.b i, M.h t * (exp (expo M (D.z i) t v0) * expo M (D.z i) t d)

/-- The log-likelihood is below its tangent planes, strictly if some exponent moves. -/
lemma below_plane (hD : D.Legal) (v0 d : Par p) : covLik M D (v0 + d) ≤ covLik M D v0 + firstOrder M D v0 d ∧
    ((∃ i, ∃ t ∈ Icc (D.a i) (D.b i), expo M (D.z i) t d ≠ 0) → covLik M D (v0 + d) < covLik M D v0 + firstOrder M D v0 d) := by
  have hint : ∀ {f : ℝ → ℝ}, Continuous f → ∀ i, IntervalIntegrable (fun t => M.h t * f t) volume (D.a i) (D.b i) := fun hf i => (M.h_continuous.mul hf).intervalIntegrable _ _
  have hE0 := fun i => expo_cont_t M (D.z i) v0
  have hEd := fun i => expo_cont_t M (D.z i) d
  have hlhs : ∀ i, ∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t (v0 + d)) = ∫ t in D.a i..D.b i, M.h t * (exp (expo M (D.z i) t v0) * exp (expo M (D.z i) t d)) := fun i => by
    simp only [map_add, exp_add]
  have hsum : ∀ i, (∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t v0)) + ∫ t in D.a i..D.b i, M.h t * (exp (expo M (D.z i) t v0) * expo M (D.z i) t d) =
      ∫ t in D.a i..D.b i, M.h t * (exp (expo M (D.z i) t v0) * (1 + expo M (D.z i) t d)) := fun i => by
    have j1 : IntervalIntegrable (fun t => M.h t * exp (expo M (D.z i) t v0)) volume (D.a i) (D.b i) := hint (continuous_exp.comp (hE0 i)) i
    have j2 : IntervalIntegrable (fun t => M.h t * (exp (expo M (D.z i) t v0) * expo M (D.z i) t d)) volume (D.a i) (D.b i) := hint ((continuous_exp.comp (hE0 i)).mul (hEd i)) i
    rw [← intervalIntegral.integral_add j1 j2]
    exact intervalIntegral.integral_congr fun t _ => by ring
  have hc1 : ∀ i, Continuous fun t => exp (expo M (D.z i) t v0) * (1 + expo M (D.z i) t d) := fun i => (continuous_exp.comp (hE0 i)).mul (continuous_const.add (hEd i))
  have hc2 : ∀ i, Continuous fun t => exp (expo M (D.z i) t v0) * exp (expo M (D.z i) t d) := fun i => (continuous_exp.comp (hE0 i)).mul (continuous_exp.comp (hEd i))
  have hrow : ∀ i, ∫ t in D.a i..D.b i, M.h t * (exp (expo M (D.z i) t v0) * (1 + expo M (D.z i) t d)) ≤ ∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t (v0 + d)) := fun i => by
    rw [hlhs]
    refine intervalIntegral.integral_mono_on (hD.long i).le (hint (hc1 i) i) (hint (hc2 i) i) fun t ht => ?_
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (by linarith [add_one_le_exp (expo M (D.z i) t d)]) (exp_pos _).le) (M.h_nonneg ((hD.start i).trans ht.1))
  have key : covLik M D v0 + firstOrder M D v0 d - covLik M D (v0 + d) =
      ∑ i, (∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t (v0 + d))) - ∑ i, ∫ t in D.a i..D.b i, M.h t * (exp (expo M (D.z i) t v0) * (1 + expo M (D.z i) t d)) := by
    have e1 : ∑ i, D.n i * (log (M.h (D.b i)) + expo M (D.z i) (D.b i) (v0 + d)) = ∑ i, D.n i * (log (M.h (D.b i)) + expo M (D.z i) (D.b i) v0) + ∑ i, D.n i * expo M (D.z i) (D.b i) d := by
      rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by rw [map_add]; ring
    have e2 := Finset.sum_congr (rfl : (Finset.univ : Finset ι) = _) fun i _ => hsum i
    rw [Finset.sum_add_distrib] at e2
    unfold covLik firstOrder
    rw [e1, ← e2]; ring
  constructor
  · have := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hrow i
    linarith
  · rintro ⟨j, hj⟩
    obtain ⟨t, ht, ht0, hne⟩ := nonzero_later hD j (hEd j) hj
    have hlt : ∫ t in D.a j..D.b j, M.h t * (exp (expo M (D.z j) t v0) * (1 + expo M (D.z j) t d)) < ∫ t in D.a j..D.b j, M.h t * exp (expo M (D.z j) t (v0 + d)) := by
      rw [hlhs]
      refine watched_lt hD j (hc1 j) (hc2 j) (fun t _ => mul_le_mul_of_nonneg_left (by linarith [add_one_le_exp (expo M (D.z j) t d)]) (exp_pos _).le) ⟨t, ht, ht0, ?_⟩
      exact mul_lt_mul_of_pos_left (by linarith [add_one_lt_exp hne]) (exp_pos _)
    have := Finset.sum_lt_sum (fun i (_ : i ∈ Finset.univ) => hrow i) ⟨j, Finset.mem_univ j, hlt⟩
    linarith

lemma firstOrder_smul (v0 d : Par p) (c : ℝ) : firstOrder M D v0 (c • d) = c * firstOrder M D v0 d := by
  unfold firstOrder
  simp only [map_smul, smul_eq_mul]
  rw [mul_sub, Finset.mul_sum, Finset.mul_sum]
  congr 1
  · exact Finset.sum_congr rfl fun i _ => by ring
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [← intervalIntegral.integral_const_mul]
    exact intervalIntegral.integral_congr fun t _ => by ring

lemma firstOrder_add (v0 d e : Par p) : firstOrder M D v0 (d + e) = firstOrder M D v0 d + firstOrder M D v0 e := by
  have hint : ∀ {f : ℝ → ℝ}, Continuous f → ∀ i, IntervalIntegrable (fun t => M.h t * f t) volume (D.a i) (D.b i) := fun hf i => (M.h_continuous.mul hf).intervalIntegrable _ _
  have h1 : ∀ i, ∫ t in D.a i..D.b i, M.h t * (exp (expo M (D.z i) t v0) * expo M (D.z i) t (d + e)) =
      (∫ t in D.a i..D.b i, M.h t * (exp (expo M (D.z i) t v0) * expo M (D.z i) t d)) + ∫ t in D.a i..D.b i, M.h t * (exp (expo M (D.z i) t v0) * expo M (D.z i) t e) := fun i => by
    have j : ∀ d : Par p, IntervalIntegrable (fun t => M.h t * (exp (expo M (D.z i) t v0) * expo M (D.z i) t d)) volume (D.a i) (D.b i) := fun d => hint ((continuous_exp.comp (expo_cont_t M (D.z i) v0)).mul (expo_cont_t M (D.z i) d)) i
    rw [← intervalIntegral.integral_add (j d) (j e)]
    exact intervalIntegral.integral_congr fun t _ => by simp only [map_add]; ring
  unfold firstOrder
  simp only [h1, Finset.sum_add_distrib]
  have h2 : ∑ i, D.n i * expo M (D.z i) (D.b i) (d + e) = ∑ i, D.n i * expo M (D.z i) (D.b i) d + ∑ i, D.n i * expo M (D.z i) (D.b i) e := by
    rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by rw [map_add]; ring
  rw [h2]; ring

/-- The direction in which `s` alone grows. -/
def inS (p : ℕ) : Par p := (0, 1, 0)

lemma firstOrder_inS (v0 : Par p) : firstOrder M D v0 (inS p) = slopeInS M D v0 := by
  have e : ∀ (z : Fin p → ℝ) t, expo M z t (inS p) = M.u t := fun z t => by simp [expo_apply, inS]
  unfold firstOrder slopeInS
  simp only [e, mul_assoc]

/-- Near a point the plane is right to the second order. -/
lemma near_plane (hD : D.Legal) (v0 d : Par p) : ∃ C ≥ 0, ∀ᶠ c : ℝ in 𝓝 0, covLik M D v0 + c * firstOrder M D v0 d - C * c ^ 2 ≤ covLik M D (v0 + c • d) := by
  classical
  -- a bound for the exponents along `d`
  obtain ⟨B, hB1, hB⟩ : ∃ B ≥ 1, ∀ i, ∀ t ∈ Icc (D.a i) (D.b i), |expo M (D.z i) t d| ≤ B := by
    have h1 : ∀ i, ∃ B, ∀ t ∈ Icc (D.a i) (D.b i), |expo M (D.z i) t d| ≤ B := fun i => by
      obtain ⟨B, hB⟩ := (isCompact_Icc (a := D.a i) (b := D.b i)).exists_bound_of_continuousOn (expo_cont_t M (D.z i) d).continuousOn
      exact ⟨B, hB⟩
    choose B hB using h1
    refine ⟨1 + ∑ i, |B i|, by linarith [Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => abs_nonneg (B i)], fun i t ht => ?_⟩
    have := Finset.single_le_sum (f := fun i => |B i|) (fun i _ => abs_nonneg _) (Finset.mem_univ i)
    linarith [hB i t ht, le_abs_self (B i)]
  have hint : ∀ {f : ℝ → ℝ}, Continuous f → ∀ i, IntervalIntegrable (fun t => M.h t * f t) volume (D.a i) (D.b i) := fun hf i => (M.h_continuous.mul hf).intervalIntegrable _ _
  set W := ∑ i, ∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t v0) with hW
  have hW0 : 0 ≤ W := Finset.sum_nonneg fun i _ => watched_nonneg hD v0 i
  refine ⟨W * B ^ 2, by positivity, ?_⟩
  have hB0 : 0 < B := by linarith
  filter_upwards [Ioo_mem_nhds (show -(1 / B) < (0 : ℝ) by simpa using hB0) (one_div_pos.2 hB0)] with c hc
  have hcB : |c| * B ≤ 1 := by rw [← le_div_iff₀ hB0]; exact (abs_lt.2 hc).le
  have hrow : ∀ i, ∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t (v0 + c • d)) ≤ (∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t v0)) + c * (∫ t in D.a i..D.b i, M.h t * (exp (expo M (D.z i) t v0) * expo M (D.z i) t d)) +
      (∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t v0)) * (B ^ 2 * c ^ 2) := fun i => by
    have i1 : IntervalIntegrable (fun t => M.h t * exp (expo M (D.z i) t v0)) volume (D.a i) (D.b i) := hint (continuous_exp.comp (expo_cont_t M (D.z i) v0)) i
    have i2 : IntervalIntegrable (fun t => M.h t * (exp (expo M (D.z i) t v0) * expo M (D.z i) t d)) volume (D.a i) (D.b i) := hint ((continuous_exp.comp (expo_cont_t M (D.z i) v0)).mul (expo_cont_t M (D.z i) d)) i
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_mul_const, ← intervalIntegral.integral_add i1 (i2.const_mul c), ← intervalIntegral.integral_add (i1.add (i2.const_mul c)) (i1.mul_const _)]
    refine intervalIntegral.integral_mono_on (hD.long i).le (hint (continuous_exp.comp (expo_cont_t M (D.z i) _)) i) ((i1.add (i2.const_mul c)).add (i1.mul_const _)) fun t ht => ?_
    set y := expo M (D.z i) t d with hy
    have h1 : |c * y| ≤ |c| * B := by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hB i t ht) (abs_nonneg c)
    have h2 := abs_le.1 (abs_exp_sub_one_sub_id_le (h1.trans hcB))
    have h3 : (c * y) ^ 2 ≤ B ^ 2 * c ^ 2 := by
      rw [← sq_abs (c * y)]
      calc |c * y| ^ 2 ≤ (|c| * B) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h1 2
        _ = _ := by rw [mul_pow, sq_abs]; ring
    have h4 := mul_nonneg (M.h_nonneg ((hD.start i).trans ht.1)) (exp_pos (expo M (D.z i) t v0)).le
    have h5 := mul_le_mul_of_nonneg_left (show exp (c * y) ≤ 1 + c * y + B ^ 2 * c ^ 2 by linarith [h2.2]) h4
    have e : exp (expo M (D.z i) t (v0 + c • d)) = exp (expo M (D.z i) t v0) * exp (c * y) := by rw [map_add, map_smul, exp_add, smul_eq_mul]
    simp only [e]
    linarith
  have h1 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hrow i
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul] at h1
  have e1 : ∑ i, D.n i * (log (M.h (D.b i)) + expo M (D.z i) (D.b i) (v0 + c • d)) = ∑ i, D.n i * (log (M.h (D.b i)) + expo M (D.z i) (D.b i) v0) + c * ∑ i, D.n i * expo M (D.z i) (D.b i) d := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by rw [map_add, map_smul, smul_eq_mul]; ring
  unfold covLik firstOrder
  rw [e1]; linarith

/-- `slopeInS` is the slope of the log-likelihood in `s`. -/
lemma hasDeriv_inS (hD : D.Legal) (v0 : Par p) : HasDerivAt (fun s : ℝ => covLik M D (v0 + s • inS p)) (slopeInS M D v0) 0 := by
  obtain ⟨C, hC, h⟩ := near_plane (M := M) hD v0 (inS p)
  rw [hasDerivAt_iff_isLittleO_nhds_zero]
  have h2 : (fun c : ℝ => c ^ 2) =o[𝓝 0] fun c : ℝ => c := Asymptotics.isLittleO_pow_id one_lt_two
  refine Asymptotics.IsBigO.trans_isLittleO (Asymptotics.IsBigO.of_bound C ?_) h2
  filter_upwards [h] with c hc
  have h3 := (below_plane (M := M) hD v0 (c • inS p)).1
  rw [firstOrder_smul, firstOrder_inS] at h3
  rw [firstOrder_inS] at hc
  simp only [zero_add, zero_smul, add_zero, smul_eq_mul]
  rw [norm_eq_abs, norm_of_nonneg (sq_nonneg c), abs_le]
  constructor <;> nlinarith [mul_nonneg hC (sq_nonneg c)]

/-- At the best limiting process the plane is level in `α` and `β`. -/
lemma limit_level (hD : D.Legal) {v0 : Par p} (h0 : IsLimitBest M D v0) {d : Par p} (hd : d.2.1 = 0) : firstOrder M D v0 d = 0 := by
  have key : ∀ d : Par p, d.2.1 = 0 → firstOrder M D v0 d ≤ 0 := fun d hd => by
    by_contra hn
    rw [not_le] at hn
    obtain ⟨C, hC, h⟩ := near_plane (M := M) hD v0 d
    set F := firstOrder M D v0 d
    have h1 : ∀ᶠ c in 𝓝[>] (0 : ℝ), C * c < F := by
      have : Tendsto (fun c : ℝ => C * c) (𝓝[>] 0) (𝓝 (C * 0)) := (continuous_const.mul continuous_id).continuousAt.tendsto.mono_left nhdsWithin_le_nhds
      exact this.eventually_lt_const (by rw [mul_zero]; exact hn)
    obtain ⟨c, h2, h3, h4⟩ := ((h.filter_mono nhdsWithin_le_nhds).and (h1.and self_mem_nhdsWithin)).exists
    have h4 : 0 < c := h4
    have h5 := h0.2 (v0 + c • d) (by simp [h0.1, hd])
    nlinarith
  refine le_antisymm (key d hd) ?_
  have := key ((-1 : ℝ) • d) (by simp [hd])
  rw [firstOrder_smul] at this; linarith

/-- So no point is above `g(0) + s D`, and one that is not the limiting process is below. -/
lemma below_limit (hD : D.Legal) {v0 : Par p} (h0 : IsLimitBest M D v0) {v : Par p} (hv : 0 < v.2.1) : covLik M D v < covLik M D v0 + v.2.1 * slopeInS M D v0 := by
  obtain ⟨i, -⟩ := hD.some_event
  have h1 := (below_plane (M := M) hD v0 (v - v0)).2 ⟨i, by
    by_contra hno
    push Not at hno
    have e1 := hno _ (left_mem_Icc.2 (hD.long i).le)
    have e2 := hno _ (right_mem_Icc.2 (hD.long i).le)
    simp only [expo_apply, Prod.fst_sub, Prod.snd_sub, h0.1, sub_zero] at e1 e2
    have h3 := mul_lt_mul_of_pos_left (M.u_lt (hD.start i) (hD.long i)) hv
    linarith⟩
  rw [add_sub_cancel] at h1
  have e : v - v0 = v.2.1 • inS p + ((v - v0) - v.2.1 • inS p) := by abel
  rw [e, firstOrder_add, firstOrder_smul, firstOrder_inS, limit_level hD h0 (d := (v - v0) - v.2.1 • inS p) (by simp [inS, h0.1]), add_zero] at h1
  exact h1

/-! ## Every way out leads down -/

/-- The step of Theorem 1: along any sequence that runs off with `s ≥ 0` in a direction in which some rate moves, the log-likelihood falls without end, if the limiting process has a best fit. -/
lemma runs_down (hD : D.Legal) {v0 : Par p} (h0 : IsLimitBest M D v0) {v : ℕ → Par p} {r : ℕ → ℝ} {d : Par p} (hr : Tendsto r atTop atTop) (hd : Tendsto (fun n => (r n)⁻¹ • v n) atTop (𝓝 d)) (hs : 0 ≤ d.2.1)
    (hne : ∃ i, ∃ t ∈ Icc (D.a i) (D.b i), expo M (D.z i) t d ≠ 0) (V : ℝ) : ∃ n, covLik M D (v n) < V := by
  set c0 := ∑ i, D.n i * log (M.h (D.b i)) with hc0
  let Λ : Par p → ℝ := fun v => ∑ i, D.n i * expo M (D.z i) (D.b i) v
  have hΛc : Continuous Λ := continuous_finsetSum _ fun i _ => continuous_const.mul (expo M (D.z i) (D.b i)).continuous_of_finiteDimensional
  have hΛs : ∀ (c : ℝ) v, Λ (c • v) = c * Λ v := fun c v => by
    simp only [Λ, map_smul, smul_eq_mul, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  have hback : ∀ᶠ n in atTop, v n = r n • ((r n)⁻¹ • v n) := (hr.eventually_gt_atTop 0).mono fun n hn => by rw [smul_smul, mul_inv_cancel₀ (ne_of_gt hn), one_smul]
  have hlik : ∀ v, covLik M D v = c0 + Λ v - ∑ i, ∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t v) := fun v => by
    unfold covLik; rw [hc0, ← Finset.sum_add_distrib]; congr 1; exact Finset.sum_congr rfl fun i _ => by ring
  have hlim : Tendsto (fun n => Λ ((r n)⁻¹ • v n)) atTop (𝓝 (Λ d)) := (hΛc.tendsto d).comp hd
  suffices h : Tendsto (fun n => covLik M D (v n)) atTop atBot from (h.eventually_lt_atBot V).exists
  by_cases h1 : ∃ i, ∃ t ∈ Icc (D.a i) (D.b i), 0 < expo M (D.z i) t d
  · -- an integral grows as an exponential
    obtain ⟨i, t0, ht0, hpos⟩ := h1
    set c := expo M (D.z i) t0 d / 2 with hc
    have hcp : 0 < c := half_pos hpos
    have hopen : ∀ᶠ q in 𝓝 (d, t0), c < expo M (D.z i) q.2 q.1 := ((expo_continuous M (D.z i)).tendsto (d, t0)).eventually_const_lt (show c < expo M (D.z i) t0 d by rw [hc]; linarith)
    rw [nhds_prod_eq] at hopen
    obtain ⟨pa, hpa, pb, hpb, hab⟩ := eventually_prod_iff.1 hopen
    obtain ⟨e, he, hball⟩ := Metric.eventually_nhds_iff.1 hpb
    set x1 := max (D.a i) (t0 - e / 2) with hx1
    set x2 := min (D.b i) (t0 + e / 2) with hx2
    have hlong := hD.long i
    have h12 : x1 < x2 := max_lt (lt_min hlong (by linarith [ht0.1])) (lt_min (by linarith [ht0.2]) (by linarith))
    have hx10 : 0 ≤ x1 := (hD.start i).trans (le_max_left _ _)
    set κ := ∫ t in x1..x2, M.h t with hκ
    have hκ0 : 0 < κ := intervalIntegral.intervalIntegral_pos_of_pos_on (M.h_continuous.intervalIntegrable _ _) (fun t ht => M.h_pos (hx10.trans_lt ht.1)) h12
    have hexp : Tendsto (fun n => c0 + r n * (Λ d + 1) - κ * exp (r n * c)) atTop atBot := by
      have h2 : Tendsto (fun x : ℝ => x * ((Λ d + 1) - κ * (exp (c * x) / x))) atTop atBot := by
        have h3 : Tendsto (fun x : ℝ => exp (c * x) / x) atTop atTop := by simpa using tendsto_exp_mul_div_rpow_atTop 1 c hcp
        have h4 : Tendsto (fun x : ℝ => (Λ d + 1) - κ * (exp (c * x) / x)) atTop atBot :=
          (tendsto_atBot_add_const_left _ (Λ d + 1) (tendsto_neg_atTop_atBot.comp (h3.const_mul_atTop hκ0))).congr fun x => by simp only [Function.comp]; ring
        exact tendsto_id.atTop_mul_atBot₀ h4
      refine ((tendsto_atBot_add_const_left _ c0 h2).comp hr).congr' ?_
      filter_upwards [hr.eventually_gt_atTop 0] with n hn
      simp only [Function.comp]; rw [mul_comm c]; field_simp; ring
    refine tendsto_atBot_mono' _ ?_ hexp
    filter_upwards [hback, hr.eventually_gt_atTop 0, hd.eventually hpa, hlim.eventually_lt_const (lt_add_one _)] with n n1 n2 n3 n4
    have hint : ∀ x y, IntervalIntegrable (fun t => M.h t * exp (expo M (D.z i) t (v n))) volume x y := fun x y => (rate_continuous M (D.z i) (v n)).intervalIntegrable x y
    have h2 : κ * exp (r n * c) ≤ ∫ t in x1..x2, M.h t * exp (expo M (D.z i) t (v n)) := by
      rw [hκ, ← intervalIntegral.integral_mul_const]
      refine intervalIntegral.integral_mono_on h12.le ((M.h_continuous.intervalIntegrable _ _).mul_const _) (hint _ _) fun t ht => ?_
      refine mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) (M.h_nonneg (hx10.trans ht.1))
      have h3 := hab n3 (hball (y := t) (by
        rw [Real.dist_eq, abs_lt]
        constructor <;> linarith [ht.1, ht.2, le_max_right (D.a i) (t0 - e / 2), min_le_right (D.b i) (t0 + e / 2)]))
      rw [n1, map_smul, smul_eq_mul]
      exact mul_le_mul_of_nonneg_left (le_of_lt h3) (le_of_lt n2)
    have h3 : ∫ t in x1..x2, M.h t * exp (expo M (D.z i) t (v n)) ≤ ∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t (v n)) := by
      refine intervalIntegral.integral_mono_interval (le_max_left _ _) h12.le (min_le_left _ _) ?_ (hint _ _)
      filter_upwards [ae_restrict_mem measurableSet_Ioc] with t ht
      exact mul_nonneg (M.h_nonneg ((hD.start i).trans ht.1.le)) (exp_pos _).le
    have h4 := Finset.single_le_sum (f := fun i => ∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t (v n))) (fun i _ => watched_nonneg hD (v n) i) (Finset.mem_univ i)
    have h5 : Λ (v n) ≤ r n * (Λ d + 1) := by rw [n1, hΛs]; exact mul_le_mul_of_nonneg_left (le_of_lt n4) (le_of_lt n2)
    simp only [hlik] at h4 ⊢; linarith
  · push Not at h1
    rcases lt_or_ge (Λ d) 0 with h2 | h2
    · -- the events' sum falls
      refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_left _ c0 (hr.atTop_mul_neg h2 hlim))
      filter_upwards [hback] with n n1
      have h4 := Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => watched_nonneg (M := M) hD (v n) i
      have h5 : Λ (v n) = r n * Λ ((r n)⁻¹ • v n) := by conv_lhs => rw [n1, hΛs]
      rw [hlik, h5]; linarith
    · -- nothing is left but directions of the limiting process, in which there is a best fit
      exfalso
      have hend : ∀ i, 0 < D.n i → expo M (D.z i) (D.b i) d = 0 := fun i hi => by
        by_contra hn
        have h3 : expo M (D.z i) (D.b i) d < 0 := lt_of_le_of_ne (h1 i _ (right_mem_Icc.2 (hD.long i).le)) hn
        have h4 : Λ d < 0 := Finset.sum_neg' (fun j _ => mul_nonpos_of_nonneg_of_nonpos (hD.n_nonneg j) (h1 j _ (right_mem_Icc.2 (hD.long j).le))) ⟨i, Finset.mem_univ i, mul_neg_of_pos_of_neg hi h3⟩
        linarith
      obtain ⟨j, hj⟩ := hD.some_event
      have hd0 : d.2.1 = 0 := by
        by_contra hn
        have h3 : 0 < d.2.1 := lt_of_le_of_ne hs (Ne.symm hn)
        have h4 := h1 j _ (left_mem_Icc.2 (hD.long j).le)
        have h5 := hend j hj
        rw [expo_apply] at h4 h5
        have := mul_lt_mul_of_pos_left (M.u_lt (hD.start j) (hD.long j)) h3
        linarith
      -- `v0 + d` would be better than `v0`
      have h3 := h0.2 (v0 + d) (by simp [h0.1, hd0])
      have hΛ : Λ d = 0 := le_antisymm (Finset.sum_nonpos fun j _ => mul_nonpos_of_nonneg_of_nonpos (hD.n_nonneg j) (h1 j _ (right_mem_Icc.2 (hD.long j).le))) h2
      obtain ⟨i, hi⟩ := hne
      obtain ⟨t, ht, ht0, htne⟩ := nonzero_later hD i (expo_cont_t M (D.z i) d) hi
      have h4 : ∀ i, ∀ t ∈ Icc (D.a i) (D.b i), exp (expo M (D.z i) t (v0 + d)) ≤ exp (expo M (D.z i) t v0) := fun i t ht => exp_le_exp.2 (by rw [map_add]; linarith [h1 i t ht])
      have hc : ∀ i v, Continuous fun t => exp (expo M (D.z i) t v) := fun i v => continuous_exp.comp (expo_cont_t M (D.z i) v)
      have h5 : ∑ i, ∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t (v0 + d)) < ∑ i, ∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t v0) := by
        refine Finset.sum_lt_sum (fun i _ => ?_) ⟨i, Finset.mem_univ i, watched_lt hD i (hc i _) (hc i _) (h4 i) ⟨t, ht, ht0, exp_lt_exp.2 ?_⟩⟩
        · exact intervalIntegral.integral_mono_on (hD.long i).le ((rate_continuous _ _ _).intervalIntegrable _ _) ((rate_continuous _ _ _).intervalIntegrable _ _)
            fun t ht => mul_le_mul_of_nonneg_left (h4 i t ht) (M.h_nonneg ((hD.start i).trans ht.1))
        · rw [map_add]; have := lt_of_le_of_ne (h1 i t ht) htne; linarith
      have h6 : Λ (v0 + d) = Λ v0 := by
        have : Λ (v0 + d) = Λ v0 + Λ d := by simp only [Λ, map_add, mul_add, Finset.sum_add_distrib]
        rw [this, hΛ, add_zero]
      rw [hlik, hlik, h6] at h3
      linarith

/-- `s`, as a linear number of the parameters. -/
def sOf (p : ℕ) : Par p →ₗ[ℝ] ℝ where
  toFun v := v.2.1
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

lemma sOf_apply (v : Par p) : sOf p v = v.2.1 := rfl

/-- Parameters with the same exponents all over what was watched have the same log-likelihood. -/
lemma lik_same (hD : D.Legal) {v w : Par p} (e : ∀ i, ∀ t ∈ Icc (D.a i) (D.b i), expo M (D.z i) t w = expo M (D.z i) t v) : covLik M D w = covLik M D v := by
  have h1 : ∑ i, D.n i * (log (M.h (D.b i)) + expo M (D.z i) (D.b i) w) = ∑ i, D.n i * (log (M.h (D.b i)) + expo M (D.z i) (D.b i) v) := Finset.sum_congr rfl fun i _ => by rw [e i _ (right_mem_Icc.2 (hD.long i).le)]
  have h2 : ∑ i, ∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t w) = ∑ i, ∫ t in D.a i..D.b i, M.h t * exp (expo M (D.z i) t v) := Finset.sum_congr rfl fun i _ => intervalIntegral.integral_congr fun t ht => by
    rw [uIcc_of_le (hD.long i).le] at ht
    simp only [e i t ht]
  unfold covLik; rw [h1, h2]

/-- With the limiting process allowed there is a highest point, if the limiting process has a best fit. -/
lemma highest_with_limit (hD : D.Legal) {v0 : Par p} (h0 : IsLimitBest M D v0) : ∃ v : Par p, 0 ≤ v.2.1 ∧ ∀ w : Par p, 0 ≤ w.2.1 → covLik M D w ≤ covLik M D v := by
  let J := {q : ι × ℝ // q.2 ∈ Icc (D.a q.1) (D.b q.1)}
  let A : J → Par p →ₗ[ℝ] ℝ := fun q => expo M (D.z q.1.1) q.1.2
  have h1 : ∀ v ∈ {v : Par p | 0 ≤ v.2.1}, ∀ _ : Unit, (0 : ℝ) ≤ 0 + sOf p v := fun v hv _ => by rw [zero_add]; exact hv
  have h2 : ∀ v ∈ {v : Par p | 0 ≤ v.2.1}, ∀ w, (∀ _ : Unit, (0 : ℝ) ≤ 0 + sOf p w) → (∀ q, A q w = A q v) → w ∈ {v : Par p | 0 ≤ v.2.1} ∧ covLik M D w = covLik M D v := fun v _ w hw hsame =>
    ⟨by have := hw (); rw [zero_add] at this; exact this, lik_same hD fun i t ht => hsame ⟨(i, t), ht⟩⟩
  have h3 : ∀ V, IsClosed {v : Par p | v ∈ {v : Par p | 0 ≤ v.2.1} ∧ V ≤ covLik M D v} := fun V => (isClosed_le continuous_const continuous_snd.fst).inter (isClosed_le continuous_const (covLik_continuous M D))
  have h4 : ∀ (v : ℕ → Par p) (r : ℕ → ℝ) (d : Par p), (∀ n, v n ∈ {v : Par p | 0 ≤ v.2.1}) → Tendsto r atTop atTop → Tendsto (fun n => (r n)⁻¹ • v n) atTop (𝓝 d) → (∀ _ : Unit, 0 ≤ sOf p d) → (∃ q, A q d ≠ 0) → ∀ V, ∃ n, covLik M D (v n) < V :=
    fun v r d _ hr hd hC ⟨q, hq⟩ V => runs_down hD h0 hr hd (hC ()) ⟨q.1.1, q.1.2, q.2, hq⟩ V
  have hne : {v : Par p | 0 ≤ v.2.1}.Nonempty := ⟨0, le_refl (0 : ℝ)⟩
  clear_value A
  obtain ⟨v, hv, hmax⟩ := AdditiveHighest.exists_highest (V := Par p) (K := Unit) (J := J) (fun _ : Unit => sOf p) (fun _ => 0) A (P := {v : Par p | 0 ≤ v.2.1}) (f := covLik M D) h1 h2 h3 h4 hne
  exact ⟨v, hv, fun w hw => hmax w hw⟩

/-! ## The theorem -/

/-- **Theorem 1** of growth_covariates.rst. A GoelOkumoto, a YamadaDelayedS or a RayleighDefects with covariates, every event at a known time, at the end of a stretch watched of a length above 0. If the limiting process has a best fit, the model has one exactly if the slope of the log-likelihood in `s` is above 0
there. -/
theorem growth_covariates_best_iff (hD : D.Legal) {v0 : Par p} (h0 : IsLimitBest M D v0) : (∃ v, IsCovBest M D v) ↔ 0 < slopeInS M D v0 := by
  have hderiv := hasDeriv_inS (M := M) hD v0
  have hs : ∀ s : ℝ, (v0 + s • inS p).2.1 = s := fun s => by simp [inS, h0.1]
  constructor
  · rintro ⟨v, hv, hbest⟩
    by_contra hn
    rw [not_lt] at hn
    have h1 := below_limit hD h0 hv
    have h2 := mul_nonpos_of_nonneg_of_nonpos hv.le hn
    -- but the model comes as near to the limiting process as one likes
    have h3 : Tendsto (fun s : ℝ => covLik M D (v0 + s • inS p)) (𝓝[>] 0) (𝓝 (covLik M D (v0 + (0 : ℝ) • inS p))) := hderiv.continuousAt.tendsto.mono_left nhdsWithin_le_nhds
    rw [zero_smul, add_zero] at h3
    have h4 : covLik M D v0 ≤ covLik M D v := le_of_tendsto h3 (Filter.Eventually.mono self_mem_nhdsWithin fun s hs' => hbest _ (by rw [hs]; exact hs'))
    linarith
  · intro hpos
    -- a point with `s > 0` above the limiting process
    obtain ⟨s1, hs1, h1⟩ : ∃ s > (0 : ℝ), covLik M D v0 < covLik M D (v0 + s • inS p) := by
      have h2 := hderiv.tendsto_slope_zero_right
      simp only [zero_add, zero_smul, add_zero, smul_eq_mul] at h2
      obtain ⟨s, h3, h4⟩ := ((h2.eventually_const_lt hpos).and self_mem_nhdsWithin).exists
      have h4 : 0 < s := h4
      exact ⟨s, h4, by have := pos_of_mul_pos_right h3 (inv_pos.2 h4).le; linarith⟩
    -- the highest point with `s ≥ 0`
    obtain ⟨v, hv, hmax⟩ := highest_with_limit hD h0
    have hv : 0 ≤ v.2.1 := hv
    refine ⟨v, lt_of_le_of_ne hv fun h => ?_, fun w hw => hmax w hw.le⟩
    have h2 := h0.2 v h.symm
    have h3 := hmax (v0 + s1 • inS p) (by rw [hs]; exact hs1.le)
    linarith

/-- **Theorem 1** of growth_covariates.rst, only one: two best fits have the same `s`, and the same rate at every time of every stretch, so that they differ by a combination of the covariates that is the same in every stretch. -/
theorem growth_covariates_one_best (hD : D.Legal) {v w : Par p} (hv : IsCovBest M D v) (hw : IsCovBest M D w) : v.2.1 = w.2.1 ∧ ∀ i, v.1 + v.2.2 ⬝ᵥ D.z i = w.1 + w.2.2 ⬝ᵥ D.z i := by
  have h1 : ∀ i, ∀ t ∈ Icc (D.a i) (D.b i), expo M (D.z i) t (w - v) = 0 := by
    by_contra hno
    push Not at hno
    -- half way is better than both
    set m : Par p := v + (1 / 2 : ℝ) • (w - v) with hm
    have e1 : v = m + (-(1 / 2) : ℝ) • (w - v) := by rw [hm, add_assoc, ← add_smul]; norm_num
    have e2 : w = m + (1 / 2 : ℝ) • (w - v) := by rw [hm, add_assoc, ← add_smul]; norm_num
    obtain ⟨i, t, ht, hne⟩ := hno
    have h2 : ∀ c : ℝ, c ≠ 0 → covLik M D (m + c • (w - v)) < covLik M D m + c * firstOrder M D m (w - v) := fun c hc => by
      rw [← firstOrder_smul]
      exact (below_plane hD m _).2 ⟨i, t, ht, by rw [map_smul, smul_eq_mul]; exact mul_ne_zero hc hne⟩
    have h3 := h2 (-(1 / 2)) (by norm_num)
    have h4 := h2 (1 / 2) (by norm_num)
    rw [← e1] at h3
    rw [← e2] at h4
    have h5 := hv.2 m (by have := hv.1; have := hw.1; simp only [hm, Prod.snd_add, Prod.fst_add, Prod.smul_snd, Prod.smul_fst, Prod.snd_sub, Prod.fst_sub, smul_eq_mul]; linarith)
    have h6 := hv.2 w hw.1
    have h7 := hw.2 v hv.1
    linarith
  obtain ⟨i, -⟩ := hD.some_event
  have hs : v.2.1 = w.2.1 := by
    have a1 := h1 i _ (left_mem_Icc.2 (hD.long i).le)
    have a2 := h1 i _ (right_mem_Icc.2 (hD.long i).le)
    simp only [expo_apply, Prod.fst_sub, Prod.snd_sub] at a1 a2
    have a3 := M.u_lt (hD.start i) (hD.long i)
    have a4 : (w.2.1 - v.2.1) * (M.u (D.a i) - M.u (D.b i)) = 0 := by linarith
    rcases mul_eq_zero.1 a4 with h | h <;> linarith
  refine ⟨hs, fun i => ?_⟩
  have a1 := h1 i _ (left_mem_Icc.2 (hD.long i).le)
  simp only [expo_apply, Prod.fst_sub, Prod.snd_sub, sub_dotProduct, hs] at a1
  linarith

end Surpyval.GrowthCovariatesModel

#print axioms Surpyval.GrowthCovariatesModel.growth_covariates_best_iff
#print axioms Surpyval.GrowthCovariatesModel.growth_covariates_one_best
#print axioms Surpyval.GrowthCovariatesModel.hasDeriv_inS
