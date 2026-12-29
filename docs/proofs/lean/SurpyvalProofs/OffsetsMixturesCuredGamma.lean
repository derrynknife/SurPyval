import SurpyvalProofs.OffsetsMixturesCured

/-!
# A cured share: when there is a best answer, for a Gamma

Theorem 17 of `docs/proofs/offsets_mixtures.rst` for the Gamma: `y - x · α` is the log of a Gamma variable of the shape `k` and
rate 1. The covariates include a 1.
-/

open Real Set Filter Topology Matrix MeasureTheory

namespace Surpyval.OffsetsMixturesCuredGamma

open GeneralBest OffsetsMixturesCured GeneralLogConcave

/-! ## The log of a Gamma variable -/

/-- The log of its density. -/
noncomputable def gammaLog (k v : ℝ) : ℝ := k * v - exp v - log (Gamma k)

/-- The chance to be at most `v`. -/
noncomputable def gammaBy (k v : ℝ) : ℝ := ∫ u in Iic v, exp (k * u - exp u) / Gamma k

lemma gammaBy_mem {k : ℝ} (hk : 0 < k) (v : ℝ) : 0 < gammaBy k v ∧ gammaBy k v < 1 :=
  ⟨(log_gamma_law hk).F_pos v, (log_gamma_law hk).F_lt_one v⟩

/-- The integral of the density, not divided by `Γ(k)`, is continuous in `k` and `v` together. -/
lemma part_continuous : ContinuousOn (fun q : ℝ × ℝ => ∫ u in Iic q.2, exp (q.1 * u - exp u)) {q | 0 < q.1} := by
  -- with the end moved to 0
  have e (q : ℝ × ℝ) : ∫ u in Iic q.2, exp (q.1 * u - exp u) = ∫ u in Iic (0 : ℝ), exp (q.1 * (u + q.2) - exp (u + q.2)) := by
    have := (measurePreserving_add_right (volume : Measure ℝ) q.2).setIntegral_preimage_emb (measurableEmbedding_addRight q.2)
      (fun u => exp (q.1 * u - exp u)) (Iic q.2)
    rw [preimage_add_const_Iic, sub_self] at this; exact this.symm
  simp only [e]
  intro q₀ hq₀
  have hq₀ : 0 < q₀.1 := hq₀
  refine ContinuousAt.continuousWithinAt ?_
  refine continuousAt_of_dominated (bound := fun u => exp (q₀.1 / 2 * u + 2 * q₀.1 * (|q₀.2| + 1))) ?_ ?_ ?_ ?_
  · exact Eventually.of_forall fun q => (by fun_prop : Continuous fun u : ℝ => exp (q.1 * (u + q.2) - exp (u + q.2))).aestronglyMeasurable
  · have h1 : ∀ᶠ q : ℝ × ℝ in 𝓝 q₀, q₀.1 / 2 < q.1 := (continuous_fst.tendsto q₀).eventually (lt_mem_nhds (half_lt_self hq₀))
    have h2 : ∀ᶠ q : ℝ × ℝ in 𝓝 q₀, q.1 < 2 * q₀.1 := (continuous_fst.tendsto q₀).eventually (gt_mem_nhds (by linarith))
    have h3 : ∀ᶠ q : ℝ × ℝ in 𝓝 q₀, |q.2| < |q₀.2| + 1 := (continuous_snd.abs.tendsto q₀).eventually (gt_mem_nhds (by linarith))
    filter_upwards [h1, h2, h3] with q a1 a2 a3
    refine (ae_restrict_iff' measurableSet_Iic).mpr (Eventually.of_forall fun u hu => ?_)
    have hu : u ≤ 0 := hu
    rw [Real.norm_of_nonneg (exp_pos _).le]
    refine exp_le_exp.mpr ?_
    have b1 : q.1 * u ≤ q₀.1 / 2 * u := mul_le_mul_of_nonpos_right a1.le hu
    have b2 : q.1 * q.2 ≤ 2 * q₀.1 * (|q₀.2| + 1) := by
      have c1 : q.1 * q.2 ≤ q.1 * |q.2| := mul_le_mul_of_nonneg_left (le_abs_self _) (by linarith)
      have c2 : q.1 * |q.2| ≤ 2 * q₀.1 * (|q₀.2| + 1) := mul_le_mul a2.le a3.le (abs_nonneg _) (by linarith)
      linarith
    have := exp_pos (u + q.2)
    nlinarith
  · have h1 : IntegrableOn (fun u : ℝ => exp (q₀.1 / 2 * u)) (Iic 0) := integrableOn_exp_mul_Iic (half_pos hq₀) 0
    simp only [exp_add]
    exact h1.mul_const _
  · exact Eventually.of_forall fun u => (by fun_prop : Continuous fun q : ℝ × ℝ => exp (q.1 * (u + q.2) - exp (u + q.2))).continuousAt

lemma Gamma_continuousOn : ContinuousOn Gamma (Ioi 0) := fun k hk =>
  (differentiableAt_Gamma fun m => by have hk : 0 < k := hk; have : (0 : ℝ) ≤ m := Nat.cast_nonneg m; linarith).continuousAt.continuousWithinAt

lemma gammaBy_continuous : ContinuousOn (fun q : ℝ × ℝ => gammaBy q.1 q.2) {q | 0 < q.1} := by
  have h1 : ContinuousOn (fun q : ℝ × ℝ => (∫ u in Iic q.2, exp (q.1 * u - exp u)) / Gamma q.1) {q | 0 < q.1} :=
    part_continuous.div (Gamma_continuousOn.comp continuousOn_fst fun q hq => hq) fun q hq => (Gamma_pos_of_pos hq).ne'
  refine h1.congr fun q _ => ?_
  exact integral_div _ _

/-- `Γ(k + 1) ≥ k^k e^(-k)`. -/
lemma gamma_floor {k : ℝ} (hk : 0 < k) : k * log k - k ≤ log (Gamma (k + 1)) := by
  have h1 : exp (k * log k - k) ≤ Gamma (k + 1) := by
    rw [Gamma_eq_integral (by linarith), add_sub_cancel_right]
    have hi : IntegrableOn (fun x : ℝ => exp (-x) * x ^ k) (Ioi 0) := by
      have := GammaIntegral_convergent (show 0 < k + 1 by linarith)
      rwa [add_sub_cancel_right] at this
    have h2 : ∫ x in Ioi k, exp (-x) * k ^ k = exp (k * log k - k) := by
      rw [integral_mul_const, integral_exp_neg_Ioi, sub_eq_add_neg, exp_add, mul_comm k (log k), ← rpow_def_of_pos hk]; ring
    rw [← h2]
    refine (setIntegral_mono_on ((integrableOn_exp_neg_Ioi k).mul_const _) (hi.mono_set (Ioi_subset_Ioi hk.le)) measurableSet_Ioi fun x hx => ?_).trans
      (setIntegral_mono_set hi ?_ (Eventually.of_forall fun x (hx : x ∈ Ioi k) => (hk.trans hx : 0 < x)))
    · exact mul_le_mul_of_nonneg_left (rpow_le_rpow hk.le (le_of_lt hx) hk.le) (exp_pos _).le
    · refine (ae_restrict_iff' measurableSet_Ioi).mpr (Eventually.of_forall fun x hx => ?_)
      have hx : 0 < x := hx
      simp only [Pi.zero_apply]; positivity
  have := log_le_log (exp_pos _) h1
  rwa [log_exp] at this

/-- `e^u - 1 - u`. -/
noncomputable def chi (u : ℝ) : ℝ := exp u - 1 - u

lemma chi_nonneg (u : ℝ) : 0 ≤ chi u := by have := add_one_le_exp u; unfold chi; linarith

/-- The log density is at most `log k - k χ(v - log k)`. -/
lemma gammaLog_le {k : ℝ} (hk : 0 < k) (v : ℝ) : gammaLog k v ≤ log k - k * chi (v - log k) := by
  have h1 := gamma_floor hk
  rw [Gamma_add_one hk.ne', log_mul hk.ne' (Gamma_pos_of_pos hk).ne'] at h1
  have h2 : exp v = k * exp (v - log k) := by rw [exp_sub, exp_log hk]; field_simp
  unfold gammaLog chi
  rw [h2]; linarith

/-- `χ` is above a line in `|u|`, as steep as its chord to `ε`. -/
lemma chi_line {ε : ℝ} (hε : 0 < ε) : ∃ m > 0, ∀ u, m * (|u| - ε) ≤ chi u := by
  have pos {u : ℝ} (hu : u ≠ 0) : 0 < chi u := by have := add_one_lt_exp hu; unfold chi; linarith
  have hconv : ConvexOn ℝ univ chi := by
    have h1 : ConvexOn ℝ univ fun u : ℝ => exp u + (-u + -1) :=
      convexOn_exp.add ((LinearMap.convexOn (-LinearMap.id) convex_univ).add (convexOn_const _ convex_univ))
    exact h1.congr fun u _ => by simp only [chi]; ring
  have h0 : chi 0 = 0 := by simp [chi]
  set m := min (chi ε) (chi (-ε)) / ε
  have hm : 0 < m := div_pos (lt_min (pos hε.ne') (pos (neg_ne_zero.mpr hε.ne'))) hε
  refine ⟨m, hm, fun u => ?_⟩
  rcases le_or_gt |u| ε with h | h
  · exact (mul_nonpos_of_nonneg_of_nonpos hm.le (by linarith)).trans (chi_nonneg u)
  · -- `±ε` is on the way from 0 to `u`
    have hu : 0 < |u| := hε.trans h
    have ht : ε / |u| ∈ Icc (0 : ℝ) 1 := ⟨by positivity, (div_le_one hu).mpr h.le⟩
    have h1 := hconv.2 (mem_univ (0 : ℝ)) (mem_univ u) (sub_nonneg.mpr ht.2) ht.1 (by ring : 1 - ε / |u| + ε / |u| = 1)
    simp only [smul_eq_mul, mul_zero, zero_add, h0] at h1
    have h2 : min (chi ε) (chi (-ε)) ≤ chi (ε / |u| * u) := by
      rcases le_total 0 u with h3 | h3
      · rw [abs_of_nonneg h3, div_mul_cancel₀ _ (by rw [abs_of_nonneg h3] at hu; exact hu.ne')]; exact min_le_left _ _
      · have hu' : u ≠ 0 := by intro hc; rw [hc, abs_zero] at hu; exact lt_irrefl _ hu
        have : ε / |u| * u = -ε := by rw [abs_of_nonpos h3]; field_simp
        rw [this]; exact min_le_right _ _
    have h3 : m * |u| ≤ chi u := by
      have h4 := h2.trans h1
      rw [div_mul_eq_mul_div, le_div_iff₀ hu] at h4
      have : m * |u| = min (chi ε) (chi (-ε)) * |u| / ε := by ring
      rw [this, div_le_iff₀ hε]; linarith
    nlinarith

/-! ## The likelihood -/

variable {d : ℕ} {ι : Type*} [Fintype ι]

/-- The log-likelihood at `q = (p, α, k)`. -/
noncomputable def curedGamma (rows : ι → CuredRow d) (q : ℝ × (Fin d → ℝ) × ℝ) : ℝ :=
  ∑ i, (rows i).n * if (rows i).failed then log q.1 + gammaLog q.2.2 ((rows i).y - (rows i).x ⬝ᵥ q.2.1)
    else log (1 - q.1 * gammaBy q.2.2 ((rows i).y - (rows i).x ⬝ᵥ q.2.1))

variable {rows : ι → CuredRow d}

lemma running_pos {p k : ℝ} (hp0 : 0 < p) (hp : p ≤ 1) (hk : 0 < k) (v : ℝ) : 0 < 1 - p * gammaBy k v ∧ 1 - p * gammaBy k v ≤ 1 := by
  obtain ⟨g1, g2⟩ := gammaBy_mem hk v
  have := mul_le_mul_of_nonneg_right hp g1.le
  exact ⟨by linarith, by linarith [mul_pos hp0 g1]⟩

lemma curedGamma_continuous : ContinuousOn (curedGamma rows) (shares d) := by
  refine continuousOn_finsetSum _ fun i _ => ?_
  have hW : Continuous fun q : ℝ × (Fin d → ℝ) × ℝ => (rows i).y - (rows i).x ⬝ᵥ q.2.1 := by simp only [dotProduct]; fun_prop
  have hG : ContinuousOn (fun q : ℝ × (Fin d → ℝ) × ℝ => log (Gamma q.2.2)) (shares d) :=
    (Gamma_continuousOn.comp (by fun_prop) fun q (hq : q ∈ shares d) => hq.2.2).log fun q hq => (Gamma_pos_of_pos hq.2.2).ne'
  have failure : ContinuousOn (fun q : ℝ × (Fin d → ℝ) × ℝ => log q.1 + gammaLog q.2.2 ((rows i).y - (rows i).x ⬝ᵥ q.2.1)) (shares d) := by
    refine (ContinuousOn.log (by fun_prop) fun q (hq : q ∈ shares d) => hq.1.ne').add ?_
    exact (((by fun_prop : Continuous fun q : ℝ × (Fin d → ℝ) × ℝ => q.2.2).mul hW).sub (continuous_exp.comp hW)).continuousOn.sub hG
  have running : ContinuousOn (fun q : ℝ × (Fin d → ℝ) × ℝ => log (1 - q.1 * gammaBy q.2.2 ((rows i).y - (rows i).x ⬝ᵥ q.2.1))) (shares d) := by
    have h1 : ContinuousOn (fun q : ℝ × (Fin d → ℝ) × ℝ => gammaBy q.2.2 ((rows i).y - (rows i).x ⬝ᵥ q.2.1)) (shares d) :=
      gammaBy_continuous.comp (f := fun q : ℝ × (Fin d → ℝ) × ℝ => (q.2.2, (rows i).y - (rows i).x ⬝ᵥ q.2.1))
        ((by fun_prop : Continuous fun q : ℝ × (Fin d → ℝ) × ℝ => q.2.2).prodMk hW).continuousOn fun q hq => hq.2.2
    exact (continuousOn_const.sub (continuousOn_fst.mul h1)).log fun q hq => (running_pos hq.1 hq.2.1 hq.2.2 _).1.ne'
  rcases Bool.eq_false_or_eq_true (rows i).failed with hf | hf
  · simp only [hf, ite_true]; exact continuousOn_const.mul failure
  · simp only [hf, Bool.false_eq_true, ite_false]; exact continuousOn_const.mul running

/-- The covariates include a 1: some coefficients give 1 for every row. -/
def HasOne (rows : ι → CuredRow d) (e : Fin d → ℝ) : Prop := ∀ i, (rows i).x ⬝ᵥ e = 1

lemma failed_pos (hn : ∀ i, 0 < (rows i).n) (hf : ∃ i, (rows i).failed = true) : 0 < failed rows := by
  obtain ⟨i, hi⟩ := hf
  exact Finset.sum_pos' (fun j _ => by split_ifs; exacts [(hn j).le, le_rfl]) ⟨i, Finset.mem_univ i, by simp only [hi, ite_true]; exact hn i⟩

/-- The log-likelihood is at most `R log p + R log k - c k max(1, |β|)`, with `β` the coefficients with `log k` added to their
constant. -/
lemma curedGamma_le (hn : ∀ i, 0 < (rows i).n) (hf : ∃ i, (rows i).failed = true) (hs : Spans rows) (hno : ¬Fitted rows) {e : Fin d → ℝ}
    (he : HasOne rows e) : ∃ c > 0, ∀ q ∈ shares d, curedGamma rows q ≤ failed rows * log q.1 + failed rows * log q.2.2 -
      c * q.2.2 * max 1 ‖q.2.1 + log q.2.2 • e‖ := by
  have hR := failed_pos hn hf
  have hT : IsClosed {v : (Fin d → ℝ) × ℝ | 0 ≤ v.2} := isClosed_le continuous_const continuous_snd
  obtain ⟨c₀, hc₀, hle⟩ := far_coercive (rows := rows) hT (fun v hv c hc => mul_nonneg hc.le hv) hn fun v hv h0 => by
    have h1 := far_zero hn h0
    have hv : 0 ≤ v.2 := hv
    rcases hv.eq_or_lt with h2 | h2
    · exact Prod.ext (hs v.1 fun i hi => by rw [← h1 i hi, ← h2, zero_mul]) h2.symm
    · refine absurd ⟨(1 / v.2) • v.1, fun i hi => ?_⟩ hno
      rw [dotProduct_smul, ← h1 i hi, smul_eq_mul]; field_simp
  obtain ⟨ε, hε, hεR⟩ : ∃ ε > 0, c₀ / 2 = failed rows * ε := ⟨c₀ / (2 * failed rows), by positivity, by field_simp⟩
  obtain ⟨m, hm, hchi⟩ := chi_line hε
  refine ⟨m * c₀ / 2, by positivity, fun q ⟨p0, p1, k0⟩ => ?_⟩
  have k0 : 0 < q.2.2 := k0
  set β := q.2.1 + log q.2.2 • e with hβ
  -- the distances of the failures from `β`
  have h1 := hle (β, 1) (zero_le_one' ℝ)
  have h2 : max 1 ‖β‖ ≤ ‖((β, 1) : (Fin d → ℝ) × ℝ)‖ := by
    rw [Prod.norm_def]; simp only [norm_one]; exact le_of_eq (max_comm _ _)
  have h3 : m * (far rows (β, 1) - c₀ / 2) ≤ ∑ i, if (rows i).failed then (rows i).n * chi ((rows i).y - (rows i).x ⬝ᵥ β) else 0 := by
    rw [hεR, far, failed, Finset.sum_mul, ← Finset.sum_sub_distrib, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    split_ifs
    · have := mul_le_mul_of_nonneg_left (hchi ((rows i).y - (rows i).x ⬝ᵥ β)) (hn i).le
      simp only [one_mul]; linarith
    · simp
  have h4 : m * c₀ / 2 * max 1 ‖β‖ ≤ ∑ i, if (rows i).failed then (rows i).n * chi ((rows i).y - (rows i).x ⬝ᵥ β) else 0 := by
    refine le_trans ?_ h3
    have h5 := (mul_le_mul_of_nonneg_left h2 hc₀.le).trans h1
    have h6 : c₀ * 1 ≤ c₀ * max 1 ‖β‖ := mul_le_mul_of_nonneg_left (le_max_left _ _) hc₀.le
    have : m * (c₀ * max 1 ‖β‖ / 2) ≤ m * (far rows (β, 1) - c₀ / 2) := mul_le_mul_of_nonneg_left (by linarith) hm.le
    linarith
  have h7 : curedGamma rows q ≤ failed rows * log q.1 + failed rows * log q.2.2 -
      q.2.2 * ∑ i, if (rows i).failed then (rows i).n * chi ((rows i).y - (rows i).x ⬝ᵥ β) else 0 := by
    rw [curedGamma, failed, Finset.sum_mul, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    split_ifs
    · have h8 := gammaLog_le k0 ((rows i).y - (rows i).x ⬝ᵥ q.2.1)
      have e2 : (rows i).y - (rows i).x ⬝ᵥ q.2.1 - log q.2.2 = (rows i).y - (rows i).x ⬝ᵥ β := by
        rw [hβ, dotProduct_add, dotProduct_smul, he i, smul_eq_mul]; ring
      rw [e2] at h8
      have := mul_le_mul_of_nonneg_left h8 (hn i).le
      linarith
    · obtain ⟨g1, g2⟩ := running_pos p0 p1 k0 ((rows i).y - (rows i).x ⬝ᵥ q.2.1)
      have := mul_nonpos_of_nonneg_of_nonpos (hn i).le (log_nonpos g1.le g2)
      linarith
  have h9 := mul_le_mul_of_nonneg_left h4 k0.le
  linarith

/-- **Theorem 17 (a)** of offsets_mixtures.rst for a Gamma: let the covariates of the failures span all directions and include a 1.
If no coefficients explain every failure, there is a highest point, with a share in `(0, 1]`. -/
theorem cured_gamma_best_exists (hn : ∀ i, 0 < (rows i).n) (hf : ∃ i, (rows i).failed = true) (hs : Spans rows) (hno : ¬Fitted rows)
    {e : Fin d → ℝ} (he : HasOne rows e) : ∃ q, Highest (curedGamma rows) (shares d) q := by
  have hR := failed_pos hn hf
  obtain ⟨c, hc, hle⟩ := curedGamma_le hn hf hs hno he
  set R := failed rows
  set q₀ : ℝ × (Fin d → ℝ) × ℝ := (1, 0, 1)
  have hq₀ : q₀ ∈ shares d := ⟨one_pos, le_rfl, one_pos⟩
  set V := curedGamma rows q₀
  -- bounds, one after the other: on `k` from above, on `k` and `p` from below, on the coefficients
  obtain ⟨M, hM⟩ := line_beats_log (R := R) (c := c) hc V
  set M' := max M 1
  have hM' : 0 ≤ log M' := log_nonneg (le_max_right _ _)
  set low := exp ((V - R * log M') / R)
  have hlow : 0 < low := exp_pos _
  set far := (R * log M' - V) / (c * low)
  set S := far + (|log low| + log M') * ‖e‖
  let K : Set (ℝ × (Fin d → ℝ) × ℝ) := Icc low 1 ×ˢ (Metric.closedBall (0 : Fin d → ℝ) S ×ˢ Icc low M')
  have hKc : IsCompact K := isCompact_Icc.prod ((isCompact_closedBall _ _).prod isCompact_Icc)
  have hKs : K ⊆ shares d := fun q ⟨h1, _, h3⟩ => ⟨hlow.trans_le h1.1, h1.2, hlow.trans_le h3.1⟩
  refine exists_highest_of_bounded hKc hKs (curedGamma_continuous.mono hKs) hq₀ fun q hq hV => ?_
  obtain ⟨p0, p1, k0⟩ := id hq
  have k0 : 0 < q.2.2 := k0
  have h1 := hV.trans (hle q hq)
  set β := q.2.1 + log q.2.2 • e with hβ
  have lp : R * log q.1 ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hR.le (log_nonpos p0.le p1)
  have hck : 0 < c * q.2.2 := mul_pos hc k0
  have g1 : c * q.2.2 * 1 ≤ c * q.2.2 * max 1 ‖β‖ := mul_le_mul_of_nonneg_left (le_max_left _ _) hck.le
  have g2 : c * q.2.2 * ‖β‖ ≤ c * q.2.2 * max 1 ‖β‖ := mul_le_mul_of_nonneg_left (le_max_right _ _) hck.le
  have hkM : q.2.2 ≤ M' := (hM _ k0 (by linarith)).trans (le_max_left _ _)
  have lk : R * log q.2.2 ≤ R * log M' := mul_le_mul_of_nonneg_left (log_le_log k0 hkM) hR.le
  have lM0 : 0 ≤ R * log M' := mul_nonneg hR.le hM'
  have from_log {x : ℝ} (hx : 0 < x) (h : V - R * log M' ≤ R * log x) : low ≤ x := by
    rw [← exp_log hx]
    refine exp_le_exp.mpr ?_
    rw [div_le_iff₀ hR]; linarith
  have hkl : low ≤ q.2.2 := from_log k0 (by linarith)
  have hpl : low ≤ q.1 := from_log p0 (by linarith)
  have hβS : ‖β‖ ≤ far := by
    rw [le_div_iff₀ (mul_pos hc hlow)]
    have : c * low * ‖β‖ ≤ c * q.2.2 * ‖β‖ := by gcongr
    linarith
  have hlogk : |log q.2.2| ≤ |log low| + log M' := by
    rw [abs_le]
    have a1 := log_le_log hlow hkl
    have a2 := log_le_log k0 hkM
    have a3 := neg_abs_le (log low)
    have a4 := abs_nonneg (log low)
    constructor <;> linarith
  refine ⟨⟨hpl, p1⟩, mem_closedBall_zero_iff.mpr ?_, hkl, hkM⟩
  have e1 : q.2.1 = β - log q.2.2 • e := by rw [hβ]; abel
  rw [e1]
  refine (norm_sub_le _ _).trans ?_
  rw [norm_smul, Real.norm_eq_abs]
  exact add_le_add hβS (mul_le_mul_of_nonneg_right hlogk (norm_nonneg e))

/-- `k log k - k - log Γ(k)` has no upper limit, over whole `k`: it is half a log. -/
lemma stirling_up (B : ℝ) : ∃ k : ℝ, 0 < k ∧ B < k * log k - k - log (Gamma k) := by
  have hlim : Tendsto (fun n : ℕ => 1 / 2 * log (n : ℝ) - 2) atTop atTop :=
    tendsto_atTop_add_const_right _ _ ((tendsto_log_atTop.comp tendsto_natCast_atTop_atTop).const_mul_atTop (by norm_num))
  obtain ⟨n, hn, hB⟩ := ((eventually_gt_atTop 0).and (hlim.eventually_gt_atTop B)).exists
  have hn0 : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  refine ⟨n + 1, by linarith, hB.trans_le ?_⟩
  rw [Gamma_nat_eq_factorial]
  -- the factorial is at most its Stirling value times `e / √(2 π)`
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  have h1 : Stirling.stirlingSeq (m + 1) ≤ Stirling.stirlingSeq 1 := Stirling.stirlingSeq'_antitone (Nat.zero_le m)
  have h2 := log_le_log (Stirling.stirlingSeq'_pos m) h1
  rw [Stirling.log_stirlingSeq_formula, Stirling.stirlingSeq_one, log_div (exp_ne_zero _) (by positivity), log_exp, log_div hn0.ne' (exp_ne_zero _), log_exp,
    log_mul (by norm_num) hn0.ne'] at h2
  have h3 : log √2 = 1 / 2 * log 2 := by rw [log_sqrt (by norm_num)]; ring
  rw [h3] at h2
  set N : ℝ := ((m + 1 : ℕ) : ℝ)
  have h4 : N * log N ≤ N * log (N + 1) := mul_le_mul_of_nonneg_left (log_le_log hn0 (by linarith)) hn0.le
  have h5 : log N ≤ log (N + 1) := log_le_log hn0 (by linarith)
  linarith

/-- **Theorem 17 (b)** of offsets_mixtures.rst for a Gamma: if some coefficients explain every failure, no upper limit. -/
theorem cured_gamma_no_limit (hn : ∀ i, 0 < (rows i).n) (hf : ∃ i, (rows i).failed = true) (hfit : Fitted rows) {e : Fin d → ℝ}
    (he : HasOne rows e) (C : ℝ) : ∃ q ∈ shares d, C < curedGamma rows q := by
  obtain ⟨α, hα⟩ := hfit
  have hR := failed_pos hn hf
  set c := ∑ i, (rows i).n * log (1 / 2)
  obtain ⟨k, hk, hB⟩ := stirling_up ((C - c) / failed rows)
  rw [div_lt_iff₀ hR] at hB
  refine ⟨(1 / 2, α - log k • e, k), ⟨by norm_num, by norm_num, hk⟩, ?_⟩
  have : (k * log k - k - log (Gamma k)) * failed rows + c ≤ curedGamma rows (1 / 2, α - log k • e, k) := by
    rw [failed, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    have e1 : (rows i).x ⬝ᵥ (α - log k • e) = (rows i).x ⬝ᵥ α - log k := by
      rw [dotProduct_sub, dotProduct_smul, he i, smul_eq_mul, mul_one]
    split_ifs with h
    · simp only [gammaLog]
      rw [e1, hα i h, sub_sub_cancel, exp_log hk]; exact le_of_eq (by ring)
    · rw [mul_zero, zero_add]
      refine mul_le_mul_of_nonneg_left (log_le_log (by norm_num) ?_) (hn i).le
      have := (gammaBy_mem hk ((rows i).y - (rows i).x ⬝ᵥ (α - log k • e))).2
      simp only; linarith
  linarith

end Surpyval.OffsetsMixturesCuredGamma

#print axioms Surpyval.OffsetsMixturesCuredGamma.cured_gamma_best_exists
#print axioms Surpyval.OffsetsMixturesCuredGamma.cured_gamma_no_limit
