import SurpyvalProofs.OffsetsMixturesHeld

/-!
# A cured share: when there is a best answer

Theorem 17 of `docs/proofs/offsets_mixtures.rst` for the LogNormal, the Weibull, the LogLogistic and the Exponential. (The Gamma
is in `OffsetsMixturesCuredGamma`.) A share `p` in `(0, 1]` of the units can fail, by a life with `y = x · α + σ W`, `y` the log of
the age. The coordinates are `p`, `b = 1 / σ` and `a = b α`, so `W = b y - x · a`; for an Exponential `b = 1`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.OffsetsMixturesCured

open GeneralBest

/-- `n` units with the covariates `x`: they failed at the log age `y`, or were last seen running at it. -/
structure CuredRow (d : ℕ) where
  failed : Bool
  y : ℝ
  x : Fin d → ℝ
  n : ℝ

variable {d : ℕ} {ι : Type*} [Fintype ι]

/-- What a row adds: a failure has the density `p b φ(W)` (of `y`, and that of the age is a fixed number times it), a running unit
the chance `1 - p F(W)`. -/
noncomputable def curedRow (L : FirstPageLaw.Law) (r : CuredRow d) (p : ℝ) (a : Fin d → ℝ) (b : ℝ) : ℝ :=
  r.n * if r.failed then log p + log b + L.h (b * r.y - r.x ⬝ᵥ a) else log (1 - p * L.F (b * r.y - r.x ⬝ᵥ a))

noncomputable def curedLik (L : FirstPageLaw.Law) (rows : ι → CuredRow d) (q : ℝ × (Fin d → ℝ) × ℝ) : ℝ :=
  ∑ i, curedRow L (rows i) q.1 q.2.1 q.2.2

/-- The parameters: a share in `(0, 1]`, any `a`, and `b` above 0. -/
def shares (d : ℕ) : Set (ℝ × (Fin d → ℝ) × ℝ) := {q | 0 < q.1 ∧ q.1 ≤ 1 ∧ 0 < q.2.2}

/-- The covariates of the failures span all directions. -/
def Spans (rows : ι → CuredRow d) : Prop := ∀ a : Fin d → ℝ, (∀ i, (rows i).failed = true → (rows i).x ⬝ᵥ a = 0) → a = 0

/-- Some coefficients explain every failure without any spread. -/
def Fitted (rows : ι → CuredRow d) : Prop := ∃ α : Fin d → ℝ, ∀ i, (rows i).failed = true → (rows i).y = (rows i).x ⬝ᵥ α

variable {L : FirstPageLaw.Law} {rows : ι → CuredRow d}

/-- The weighted distances of the failures. -/
noncomputable def far (rows : ι → CuredRow d) (v : (Fin d → ℝ) × ℝ) : ℝ :=
  ∑ i, if (rows i).failed then (rows i).n * |v.2 * (rows i).y - (rows i).x ⬝ᵥ v.1| else 0

noncomputable def failed (rows : ι → CuredRow d) : ℝ := ∑ i, if (rows i).failed then (rows i).n else 0

lemma far_continuous : Continuous (far rows) := by
  refine continuous_finsetSum _ fun i _ => ?_
  by_cases h : (rows i).failed = true
  · simp only [h, ite_true]
    have : Continuous fun v : (Fin d → ℝ) × ℝ => (rows i).x ⬝ᵥ v.1 := by simp only [dotProduct]; fun_prop
    fun_prop
  · simp only [h]; exact continuous_const

lemma far_scale (c : ℝ) (hc : 0 ≤ c) (v : (Fin d → ℝ) × ℝ) : far rows (c • v) = c * far rows v := by
  rw [far, far, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  split_ifs
  · have : (c • v).2 * (rows i).y - (rows i).x ⬝ᵥ (c • v).1 = c * (v.2 * (rows i).y - (rows i).x ⬝ᵥ v.1) := by
      simp only [Prod.smul_snd, Prod.smul_fst, smul_eq_mul, dotProduct_smul]; ring
    rw [this, abs_mul, abs_of_nonneg hc]; ring
  · simp

lemma far_zero (hn : ∀ i, 0 < (rows i).n) {v : (Fin d → ℝ) × ℝ} (h : far rows v = 0) :
    ∀ i, (rows i).failed = true → v.2 * (rows i).y = (rows i).x ⬝ᵥ v.1 := by
  intro i hi
  have h1 := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => by split_ifs; exacts [mul_nonneg (hn j).le (abs_nonneg _), le_rfl])).mp h i (Finset.mem_univ i)
  simp only [hi, ite_true] at h1
  have := (mul_eq_zero.mp h1).resolve_left (hn i).ne'
  exact sub_eq_zero.mp (abs_eq_zero.mp this)

lemma far_nonneg (hn : ∀ i, 0 < (rows i).n) (v : (Fin d → ℝ) × ℝ) : 0 ≤ far rows v :=
  Finset.sum_nonneg fun j _ => by split_ifs; exacts [mul_nonneg (hn j).le (abs_nonneg _), le_rfl]

/-- On a closed cone where `far` is 0 at 0 only it is at least a multiple of the length. -/
lemma far_coercive {T : Set ((Fin d → ℝ) × ℝ)} (hT : IsClosed T) (hcone : ∀ v ∈ T, ∀ c > (0 : ℝ), c • v ∈ T)
    (hn : ∀ i, 0 < (rows i).n) (h0 : ∀ v ∈ T, far rows v = 0 → v = 0) : ∃ c > 0, ∀ v ∈ T, c * ‖v‖ ≤ far rows v := by
  have hK : IsCompact (Metric.sphere (0 : (Fin d → ℝ) × ℝ) 1 ∩ T) := (isCompact_sphere _ _).inter_right hT
  rcases (Metric.sphere (0 : (Fin d → ℝ) × ℝ) 1 ∩ T).eq_empty_or_nonempty with he | hne
  · refine ⟨1, one_pos, fun v hv => ?_⟩
    by_cases h : v = 0
    · rw [h, norm_zero, mul_zero]; exact far_nonneg hn _
    · have hv0 := norm_pos_iff.mpr h
      have : ‖v‖⁻¹ • v ∈ Metric.sphere (0 : (Fin d → ℝ) × ℝ) 1 ∩ T :=
        ⟨by rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hv0.ne'], hcone v hv _ (inv_pos.mpr hv0)⟩
      rw [he] at this; exact this.elim
  · obtain ⟨w, ⟨hw1, hw2⟩, hmin⟩ := hK.exists_isMinOn hne (far_continuous (rows := rows)).continuousOn
    have hw : w ≠ 0 := fun h => by rw [h, mem_sphere_zero_iff_norm, norm_zero] at hw1; exact zero_ne_one hw1
    have hpos : 0 < far rows w := lt_of_le_of_ne (far_nonneg hn w) fun h => hw (h0 w hw2 h.symm)
    refine ⟨far rows w, hpos, fun v hv => ?_⟩
    by_cases h : v = 0
    · rw [h, norm_zero, mul_zero]; exact far_nonneg hn _
    · have hv0 := norm_pos_iff.mpr h
      have h1 := hmin (show ‖v‖⁻¹ • v ∈ Metric.sphere (0 : (Fin d → ℝ) × ℝ) 1 ∩ T from
        ⟨by rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hv0.ne'], hcone v hv _ (inv_pos.mpr hv0)⟩)
      simp only [mem_ofPred_eq] at h1
      rw [far_scale _ (inv_nonneg.mpr hv0.le)] at h1
      have := mul_le_mul_of_nonneg_right h1 hv0.le
      have e : ‖v‖⁻¹ * far rows v * ‖v‖ = far rows v := by field_simp
      rwa [e] at this

/-- The log-likelihood is at most `R log p + R log b + c - B far`. -/
lemma curedLik_le (hn : ∀ i, 0 < (rows i).n) : ∃ B > 0, ∃ c, ∀ q ∈ shares d,
    curedLik L rows q ≤ failed rows * log q.1 + failed rows * log q.2.2 + c - B * far rows q.2 := by
  obtain ⟨A, B, hA, hB, h⟩ := L.density_tails
  refine ⟨B, hB, failed rows * log A, fun q ⟨h1, h2, h3⟩ => ?_⟩
  rw [curedLik, failed, far, Finset.sum_mul, Finset.sum_mul, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib,
    ← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  unfold curedRow
  have hni := (hn i).le
  split_ifs with hf
  · have h4 : L.h (q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1) ≤ log A - B * |q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1| := by
      have h5 := log_le_log (L.φ_pos _) (h (q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1))
      rw [FirstPageLaw.Law.φ, log_exp, log_mul hA.ne' (exp_ne_zero _), log_exp] at h5; linarith
    have := mul_le_mul_of_nonneg_left h4 hni
    nlinarith
  · have h4 : log (1 - q.1 * L.F (q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1)) ≤ 0 := by
      have g1 := L.F_pos (q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1)
      have g2 := L.F_lt_one (q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1)
      have g3 : q.1 * L.F (q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1) ≤ 1 * L.F (q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1) :=
        mul_le_mul_of_nonneg_right h2 g1.le
      exact log_nonpos (by linarith) (by linarith [mul_pos h1 g1])
    have := mul_nonpos_of_nonneg_of_nonpos hni h4
    linarith

lemma curedLik_continuous : ContinuousOn (curedLik L rows) (shares d) := by
  refine continuousOn_finsetSum _ fun i _ => ?_
  have hW : Continuous fun q : ℝ × (Fin d → ℝ) × ℝ => q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1 := by
    have : Continuous fun q : ℝ × (Fin d → ℝ) × ℝ => (rows i).x ⬝ᵥ q.2.1 := by simp only [dotProduct]; fun_prop
    fun_prop
  have failure : ContinuousOn (fun q : ℝ × (Fin d → ℝ) × ℝ => log q.1 + log q.2.2 + L.h (q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1)) (shares d) := by
    refine ((ContinuousOn.log (by fun_prop) fun q (hq : q ∈ shares d) => hq.1.ne').add
      (ContinuousOn.log (by fun_prop) fun q (hq : q ∈ shares d) => hq.2.2.ne')).add ?_
    exact (L.continuous_h.comp hW).continuousOn
  have running : ContinuousOn (fun q : ℝ × (Fin d → ℝ) × ℝ => log (1 - q.1 * L.F (q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1))) (shares d) := by
    refine ContinuousOn.log (continuousOn_const.sub (continuousOn_fst.mul (L.continuous_F.comp hW).continuousOn)) fun q ⟨h1, h2, _⟩ => ?_
    have g1 := L.F_pos (q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1)
    have g2 := L.F_lt_one (q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1)
    have g3 : q.1 * L.F (q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1) ≤ 1 * L.F (q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1) :=
      mul_le_mul_of_nonneg_right h2 g1.le
    have : 0 < 1 - q.1 * L.F (q.2.2 * (rows i).y - (rows i).x ⬝ᵥ q.2.1) := by linarith
    exact this.ne'
  unfold curedRow
  rcases Bool.eq_false_or_eq_true (rows i).failed with hf | hf
  · simp only [hf, ite_true]; exact continuousOn_const.mul failure
  · simp only [hf, Bool.false_eq_true, ite_false]; exact continuousOn_const.mul running

/-- A line beats a log. -/
lemma line_beats_log {R c : ℝ} (hc : 0 < c) (v : ℝ) : ∃ M, ∀ N, 0 < N → v ≤ R * log N - c * N → N ≤ M := by
  have h : Tendsto (fun N : ℝ => R * log N - c * N) atTop atBot := by
    have h1 : Tendsto (fun N : ℝ => (c - R * (log N / N)) * N) atTop atTop := by
      have h2 : Tendsto (fun N : ℝ => c - R * (log N / N)) atTop (𝓝 (c - R * 0)) := by
        have h3 : Tendsto (fun N : ℝ => log N / N) atTop (𝓝 0) := by simpa using Real.isLittleO_log_id_atTop.tendsto_div_nhds_zero
        exact (h3.const_mul R).const_sub c
      rw [mul_zero, sub_zero] at h2
      exact h2.pos_mul_atTop hc tendsto_id
    refine (tendsto_neg_atTop_atBot.comp h1).congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with N hN
    simp only [Function.comp]; field_simp; ring
  obtain ⟨M, hM⟩ := eventually_atTop.mp (h.eventually (eventually_lt_atBot v))
  refine ⟨M, fun N _ hv => ?_⟩
  by_contra hn
  exact absurd (hM N (not_le.mp hn).le) (not_lt.mpr hv)

/-- The two cases of the existence at once: `T` is the part of the `(a, b)` that the family has (all with `b > 0`, or `b = 1`), in a
closed cone or not; far out in it the failures' distances grow like the length. -/
lemma cured_exists (hn : ∀ i, 0 < (rows i).n) (hR : 0 < failed rows) {T : Set ((Fin d → ℝ) × ℝ)} (hT : IsClosed T) {v₀ : (Fin d → ℝ) × ℝ}
    (hv₀ : v₀ ∈ T) (hb₀ : 0 < v₀.2) {c₀ C : ℝ} (hc₀ : 0 < c₀) (hfar : ∀ v ∈ T, 0 < v.2 → c₀ * ‖v‖ - C ≤ far rows v) :
    ∃ q, Highest (curedLik L rows) (shares d ∩ {q | q.2 ∈ T}) q := by
  obtain ⟨B, hB, c, hle⟩ := curedLik_le (L := L) (rows := rows) hn
  set R := failed rows
  set q₀ : ℝ × (Fin d → ℝ) × ℝ := (1, v₀)
  have hq₀ : q₀ ∈ shares d ∩ {q | q.2 ∈ T} := ⟨⟨one_pos, le_rfl, hb₀⟩, hv₀⟩
  set V := curedLik L rows q₀
  -- a bound on the length, then on `b` and `p` from below
  obtain ⟨M, hM⟩ := line_beats_log (R := R) (c := B * c₀) (mul_pos hB hc₀) (V - c - B * C)
  set M' := max M 1
  have hM' : 0 ≤ log M' := log_nonneg (le_max_right _ _)
  set low := exp ((V - c - R * log M') / R)
  have hlow : 0 < low := exp_pos _
  let K : Set (ℝ × (Fin d → ℝ) × ℝ) := (Icc low 1 ×ˢ (Metric.closedBall (0 : (Fin d → ℝ) × ℝ) M' ∩ {v | low ≤ v.2})) ∩ {q | q.2 ∈ T}
  have hKc : IsCompact K := by
    refine IsCompact.inter_right (isCompact_Icc.prod ((isCompact_closedBall _ _).inter_right ?_)) (hT.preimage continuous_snd)
    exact isClosed_le continuous_const continuous_snd
  have hKs : K ⊆ shares d ∩ {q | q.2 ∈ T} := fun q ⟨⟨h1, h2⟩, h3⟩ => ⟨⟨hlow.trans_le h1.1, h1.2, hlow.trans_le h2.2⟩, h3⟩
  refine exists_highest_of_bounded hKc hKs (curedLik_continuous.mono fun q hq => (hKs hq).1) hq₀ fun q ⟨hq, hqT⟩ hV => ?_
  obtain ⟨p0, p1, b0⟩ := id hq
  have h1 := hle q hq
  have h2 := hfar q.2 hqT b0
  have hbN : q.2.2 ≤ ‖q.2‖ := (le_abs_self _).trans (norm_snd_le q.2)
  have hN : 0 < ‖q.2‖ := b0.trans_le hbN
  have lp : R * log q.1 ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hR.le (log_nonpos p0.le p1)
  have lb : R * log q.2.2 ≤ R * log ‖q.2‖ := mul_le_mul_of_nonneg_left (log_le_log b0 hbN) hR.le
  have h3 := mul_le_mul_of_nonneg_left h2 hB.le
  have hNM : ‖q.2‖ ≤ M' := (hM _ hN (by nlinarith)).trans (le_max_left _ _)
  have f0 : 0 ≤ B * far rows q.2 := mul_nonneg hB.le (far_nonneg hn _)
  have lM : R * log q.2.2 ≤ R * log M' := lb.trans (mul_le_mul_of_nonneg_left (log_le_log hN hNM) hR.le)
  have lM0 : 0 ≤ R * log M' := mul_nonneg hR.le hM'
  have from_log {x : ℝ} (hx : 0 < x) (h : V - c - R * log M' ≤ R * log x) : low ≤ x := by
    rw [← exp_log hx]
    refine exp_le_exp.mpr ?_
    rw [div_le_iff₀ hR]; linarith
  refine ⟨⟨⟨from_log p0 (by linarith), p1⟩, mem_closedBall_zero_iff.mpr hNM, from_log b0 (by linarith)⟩, hqT⟩

/-- **Theorem 17 (a)** of offsets_mixtures.rst for a LogNormal, a Weibull and a LogLogistic: let the covariates of the failures span
all directions. If no coefficients explain every failure, there is a highest point, with a share in `(0, 1]`. -/
theorem cured_best_exists (hn : ∀ i, 0 < (rows i).n) (hf : ∃ i, (rows i).failed = true) (hs : Spans rows) (hno : ¬Fitted rows) :
    ∃ q, Highest (curedLik L rows) (shares d) q := by
  have hR : 0 < failed rows := by
    obtain ⟨i, hi⟩ := hf
    exact Finset.sum_pos' (fun j _ => by split_ifs; exacts [(hn j).le, le_rfl]) ⟨i, Finset.mem_univ i, by simp only [hi, ite_true]; exact hn i⟩
  have hT : IsClosed {v : (Fin d → ℝ) × ℝ | 0 ≤ v.2} := isClosed_le continuous_const continuous_snd
  obtain ⟨c, hc, hle⟩ := far_coercive (rows := rows) hT (fun v hv c hc => mul_nonneg hc.le hv) hn fun v hv h0 => by
    have h1 := far_zero hn h0
    have hv : 0 ≤ v.2 := hv
    rcases hv.eq_or_lt with h2 | h2
    · have h3 : v.1 = 0 := hs v.1 fun i hi => by rw [← h1 i hi, ← h2, zero_mul]
      exact Prod.ext h3 h2.symm
    · refine absurd ⟨(1 / v.2) • v.1, fun i hi => ?_⟩ hno
      rw [dotProduct_smul, ← h1 i hi, smul_eq_mul]; field_simp
  obtain ⟨q, hq, htop⟩ := cured_exists (L := L) hn hR hT (v₀ := (0, 1)) (zero_le_one' ℝ) one_pos hc (C := 0) fun v hv _ => by
    rw [sub_zero]; exact hle v hv
  exact ⟨q, hq.1, fun q' hq' => htop q' ⟨hq', hq'.2.2.le⟩⟩

/-- **Theorem 17 (a)** for an Exponential, a Weibull with `σ = 1`: there always is a highest point. -/
theorem cured_exponential_best_exists (hn : ∀ i, 0 < (rows i).n) (hf : ∃ i, (rows i).failed = true) (hs : Spans rows) :
    ∃ q, Highest (curedLik L rows) (shares d ∩ {q | q.2.2 = 1}) q := by
  have hR : 0 < failed rows := by
    obtain ⟨i, hi⟩ := hf
    exact Finset.sum_pos' (fun j _ => by split_ifs; exacts [(hn j).le, le_rfl]) ⟨i, Finset.mem_univ i, by simp only [hi, ite_true]; exact hn i⟩
  have hT0 : IsClosed {v : (Fin d → ℝ) × ℝ | v.2 = 0} := isClosed_eq continuous_snd continuous_const
  obtain ⟨c, hc, hle⟩ := far_coercive (rows := rows) hT0 (fun v hv c _ => by simp only [mem_ofPred_eq] at hv ⊢; simp [hv]) hn fun v hv h0 => by
    have h1 := far_zero hn h0
    have hv : v.2 = 0 := hv
    exact Prod.ext (hs v.1 fun i hi => by rw [← h1 i hi, hv, zero_mul]) hv
  have hT : IsClosed {v : (Fin d → ℝ) × ℝ | v.2 = 1} := isClosed_eq continuous_snd continuous_const
  -- with `b = 1` the distances are those with `b = 0` but for a constant
  set C := ∑ i, if (rows i).failed then (rows i).n * |(rows i).y| else 0
  obtain ⟨q, hq, htop⟩ := cured_exists (L := L) hn hR hT (v₀ := (0, 1)) rfl one_pos hc (C := c + C) fun v hv _ => by
    have hv : v.2 = 1 := hv
    have h1 := hle (v.1, 0) rfl
    have h2 : ‖v‖ ≤ ‖((v.1, 0) : (Fin d → ℝ) × ℝ)‖ + 1 := by
      rw [Prod.norm_def, Prod.norm_def]
      simp only [hv, norm_one, norm_zero]
      exact max_le (by linarith [le_max_left ‖v.1‖ (0 : ℝ)]) (by linarith [le_max_right ‖v.1‖ (0 : ℝ)])
    have h3 : far rows (v.1, 0) ≤ far rows v + C := by
      rw [far, far, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun i _ => ?_
      split_ifs
      · rw [← mul_add]
        refine mul_le_mul_of_nonneg_left ?_ (hn i).le
        simp only [hv, zero_mul, one_mul, zero_sub]
        have := abs_sub ((rows i).y - (rows i).x ⬝ᵥ v.1) (rows i).y
        rwa [sub_sub_cancel_left] at this
      · simp
    nlinarith
  exact ⟨q, hq, htop⟩

/-- **Theorem 17 (b)** of offsets_mixtures.rst for a LogNormal, a Weibull and a LogLogistic: if some coefficients explain every
failure, the likelihood has no upper limit. -/
theorem cured_no_limit (hn : ∀ i, 0 < (rows i).n) (hf : ∃ i, (rows i).failed = true) (hfit : Fitted rows) (C : ℝ) :
    ∃ q ∈ shares d, C < curedLik L rows q := by
  obtain ⟨α, hα⟩ := hfit
  have hR : 0 < failed rows := by
    obtain ⟨i, hi⟩ := hf
    exact Finset.sum_pos' (fun j _ => by split_ifs; exacts [(hn j).le, le_rfl]) ⟨i, Finset.mem_univ i, by simp only [hi, ite_true]; exact hn i⟩
  set c := ∑ i, if (rows i).failed then (rows i).n * (log (1 / 2) + L.h 0) else (rows i).n * log (1 / 2)
  have hlim : Tendsto (fun b : ℝ => failed rows * log b + c) atTop atTop :=
    tendsto_atTop_add_const_right _ _ (tendsto_log_atTop.const_mul_atTop hR)
  obtain ⟨b, hb, hC⟩ := ((eventually_gt_atTop (0 : ℝ)).and (hlim.eventually_gt_atTop C)).exists
  refine ⟨(1 / 2, b • α, b), ⟨by norm_num, by norm_num, hb⟩, hC.trans_le ?_⟩
  rw [failed, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  unfold curedRow
  split_ifs with h
  · simp only
    rw [dotProduct_smul, smul_eq_mul, hα i h, sub_self]; exact le_of_eq (by ring)
  · simp only
    rw [zero_mul, zero_add]
    refine mul_le_mul_of_nonneg_left (log_le_log (by norm_num) ?_) (hn i).le
    have := L.F_lt_one (b * (rows i).y - (rows i).x ⬝ᵥ b • α)
    linarith

end Surpyval.OffsetsMixturesCured

#print axioms Surpyval.OffsetsMixturesCured.cured_best_exists
#print axioms Surpyval.OffsetsMixturesCured.cured_exponential_best_exists
#print axioms Surpyval.OffsetsMixturesCured.cured_no_limit
