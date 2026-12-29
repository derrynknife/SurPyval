import SurpyvalProofs.OffsetsMixturesGammaEnd

/-!
# Finitely many peaks: a Gamma and an InverseGaussian with an offset (Theorem 7b)

The part of **Theorem 7b** of `docs/proofs/offsets_mixtures.rst` on a Gamma and an InverseGaussian. That the peaks are zeros of one
analytic function on `(0, 1)`, with one zero at most next to 1, is the page's. For the Gamma at `s = 0` the page takes Stirling's series
at every order and the size of the Bernoulli numbers. Here the step from `k` to `k + 1` does it: `l k - l (k + 1) = 1 / k - log (1 + 1 / k)`. If
`D = H r` with `H` analytic at 0 and `r² = 1 / k`, then `δ r = H r - H (r / √(1 + r²)) - (r² - log (1 + r²))` is analytic, and `H r - l k` is the
sum of the `δ` at `k, k + 1, …`. Next to 0 `δ` is 0 or has one sign, and so has that sum.
-/

open Set Filter Topology Real

namespace Surpyval.OffsetsMixturesFinite

open DirectMomentsCurve OffsetsMixturesDigamma OffsetsMixturesInverse OffsetsMixturesInverseHand OffsetsMixturesGamma OffsetsMixturesGammaEnd

/-- An analytic function on `(0, 1)` that next to 1 has one zero at most, and next to 0 none or nothing else, has finitely many zeros. -/
lemma finite_zeros {g : ℝ → ℝ} (hg : AnalyticOnNhd ℝ g (Ioo 0 1)) {a : ℝ} (ha : a < 1)
    (h1 : ∀ s ∈ Ioo a 1, ∀ t ∈ Ioo a 1, g s = 0 → g t = 0 → s = t) (h0 : (∀ᶠ s in 𝓝[>] 0, g s ≠ 0) ∨ ∀ᶠ s in 𝓝[>] 0, g s = 0) :
    {s | s ∈ Ioo (0 : ℝ) 1 ∧ g s = 0}.Finite := by
  have ha' : max a 0 < 1 := max_lt ha one_pos
  have not_all : ¬EqOn g 0 (Ioo 0 1) := fun hc => by
    obtain ⟨p, p1, p2⟩ := exists_between ha'
    obtain ⟨q, q1, q2⟩ := exists_between p2
    have m0 := (le_max_right a 0).trans_lt p1
    have m1 := (le_max_left a 0).trans_lt p1
    exact q1.ne (h1 p ⟨m1, p2⟩ q ⟨m1.trans q1, q2⟩ (hc ⟨m0, p2⟩) (hc ⟨m0.trans q1, q2⟩))
  by_contra hinf
  obtain ⟨c, hc, acc⟩ := Set.Infinite.exists_accPt_of_subset_isCompact hinf (isCompact_Icc (a := (0 : ℝ)) (b := 1))
    fun s hs => Ioo_subset_Icc_self hs.1
  rw [accPt_iff_nhds] at acc
  rcases eq_or_ne c 1 with rfl | hc1
  · obtain ⟨p, ⟨p1, p2, p3⟩, p4⟩ := acc _ (Ioi_mem_nhds ha)
    obtain ⟨q, ⟨q1, q2, q3⟩, q4⟩ := acc _ (Ioi_mem_nhds (max_lt ha p2.2))
    have e := h1 p ⟨p1, p2.2⟩ q ⟨(le_max_left a p).trans_lt q1, q2.2⟩ p3 q3
    exact absurd ((le_max_right a p).trans_lt q1) (by rw [e]; exact lt_irrefl _)
  rcases eq_or_ne c 0 with rfl | hc0
  · rcases h0 with h0 | h0
    · rw [eventually_nhdsWithin_iff] at h0
      obtain ⟨p, ⟨p1, p2, p3⟩, -⟩ := acc _ h0
      exact p1 p2.1 p3
    · rw [eventually_nhdsWithin_iff] at h0
      obtain ⟨e, he, hs⟩ := Metric.eventually_nhds_iff.mp h0
      have hm : min e 1 / 2 ∈ Ioo (0 : ℝ) 1 := ⟨by positivity, by have := min_le_right e 1; linarith⟩
      refine not_all (hg.eqOn_zero_of_preconnected_of_eventuallyEq_zero isPreconnected_Ioo hm ?_)
      filter_upwards [Ioo_mem_nhds hm.1 (show min e 1 / 2 < e by have := min_le_left e 1; have := lt_min he one_pos; linarith)] with s hs2
      exact hs (by rw [Real.dist_eq, sub_zero, abs_of_pos hs2.1]; exact hs2.2) hs2.1
  · have hm : c ∈ Ioo (0 : ℝ) 1 := ⟨lt_of_le_of_ne hc.1 (Ne.symm hc0), lt_of_le_of_ne hc.2 hc1⟩
    refine not_all (hg.eqOn_zero_of_preconnected_of_frequently_eq_zero isPreconnected_Ioo hm ?_)
    rw [frequently_iff]
    intro U hU
    obtain ⟨V, hV, hVU⟩ := mem_nhdsWithin_iff_exists_mem_nhds_inter.mp hU
    obtain ⟨p, ⟨p1, -, p3⟩, p4⟩ := acc V hV
    exact ⟨p, hVU ⟨p1, p4⟩, p3⟩

/-! ## The functions are analytic -/

lemma gamma_analytic {k : ℝ} (hk : 0 < k) : AnalyticAt ℝ Gamma k := by
  have h : AnalyticAt ℂ Complex.Gamma (k : ℂ) := by
    refine DifferentiableOn.analyticAt (s := {z : ℂ | 0 < z.re}) (fun z hz => ?_) ((isOpen_lt continuous_const Complex.continuous_re).mem_nhds (by simpa using hk))
    refine (Complex.differentiableAt_Gamma z fun m hm => ?_).differentiableWithinAt
    have h1 : 0 < z.re := hz
    rw [hm] at h1
    simp at h1
    exact absurd h1 (not_lt.mpr m.cast_nonneg)
  refine h.re_ofReal.congr (Eventually.of_forall fun t => ?_)
  simp only [Complex.Gamma_ofReal, Complex.ofReal_re]

lemma ell_analytic {k : ℝ} (hk : 0 < k) : AnalyticAt ℝ ell k := by
  have h := gamma_analytic hk
  have h2 : AnalyticAt ℝ psi k := by
    have : psi = fun x => deriv Gamma x / Gamma x := funext fun x => logDeriv_apply Gamma x
    rw [this]; exact h.deriv.div h (Gamma_pos_of_pos hk).ne'
  exact (analyticAt_id.log hk).sub h2

variable {ι : Type*} [Fintype ι] {x n : ι → ℝ} {x₁ : ℝ}

lemma D_analytic (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ico (0 : ℝ) 1) : AnalyticAt ℝ (pD n (d x n x₁)) s := by
  have t (i : ι) : AnalyticAt ℝ (fun s => n i * log (1 + s * d x n x₁ i)) s :=
    analyticAt_const.mul ((analyticAt_const.add (analyticAt_id.mul analyticAt_const)).log (one_add_pos h hs i))
  exact ((Finset.analyticAt_fun_sum _ fun i _ => t i).div_const).neg

lemma C_analytic (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ico (0 : ℝ) 1) : AnalyticAt ℝ (pC n (d x n x₁)) s ∧ AnalyticAt ℝ (pC1 n (d x n x₁)) s := by
  have l (i : ι) : AnalyticAt ℝ (fun s => 1 + s * d x n x₁ i) s := analyticAt_const.add (analyticAt_id.mul analyticAt_const)
  have p (i : ι) := (one_add_pos h hs i).ne'
  exact ⟨(Finset.analyticAt_fun_sum _ fun i _ => analyticAt_const.mul (analyticAt_const.div (l i) (p i))).div_const,
    (Finset.analyticAt_fun_sum _ fun i _ => analyticAt_const.mul (analyticAt_const.div ((l i).pow 2) (pow_ne_zero 2 (p i))).neg).div_const⟩

lemma one_add_C (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ico (0 : ℝ) 1) : 0 < 1 + s ^ 2 * pC n (d x n x₁) s := by
  have := pC_pos h hs; positivity

lemma tauS_analytic (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ico (0 : ℝ) 1) : AnalyticAt ℝ (tauS n (d x n x₁)) s := by
  have c := (C_analytic h hs).1
  have a : AnalyticAt ℝ (fun s => s ^ 2 * pC n (d x n x₁) s) s := (analyticAt_id.pow 2).mul c
  exact a.div (analyticAt_const.add a) (one_add_C h hs).ne'

lemma tauS_pos (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ioo (0 : ℝ) 1) : 0 < tauS n (d x n x₁) s := by
  have h1 : s ∈ Ico (0 : ℝ) 1 := ⟨hs.1.le, hs.2⟩
  have := pC_pos h h1
  have := one_add_C h h1
  have := hs.1
  unfold tauS; positivity

/-- `D - l (1 / τ)` in the coordinate `s`. -/
noncomputable def gS (n d : ι → ℝ) (s : ℝ) : ℝ := pD n d s - ell (1 / tauS n d s)

lemma gS_analytic (h : Ages x n x₁) : AnalyticOnNhd ℝ (gS n (d x n x₁)) (Ioo 0 1) := fun s hs => by
  have h1 : s ∈ Ico (0 : ℝ) 1 := ⟨hs.1.le, hs.2⟩
  have p := tauS_pos h hs
  exact (D_analytic h h1).sub (AnalyticAt.comp (f := fun s => 1 / tauS n (d x n x₁) s) (ell_analytic (one_div_pos.mpr p)) (analyticAt_const.div (tauS_analytic h h1) p.ne'))

/-! ## Next to `s = 0` -/

/-- `r / √(1 + r²)`, the step from `k` to `k + 1` in `r = 1 / √k`. -/
noncomputable def step (r : ℝ) : ℝ := r * exp (-(1 / 2 * log (1 + r ^ 2)))

lemma step_analytic : AnalyticAt ℝ step 0 := by
  have : AnalyticAt ℝ (fun r : ℝ => 1 + r ^ 2) 0 := analyticAt_const.add (analyticAt_id.pow 2)
  exact analyticAt_id.mul (analyticAt_const.mul (this.log (by norm_num))).neg.rexp

/-- `1 / √k`. -/
noncomputable def root (k : ℝ) : ℝ := exp (-(1 / 2 * log k))

lemma root_sq {k : ℝ} (hk : 0 < k) : root k ^ 2 = 1 / k := by
  have e : 1 / k = exp (-log k) := by rw [exp_neg, exp_log hk, one_div]
  rw [root, ← exp_natCast_mul, e]; congr 1; push_cast; ring

lemma root_step {k : ℝ} (hk : 0 < k) : step (root k) = root (k + 1) := by
  have : 1 + 1 / k = (k + 1) / k := by field_simp
  rw [step, root_sq hk, this, log_div (by positivity) hk.ne', root, root, ← exp_add]; congr 1; ring

lemma root_far : Tendsto root atTop (𝓝 0) :=
  tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_log_atTop.const_mul_atTop (by norm_num : (0 : ℝ) < 1 / 2))

lemma ell_step {k : ℝ} (hk : 0 < k) : ell k - ell (k + 1) = 1 / k - log (1 + 1 / k) := by
  have h1 : 0 < k + 1 := by linarith
  have p1 : sP k - sP (k + 1) = rho k := sum_first (sP_facts hk).1
  have l : log (1 + 1 / k) = log (k + 1) - log k := by rw [← log_div h1.ne' hk.ne']; congr 1; field_simp
  have e : 1 / (2 * k) - 1 / (2 * (k + 1)) + (k + 1 / 2) / (k * (k + 1)) = 1 / k := by field_simp; ring
  unfold rho at p1
  rw [l, ell, ell, psi_is hk, psi_is h1]
  linarith

/-- What goes to 0 by steps of one sign has that sign; by steps of 0 it is 0. -/
lemma sign_of_steps {e : ℝ → ℝ} {k : ℝ} (h0 : Tendsto (fun n : ℕ => e (k + n)) atTop (𝓝 0)) :
    ((∀ n : ℕ, 0 < e (k + n) - e (k + n + 1)) → 0 < e k) ∧ ((∀ n : ℕ, e (k + n) - e (k + n + 1) < 0) → e k < 0) ∧
      ((∀ n : ℕ, e (k + n) - e (k + n + 1) = 0) → e k = 0) := by
  have cast (n : ℕ) : e (k + (n + 1 : ℕ)) = e (k + n + 1) := by push_cast; rw [← add_assoc]
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_⟩
  · have m : StrictAnti fun n : ℕ => e (k + n) := strictAnti_nat_of_succ_lt fun n => by rw [cast]; linarith [h n]
    have := (m.antitone.le_of_tendsto h0 1).trans_lt (m zero_lt_one)
    simpa using this
  · have m : StrictMono fun n : ℕ => e (k + n) := strictMono_nat_of_lt_succ fun n => by rw [cast]; linarith [h n]
    have := (m zero_lt_one).trans_le (m.monotone.ge_of_tendsto h0 1)
    simpa using this
  · have m (n : ℕ) : e (k + n) = e k := by
      induction n with
      | zero => simp
      | succ n ih => rw [cast, ← ih]; linarith [h n]
    simp only [m] at h0
    exact tendsto_nhds_unique tendsto_const_nhds h0

/-- With `H` analytic at 0 and 0 there, `H (1 / √k) - l k` is not 0 for all large `k`, or 0 for all large `k`. -/
lemma far_sign {H : ℝ → ℝ} (hH : AnalyticAt ℝ H 0) (H0 : H 0 = 0) :
    (∀ᶠ k in atTop, H (root k) - ell k ≠ 0) ∨ ∀ᶠ k in atTop, H (root k) - ell k = 0 := by
  set e := fun k => H (root k) - ell k with he
  set δ := fun r : ℝ => H r - H (step r) - (r ^ 2 - log (1 + r ^ 2)) with hδ
  have s0 : step 0 = 0 := by simp [step]
  have aδ : AnalyticAt ℝ δ 0 := by
    have a1 : AnalyticAt ℝ (fun r => H (step r)) 0 := AnalyticAt.comp (g := H) (f := step) (by rw [s0]; exact hH) step_analytic
    have a2 : AnalyticAt ℝ (fun r : ℝ => r ^ 2) 0 := analyticAt_id.pow 2
    exact (hH.sub a1).sub (a2.sub ((analyticAt_const.add a2).log (by norm_num)))
  have stepe {k : ℝ} (hk : 0 < k) : e k - e (k + 1) = δ (root k) := by
    simp only [he, hδ, root_step hk, root_sq hk]
    linarith [ell_step hk]
  have lim : Tendsto e atTop (𝓝 0) := by
    have := (hH.continuousAt.tendsto.comp root_far).sub ell_facts.2.1
    rw [H0, sub_zero] at this; exact this
  have limk (k : ℝ) : Tendsto (fun n : ℕ => e (k + n)) atTop (𝓝 0) := lim.comp (far_nat k)
  -- what holds for all small `r` holds along `k, k + 1, …`
  have along {P : ℝ → Prop} (hP : ∀ᶠ r in 𝓝[>] 0, P (δ r)) : ∀ᶠ k in atTop, ∀ n : ℕ, P (e (k + n) - e (k + n + 1)) := by
    have t : Tendsto root atTop (𝓝[>] 0) := tendsto_nhdsWithin_iff.mpr ⟨root_far, Eventually.of_forall fun k => exp_pos _⟩
    obtain ⟨K, hK⟩ := eventually_atTop.mp ((t.eventually hP).and (eventually_gt_atTop 0))
    filter_upwards [eventually_ge_atTop K] with k hk n
    have h2 : K ≤ k + n := by have : (0 : ℝ) ≤ n := n.cast_nonneg; linarith
    rw [stepe (hK _ h2).2]; exact (hK _ h2).1
  rcases aδ.eventually_eq_zero_or_eventually_ne_zero with h | h
  · right
    filter_upwards [along (P := fun y => y = 0) (h.filter_mono nhdsWithin_le_nhds)] with k hk
    exact (sign_of_steps (limk k)).2.2 hk
  · left
    have h' : ∀ᶠ r in 𝓝[>] (0 : ℝ), δ r ≠ 0 := h.filter_mono (nhdsWithin_mono _ fun r hr => ne_of_gt hr)
    have hc : ∀ᶠ r in 𝓝[>] (0 : ℝ), ContinuousAt δ r := (aδ.eventually_analyticAt.mono fun r hr => hr.continuousAt).filter_mono nhdsWithin_le_nhds
    obtain ⟨b, hb, hs⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp (h'.and hc)
    have hb0 : (0 : ℝ) < b := hb
    have sign : (∀ r ∈ Ioo 0 b, 0 < δ r) ∨ ∀ r ∈ Ioo 0 b, δ r < 0 := by
      by_contra hcon
      push Not at hcon
      obtain ⟨⟨p, hp, p1⟩, q, hq, q1⟩ := hcon
      have hcont : ContinuousOn δ (Ioo 0 b) := fun r hr => (hs hr).2.continuousWithinAt
      obtain ⟨r, hr, e⟩ := (isPreconnected_Ioo.image δ hcont).ordConnected.out (mem_image_of_mem δ hp) (mem_image_of_mem δ hq) ⟨p1, q1⟩
      exact (hs hr).1 e
    rcases sign with h2 | h2
    · filter_upwards [along (P := fun y => 0 < y) (mem_nhdsGT_iff_exists_Ioo_subset.mpr ⟨b, hb, h2⟩)] with k hk
      exact ((sign_of_steps (limk k)).1 hk).ne'
    · filter_upwards [along (P := fun y => y < 0) (mem_nhdsGT_iff_exists_Ioo_subset.mpr ⟨b, hb, h2⟩)] with k hk
      exact ((sign_of_steps (limk k)).2.1 hk).ne

/-- `r = √τ`, an analytic coordinate at `s = 0`. -/
noncomputable def rS (n d : ι → ℝ) (s : ℝ) : ℝ := s * exp (1 / 2 * log (pC n d s / (1 + s ^ 2 * pC n d s)))

lemma rS_is (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ioo (0 : ℝ) 1) : root (1 / tauS n (d x n x₁) s) = rS n (d x n x₁) s := by
  have h1 : s ∈ Ico (0 : ℝ) 1 := ⟨hs.1.le, hs.2⟩
  have p1 := pC_pos h h1
  have p2 := one_add_C h h1
  have e : tauS n (d x n x₁) s = s ^ 2 * (pC n (d x n x₁) s / (1 + s ^ 2 * pC n (d x n x₁) s)) := by unfold tauS; ring
  rw [root, e, log_div one_ne_zero (mul_pos (pow_pos hs.1 2) (div_pos p1 p2)).ne', log_one, log_mul (pow_pos hs.1 2).ne' (div_pos p1 p2).ne', log_pow, rS]
  have e2 (y : ℝ) : s * exp y = exp (log s + y) := by rw [exp_add, exp_log hs.1]
  rw [e2]; congr 1; push_cast; ring

lemma gS_near_zero (h : Ages x n x₁) : (∀ᶠ s in 𝓝[>] 0, gS n (d x n x₁) s ≠ 0) ∨ ∀ᶠ s in 𝓝[>] 0, gS n (d x n x₁) s = 0 := by
  have z : (0 : ℝ) ∈ Ico (0 : ℝ) 1 := ⟨le_rfl, one_pos⟩
  have p1 := pC_pos h z
  have p2 := one_add_C h z
  have aw : AnalyticAt ℝ (fun s => exp (1 / 2 * log (pC n (d x n x₁) s / (1 + s ^ 2 * pC n (d x n x₁) s)))) 0 := by
    have c := (C_analytic h z).1
    have a : AnalyticAt ℝ (fun s => 1 + s ^ 2 * pC n (d x n x₁) s) 0 := analyticAt_const.add ((analyticAt_id.pow 2).mul c)
    exact (analyticAt_const.mul ((c.div a p2.ne').log (div_pos p1 p2))).rexp
  have ar : AnalyticAt ℝ (rS n (d x n x₁)) 0 := analyticAt_id.mul aw
  have r0 : rS n (d x n x₁) 0 = 0 := by simp [rS]
  have dr : deriv (rS n (d x n x₁)) 0 ≠ 0 := by
    have hd : HasDerivAt (rS n (d x n x₁)) _ 0 := (hasDerivAt_id' (0 : ℝ)).mul aw.differentiableAt.hasDerivAt
    rw [hd.deriv, zero_mul, add_zero, one_mul]
    exact (exp_pos _).ne'
  set ρ := ar.hasStrictDerivAt.localInverse _ _ _ dr with hρ
  have aρ : AnalyticAt ℝ ρ 0 := by have := ar.analyticAt_localInverse dr; rwa [r0] at this
  have left : ∀ᶠ s in 𝓝 0, ρ (rS n (d x n x₁) s) = s := ar.hasStrictDerivAt.eventually_left_inverse dr
  have ρ0 : ρ 0 = 0 := by have := left.self_of_nhds; rwa [r0] at this
  have aH : AnalyticAt ℝ (fun r => pD n (d x n x₁) (ρ r)) 0 := AnalyticAt.comp (g := pD n (d x n x₁)) (f := ρ) (by rw [ρ0]; exact D_analytic h z) aρ
  have H0 : pD n (d x n x₁) (ρ 0) = 0 := by rw [ρ0, pD]; simp [E]
  have t : Tendsto (fun s => 1 / tauS n (d x n x₁) s) (𝓝[>] 0) atTop := by
    have t1 : Tendsto (tauS n (d x n x₁)) (𝓝[>] 0) (𝓝[>] 0) := by
      refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
      · have := (tauS_analytic h z).continuousAt.tendsto
        rw [show tauS n (d x n x₁) 0 = 0 by simp [tauS]] at this
        exact this.mono_left nhdsWithin_le_nhds
      · filter_upwards [Ioo_mem_nhdsGT one_pos] with s hs using tauS_pos h hs
    simp only [one_div]
    exact tendsto_inv_nhdsGT_zero.comp t1
  have e : ∀ᶠ s in 𝓝[>] (0 : ℝ), gS n (d x n x₁) s = pD n (d x n x₁) (ρ (root (1 / tauS n (d x n x₁) s))) - ell (1 / tauS n (d x n x₁) s) := by
    filter_upwards [Ioo_mem_nhdsGT one_pos, left.filter_mono nhdsWithin_le_nhds] with s hs hl
    rw [rS_is h hs, hl, gS]
  rcases far_sign aH H0 with hf | hf
  · left; filter_upwards [e, t.eventually hf] with s h1 h2; rw [h1]; exact h2
  · right; filter_upwards [e, t.eventually hf] with s h1 h2; rw [h1]; exact h2

/-! ## The two theorems -/

lemma offsetAt_rises (h : Ages x n x₁) {s t : ℝ} (hs : 0 < s) (hst : s < t) : offsetAt x n x₁ s < offsetAt x n x₁ t := by
  have hc := sub_pos.mpr (mean_beyond h)
  have := div_lt_div_of_pos_left hc hs hst
  unfold offsetAt; linarith

/-- An offset below the first age is that of an `s` beyond which all are nearer. -/
lemma beyond (h : Ages x n x₁) {γ₀ : ℝ} (h0 : γ₀ < x₁) : ∃ a ∈ Ioo (0 : ℝ) 1, ∀ s ∈ Ioo a 1, s ∈ Ioo (0 : ℝ) 1 ∧ offsetAt x n x₁ s ∈ Ico γ₀ x₁ := by
  obtain ⟨a, ha, e⟩ := offsetAt_onto h h0
  refine ⟨a, ha, fun s hs => ?_⟩
  have hs' : s ∈ Ioo (0 : ℝ) 1 := ⟨ha.1.trans hs.1, hs.2⟩
  exact ⟨hs', e ▸ (offsetAt_rises h ha.1 hs.1).le, offsetAt_lt h hs'⟩

/-- **Theorem 7b** of offsets_mixtures.rst for a Gamma: on exact failures not all at one age it has finitely many peaks. -/
theorem gamma_finitely_many_peaks (h : Ages x n x₁) :
    {q : ℝ × ℝ × ℝ | q.1 < x₁ ∧ 0 < q.2.1 ∧ 0 < q.2.2 ∧ IsLocalMax (fun q : ℝ × ℝ × ℝ => gaLik x n q.1 q.2.1 q.2.2) q}.Finite := by
  have same {s : ℝ} (hs : s ∈ Ioo (0 : ℝ) 1) : gG x n (offsetAt x n x₁ s) = gS n (d x n x₁) s := by
    obtain ⟨e1, e2⟩ := in_s h hs
    rw [gG, gS, e1, e2]
  obtain ⟨γ₀, h0, h1, h2⟩ := gamma_near_exists h
  obtain ⟨a, ha, far⟩ := beyond h h0
  have mono := (gamma_no_peak_near_first h h1 h2).1
  have fin := finite_zeros (gS_analytic h) ha.2 (fun s hs t ht z1 z2 => ?_) (gS_near_zero h)
  · refine (fin.image fun s => (offsetAt x n x₁ s, shape x n (offsetAt x n x₁ s), shape x n (offsetAt x n x₁ s) / wA x n (offsetAt x n x₁ s))).subset ?_
    rintro ⟨γ, k, r⟩ ⟨hγ, hk, hr, hm⟩
    obtain ⟨s, hs, rfl⟩ := offsetAt_onto h hγ
    obtain ⟨e1, e2, -⟩ := (gamma_peak h hγ hk hr).mp hm
    exact ⟨s, ⟨hs, (same hs).symm.trans (gamma_peak_zero h hγ hk hr hm)⟩, (congrArg₂ (fun a b => (offsetAt x n x₁ s, a, b)) e1 e2).symm⟩
  · obtain ⟨s1, s2⟩ := far s hs
    obtain ⟨t1, t2⟩ := far t ht
    have := mono.injOn s2 t2 (by rw [same s1, same t1, z1, z2])
    rcases lt_trichotomy s t with hlt | e | hlt
    · exact absurd this (offsetAt_rises h s1.1 hlt).ne
    · exact e
    · exact absurd this (offsetAt_rises h t1.1 hlt).ne'

/-! ## The InverseGaussian -/

/-- `1 / λ` where it is best. -/
noncomputable def invLam (x n : ι → ℝ) (γ : ℝ) : ℝ := wI x n γ - 1 / wA x n γ

lemma ig_val (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) {mu lam : ℝ} (hmu : 0 < mu) (hl : 0 < lam) :
    igLik x n γ mu lam = (∑ i, n i) * (1 / 2 * log lam - 1 / 2 * log (2 * π) - 3 / 2 * wM x n γ -
      lam / 2 * (invLam x n γ + wA x n γ * (1 / mu - 1 / wA x n γ) ^ 2)) := by
  have hw := w_pos h hγ
  have e : igLik x n γ mu lam = (∑ i, n i) * E n fun i => (1 / 2 * log lam - 1 / 2 * log (2 * π)) + (-(3 / 2) * log (x i - γ) +
      -(lam / 2) * ((x i - γ - mu) ^ 2 / (mu ^ 2 * (x i - γ)))) := by
    rw [← sum_E h.total]
    exact Finset.sum_congr rfl fun i _ => by rw [log_igf hl (hw i)]; ring
  rw [e, E_add, E_const h.total, E_add, E_mul, E_mul, mean_q h.total hw hmu (wA_pos h hγ).ne']
  unfold wM invLam wI wA; ring

/-- A peak in all three parameters is a peak of `P`, so `K = 0` there; and its `μ` and `λ` are the best at its offset. -/
lemma ig_peak (h : Ages x n x₁) {s mu lam : ℝ} (hs : s ∈ Ioo (0 : ℝ) 1) (hmu : 0 < mu) (hl : 0 < lam)
    (hm : IsLocalMax (fun q : ℝ × ℝ × ℝ => igLik x n q.1 q.2.1 q.2.2) (offsetAt x n x₁ s, mu, lam)) :
    mu = wA x n (offsetAt x n x₁ s) ∧ lam = 1 / invLam x n (offsetAt x n x₁ s) ∧ pK n (d x n x₁) s = 0 := by
  set γ := offsetAt x n x₁ s with hγdef
  have hγ : γ < x₁ := offsetAt_lt h hs
  have hN := h.total
  have hA := wA_pos h hγ
  have hq : 0 < invLam x n γ := sub_pos.mpr (wI_gap h hγ)
  -- in the mean
  have e1 : mu = wA x n γ := by
    have m1 : IsLocalMax (fun mu => (∑ i, n i) * (1 / 2 * log lam - 1 / 2 * log (2 * π) - 3 / 2 * wM x n γ -
        lam / 2 * (invLam x n γ + wA x n γ * (1 / mu - 1 / wA x n γ) ^ 2))) mu := by
      have t : Tendsto (fun m : ℝ => (γ, m, lam)) (𝓝 mu) (𝓝 (γ, mu, lam)) := (by fun_prop : Continuous fun m : ℝ => (γ, m, lam)).tendsto mu
      filter_upwards [t.eventually hm, Ioi_mem_nhds hmu] with m h2 h3
      rw [← ig_val h hγ hmu hl, ← ig_val h hγ h3 hl]; exact h2
    have i1 : HasDerivAt (fun mu : ℝ => 1 / mu - 1 / wA x n γ) (-(mu ^ 2)⁻¹) mu := by
      simpa [one_div] using (hasDerivAt_inv hmu.ne').sub_const (1 / wA x n γ)
    have := m1.hasDerivAt_eq_zero (((((i1.pow 2).const_mul (wA x n γ)).const_add (invLam x n γ)).const_mul (lam / 2)).const_sub
      (1 / 2 * log lam - 1 / 2 * log (2 * π) - 3 / 2 * wM x n γ) |>.const_mul (∑ i, n i))
    rw [mul_eq_zero, or_iff_right hN.ne', neg_eq_zero, mul_eq_zero, or_iff_right (by positivity), mul_eq_zero, or_iff_right hA.ne'] at this
    have h4 : (mu ^ 2)⁻¹ ≠ 0 := by positivity
    have h5 : 1 / mu - 1 / wA x n γ = 0 := by
      push_cast at this
      simp only [pow_one, mul_eq_zero, neg_eq_zero, h4, or_false, OfNat.ofNat_ne_zero, false_or] at this
      exact this
    have h6 : 1 / mu = 1 / wA x n γ := by linarith
    rwa [div_eq_div_iff hmu.ne' hA.ne', one_mul, one_mul, eq_comm] at h6
  -- in `λ`
  have e2 : lam = 1 / invLam x n γ := by
    have m2 : IsLocalMax (fun lam => (∑ i, n i) * (1 / 2 * log lam - 1 / 2 * log (2 * π) - 3 / 2 * wM x n γ -
        lam / 2 * (invLam x n γ + wA x n γ * (1 / mu - 1 / wA x n γ) ^ 2))) lam := by
      have t : Tendsto (fun l : ℝ => (γ, mu, l)) (𝓝 lam) (𝓝 (γ, mu, lam)) := (by fun_prop : Continuous fun l : ℝ => (γ, mu, l)).tendsto lam
      filter_upwards [t.eventually hm, Ioi_mem_nhds hl] with l h2 h3
      rw [← ig_val h hγ hmu hl, ← ig_val h hγ hmu h3]; exact h2
    have := m2.hasDerivAt_eq_zero (((((hasDerivAt_log hl.ne').const_mul (1 / 2)).sub_const (1 / 2 * log (2 * π))).sub_const (3 / 2 * wM x n γ)).sub
      (((hasDerivAt_id' lam).div_const 2).mul_const (invLam x n γ + wA x n γ * (1 / mu - 1 / wA x n γ) ^ 2)) |>.const_mul (∑ i, n i))
    rw [mul_eq_zero, or_iff_right hN.ne', e1, sub_self, zero_pow two_ne_zero, mul_zero, add_zero, sub_eq_zero] at this
    rw [eq_div_iff hq.ne']; field_simp at this; linarith
  refine ⟨e1, e2, ?_⟩
  -- the best value at each offset
  have val {t : ℝ} (ht : t ∈ Ioo (0 : ℝ) 1) : igLik x n (offsetAt x n x₁ t) (wA x n (offsetAt x n x₁ t)) (1 / invLam x n (offsetAt x n x₁ t)) =
      (∑ i, n i) * (pP n (d x n x₁) t + fixedPart x n x₁) := by
    have hγt := offsetAt_lt h ht
    obtain ⟨a1, a2, a3, a4⟩ := inverse_held_best h.pos (w_pos h hγt) (w_differ h _)
    obtain ⟨m, l, b1, b2, b3, b4⟩ := inverse_offset_profile h ht
    change igLik x n _ (E n fun i => x i - offsetAt x n x₁ t) _ = _ at a3
    rw [← b3]
    by_contra hne
    have hp : (m, l) ≠ (wA x n (offsetAt x n x₁ t), 1 / invLam x n (offsetAt x n x₁ t)) := fun hc => hne (by
      obtain ⟨g1, g2⟩ := Prod.mk.inj hc
      rw [g1, g2])
    have c1 := a4 m l b1 b2 hp
    have c2 := b4 _ _ a1 a2 (Ne.symm hp)
    rw [← a3] at c1; rw [← b3] at c2
    exact lt_asymm c1 c2
  have m3 : IsLocalMax (pP n (d x n x₁)) s := by
    have co : ContinuousAt (offsetAt x n x₁) s := continuousAt_const.sub (continuousAt_const.div continuousAt_id hs.1.ne')
    have cA := (wA_slope h γ).continuousAt
    have cL : ContinuousAt (fun γ => 1 / invLam x n γ) γ :=
      continuousAt_const.div ((wI_slope h hγ).continuousAt.sub (continuousAt_const.div cA hA.ne')) hq.ne'
    have c : ContinuousAt (fun γ => (γ, wA x n γ, 1 / invLam x n γ)) γ := continuousAt_id.prodMk (cA.prodMk cL)
    have t : Tendsto (fun t => (offsetAt x n x₁ t, wA x n (offsetAt x n x₁ t), 1 / invLam x n (offsetAt x n x₁ t))) (𝓝 s) (𝓝 (γ, mu, lam)) := by
      rw [e1, e2]; exact c.tendsto.comp co.tendsto
    filter_upwards [t.eventually hm, Ioo_mem_nhds hs.1 hs.2] with t h2 ht
    have h2 : igLik x n (offsetAt x n x₁ t) (wA x n (offsetAt x n x₁ t)) (1 / invLam x n (offsetAt x n x₁ t)) ≤ igLik x n γ mu lam := h2
    rw [e1, e2, val ht, val hs] at h2
    linarith [le_of_mul_le_mul_left h2 hN]
  exact m3.hasDerivAt_eq_zero (inverse_offset_slope h ⟨hs.1.le, hs.2⟩)

/-- Next to `s = 1`, `(1 - s) K` is near `(3 f - 1) / 2`. -/
lemma K_near_one (h : Ages x n x₁) (hf : share x n x₁ ≠ 1 / 3) : ∃ a < 1, ∀ s ∈ Ioo a 1, pK n (d x n x₁) s ≠ 0 := by
  classical
  set f := share x n x₁ with hfdef
  have hf0 : 0 < f := share_pos h
  have one : (1 : ℝ) ∈ Icc (0 : ℝ) 1 := ⟨zero_le_one, le_rfl⟩
  have c0 : ContinuousAt (restC x n x₁) 1 := (restC_slope h one).continuousAt
  have c1 : ContinuousAt (restC1 x n x₁) 1 := by
    have t (i : ι) : ContinuousAt (fun s : ℝ => n i * if x i = x₁ then 0 else -(d x n x₁ i ^ 3 / (1 + s * d x n x₁ i) ^ 2)) 1 := by
      by_cases hi : x i = x₁
      · simp only [hi, ite_true]; exact continuousAt_const
      · simp only [hi, ite_false]
        have h0 := (later_pos h hi one).ne'
        generalize d x n x₁ i = a at h0 ⊢
        have c : ContinuousAt (fun s : ℝ => (1 + s * a) ^ 2) 1 := by fun_prop
        exact continuousAt_const.mul (continuousAt_const.div c (pow_ne_zero 2 h0)).neg
    have : ContinuousAt (fun s => (∑ i, n i * if x i = x₁ then 0 else -(d x n x₁ i ^ 3 / (1 + s * d x n x₁ i) ^ 2)) / ∑ i, n i) 1 :=
      (tendsto_finsetSum _ fun i _ => t i).div_const _
    exact this
  set M := fun s : ℝ => 3 / 2 * s * (f + (1 - s) * restC x n x₁ s) - (f + (1 - s) ^ 2 * restC1 x n x₁ s) / (2 * (f + (1 - s) * restC x n x₁ s)) with hM
  have cM : ContinuousAt M 1 := by
    have a1 : ContinuousAt (fun s : ℝ => f + (1 - s) * restC x n x₁ s) 1 := continuousAt_const.add ((continuousAt_const.sub continuousAt_id).mul c0)
    exact ((continuousAt_const.mul continuousAt_id).mul a1).sub
      ((continuousAt_const.add (((continuousAt_const.sub continuousAt_id).pow 2).mul c1)).div (continuousAt_const.mul a1) (by simp; exact hf0.ne'))
  have M1 : M 1 ≠ 0 := by
    have : M 1 = 3 / 2 * f - 1 / 2 := by
      simp only [hM, sub_self, zero_mul, add_zero, zero_pow two_ne_zero, mul_one]
      have : f / (2 * f) = 1 / 2 := by field_simp
      rw [this]
    rw [this]; intro hc; exact hf (by linarith)
  obtain ⟨a, ha, hs⟩ := mem_nhdsLT_iff_exists_Ioo_subset.mp ((cM.eventually_ne M1).filter_mono (nhdsWithin_le_nhds (s := Iio 1)))
  refine ⟨max a 0, max_lt ha one_pos, fun s hs2 hK => hs ⟨(le_max_left a 0).trans_lt hs2.1, hs2.2⟩ ?_⟩
  have s0 : 0 < s := (le_max_right a 0).trans_lt hs2.1
  have v : 0 < 1 - s := by linarith [hs2.2]
  have r := restC_nonneg h (s := s) ⟨s0.le, hs2.2.le⟩
  have p : 0 < f + (1 - s) * restC x n x₁ s := by positivity
  have e : M s = (1 - s) * pK n (d x n x₁) s := by
    rw [pK, C_split h, C1_split h, ← hfdef]
    have : f / (1 - s) + restC x n x₁ s = (f + (1 - s) * restC x n x₁ s) / (1 - s) := by field_simp
    rw [this]; simp only [hM]; field_simp
  rw [e, hK, mul_zero]

/-- **Theorem 7b** of offsets_mixtures.rst for an InverseGaussian: on exact failures not all at one age, with other than a third of them at the
first, it has finitely many peaks. -/
theorem inverse_finitely_many_peaks (h : Ages x n x₁) (hf : share x n x₁ ≠ 1 / 3) :
    {q : ℝ × ℝ × ℝ | q.1 < x₁ ∧ 0 < q.2.1 ∧ 0 < q.2.2 ∧ IsLocalMax (fun q : ℝ × ℝ × ℝ => igLik x n q.1 q.2.1 q.2.2) q}.Finite := by
  have an {s : ℝ} (hs : s ∈ Ico (0 : ℝ) 1) : AnalyticAt ℝ (pK n (d x n x₁)) s := by
    obtain ⟨c, c'⟩ := C_analytic h hs
    exact ((analyticAt_const.mul analyticAt_id).mul c).sub (c'.div (analyticAt_const.mul c) (mul_pos two_pos (pC_pos h hs)).ne')
  obtain ⟨a, ha, near⟩ := K_near_one h hf
  have fin := finite_zeros (fun s hs => an ⟨hs.1.le, hs.2⟩) ha (fun s hs t _ z1 _ => absurd z1 (near s hs)) (by
    rcases (an (s := 0) ⟨le_rfl, one_pos⟩).eventually_eq_zero_or_eventually_ne_zero with h | h
    · exact Or.inr (h.filter_mono nhdsWithin_le_nhds)
    · exact Or.inl (h.filter_mono (nhdsWithin_mono _ fun r hr => ne_of_gt hr)))
  refine (fin.image fun s => (offsetAt x n x₁ s, wA x n (offsetAt x n x₁ s), 1 / invLam x n (offsetAt x n x₁ s))).subset ?_
  rintro ⟨γ, mu, lam⟩ ⟨hγ, hmu, hl, hm⟩
  obtain ⟨s, hs, rfl⟩ := offsetAt_onto h hγ
  obtain ⟨e1, e2, e3⟩ := ig_peak h hs hmu hl hm
  exact ⟨s, ⟨hs, e3⟩, (congrArg₂ (fun a b => (offsetAt x n x₁ s, a, b)) e1 e2).symm⟩

/-- After Theorem 3: with exactly a third of the failures at the first age `P` has a finite limit there. -/
theorem inverse_third_limit (h : Ages x n x₁) (hf : share x n x₁ = 1 / 3) : ∃ l, Tendsto (pP n (d x n x₁)) (𝓝[<] 1) (𝓝 l) := by
  refine ⟨_, (restP_limit h).congr' ?_⟩
  filter_upwards [Ioo_mem_nhdsLT one_pos] with s hs
  rw [P_split h ⟨hs.1.le, hs.2⟩, hf]; ring

end Surpyval.OffsetsMixturesFinite

#print axioms Surpyval.OffsetsMixturesFinite.gamma_finitely_many_peaks
#print axioms Surpyval.OffsetsMixturesFinite.inverse_finitely_many_peaks
#print axioms Surpyval.OffsetsMixturesFinite.inverse_third_limit
