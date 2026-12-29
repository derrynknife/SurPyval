import SurpyvalProofs.OffsetsMixturesNoBest

/-!
# Mixtures: a ceiling, when a best one exists, and when there is none

Theorems 12 and 14 of `docs/proofs/offsets_mixtures.rst`.

A mixture of `m` parts gives row `i` the likelihood `∑ j, w j * f i (r j)`, with the weights `w` above 0 that sum to 1
and `f i r` the likelihood of row `i` for the one-parameter member `r`. In Theorem 12 `r` runs over a compact range with
two ends that are no members of the family.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesParts

variable {ι R : Type*} [Fintype ι]

/-- The likelihood of row `i` under the mixture with the weights `w` and the parts `r`. -/
def mix (f : ι → R → ℝ) {m : ℕ} (w : Fin m → ℝ) (r : Fin m → R) (i : ι) : ℝ := ∑ j, w j * f i (r j)

/-- The log-likelihood of rows with the likelihoods `L`, `n i` units in row `i`. -/
noncomputable def rowsLik (n : ι → ℝ) (L : ι → ℝ) : ℝ := ∑ i, n i * log (L i)

/-- `D_M(r)` of the page: how much a small further part at `r` would add to a fit with the row likelihoods `M`. -/
noncomputable def gain (n : ι → ℝ) (f : ι → R → ℝ) (M : ι → ℝ) (r : R) : ℝ := ∑ i, n i * (f i r / M i) - ∑ i, n i

/-- Weights: 0 or more, and 1 in all. -/
def IsWeights {m : ℕ} (w : Fin m → ℝ) : Prop := (∀ j, 0 ≤ w j) ∧ ∑ j, w j = 1

/-- The gain is the mean, over the parts of a mixture, of `D_M`. -/
lemma mean_gain (n : ι → ℝ) (f : ι → R → ℝ) (M : ι → ℝ) {m : ℕ} {w : Fin m → ℝ} (hw : IsWeights w) (r : Fin m → R) :
    ∑ i, n i * (mix f w r i / M i - 1) = ∑ j, w j * gain n f M (r j) := by
  have h1 : ∑ j, w j * gain n f M (r j) = ∑ j, w j * ∑ i, n i * (f i (r j) / M i) - ∑ i, n i := by
    simp only [gain, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hw.2, one_mul]
  rw [h1]
  simp only [mul_sub, Finset.sum_sub_distrib, mul_one, mix, Finset.mul_sum, Finset.sum_div]
  congr 1
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
  ring

/-- **Theorem 12 (a)** of offsets_mixtures.rst. If no further part gains more than `s` over a fit with the row
likelihoods `M`, then no mixture, of any number of parts, is more than `s` above it in log-likelihood. (A mixture that
gives a row the likelihood 0 has no log-likelihood; it is left out by `hG`.) -/
theorem mixture_ceiling {n : ι → ℝ} (hn : ∀ i, 0 < n i) {f : ι → R → ℝ} {M : ι → ℝ} (hM : ∀ i, 0 < M i) {s : ℝ}
    (hs : ∀ r, gain n f M r ≤ s) {m : ℕ} {w : Fin m → ℝ} (hw : IsWeights w) (r : Fin m → R)
    (hG : ∀ i, 0 < mix f w r i) : rowsLik n (mix f w r) ≤ rowsLik n M + s := by
  have h1 : rowsLik n (mix f w r) - rowsLik n M ≤ ∑ i, n i * (mix f w r i / M i - 1) := by
    unfold rowsLik
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [← mul_sub, ← log_div (hG i).ne' (hM i).ne']
    have := log_le_sub_one_of_pos (div_pos (hG i) (hM i))
    exact mul_le_mul_of_nonneg_left this (hn i).le
  have h2 : ∑ j, w j * gain n f M (r j) ≤ s := by
    calc ∑ j, w j * gain n f M (r j) ≤ ∑ j, w j * s :=
          Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hs _) (hw.1 j)
      _ = s := by rw [← Finset.sum_mul, hw.2, one_mul]
  rw [mean_gain n f M hw r] at h1
  linarith

/-! ## When a best mixture exists -/

/-- `x - 1 - log x` is at least half the square of `1 - x` below 1. -/
lemma half_sq_le {a : ℝ} (ha : 0 < a) (h1 : a ≤ 1) : (1 - a) ^ 2 / 2 ≤ a - 1 - log a := by
  let g : ℝ → ℝ := fun x => x - 1 - log x - (1 - x) ^ 2 / 2
  have hd (x : ℝ) (hx : 0 < x) : HasDerivAt g (-((1 - x) ^ 2 / x)) x := by
    have h := (((hasDerivAt_id x).sub_const 1).sub (hasDerivAt_log hx.ne')).sub
      ((((hasDerivAt_id x).const_sub 1).pow 2).div_const 2)
    refine h.congr_deriv ?_
    simp only [id]
    field_simp
    ring
  have hanti : AntitoneOn g (Ioc 0 1) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ioc 0 1)
      (fun x hx => (hd x hx.1).continuousAt.continuousWithinAt) ?_ ?_
    · intro x hx; rw [interior_Ioc] at hx; exact (hd x hx.1).differentiableAt.differentiableWithinAt
    · intro x hx
      rw [interior_Ioc] at hx
      rw [(hd x hx.1).deriv]
      have : 0 ≤ (1 - x) ^ 2 / x := div_nonneg (sq_nonneg _) hx.1.le
      linarith
  have h := hanti (show a ∈ Ioc 0 1 from ⟨ha, h1⟩) (show (1 : ℝ) ∈ Ioc 0 1 from ⟨one_pos, le_rfl⟩) h1
  simp only [g, log_one] at h
  linarith

/-- A mixture that is at least as good as `M` moves `D` at a point by no more than the page's number. -/
lemma gain_moves {n : ι → ℝ} (hn : ∀ i, 0 < n i) {f : ι → R → ℝ} (hf : ∀ i r, 0 ≤ f i r) {M G : ι → ℝ}
    (hM : ∀ i, 0 < M i) (hG : ∀ i, 0 < G i) {s ε : ℝ} (hε : ε < 1) (hε0 : 0 ≤ ε) (hεs : ∀ i, 2 * s ≤ ε ^ 2 * n i)
    (h1 : ∑ i, n i * (G i / M i - 1) ≤ s) (h2 : rowsLik n M ≤ rowsLik n G) (r : R) :
    gain n f G r ≤ gain n f M r + 1 / (1 - ε) * √(2 * s * ∑ i, n i * (f i r / M i) ^ 2) := by
  set a : ι → ℝ := fun i => G i / M i with ha
  have hapos (i : ι) : 0 < a i := div_pos (hG i) (hM i)
  have hlog : 0 ≤ ∑ i, n i * log (a i) := by
    have : ∑ i, n i * log (a i) = rowsLik n G - rowsLik n M := by
      unfold rowsLik
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [ha, log_div (hG i).ne' (hM i).ne']; ring
    linarith
  have hterm (i : ι) : 0 ≤ n i * (a i - 1 - log (a i)) :=
    mul_nonneg (hn i).le (by have := log_le_sub_one_of_pos (hapos i); linarith)
  have hsum : ∑ i, n i * (a i - 1 - log (a i)) ≤ s := by
    have : ∑ i, n i * (a i - 1 - log (a i)) = ∑ i, n i * (a i - 1) - ∑ i, n i * log (a i) := by
      rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    linarith
  -- how far each row is below `M`
  set d : ι → ℝ := fun i => max (1 - a i) 0 with hd
  have hd0 (i : ι) : 0 ≤ d i := le_max_right _ _
  have hsq (i : ι) : n i * d i ^ 2 ≤ 2 * (n i * (a i - 1 - log (a i))) := by
    rcases le_total (a i) 1 with h | h
    · have h3 := half_sq_le (hapos i) h
      have : d i = 1 - a i := max_eq_left (by linarith)
      rw [this]
      have := mul_le_mul_of_nonneg_left h3 (hn i).le
      linarith
    · have : d i = 0 := max_eq_right (by linarith)
      rw [this]; have := hterm i; simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero]; linarith
  have hsq_sum : ∑ i, n i * d i ^ 2 ≤ 2 * s := by
    calc ∑ i, n i * d i ^ 2 ≤ ∑ i, 2 * (n i * (a i - 1 - log (a i))) := Finset.sum_le_sum fun i _ => hsq i
      _ = 2 * ∑ i, n i * (a i - 1 - log (a i)) := by rw [Finset.mul_sum]
      _ ≤ 2 * s := by linarith
  have hdε (i : ι) : d i ≤ ε := by
    have h3 : n i * d i ^ 2 ≤ ε ^ 2 * n i :=
      le_trans (le_trans (Finset.single_le_sum (f := fun i => n i * d i ^ 2)
        (fun j _ => mul_nonneg (hn j).le (sq_nonneg _)) (Finset.mem_univ i)) hsq_sum) (hεs i)
    have h4 : d i ^ 2 ≤ ε ^ 2 := by
      have := hn i
      by_contra hc
      push Not at hc
      nlinarith
    exact (pow_le_pow_iff_left₀ (hd0 i) hε0 two_ne_zero).mp h4
  have hinv (i : ι) : 1 / a i - 1 ≤ d i / (1 - ε) := by
    have h1a : 1 - a i ≤ d i := le_max_left _ _
    have hae : 1 - ε ≤ a i := by linarith [hdε i]
    have h1e : 0 < 1 - ε := by linarith
    have : 1 / a i - 1 = (1 - a i) / a i := by have := (hapos i).ne'; field_simp
    rw [this]
    calc (1 - a i) / a i ≤ d i / a i := by have := hapos i; gcongr
      _ ≤ d i / (1 - ε) := div_le_div_of_nonneg_left (hd0 i) h1e hae
  set F : ι → ℝ := fun i => f i r / M i with hF
  have hF0 (i : ι) : 0 ≤ F i := div_nonneg (hf i r) (hM i).le
  have hdiff : gain n f G r - gain n f M r = ∑ i, n i * F i * (1 / a i - 1) := by
    unfold gain
    rw [sub_sub_sub_cancel_right, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have h1 := (hG i).ne'; have h2 := (hM i).ne'
    simp only [hF, ha]
    field_simp
  have h1e : 0 < 1 - ε := by linarith
  have hcs : ∑ i, n i * F i * d i ≤ √(∑ i, n i * F i ^ 2) * √(∑ i, n i * d i ^ 2) := by
    have := Real.sum_mul_le_sqrt_mul_sqrt Finset.univ (fun i => √(n i) * F i) (fun i => √(n i) * d i)
    simp only [mul_pow, sq_sqrt (hn _).le] at this
    refine le_trans (le_of_eq (Finset.sum_congr rfl fun i _ => ?_)) this
    have := mul_self_sqrt (hn i).le
    linear_combination (-(F i * d i)) * this
  have hfin : gain n f G r - gain n f M r ≤ 1 / (1 - ε) * √(2 * s * ∑ i, n i * F i ^ 2) := by
    rw [hdiff]
    calc ∑ i, n i * F i * (1 / a i - 1) ≤ ∑ i, n i * F i * (d i / (1 - ε)) :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hinv i) (mul_nonneg (hn i).le (hF0 i))
      _ = 1 / (1 - ε) * ∑ i, n i * F i * d i := by
          rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
      _ ≤ 1 / (1 - ε) * (√(∑ i, n i * F i ^ 2) * √(2 * s)) := by
          refine mul_le_mul_of_nonneg_left (le_trans hcs ?_) (by positivity)
          gcongr
      _ = 1 / (1 - ε) * √(2 * s * ∑ i, n i * F i ^ 2) := by
          rw [mul_comm (2 * s), sqrt_mul (Finset.sum_nonneg fun i _ => mul_nonneg (hn i).le (sq_nonneg _))]
  linarith

/-- At the most likely mixture of given parts, a part with a weight above 0 has `D = 0`. -/
lemma gain_zero_of_best {n : ι → ℝ} {f : ι → R → ℝ} {m : ℕ} {w : Fin m → ℝ} (hw : IsWeights w) {r : Fin m → R}
    (hG : ∀ i, 0 < mix f w r i)
    (hbest : ∀ w' : Fin m → ℝ, IsWeights w' → (∀ i, 0 < mix f w' r i) → rowsLik n (mix f w' r) ≤ rowsLik n (mix f w r))
    {k : Fin m} (hk : 0 < w k) : gain n f (mix f w r) (r k) = 0 := by
  classical
  let v : ℝ → Fin m → ℝ := fun t j => (1 - t) * w j + t * (if j = k then 1 else 0)
  have hv (t : ℝ) (i : ι) : mix f (v t) r i = (1 - t) * mix f w r i + t * f i (r k) := by
    simp only [mix, v, add_mul, Finset.sum_add_distrib, Finset.mul_sum, mul_assoc]
    congr 1
    rw [Finset.sum_eq_single k]
    · simp
    · intro j _ hj; simp [hj]
    · simp
  let φ : ℝ → ℝ := fun t => rowsLik n (mix f (v t) r)
  have h0 : φ 0 = rowsLik n (mix f w r) := by simp [φ, v]
  have hmax : IsLocalMax φ 0 := by
    have near1 : ∀ᶠ t : ℝ in 𝓝 0, ∀ i, 0 < mix f (v t) r i := by
      refine eventually_all.mpr fun i => ?_
      have hc : Continuous fun t : ℝ => (1 - t) * mix f w r i + t * f i (r k) := by fun_prop
      have := hc.tendsto 0
      simp only [sub_zero, one_mul, zero_mul, add_zero] at this
      filter_upwards [this.eventually_const_lt (hG i)] with t ht
      rw [hv]; exact ht
    have near2 : ∀ᶠ t : ℝ in 𝓝 0, 0 ≤ (1 - t) * w k + t := by
      have hc : Continuous fun t : ℝ => (1 - t) * w k + t := by fun_prop
      have := hc.tendsto 0
      simp only [sub_zero, one_mul, add_zero] at this
      filter_upwards [this.eventually_const_lt hk] with t ht using ht.le
    filter_upwards [near1, near2, gt_mem_nhds (show (0 : ℝ) < 1 by norm_num)] with t h1 h2 h3
    rw [h0]
    refine hbest (v t) ⟨fun j => ?_, ?_⟩ h1
    · simp only [v]
      split_ifs with hj
      · subst hj; simpa using h2
      · have := mul_nonneg (show 0 ≤ 1 - t by linarith) (hw.1 j); linarith
    · simp only [v, Finset.sum_add_distrib, ← Finset.mul_sum, hw.2]
      simp
  have hd : HasDerivAt φ (∑ i, n i * ((f i (r k) - mix f w r i) / mix f w r i)) 0 := by
    have : ∀ i ∈ (Finset.univ : Finset ι), HasDerivAt (fun t => n i * log (mix f (v t) r i))
        (n i * ((f i (r k) - mix f w r i) / mix f w r i)) 0 := by
      intro i _
      have h1 : HasDerivAt (fun t : ℝ => (1 - t) * mix f w r i + t * f i (r k)) (f i (r k) - mix f w r i) 0 := by
        have := (((hasDerivAt_id (0 : ℝ)).const_sub 1).mul_const (mix f w r i)).add
          ((hasDerivAt_id (0 : ℝ)).mul_const (f i (r k)))
        refine this.congr_deriv ?_
        ring
      have h2 := h1.log (by simpa using (hG i).ne')
      simp only [sub_zero, one_mul, zero_mul, add_zero] at h2
      simp only [hv]
      exact h2.const_mul (n i)
    have := HasDerivAt.fun_sum this
    exact this
  have hz := hmax.hasDerivAt_eq_zero hd
  unfold gain
  rw [← Finset.sum_sub_distrib, ← hz]
  refine Finset.sum_congr rfl fun i _ => ?_
  have := (hG i).ne'
  field_simp

/-- **Theorem 12 (b)** of offsets_mixtures.rst, for any compact range `R` of members with some points `ends` that are no
members. `M` is a mixture of at most `m` parts, no further part gains more than `s` over it, and at each end its gain is
so far below 0 as the page asks (`ε` is any number below 1 with `2 s ≤ ε² n i` for each row; the page's is the least
such). Then there is a mixture of exactly `m` members, each with a weight above 0, that is at least as likely as every
mixture of at most `m` parts, ends allowed. -/
theorem best_mixture_exists [TopologicalSpace R] [CompactSpace R] {n : ι → ℝ} (hn : ∀ i, 0 < n i) {f : ι → R → ℝ}
    (hf : ∀ i r, 0 ≤ f i r) (hfc : ∀ i, Continuous (f i)) (ends : Set R) {m : ℕ} {wM : Fin m → ℝ} (hwM : IsWeights wM)
    {rM : Fin m → R} (hM : ∀ i, 0 < mix f wM rM i) {s ε : ℝ} (hs : ∀ r, gain n f (mix f wM rM) r ≤ s) (hε0 : 0 ≤ ε)
    (hε : ε < 1) (hεs : ∀ i, 2 * s ≤ ε ^ 2 * n i)
    (hends : ∀ e ∈ ends, gain n f (mix f wM rM) e +
      1 / (1 - ε) * √(2 * s * ∑ i, n i * (f i e / mix f wM rM i) ^ 2) < 0) :
    ∃ (w : Fin m → ℝ) (r : Fin m → R), (∀ j, 0 < w j) ∧ ∑ j, w j = 1 ∧ (∀ j, r j ∉ ends) ∧ (∀ i, 0 < mix f w r i) ∧
      ∀ m' ≤ m, ∀ (w' : Fin m' → ℝ) (r' : Fin m' → R), IsWeights w' → (∀ i, 0 < mix f w' r' i) →
        rowsLik n (mix f w' r') ≤ rowsLik n (mix f w r) := by
  classical
  -- the product of the likelihoods, which is 0 where a row has none, is highest somewhere
  let S : Set ((Fin m → ℝ) × (Fin m → R)) := stdSimplex ℝ (Fin m) ×ˢ univ
  have hS : IsCompact S := (isCompact_stdSimplex ℝ (Fin m)).prod isCompact_univ
  let P : (Fin m → ℝ) × (Fin m → R) → ℝ := fun p => ∏ i, mix f p.1 p.2 i ^ n i
  have hmc (i : ι) : Continuous fun p : (Fin m → ℝ) × (Fin m → R) => mix f p.1 p.2 i := by
    unfold mix
    refine continuous_finsetSum _ fun j _ => ?_
    exact ((continuous_apply j).comp continuous_fst).mul ((hfc i).comp ((continuous_apply j).comp continuous_snd))
  have hP : Continuous P := continuous_finsetProd _ fun i _ => (hmc i).rpow_const fun _ => Or.inr (hn i).le
  have hMS : (wM, rM) ∈ S := ⟨⟨hwM.1, hwM.2⟩, mem_univ _⟩
  obtain ⟨⟨w, r⟩, hwr, hmax⟩ := hS.exists_isMaxOn ⟨_, hMS⟩ hP.continuousOn
  have hw : IsWeights w := ⟨hwr.1.1, hwr.1.2⟩
  have mix_nonneg {m' : ℕ} {w' : Fin m' → ℝ} (h : IsWeights w') (r' : Fin m' → R) (i : ι) : 0 ≤ mix f w' r' i :=
    Finset.sum_nonneg fun j _ => mul_nonneg (h.1 j) (hf _ _)
  have hPM : 0 < P (wM, rM) := Finset.prod_pos fun i _ => rpow_pos_of_pos (hM i) _
  have hPG : 0 < P (w, r) := lt_of_lt_of_le hPM (hmax hMS)
  have hG (i : ι) : 0 < mix f w r i := by
    refine lt_of_le_of_ne (mix_nonneg hw r i) fun h => ?_
    have : P (w, r) = 0 := Finset.prod_eq_zero (Finset.mem_univ i) (by
      show mix f w r i ^ n i = 0
      rw [← h, zero_rpow (hn i).ne'])
    linarith
  have hlogP {w' : Fin m → ℝ} {r' : Fin m → R} (h : ∀ i, 0 < mix f w' r' i) :
      log (P (w', r')) = rowsLik n (mix f w' r') := by
    show log (∏ i, mix f w' r' i ^ n i) = _
    rw [log_prod fun i _ => (rpow_pos_of_pos (h i) _).ne']
    exact Finset.sum_congr rfl fun i _ => log_rpow (h i) _
  have best {w' : Fin m → ℝ} (hw' : IsWeights w') (r' : Fin m → R) (h : ∀ i, 0 < mix f w' r' i) :
      rowsLik n (mix f w' r') ≤ rowsLik n (mix f w r) := by
    rw [← hlogP h, ← hlogP hG]
    exact log_le_log (Finset.prod_pos fun i _ => rpow_pos_of_pos (h i) _) (hmax ⟨⟨hw'.1, hw'.2⟩, mem_univ _⟩)
  -- a part with a weight is a member
  have h1 : ∑ i, n i * (mix f w r i / mix f wM rM i - 1) ≤ s := by
    rw [mean_gain n f _ hw r]
    calc ∑ j, w j * gain n f (mix f wM rM) (r j) ≤ ∑ j, w j * s :=
          Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hs _) (hw.1 j)
      _ = s := by rw [← Finset.sum_mul, hw.2, one_mul]
  have member {j : Fin m} (hj : 0 < w j) : r j ∉ ends := by
    intro he
    have h2 := gain_zero_of_best hw hG (fun w' hw' h => best hw' r h) hj
    have h3 := gain_moves hn hf hM hG hε hε0 hεs h1 (best hwM rM hM) (r j)
    have h4 := hends _ he
    linarith
  -- one part has a weight; it is split among those that have none
  obtain ⟨k, hk⟩ : ∃ k, 0 < w k := by
    by_contra hc
    push Not at hc
    have : ∑ j, w j ≤ 0 := Finset.sum_nonpos fun j _ => hc j
    rw [hw.2] at this
    linarith
  let Z : Finset (Fin m) := Finset.univ.filter fun j => j = k ∨ w j = 0
  have hkZ : k ∈ Z := by simp [Z]
  have hZ : 0 < (Z.card : ℝ) := by exact_mod_cast Finset.card_pos.mpr ⟨k, hkZ⟩
  let w' : Fin m → ℝ := fun j => if j ∈ Z then w k / Z.card else w j
  let r' : Fin m → R := fun j => if j ∈ Z then r k else r j
  have split (F : R → ℝ) : ∑ j, w' j * F (r' j) = ∑ j, w j * F (r j) := by
    rw [← Finset.sum_add_sum_compl Z, ← Finset.sum_add_sum_compl Z (fun j => w j * F (r j))]
    congr 1
    · have e1 : ∑ j ∈ Z, w' j * F (r' j) = ∑ _j ∈ Z, w k / Z.card * F (r k) :=
        Finset.sum_congr rfl fun j hj => by simp only [w', r', if_pos hj]
      have e2 : ∑ j ∈ Z, w j * F (r j) = w k * F (r k) := by
        refine Finset.sum_eq_single_of_mem k hkZ fun j hj hjk => ?_
        rcases (Finset.mem_filter.mp hj).2 with h | h
        · exact absurd h hjk
        · rw [h, zero_mul]
      rw [e1, e2, Finset.sum_const, nsmul_eq_mul]
      field_simp
    · refine Finset.sum_congr rfl fun j hj => ?_
      have : j ∉ Z := Finset.mem_compl.mp hj
      simp only [w', r', if_neg this]
  have hmix : mix f w' r' = mix f w r := by funext i; exact split (f i)
  have hw'1 : ∑ j, w' j = 1 := by simpa [hw.2] using split fun _ => 1
  have hw'0 (j : Fin m) : 0 < w' j := by
    simp only [w']
    split_ifs with h
    · exact div_pos hk hZ
    · refine lt_of_le_of_ne (hw.1 j) fun h0 => h ?_
      simp [Z, h0.symm]
  refine ⟨w', r', hw'0, hw'1, fun j => ?_, fun i => by rw [hmix]; exact hG i, ?_⟩
  · simp only [r']
    split_ifs with h
    · exact member hk
    · refine member (lt_of_le_of_ne (hw.1 j) fun h0 => h ?_)
      simp [Z, h0.symm]
  · intro m' hm' v q hv hvq
    rw [hmix]
    -- fewer parts are `m` parts, the others with the weight 0
    let v' : Fin m → ℝ := fun j => if h : j.1 < m' then v ⟨j.1, h⟩ else 0
    let q' : Fin m → R := fun j => if h : j.1 < m' then q ⟨j.1, h⟩ else r k
    have pad (F : R → ℝ) : ∑ j, v' j * F (q' j) = ∑ j, v j * F (q j) := by
      obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hm'
      rw [Fin.sum_univ_add]
      simp [v', q']
    have hmix' : mix f v' q' = mix f v q := by funext i; exact pad (f i)
    rw [← hmix']
    refine best ⟨fun j => ?_, by simpa [hv.2] using pad fun _ => 1⟩ q' fun i => by rw [hmix']; exact hvq i
    simp only [v']
    split_ifs
    · exact hv.1 _
    · exact le_rfl

end Surpyval.OffsetsMixturesParts

#print axioms Surpyval.OffsetsMixturesParts.mixture_ceiling
#print axioms Surpyval.OffsetsMixturesParts.best_mixture_exists
