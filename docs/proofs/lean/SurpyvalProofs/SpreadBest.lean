import SurpyvalProofs.SpreadModel

/-!
# `Distributional`: when there is a best answer

Theorem D2 of `docs/proofs/additive_distributional.rst` (`spread_best_exists`): if for every direction `d ≠ 0` of the spread's coefficients no place goes through all failures with `w ⬝ᵥ d > 0`, and the `x` of the failures
span the whole space, there is a best answer. And what the page says of one set of the spread's coefficients: there the log-likelihood is strictly concave in the other parameters (`spread_one_peak`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.SpreadBest

open SpreadLaws SpreadModel

variable {ι : Type*} [Fintype ι] {p q : ℕ}

/-- The log-likelihood in the page's coordinates, `b0`, `c = b0 m` and `g`. -/
noncomputable def lineLik (L : SpreadLaw) (D : SpreadData ι p q) (b0 : ℝ) (c : Fin p → ℝ) (g : Fin q → ℝ) : ℝ :=
  D.R * log b0 + ∑ i, D.n i * L.add (D.known i) (exp (g ⬝ᵥ D.w i) * (b0 * D.y i - c ⬝ᵥ D.x i))

lemma lik_line (L : SpreadLaw) {D : SpreadData ι p q} (hc : Centred D) {b0 : ℝ} (hb : 0 < b0) (m : Fin p → ℝ) (g : Fin q → ℝ) : lik L D b0 m g = lineLik L D b0 (b0 • m) g := by
  rw [lik_centred L hc hb, lineLik]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [SpreadData.b, smul_dotProduct, smul_eq_mul]; congr 2; ring

omit [Fintype ι] in
/-- No place goes through all of a set of failures: then the farthest is at least some distance off, whatever the place. -/
lemma off_plane (D : SpreadData ι p q) (T : Finset ι) (h : ¬ ∃ m : Fin p → ℝ, ∀ i ∈ T, D.y i = m ⬝ᵥ D.x i) :
    ∃ δ > 0, ∀ m : Fin p → ℝ, ∃ i ∈ T, δ ≤ |D.y i - m ⬝ᵥ D.x i| := by
  classical
  let φ : (Fin p → ℝ) →ₗ[ℝ] (T → ℝ) :=
    { toFun := fun m i => m ⬝ᵥ D.x i, map_add' := fun a b => by ext i; simp [add_dotProduct], map_smul' := fun a b => by ext i; simp }
  have hcl : IsClosed (LinearMap.range φ : Set (T → ℝ)) := Submodule.isClosed_of_finiteDimensional _
  have hy : (fun i : T => D.y i) ∉ (LinearMap.range φ : Set (T → ℝ)) := by
    rintro ⟨m, hm⟩
    exact h ⟨m, fun i hi => (congrFun hm ⟨i, hi⟩).symm⟩
  have hpos := (hcl.notMem_iff_infDist_pos ⟨0, Submodule.zero_mem _⟩).1 hy
  refine ⟨_, half_pos hpos, fun m => ?_⟩
  by_contra hno
  push Not at hno
  have h1 := Metric.infDist_le_dist_of_mem (x := fun i : T => D.y i) (show φ m ∈ (LinearMap.range φ : Set (T → ℝ)) from ⟨m, rfl⟩)
  have h2 : dist (fun i : T => D.y i) (φ m) ≤ Metric.infDist (fun i : T => D.y i) (LinearMap.range φ : Set (T → ℝ)) / 2 :=
    (dist_pi_le_iff (half_pos hpos).le).2 fun i => by rw [Real.dist_eq]; exact (hno i i.2).le
  linarith

/-- What the page asks: for each direction no place goes through all failures on its upper side. -/
def OffPlanes (D : SpreadData ι p q) : Prop :=
  ∀ d : Fin q → ℝ, d ≠ 0 → ¬ ∃ m : Fin p → ℝ, ∀ i, D.known i = .failed → 0 < d ⬝ᵥ D.w i → D.y i = m ⬝ᵥ D.x i

/-- **The step of Theorem D2**: the failures' distances, each with its unit's spread, add to at least a number that grows as `e ^ (ε |g|)`, whatever the place. -/
lemma grows [NeZero q] {D : SpreadData ι p q} (hD : D.Legal) (h : OffPlanes D) :
    ∃ δ > 0, ∃ ε > 0, ∀ (g : Fin q → ℝ) (m : Fin p → ℝ), ∃ i, D.known i = .failed ∧ δ * exp (ε * ‖g‖) ≤ D.n i * exp (g ⬝ᵥ D.w i) * |D.y i - m ⬝ᵥ D.x i| := by
  classical
  -- the sets of failures through which no place goes
  let good : Finset (Finset ι) := (Finset.univ.filter fun i => D.known i = .failed).powerset.filter fun T => ¬ ∃ m : Fin p → ℝ, ∀ i ∈ T, D.y i = m ⬝ᵥ D.x i
  have hside : ∀ d : Fin q → ℝ, d ≠ 0 → (Finset.univ.filter fun i => D.known i = .failed ∧ 0 < d ⬝ᵥ D.w i) ∈ good := fun d hd =>
    Finset.mem_filter.2 ⟨Finset.mem_powerset.2 fun i hi => Finset.mem_filter.2 ⟨Finset.mem_univ i, (Finset.mem_filter.1 hi).2.1⟩, fun ⟨m, hm⟩ =>
      h d hd ⟨m, fun i hf hw => hm i (Finset.mem_filter.2 ⟨Finset.mem_univ i, hf, hw⟩)⟩⟩
  have hdir : ∃ d : Fin q → ℝ, d ≠ 0 := ⟨fun _ => 1, fun e => one_ne_zero (congrFun e 0)⟩
  obtain ⟨d0, hd0⟩ := hdir
  have hgne : good.Nonempty := ⟨_, hside d0 hd0⟩
  have hTne : ∀ T ∈ good, T.Nonempty := fun T hT => by
    by_contra hne
    rw [Finset.not_nonempty_iff_eq_empty] at hne
    exact (Finset.mem_filter.1 hT).2 ⟨0, fun i hi => by rw [hne] at hi; exact absurd hi (Finset.notMem_empty i)⟩
  -- one distance for all of them
  have hδ : ∃ δ > 0, ∀ T ∈ good, ∀ m : Fin p → ℝ, ∃ i ∈ T, δ ≤ D.n i * |D.y i - m ⬝ᵥ D.x i| := by
    have h1 : ∀ T : Finset ι, ∃ δ > 0, T ∈ good → ∀ m : Fin p → ℝ, ∃ i ∈ T, δ ≤ D.n i * |D.y i - m ⬝ᵥ D.x i| := fun T => by
      by_cases hT : T ∈ good
      · obtain ⟨δ, hδ, h2⟩ := off_plane D T (Finset.mem_filter.1 hT).2
        obtain ⟨j, -, hj⟩ := Finset.exists_min_image T D.n (hTne T hT)
        refine ⟨D.n j * δ, mul_pos (hD.n_pos j) hδ, fun _ m => ?_⟩
        obtain ⟨i, hi, h3⟩ := h2 m
        exact ⟨i, hi, mul_le_mul (hj i hi) h3 hδ.le (hD.n_pos i).le⟩
      · exact ⟨1, one_pos, fun h => absurd h hT⟩
    choose δ hδ h2 using h1
    obtain ⟨T0, hT0, hmin⟩ := Finset.exists_min_image good δ hgne
    refine ⟨δ T0, hδ T0, fun T hT m => ?_⟩
    obtain ⟨i, hi, h3⟩ := h2 T hT m
    exact ⟨i, hi, (hmin T hT).trans h3⟩
  obtain ⟨δ, hδ, hδT⟩ := hδ
  -- one slope for all directions
  let low : (Fin q → ℝ) → ℝ := fun d => good.attach.sup' (Finset.attach_nonempty_iff.2 hgne) fun T => T.1.inf' (hTne T.1 T.2) fun i => d ⬝ᵥ D.w i
  have hlowc : Continuous low := by
    refine Continuous.finset_sup'_apply _ fun T _ => ?_
    exact Continuous.finset_inf'_apply _ fun i _ => continuous_id.dotProduct continuous_const
  have hlowp : ∀ d, d ≠ 0 → 0 < low d := fun d hd => by
    refine (Finset.lt_sup'_iff _).2 ⟨⟨_, hside d hd⟩, Finset.mem_attach _ _, ?_⟩
    exact (Finset.lt_inf'_iff _).2 fun i hi => (Finset.mem_filter.1 hi).2.2
  have hsn : (Metric.sphere (0 : Fin q → ℝ) 1).Nonempty := ⟨‖d0‖⁻¹ • d0, by
    rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (norm_ne_zero_iff.2 hd0)]⟩
  obtain ⟨d1, hd1, hmin⟩ := (isCompact_sphere (0 : Fin q → ℝ) 1).exists_isMinOn hsn hlowc.continuousOn
  have hd1' : d1 ≠ 0 := fun e => by rw [e] at hd1; simp at hd1
  refine ⟨δ, hδ, low d1, hlowp d1 hd1', fun g m => ?_⟩
  -- the set for `g`
  obtain ⟨T, hT, hTw⟩ : ∃ T ∈ good, ∀ i ∈ T, low d1 * ‖g‖ ≤ g ⬝ᵥ D.w i := by
    by_cases hg : g = 0
    · obtain ⟨T, hT⟩ := hgne
      exact ⟨T, hT, fun i _ => by simp [hg]⟩
    · have hn : 0 < ‖g‖ := norm_pos_iff.2 hg
      have h1 : low d1 ≤ low (‖g‖⁻¹ • g) := hmin (by
        rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hn.ne'])
      obtain ⟨T, -, h2⟩ := (Finset.le_sup'_iff _).1 h1
      refine ⟨T.1, T.2, fun i hi => ?_⟩
      have h3 := (Finset.le_inf'_iff _ _).1 h2 i hi
      rw [smul_dotProduct, smul_eq_mul, ← div_eq_inv_mul, le_div_iff₀ hn] at h3
      exact h3
  obtain ⟨i, hi, h1⟩ := hδT T hT m
  refine ⟨i, (Finset.mem_filter.1 (Finset.mem_powerset.1 (Finset.mem_filter.1 hT).1 hi)).2, ?_⟩
  calc δ * exp (low d1 * ‖g‖) ≤ (D.n i * |D.y i - m ⬝ᵥ D.x i|) * exp (g ⬝ᵥ D.w i) := mul_le_mul h1 (exp_le_exp.2 (hTw i hi)) (exp_pos _).le (hδ.le.trans h1)
    _ = _ := by ring

/-- Formula (spread) of the page: the log-likelihood is at most `R log b0 + R A`, less `k` times what any one failure's distance makes. -/
lemma line_le (L : SpreadLaw) {D : SpreadData ι p q} (hD : D.Legal) {A k : ℝ} (hk : 0 < k) (hA : ∀ z, log (L.g z) ≤ A - k * |z|) (b0 : ℝ) (c : Fin p → ℝ) (g : Fin q → ℝ)
    {j : ι} (hj : D.known j = .failed) : lineLik L D b0 c g ≤ D.R * log b0 + D.R * A - k * (D.n j * (exp (g ⬝ᵥ D.w j) * |b0 * D.y j - c ⬝ᵥ D.x j|)) := by
  classical
  have h1 : ∀ i, D.n i * L.add (D.known i) (exp (g ⬝ᵥ D.w i) * (b0 * D.y i - c ⬝ᵥ D.x i)) ≤
      (if D.known i = .failed then D.n i * A else 0) - if i = j then k * (D.n j * (exp (g ⬝ᵥ D.w j) * |b0 * D.y j - c ⬝ᵥ D.x j|)) else 0 := by
    intro i
    have hn := (hD.n_pos i).le
    by_cases hf : D.known i = .failed
    · have h2 := mul_le_mul_of_nonneg_left (hA (exp (g ⬝ᵥ D.w i) * (b0 * D.y i - c ⬝ᵥ D.x i))) hn
      rw [abs_mul, abs_of_pos (exp_pos _)] at h2
      rw [ite_eq_left hf, hf]
      split_ifs with hij
      · subst hij; simp only [SpreadLaw.add]; linarith
      · have := mul_nonneg hn (mul_nonneg hk.le (mul_nonneg (exp_pos (g ⬝ᵥ D.w i)).le (abs_nonneg (b0 * D.y i - c ⬝ᵥ D.x i))))
        simp only [SpreadLaw.add]; linarith
    · have hij : i ≠ j := fun e => hf (e ▸ hj)
      rw [ite_eq_right hf, ite_eq_right hij, sub_zero]
      exact mul_nonpos_of_nonneg_of_nonpos hn (L.add_neg hf _).le
  have h2 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => h1 i
  rw [Finset.sum_sub_distrib, Finset.sum_ite_eq' _ j, ite_eq_left (Finset.mem_univ j), ← Finset.sum_filter, ← Finset.sum_mul] at h2
  unfold lineLik SpreadData.R at *
  linarith

lemma line_continuous (L : SpreadLaw) (D : SpreadData ι p q) : ContinuousOn (fun v : ℝ × (Fin p → ℝ) × (Fin q → ℝ) => lineLik L D v.1 v.2.1 v.2.2) {v | 0 < v.1} := by
  unfold lineLik
  refine ContinuousOn.add (continuousOn_const.mul (continuous_fst.continuousOn.log fun v hv => (ne_of_gt hv))) (Continuous.continuousOn ?_)
  refine continuous_finsetSum _ fun i _ => ((L.continuous_add (D.known i)).comp ?_).const_mul _
  exact (continuous_exp.comp (continuous_snd.snd.dotProduct continuous_const)).mul ((continuous_fst.mul continuous_const).sub (continuous_snd.fst.dotProduct continuous_const))

/-- `R log b - a b` is at most what it is at its best `b`. -/
lemma log_line_le {R a b : ℝ} (hR : 0 < R) (ha : 0 < a) (hb : 0 < b) : R * log b - a * b ≤ R * log (R / a) - R := by
  have h1 := log_le_sub_one_of_pos (show 0 < a * b / R by positivity)
  have h2 : log (a * b / R) = log b - log (R / a) := by
    rw [log_div (mul_pos ha hb).ne' hR.ne', log_mul ha.ne' hb.ne', log_div hR.ne' ha.ne']; ring
  rw [h2] at h1
  have h3 := mul_le_mul_of_nonneg_left h1 hR.le
  have h4 : R * (a * b / R) = a * b := by field_simp
  linarith

/-- **Theorem D2** of additive_distributional.rst. If for every direction `d ≠ 0` of the spread's coefficients no place goes through all failures with `w ⬝ᵥ d > 0`, and the `x` of the failures span the whole space, then there is a
best answer. (`w` measured from its mean over the failures; the spread has a covariate.) -/
theorem spread_best_exists [NeZero q] (L : SpreadLaw) {D : SpreadData ι p q} (hD : D.Legal) (hc : Centred D) (h : OffPlanes D)
    (hspan : ∀ m : Fin p → ℝ, (∀ i, D.known i = .failed → m ⬝ᵥ D.x i = 0) → m = 0) : ∃ b0 m g, IsSpreadBest L D b0 m g := by
  classical
  obtain ⟨A, k, hk, hA⟩ := L.density_tails
  obtain ⟨δ, hδ, ε, he, hgrow⟩ := grows hD h
  have hR := R_pos hD
  set M := lineLik L D 1 0 0 with hM
  -- the bound of the page, whatever the place
  have hle : ∀ b0 c g, 0 < b0 → lineLik L D b0 c g ≤ D.R * log b0 + D.R * A - k * δ * exp (ε * ‖g‖) * b0 := by
    intro b0 c g hb
    obtain ⟨i, hi, h1⟩ := hgrow g (b0⁻¹ • c)
    refine (line_le L hD hk hA b0 c g hi).trans ?_
    have h2 : |b0 * D.y i - c ⬝ᵥ D.x i| = b0 * |D.y i - (b0⁻¹ • c) ⬝ᵥ D.x i| := by
      rw [← abs_of_pos hb, ← abs_mul, abs_of_pos hb, smul_dotProduct, smul_eq_mul, mul_sub, mul_inv_cancel_left₀ hb.ne']
    rw [h2]
    have h3 := mul_le_mul_of_nonneg_left h1 (mul_nonneg hk.le hb.le)
    linarith
  -- so `g` and `b0` stay between bounds
  set G := (D.R * log (D.R / (k * δ)) - D.R + D.R * A - M) / (D.R * ε) with hG
  have hg : ∀ b0 c g, 0 < b0 → M ≤ lineLik L D b0 c g → ‖g‖ ≤ G := by
    intro b0 c g hb hMl
    have h1 := hMl.trans (hle b0 c g hb)
    have ha : 0 < k * δ * exp (ε * ‖g‖) := by positivity
    have h2 := log_line_le hR ha hb
    have h3 : log (D.R / (k * δ * exp (ε * ‖g‖))) = log (D.R / (k * δ)) - ε * ‖g‖ := by
      rw [← div_div, log_div (by positivity) (exp_ne_zero _), log_exp]
    rw [h3] at h2
    rw [hG, le_div_iff₀ (mul_pos hR he)]
    linarith
  set B := (2 / (k * δ)) * (D.R * log (D.R / (k * δ / 2)) - D.R + D.R * A - M) with hB
  have hb2 : ∀ b0 c g, 0 < b0 → M ≤ lineLik L D b0 c g → b0 ≤ B := by
    intro b0 c g hb hMl
    have h1 := hMl.trans (hle b0 c g hb)
    have h2 := log_line_le hR (show 0 < k * δ / 2 by positivity) hb
    have h3 : k * δ * b0 ≤ k * δ * exp (ε * ‖g‖) * b0 := by
      have := one_le_exp (mul_nonneg he.le (norm_nonneg g))
      have := mul_le_mul_of_nonneg_left this (mul_pos hk hδ).le
      nlinarith
    rw [hB, div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
    linarith
  set B0 := exp ((M - D.R * A) / D.R) with hB0
  have hb1 : ∀ b0 c g, 0 < b0 → M ≤ lineLik L D b0 c g → B0 ≤ b0 := by
    intro b0 c g hb hMl
    have h1 := hMl.trans (hle b0 c g hb)
    have h2 : 0 ≤ k * δ * exp (ε * ‖g‖) * b0 := by positivity
    rw [hB0, ← le_log_iff_exp_le hb, div_le_iff₀ hR]
    linarith
  -- and so does `c`
  let φ : (Fin p → ℝ) →ₗ[ℝ] ({i // D.known i = .failed} → ℝ) :=
    { toFun := fun m i => m ⬝ᵥ D.x i, map_add' := fun a b => by ext i; simp [add_dotProduct], map_smul' := fun a b => by ext i; simp }
  have hker : LinearMap.ker φ = ⊥ := by
    rw [LinearMap.ker_eq_bot']
    exact fun m hm => hspan m fun i hi => congrFun hm ⟨i, hi⟩
  obtain ⟨K, -, hK⟩ := φ.exists_antilipschitzWith hker
  have hwb : ∃ W : ℝ, 0 ≤ W ∧ ∀ (g : Fin q → ℝ) i, ‖g‖ ≤ G → -W ≤ g ⬝ᵥ D.w i := by
    refine ⟨|G| * ∑ i, ∑ a, |D.w i a|, mul_nonneg (abs_nonneg _) (Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun a _ => abs_nonneg _), fun g i hg => ?_⟩
    have h1 : |g ⬝ᵥ D.w i| ≤ ‖g‖ * ∑ a, |D.w i a| := by
      rw [Finset.mul_sum]
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun a _ => ?_)
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_right (by rw [← Real.norm_eq_abs]; exact norm_le_pi_norm g a) (abs_nonneg _)
    have h2 : ∑ a, |D.w i a| ≤ ∑ i, ∑ a, |D.w i a| := Finset.single_le_sum (f := fun i => ∑ a, |D.w i a|) (fun i _ => Finset.sum_nonneg fun a _ => abs_nonneg _) (Finset.mem_univ i)
    have h3 : ‖g‖ * ∑ a, |D.w i a| ≤ |G| * ∑ i, ∑ a, |D.w i a| := mul_le_mul (hg.trans (le_abs_self _)) h2 (Finset.sum_nonneg fun a _ => abs_nonneg _) (abs_nonneg _)
    linarith [neg_abs_le (g ⬝ᵥ D.w i)]
  obtain ⟨W, hW0, hW⟩ := hwb
  set C := ∑ i, (|D.y i| * |B| + (D.R * log B + D.R * A - M) / (k * D.n i * exp (-W))) with hC
  -- the set of points as good as one
  have hcb : ∀ b0 c g, 0 < b0 → M ≤ lineLik L D b0 c g → ‖c‖ ≤ K * |C| := by
    intro b0 c g hb hMl
    have hbB := hb2 b0 c g hb hMl
    have hB' : 0 < B := hb.trans_le hbB
    have hlog : D.R * log b0 ≤ D.R * log B := mul_le_mul_of_nonneg_left (log_le_log hb hbB) hR.le
    have hpt : ∀ i, D.known i = .failed → |c ⬝ᵥ D.x i| ≤ |D.y i| * |B| + (D.R * log B + D.R * A - M) / (k * D.n i * exp (-W)) := by
      intro i hi
      have h1 := hMl.trans (line_le L hD hk hA b0 c g hi)
      have hn := hD.n_pos i
      have h2 : k * D.n i * exp (-W) * |b0 * D.y i - c ⬝ᵥ D.x i| ≤ D.R * log B + D.R * A - M := by
        have h3 : exp (-W) ≤ exp (g ⬝ᵥ D.w i) := exp_le_exp.2 (hW g i (hg b0 c g hb hMl))
        have h4 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h3 (abs_nonneg (b0 * D.y i - c ⬝ᵥ D.x i))) (mul_pos hk hn).le
        linarith
      have h3 : |b0 * D.y i - c ⬝ᵥ D.x i| ≤ (D.R * log B + D.R * A - M) / (k * D.n i * exp (-W)) := by
        rw [le_div_iff₀ (by positivity)]; linarith
      have h4 : |c ⬝ᵥ D.x i| ≤ |b0 * D.y i| + |b0 * D.y i - c ⬝ᵥ D.x i| := by
        have := abs_sub_abs_le_abs_sub (c ⬝ᵥ D.x i) (b0 * D.y i)
        rw [abs_sub_comm (c ⬝ᵥ D.x i)] at this; linarith
      have h5 : |b0 * D.y i| ≤ |D.y i| * |B| := by
        rw [abs_mul, abs_of_pos hb, mul_comm, abs_of_pos hB']; exact mul_le_mul_of_nonneg_left hbB (abs_nonneg _)
      linarith
    have h1 := hK.le_mul_dist c 0
    rw [map_zero, dist_zero_right, dist_zero_right] at h1
    refine h1.trans (mul_le_mul_of_nonneg_left ((pi_norm_le_iff_of_nonneg (abs_nonneg _)).2 fun i => ?_) K.2)
    refine (hpt i i.2).trans (le_trans ?_ (le_abs_self C))
    refine Finset.single_le_sum (f := fun i => |D.y i| * |B| + (D.R * log B + D.R * A - M) / (k * D.n i * exp (-W))) (fun j _ => ?_) (Finset.mem_univ i.1)
    have h6 : 0 ≤ D.R * log B + D.R * A - M := by
      have h7 := hMl.trans (hle b0 c g hb)
      have h8 : 0 ≤ k * δ * exp (ε * ‖g‖) * b0 := by positivity
      linarith
    have := hD.n_pos j
    exact add_nonneg (mul_nonneg (abs_nonneg _) (abs_nonneg _)) (div_nonneg h6 (by positivity))
  let Kset : Set (ℝ × (Fin p → ℝ) × (Fin q → ℝ)) := Icc B0 B ×ˢ (Metric.closedBall 0 (K * |C|) ×ˢ Metric.closedBall 0 G)
  have hKc : IsCompact Kset := isCompact_Icc.prod ((isCompact_closedBall _ _).prod (isCompact_closedBall _ _))
  have hin : ∀ b0 c g, 0 < b0 → M ≤ lineLik L D b0 c g → (b0, c, g) ∈ Kset := fun b0 c g hb hMl =>
    ⟨⟨hb1 b0 c g hb hMl, hb2 b0 c g hb hMl⟩, mem_closedBall_zero_iff.2 (hcb b0 c g hb hMl), mem_closedBall_zero_iff.2 (hg b0 c g hb hMl)⟩
  obtain ⟨⟨b0, c, g⟩, hv, hmax⟩ := hKc.exists_isMaxOn ⟨_, hin 1 0 0 one_pos le_rfl⟩ ((line_continuous L D).mono fun v hv => (exp_pos _).trans_le hv.1.1)
  have hb : 0 < b0 := (exp_pos _).trans_le hv.1.1
  refine ⟨b0, b0⁻¹ • c, g, hb, fun b0' m' g' hb' => ?_⟩
  rw [lik_line L hc hb', lik_line L hc hb, smul_smul, mul_inv_cancel₀ hb.ne', one_smul]
  rcases le_total M (lineLik L D b0' (b0' • m') g') with h1 | h1
  · exact isMaxOn_iff.1 hmax (b0', b0' • m', g') (hin _ _ _ hb' h1)
  · exact h1.trans (isMaxOn_iff.1 hmax (1, 0, 0) (hin 1 0 0 one_pos le_rfl))

/-- What the page says of the number of peaks: with the spread's coefficients `g` given, the log-likelihood is strictly concave in the other parameters `(b0, c)`, if the `x` of the failures span the whole space. So it has one peak there at most. -/
theorem spread_one_peak (L : SpreadLaw) {D : SpreadData ι p q} (hD : D.Legal) (g : Fin q → ℝ) (hspan : ∀ m : Fin p → ℝ, (∀ i, D.known i = .failed → m ⬝ᵥ D.x i = 0) → m = 0) :
    StrictConcaveOn ℝ {v : ℝ × (Fin p → ℝ) | 0 < v.1} fun v => lineLik L D v.1 v.2 g := by
  classical
  refine ⟨fun x hx y hy a b ha hb hab => convex_Ioi (0 : ℝ) hx hy ha hb hab, fun x hx y hy hne a b ha hb hab => ?_⟩
  have hx : 0 < x.1 := hx
  have hy : 0 < y.1 := hy
  have hz : ∀ i, exp (g ⬝ᵥ D.w i) * ((a • x + b • y).1 * D.y i - (a • x + b • y).2 ⬝ᵥ D.x i) =
      a * (exp (g ⬝ᵥ D.w i) * (x.1 * D.y i - x.2 ⬝ᵥ D.x i)) + b * (exp (g ⬝ᵥ D.w i) * (y.1 * D.y i - y.2 ⬝ᵥ D.x i)) := fun i => by
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, add_dotProduct, smul_dotProduct, smul_eq_mul]; ring
  have hrow : ∀ i, a * (D.n i * L.add (D.known i) (exp (g ⬝ᵥ D.w i) * (x.1 * D.y i - x.2 ⬝ᵥ D.x i))) + b * (D.n i * L.add (D.known i) (exp (g ⬝ᵥ D.w i) * (y.1 * D.y i - y.2 ⬝ᵥ D.x i))) ≤
      D.n i * L.add (D.known i) (exp (g ⬝ᵥ D.w i) * ((a • x + b • y).1 * D.y i - (a • x + b • y).2 ⬝ᵥ D.x i)) := fun i => by
    have := (L.add_strictConcave (D.known i)).concaveOn.2 (mem_univ (exp (g ⬝ᵥ D.w i) * (x.1 * D.y i - x.2 ⬝ᵥ D.x i))) (mem_univ (exp (g ⬝ᵥ D.w i) * (y.1 * D.y i - y.2 ⬝ᵥ D.x i))) ha.le hb.le hab
    simp only [smul_eq_mul] at this
    rw [hz]; have := mul_le_mul_of_nonneg_left this (hD.n_pos i).le; linarith
  have hlog : a * log x.1 + b * log y.1 ≤ log (a • x + b • y).1 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hx) (mem_Ioi.2 hy) ha.le hb.le hab
  have hR := R_pos hD
  have hsum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hrow i
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at hsum
  simp only [lineLik, smul_eq_mul]
  by_cases h1 : x.1 = y.1
  · -- then some failure's number differs
    obtain ⟨j, hj, hjne⟩ : ∃ j, D.known j = .failed ∧ x.2 ⬝ᵥ D.x j ≠ y.2 ⬝ᵥ D.x j := by
      by_contra hno
      push Not at hno
      refine hne (Prod.ext h1 (sub_eq_zero.1 (hspan _ fun i hi => ?_)))
      rw [sub_dotProduct, hno i hi, sub_self]
    have hs : a * (D.n j * L.add (D.known j) (exp (g ⬝ᵥ D.w j) * (x.1 * D.y j - x.2 ⬝ᵥ D.x j))) + b * (D.n j * L.add (D.known j) (exp (g ⬝ᵥ D.w j) * (y.1 * D.y j - y.2 ⬝ᵥ D.x j))) <
        D.n j * L.add (D.known j) (exp (g ⬝ᵥ D.w j) * ((a • x + b • y).1 * D.y j - (a • x + b • y).2 ⬝ᵥ D.x j)) := by
      have := (L.add_strictConcave (D.known j)).2 (mem_univ (exp (g ⬝ᵥ D.w j) * (x.1 * D.y j - x.2 ⬝ᵥ D.x j))) (mem_univ (exp (g ⬝ᵥ D.w j) * (y.1 * D.y j - y.2 ⬝ᵥ D.x j)))
        (fun e => hjne (by have := mul_left_cancel₀ (exp_ne_zero _) e; rw [h1] at this; linarith)) ha hb hab
      simp only [smul_eq_mul] at this
      rw [hz]; have := mul_lt_mul_of_pos_left this (hD.n_pos j); linarith
    have hsum' := Finset.sum_lt_sum (fun i (_ : i ∈ Finset.univ) => hrow i) ⟨j, Finset.mem_univ j, hs⟩
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at hsum'
    have := mul_le_mul_of_nonneg_left hlog hR.le
    linarith
  · have hlog' : a * log x.1 + b * log y.1 < log (a • x + b • y).1 := strictConcaveOn_log_Ioi.2 (mem_Ioi.2 hx) (mem_Ioi.2 hy) h1 ha hb hab
    have := mul_lt_mul_of_pos_left hlog' hR
    linarith

end Surpyval.SpreadBest

#print axioms Surpyval.SpreadBest.spread_best_exists
#print axioms Surpyval.SpreadBest.spread_one_peak
