import SurpyvalProofs.GeneralBest

/-!
# A cell of the cover

Theorem 8 of `docs/proofs/offsets_mixtures.rst`. `M e s` is a log-likelihood, `e` the distance of the parameters from a line
along which the best ones about move and `s` a coordinate of the offset. On a cell `|s - s₀| ≤ h` and for `|e| ≤ r` its second
derivatives are bounded: `-M_ee ≥ m > 0`, `|M_es| ≤ k`, `B₁ ≤ M_ss ≤ B₂`; and `|M_e(0, s₀)| ≤ f`, `(f + k h) / m < r`. Then the
best `e` is one point for each `s` and the slope and the second derivative of the best value are bounded as the page says.

The theorem is for any number of parameters. `cell_theorem` puts it for `L(t, s)`, `t = t₀ + T (s - s₀) + S e`, as on the page.
-/

open Set Filter Topology
open scoped InnerProductSpace

namespace Surpyval.OffsetsMixturesCell

set_option linter.unusedSectionVars false

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- What is supposed on the cell. `G`, `v` and `w` are `M_e`, `M_es` and `M_ss`, `A` is `M_ee`, `D` is `M_s`. -/
structure Cell (M : E → ℝ → ℝ) (G v : E → ℝ → E) (D w : E → ℝ → ℝ) (A : E → ℝ → E →L[ℝ] E) (s₀ h r m k B₁ B₂ f : ℝ) : Prop where
  h_pos : 0 < h
  m_pos : 0 < m
  k_nonneg : 0 ≤ k
  slope : ∀ e s, ‖e‖ ≤ r → |s - s₀| ≤ h → HasFDerivAt (fun z : E × ℝ => M z.1 z.2)
    ((innerSL ℝ (G e s)).comp (ContinuousLinearMap.fst ℝ E ℝ) + D e s • ContinuousLinearMap.snd ℝ E ℝ) (e, s)
  slope_e : ∀ e s, ‖e‖ ≤ r → |s - s₀| ≤ h → HasFDerivAt (fun z : E × ℝ => G z.1 z.2)
    ((A e s).comp (ContinuousLinearMap.fst ℝ E ℝ) + (ContinuousLinearMap.snd ℝ E ℝ).smulRight (v e s)) (e, s)
  slope_s : ∀ e s, ‖e‖ ≤ r → |s - s₀| ≤ h → HasFDerivAt (fun z : E × ℝ => D z.1 z.2)
    ((innerSL ℝ (v e s)).comp (ContinuousLinearMap.fst ℝ E ℝ) + w e s • ContinuousLinearMap.snd ℝ E ℝ) (e, s)
  curve : ∀ e s, ‖e‖ ≤ r → |s - s₀| ≤ h → ∀ x, ⟪x, A e s x⟫_ℝ ≤ -m * ‖x‖ ^ 2
  mixed : ∀ e s, ‖e‖ ≤ r → |s - s₀| ≤ h → ‖v e s‖ ≤ k
  low : ∀ e s, ‖e‖ ≤ r → |s - s₀| ≤ h → B₁ ≤ w e s
  high : ∀ e s, ‖e‖ ≤ r → |s - s₀| ≤ h → w e s ≤ B₂
  start : ‖G 0 s₀‖ ≤ f
  inside : (f + k * h) / m < r

variable {M : E → ℝ → ℝ} {G v : E → ℝ → E} {D w : E → ℝ → ℝ} {A : E → ℝ → E →L[ℝ] E} {s₀ h r m k B₁ B₂ f : ℝ}

namespace Cell

lemma r_pos (H : Cell M G v D w A s₀ h r m k B₁ B₂ f) : 0 < r := by
  have h1 : 0 ≤ f := (norm_nonneg _).trans H.start
  have h2 := mul_nonneg H.k_nonneg H.h_pos.le
  exact lt_of_le_of_lt (div_nonneg (by linarith) H.m_pos.le) H.inside

/-- The slope in `e` and the slope in `s`, one at a time. -/
lemma along_e (H : Cell M G v D w A s₀ h r m k B₁ B₂ f) {a b : E} {s t : ℝ} (ht : ‖a + t • b‖ ≤ r) (hs : |s - s₀| ≤ h) :
    HasDerivAt (fun t : ℝ => M (a + t • b) s) ⟪G (a + t • b) s, b⟫_ℝ t ∧
      HasDerivAt (fun t : ℝ => G (a + t • b) s) (A (a + t • b) s b) t ∧ HasDerivAt (fun t : ℝ => D (a + t • b) s) ⟪v (a + t • b) s, b⟫_ℝ t := by
  have hl : HasDerivAt (fun t : ℝ => ((a + t • b, s) : E × ℝ)) (b, 0) t := by
    have h1 : HasDerivAt (fun t : ℝ => a + t • b) b t := by simpa using ((hasDerivAt_id t).smul_const b).const_add a
    exact h1.prodMk (hasDerivAt_const t s)
  refine ⟨?_, ?_, ?_⟩
  · refine ((H.slope _ _ ht hs).comp_hasDerivAt t hl).congr_deriv ?_
    simp
  · refine ((H.slope_e _ _ ht hs).comp_hasDerivAt t hl).congr_deriv ?_
    simp
  · refine ((H.slope_s _ _ ht hs).comp_hasDerivAt t hl).congr_deriv ?_
    simp

lemma along_s (H : Cell M G v D w A s₀ h r m k B₁ B₂ f) {e : E} {s : ℝ} (he : ‖e‖ ≤ r) (hs : |s - s₀| ≤ h) :
    HasDerivAt (fun s => M e s) (D e s) s ∧ HasDerivAt (fun s => G e s) (v e s) s := by
  have hl : HasDerivAt (fun s : ℝ => ((e, s) : E × ℝ)) (0, 1) s := (hasDerivAt_const s e).prodMk (hasDerivAt_id s)
  constructor
  · refine ((H.slope _ _ he hs).comp_hasDerivAt s hl).congr_deriv ?_
    simp
  · refine ((H.slope_e _ _ he hs).comp_hasDerivAt s hl).congr_deriv ?_
    simp

lemma way_in {a b : E} (ha : ‖a‖ ≤ r) (hb : ‖b‖ ≤ r) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) : ‖a + t • (b - a)‖ ≤ r := by
  have h := (convex_closedBall (0 : E) r) (mem_closedBall_zero_iff.mpr ha) (mem_closedBall_zero_iff.mpr hb) (sub_nonneg.mpr ht.2) ht.1
    (by ring : 1 - t + t = 1)
  rw [mem_closedBall_zero_iff] at h
  rwa [show a + t • (b - a) = (1 - t) • a + t • b by rw [smul_sub, sub_smul, one_smul]; abel]

/-- `M_e` falls along every line in the ball, by `m` or more. -/
lemma falls (H : Cell M G v D w A s₀ h r m k B₁ B₂ f) {a b : E} {s : ℝ} (ha : ‖a‖ ≤ r) (hb : ‖b‖ ≤ r) (hs : |s - s₀| ≤ h) :
    ⟪b - a, G b s - G a s⟫_ℝ ≤ -m * ‖b - a‖ ^ 2 := by
  have hd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => ⟪b - a, G (a + t • (b - a)) s⟫_ℝ) ⟪b - a, A (a + t • (b - a)) s (b - a)⟫_ℝ t := by
    intro t ht
    have := (H.along_e (way_in ha hb ht) hs).2.1
    exact ((hasDerivAt_const t (b - a)).inner ℝ this).congr_deriv (by simp)
  obtain ⟨t, ht, e⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => ⟪b - a, G (a + t • (b - a)) s⟫_ℝ) _ (zero_lt_one' ℝ)
    (fun t ht => (hd t ht).continuousAt.continuousWithinAt) fun t ht => hd t (Ioo_subset_Icc_self ht)
  simp only [one_smul, zero_smul, add_zero, sub_zero, div_one, add_sub_cancel] at e
  rw [inner_sub_right, ← e]
  exact H.curve _ _ (way_in ha hb (Ioo_subset_Icc_self ht)) hs _

/-- `M_e` changes by at most `k` for each step of `s`. -/
lemma moves (H : Cell M G v D w A s₀ h r m k B₁ B₂ f) {e : E} (he : ‖e‖ ≤ r) {s s' : ℝ} (hs : |s - s₀| ≤ h) (hs' : |s' - s₀| ≤ h) :
    ‖G e s' - G e s‖ ≤ k * |s' - s| := by
  have hc : Convex ℝ {s | |s - s₀| ≤ h} := by
    have : {s | |s - s₀| ≤ h} = Metric.closedBall s₀ h := by ext s; simp [Real.dist_eq]
    rw [this]; exact convex_closedBall _ _
  have := hc.norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ) (f := fun s => G e s) (f' := fun s => v e s) (C := k)
    (fun x hx => (H.along_s he hx).2.hasDerivWithinAt) (fun x hx => H.mixed e x he hx) hs hs'
  rwa [Real.norm_eq_abs] at this

lemma at_zero (H : Cell M G v D w A s₀ h r m k B₁ B₂ f) {s : ℝ} (hs : |s - s₀| ≤ h) : ‖G 0 s‖ ≤ f + k * h := by
  have h0 : ‖(0 : E)‖ ≤ r := by rw [norm_zero]; exact H.r_pos.le
  have h1 := H.moves h0 (s := s₀) (s' := s) (by simp [H.h_pos.le]) hs
  have h2 := mul_le_mul_of_nonneg_left hs H.k_nonneg
  have h3 : G 0 s = G 0 s₀ + (G 0 s - G 0 s₀) := by abel
  rw [h3]; exact (norm_add_le _ _).trans (by linarith [H.start])

/-- A place in the ball where `M_e` is 0 is near `e = 0`. -/
lemma near_zero (H : Cell M G v D w A s₀ h r m k B₁ B₂ f) {e : E} (he : ‖e‖ ≤ r) {s c : ℝ} (hs : |s - s₀| ≤ h) (h0 : G e s = 0)
    (hc : ‖G 0 s‖ ≤ c) : ‖e‖ ≤ c / m := by
  have hz : ‖(0 : E)‖ ≤ r := by rw [norm_zero]; exact H.r_pos.le
  have h1 := H.falls hz he hs
  rw [sub_zero, h0, zero_sub, inner_neg_right] at h1
  have h2 := (real_inner_le_norm e (G 0 s)).trans (mul_le_mul_of_nonneg_left hc (norm_nonneg e))
  rw [le_div_iff₀ H.m_pos]
  rcases (norm_nonneg e).eq_or_lt with h3 | h3
  · rw [← h3, zero_mul]; exact (norm_nonneg _).trans hc
  · refine le_of_mul_le_mul_left ?_ h3
    nlinarith

/-- The best `e` in the ball: `M_e` is 0 at one place there, inside. -/
theorem cell_one_flat (H : Cell M G v D w A s₀ h r m k B₁ B₂ f) {s : ℝ} (hs : |s - s₀| ≤ h) :
    ∃ e, ‖e‖ ≤ (f + k * h) / m ∧ G e s = 0 ∧ (∀ e', ‖e'‖ ≤ r → M e' s ≤ M e s) ∧ ∀ e', ‖e'‖ ≤ r → G e' s = 0 → e' = e := by
  have hz : ‖(0 : E)‖ ≤ r := by rw [norm_zero]; exact H.r_pos.le
  have hcont : ContinuousOn (fun e => M e s) (Metric.closedBall 0 r) := fun e he => by
    have he := mem_closedBall_zero_iff.mp he
    have h1 : ContinuousAt (fun z : E × ℝ => M z.1 z.2) (e, s) := (H.slope e s he hs).continuousAt
    have h2 : ContinuousAt (fun e : E => ((e, s) : E × ℝ)) e := by fun_prop
    exact (ContinuousAt.comp (g := fun z : E × ℝ => M z.1 z.2) (f := fun e : E => ((e, s) : E × ℝ)) h1 h2).continuousWithinAt
  obtain ⟨e, he, htop⟩ := (isCompact_closedBall (0 : E) r).exists_isMaxOn ⟨0, Metric.mem_closedBall_self H.r_pos.le⟩ hcont
  have he := mem_closedBall_zero_iff.mp he
  -- on the way to any `b` in the ball `M` does not rise at first
  have side (b : E) (hb : ‖b‖ ≤ r) : ⟪G e s, b - e⟫_ℝ ≤ 0 := by
    have hd := (H.along_e (a := e) (b := b - e) (t := 0) (by simpa using he) hs).1
    rw [zero_smul, add_zero] at hd
    by_contra hn
    push Not at hn
    have h1 := (hasDerivAt_iff_tendsto_slope.mp hd).eventually (lt_mem_nhds hn)
    obtain ⟨t, ht, ht0, ht1⟩ := ((h1.filter_mono (nhdsGT_le_nhdsNE 0)).and (Ioo_mem_nhdsGT (zero_lt_one' ℝ))).exists
    have h2 := htop (mem_closedBall_zero_iff.mpr (way_in he hb ⟨ht0.le, ht1.le⟩))
    simp only [mem_ofPred_eq] at h2
    rw [slope_def_field, sub_zero, lt_div_iff₀ ht0, zero_smul, add_zero] at ht
    linarith
  -- so `e` is inside
  have hlt : ‖e‖ < r := by
    refine lt_of_le_of_ne he fun hr => ?_
    have h1 := side 0 hz
    rw [zero_sub, inner_neg_right, neg_nonpos, real_inner_comm] at h1
    have h2 := H.falls hz he hs
    rw [sub_zero, inner_sub_right] at h2
    have h3 := (real_inner_le_norm e (G 0 s)).trans (mul_le_mul_of_nonneg_left (H.at_zero hs) (norm_nonneg e))
    have h4 := H.inside
    rw [div_lt_iff₀ H.m_pos] at h4
    rw [hr] at h2 h3
    have := H.r_pos
    nlinarith
  have h0 : G e s = 0 := by
    by_contra hne
    have hn : 0 < ‖G e s‖ := norm_pos_iff.mpr hne
    set c := (r - ‖e‖) / ‖G e s‖ with hc
    have hc0 : 0 < c := div_pos (sub_pos.mpr hlt) hn
    have h1 : ‖e + c • G e s‖ ≤ r := by
      refine (norm_add_le _ _).trans ?_
      rw [norm_smul, Real.norm_of_nonneg hc0.le, hc, div_mul_cancel₀ _ hn.ne']; linarith
    have h2 := side _ h1
    rw [add_sub_cancel_left, inner_smul_right, real_inner_self_eq_norm_sq] at h2
    have := mul_pos hc0 (pow_pos hn 2)
    linarith
  refine ⟨e, H.near_zero he hs h0 (H.at_zero hs), h0, fun e' he' => htop (mem_closedBall_zero_iff.mpr he'), fun e' he' h0' => ?_⟩
  have h1 := H.falls he he' hs
  rw [h0, h0', sub_zero, inner_zero_right] at h1
  have h2 : ‖e' - e‖ ^ 2 ≤ 0 := by have := H.m_pos; nlinarith [sq_nonneg ‖e' - e‖]
  exact sub_eq_zero.mp (norm_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp (le_antisymm h2 (sq_nonneg _))))

/-- `M_s` changes by at most `k` for each step of `e`. -/
lemma moves_s (H : Cell M G v D w A s₀ h r m k B₁ B₂ f) {e : E} (he : ‖e‖ ≤ r) {s : ℝ} (hs : |s - s₀| ≤ h) : |D e s - D 0 s| ≤ k * ‖e‖ := by
  have hz : ‖(0 : E)‖ ≤ r := by rw [norm_zero]; exact H.r_pos.le
  have hw (t : ℝ) (ht : t ∈ Icc (0 : ℝ) 1) : ‖(0 : E) + t • e‖ ≤ r := by simpa using way_in hz he ht
  have := (convex_Icc (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ) (f := fun t : ℝ => D (0 + t • e) s)
    (f' := fun t => ⟪v (0 + t • e) s, e⟫_ℝ) (C := k * ‖e‖) (fun t ht => (H.along_e (hw t ht) hs).2.2.hasDerivWithinAt)
    (fun t ht => (norm_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right (H.mixed _ _ (hw t ht) hs) (norm_nonneg e)))
    (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one)
  simpa using this

/-- In the ball `M` is below the parabola that touches it at a place `a` and curves down by `m`. -/
lemma parabola (H : Cell M G v D w A s₀ h r m k B₁ B₂ f) {a b : E} (ha : ‖a‖ ≤ r) (hb : ‖b‖ ≤ r) {s : ℝ} (hs : |s - s₀| ≤ h) :
    M b s ≤ M a s + ⟪G a s, b - a⟫_ℝ - m * ‖b - a‖ ^ 2 / 2 := by
  set d := b - a with hd'
  have hw (t : ℝ) (ht : t ∈ Icc (0 : ℝ) 1) : ‖a + t • d‖ ≤ r := way_in ha hb ht
  let g : ℝ → ℝ := fun t => M (a + t • d) s - t * ⟪G a s, d⟫_ℝ + m * ‖d‖ ^ 2 * t ^ 2 / 2
  have hd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt g (⟪G (a + t • d) s, d⟫_ℝ - ⟪G a s, d⟫_ℝ + m * ‖d‖ ^ 2 * t) t := fun t ht => by
    refine (((H.along_e (hw t ht) hs).1.sub ((hasDerivAt_id t).mul_const _)).add
      (((hasDerivAt_pow 2 t).const_mul (m * ‖d‖ ^ 2)).div_const 2)).congr_deriv ?_
    push_cast; ring
  have hanti : AntitoneOn g (Icc 0 1) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc 0 1) (fun t ht => (hd t ht).continuousAt.continuousWithinAt)
      (fun t ht => (hd t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
    have ht := interior_subset ht
    rw [(hd t ht).deriv]
    rcases ht.1.eq_or_lt with h0 | h0
    · rw [← h0]; simp
    · have h1 := H.falls ha (hw t ht) hs
      rw [add_sub_cancel_left, inner_sub_right, inner_smul_left, inner_smul_left, norm_smul, Real.norm_of_nonneg ht.1] at h1
      simp only [conj_trivial] at h1
      rw [real_inner_comm, real_inner_comm d (G a s)]
      refine le_of_mul_le_mul_left (a := t) ?_ h0
      rw [mul_zero]; nlinarith
  have h1 := hanti (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
  have e : a + d = b := by rw [hd']; abel
  simp only [g, one_smul, zero_smul, add_zero, one_mul, zero_mul, sub_zero, one_pow, mul_one, e] at h1
  have h4 : m * ‖d‖ ^ 2 * 0 ^ 2 / 2 = 0 := by ring
  rw [h4, add_zero] at h1
  linarith

/-- The best value is at most `c² / (2 m)` above that at `e = 0`, for `|M_e(0, s)| ≤ c`. -/
theorem above_middle (H : Cell M G v D w A s₀ h r m k B₁ B₂ f) {e : E} (he : ‖e‖ ≤ r) {s c : ℝ} (hs : |s - s₀| ≤ h) (hc : ‖G 0 s‖ ≤ c) :
    M e s ≤ M 0 s + c ^ 2 / (2 * m) := by
  have hz : ‖(0 : E)‖ ≤ r := by rw [norm_zero]; exact H.r_pos.le
  have h1 := H.parabola hz he hs
  rw [sub_zero] at h1
  have h2 := (real_inner_le_norm (G 0 s) e).trans (mul_le_mul_of_nonneg_right hc (norm_nonneg e))
  have hm := H.m_pos
  have h3 : c * ‖e‖ - m * ‖e‖ ^ 2 / 2 ≤ c ^ 2 / (2 * m) := by
    rw [le_div_iff₀ (by positivity)]
    nlinarith [sq_nonneg (c - m * ‖e‖)]
  linarith

/-- The best `e` moves with a slope: `u` with `M_ee u = -M_es`. -/
theorem best_slope (H : Cell M G v D w A s₀ h r m k B₁ B₂ f) {b : ℝ → E} (hb : ∀ s, |s - s₀| ≤ h → ‖b s‖ ≤ r ∧ G (b s) s = 0) {s : ℝ}
    (hs : |s - s₀| ≤ h) : ∃ u, A (b s) s u = -v (b s) s ∧ HasDerivWithinAt b u {s | |s - s₀| ≤ h} s := by
  obtain ⟨hbr, hb0⟩ := hb s hs
  have hm := H.m_pos
  -- `M_ee` is one-to-one, so onto
  have hinj : Function.Injective (A (b s) s) := by
    refine (injective_iff_map_eq_zero _).mpr fun x hx => ?_
    have := H.curve _ _ hbr hs x
    rw [hx, inner_zero_right] at this
    have h2 : ‖x‖ ^ 2 ≤ 0 := by nlinarith [sq_nonneg ‖x‖]
    exact norm_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp (le_antisymm h2 (sq_nonneg _)))
  obtain ⟨u, hu⟩ := (LinearMap.injective_iff_surjective (f := (A (b s) s : E →ₗ[ℝ] E))).mp hinj (-v (b s) s)
  have hu : A (b s) s u = -v (b s) s := hu
  refine ⟨u, hu, ?_⟩
  -- it is Lipschitz
  have lip : ∀ s', |s' - s₀| ≤ h → ‖b s' - b s‖ ≤ k / m * |s' - s| := by
    intro s' hs'
    obtain ⟨hbr', hb0'⟩ := hb s' hs'
    have h1 := H.falls hbr hbr' hs'
    rw [hb0', zero_sub, inner_neg_right] at h1
    have h2 := H.moves hbr hs hs'
    rw [hb0, sub_zero] at h2
    have h3 := (real_inner_le_norm (b s' - b s) (G (b s) s')).trans (mul_le_mul_of_nonneg_left h2 (norm_nonneg _))
    rcases (norm_nonneg (b s' - b s)).eq_or_lt with h4 | h4
    · rw [← h4]; have := H.k_nonneg; positivity
    · rw [div_mul_eq_mul_div, le_div_iff₀ hm]
      refine le_of_mul_le_mul_left ?_ h4
      nlinarith
  have hcont : Tendsto b (𝓝[{s | |s - s₀| ≤ h}] s) (𝓝 (b s)) := by
    rw [tendsto_iff_norm_sub_tendsto_zero]
    have h1 : Tendsto (fun s' : ℝ => k / m * |s' - s|) (𝓝[{s | |s - s₀| ≤ h}] s) (𝓝 0) := by
      have : Continuous fun s' : ℝ => k / m * |s' - s| := by fun_prop
      have h2 := (this.tendsto s).mono_left (nhdsWithin_le_nhds (s := {s | |s - s₀| ≤ h}))
      simpa using h2
    exact squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) (by filter_upwards [self_mem_nhdsWithin] with s' hs' using lip s' hs') h1
  rw [hasDerivWithinAt_iff_isLittleO, Asymptotics.isLittleO_iff]
  intro c hc
  have hF := H.slope_e _ _ hbr hs
  rw [hasFDerivAt_iff_isLittleO, Asymptotics.isLittleO_iff] at hF
  -- how far off the straight line may be
  set K := k / m + 1 with hK
  have hK0 : 0 < K := by have := div_nonneg H.k_nonneg hm.le; linarith
  have h1 := (hcont.prodMk_nhds (tendsto_id.mono_left nhdsWithin_le_nhds : Tendsto (fun s' : ℝ => s') (𝓝[{s | |s - s₀| ≤ h}] s) (𝓝 s))).eventually
    (hF (show 0 < c * m / K by positivity))
  filter_upwards [h1, self_mem_nhdsWithin] with s' h2 hs'
  obtain ⟨hbr', hb0'⟩ := hb s' hs'
  simp only [id, hb0, hb0', sub_zero] at h2
  have e1 : ((A (b s) s).comp (ContinuousLinearMap.fst ℝ E ℝ) + (ContinuousLinearMap.snd ℝ E ℝ).smulRight (v (b s) s)) ((b s', s') - (b s, s)) =
      A (b s) s (b s' - b s - (s' - s) • u) := by
    change A (b s) s (b s' - b s) + (s' - s) • v (b s) s = _
    rw [map_sub (A (b s) s) (b s' - b s), map_smul, hu, smul_neg, sub_neg_eq_add]
  rw [e1, zero_sub, norm_neg] at h2
  -- its size
  have h3 : ‖((b s', s') : E × ℝ) - (b s, s)‖ ≤ K * |s' - s| := by
    rw [Prod.mk_sub_mk, Prod.norm_mk]
    refine max_le ((lip s' hs').trans ?_) ?_
    · exact mul_le_mul_of_nonneg_right (by linarith) (abs_nonneg _)
    · rw [Real.norm_eq_abs]
      have := div_nonneg H.k_nonneg hm.le
      nlinarith [abs_nonneg (s' - s)]
  set x := b s' - b s - (s' - s) • u with hx
  have h4 : m * ‖x‖ ≤ ‖A (b s) s x‖ := by
    have h5 := H.curve _ _ hbr hs x
    have h6 := (abs_le.mp (abs_real_inner_le_norm x (A (b s) s x))).1
    rcases (norm_nonneg x).eq_or_lt with h7 | h7
    · rw [← h7, mul_zero]; exact norm_nonneg _
    · refine le_of_mul_le_mul_left ?_ h7
      nlinarith
  have h5 := h4.trans (h2.trans (mul_le_mul_of_nonneg_left h3 (by positivity)))
  have e2 : c * m / K * (K * |s' - s|) = m * (c * |s' - s|) := by field_simp
  rw [e2] at h5
  rw [Real.norm_eq_abs]
  exact le_of_mul_le_mul_left h5 hm

/-- The slope of the best value is `M_s` at the best `e`, and its second derivative is between `B₁` and `B₂ + k² / m`. -/
theorem best_value_slopes (H : Cell M G v D w A s₀ h r m k B₁ B₂ f) {b : ℝ → E} (hb : ∀ s, |s - s₀| ≤ h → ‖b s‖ ≤ r ∧ G (b s) s = 0)
    {s : ℝ} (hs : |s - s₀| ≤ h) : HasDerivWithinAt (fun s => M (b s) s) (D (b s) s) {s | |s - s₀| ≤ h} s ∧
      ∃ P₂, HasDerivWithinAt (fun s => D (b s) s) P₂ {s | |s - s₀| ≤ h} s ∧ B₁ ≤ P₂ ∧ P₂ ≤ B₂ + k ^ 2 / m := by
  obtain ⟨hbr, hb0⟩ := hb s hs
  obtain ⟨u, hu, hd⟩ := H.best_slope hb hs
  have hl : HasDerivWithinAt (fun s => ((b s, s) : E × ℝ)) (u, 1) {s | |s - s₀| ≤ h} s := hd.prodMk (hasDerivWithinAt_id s _)
  have hm := H.m_pos
  refine ⟨?_, w (b s) s + ⟪v (b s) s, u⟫_ℝ, ?_, ?_, ?_⟩
  · have h0 := HasFDerivAt.comp_hasDerivWithinAt (l := fun z : E × ℝ => M z.1 z.2) (f := fun s => ((b s, s) : E × ℝ)) s (H.slope _ _ hbr hs) hl
    refine h0.congr_deriv ?_
    simp [hb0]
  · have h0 := HasFDerivAt.comp_hasDerivWithinAt (l := fun z : E × ℝ => D z.1 z.2) (f := fun s => ((b s, s) : E × ℝ)) s (H.slope_s _ _ hbr hs) hl
    refine h0.congr_deriv ?_
    simp [add_comm]
  all_goals
    have h1 := H.curve _ _ hbr hs u
    rw [hu, inner_neg_right, real_inner_comm] at h1
    have h2 := (real_inner_le_norm (v (b s) s) u).trans (mul_le_mul_of_nonneg_right (H.mixed _ _ hbr hs) (norm_nonneg u))
  · have := H.low _ _ hbr hs
    have : 0 ≤ m * ‖u‖ ^ 2 := by positivity
    linarith
  · have h3 := H.high _ _ hbr hs
    have h4 : m * ‖u‖ ≤ k := by
      rcases (norm_nonneg u).eq_or_lt with h7 | h7
      · rw [← h7, mul_zero]; exact H.k_nonneg
      · refine le_of_mul_le_mul_left ?_ h7
        nlinarith
    have h5 : k * ‖u‖ ≤ k ^ 2 / m := by
      rw [le_div_iff₀ hm]; nlinarith [H.k_nonneg]
    linarith

end Cell

/-- **Theorem 8** of offsets_mixtures.rst. `L t s` is concave in the parameters `t` on `U`; `t₀` is any point, `S` any invertible map
and `T` any direction, and `M e s = L (t₀ + (s - s₀) T + S e) s` has the bounds of `Cell` for `|s - s₀| ≤ h` and `|e| ≤ r`, all of
these places being in `U`. Then for each `s` of the cell the best `t` is one point, `b s`, within `(f + k h) / m` of `e = 0`; the best
value has a slope `P₁ s` and a second derivative between `B₁` and `B₂ + k² / m`; at `s₀` the slope is within `k f / m` of `M_s(0, s₀)`,
and the best value within `f² / (2 m)` of `L t₀ s₀`. -/
theorem cell_theorem {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] {L : F → ℝ → ℝ} {U : Set F} (t₀ T : F) (S : E ≃L[ℝ] F)
    (H : Cell (fun e s => L (t₀ + (s - s₀) • T + S e) s) G v D w A s₀ h r m k B₁ B₂ f)
    (hU : ∀ e s, ‖e‖ ≤ r → |s - s₀| ≤ h → t₀ + (s - s₀) • T + S e ∈ U) (hL : ∀ s, |s - s₀| ≤ h → ConcaveOn ℝ U fun t => L t s) :
    ∃ b : ℝ → F, ∃ P₁ : ℝ → ℝ, (∀ s, |s - s₀| ≤ h → b s ∈ U ∧ (∀ t ∈ U, t ≠ b s → L t s < L (b s) s) ∧
        ‖S.symm (b s - (t₀ + (s - s₀) • T))‖ ≤ (f + k * h) / m ∧
        HasDerivWithinAt (fun s => L (b s) s) (P₁ s) {s | |s - s₀| ≤ h} s ∧
        ∃ P₂, HasDerivWithinAt P₁ P₂ {s | |s - s₀| ≤ h} s ∧ B₁ ≤ P₂ ∧ P₂ ≤ B₂ + k ^ 2 / m) ∧
      |P₁ s₀ - D 0 s₀| ≤ k * f / m ∧ L (b s₀) s₀ ≤ L t₀ s₀ + f ^ 2 / (2 * m) := by
  have key : ∀ s, ∃ e : E, |s - s₀| ≤ h → ‖e‖ ≤ (f + k * h) / m ∧ G e s = 0 := by
    intro s
    by_cases hs : |s - s₀| ≤ h
    · obtain ⟨e, h1, h2, -⟩ := H.cell_one_flat hs; exact ⟨e, fun _ => ⟨h1, h2⟩⟩
    · exact ⟨0, fun hc => absurd hc hs⟩
  choose e he using key
  have hin (s : ℝ) (hs : |s - s₀| ≤ h) : ‖e s‖ ≤ r ∧ G (e s) s = 0 := ⟨((he s hs).1.trans_lt H.inside).le, (he s hs).2⟩
  have h00 : |s₀ - s₀| ≤ h := by simp [H.h_pos.le]
  refine ⟨fun s => t₀ + (s - s₀) • T + S (e s), fun s => D (e s) s, fun s hs => ⟨hU _ _ (hin s hs).1 hs, fun t ht hne => ?_, ?_, ?_, ?_⟩, ?_, ?_⟩
  · -- no other point of `U` is as good
    obtain ⟨h1, h2⟩ := he s hs
    have hlt : ‖e s‖ < r := h1.trans_lt H.inside
    by_contra hle
    push Not at hle
    set x := S.symm (t - (t₀ + (s - s₀) • T)) with hx
    have ex : t₀ + (s - s₀) • T + S x = t := by rw [hx, S.apply_symm_apply]; abel
    have hxe : x ≠ e s := fun hc => hne (by rw [← ex, hc])
    have hd : 0 < ‖x - e s‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hxe)
    -- a little on the way there, still in the ball
    set c := min 1 ((r - ‖e s‖) / ‖x - e s‖) with hc
    have hc0 : 0 < c := lt_min one_pos (div_pos (sub_pos.mpr hlt) hd)
    have hc1 : c ≤ 1 := min_le_left _ _
    set y := e s + c • (x - e s) with hy
    have hyr : ‖y‖ ≤ r := by
      refine (norm_add_le _ _).trans ?_
      rw [norm_smul, Real.norm_of_nonneg hc0.le]
      have := mul_le_mul_of_nonneg_right (min_le_right 1 ((r - ‖e s‖) / ‖x - e s‖)) hd.le
      rw [div_mul_cancel₀ _ hd.ne'] at this; linarith
    have h3 := H.parabola (hin s hs).1 hyr hs
    rw [h2, inner_zero_left, add_zero] at h3
    have h4 : 0 < m * ‖y - e s‖ ^ 2 / 2 := by
      have : y - e s = c • (x - e s) := by rw [hy]; abel
      rw [this, norm_smul, Real.norm_of_nonneg hc0.le]
      have := H.m_pos; positivity
    have h5 := (hL s hs).2 (hU _ _ (hin s hs).1 hs) ht (sub_nonneg.mpr hc1) hc0.le (by ring : 1 - c + c = 1)
    have e1 : (1 - c) • (t₀ + (s - s₀) • T + S (e s)) + c • t = t₀ + (s - s₀) • T + S y := by
      rw [← ex, hy, map_add, map_smul, map_sub]; module
    rw [e1] at h5
    simp only [smul_eq_mul] at h5 h3
    nlinarith
  · simpa using (he s hs).1
  · exact (H.best_value_slopes hin hs).1
  · exact (H.best_value_slopes hin hs).2
  · have h1 := H.near_zero (hin s₀ h00).1 h00 (hin s₀ h00).2 H.start
    have h2 := H.moves_s (hin s₀ h00).1 h00
    refine h2.trans ((mul_le_mul_of_nonneg_left h1 H.k_nonneg).trans (le_of_eq (by ring)))
  · have := H.above_middle (hin s₀ h00).1 h00 H.start
    simpa using this

/-- After Theorem 8: the slope of the best value all over the cell, from its value at the middle and the bounds on its second
derivative. -/
theorem slope_on_cell {P₁ : ℝ → ℝ} {C₁ C₂ : ℝ}
    (hd : ∀ s, |s - s₀| ≤ h → ∃ P₂, HasDerivWithinAt P₁ P₂ {s | |s - s₀| ≤ h} s ∧ C₁ ≤ P₂ ∧ P₂ ≤ C₂) {s : ℝ} (hs : |s - s₀| ≤ h) :
    |P₁ s - P₁ s₀| ≤ h * max |C₁| |C₂| := by
  have hc : Convex ℝ {s | |s - s₀| ≤ h} := by
    have : {s | |s - s₀| ≤ h} = Metric.closedBall s₀ h := by ext s; simp [Real.dist_eq]
    rw [this]; exact convex_closedBall _ _
  have hh : 0 ≤ h := (abs_nonneg _).trans hs
  choose! P₂ h1 h2 h3 using hd
  have := hc.norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ) (C := max |C₁| |C₂|) h1 (fun x hx => by
    rw [Real.norm_eq_abs]; exact abs_le_max_abs_abs (h2 x hx) (h3 x hx)) (show s₀ ∈ {s | |s - s₀| ≤ h} by simpa using hh) hs
  rw [Real.norm_eq_abs, Real.norm_eq_abs] at this
  refine this.trans ?_
  rw [mul_comm]; exact mul_le_mul_of_nonneg_right hs ((abs_nonneg _).trans (le_max_left _ _))

end Surpyval.OffsetsMixturesCell

#print axioms Surpyval.OffsetsMixturesCell.cell_theorem
#print axioms Surpyval.OffsetsMixturesCell.slope_on_cell
