import SurpyvalProofs.TruncatedRegressionsBounds

/-!
# When there is a best answer

Theorem 7 of `docs/proofs/truncated_regressions.rst`, its Corollaries 1 to 3 and Theorem 8, for any of the three laws (`Tame`) and any rows.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

variable {F g ψ : ℝ → ℝ}

/-! ## The log-likelihood is continuous -/

lemma failedBy_continuous (h : LogConcaveLaw F g ψ) (v : EReal) : Continuous fun q : ℝ × ℝ => failedBy F q.1 q.2 v := by
  have cF : Continuous F := continuous_iff_continuousAt.2 fun z => (h.density z).continuousAt
  induction v with
  | bot => simp only [failedBy_bot]; exact continuous_const
  | top => simp only [failedBy_top]; exact continuous_const
  | coe v => simp only [failedBy_coe]; exact cF.comp (by fun_prop)

lemma rowTerm_continuousAt (h : LogConcaveLaw F g ψ) {row : LineRow} (hr : row.Legal) {q : ℝ × ℝ} (hq : 0 < q.2) :
    ContinuousAt (fun q : ℝ × ℝ => rowTerm F g row q.1 q.2) q := by
  have cg : Continuous g := continuous_iff_continuousAt.2 fun z => (h.slope z).continuousAt
  have c : ∀ A B, Continuous fun q : ℝ × ℝ => chanceIn F q.1 q.2 A B := fun A B => (failedBy_continuous h B).sub (failedBy_continuous h A)
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y =>
    have d : Continuous fun q : ℝ × ℝ => q.2 * g (q.1 + q.2 * y) := continuous_snd.mul (cg.comp (by fun_prop))
    exact (d.continuousAt.log (mul_pos hq (h.pos _)).ne').sub ((c l r).continuousAt.log (chanceIn_pos h hq (hr.2.1.trans_le hr.2.2)).ne')
  | within A B =>
    exact ((c A B).continuousAt.log (chanceIn_pos h hq hr.2.2.1).ne').sub ((c l r).continuousAt.log (chanceIn_pos h hq (hr.2.1.trans_lt (hr.2.2.1.trans_le hr.2.2.2))).ne')

section rows
variable {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ}

/-- `z_v = x'k + b v`, a linear function of `(k, b)`. -/
noncomputable def zAt (x : Fin p → ℝ) (v : ℝ) : (Fin p → ℝ) × ℝ →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap ((dotProductBilin ℝ ℝ x).comp (LinearMap.fst ℝ _ _) + v • LinearMap.snd ℝ (Fin p → ℝ) ℝ)

@[simp] lemma zAt_apply (x : Fin p → ℝ) (v : ℝ) (θ : (Fin p → ℝ) × ℝ) : zAt x v θ = x ⬝ᵥ θ.1 + θ.2 * v := by simp [zAt, mul_comm]

lemma param_continuous (x : Fin p → ℝ) : Continuous fun θ : (Fin p → ℝ) × ℝ => (x ⬝ᵥ θ.1, θ.2) :=
  Continuous.prodMk ((zAt x 0).continuous.congr fun θ => by rw [zAt_apply, mul_zero, add_zero]) continuous_snd

lemma lawLik_continuousAt (h : LogConcaveLaw F g ψ) (hr : ∀ i, (rows i).Legal) {θ : (Fin p → ℝ) × ℝ} (hθ : 0 < θ.2) : ContinuousAt (lawLik F g rows x) θ := by
  refine tendsto_finsetSum _ fun i _ => ContinuousAt.const_mul ?_ _
  exact ContinuousAt.comp (f := fun θ : (Fin p → ℝ) × ℝ => (x i ⬝ᵥ θ.1, θ.2)) (g := fun q : ℝ × ℝ => rowTerm F g (rows i) q.1 q.2)
    (rowTerm_continuousAt h (hr i) hθ) (param_continuous (x i)).continuousAt

/-! ## Far out -/

/-- Lemma 19 for every row, by the size of the parameters. -/
lemma row_adds_at_most (h : Tame F g ψ) {row : LineRow} (hr : row.Legal) (x : Fin p → ℝ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ θ : (Fin p → ℝ) × ℝ, 0 < θ.2 → rowTerm F g row (x ⬝ᵥ θ.1) θ.2 ≤ C * (1 + log (1 + ‖θ‖)) := by
  cases e : row.seen with
  | within A B =>
    exact ⟨0, le_rfl, fun θ hθ => by rw [zero_mul]; exact range_adds_at_most_zero h.toLogConcaveLaw hr e hθ _⟩
  | «at» s =>
    obtain ⟨C, C0, hC⟩ := exact_adds_at_most h hr e
    set K := ‖zAt x s‖ with hK
    have K0 : 0 ≤ K := norm_nonneg _
    have lK := log_nonneg (show (1 : ℝ) ≤ 1 + K by linarith)
    refine ⟨C + log (1 + K) + 2, by linarith, fun θ hθ => (hC _ _ hθ).trans ?_⟩
    have n0 := norm_nonneg θ
    have L0 := log_nonneg (show (1 : ℝ) ≤ 1 + ‖θ‖ by linarith)
    have a1 : log (1 + θ.2) ≤ log (1 + ‖θ‖) := by
      have : θ.2 ≤ ‖θ‖ := (le_abs_self _).trans (norm_snd_le θ)
      exact log_le_log (by linarith) (by linarith)
    have a2 : log (1 + |x ⬝ᵥ θ.1 + θ.2 * s|) ≤ log (1 + K) + log (1 + ‖θ‖) := by
      have : |x ⬝ᵥ θ.1 + θ.2 * s| ≤ K * ‖θ‖ := by have := (zAt x s).le_opNorm θ; rwa [zAt_apply, Real.norm_eq_abs] at this
      rw [← log_mul (by positivity) (by positivity)]
      exact log_le_log (by positivity) (by nlinarith)
    nlinarith [mul_nonneg C0 L0, mul_nonneg lK L0]

/-- A line falls faster than a multiple of the log rises. -/
lemma line_beats_log (A : ℝ) {B c : ℝ} (hB : 0 ≤ B) (hc : 0 < c) : Tendsto (fun r : ℝ => A + B * log (1 + r) - c * r) atTop atBot := by
  set ε := c / (2 * (B + 1)) with hε
  have ε0 : 0 < ε := by positivity
  have t : Tendsto (fun r : ℝ => A + (B + 1) * (ε - 1 - log ε) - c / 2 * r) atTop atBot := by
    have := tendsto_atBot_add_const_left atTop (A + (B + 1) * (ε - 1 - log ε)) (tendsto_neg_atTop_atBot.comp (tendsto_id.const_mul_atTop (half_pos hc)))
    simpa [sub_eq_add_neg] using this
  refine tendsto_atBot_mono' _ ?_ t
  filter_upwards [eventually_ge_atTop 0] with r hr
  have p1 : 0 < 1 + r := by linarith
  have a1 : log (1 + r) ≤ ε * (1 + r) - 1 - log ε := by
    have := log_le_sub_one_of_pos (mul_pos ε0 p1)
    rw [log_mul ε0.ne' p1.ne'] at this; linarith
  have a2 : 0 ≤ log (1 + r) := log_nonneg (by linarith)
  have a3 : B * log (1 + r) ≤ (B + 1) * log (1 + r) := by linarith
  have a4 := mul_le_mul_of_nonneg_left a1 (show 0 ≤ B + 1 by linarith)
  have a5 : (B + 1) * ε = c / 2 := by rw [hε]; field_simp
  have : (B + 1) * (ε * (1 + r) - 1 - log ε) = (B + 1) * (ε - 1 - log ε) + c / 2 * r := by rw [← a5]; ring
  linarith

/-- If one row falls at a rate, and the parameters run off, the log-likelihood falls to minus infinity. -/
lemma lik_falls (h : Tame F g ψ) (hr : ∀ i, (rows i).Legal) {X : Type*} {U : Filter X} {θ : X → (Fin p → ℝ) × ℝ} (hb : ∀ᶠ t in U, 0 < (θ t).2)
    (hfar : Tendsto (fun t => ‖θ t‖) U atTop) {i : ι} {C c : ℝ} (hc : 0 < c)
    (hi : ∀ᶠ t in U, rowTerm F g (rows i) (x i ⬝ᵥ (θ t).1) (θ t).2 ≤ C + log (1 + (θ t).2) - c * ‖θ t‖) : Tendsto (fun t => lawLik F g rows x (θ t)) U atBot := by
  classical
  choose D D0 hD using fun j => row_adds_at_most (F := F) (g := g) h (hr j) (x j)
  set S := ∑ j ∈ Finset.univ.erase i, (rows j).n * D j with hS
  have S0 : 0 ≤ S := Finset.sum_nonneg fun j _ => mul_nonneg (hr j).1.le (D0 j)
  have ni := (hr i).1
  have t := (line_beats_log ((rows i).n * C + S) (add_nonneg ni.le S0) (mul_pos ni hc)).comp hfar
  refine tendsto_atBot_mono' _ ?_ t
  filter_upwards [hb, hi] with t ht h1
  show ∑ j, (rows j).n * rowTerm F g (rows j) (x j ⬝ᵥ (θ t).1) (θ t).2 ≤ _
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
  have n0 := norm_nonneg (θ t)
  have a1 : log (1 + (θ t).2) ≤ log (1 + ‖θ t‖) := by
    have : (θ t).2 ≤ ‖θ t‖ := (le_abs_self _).trans (norm_snd_le (θ t))
    exact log_le_log (by linarith) (by linarith)
  have a2 : ∑ j ∈ Finset.univ.erase i, (rows j).n * rowTerm F g (rows j) (x j ⬝ᵥ (θ t).1) (θ t).2 ≤ S * (1 + log (1 + ‖θ t‖)) := by
    rw [hS, Finset.sum_mul]
    refine Finset.sum_le_sum fun j _ => ?_
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (hD j _ ht) (hr j).1.le
  have a3 := mul_le_mul_of_nonneg_left (h1.trans (by linarith : _ ≤ C + log (1 + ‖θ t‖) - c * ‖θ t‖)) ni.le
  simp only [Function.comp_def]
  linarith

/-- The direction `(κ, β)` is one along which some row falls: it starts at `s` in a window without a start and is pushed up, or the mirror image; or `β > 0` and it starts at `s`, later
than an age `c` of its window that is above the line, or the mirror image. -/
def SomeRowFalls (rows : ι → LineRow) (x : ι → Fin p → ℝ) (d : (Fin p → ℝ) × ℝ) : Prop :=
  ∃ i, (∃ s, (rows i).l = ⊥ ∧ StartsAt (rows i) s ∧ 0 < zAt (x i) s d) ∨ (∃ e, (rows i).r = ⊤ ∧ EndsAt (rows i) e ∧ zAt (x i) e d < 0) ∨
    (0 < d.2 ∧ ∃ s c : ℝ, StartsAt (rows i) s ∧ (rows i).l ≤ c ∧ c < s ∧ 0 < zAt (x i) c d) ∨
    (0 < d.2 ∧ TurnsWell (rows i) ∧ ∃ e c : ℝ, EndsAt (rows i) e ∧ (c : EReal) ≤ (rows i).r ∧ e < c ∧ zAt (x i) c d < 0)

/-- **Far out**: along parameters that run off in such a direction the log-likelihood falls to minus infinity. -/
lemma falls_far (h : Tame F g ψ) (hr : ∀ i, (rows i).Legal) {X : Type*} {U : Filter X} {θ : X → (Fin p → ℝ) × ℝ} (hb : ∀ᶠ t in U, 0 < (θ t).2)
    (hfar : Tendsto (fun t => ‖θ t‖) U atTop) {d : (Fin p → ℝ) × ℝ} (hd : Tendsto (fun t => ‖θ t‖⁻¹ • θ t) U (𝓝 d)) (hrow : SomeRowFalls rows x d) :
    Tendsto (fun t => lawLik F g rows x (θ t)) U atBot := by
  -- a linear number that is above 0 along `d`
  have grow : ∀ L : (Fin p → ℝ) × ℝ →L[ℝ] ℝ, 0 < L d → ∀ᶠ t in U, L d / 2 * ‖θ t‖ ≤ L (θ t) := by
    intro L hL
    have := (L.continuous.tendsto d).comp hd
    filter_upwards [this.eventually_const_le (half_lt_self hL), hfar.eventually_gt_atTop 0] with t ht hn
    simp only [Function.comp_apply, map_smul, smul_eq_mul] at ht
    rwa [inv_mul_eq_div, le_div_iff₀ hn] at ht
  have big : ∀ c : ℝ, 0 < c → ∀ᶠ t in U, 1 ≤ c * ‖θ t‖ := fun c hc => (hfar.const_mul_atTop hc).eventually_ge_atTop 1
  have m1 := slope_one h.toPeaked
  have m2 : 0 < ψ (-1) := h.mode ▸ h.strict (by norm_num : (-1 : ℝ) < 0)
  have shape : ∀ w : ℝ, 0 < w → 0 < d.2 → ∀ᶠ t in U, d.2 * w / 2 * ‖θ t‖ ≤ (θ t).2 * w := by
    intro w hw h2
    have := grow (w • ContinuousLinearMap.snd ℝ (Fin p → ℝ) ℝ) (by simpa using mul_pos hw h2)
    simpa [mul_comm] using this
  obtain ⟨i, ⟨s, hl, hs, hp⟩ | ⟨e, hl, he, hp⟩ | ⟨h2, s, c, hs, hlc, hcs, hp⟩ | ⟨h2, tw, e, c, he, hcr, hec, hp⟩⟩ := hrow
  · obtain ⟨C, hC⟩ := falls_from_open h.toPeaked (hr i) hl hs
    refine lik_falls h hr hb hfar (i := i) (C := C) (c := -ψ 1 * (zAt (x i) s d / 2)) (by positivity) ?_
    filter_upwards [hb, grow _ hp, big _ (half_pos hp)] with t h0 h1 h3
    rw [zAt_apply (x i) s (θ t)] at h1
    have := hC _ _ h0 (h3.trans h1)
    nlinarith [mul_le_mul_of_nonneg_left h1 m1.le]
  · obtain ⟨C, hC⟩ := falls_to_open h.toPeaked (hr i) hl he
    have hp' : 0 < (-zAt (x i) e) d := by simpa using neg_pos.2 hp
    refine lik_falls h hr hb hfar (i := i) (C := C) (c := ψ (-1) * ((-zAt (x i) e) d / 2)) (by positivity) ?_
    filter_upwards [hb, grow _ hp', big _ (half_pos hp')] with t h0 h1 h3
    have e1 : (-zAt (x i) e) (θ t) = -(x i ⬝ᵥ (θ t).1 + (θ t).2 * e) := by rw [_root_.neg_apply, zAt_apply]
    rw [e1] at h1
    have := hC (x i ⬝ᵥ (θ t).1) _ h0 (by linarith)
    nlinarith [mul_le_mul_of_nonneg_left h1 m2.le]
  · obtain ⟨C, hC⟩ := falls_from_inside h.toPeaked (hr i) hs hlc
    have w := sub_pos.2 hcs
    have q := mul_pos h2 w
    refine lik_falls h hr hb hfar (i := i) (C := C) (c := -ψ 1 * (d.2 * (s - c) / 2)) (by positivity) ?_
    filter_upwards [hb, grow _ hp, shape _ w h2, big _ (half_pos hp), big _ (half_pos q)] with t h0 h1 h3 h4 h5
    rw [zAt_apply (x i) c (θ t)] at h1
    have := hC (x i ⬝ᵥ (θ t).1) _ h0 (by linarith) (by nlinarith)
    nlinarith [mul_le_mul_of_nonneg_left h3 m1.le]
  · obtain ⟨C, hC⟩ := falls_to_inside h.toPeaked (hr i) tw he hcr
    have w := sub_pos.2 hec
    have q := mul_pos h2 w
    have hp' : 0 < (-zAt (x i) c) d := by simpa using neg_pos.2 hp
    refine lik_falls h hr hb hfar (i := i) (C := C) (c := ψ (-1) * (d.2 * (c - e) / 2)) (by positivity) ?_
    filter_upwards [hb, grow _ hp', shape _ w h2, big _ (half_pos hp'), big _ (half_pos q)] with t h0 h1 h3 h4 h5
    have e1 : (-zAt (x i) c) (θ t) = -(x i ⬝ᵥ (θ t).1 + (θ t).2 * c) := by rw [_root_.neg_apply, zAt_apply]
    rw [e1] at h1
    have := hC (x i ⬝ᵥ (θ t).1) _ h0 (by linarith) (by nlinarith)
    nlinarith [mul_le_mul_of_nonneg_left h3 m2.le]

/-- Along an ultrafilter points stay in a ball, and have a limit, or run off, in some direction. -/
lemma limit_or_far {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E] (U : Ultrafilter E) :
    (∃ θ, (U : Filter E) ≤ 𝓝 θ) ∨ (Tendsto (fun θ : E => ‖θ‖) U atTop ∧ ∃ d : E, ‖d‖ = 1 ∧ Tendsto (fun θ : E => ‖θ‖⁻¹ • θ) U (𝓝 d)) := by
  have : ProperSpace E := FiniteDimensional.proper ℝ E
  by_cases hM : ∃ M : ℝ, Metric.closedBall (0 : E) M ∈ U
  · obtain ⟨M, hM⟩ := hM
    obtain ⟨θ, -, hθ⟩ := (isCompact_closedBall (0 : E) M).ultrafilter_le_nhds U (le_principal_iff.2 hM)
    exact Or.inl ⟨θ, hθ⟩
  · push Not at hM
    right
    have far : Tendsto (fun θ : E => ‖θ‖) U atTop := by
      refine tendsto_atTop.2 fun M => ?_
      have := Ultrafilter.compl_mem_iff_notMem.2 (hM M)
      filter_upwards [this] with θ hθ
      simpa using (not_le.1 (by simpa using hθ) : M < ‖θ‖).le
    have unit : ∀ᶠ θ in (U : Filter E), ‖θ‖⁻¹ • θ ∈ Metric.sphere (0 : E) 1 := by
      filter_upwards [far.eventually_gt_atTop 0] with θ hθ
      simp [norm_smul, hθ.ne']
    obtain ⟨d, h1, h2⟩ := (isCompact_sphere (0 : E) 1).ultrafilter_le_nhds (U.map fun θ => ‖θ‖⁻¹ • θ) (le_principal_iff.2 unit)
    exact ⟨far, d, by simpa using h1, h2⟩

/-! ## Theorem 7 -/

/-- 1 of Theorem 7: each mix of the covariates pushes some unit, whose window is open on that side, against what is known of it. -/
def Held (rows : ι → LineRow) (x : ι → Fin p → ℝ) : Prop :=
  ∀ κ : Fin p → ℝ, κ ≠ 0 → ∃ i, (0 < x i ⬝ᵥ κ ∧ (rows i).l = ⊥ ∧ ∃ s, StartsAt (rows i) s) ∨ (x i ⬝ᵥ κ < 0 ∧ (rows i).r = ⊤ ∧ ∃ e, EndsAt (rows i) e)

/-- 2 of Theorem 7: some exact failure, or some range with two finite ends, has a window with an end open. -/
def OpenAtAnEnd (rows : ι → LineRow) : Prop := ∃ i, (∃ s, StartsAt (rows i) s) ∧ (∃ e, EndsAt (rows i) e) ∧ ((rows i).l = ⊥ ∨ (rows i).r = ⊤)

/-- A time that does not agree with a row is too early or too late for it. -/
lemma disagrees {row : LineRow} (hr : row.Legal) {t : ℝ} (ht : ¬Agrees row t) :
    (∃ s c : ℝ, StartsAt row s ∧ row.l ≤ c ∧ c < s ∧ t < c) ∨ (TurnsWell row ∧ ∃ e c : ℝ, EndsAt row e ∧ (c : EReal) ≤ row.r ∧ e < c ∧ c < t) := by
  obtain ⟨seen, l, r, n⟩ := row
  have early : ∀ s : ℝ, l < s → t < s → ∃ c : ℝ, l ≤ c ∧ c < s ∧ t < c := by
    intro s h1 h2
    obtain ⟨c, c1, c2⟩ := EReal.lt_iff_exists_real_btwn.1 (max_lt h1 (EReal.coe_lt_coe_iff.2 h2))
    exact ⟨c, ((le_max_left _ _).trans_lt c1).le, EReal.coe_lt_coe_iff.1 c2, EReal.coe_lt_coe_iff.1 ((le_max_right _ _).trans_lt c1)⟩
  have late : ∀ e : ℝ, (e : EReal) < r → e < t → ∃ c : ℝ, (c : EReal) ≤ r ∧ e < c ∧ c < t := by
    intro e h1 h2
    obtain ⟨c, c1, c2⟩ := EReal.lt_iff_exists_real_btwn.1 (lt_min h1 (EReal.coe_lt_coe_iff.2 h2))
    exact ⟨c, (c2.trans_le (min_le_left _ _)).le, EReal.coe_lt_coe_iff.1 c1, EReal.coe_lt_coe_iff.1 (c2.trans_le (min_le_right _ _))⟩
  cases seen with
  | «at» y =>
    simp only [Agrees, not_and_or, Classical.not_imp, not_le] at ht
    rcases ht with ht | ⟨h1, h2⟩
    · obtain ⟨c, c1, c2, c3⟩ := early y hr.2.1 ht
      exact Or.inl ⟨y, c, rfl, c1, c2, c3⟩
    · obtain ⟨c, c1, c2, c3⟩ := late y h1 h2
      exact Or.inr ⟨fun y' e => by obtain rfl : y = y' := by simpa using e
                                   exact h1, y, c, rfl, c1, c2, c3⟩
  | within A B =>
    obtain ⟨-, hl, hAB, hB⟩ := hr
    simp only [Agrees, not_and_or, Classical.not_imp, not_le] at ht
    rcases ht with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · induction A with
      | bot => exact absurd h2 (not_lt.2 bot_le)
      | top => exact absurd hAB (not_lt.2 le_top)
      | coe A =>
        obtain ⟨c, c1, c2, c3⟩ := early A h1 (EReal.coe_lt_coe_iff.1 h2)
        exact Or.inl ⟨A, c, rfl, c1, c2, c3⟩
    · induction B with
      | bot => exact absurd hAB (not_lt.2 bot_le)
      | top => exact absurd h2 (not_lt.2 le_top)
      | coe B =>
        obtain ⟨c, c1, c2, c3⟩ := late B h1 (EReal.coe_lt_coe_iff.1 h2)
        exact Or.inr ⟨fun y' e => by simp at e, B, c, rfl, c1, c2, c3⟩

omit [Fintype ι] in
lemma falls_sideways (h1 : Held rows x) {d : (Fin p → ℝ) × ℝ} (hd : d.2 = 0) (hd' : d ≠ 0) : SomeRowFalls rows x d := by
  have hk : d.1 ≠ 0 := fun e => hd' (Prod.ext e hd)
  obtain ⟨i, ⟨a, b, s, hs⟩ | ⟨a, b, e, he⟩⟩ := h1 d.1 hk
  · exact ⟨i, Or.inl ⟨s, b, hs, by rw [zAt_apply, hd]; simpa using a⟩⟩
  · exact ⟨i, Or.inr (Or.inl ⟨e, b, he, by rw [zAt_apply, hd]; simpa using a⟩)⟩

omit [Fintype ι] in
lemma falls_steep (hr : ∀ i, (rows i).Legal) (h3 : ¬∃ γ, RuleExplains rows x γ) {d : (Fin p → ℝ) × ℝ} (hd : 0 < d.2) : SomeRowFalls rows x d := by
  have : ¬RuleExplains rows x (-(d.2⁻¹ • d.1)) := fun e => h3 ⟨_, e⟩
  simp only [RuleExplains, not_forall] at this
  obtain ⟨i, hi⟩ := this
  have e : ∀ c, zAt (x i) c d = d.2 * (c - x i ⬝ᵥ (-(d.2⁻¹ • d.1))) := by
    intro c; rw [zAt_apply, dotProduct_neg, dotProduct_smul, smul_eq_mul]; field_simp; ring
  rcases disagrees (hr i) hi with ⟨s, c, a1, a2, a3, a4⟩ | ⟨a0, e', c, a1, a2, a3, a4⟩
  · exact ⟨i, Or.inr (Or.inr (Or.inl ⟨hd, s, c, a1, a2, a3, by rw [e]; exact mul_pos hd (sub_pos.2 a4)⟩))⟩
  · exact ⟨i, Or.inr (Or.inr (Or.inr ⟨hd, a0, e', c, a1, a2, a3, by rw [e]; exact mul_neg_of_pos_of_neg hd (sub_neg.2 a4)⟩))⟩

/-- **With a shape that goes to 0** and predictors that have limits the log-likelihood falls to minus infinity, by 2 of Theorem 7. -/
lemma falls_flat (h : Tame F g ψ) (hr : ∀ i, (rows i).Legal) (h2 : OpenAtAnEnd rows) {U : Filter ((Fin p → ℝ) × ℝ)} (hb : ∀ᶠ θ in U, 0 < θ.2) {θ0 : (Fin p → ℝ) × ℝ}
    (hU : U ≤ 𝓝 θ0) (h0 : θ0.2 = 0) : Tendsto (lawLik F g rows x) U atBot := by
  classical
  obtain ⟨i, ⟨s, hs⟩, ⟨e, he⟩, hop⟩ := h2
  obtain ⟨C, hC⟩ := falls_with_shape h.toPeaked (hr i) hs he
  choose D D0 hD using fun j => row_adds_at_most (F := F) (g := g) h (hr j) (x j)
  set μ0 := x i ⬝ᵥ θ0.1 with hμ0
  -- the chance of the window has a limit above 0
  have hw : ∃ w : ℝ, 0 < w ∧ Tendsto (fun θ : (Fin p → ℝ) × ℝ => chanceIn F (x i ⬝ᵥ θ.1) θ.2 (rows i).l (rows i).r) U (𝓝 w) := by
    have c : Continuous fun θ : (Fin p → ℝ) × ℝ => (x i ⬝ᵥ θ.1, θ.2) := param_continuous (x i)
    have ct : Tendsto (fun θ : (Fin p → ℝ) × ℝ => chanceIn F (x i ⬝ᵥ θ.1) θ.2 (rows i).l (rows i).r) U (𝓝 (chanceIn F μ0 0 (rows i).l (rows i).r)) := by
      have := (((failedBy_continuous h.toLogConcaveLaw (rows i).r).sub (failedBy_continuous h.toLogConcaveLaw (rows i).l)).comp c).tendsto θ0
      simp only [Function.comp_def, h0] at this
      exact this.mono_left hU
    refine ⟨_, ?_, ct⟩
    have hlr : (rows i).l < (rows i).r := by
      have := hr i; revert this; cases e : (rows i).seen <;> simp only [LineRow.Legal, e] <;> intro q
      · exact q.2.1.trans_le q.2.2
      · exact q.2.1.trans_lt (q.2.2.1.trans_le q.2.2.2)
    rcases hop with e | e
    · rw [e] at hlr ⊢
      generalize (rows i).r = r at hlr ⊢
      induction r with
      | bot => exact absurd hlr (lt_irrefl _)
      | top => simp [chanceIn]
      | coe r => simpa [chanceIn] using h.F_pos _
    · rw [e] at hlr ⊢
      generalize (rows i).l = l at hlr ⊢
      induction l with
      | bot => simp [chanceIn]
      | top => exact absurd hlr (lt_irrefl _)
      | coe r => simpa [chanceIn] using h.F_lt_one _
  obtain ⟨w, w0, hw⟩ := hw
  have hshape : Tendsto (fun θ : (Fin p → ℝ) × ℝ => log θ.2) U atBot := by
    have a := (continuous_snd.tendsto θ0).mono_left hU
    rw [h0] at a
    exact tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨a, hb⟩)
  have hrow : Tendsto (fun θ : (Fin p → ℝ) × ℝ => (rows i).n * (C + log θ.2 - log (w / 2)) + ∑ j ∈ Finset.univ.erase i, (rows j).n * (D j * (1 + log (1 + (‖θ0‖ + 1))))) U atBot := by
    refine tendsto_atBot_add_const_right _ _ (Tendsto.const_mul_atBot (hr i).1 ?_)
    exact tendsto_atBot_add_const_right _ _ (tendsto_atBot_add_const_left _ _ hshape)
  refine tendsto_atBot_mono' _ ?_ hrow
  have near : ∀ᶠ θ : (Fin p → ℝ) × ℝ in U, ‖θ‖ < ‖θ0‖ + 1 := hU (continuous_norm.continuousAt.eventually_lt continuousAt_const (by linarith))
  filter_upwards [hb, hw.eventually_const_le (half_lt_self w0), near] with θ h1 h3 h4
  show ∑ j, (rows j).n * rowTerm F g (rows j) (x j ⬝ᵥ θ.1) θ.2 ≤ _
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
  refine add_le_add (mul_le_mul_of_nonneg_left ((hC _ _ h1).trans (sub_le_sub_left (log_le_log (half_pos w0) h3) _)) (hr i).1.le) ?_
  refine Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left ((hD j θ h1).trans (mul_le_mul_of_nonneg_left ?_ (D0 j))) (hr j).1.le
  have := log_le_log (by positivity : 0 < 1 + ‖θ‖) (show 1 + ‖θ‖ ≤ 1 + (‖θ0‖ + 1) by linarith)
  linarith

/-- The step on which the theorem rests: the parameter values at which the log-likelihood is at least `c` form a closed and bounded set of the half-space. -/
lemma level_compact (h : Tame F g ψ) (hr : ∀ i, (rows i).Legal) (h1 : Held rows x) (h2 : OpenAtAnEnd rows) (h3 : ¬∃ γ, RuleExplains rows x γ) (c : ℝ) :
    IsCompact {θ : (Fin p → ℝ) × ℝ | 0 < θ.2 ∧ c ≤ lawLik F g rows x θ} := by
  rw [isCompact_iff_ultrafilter_le_nhds]
  intro U hU
  have mem : ∀ᶠ θ in (U : Filter ((Fin p → ℝ) × ℝ)), 0 < θ.2 ∧ c ≤ lawLik F g rows x θ := le_principal_iff.1 hU
  have hb : ∀ᶠ θ in (U : Filter ((Fin p → ℝ) × ℝ)), 0 < θ.2 := mem.mono fun θ hθ => hθ.1
  have no : ¬Tendsto (lawLik F g rows x) U atBot := fun hh => by
    obtain ⟨θ, a, b⟩ := ((hh.eventually_lt_atBot c).and mem).exists
    exact absurd b.2 (not_le.2 a)
  rcases limit_or_far U with ⟨θ0, h0⟩ | ⟨far, d, hd, hlim⟩
  · have nonneg : 0 ≤ θ0.2 := ge_of_tendsto ((continuous_snd.tendsto θ0).mono_left h0) (hb.mono fun _ => le_of_lt)
    rcases nonneg.eq_or_lt with e | e
    · exact absurd (falls_flat h hr h2 hb h0 e.symm) no
    · exact ⟨θ0, ⟨e, ge_of_tendsto ((lawLik_continuousAt h.toLogConcaveLaw hr e).tendsto.mono_left h0) (mem.mono fun _ => And.right)⟩, h0⟩
  · refine absurd (falls_far (θ := fun θ => θ) h hr hb far hlim ?_) no
    have nonneg : 0 ≤ d.2 := by
      refine ge_of_tendsto ((continuous_snd.tendsto d).comp hlim) (hb.mono fun θ hθ => ?_)
      exact mul_nonneg (inv_nonneg.2 (norm_nonneg _)) hθ.le
    rcases nonneg.eq_or_lt with e | e
    · exact falls_sideways h1 e.symm fun e0 => by simp [e0] at hd
    · exact falls_steep hr h3 e

/-- **Theorem 7** of truncated_regressions.rst. There is a best answer if (1) each mix of the covariates pushes some unit, whose window is open on that side, against what is known of
it, (2) some exact failure, or range with two finite ends, has a window with an end open, and (3) no rule explains every row. -/
theorem best_of_three (h : Tame F g ψ) (hr : ∀ i, (rows i).Legal) (h1 : Held rows x) (h2 : OpenAtAnEnd rows) (h3 : ¬∃ γ, RuleExplains rows x γ) : ∃ θ, IsBest F g rows x θ := by
  obtain ⟨θ, a, b⟩ := GeneralBest.exists_highest_of_bounded (J := {θ : (Fin p → ℝ) × ℝ | 0 < θ.2}) (f := lawLik F g rows x) (level_compact h hr h1 h2 h3 (lawLik F g rows x (0, 1)))
    (fun θ hθ => hθ.1) (fun θ hθ => (lawLik_continuousAt h.toLogConcaveLaw hr hθ.1).continuousWithinAt) (x₀ := (0, 1)) (by simp) fun θ h1 h2 => ⟨h1, h2⟩
  exact ⟨θ, a, fun θ' h' => b θ' h'⟩

/-! ## The corollaries -/

/-- The row is an exact failure. -/
def Exact (row : LineRow) : Prop := ∃ y, row.seen = .at y

lemma Exact.starts {row : LineRow} (h : Exact row) : (∃ s, StartsAt row s) ∧ ∃ e, EndsAt row e := by
  obtain ⟨y, hy⟩ := h
  exact ⟨⟨y, by simp [StartsAt, hy]⟩, ⟨y, by simp [EndsAt, hy]⟩⟩

/-- The covariates have full rank. -/
def LawFullRank (x : ι → Fin p → ℝ) : Prop := ∀ κ : Fin p → ℝ, (∀ i, x i ⬝ᵥ κ = 0) → κ = 0

/-- A unit without a window that failed at a known age, or between two known ages. -/
def FreeFailure (row : LineRow) : Prop := row.l = ⊥ ∧ row.r = ⊤ ∧ (∃ s, StartsAt row s) ∧ ∃ e, EndsAt row e

/-- **Corollary 1** of truncated_regressions.rst. Some row is an exact failure, and the units without a window that failed at a known age, or between two known ages, have covariates
of full rank. Then there is a best answer exactly if no rule explains every row. (There is one covariate at least, the 1 in front.) -/
theorem best_iff_no_rule [NeZero p] (h : Tame F g ψ) (hr : ∀ i, (rows i).Legal) (hex : ∃ i, Exact (rows i)) (hrank : ∀ κ : Fin p → ℝ, (∀ i, FreeFailure (rows i) → x i ⬝ᵥ κ = 0) → κ = 0) :
    (∃ θ, IsBest F g rows x θ) ↔ ¬∃ γ, RuleExplains rows x γ := by
  refine ⟨fun hb ⟨γ, hγ⟩ => ?_, fun h3 => ?_⟩
  · obtain ⟨i, y, hy⟩ := hex
    exact (no_limit_if_rule h.toPeaked hr hγ ⟨i, y, hy⟩).2 hb
  · by_cases hfree : ∃ i, FreeFailure (rows i)
    · obtain ⟨i, a, b, c, d⟩ := hfree
      refine best_of_three h hr (fun κ hκ => ?_) ⟨i, c, d, Or.inl a⟩ h3
      by_contra hn
      push Not at hn
      refine hκ (hrank κ fun j hj => ?_)
      obtain ⟨n1, n2⟩ := hn j
      rcases lt_trichotomy (x j ⬝ᵥ κ) 0 with e | e | e
      · obtain ⟨e', he'⟩ := hj.2.2.2; exact absurd he' (n2 e hj.2.1 e')
      · exact e
      · obtain ⟨s', hs'⟩ := hj.2.2.1; exact absurd hs' (n1 e hj.1 s')
    · push Not at hfree
      have := hrank 1 fun i hi => absurd hi (hfree i)
      exact absurd (congrFun this (0 : Fin p)) one_ne_zero

/-- The units on which Theorem 7 asks: with full rank, if none holds a mix of the covariates, that mix pushes no unit against what is known of it. -/
lemma held_of_no_way (hr : ∀ i, (rows i).Legal) (hw : ∀ i, (rows i).l = ⊥ ∧ (rows i).r = ⊤) (hrank : LawFullRank x) (hno : ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0) : Held rows x := by
  intro κ hκ
  by_contra hn
  push Not at hn
  refine hno ⟨κ, fun i => ⟨fun hs => ?_, fun he => ?_⟩, ?_⟩
  · by_contra hp
    obtain ⟨s, hs'⟩ : ∃ s, StartsAt (rows i) s := by
      have a := hr i; have b := (hw i).1; revert a b hs
      cases e : (rows i).seen with
      | «at» y => intros; exact ⟨y, by simp [StartsAt, e]⟩
      | within A B =>
        simp only [LineRow.StartsInside, LineRow.Legal, StartsAt, e]
        intro a b c
        rw [c] at a
        induction A with
        | bot => exact absurd a (lt_irrefl _)
        | top => exact absurd b.2.2.1 (not_lt.2 le_top)
        | coe A => exact ⟨A, rfl⟩
    exact (hn i).1 (not_le.1 hp) (hw i).1 s hs'
  · by_contra hp
    obtain ⟨s, hs'⟩ : ∃ s, EndsAt (rows i) s := by
      have a := hr i; have b := (hw i).2; revert a b he
      cases e : (rows i).seen with
      | «at» y => intros; exact ⟨y, by simp [EndsAt, e]⟩
      | within A B =>
        simp only [LineRow.EndsInside, LineRow.Legal, EndsAt, e]
        intro a b c
        rw [c] at a
        induction B with
        | bot => exact absurd b.2.2.1 (not_lt.2 bot_le)
        | top => exact absurd a (lt_irrefl _)
        | coe A => exact ⟨A, rfl⟩
    exact (hn i).2 (not_le.1 hp) (hw i).2 s hs'
  · by_contra hall
    push Not at hall
    exact hκ (hrank κ hall)

/-- **Corollary 2** of truncated_regressions.rst. No window has an upper end. There is a best answer if some failure has a known age, no rule explains every row, and no mix of the
covariates but 0 is at least 0 for each unit that failed by a known age and at most 0 for each that was watched from the start and is known to have been alive at some age. -/
theorem best_late_entry (h : Tame F g ψ) (hr : ∀ i, (rows i).Legal) (hw : ∀ i, (rows i).r = ⊤) (hex : ∃ i, Exact (rows i)) (h3 : ¬∃ γ, RuleExplains rows x γ)
    (hno : ¬∃ κ : Fin p → ℝ, κ ≠ 0 ∧ (∀ i, (∃ e, EndsAt (rows i) e) → 0 ≤ x i ⬝ᵥ κ) ∧ ∀ i, (rows i).l = ⊥ → (∃ s, StartsAt (rows i) s) → x i ⬝ᵥ κ ≤ 0) :
    ∃ θ, IsBest F g rows x θ := by
  obtain ⟨i, hi⟩ := hex
  refine best_of_three h hr (fun κ hκ => ?_) ⟨i, hi.starts.1, hi.starts.2, Or.inr (hw i)⟩ h3
  by_contra hn
  push Not at hn
  refine hno ⟨κ, hκ, fun j ⟨e, he⟩ => ?_, fun j hl ⟨s, hs⟩ => ?_⟩
  · by_contra hp; exact (hn j).2 (not_le.1 hp) (hw j) e he
  · by_contra hp; exact (hn j).1 (not_le.1 hp) hl s hs

/-- **Corollary 3** of truncated_regressions.rst. No unit has a window, the covariates have full rank, and some row is an exact failure. There is a best answer exactly if no rule
explains every row and no mix of the covariates is as in Theorem 6 (b). -/
theorem regression_best_iff_no_windows (h : Tame F g ψ) (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hw : ∀ i, (rows i).l = ⊥ ∧ (rows i).r = ⊤) (hrank : LawFullRank x)
    (hex : ∃ i, Exact (rows i)) : (∃ θ, IsBest F g rows x θ) ↔ (¬∃ γ, RuleExplains rows x γ) ∧ ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0 := by
  refine ⟨fun hb => ⟨fun ⟨γ, hγ⟩ => (no_limit_if_rule h.toPeaked hr hγ hex).2 hb, fun ⟨κ, a, b⟩ => none_if_one_way h.toLogConcaveLaw h.strict hr hsay a b hb⟩, fun ⟨h3, hno⟩ => ?_⟩
  obtain ⟨i, hi⟩ := hex
  exact best_of_three h hr (held_of_no_way hr hw hrank hno) ⟨i, hi.starts.1, hi.starts.2, Or.inl (hw i).1⟩ h3

/-! ## The shape held -/

/-- The best answers with the shape held at `b`. -/
def IsBestAt (F g : ℝ → ℝ) (rows : ι → LineRow) (x : ι → Fin p → ℝ) (b : ℝ) (k : Fin p → ℝ) : Prop := ∀ k', lawLik F g rows x (k', b) ≤ lawLik F g rows x (k, b)

lemma level_compact_held (h : Tame F g ψ) (hr : ∀ i, (rows i).Legal) (h1 : Held rows x) {b : ℝ} (hb : 0 < b) (c : ℝ) :
    IsCompact {k : Fin p → ℝ | c ≤ lawLik F g rows x (k, b)} := by
  rw [isCompact_iff_ultrafilter_le_nhds]
  intro U hU
  have mem : ∀ᶠ k in (U : Filter (Fin p → ℝ)), c ≤ lawLik F g rows x (k, b) := le_principal_iff.1 hU
  have cont : ∀ k, ContinuousAt (fun k : Fin p → ℝ => lawLik F g rows x (k, b)) k := fun k =>
    ContinuousAt.comp (f := fun k : Fin p → ℝ => (k, b)) (lawLik_continuousAt h.toLogConcaveLaw hr hb) (by fun_prop)
  set V : Ultrafilter ((Fin p → ℝ) × ℝ) := U.map fun k => (k, b) with hV
  rcases limit_or_far V with ⟨θ0, h0⟩ | ⟨far, d, hd, hlim⟩
  · have t : Tendsto (fun k : Fin p → ℝ => (k, b)) U (𝓝 θ0) := h0
    have t1 : (U : Filter (Fin p → ℝ)) ≤ 𝓝 θ0.1 := (continuous_fst.tendsto θ0).comp t
    exact ⟨θ0.1, ge_of_tendsto ((cont θ0.1).tendsto.mono_left t1) mem, t1⟩
  · exfalso
    have far' : Tendsto (fun k : Fin p → ℝ => ‖(k, b)‖) U atTop := far
    have hlim' : Tendsto (fun k : Fin p → ℝ => ‖(k, b)‖⁻¹ • (k, b)) U (𝓝 d) := hlim
    have d0 : d.2 = 0 := by
      have a := (continuous_snd.tendsto d).comp hlim'
      have b' : Tendsto (fun k : Fin p → ℝ => ‖(k, b)‖⁻¹ * b) U (𝓝 (0 * b)) := (tendsto_inv_atTop_zero.comp far').mul_const b
      rw [zero_mul] at b'
      exact tendsto_nhds_unique a b'
    have := falls_far h hr (U := (U : Filter (Fin p → ℝ))) (θ := fun k => (k, b)) (Eventually.of_forall fun _ => hb) far' hlim' (falls_sideways h1 d0 fun e0 => by simp [e0] at hd)
    obtain ⟨k, a, b'⟩ := ((this.eventually_lt_atBot c).and mem).exists
    exact absurd b' (not_le.2 a)

/-- **Theorem 8** of truncated_regressions.rst, for any of the three laws and with the shape held at any `b > 0` (for an Exponential `smallF` and `b = 1`): 1 of Theorem 7 alone is
enough for a best answer. -/
theorem held_best_of_one (h : Tame F g ψ) (hr : ∀ i, (rows i).Legal) (h1 : Held rows x) {b : ℝ} (hb : 0 < b) : ∃ k, IsBestAt F g rows x b k := by
  obtain ⟨k, -, hk⟩ := GeneralBest.exists_highest_of_bounded (J := (univ : Set (Fin p → ℝ))) (f := fun k => lawLik F g rows x (k, b))
    (level_compact_held h hr h1 hb (lawLik F g rows x (0, b))) (subset_univ _)
    (fun k _ => (ContinuousAt.comp (f := fun k : Fin p → ℝ => (k, b)) (lawLik_continuousAt h.toLogConcaveLaw hr hb) (by fun_prop)).continuousWithinAt) (x₀ := 0) (mem_univ _) fun k _ h2 => h2
  exact ⟨k, fun k' => hk k' (mem_univ _)⟩

/-- **Theorem 8**: there is none in the case of Theorem 6 (b), whatever the windows. -/
theorem held_none_if_one_way (h : Tame F g ψ) (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) {κ : Fin p → ℝ} (hκ : OneWay rows x κ) (hne : ∃ i, x i ⬝ᵥ κ ≠ 0) {b : ℝ} (hb : 0 < b) :
    ¬∃ k, IsBestAt F g rows x b k := by
  rintro ⟨k, best⟩
  have := rises_along h.toLogConcaveLaw h.strict hr hsay hκ hne k hb (zero_lt_one' ℝ)
  simp only [zero_smul, add_zero] at this
  exact absurd (best (k + (1 : ℝ) • κ)) (not_le.2 this)

/-- **Theorem 8**, its last sentence: without windows, and with full rank, there is a best answer exactly if no mix of the covariates is as in Theorem 6 (b). -/
theorem held_best_iff (h : Tame F g ψ) (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hw : ∀ i, (rows i).l = ⊥ ∧ (rows i).r = ⊤) (hrank : LawFullRank x) {b : ℝ} (hb : 0 < b) :
    (∃ k, IsBestAt F g rows x b k) ↔ ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0 :=
  ⟨fun hb' ⟨_, a, c⟩ => held_none_if_one_way h hr hsay a c hb hb', fun hno => held_best_of_one h hr (held_of_no_way hr hw hrank hno) hb⟩

end rows

#print axioms best_of_three
#print axioms best_iff_no_rule
#print axioms best_late_entry
#print axioms regression_best_iff_no_windows
#print axioms held_best_iff

end Surpyval.TruncatedRegressions
