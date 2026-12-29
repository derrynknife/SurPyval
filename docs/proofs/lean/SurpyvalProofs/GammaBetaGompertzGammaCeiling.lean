import SurpyvalProofs.GammaBetaGompertzSplit
import SurpyvalProofs.GammaBetaGompertzCeiling

/-!
# The ceiling of a Gamma, and when it has one peak

`docs/proofs/gamma_beta_gompertz.rst`, Theorem 11: the ends of the ceiling over the shape; and Theorem 7, case 1: a Gamma whose exact failures weigh at least as much as the other rows has one flat point at most.

The page's `k*` is the shape at which `s(k*) = m / n`. As `s` falls, `k ≤ k*` says `m ≤ n s(k)`, and `k ≥ k*` says `n s(k) ≤ m`; the theorems are written so, and `turning_shape` has the `k*` itself.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzGammaCeiling

open GammaDirectLaw GammaDirectScale GammaDirectDigamma GammaBetaGompertzSplit GammaBetaGompertzCeiling

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- The page's `G(k) = K(k) - n k`. -/
noncomputable def bendPart (n m k : ℝ) : ℝ := shapePart n m k - n * k

/-- Its slope, `n (log k - ψ(k)) - m / k`. -/
noncomputable def bendSlope (n m k : ℝ) : ℝ := n * (log k - psi k) - m / k

lemma hasDerivAt_bendPart (n m : ℝ) {k : ℝ} (hk : 0 < k) : HasDerivAt (bendPart n m) (bendSlope n m k) k := by
  refine ((hasDerivAt_shapePart n m hk).sub ((hasDerivAt_id k).const_mul n)).congr_deriv ?_
  unfold bendSlope; ring

lemma hasDerivAt_bendSlope (n m : ℝ) {k : ℝ} (hk : 0 < k) : HasDerivAt (bendSlope n m) ((m - n * spread k) / k ^ 2) k := by
  refine ((hasDerivAt_shapeSlope n m hk).sub_const n).congr_of_eventuallyEq (Eventually.of_forall fun x => ?_)
  unfold bendSlope; ring

/-- `s` lies between a half and one. -/
lemma spread_between {k : ℝ} (hk : 0 < k) : 1 / 2 < spread k ∧ spread k < 1 := by
  constructor
  · have h1 : spread (k + 1) < spread k := gamma_spread_falls (mem_Ioi.2 hk) (mem_Ioi.2 (by linarith)) (by linarith)
    refine lt_of_le_of_lt (le_of_tendsto gamma_spread_at_infinity ?_) h1
    filter_upwards [eventually_gt_atTop (k + 1)] with x hx
    exact (gamma_spread_falls (mem_Ioi.2 (by linarith)) (mem_Ioi.2 (by linarith)) hx).le
  · have h1 : spread k < spread (k / 2) := gamma_spread_falls (mem_Ioi.2 (by linarith)) (mem_Ioi.2 hk) (by linarith)
    refine lt_of_lt_of_le h1 (ge_of_tendsto gamma_spread_at_zero ?_)
    filter_upwards [Ioo_mem_nhdsGT (show 0 < k / 2 by linarith)] with x hx
    exact (gamma_spread_falls (mem_Ioi.2 hx.1) (mem_Ioi.2 (by linarith)) hx.2).le

lemma continuousOn_spread : ContinuousOn spread (Ioi 0) := fun _ hk => (hasDerivAt_spread hk).continuousAt.continuousWithinAt

/-- The page's `k*`. For `n / 2 < m < n` there is one shape with `s(k*) = m / n`; up to it `m ≤ n s(k)` and from it on `n s(k) ≤ m`. For `m ≤ n / 2` the first holds at every shape (`k* = ∞`), and for `m = n` the second (`k* = 0`). -/
theorem turning_shape {n m : ℝ} (hn : 0 < n) :
    (n / 2 < m → m < n → ∃ K, 0 < K ∧ spread K = m / n) ∧ (∀ K, 0 < K → spread K = m / n → ∀ k, 0 < k → (k ≤ K ↔ m ≤ n * spread k) ∧ (K ≤ k ↔ n * spread k ≤ m)) ∧
      (m ≤ n / 2 → ∀ k, 0 < k → m < n * spread k) ∧ (m = n → ∀ k, 0 < k → n * spread k < m) := by
  refine ⟨fun h1 h2 => ?_, fun K hK e k hk => ?_, fun h k hk => ?_, fun h k hk => ?_⟩
  · have g1 : 1 / 2 < m / n := by rw [lt_div_iff₀ hn]; linarith
    have g2 : m / n < 1 := by rw [div_lt_one hn]; exact h2
    obtain ⟨a, ha, ha0⟩ := ((gamma_spread_at_zero.eventually (lt_mem_nhds g2)).and self_mem_nhdsWithin).exists
    obtain ⟨b, hb, hb0⟩ := ((gamma_spread_at_infinity.eventually (gt_mem_nhds g1)).and (eventually_gt_atTop 0)).exists
    obtain ⟨K, hK, e⟩ := isPreconnected_Ioi.intermediate_value (mem_Ioi.2 hb0) ha0 continuousOn_spread ⟨hb.le, ha.le⟩
    exact ⟨K, hK, e⟩
  · have e' : m = n * spread K := by rw [e]; field_simp
    have h1 := gamma_spread_falls.le_iff_ge (mem_Ioi.2 hK) (mem_Ioi.2 hk)
    have h2 := gamma_spread_falls.le_iff_ge (mem_Ioi.2 hk) (mem_Ioi.2 hK)
    rw [e', mul_le_mul_iff_right₀ hn, mul_le_mul_iff_right₀ hn]
    exact ⟨h1.symm, h2.symm⟩
  · have := mul_lt_mul_of_pos_left (spread_between hk).1 hn; linarith
  · have := mul_lt_mul_of_pos_left (spread_between hk).2 hn; linarith

/-- The shapes up to `k*`, and those from it on, are intervals. -/
lemma region_before {n m : ℝ} (hn : 0 ≤ n) {j k : ℝ} (hj : 0 < j) (hjk : j ≤ k) (h : m ≤ n * spread k) : m ≤ n * spread j :=
  h.trans (mul_le_mul_of_nonneg_left (gamma_spread_falls.antitoneOn (mem_Ioi.2 hj) (mem_Ioi.2 (hj.trans_le hjk)) hjk) hn)

lemma region_beyond {n m : ℝ} (hn : 0 ≤ n) {j k : ℝ} (hj : 0 < j) (hjk : j ≤ k) (h : n * spread j ≤ m) : n * spread k ≤ m :=
  (mul_le_mul_of_nonneg_left (gamma_spread_falls.antitoneOn (mem_Ioi.2 hj) (mem_Ioi.2 (hj.trans_le hjk)) hjk) hn).trans h

lemma convex_before (n m : ℝ) (hn : 0 ≤ n) : Convex ℝ {k : ℝ | 0 < k ∧ m ≤ n * spread k} := by
  refine OrdConnected.convex ⟨fun a ha b hb c hc => ⟨ha.1.trans_le hc.1, region_before hn (ha.1.trans_le hc.1) hc.2 hb.2⟩⟩

lemma convex_beyond (n m : ℝ) (hn : 0 ≤ n) : Convex ℝ {k : ℝ | 0 < k ∧ n * spread k ≤ m} := by
  refine OrdConnected.convex ⟨fun a ha b hb c hc => ⟨ha.1.trans_le hc.1, region_beyond hn ha.1 hc.1 ha.2⟩⟩

/-- `K` bends down up to `k*`. -/
lemma shapePart_concave {n m : ℝ} (hn : 0 ≤ n) : ConcaveOn ℝ {k : ℝ | 0 < k ∧ m ≤ n * spread k} (shapePart n m) :=
  GeneralBest.concaveOn_of_derivs (convex_before n m hn) fun k hk => ⟨hasDerivAt_shapePart n m hk.1, hasDerivAt_shapeSlope n m hk.1, div_nonpos_of_nonpos_of_nonneg (by linarith [hk.2]) (sq_nonneg _)⟩

/-- From `k*` on `G` bends up. -/
lemma bendPart_convex {n m : ℝ} (hn : 0 ≤ n) : ConvexOn ℝ {k : ℝ | 0 < k ∧ n * spread k ≤ m} (bendPart n m) := by
  rw [← neg_concaveOn_iff]
  refine GeneralBest.concaveOn_of_derivs (f' := -bendSlope n m) (f'' := fun k => -((m - n * spread k) / k ^ 2)) (convex_beyond n m hn) fun k hk => ⟨(hasDerivAt_bendPart n m hk.1).neg, (hasDerivAt_bendSlope n m hk.1).neg, ?_⟩
  have : 0 ≤ (m - n * spread k) / k ^ 2 := div_nonneg (by linarith [hk.2]) (sq_nonneg _)
  linarith

/-- The slope of `G` goes to 0. -/
lemma bendSlope_at_infinity (n m : ℝ) : Tendsto (bendSlope n m) atTop (𝓝 0) := by
  have h1 : Tendsto (fun k : ℝ => 1 / k) atTop (𝓝 0) := by simpa using tendsto_inv_atTop_zero (𝕜 := ℝ)
  have h2 : Tendsto (fun k => log k - psi k) atTop (𝓝 0) := by
    refine squeeze_zero' ?_ ?_ h1
    · filter_upwards [eventually_gt_atTop 0] with k hk; linarith [psi_le_log hk]
    · filter_upwards [eventually_gt_atTop 0] with k hk; linarith [log_le_psi_add hk]
  have := (h2.const_mul n).sub (h1.const_mul m)
  simp only [mul_zero, sub_zero] at this
  refine this.congr fun k => ?_
  unfold bendSlope; ring

/-- From `k*` on `G` falls. -/
lemma bendPart_falls {n m : ℝ} (hn : 0 ≤ n) : AntitoneOn (bendPart n m) {k : ℝ | 0 < k ∧ n * spread k ≤ m} := by
  have mono : MonotoneOn (bendSlope n m) {k : ℝ | 0 < k ∧ n * spread k ≤ m} := by
    refine monotoneOn_of_deriv_nonneg (convex_beyond n m hn) (fun k hk => (hasDerivAt_bendSlope n m hk.1).continuousAt.continuousWithinAt) (fun k hk => (hasDerivAt_bendSlope n m (interior_subset hk).1).differentiableAt.differentiableWithinAt) fun k hk => ?_
    have hk' := interior_subset hk
    rw [(hasDerivAt_bendSlope n m hk'.1).deriv]
    exact div_nonneg (by linarith [hk'.2]) (sq_nonneg _)
  refine antitoneOn_of_deriv_nonpos (convex_beyond n m hn) (fun k hk => (hasDerivAt_bendPart n m hk.1).continuousAt.continuousWithinAt) (fun k hk => (hasDerivAt_bendPart n m (interior_subset hk).1).differentiableAt.differentiableWithinAt) fun k hk => ?_
  have hk' := interior_subset hk
  rw [(hasDerivAt_bendPart n m hk'.1).deriv]
  refine ge_of_tendsto (bendSlope_at_infinity n m) ?_
  filter_upwards [eventually_ge_atTop k] with j hj
  exact mono hk' ⟨hk'.1.trans_le hj, region_beyond hn hk'.1 hj hk'.2⟩ hj

/-- `G` goes to 0 at the shape 0 when every row is a range. -/
lemma bendPart_at_zero (n : ℝ) : Tendsto (bendPart n n) (𝓝[>] 0) (𝓝 0) := by
  have h1 : Tendsto (fun k => log (Gamma (k + 1))) (𝓝 0) (𝓝 0) := by
    have := (hasDerivAt_logGamma (k := 0 + 1) (by norm_num)).continuousAt.comp (f := fun k : ℝ => k + 1) (by fun_prop : ContinuousAt (fun k : ℝ => k + 1) 0)
    have h2 := this.tendsto
    simpa [Function.comp_def] using h2
  have h2 : Tendsto (fun k => n * (k * log k - log (Gamma (k + 1))) - n * k) (𝓝 0) (𝓝 0) := by
    have := (((continuous_mul_log.tendsto 0).sub h1).const_mul n).sub ((continuous_id.tendsto (0 : ℝ)).const_mul n)
    simpa using this
  refine (h2.mono_left nhdsWithin_le_nhds).congr' ?_
  filter_upwards [self_mem_nhdsWithin] with k hk
  have hk : 0 < k := hk
  rw [Gamma_add_one hk.ne', log_mul hk.ne' (Gamma_pos_of_pos hk).ne']
  unfold bendPart shapePart; ring

/-! ## Theorem 11 -/

variable {rows : List (Row × (E →ₗ[ℝ] ℝ))}

lemma weight_nonneg (h : ∀ d ∈ rows, d.1.Plain) : 0 ≤ allWeight rows := List.sum_nonneg fun w hw => by
  obtain ⟨d, hd, rfl⟩ := List.mem_map.1 hw; exact (h d hd).1.1.le

/-- `Q` with the term `n k`. -/
noncomputable def restTilt (rows : List (Row × (E →ₗ[ℝ] ℝ))) (p : ℝ × E) : ℝ := restPart rows p + allWeight rows * p.1

/-- **Theorem 11** of gamma_beta_gompertz.rst, its split: `L = Q + G` with `G(k) = K(k) - n k` a function of the shape alone and `Q` concave for `k > 0` and every `u = k c`, so that Theorem 10 holds. Up to `k*` (`m ≤ n s(k)`) `L` itself is concave, in `(k, u)`, and so is its best over `u`; from `k*` on (`n s(k) ≤ m`) `G`
is convex and falls. Rows of any kind, none seen late, with covariates on the log of the life or without (`covLogLik_plain`). -/
theorem gamma_ceiling_split (h : ∀ d ∈ rows, d.1.Plain) :
    (∀ k u, 0 < k → covLogLik rows k u = restTilt rows (k, u) + bendPart (allWeight rows) (rangeWeight rows) k) ∧ ConcaveOn ℝ {p : ℝ × E | 0 < p.1} (restTilt rows) ∧
      ConcaveOn ℝ {p : ℝ × E | 0 < p.1 ∧ rangeWeight rows ≤ allWeight rows * spread p.1} (fun p => covLogLik rows p.1 p.2) ∧
      ((∀ k, BddAbove ((fun u => covLogLik rows k u) '' {u | (k, u) ∈ {p : ℝ × E | 0 < p.1 ∧ rangeWeight rows ≤ allWeight rows * spread p.1}})) →
        ConcaveOn ℝ {k | 0 < k ∧ rangeWeight rows ≤ allWeight rows * spread k} (best {p : ℝ × E | 0 < p.1 ∧ rangeWeight rows ≤ allWeight rows * spread p.1} fun p => covLogLik rows p.1 p.2)) ∧
      ConvexOn ℝ {k | 0 < k ∧ allWeight rows * spread k ≤ rangeWeight rows} (bendPart (allWeight rows) (rangeWeight rows)) ∧
      AntitoneOn (bendPart (allWeight rows) (rangeWeight rows)) {k | 0 < k ∧ allWeight rows * spread k ≤ rangeWeight rows} := by
  obtain ⟨split, conc, -⟩ := gamma_split h
  have hn := weight_nonneg h
  have joint : ConcaveOn ℝ {p : ℝ × E | 0 < p.1 ∧ rangeWeight rows ≤ allWeight rows * spread p.1} (fun p => covLogLik rows p.1 p.2) := by
    have hC : Convex ℝ {p : ℝ × E | 0 < p.1 ∧ rangeWeight rows ≤ allWeight rows * spread p.1} := (convex_before _ _ hn).linear_preimage (LinearMap.fst ℝ ℝ E)
    have h1 := (conc.subset (show {p : ℝ × E | 0 < p.1 ∧ rangeWeight rows ≤ allWeight rows * spread p.1} ⊆ _ from fun p hp => hp.1) hC).add ((shapePart_concave (m := rangeWeight rows) hn).comp_linearMap (LinearMap.fst ℝ ℝ E))
    exact h1.congr fun p hp => (split p.1 p.2 hp.1).symm
  refine ⟨fun k u hk => ?_, ?_, joint, fun hb => ?_, bendPart_convex hn, bendPart_falls hn⟩
  · rw [split k u hk]; unfold restTilt bendPart; ring
  · refine conc.add ⟨conc.1, fun x _ y _ a b _ _ _ => le_of_eq ?_⟩
    simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul]; ring
  · have := best_concave joint hb
    refine this.subset (fun k hk => ⟨(k, 0), hk, rfl⟩) (convex_before _ _ hn)

/-- **Theorem 11 (1)** of gamma_beta_gompertz.rst: before the first shape `k₁`. If `k₂ ≤ k*` and `hi₁ ≤ lo₂`, nothing there is above `hi₁`. If every row is a range (`m = n`), nothing there is above the higher of `hi₁` and the height at the shape 0 of the line through `hi₁ - G(k₁)` and `lo₂ - G(k₂)`. -/
theorem gamma_before_first (h : ∀ d ∈ rows, d.1.Plain) {k1 k2 hi1 lo2 : ℝ} (h1 : 0 < k1) (h12 : k1 < k2) (hhi : ∀ u, covLogLik rows k1 u ≤ hi1) (hlo : ∀ η > 0, ∃ u, lo2 - η < covLogLik rows k2 u) :
    (rangeWeight rows ≤ allWeight rows * spread k2 → hi1 ≤ lo2 → ∀ k u, 0 < k → k ≤ k1 → covLogLik rows k u ≤ hi1) ∧
      (rangeWeight rows = allWeight rows → ∀ k u, 0 < k → k ≤ k1 →
        covLogLik rows k u ≤ max hi1 (line k2 (lo2 - bendPart (allWeight rows) (rangeWeight rows) k2) k1 (hi1 - bendPart (allWeight rows) (rangeWeight rows) k1) 0)) := by
  obtain ⟨split, conc, joint, -, conv, -⟩ := gamma_ceiling_split h
  have hn := weight_nonneg h
  have h2 : 0 < k2 := h1.trans h12
  constructor
  · intro hk2 hle k u hk hkk
    have reg : ∀ j, 0 < j → j ≤ k2 → rangeWeight rows ≤ allWeight rows * spread j := fun j hj hjk => region_before hn hj hjk hk2
    have := below_line (G := fun _ => 0) joint (a := k2) (b := k1) (lo := lo2) (hi := hi1) (fun η hη => by obtain ⟨u, hu⟩ := hlo η hη; exact ⟨u, ⟨h2, hk2⟩, by simpa using hu⟩) (fun u hu => by simpa using hhi u)
      (s := k) (u := u) ⟨hk, reg k hk (hkk.trans h12.le)⟩ (.inr ⟨hkk, h12⟩)
    refine this.trans ?_
    simp only [line, sub_zero]
    have a1 : (hi1 - lo2) / (k1 - k2) * (k - k2) = (hi1 - lo2) + (lo2 - hi1) / (k2 - k1) * (k - k1) := by
      have : k1 - k2 ≠ 0 := by linarith
      have : k2 - k1 ≠ 0 := by linarith
      field_simp; ring
    rw [a1]
    have := mul_nonpos_of_nonneg_of_nonpos (div_nonneg (sub_nonneg.2 hle) (sub_nonneg.2 h12.le)) (sub_nonpos.2 hkk)
    linarith
  · intro hmn k u hk hkk
    set G := bendPart (allWeight rows) (rangeWeight rows) with hG
    set l := line k2 (lo2 - G k2) k1 (hi1 - G k1) with hl
    have all : ∀ j, 0 < j → allWeight rows * spread j ≤ rangeWeight rows := fun j hj => by
      rw [hmn]; have := mul_le_mul_of_nonneg_left (spread_between hj).2.le hn; linarith
    have b1 : restTilt rows (k, u) ≤ l k := below_line conc (fun η hη => by obtain ⟨u, hu⟩ := hlo η hη; exact ⟨u, h2, by rw [← split k2 u h2]; exact hu⟩) (fun u hu => by rw [← split k1 u h1]; exact hhi u) (u := u) hk (.inr ⟨hkk, h12⟩)
    rw [split k u hk]
    have b2 : ∀ ε ∈ Ioo 0 k, l k + G k ≤ max (l ε + G ε) (l k1 + G k1) := fun ε hε => by
      have hc : ConvexOn ℝ (Icc ε k1) fun x => l x + G x := by
        refine ConvexOn.add ⟨convex_Icc _ _, fun x _ y _ a b _ _ hab => le_of_eq ?_⟩ (conv.subset (fun x hx => ⟨hε.1.trans_le hx.1, all x (hε.1.trans_le hx.1)⟩) (convex_Icc _ _))
        obtain rfl : b = 1 - a := by linarith
        simp only [hl, line, smul_eq_mul]; ring
      exact hc.le_max_of_mem_Icc (left_mem_Icc.2 (hε.2.le.trans hkk)) (right_mem_Icc.2 (hε.2.le.trans hkk)) ⟨hε.2.le, hkk⟩
    have e1 : l k1 + G k1 = hi1 := by
      have : k1 - k2 ≠ 0 := by linarith
      simp only [hl, line]; field_simp; ring
    have lim : Tendsto (fun ε => max (l ε + G ε) (l k1 + G k1)) (𝓝[>] 0) (𝓝 (max (l 0 + 0) (l k1 + G k1))) := by
      refine Tendsto.max (Tendsto.add ?_ ?_) tendsto_const_nhds
      · have : Continuous l := by simp only [hl]; unfold line; fun_prop
        exact (this.tendsto 0).mono_left nhdsWithin_le_nhds
      · rw [hG, hmn]; exact bendPart_at_zero _
    have b3 := ge_of_tendsto lim (by filter_upwards [Ioo_mem_nhdsGT hk] with ε hε using b2 ε hε)
    rw [e1, add_zero, max_comm] at b3
    linarith

/-- **Theorem 11 (2)** of gamma_beta_gompertz.rst: beyond the last shape `k_J`. If `k_J ≥ k*` and `hi_J - G(k_J) ≤ lo_{J-1} - G(k_{J-1})`, nothing there is above `hi_J`. If `k* = ∞` (`m ≤ n / 2`) and `hi_J ≤ lo_{J-1}`, too. -/
theorem gamma_beyond_last (h : ∀ d ∈ rows, d.1.Plain) {k0 k1 hi1 lo0 : ℝ} (h0 : 0 < k0) (h01 : k0 < k1) (hhi : ∀ u, covLogLik rows k1 u ≤ hi1) (hlo : ∀ η > 0, ∃ u, lo0 - η < covLogLik rows k0 u) :
    (allWeight rows * spread k1 ≤ rangeWeight rows → hi1 - bendPart (allWeight rows) (rangeWeight rows) k1 ≤ lo0 - bendPart (allWeight rows) (rangeWeight rows) k0 → ∀ k u, k1 ≤ k → covLogLik rows k u ≤ hi1) ∧
      (rangeWeight rows ≤ allWeight rows / 2 → hi1 ≤ lo0 → ∀ k u, k1 ≤ k → covLogLik rows k u ≤ hi1) := by
  obtain ⟨split, conc, joint, -, -, falls⟩ := gamma_ceiling_split h
  have hn := weight_nonneg h
  have h1 : 0 < k1 := h0.trans h01
  have down : ∀ {A B : ℝ}, B ≤ A → ∀ k, k1 ≤ k → line k0 A k1 B k ≤ B := fun {A B} hAB k hk => by
    have hne : k1 - k0 ≠ 0 := by linarith
    have e : line k0 A k1 B k = B + (B - A) / (k1 - k0) * (k - k1) := by unfold line; field_simp; ring
    rw [e]
    have := mul_nonpos_of_nonpos_of_nonneg (div_nonpos_of_nonpos_of_nonneg (sub_nonpos.2 hAB) (sub_nonneg.2 h01.le)) (sub_nonneg.2 hk)
    linarith
  constructor
  · intro hk1 hle k u hk
    have hk0 : 0 < k := h1.trans_le hk
    have b1 := below_line conc (fun η hη => by obtain ⟨u, hu⟩ := hlo η hη; exact ⟨u, h0, by rw [← split k0 u h0]; exact hu⟩) (fun u hu => by rw [← split k1 u h1]; exact hhi u) (s := k) (u := u) hk0 (.inl ⟨h01, hk⟩)
    have b2 := down hle k hk
    have b3 := falls ⟨h1, hk1⟩ ⟨hk0, region_beyond hn h1 hk hk1⟩ hk
    rw [split k u hk0]; linarith
  · intro hmn hle k u hk
    have all : ∀ j, 0 < j → rangeWeight rows ≤ allWeight rows * spread j := fun j hj => by
      have := mul_le_mul_of_nonneg_left (spread_between hj).1.le hn; linarith
    have := below_line (G := fun _ => 0) joint (a := k0) (b := k1) (lo := lo0) (hi := hi1) (fun η hη => by obtain ⟨u, hu⟩ := hlo η hη; exact ⟨u, ⟨h0, all k0 h0⟩, by simpa using hu⟩) (fun u hu => by simpa using hhi u)
      (s := k) (u := u) ⟨h1.trans_le hk, all k (h1.trans_le hk)⟩ (.inl ⟨h01, hk⟩)
    simp only [sub_zero] at this
    exact this.trans (down hle k hk)

/-! ## Theorem 7, case 1 -/

/-- **Theorem 7, case 1** of gamma_beta_gompertz.rst: a Gamma whose exact failures weigh at least as much as the other rows. Where the slope of the log-likelihood is zero in both parameters, every other Gamma has a lower one: there is no more than one such point, and it is the best answer. -/
theorem gamma_one_flat {rows : List Row} (h : ∀ row ∈ rows, row.Plain) (hf : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (hw : (rows.map fun row => row.n * range row).sum ≤ (rows.map fun row => row.n * (1 - range row)).sum) {k r : ℝ} (hk : 0 < k) (hr : 0 < r)
    (flat : HasFDerivAt (fun p : ℝ × ℝ => gammaLogLik rows p.1 p.2) (0 : ℝ × ℝ →L[ℝ] ℝ) (k, r)) {k' r' : ℝ} (hk' : 0 < k') (hr' : 0 < r') (hne : (k', r') ≠ (k, r)) : gammaLogLik rows k' r' < gammaLogLik rows k r := by
  set data : List (Row × (ℝ →ₗ[ℝ] ℝ)) := rows.map fun row => (row, (LinearMap.id : ℝ →ₗ[ℝ] ℝ)) with hdata
  have hp : ∀ d ∈ data, d.1.Plain := fun d hd => by obtain ⟨row, hrow, rfl⟩ := List.mem_map.1 hd; exact h row hrow
  obtain ⟨split, -, -⟩ := gamma_split hp
  have hn := weight_nonneg hp
  have eW : allWeight data = (rows.map fun row => row.n).sum := by simp only [allWeight, hdata, List.map_map]; rfl
  have eR : rangeWeight data = (rows.map fun row => row.n * range row).sum := by simp only [rangeWeight, hdata, List.map_map]; rfl
  have half : rangeWeight data ≤ allWeight data / 2 := by
    have e : (rows.map fun row => row.n * (1 - range row)).sum = allWeight data - rangeWeight data := by
      have h1 := List.sum_map_add (l := rows) (f := fun row => row.n * (1 - range row)) (g := fun row => row.n * range row)
      have h2 : (rows.map fun row => row.n * (1 - range row) + row.n * range row) = rows.map fun row => row.n := List.map_congr_left fun row _ => by ring
      rw [h2] at h1; rw [eW, eR, h1]; ring
    rw [e, ← eR] at hw; linarith
  have npos : 0 < allWeight data := by
    obtain ⟨row, hrow, -⟩ := hf
    rw [eW]; exact List.sum_pos _ (fun w hw => by obtain ⟨d, hd, rfl⟩ := List.mem_map.1 hw; exact (h d hd).1.1) (by simpa using List.ne_nil_of_mem hrow)
  have eL : ∀ k u, covLogLik data k u = gammaLogLik rows k (k * exp (u / k)) := covLogLik_plain rows
  -- `Q` is strictly concave in `u`, and `K` in `k`
  have strict : StrictConcaveOn ℝ {p : ℝ × ℝ | 0 < p.1} fun p => covLogLik data p.1 p.2 := by
    have hC : Convex ℝ {p : ℝ × ℝ | 0 < p.1} := (convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.fst ℝ ℝ ℝ)
    refine ⟨hC, fun p hp' q hq hpq a b ha hb hab => ?_⟩
    have hp0 : 0 < p.1 := hp'
    have hq0 : 0 < q.1 := hq
    have hm0 : 0 < (a • p + b • q).1 := hC hp' hq ha.le hb.le hab
    have hQ := (restPart_concave hp).2 hp' hq ha.le hb.le hab
    have hKs : StrictConcaveOn ℝ (Ioi 0) (shapePart (allWeight data) (rangeWeight data)) := GeneralBest.strictConcaveOn_of_derivs (convex_Ioi 0) fun k hk => ⟨hasDerivAt_shapePart _ _ hk, hasDerivAt_shapeSlope _ _ hk, by
      have := (turning_shape (m := rangeWeight data) npos).2.2.1 half k hk
      exact div_neg_of_neg_of_pos (by linarith) (by have : 0 < k := hk; positivity)⟩
    simp only [split _ _ hp0, split _ _ hq0, split _ _ hm0, smul_eq_mul] at hQ ⊢
    by_cases hk1 : p.1 = q.1
    · have hu : p.2 ≠ q.2 := fun hu => hpq (Prod.ext hk1 hu)
      have e1 : (a • p + b • q).1 = q.1 := by simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul, hk1]; rw [← add_mul, hab, one_mul]
      have e2 : (a • p + b • q).2 = a * p.2 + b * q.2 := by simp
      have hs : a * restPart data p + b * restPart data q < restPart data (a • p + b • q) := by
        have term : ∀ d ∈ data, a * (d.1.n * rest d.1 p.1 (d.2 p.2)) + b * (d.1.n * rest d.1 q.1 (d.2 q.2)) ≤ d.1.n * rest d.1 (a • p + b • q).1 (d.2 (a • p + b • q).2) := fun d hd => by
          have h1 : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.1} fun p => rest d.1 p.1 (d.2 p.2) := (rest_concave (hp d hd)).comp_linearMap (LinearMap.prodMap LinearMap.id d.2)
          have h2 := mul_le_mul_of_nonneg_left (h1.2 hp' hq ha.le hb.le hab) (hp d hd).1.1.le
          simp only [smul_eq_mul] at h2; linarith
        obtain ⟨row, hrow, x, hx⟩ := hf
        have one : a * (row.n * rest row p.1 p.2) + b * (row.n * rest row q.1 q.2) < row.n * rest row (a • p + b • q).1 (a • p + b • q).2 := by
          have hx' : ∀ k v, rest row k v = expo k (k * log x + v) - log x := fun k v => by unfold rest; rw [hx]
          rw [hx', hx', hx', e1, e2, hk1]
          have h2 := (persp_convex hq0 hq0 (q.1 * log x + p.2) (q.1 * log x + q.2) ha hb).2 (fun hc => hu (by
            have := (div_left_inj₀ hq0.ne').1 hc; linarith))
          have e3 : a * q.1 + b * q.1 = q.1 := by rw [← add_mul, hab, one_mul]
          have e4 : a * (q.1 * log x + p.2) + b * (q.1 * log x + q.2) = q.1 * log x + (a * p.2 + b * q.2) := by linear_combination (q.1 * log x) * hab
          rw [e3, e4] at h2
          have h3 := mul_lt_mul_of_pos_left h2 (h row hrow).1.1
          have e5 : a * log x + b * log x = log x := by rw [← add_mul, hab, one_mul]
          unfold expo
          nlinarith [h3, e4, e5]
        have hmem : (row, (LinearMap.id : ℝ →ₗ[ℝ] ℝ)) ∈ data := List.mem_map.2 ⟨row, hrow, rfl⟩
        have := List.sum_lt_sum (l := data) (fun d => a * (d.1.n * rest d.1 p.1 (d.2 p.2)) + b * (d.1.n * rest d.1 q.1 (d.2 q.2))) (fun d => d.1.n * rest d.1 (a • p + b • q).1 (d.2 (a • p + b • q).2)) term ⟨_, hmem, one⟩
        rw [List.sum_map_add, List.sum_map_mul_left, List.sum_map_mul_left] at this
        exact this
      have e3 : a * shapePart (allWeight data) (rangeWeight data) p.1 + b * shapePart (allWeight data) (rangeWeight data) q.1 = shapePart (allWeight data) (rangeWeight data) (a • p + b • q).1 := by rw [e1, hk1, ← add_mul, hab, one_mul]
      linarith
    · have h2 := hKs.2 (mem_Ioi.2 hp0) (mem_Ioi.2 hq0) hk1 ha hb hab
      simp only [smul_eq_mul] at h2
      have h3 : a * shapePart (allWeight data) (rangeWeight data) p.1 + b * shapePart (allWeight data) (rangeWeight data) q.1 < shapePart (allWeight data) (rangeWeight data) (a • p + b • q).1 := by
        rw [show (a • p + b • q).1 = a * p.1 + b * q.1 by simp]; exact h2
      linarith
  -- the flat point in `(k, u)`
  set u := k * log (r / k) with hu
  have back : k * exp (u / k) = r := rate_onto hk hr
  have top : Highest (fun p : ℝ × ℝ => covLogLik data p.1 p.2) {p : ℝ × ℝ | 0 < p.1} (k, u) := by
    refine GeneralBest.highest_of_flat strict.concaveOn hk fun y _ => ?_
    have h1 : HasDerivAt (fun t : ℝ => (k + t * (y.1 - k), (k + t * (y.1 - k)) * exp ((u + t * (y.2 - u)) / (k + t * (y.1 - k))))) ((y.1 - k), deriv (fun t : ℝ => (k + t * (y.1 - k)) * exp ((u + t * (y.2 - u)) / (k + t * (y.1 - k)))) 0) 0 := by
      have a1 : HasDerivAt (fun t : ℝ => k + t * (y.1 - k)) (y.1 - k) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (y.1 - k)).const_add k
      refine a1.prodMk ?_
      have : DifferentiableAt ℝ (fun t : ℝ => (k + t * (y.1 - k)) * exp ((u + t * (y.2 - u)) / (k + t * (y.1 - k)))) 0 := by
        have : k + 0 * (y.1 - k) ≠ 0 := by simpa using hk.ne'
        fun_prop (disch := assumption)
      exact this.hasDerivAt
    have e0 : ((k + 0 * (y.1 - k), (k + 0 * (y.1 - k)) * exp ((u + 0 * (y.2 - u)) / (k + 0 * (y.1 - k)))) : ℝ × ℝ) = (k, r) := by simp only [zero_mul, add_zero, back]
    have h2 := HasFDerivAt.comp_hasDerivAt (0 : ℝ) (by rw [e0]; exact flat) h1
    refine (h2.congr_deriv (show _ = (0 : ℝ) from rfl)).congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)
    simp [eL, Function.comp]
  have h1 := GeneralBest.highest_lt strict top (y := (k', k' * log (r' / k'))) hk' fun hc => hne (by
    have c1 : k' = k := congrArg Prod.fst hc
    have c2 : k' * log (r' / k') = u := congrArg Prod.snd hc
    rw [← rate_onto hk' hr', c2, c1, back])
  simp only [eL] at h1
  rwa [rate_onto hk' hr', back] at h1

end Surpyval.GammaBetaGompertzGammaCeiling

#print axioms Surpyval.GammaBetaGompertzGammaCeiling.turning_shape
#print axioms Surpyval.GammaBetaGompertzGammaCeiling.gamma_ceiling_split
#print axioms Surpyval.GammaBetaGompertzGammaCeiling.gamma_before_first
#print axioms Surpyval.GammaBetaGompertzGammaCeiling.gamma_beyond_last
#print axioms Surpyval.GammaBetaGompertzGammaCeiling.gamma_one_flat
