import Mathlib

/-!
# Edges and climbs

**Lemmas 1 and 2** of `docs/proofs/counts.rst`, for any function `f` on a set `U` of parameters. `f` may be a log-likelihood with the value `⊥` or a likelihood.

* `Edges f U E`: every sequence in `U` has a part along which either the parameters tend to a point of `U`, or `f` tends to a number of `E`; and every number of `E` is such a limit. (`E` holds the values at the page's edge laws.)
* `edges_best_iff`: then there is a best answer exactly if some point of `U` is at least as high as all of `E`.
* `Climb`: the climb of Theorem 4 of `Proofs That a Fit Has a Solution`: each step goes along the slope with any positive matrix in front, and is halved until it stays in `U` and the gain is a quarter of what the slope promises.
* `climb_gathers`, `climb_converges`: a climb that starts above all of `E` gathers only at points of `U` where the slope is 0, and converges if there is only one such point as high as the start.
-/

set_option linter.unusedSectionVars false

open Set Filter Topology

namespace Surpyval.CountsEdges

/-! ## Lemma 1 -/

section Edges

variable {X : Type*} [TopologicalSpace X] {f : X → EReal} {U : Set X} {E : Set EReal}

/-- What Lemma 1 asks for. -/
structure Edges (f : X → EReal) (U : Set X) (E : Set EReal) : Prop where
  part : ∀ x : ℕ → X, (∀ n, x n ∈ U) → ∃ φ : ℕ → ℕ, StrictMono φ ∧ ((∃ y ∈ U, Tendsto (x ∘ φ) atTop (𝓝 y)) ∨ ∃ L ∈ E, Tendsto (f ∘ x ∘ φ) atTop (𝓝 L))
  limit : ∀ L ∈ E, ∃ x : ℕ → X, (∀ n, x n ∈ U) ∧ Tendsto (f ∘ x) atTop (𝓝 L)

/-- **Lemma 1** of counts.rst. There is a best answer exactly if some member is at least as likely as every edge law. -/
theorem edges_best_iff (hf : ContinuousOn f U) (h : Edges f U E) : (∃ x ∈ U, ∀ y ∈ U, f y ≤ f x) ↔ ∃ x ∈ U, ∀ L ∈ E, L ≤ f x := by
  constructor
  · rintro ⟨x, hx, hm⟩
    refine ⟨x, hx, fun L hL => ?_⟩
    obtain ⟨y, hy, hlim⟩ := h.limit L hL
    exact le_of_tendsto' hlim fun n => hm _ (hy n)
  · rintro ⟨x, hx, hE⟩
    by_cases hbest : ∀ y ∈ U, f y ≤ f x
    · exact ⟨x, hx, hbest⟩
    push Not at hbest
    obtain ⟨z, hz, hzx⟩ := hbest
    obtain ⟨v, -, hv, hvS⟩ := exists_seq_tendsto_sSup (S := f '' U) ⟨_, x, hx, rfl⟩ (OrderTop.bddAbove _)
    choose p hpU hpv using hvS
    have hM : ∀ y ∈ U, f y ≤ sSup (f '' U) := fun y hy => le_sSup ⟨y, hy, rfl⟩
    have hlim : Tendsto (f ∘ p) atTop (𝓝 (sSup (f '' U))) := hv.congr fun n => (hpv n).symm
    obtain ⟨φ, hφ, h1 | h1⟩ := h.part p hpU
    · obtain ⟨y, hy, hlimy⟩ := h1
      refine ⟨y, hy, ?_⟩
      have h2 : Tendsto (f ∘ (p ∘ φ)) atTop (𝓝 (f y)) := (hf y hy).tendsto.comp (tendsto_nhdsWithin_iff.2 ⟨hlimy, Eventually.of_forall fun n => hpU _⟩)
      have h3 := tendsto_nhds_unique (hlim.comp hφ.tendsto_atTop) h2
      exact fun w hw => (hM w hw).trans h3.le
    · obtain ⟨L, hL, h2⟩ := h1
      have h3 := tendsto_nhds_unique (hlim.comp hφ.tendsto_atTop) h2
      exact absurd ((hM z hz).trans (h3.le.trans (hE L hL))) (not_le.2 hzx)

end Edges

/-! ## Lemma 2 -/

section Climbs

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V] {l : V → ℝ} {U : Set V} {E : Set EReal}

local notation "⟪" x ", " y "⟫" => inner ℝ x y

/-- The step of length `s` from `x` with the matrix `P` is taken: it stays in `U`, and the gain is at least a quarter of what the slope promises. -/
def Taken (l : V → ℝ) (U : Set V) (P : V →L[ℝ] V) (x : V) (s : ℝ) : Prop :=
  x + s • P (gradient l x) ∈ U ∧ l x + s / 4 * ⟪gradient l x, P (gradient l x)⟫ ≤ l (x + s • P (gradient l x))

/-- A climb in `U`, with symmetric matrices `P k` whose eigenvalues are between `lo` and `hi`: the step starts at 1 and is halved until it is taken. -/
structure Climb (l : V → ℝ) (U : Set V) (lo hi : ℝ) (P : ℕ → V →L[ℝ] V) (x : ℕ → V) : Prop where
  start : x 0 ∈ U
  lo_pos : 0 < lo
  symm : ∀ k v w, ⟪P k v, w⟫ = ⟪v, P k w⟫
  low : ∀ k v, lo * ‖v‖ ^ 2 ≤ ⟪v, P k v⟫
  high : ∀ k v, ⟪v, P k v⟫ ≤ hi * ‖v‖ ^ 2
  step : ∀ k, ∃ i : ℕ, x (k + 1) = x k + ((1:ℝ) / 2 ^ i) • P k (gradient l (x k)) ∧ Taken l U (P k) (x k) (1 / 2 ^ i) ∧ ∀ j < i, ¬Taken l U (P k) (x k) (1 / 2 ^ j)

variable {lo hi : ℝ} {P : ℕ → V →L[ℝ] V} {x : ℕ → V}

/-- A symmetric matrix with eigenvalues from `0` to `hi` makes no vector longer than `hi` times. -/
lemma norm_le_of_form {Q : V →L[ℝ] V} (hs : ∀ v w, ⟪Q v, w⟫ = ⟪v, Q w⟫) (h0 : ∀ v, 0 ≤ ⟪v, Q v⟫) (hh : ∀ v, ⟪v, Q v⟫ ≤ hi * ‖v‖ ^ 2) (v : V) : ‖Q v‖ ≤ hi * ‖v‖ := by
  rcases eq_or_ne (Q v) 0 with h | hq
  · rw [h, norm_zero]
    rcases eq_or_ne v 0 with rfl | hv
    · simp
    · have h1 : 0 < ‖v‖ := norm_pos_iff.2 hv
      have h2 : 0 ≤ hi * ‖v‖ ^ 2 := (h0 v).trans (hh v)
      have h3 : 0 ≤ hi := nonneg_of_mul_nonneg_left h2 (by positivity)
      positivity
  -- Cauchy and Schwarz for the form of `Q`
  have hq' : 0 < ‖Q v‖ := norm_pos_iff.2 hq
  have cs : ⟪Q v, Q v⟫ ^ 2 ≤ ⟪v, Q v⟫ * ⟪Q v, Q (Q v)⟫ := by
    have key : ∀ t : ℝ, 0 ≤ ⟪v, Q v⟫ - 2 * t * ⟪Q v, Q v⟫ + t ^ 2 * ⟪Q v, Q (Q v)⟫ := by
      intro t
      have := h0 (v - t • Q v)
      have e : ⟪v - t • Q v, Q (v - t • Q v)⟫ = ⟪v, Q v⟫ - 2 * t * ⟪Q v, Q v⟫ + t ^ 2 * ⟪Q v, Q (Q v)⟫ := by
        simp only [map_sub, map_smul, inner_sub_left, inner_sub_right, inner_smul_left, inner_smul_right, RCLike.conj_to_real]
        rw [← hs v (Q v)]; ring
      rwa [e] at this
    have hd := discrim_le_zero (a := ⟪Q v, Q (Q v)⟫) (b := -2 * ⟪Q v, Q v⟫) (c := ⟪v, Q v⟫) fun t => by have := key t; nlinarith
    unfold discrim at hd; nlinarith
  have h1 := hh v
  have h2 := hh (Q v)
  have h3 := h0 (Q v)
  have h4 := h0 v
  rw [real_inner_self_eq_norm_sq] at cs
  have hiv : 0 ≤ hi := nonneg_of_mul_nonneg_left (h3.trans h2) (by positivity)
  have h5 : (‖Q v‖ ^ 2) ^ 2 ≤ (hi * ‖v‖ ^ 2) * (hi * ‖Q v‖ ^ 2) := cs.trans (mul_le_mul h1 h2 h3 (h4.trans h1))
  have h6 : ‖Q v‖ ^ 2 ≤ (hi * ‖v‖) ^ 2 := by
    have : ‖Q v‖ ^ 2 * ‖Q v‖ ^ 2 ≤ (hi * ‖v‖) ^ 2 * ‖Q v‖ ^ 2 := by nlinarith
    exact le_of_mul_le_mul_right this (by positivity)
  exact (sq_le_sq₀ hq'.le (by positivity)).1 h6

/-- Around a point of `U` where the slope is not 0 every step of the climb gains at least a fixed amount. -/
lemma gain_near (hU : IsOpen U) (hl : ContDiffOn ℝ 2 l U) (h : Climb l U lo hi P x) {y : V} (hy : y ∈ U) (hg : gradient l y ≠ 0) :
    ∃ d > 0, ∀ᶠ z in 𝓝 y, ∀ k, x k = z → l z + d ≤ l (x (k + 1)) := by
  have hC : ContDiffAt ℝ 2 l y := hl.contDiffAt (hU.mem_nhds hy)
  have hC1 : ContDiffAt ℝ 1 (fderiv ℝ l) y := hC.fderiv_right (by norm_num)
  obtain ⟨L, T, hT, hLip⟩ := hC1.exists_lipschitzOnWith
  obtain ⟨r, hr, hball⟩ := Metric.mem_nhds_iff.1 (inter_mem hT (hU.mem_nhds hy))
  set G := ‖gradient l y‖ with hG
  have G0 : 0 < G := norm_pos_iff.2 hg
  have hcg : ContinuousAt (gradient l) y := (InnerProductSpace.toDual ℝ V).symm.continuous.continuousAt.comp hC1.continuousAt
  have hi0 : 0 < hi := by
    have h1 := (h.low 0 (gradient l y)).trans (h.high 0 (gradient l y))
    have h2 : 0 < lo * ‖gradient l y‖ ^ 2 := mul_pos h.lo_pos (by positivity)
    exact (mul_pos_iff_of_pos_right (by positivity)).1 (h2.trans_le h1)
  -- the steps that are surely taken
  set s₀ := min (r / (2 * (hi * (2 * G)))) (3 * lo / (4 * ((L:ℝ) + 1) * hi ^ 2)) with hs₀
  have s₀pos : 0 < s₀ := lt_min (by positivity) (by have := h.lo_pos; positivity)
  refine ⟨min 1 (s₀ / 2) / 4 * (lo * (G / 2) ^ 2), by have := h.lo_pos; positivity, ?_⟩
  have e1 : ∀ᶠ z in 𝓝 y, ‖gradient l z‖ < 2 * G := hcg.norm.eventually (gt_mem_nhds (by linarith))
  have e2 : ∀ᶠ z in 𝓝 y, G / 2 < ‖gradient l z‖ := hcg.norm.eventually (lt_mem_nhds (by linarith))
  filter_upwards [e1, e2, Metric.ball_mem_nhds y (half_pos hr)] with z z1 z2 z3 k hk
  set g := gradient l z with hgz
  set w := P k g with hw
  have w1 : ‖w‖ ≤ hi * ‖g‖ := norm_le_of_form (h.symm k) (fun v => (mul_nonneg h.lo_pos.le (sq_nonneg _)).trans (h.low k v)) (h.high k) g
  have form : lo * ‖g‖ ^ 2 ≤ ⟪g, w⟫ := h.low k g
  have g0 : 0 < ‖g‖ := by linarith
  have hzU : z ∈ T ∩ U := hball (Metric.ball_subset_ball (by linarith) z3)
  have taken : ∀ s, 0 < s → s ≤ s₀ → Taken l U (P k) z s := by
    intro s hs hs1
    have sw : ‖s • w‖ < r / 2 := by
      rw [norm_smul, Real.norm_of_nonneg hs.le]
      have h1 : s ≤ r / (2 * (hi * (2 * G))) := hs1.trans (min_le_left _ _)
      have h2 : ‖w‖ < hi * (2 * G) := w1.trans_lt (mul_lt_mul_of_pos_left z1 hi0)
      rw [le_div_iff₀ (by positivity)] at h1
      have h3 := mul_lt_mul_of_pos_left h2 hs
      linarith
    have inball : ∀ t ∈ Icc (0:ℝ) 1, z + t • (s • w) ∈ Metric.ball y r := by
      intro t ht
      rw [Metric.mem_ball, dist_eq_norm] at z3 ⊢
      calc ‖z + t • (s • w) - y‖ = ‖(z - y) + t • (s • w)‖ := by congr 1; abel
        _ ≤ ‖z - y‖ + ‖t • (s • w)‖ := norm_add_le _ _
        _ ≤ ‖z - y‖ + ‖s • w‖ := by
          rw [norm_smul t, Real.norm_of_nonneg ht.1]
          have := mul_le_of_le_one_left (norm_nonneg (s • w)) ht.2
          linarith
        _ < r := by linarith
    have hend : z + s • w ∈ Metric.ball y r := by simpa using inball 1 (by simp)
    refine ⟨(hball hend).2, ?_⟩
    -- the slope moves by at most `L` times the way
    have hseg : ∀ p ∈ segment ℝ z (z + s • w), p ∈ T ∩ U ∧ ‖p - z‖ ≤ ‖s • w‖ := by
      intro p hp
      rw [segment_eq_image'] at hp
      obtain ⟨t, ht, rfl⟩ := hp
      simp only [add_sub_cancel_left]
      refine ⟨hball (inball t ht), ?_⟩
      rw [norm_smul t, Real.norm_of_nonneg ht.1]
      exact mul_le_of_le_one_left (norm_nonneg _) ht.2
    have bound := (convex_segment z (z + s • w)).norm_image_sub_le_of_norm_hasFDerivWithin_le' (f := l) (f' := fderiv ℝ l) (φ := fderiv ℝ l z) (C := L * ‖s • w‖)
      (fun p hp => (((hl.contDiffAt (hU.mem_nhds (hseg p hp).1.2)).differentiableAt (by norm_num)).hasFDerivAt).hasFDerivWithinAt)
      (fun p hp => (hLip.norm_sub_le (hseg p hp).1.1 hzU.1).trans (mul_le_mul_of_nonneg_left (hseg p hp).2 L.2))
      (left_mem_segment ℝ _ _) (right_mem_segment ℝ _ _)
    rw [add_sub_cancel_left] at bound
    have slope : fderiv ℝ l z (s • w) = s * ⟪g, w⟫ := by
      rw [map_smul, smul_eq_mul, hgz, gradient, InnerProductSpace.toDual_symm_apply]
    rw [slope, Real.norm_eq_abs] at bound
    have b1 := (abs_le.1 bound).1
    have b2 : L * ‖s • w‖ * ‖s • w‖ ≤ s * (3 / 4 * ⟪g, w⟫) := by
      rw [norm_smul, Real.norm_of_nonneg hs.le]
      have h1 : s ≤ 3 * lo / (4 * ((L:ℝ) + 1) * hi ^ 2) := hs1.trans (min_le_right _ _)
      rw [le_div_iff₀ (by positivity)] at h1
      have h2 : ‖w‖ ^ 2 ≤ hi ^ 2 * ‖g‖ ^ 2 := by rw [← mul_pow]; exact pow_le_pow_left₀ (norm_nonneg _) w1 2
      have L0 : (0:ℝ) ≤ L := L.2
      have h3 : (L:ℝ) * s * ‖w‖ ^ 2 ≤ 3 / 4 * (lo * ‖g‖ ^ 2) := by
        calc (L:ℝ) * s * ‖w‖ ^ 2 ≤ ((L:ℝ) + 1) * s * (hi ^ 2 * ‖g‖ ^ 2) := by
              apply mul_le_mul _ h2 (by positivity) (by positivity)
              exact mul_le_mul_of_nonneg_right (by linarith) hs.le
          _ = (s * (4 * ((L:ℝ) + 1) * hi ^ 2)) * ‖g‖ ^ 2 / 4 := by ring
          _ ≤ (3 * lo) * ‖g‖ ^ 2 / 4 := by gcongr
          _ = _ := by ring
      calc (L:ℝ) * (s * ‖w‖) * (s * ‖w‖) = s * ((L:ℝ) * s * ‖w‖ ^ 2) := by ring
        _ ≤ s * (3 / 4 * ⟪g, w⟫) := mul_le_mul_of_nonneg_left (h3.trans (by linarith)) hs.le
    show l z + s / 4 * ⟪g, w⟫ ≤ l (z + s • w)
    linarith
  obtain ⟨i, hstep, htaken, hfirst⟩ := h.step k
  rw [hk] at hstep htaken hfirst
  -- the step is at least half of a sure one, or 1
  have big : min 1 (s₀ / 2) ≤ (1:ℝ) / 2 ^ i := by
    cases i with
    | zero => simp
    | succ i =>
      refine (min_le_right _ _).trans ?_
      by_contra hn
      refine hfirst i (Nat.lt_succ_self i) (taken _ (by positivity) ?_)
      have : (1:ℝ) / 2 ^ (i + 1) = 1 / 2 ^ i / 2 := by rw [pow_succ]; field_simp
      rw [this] at hn
      linarith
  rw [hstep]
  refine le_trans ?_ htaken.2
  have f1 : lo * (G / 2) ^ 2 ≤ ⟪g, w⟫ := by
    refine le_trans ?_ form
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) z2.le 2) h.lo_pos.le
  have f2 := mul_le_mul (div_le_div_of_nonneg_right big (by norm_num : (0:ℝ) ≤ 4)) f1 (by have := h.lo_pos; positivity) (by positivity)
  linarith

/-- The points of `U` as high as the start form a compact set. -/
lemma compact_above (hU : ContinuousOn l U) (hE : Edges (fun z => (l z : EReal)) U E) {a : V} (ha : ∀ L ∈ E, L < (l a : EReal)) : IsCompact {z | z ∈ U ∧ l a ≤ l z} := by
  rw [isCompact_iff_isSeqCompact]
  intro x hx
  obtain ⟨φ, hφ, h1 | h1⟩ := hE.part x fun n => (hx n).1
  · obtain ⟨y, hy, hlim⟩ := h1
    refine ⟨y, ⟨hy, ?_⟩, φ, hφ, hlim⟩
    have : Tendsto (fun n => l (x (φ n))) atTop (𝓝 (l y)) := (hU y hy).tendsto.comp (tendsto_nhdsWithin_iff.2 ⟨hlim, Eventually.of_forall fun n => (hx _).1⟩)
    exact ge_of_tendsto' this fun n => (hx _).2
  · obtain ⟨L, hL, hlim⟩ := h1
    exact absurd (ge_of_tendsto' hlim fun n => EReal.coe_le_coe_iff.2 (hx (φ n)).2) (not_le.2 (ha L hL))

lemma climb_stays (h : Climb l U lo hi P x) : ∀ k, x k ∈ U ∧ l (x k) ≤ l (x (k + 1)) := by
  have mem : ∀ k, x k ∈ U := by
    intro k
    cases k with
    | zero => exact h.start
    | succ k => obtain ⟨i, h1, h2, -⟩ := h.step k; rw [h1]; exact h2.1
  intro k
  refine ⟨mem k, ?_⟩
  obtain ⟨i, h1, h2, -⟩ := h.step k
  rw [h1]
  refine le_trans ?_ h2.2
  have h3 := (mul_nonneg h.lo_pos.le (sq_nonneg ‖gradient l (x k)‖)).trans (h.low k (gradient l (x k)))
  have h4 : (0:ℝ) ≤ 1 / 2 ^ i / 4 := by positivity
  linarith [mul_nonneg h4 h3]

/-- **Lemma 2** of counts.rst. Let a climb start at a member more likely than every edge law. Then every point that it gathers at is a member at which the slope is 0, and as likely as the start or more. -/
theorem climb_gathers (hU : IsOpen U) (hl : ContDiffOn ℝ 2 l U) (hE : Edges (fun z => (l z : EReal)) U E) (h : Climb l U lo hi P x) (h0 : ∀ L ∈ E, L < (l (x 0) : EReal))
    {y : V} (hy : MapClusterPt y atTop x) : y ∈ U ∧ l (x 0) ≤ l y ∧ gradient l y = 0 := by
  have up := climb_stays h
  have mono : Monotone fun k => l (x k) := monotone_nat_of_le_succ fun k => (up k).2
  have hK := compact_above hl.continuousOn hE h0
  have hmem : ∀ k, x k ∈ {z | z ∈ U ∧ l (x 0) ≤ l z} := fun k => ⟨(up k).1, mono (Nat.zero_le k)⟩
  have hyK : y ∈ {z | z ∈ U ∧ l (x 0) ≤ l z} := hK.isClosed.mem_of_mapClusterPt hy (Eventually.of_forall hmem)
  refine ⟨hyK.1, hyK.2, ?_⟩
  by_contra hg
  obtain ⟨d, hd, hnear⟩ := gain_near hU hl h hyK.1 hg
  have often := (mapClusterPt_iff_frequently.1 hy) _ hnear
  -- but the gains add up to a finite number
  obtain ⟨B, hB⟩ := (hK.image_of_continuousOn (hl.continuousOn.mono fun z hz => hz.1)).bddAbove
  have hlim := tendsto_atTop_ciSup mono ⟨B, by rintro _ ⟨k, rfl⟩; exact hB ⟨x k, hmem k, rfl⟩⟩
  have small : ∀ᶠ k in atTop, l (x (k + 1)) - l (x k) < d := by
    have := ((tendsto_add_atTop_iff_nat 1).2 hlim).sub hlim
    rw [sub_self] at this
    exact this.eventually (gt_mem_nhds hd)
  obtain ⟨k, h1, h2⟩ := (often.and_eventually small).exists
  have := h1 k rfl
  linarith

/-- **Lemma 2** of counts.rst, convergence. If only one point with the slope 0 is as likely as the start or more, the climb converges to it. -/
theorem climb_converges (hU : IsOpen U) (hl : ContDiffOn ℝ 2 l U) (hE : Edges (fun z => (l z : EReal)) U E) (h : Climb l U lo hi P x) (h0 : ∀ L ∈ E, L < (l (x 0) : EReal))
    {y : V} (hone : ∀ z ∈ U, l (x 0) ≤ l z → gradient l z = 0 → z = y) : Tendsto x atTop (𝓝 y) := by
  have up := climb_stays h
  have mono : Monotone fun k => l (x k) := monotone_nat_of_le_succ fun k => (up k).2
  refine (compact_above hl.continuousOn hE h0).tendsto_nhds_of_unique_mapClusterPt (Eventually.of_forall fun k => ⟨(up k).1, mono (Nat.zero_le k)⟩) fun z _ hz => ?_
  obtain ⟨h1, h2, h3⟩ := climb_gathers hU hl hE h h0 hz
  exact hone z h1 h2 h3

end Climbs

end Surpyval.CountsEdges

#print axioms Surpyval.CountsEdges.edges_best_iff
#print axioms Surpyval.CountsEdges.climb_gathers
#print axioms Surpyval.CountsEdges.climb_converges
