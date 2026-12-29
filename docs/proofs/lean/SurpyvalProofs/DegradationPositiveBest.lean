import SurpyvalProofs.DegradationPositiveSide

/-!
# Destructive degradation with a Weibull or a LogLogistic response: when there is a best answer

Theorem 26 (c) and (d) of `degradation_joint.rst`, and Theorem 12 (b). What is left at the edges of the parameters: only a
path that is 0 at an open end.
-/

open Set Filter Topology Real

namespace Surpyval.DegradationPositiveBest

open Surpyval.GeneralBest Surpyval.GeneralLogConcave Surpyval.DegradationBreaks Surpyval.DegradationBreaksBest
open Surpyval.DegradationPositive Surpyval.DegradationPositiveSide

variable {ι : Type*} [Fintype ι] {F g ψ : ℝ → ℝ} {φ y : ι → ℝ} {know : ι → Reading}

omit [Fintype ι] in
lemma wrong_mul (k : Reading) {b : ℝ} (hb : 0 ≤ b) (w : ℝ) : wrong k (b * w) = b * wrong k w := by
  cases k <;> simp only [wrong]
  · rw [abs_mul, abs_of_nonneg hb]
  · rw [mul_max_of_nonneg _ _ hb, mul_zero]
  · rw [mul_max_of_nonneg _ _ hb, mul_zero, mul_neg]

/-- What a bound of the likelihood says of every row. -/
lemma rows_bounded (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (he : ∃ i, know i = .exact) :
    ∃ n A B : ℝ, 0 < n ∧ 0 < B ∧ ∀ θ ∈ Paths φ, ∀ i,
      posLik F g φ y know θ ≤ A + n * log θ.2.2 - B * θ.2.2 * wrong (know i) (log (y i / pathAt φ θ i)) := by
  obtain ⟨C, B, hC, hB, hpart⟩ := part_le h
  let n : ℝ := ((Finset.univ.filter fun i => know i = .exact).card : ℝ)
  have hn : 0 < n := by
    obtain ⟨i, hi⟩ := he
    have : (Finset.univ.filter fun i => know i = .exact).Nonempty := ⟨i, by simp [hi]⟩
    exact Nat.cast_pos.2 this.card_pos
  refine ⟨n, ∑ i, (C + if know i = .exact then -log (y i) else 0), B, hn, hB, fun θ hθ i => ?_⟩
  have h1 : posLik F g φ y know θ ≤ ∑ j, ((C + if know j = .exact then -log (y j) else 0)
      - B * wrong (know j) (θ.2.2 * log (y j / pathAt φ θ j)) + if know j = .exact then log θ.2.2 else 0) := by
    refine Finset.sum_le_sum fun j _ => ?_
    rw [rowLik_eq h (hy j) hθ.2]
    have := hpart (know j) (θ.2.2 * log (y j / pathAt φ θ j))
    split_ifs <;> linarith
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_filter, Finset.sum_const,
    nsmul_eq_mul] at h1
  have h2 : wrong (know i) (θ.2.2 * log (y i / pathAt φ θ i)) ≤ ∑ j, wrong (know j) (θ.2.2 * log (y j / pathAt φ θ j)) :=
    Finset.single_le_sum (f := fun j => wrong (know j) (θ.2.2 * log (y j / pathAt φ θ j)))
      (fun j _ => wrong_nonneg _ _) (Finset.mem_univ i)
  rw [wrong_mul _ hθ.2.le] at h2
  have h3 := mul_le_mul_of_nonneg_left h2 hB.le
  simp only [n]
  linarith

/-- A function along an ultrafilter is bounded above or goes to infinity. -/
lemma bounded_or_top {X : Type*} (U : Ultrafilter X) (f : X → ℝ) :
    (∃ C, ∀ᶠ x in (U : Filter X), f x ≤ C) ∨ Tendsto f U atTop := by
  by_cases h : ∃ C, ∀ᶠ x in (U : Filter X), f x ≤ C
  · exact Or.inl h
  · right
    push Not at h
    exact tendsto_atTop.2 fun C => (h C).mono fun x hx => hx.le

lemma has_limit {X : Type*} (U : Ultrafilter X) {f : X → ℝ} {a b : ℝ} (h : ∀ᶠ x in (U : Filter X), f x ∈ Icc a b) :
    ∃ l ∈ Icc a b, Tendsto f U (𝓝 l) := by
  obtain ⟨l, hl, hle⟩ := (isCompact_Icc (a := a) (b := b)).ultrafilter_le_nhds (U.map f) (by
    rw [le_principal_iff]; exact h)
  exact ⟨l, hl, hle⟩

omit [Fintype ι] in
/-- Where no row is off by much, the paths have a limit, or the path can turn freely. -/
lemma paths_have_limit (hy : ∀ i, 0 < y i) (he : ∃ i, know i = .exact) (hnb : ¬Turns φ know)
    (U : Ultrafilter (ℝ × ℝ × ℝ)) (hU : ∀ᶠ θ in (U : Filter _), θ ∈ Paths φ) {K : ℝ}
    (hK : ∀ᶠ θ in (U : Filter _), ∀ i, wrong (know i) (log (y i / pathAt φ θ i)) ≤ K) :
    ∃ β₀ β₁, Tendsto (fun θ : ℝ × ℝ × ℝ => θ.1) U (𝓝 β₀) ∧ Tendsto (fun θ : ℝ × ℝ × ℝ => θ.2.1) U (𝓝 β₁) := by
  obtain ⟨i₀, hi₀⟩ := he
  -- the path stays between two numbers at an exact reading
  have hbd : ∀ᶠ θ in (U : Filter _), pathAt φ θ i₀ ∈ Icc 0 (y i₀ * exp K) := by
    filter_upwards [hU, hK] with θ hθ hk
    have hα := hθ.1 i₀
    refine ⟨hα.le, ?_⟩
    have h1 := hk i₀
    rw [hi₀] at h1
    have h1 : |log (y i₀ / pathAt φ θ i₀)| ≤ K := h1
    have h2 := (abs_le.1 h1).1
    rw [log_div (hy i₀).ne' hα.ne'] at h2
    calc pathAt φ θ i₀ = exp (log (pathAt φ θ i₀)) := (exp_log hα).symm
      _ ≤ exp (log (y i₀) + K) := exp_le_exp.2 (by linarith)
      _ = _ := by rw [exp_add, exp_log (hy i₀)]
  -- what a slope that goes to infinity would do
  have turn : ∀ s : ℝ, (s = 1 ∨ s = -1) → Tendsto (fun θ : ℝ × ℝ × ℝ => s * θ.2.1) U atTop → False := by
    intro s hs hst
    have hpath : ∀ (θ : ℝ × ℝ × ℝ) i, pathAt φ θ i = pathAt φ θ i₀ + (s * θ.2.1) * (s * (φ i - φ i₀)) := by
      intro θ i
      rcases hs with rfl | rfl <;> simp only [pathAt] <;> ring
    have hup : ∀ i, 0 < s * (φ i - φ i₀) → know i = .atLeast := by
      intro i hi
      have h1 : ∀ᶠ θ in (U : Filter _), y i * exp (K + 1) < pathAt φ θ i := by
        have h2 := (hst.atTop_mul_const hi).eventually (eventually_gt_atTop (y i * exp (K + 1)))
        filter_upwards [h2, hbd] with θ h3 h4
        rw [hpath]; linarith [h4.1]
      obtain ⟨θ, ⟨h2, h3⟩, hθ⟩ := ((h1.and hK).and hU).exists
      have hα := hθ.1 i
      have h4 : K + 1 < -log (y i / pathAt φ θ i) := by
        rw [log_div (hy i).ne' hα.ne']
        have := log_lt_log (mul_pos (hy i) (exp_pos _)) h2
        rw [log_mul (hy i).ne' (exp_pos _).ne', log_exp] at this
        linarith
      have h5 := h3 i
      cases hk : know i with
      | exact =>
        rw [hk] at h5
        have := neg_abs_le (log (y i / pathAt φ θ i))
        have h5 : |log (y i / pathAt φ θ i)| ≤ K := h5
        linarith
      | atLeast => rfl
      | atMost =>
        rw [hk] at h5
        have h5 : max (-log (y i / pathAt φ θ i)) 0 ≤ K := h5
        linarith [le_max_left (-log (y i / pathAt φ θ i)) 0]
    have hdown : ∀ i, ¬s * (φ i - φ i₀) < 0 := by
      intro i hi
      have h2 := (hst.atTop_mul_const (neg_pos.2 hi)).eventually (eventually_gt_atTop (y i₀ * exp K))
      obtain ⟨θ, ⟨h3, h4⟩, hθ⟩ := ((h2.and hbd).and hU).exists
      have := hθ.1 i
      rw [hpath] at this
      linarith [h4.2]
    have hexact : ∀ i, know i = .exact → φ i = φ i₀ := by
      intro i hi
      by_contra hne
      have h0 : s * (φ i - φ i₀) ≠ 0 := mul_ne_zero (by rcases hs with rfl | rfl <;> norm_num) (sub_ne_zero.2 hne)
      have := hup i (lt_of_le_of_ne (not_lt.1 (hdown i)) h0.symm)
      rw [hi] at this; simp at this
    refine hnb ⟨φ i₀, hexact, ?_⟩
    rcases hs with rfl | rfl
    · exact Or.inl fun i => ⟨fun h => hup i (by linarith), fun h => absurd (by linarith) (hdown i)⟩
    · exact Or.inr fun i => ⟨fun h => absurd (by linarith) (hdown i), fun h => hup i (by linarith)⟩
  -- so the slope stays bounded
  obtain ⟨c₁, h1⟩ := (bounded_or_top U fun θ : ℝ × ℝ × ℝ => 1 * θ.2.1).resolve_right (turn 1 (Or.inl rfl))
  obtain ⟨c₂, h2⟩ := (bounded_or_top U fun θ : ℝ × ℝ × ℝ => -1 * θ.2.1).resolve_right (turn (-1) (Or.inr rfl))
  obtain ⟨β₁, -, hβ₁⟩ := has_limit U (f := fun θ : ℝ × ℝ × ℝ => θ.2.1) (a := -c₂) (b := c₁) (by
    filter_upwards [h1, h2] with θ a b; exact ⟨by linarith, by linarith⟩)
  obtain ⟨a₀, -, ha₀⟩ := has_limit U hbd
  refine ⟨a₀ - β₁ * φ i₀, β₁, (ha₀.sub (hβ₁.mul_const (φ i₀))).congr fun θ => ?_, hβ₁⟩
  simp only [pathAt]; ring

lemma rowLik_continuousAt (h : LogConcaveLaw F g ψ) {y α b : ℝ} (hy : 0 < y) (hα : 0 < α) (hb : 0 < b) (k : Reading) :
    ContinuousAt (fun p : ℝ × ℝ => rowLik F g y p.1 p.2 k) (α, b) := by
  have h1 : ContinuousAt (fun p : ℝ × ℝ => p.2 * log (y / p.1)) (α, b) :=
    continuousAt_snd.mul ((continuousAt_const.div continuousAt_fst hα.ne').log (div_pos hy hα).ne')
  have h2 : ContinuousAt (fun p : ℝ × ℝ => part F g k (p.2 * log (y / p.1))) (α, b) :=
    ContinuousAt.comp (g := part F g k) (part_continuous h k).continuousAt h1
  have h3 : ContinuousAt (fun p : ℝ × ℝ => if k = .exact then log p.2 - log y else 0) (α, b) := by
    split_ifs
    · exact (continuousAt_snd.log hb.ne').sub continuousAt_const
    · exact continuousAt_const
  refine (h2.add h3).congr ?_
  filter_upwards [(continuousAt_snd (p := (α, b))).eventually (lt_mem_nhds hb)] with p hp
  exact (rowLik_eq h hy hp k).symm

lemma rowLik_nonpos (h : LogConcaveLaw F g ψ) (y α b : ℝ) {k : Reading} (hk : k ≠ .exact) : rowLik F g y α b k ≤ 0 := by
  cases k with
  | exact => exact absurd rfl hk
  | atLeast => exact log_nonpos (sub_pos.2 (h.F_lt_one _)).le (by linarith [h.F_pos (b * log (y / α))])
  | atMost => exact log_nonpos (h.F_pos _).le (h.F_lt_one _).le

attribute [local irreducible] rowLik in
/-- The same, along any way to `(α, b)`. -/
lemma rowLik_limit (h : LogConcaveLaw F g ψ) {y α b : ℝ} (hy : 0 < y) (hα : 0 < α) (hb : 0 < b) (k : Reading)
    {X : Type*} {l : Filter X} {u v : X → ℝ} (hu : Tendsto u l (𝓝 α)) (hv : Tendsto v l (𝓝 b)) :
    Tendsto (fun x => rowLik F g y (u x) (v x) k) l (𝓝 (rowLik F g y α b k)) := by
  have h1 := (rowLik_continuousAt h hy hα hb k).tendsto
  have h2 := hu.prodMk_nhds hv
  exact Tendsto.comp (g := fun p : ℝ × ℝ => rowLik F g y p.1 p.2 k) (f := fun x => (u x, v x)) h1 h2

/-- **What is left at the edges** (Theorem 26 of degradation_joint.rst). Parameters on which the likelihood stays above some
number have a limit among the parameters, or come to a path that is 0 at an open end `T`, and the likelihood to no more than
that of the other rows there. -/
theorem positive_edges (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (he : ∃ i, know i = .exact)
    (hna : ¬Explained φ y know) (hnb : ¬Turns φ know) (U : Ultrafilter (ℝ × ℝ × ℝ))
    (hU : ∀ᶠ θ in (U : Filter _), θ ∈ Paths φ) {M : ℝ} (hM : ∀ᶠ θ in (U : Filter _), M ≤ posLik F g φ y know θ) :
    (∃ θ₀ ∈ Paths φ, (U : Filter _) ≤ 𝓝 θ₀) ∨ ∃ T, OpenEnd φ know T ∧ ∃ m b, 0 < m ∧ 0 < b ∧
      ∀ ε > 0, ∀ᶠ θ in (U : Filter _), posLik F g φ y know θ ≤ sideLik F g φ y know T m b + ε := by
  obtain ⟨n, A, B, hn, hB, hrows⟩ := rows_bounded (φ := φ) h hy he
  have hrow : ∀ᶠ θ in (U : Filter _), θ ∈ Paths φ ∧ ∀ i,
      M ≤ A + n * log θ.2.2 - B * θ.2.2 * wrong (know i) (log (y i / pathAt φ θ i)) := by
    filter_upwards [hU, hM] with θ hθ hm using ⟨hθ, fun i => hm.trans (hrows θ hθ i)⟩
  obtain ⟨i₀, hi₀⟩ := id he
  -- the shape does not go to 0
  let δ := exp ((M - A) / n)
  have hδ : 0 < δ := exp_pos _
  have hlow : ∀ᶠ θ : ℝ × ℝ × ℝ in (U : Filter _), δ ≤ θ.2.2 := by
    filter_upwards [hrow] with θ ⟨hθ, hr⟩
    have := hr i₀
    have hw := mul_nonneg (mul_nonneg hB.le hθ.2.le) (wrong_nonneg (know i₀) (log (y i₀ / pathAt φ θ i₀)))
    show exp ((M - A) / n) ≤ θ.2.2
    rw [← le_log_iff_exp_le hθ.2, div_le_iff₀ hn]; linarith
  have hyα : ∀ θ ∈ Paths φ, ∀ i, log (y i / pathAt φ θ i) = log (y i) - log (pathAt φ θ i) := fun θ hθ i =>
    log_div (hy i).ne' (hθ.1 i).ne'
  rcases bounded_or_top U fun θ : ℝ × ℝ × ℝ => θ.2.2 with ⟨C, hC⟩ | htop
  · -- the shape has a limit above 0
    obtain ⟨b₀, hb₀, hb₀lim⟩ := has_limit U (f := fun θ : ℝ × ℝ × ℝ => θ.2.2) (a := δ) (b := C) (by
      filter_upwards [hlow, hC] with θ a b using ⟨a, b⟩)
    have hb₀pos : 0 < b₀ := hδ.trans_le hb₀.1
    let K := (|A| + n * |log C| + |M|) / (B * δ)
    have hK : ∀ᶠ θ in (U : Filter _), ∀ i, wrong (know i) (log (y i / pathAt φ θ i)) ≤ K := by
      filter_upwards [hrow, hlow, hC] with θ ⟨hθ, hr⟩ h1 h2 i
      have h3 := hr i
      have hw := wrong_nonneg (know i) (log (y i / pathAt φ θ i))
      have h4 : log θ.2.2 ≤ |log C| := (log_le_log hθ.2 h2).trans (le_abs_self _)
      have h5 := mul_le_mul_of_nonneg_left h4 hn.le
      rw [le_div_iff₀ (by positivity)]
      have h6 : B * δ * wrong (know i) (log (y i / pathAt φ θ i)) ≤ B * θ.2.2 * wrong (know i) (log (y i / pathAt φ θ i)) :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h1 hB.le) hw
      linarith [le_abs_self A, neg_abs_le M]
    obtain ⟨β₀, β₁, hβ₀, hβ₁⟩ := paths_have_limit hy he hnb U hU hK
    have hpathlim : ∀ i, Tendsto (fun θ => pathAt φ θ i) U (𝓝 (β₀ + β₁ * φ i)) := fun i =>
      hβ₀.add (hβ₁.mul_const (φ i))
    have hnon : ∀ i, 0 ≤ β₀ + β₁ * φ i := fun i =>
      ge_of_tendsto (hpathlim i) (hU.mono fun θ hθ => (hθ.1 i).le)
    by_cases hall : ∀ i, 0 < β₀ + β₁ * φ i
    · refine Or.inl ⟨(β₀, β₁, b₀), ⟨hall, hb₀pos⟩, ?_⟩
      have := hβ₀.prodMk_nhds (hβ₁.prodMk_nhds hb₀lim)
      exact this
    · right
      push Not at hall
      obtain ⟨e, he0⟩ := hall
      have he0 : β₀ + β₁ * φ e = 0 := le_antisymm he0 (hnon e)
      -- a path that goes to 0 at a reading is off without limit but for one that is at most a value
      have hzero : ∀ i, β₀ + β₁ * φ i = 0 → know i = .atMost := by
        intro i hi
        have h1 : Tendsto (fun θ => pathAt φ θ i) U (𝓝[>] 0) := by
          refine tendsto_nhdsWithin_iff.2 ⟨by rw [← hi]; exact hpathlim i, hU.mono fun θ hθ => hθ.1 i⟩
        have h2 := (tendsto_log_nhdsGT_zero.comp h1).eventually (eventually_lt_atBot (log (y i) - |K| - 1))
        obtain ⟨θ, ⟨h3, h4⟩, hθ⟩ := ((h2.and hK).and hU).exists
        have h3 : log (pathAt φ θ i) < log (y i) - |K| - 1 := h3
        have h5 := h4 i
        rw [hyα θ hθ i] at h5
        have := le_abs_self K
        cases hk : know i with
        | exact =>
          rw [hk] at h5
          have h5 : |log (y i) - log (pathAt φ θ i)| ≤ K := h5
          linarith [le_abs_self (log (y i) - log (pathAt φ θ i))]
        | atLeast =>
          rw [hk] at h5
          have h5 : max (log (y i) - log (pathAt φ θ i)) 0 ≤ K := h5
          linarith [le_max_left (log (y i) - log (pathAt φ θ i)) 0]
        | atMost => rfl
      have hi0 : β₀ + β₁ * φ i₀ ≠ 0 := fun hh => by have := hzero i₀ hh; rw [hi₀] at this; simp at this
      have hβ1 : β₁ ≠ 0 := by
        rintro rfl
        rw [zero_mul, add_zero] at he0 hi0
        exact hi0 he0
      have hform : ∀ i, β₀ + β₁ * φ i = β₁ * (φ i - φ e) := fun i => by linarith
      have hside : (∀ i, φ e ≤ φ i) ∨ ∀ i, φ i ≤ φ e := by
        rcases lt_or_gt_of_ne hβ1 with hneg | hpos
        · right; intro i
          have := hnon i; rw [hform] at this
          by_contra hcon
          nlinarith [mul_neg_of_neg_of_pos hneg (sub_pos.2 (not_le.1 hcon))]
        · left; intro i
          have := hnon i; rw [hform] at this
          by_contra hcon
          nlinarith [mul_neg_of_pos_of_neg hpos (sub_neg.2 (not_le.1 hcon))]
      have habs : ∀ i, β₀ + β₁ * φ i = |β₁| * |φ i - φ e| := fun i => by
        rw [← abs_mul, ← hform, abs_of_nonneg (hnon i)]
      have hT : OpenEnd φ know (φ e) := ⟨⟨e, rfl⟩, hside, fun i hi => hzero i (by rw [hform, hi, sub_self, mul_zero])⟩
      refine ⟨φ e, hT, |β₁|, b₀, abs_pos.2 hβ1, hb₀pos, fun ε hε => ?_⟩
      have hlim : Tendsto (fun θ : ℝ × ℝ × ℝ => ∑ i ∈ others φ (φ e), rowLik F g (y i) (pathAt φ θ i) θ.2.2 (know i)) U
          (𝓝 (sideLik F g φ y know (φ e) |β₁| b₀)) := by
        refine tendsto_finsetSum _ fun i hi => ?_
        have hα : 0 < |β₁| * |φ i - φ e| := mul_pos (abs_pos.2 hβ1) (far_pos (mem_others.1 hi))
        have h2 := hpathlim i
        rw [habs] at h2
        exact rowLik_limit h (hy i) hα hb₀pos (know i) h2 hb₀lim
      filter_upwards [hlim.eventually (gt_mem_nhds (lt_add_of_pos_right _ hε))] with θ hθ
      refine le_trans ?_ hθ.le
      classical
      have hsplit := Finset.sum_filter_add_sum_filter_not Finset.univ (fun i => φ i ≠ φ e)
        (fun i => rowLik F g (y i) (pathAt φ θ i) θ.2.2 (know i))
      have hrest : ∑ i with ¬φ i ≠ φ e, rowLik F g (y i) (pathAt φ θ i) θ.2.2 (know i) ≤ 0 := by
        refine Finset.sum_nonpos fun i hi => rowLik_nonpos h _ _ _ ?_
        have : φ i = φ e := not_not.1 (Finset.mem_filter.1 hi).2
        rw [hT.2.2 i this]; simp
      have hF : others φ (φ e) = Finset.univ.filter fun i => φ i ≠ φ e := by ext i; simp [mem_others]
      have hdef : posLik F g φ y know θ = ∑ i, rowLik F g (y i) (pathAt φ θ i) θ.2.2 (know i) := rfl
      rw [hF, hdef, ← hsplit]
      linarith
  · -- the shape goes to infinity: then a limit of the paths would explain every row
    exfalso
    have hoff : ∀ i, Tendsto (fun θ => wrong (know i) (log (y i / pathAt φ θ i))) U (𝓝 0) := by
      intro i
      have h1 : Tendsto (fun x : ℝ => (A - M) / B / x + n / B * (log x / x)) atTop (𝓝 0) := by
        have a := (tendsto_const_nhds (x := (A - M) / B)).div_atTop tendsto_id (α := ℝ) (l := atTop)
        have b := (isLittleO_log_id_atTop.tendsto_div_nhds_zero).const_mul (n / B)
        simpa using a.add b
      refine squeeze_zero' (Eventually.of_forall fun θ => wrong_nonneg _ _) ?_ (h1.comp htop)
      filter_upwards [hrow] with θ ⟨hθ, hr⟩
      have h2 := hr i
      have hb := hθ.2
      have e : (A - M) / B / θ.2.2 + n / B * (log θ.2.2 / θ.2.2) = (A - M + n * log θ.2.2) / (B * θ.2.2) := by field_simp
      show _ ≤ (A - M) / B / θ.2.2 + n / B * (log θ.2.2 / θ.2.2)
      rw [e, le_div_iff₀ (mul_pos hB hb)]
      linarith
    obtain ⟨β₀, β₁, hβ₀, hβ₁⟩ := paths_have_limit hy he hnb U hU (K := 1)
      (eventually_all.2 fun i => (hoff i).eventually (ge_mem_nhds one_pos))
    have hpathlim : ∀ i, Tendsto (fun θ => pathAt φ θ i) U (𝓝 (β₀ + β₁ * φ i)) := fun i =>
      hβ₀.add (hβ₁.mul_const (φ i))
    -- where `log (y / path) ≤ ε`, and where `≥ - ε`
    have above : ∀ i, (∀ ε > 0, ∀ᶠ θ in (U : Filter _), log (y i / pathAt φ θ i) ≤ ε) → y i ≤ β₀ + β₁ * φ i := by
      intro i hi
      have h1 : ∀ ε > 0, y i * exp (-ε) ≤ β₀ + β₁ * φ i := fun ε hε => by
        refine ge_of_tendsto (hpathlim i) ?_
        filter_upwards [hi ε hε, hU] with θ h1 hθ
        rw [hyα θ hθ] at h1
        calc y i * exp (-ε) = exp (log (y i) - ε) := by rw [sub_eq_add_neg, exp_add, exp_log (hy i)]
          _ ≤ exp (log (pathAt φ θ i)) := exp_le_exp.2 (by linarith)
          _ = _ := exp_log (hθ.1 i)
      have h2 : Tendsto (fun ε : ℝ => y i * exp (-ε)) (𝓝[>] 0) (𝓝 (y i)) := by
        have : Continuous fun ε : ℝ => y i * exp (-ε) := by fun_prop
        simpa using (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
      exact le_of_tendsto h2 (by filter_upwards [self_mem_nhdsWithin] with ε hε using h1 ε hε)
    have under : ∀ i, (∀ ε > 0, ∀ᶠ θ in (U : Filter _), -ε ≤ log (y i / pathAt φ θ i)) → β₀ + β₁ * φ i ≤ y i := by
      intro i hi
      have h1 : ∀ ε > 0, β₀ + β₁ * φ i ≤ y i * exp ε := fun ε hε => by
        refine le_of_tendsto (hpathlim i) ?_
        filter_upwards [hi ε hε, hU] with θ h1 hθ
        rw [hyα θ hθ] at h1
        calc pathAt φ θ i = exp (log (pathAt φ θ i)) := (exp_log (hθ.1 i)).symm
          _ ≤ exp (log (y i) + ε) := exp_le_exp.2 (by linarith)
          _ = _ := by rw [exp_add, exp_log (hy i)]
      have h2 : Tendsto (fun ε : ℝ => y i * exp ε) (𝓝[>] 0) (𝓝 (y i)) := by
        have : Continuous fun ε : ℝ => y i * exp ε := by fun_prop
        simpa using (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
      exact ge_of_tendsto h2 (by filter_upwards [self_mem_nhdsWithin] with ε hε using h1 ε hε)
    have expl : ∀ i, Explains (y i) (β₀ + β₁ * φ i) (know i) := by
      intro i
      have h1 : ∀ ε > 0, ∀ᶠ θ in (U : Filter _), wrong (know i) (log (y i / pathAt φ θ i)) ≤ ε := fun ε hε =>
        (hoff i).eventually (ge_mem_nhds hε)
      cases hk : know i with
      | exact =>
        rw [hk] at h1
        have h1 : ∀ ε > 0, ∀ᶠ θ in (U : Filter _), |log (y i / pathAt φ θ i)| ≤ ε := h1
        exact le_antisymm (under i fun ε hε => (h1 ε hε).mono fun θ hθ => (abs_le.1 hθ).1)
          (above i fun ε hε => (h1 ε hε).mono fun θ hθ => (abs_le.1 hθ).2)
      | atLeast =>
        rw [hk] at h1
        have h1 : ∀ ε > 0, ∀ᶠ θ in (U : Filter _), max (log (y i / pathAt φ θ i)) 0 ≤ ε := h1
        exact above i fun ε hε => (h1 ε hε).mono fun θ hθ => (le_max_left _ _).trans hθ
      | atMost =>
        rw [hk] at h1
        have h1 : ∀ ε > 0, ∀ᶠ θ in (U : Filter _), max (-log (y i / pathAt φ θ i)) 0 ≤ ε := h1
        exact under i fun ε hε => (h1 ε hε).mono fun θ hθ => by linarith [(le_max_left _ _).trans hθ]
    refine hna ⟨β₀, β₁, ⟨fun i => ge_of_tendsto (hpathlim i) (hU.mono fun θ hθ => (hθ.1 i).le), i₀, ?_⟩, expl⟩
    have := expl i₀
    rw [hi₀] at this
    have this : β₀ + β₁ * φ i₀ = y i₀ := this
    rw [this]; exact hy i₀

lemma posLik_continuousAt (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) {θ : ℝ × ℝ × ℝ} (hθ : θ ∈ Paths φ) :
    ContinuousAt (posLik F g φ y know) θ := by
  have each : ∀ i ∈ Finset.univ, Tendsto (fun θ : ℝ × ℝ × ℝ => rowLik F g (y i) (pathAt φ θ i) θ.2.2 (know i)) (𝓝 θ)
      (𝓝 (rowLik F g (y i) (pathAt φ θ i) θ.2.2 (know i))) := fun i _ => by
    have h2 : Continuous fun θ : ℝ × ℝ × ℝ => pathAt φ θ i := by unfold pathAt; fun_prop
    exact rowLik_limit h (hy i) (hθ.1 i) hθ.2 (know i) (h2.tendsto θ) (continuous_snd.snd.tendsto θ)
  exact tendsto_finsetSum _ each

omit [Fintype ι] in
lemma some_path (φ : ι → ℝ) : (Paths φ).Nonempty := ⟨(1, 0, 1), fun i => by simp [pathAt], one_pos⟩

/-- Where the places at least as good as `M` come to no open end, and there is one, there is a best answer. -/
lemma highest_of_no_end (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (he : ∃ i, know i = .exact)
    (hna : ¬Explained φ y know) (hnb : ¬Turns φ know) {θ₁ : ℝ × ℝ × ℝ} (hθ₁ : θ₁ ∈ Paths φ)
    (hno : ∀ T m b, OpenEnd φ know T → 0 < m → 0 < b → sideLik F g φ y know T m b < posLik F g φ y know θ₁) :
    ∃ θ, Highest (posLik F g φ y know) (Paths φ) θ := by
  have hK : IsCompact {θ | θ ∈ Paths φ ∧ posLik F g φ y know θ₁ ≤ posLik F g φ y know θ} := by
    refine isCompact_iff_ultrafilter_le_nhds.2 fun U hU => ?_
    have hU : ∀ᶠ θ in (U : Filter _), θ ∈ Paths φ ∧ posLik F g φ y know θ₁ ≤ posLik F g φ y know θ := le_principal_iff.1 hU
    rcases positive_edges h hy he hna hnb U (hU.mono fun θ hθ => hθ.1) (hU.mono fun θ hθ => hθ.2) with
      ⟨θ₀, hθ₀, hle⟩ | ⟨T, hT, m, b, hm, hb, hlim⟩
    · refine ⟨θ₀, ⟨hθ₀, ?_⟩, hle⟩
      exact ge_of_tendsto ((posLik_continuousAt h hy hθ₀).tendsto.mono_left hle) (hU.mono fun θ hθ => hθ.2)
    · exfalso
      have h1 := hno T m b hT hm hb
      obtain ⟨θ, h2, h3⟩ := ((hlim _ (half_pos (sub_pos.2 h1))).and hU).exists
      linarith [h3.2]
  refine exists_highest_of_bounded hK (fun θ hθ => hθ.1) (fun θ hθ => (posLik_continuousAt h hy hθ.1).continuousWithinAt)
    (x₀ := θ₁) hθ₁ fun θ hθ hle => ⟨hθ, hle⟩

/-- **Theorem 26 (c)** of degradation_joint.rst. If no closed path explains every row, the path cannot turn freely about the
exact readings, and there is no open end, there is a best answer. -/
theorem positive_best_without_end (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (he : ∃ i, know i = .exact)
    (hna : ¬Explained φ y know) (hnb : ¬Turns φ know) (hno : ¬∃ T, OpenEnd φ know T) :
    ∃ θ, Highest (posLik F g φ y know) (Paths φ) θ := by
  obtain ⟨θ₁, hθ₁⟩ := some_path φ
  exact highest_of_no_end h hy he hna hnb hθ₁ fun T m b hT => absurd ⟨T, hT⟩ hno

/-- **Theorem 12 (b)** of degradation_joint.rst. If the exact readings are at two times or more and lie on no one path, and no
reading that is known only to be at most a value is at a time outside those of the exact ones, there is a best answer. -/
theorem positive_best_inside (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i)
    (ht : ∃ i j, know i = .exact ∧ know j = .exact ∧ φ i ≠ φ j)
    (hp : ¬∃ β₀ β₁, (∀ i, 0 < β₀ + β₁ * φ i) ∧ ∀ i, know i = .exact → β₀ + β₁ * φ i = y i)
    (hin : ∀ i, know i = .atMost → (∃ j, know j = .exact ∧ φ j ≤ φ i) ∧ ∃ j, know j = .exact ∧ φ i ≤ φ j) :
    ∃ θ, Highest (posLik F g φ y know) (Paths φ) θ := by
  obtain ⟨i₁, i₂, h1, h2, h12⟩ := ht
  refine positive_best_without_end h hy ⟨i₁, h1⟩ ?_ ?_ ?_
  · rintro ⟨β₀, β₁, ⟨h0, -⟩, hex⟩
    have hx : ∀ i, know i = .exact → β₀ + β₁ * φ i = y i := fun i hi => by have := hex i; rw [hi] at this; exact this
    refine hp ⟨β₀, β₁, fun i => lt_of_le_of_ne (h0 i) fun hz => ?_, hx⟩
    -- a reading where the path is 0 is at most a value, so between two exact ones, where the path is above 0
    have hi := hex i
    cases hk : know i with
    | exact => have := hx i hk; linarith [hy i]
    | atLeast =>
      rw [hk] at hi
      have hi : y i ≤ β₀ + β₁ * φ i := hi
      linarith [hy i]
    | atMost =>
      obtain ⟨⟨j, hj, hji⟩, k, hk', hik⟩ := hin i hk
      have a := hx j hj
      have b := hx k hk'
      rcases le_total 0 β₁ with hβ | hβ
      · have := mul_le_mul_of_nonneg_left hji hβ
        linarith [hy j]
      · have := mul_le_mul_of_nonpos_left hik hβ
        linarith [hy k]
  · rintro ⟨T, hT, -⟩
    exact h12 ((hT i₁ h1).trans (hT i₂ h2).symm)
  · rintro ⟨T, ⟨e, rfl⟩, hside, hT⟩
    obtain ⟨⟨j, hj, hje⟩, k, hk, hek⟩ := hin e (hT e rfl)
    have off : ∀ i, know i = .exact → φ i ≠ φ e := fun i hi hh => by have := hT i hh; rw [hi] at this; simp at this
    rcases hside with hs | hs
    · exact off j hj (le_antisymm hje (hs j))
    · exact off k hk (le_antisymm (hs k) hek)

end Surpyval.DegradationPositiveBest

#print axioms Surpyval.DegradationPositiveBest.positive_edges
#print axioms Surpyval.DegradationPositiveBest.positive_best_without_end
#print axioms Surpyval.DegradationPositiveBest.positive_best_inside
