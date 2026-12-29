import Mathlib

/-!
# What a continuous function tends to on every way out, and when it has a highest value

The frame of Theorems 1 and 2, and of 13 to 16, of `docs/proofs/truncated.rst`, for any space `X` of parameters. The points leave every closed and bounded set of `X` along
`cocompact X`. `Ends f B`: `f` ends no higher than `B`, and comes near to it, on the way out.

* `ends_sequences`: along points that leave every closed and bounded set `f` ends no higher than `B`, and there are such points along which it tends to `B`;
* `ends_best_iff`: `f` has a highest value exactly if it is somewhere as high as `B`.
-/

open Set Filter Topology

namespace Surpyval.TruncatedGoesOut

variable {X : Type*} [TopologicalSpace X] {f : X → ℝ} {B : EReal}

/-- `B` is the highest that `f` ends at on a way out. -/
structure Ends (f : X → ℝ) (B : EReal) : Prop where
  below : ∀ M : ℝ, B < M → ∀ᶠ x in cocompact X, f x < M
  near : ∀ y : ℝ, (y : EReal) < B → ∃ᶠ x in cocompact X, y < f x

theorem ends_best_iff (hc : Continuous f) (h : Ends f B) : (∃ x, ∀ y, f y ≤ f x) ↔ ∃ x, B ≤ (f x : EReal) := by
  constructor
  · rintro ⟨x, hx⟩
    refine ⟨x, not_lt.mp fun hlt => ?_⟩
    obtain ⟨y, hy⟩ := (h.near _ hlt).exists
    exact absurd (hx y) (not_le.mpr hy)
  · rintro ⟨x, hx⟩
    by_cases hc' : ∃ x', B < (f x' : EReal)
    · obtain ⟨x', hx'⟩ := hc'
      -- the points as good as `x'` are in a closed and bounded set
      obtain ⟨K, hK, hsub⟩ := mem_cocompact.mp (h.below _ hx')
      have hne : x' ∈ K := by
        by_contra hn; exact absurd (show f x' < f x' from hsub hn) (lt_irrefl _)
      obtain ⟨m, hm, hmax⟩ := hK.exists_isMaxOn ⟨x', hne⟩ hc.continuousOn
      refine ⟨m, fun y => ?_⟩
      by_cases hy : y ∈ K
      · exact isMaxOn_iff.mp hmax y hy
      · exact (show f y < f x' from hsub hy).le.trans (isMaxOn_iff.mp hmax x' hne)
    · push Not at hc'
      exact ⟨x, fun y => EReal.coe_le_coe_iff.mp ((hc' y).trans hx)⟩

/-- Sets that shrink to nothing on the way out. -/
lemma exists_ways [WeaklyLocallyCompactSpace X] [SigmaCompactSpace X] : ∃ V : ℕ → Set X, (∀ k, V k ∈ cocompact X) ∧ ∀ x : ℕ → X, (∀ k, x k ∈ V k) → Tendsto x atTop (cocompact X) := by
  let K : CompactExhaustion X := default
  refine ⟨fun k => (K k)ᶜ, fun k => (K.isCompact k).compl_mem_cocompact, fun x hx => (hasBasis_cocompact.tendsto_right_iff).mpr fun C hC => ?_⟩
  obtain ⟨n, hn⟩ := K.exists_superset_of_isCompact hC
  filter_upwards [eventually_ge_atTop n] with k hk h'
  exact hx k (K.subset hk (hn h'))

theorem ends_sequences [WeaklyLocallyCompactSpace X] [SigmaCompactSpace X] [NoncompactSpace X] (h : Ends f B) :
    (∀ x : ℕ → X, Tendsto x atTop (cocompact X) → limsup (fun k => (f (x k) : EReal)) atTop ≤ B) ∧
      ∃ x : ℕ → X, Tendsto x atTop (cocompact X) ∧ Tendsto (fun k => (f (x k) : EReal)) atTop (𝓝 B) := by
  have up : ∀ x : ℕ → X, Tendsto x atTop (cocompact X) → ∀ y : EReal, B < y → ∀ᶠ k in atTop, (f (x k) : EReal) < y := fun x hx y hy => by
    obtain ⟨M, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hy
    exact (hx.eventually (h.below M h1)).mono fun k hk => (EReal.coe_lt_coe_iff.mpr hk).trans h2
  refine ⟨fun x hx => le_of_forall_gt_imp_ge_of_dense fun y hy => limsup_le_of_le (by isBoundedDefault) ((up x hx y hy).mono fun k h => h.le), ?_⟩
  obtain ⟨V, hV, hV'⟩ := exists_ways (X := X)
  rcases eq_or_ne B ⊥ with hB | hB
  · choose x hx' using fun k => (cocompact X).nonempty_of_mem (hV k)
    have hx := hV' x hx'
    refine ⟨x, hx, tendsto_order.mpr ⟨fun y hy => ?_, up x hx⟩⟩
    rw [hB] at hy; exact absurd hy not_lt_bot
  · obtain ⟨y, -, hy, hlim⟩ := exists_seq_strictMono_tendsto' (bot_lt_iff_ne_bot.mpr hB)
    have ex : ∀ k : ℕ, ∃ x, x ∈ V k ∧ y k < (f x : EReal) := fun k => by
      obtain ⟨z, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (hy k).2
      obtain ⟨x, h3, h4⟩ := ((h.near z h2).and_eventually (hV k)).exists
      exact ⟨x, h4, h1.trans (EReal.coe_lt_coe_iff.mpr h3)⟩
    choose x hx hxy using ex
    have out : Tendsto x atTop (cocompact X) := hV' x hx
    exact ⟨x, out, tendsto_order.mpr ⟨fun z hz => (hlim.eventually (lt_mem_nhds hz)).mono fun k hk => hk.trans (hxy k), up x out⟩⟩

/-- An ultrafilter has a limit on the line with its two ends. -/
lemma ultra_ends {α : Type*} (u : Ultrafilter α) (g : α → ℝ) : Tendsto g u atTop ∨ Tendsto g u atBot ∨ ∃ x, Tendsto g u (𝓝 x) := by
  obtain ⟨x, -, hx⟩ := (isCompact_univ (X := EReal)).ultrafilter_le_nhds (u.map fun k => (g k : EReal)) (by simp)
  have hx : Tendsto (fun k => (g k : EReal)) u (𝓝 x) := hx
  induction x with
  | bot => exact .inr (.inl (EReal.tendsto_coe_nhds_bot_iff.mp hx))
  | top => exact .inl (EReal.tendsto_coe_nhds_top_iff.mp hx)
  | coe x => exact .inr (.inr ⟨x, EReal.tendsto_coe.mp hx⟩)

/-- To show that `f` ends no higher than `B` it is enough to look along ultrafilters that go out. -/
lemma below_of_ultra {M : ℝ} (h : ∀ u : Ultrafilter X, (u : Filter X) ≤ cocompact X → (∀ᶠ x in (u : Filter X), M ≤ f x) → (M : EReal) ≤ B) (hM : B < M) : ∀ᶠ x in cocompact X, f x < M := by
  by_contra hc
  have hf : ∃ᶠ x in cocompact X, M ≤ f x := fun hn => hc (hn.mono fun x hx => not_le.mp hx)
  haveI : (cocompact X ⊓ 𝓟 {x | M ≤ f x}).NeBot := frequently_iff_neBot.mp hf
  let u := Ultrafilter.of (cocompact X ⊓ 𝓟 {x | M ≤ f x})
  have hu : (u : Filter X) ≤ cocompact X ⊓ 𝓟 {x | M ≤ f x} := Ultrafilter.of_le _
  exact absurd hM (not_lt.mpr (h u (hu.trans inf_le_left) (le_principal_iff.mp (hu.trans inf_le_right))))

/-- What goes out does not come near to a point. -/
lemma out_not_near [LocallyCompactSpace X] {u : Filter X} [u.NeBot] (h : u ≤ cocompact X) (x : X) : ¬ u ≤ 𝓝 x := fun hx => by
  have : u ≤ 𝓝 x ⊓ cocompact X := le_inf hx h
  rw [(disjoint_nhds_cocompact x).eq_bot] at this
  exact NeBot.ne' (le_bot_iff.mp this)

end Surpyval.TruncatedGoesOut
