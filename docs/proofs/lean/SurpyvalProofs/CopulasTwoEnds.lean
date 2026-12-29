import Mathlib

/-!
# A sum of logs near an end of the range, and a range with two open ends

What Theorem 1 of `docs/proofs/copulas.rst` needs for the Gaussian and the Frank copula of two
series. `θ` tends to infinity at the end. The log of a row's likelihood is a power times `log θ`, a
constant and what tends to 0 (`Goes`), or it falls at least as `-d θ` (`Dies`).
-/

open Set Filter Topology

namespace Surpyval.CopulasTwoEnds

variable {ι : Type*} {l : Filter ι} {θ : ι → ℝ}

/-- The log of `f` is `p log θ`, a constant, and what tends to 0. -/
def Goes (l : Filter ι) (θ f : ι → ℝ) (p : ℝ) : Prop :=
  ∃ c, Tendsto (fun i => Real.log (f i) - p * Real.log (θ i)) l (𝓝 c)

/-- The log of `f` falls at least as `-d θ`. -/
def Dies (l : Filter ι) (θ f : ι → ℝ) : Prop :=
  ∃ c N d : ℝ, 0 < d ∧ ∀ᶠ i in l, Real.log (f i) ≤ c + N * Real.log (θ i) - d * θ i

/-- The sum of the logs, by weight. -/
noncomputable def total (rows : List (ℝ × (ι → ℝ))) (i : ι) : ℝ :=
  (rows.map fun r => r.1 * Real.log (r.2 i)).sum

lemma upper {rows : List (ℝ × (ι → ℝ))} (hn : ∀ r ∈ rows, 0 < r.1)
    (h : ∀ r ∈ rows, (∃ p, Goes l θ r.2 p) ∨ Dies l θ r.2) : ∃ c N d : ℝ, 0 ≤ d ∧
      ((∃ r ∈ rows, Dies l θ r.2) → 0 < d) ∧
      ∀ᶠ i in l, total rows i ≤ c + N * Real.log (θ i) - d * θ i := by
  induction rows with
  | nil => exact ⟨0, 0, 0, le_rfl, by simp, Eventually.of_forall fun i => by simp [total]⟩
  | cons r rows ih =>
    obtain ⟨c, N, d, hd, hd', e⟩ := ih (fun q hq => hn q (List.mem_cons_of_mem _ hq))
      fun q hq => h q (List.mem_cons_of_mem _ hq)
    have n0 := hn r List.mem_cons_self
    by_cases hr : Dies l θ r.2
    · obtain ⟨c', N', d', hd1, e'⟩ := hr
      refine ⟨r.1 * c' + c, r.1 * N' + N, r.1 * d' + d, by positivity,
        fun _ => by have := mul_pos n0 hd1; linarith, ?_⟩
      filter_upwards [e, e'] with i a b
      have := mul_le_mul_of_nonneg_left b n0.le
      simp only [total, List.map_cons, List.sum_cons] at a ⊢
      nlinarith
    · obtain ⟨p, c', hc⟩ := (h r List.mem_cons_self).resolve_right hr
      refine ⟨r.1 * (c' + 1) + c, r.1 * p + N, d, hd, ?_, ?_⟩
      · rintro ⟨q, hq, hq'⟩
        rcases List.mem_cons.mp hq with rfl | hq
        · exact absurd hq' hr
        · exact hd' ⟨q, hq, hq'⟩
      · filter_upwards [e, hc.eventually_lt_const (lt_add_one c')] with i a b
        have := mul_le_mul_of_nonneg_left b.le n0.le
        simp only [total, List.map_cons, List.sum_cons] at a ⊢
        nlinarith

/-- One row that dies takes the sum to minus infinity. -/
theorem total_dies (hθ : Tendsto θ l atTop) {rows : List (ℝ × (ι → ℝ))} (hn : ∀ r ∈ rows, 0 < r.1)
    (h : ∀ r ∈ rows, (∃ p, Goes l θ r.2 p) ∨ Dies l θ r.2) (hd : ∃ r ∈ rows, Dies l θ r.2) :
    Tendsto (total rows) l atBot := by
  obtain ⟨c, N, d, -, d0, e⟩ := upper hn h
  have d0 := d0 hd
  have lim : Tendsto (fun x : ℝ => c + N * Real.log x - d * x) atTop atBot := by
    have o := (Real.isLittleO_log_id_atTop.const_mul_left N).def (half_pos d0)
    refine tendsto_atBot_mono' atTop ?_ (tendsto_atBot_add_const_left atTop c
      (tendsto_neg_atTop_atBot.comp (tendsto_id.const_mul_atTop (half_pos d0))))
    filter_upwards [o, eventually_ge_atTop 0] with x h1 h2
    simp only [id, Real.norm_eq_abs, abs_of_nonneg h2] at h1
    simp only [Function.comp, id]
    linarith [le_abs_self (N * Real.log x)]
  exact tendsto_atBot_mono' l e (lim.comp hθ)

/-- Rows that all go: the sum is `S log θ`, a constant, and what tends to 0, with `S` the sum of the
powers by weight. -/
theorem total_goes {rows : List (ℝ × (ι → ℝ))} {p : (ℝ × (ι → ℝ)) → ℝ}
    (h : ∀ r ∈ rows, Goes l θ r.2 (p r)) :
    ∃ c, Tendsto (fun i => total rows i - (rows.map fun r => r.1 * p r).sum * Real.log (θ i)) l
      (𝓝 c) := by
  induction rows with
  | nil => exact ⟨0, by simpa [total] using tendsto_const_nhds⟩
  | cons r rows ih =>
    obtain ⟨c, hc⟩ := ih fun q hq => h q (List.mem_cons_of_mem _ hq)
    obtain ⟨c', hc'⟩ := h r List.mem_cons_self
    refine ⟨r.1 * c' + c, ((hc'.const_mul r.1).add hc).congr fun i => ?_⟩
    simp only [total, List.map_cons, List.sum_cons]; ring

/-! ## Two open ends -/

/-- **The last statement of Theorem 1** of copulas.rst for a range with two open ends. `l₁`, `l₂` are
the ways to the ends, and `B₁`, `B₂` the limits there, minus and plus infinity among them. There is a
best answer exactly if some parameter is at least as good as both. -/
theorem two_ends {f : ℝ → ℝ} {I : Set ℝ} (hc : ContinuousOn f I) {l₁ l₂ : Filter ℝ} [NeBot l₁]
    [NeBot l₂] (h₁ : l₁ ≤ 𝓟 I) (h₂ : l₂ ≤ 𝓟 I)
    (cover : ∀ U ∈ l₁, ∀ V ∈ l₂, ∃ K ⊆ I, IsCompact K ∧ I ⊆ K ∪ U ∪ V) {B₁ B₂ : EReal}
    (t₁ : Tendsto (fun r => (f r : EReal)) l₁ (𝓝 B₁))
    (t₂ : Tendsto (fun r => (f r : EReal)) l₂ (𝓝 B₂)) :
    (∃ r ∈ I, ∀ s ∈ I, f s ≤ f r) ↔ ∃ r ∈ I, max B₁ B₂ ≤ f r := by
  constructor
  · rintro ⟨r, hr, h⟩
    have up : ∀ l : Filter ℝ, l ≤ 𝓟 I → ∀ᶠ s in l, (f s : EReal) ≤ f r := fun l hl => by
      filter_upwards [hl (mem_principal_self I)] with s hs using EReal.coe_le_coe_iff.mpr (h s hs)
    exact ⟨r, hr, max_le (le_of_tendsto t₁ (up l₁ h₁)) (le_of_tendsto t₂ (up l₂ h₂))⟩
  · rintro ⟨r, hr, h⟩
    by_cases hx : ∃ x ∈ I, max B₁ B₂ < f x
    · obtain ⟨x, hx, hlt⟩ := hx
      obtain ⟨K, hK, cK, hI⟩ := cover _ (t₁.eventually_lt_const ((le_max_left _ _).trans_lt hlt)) _
        (t₂.eventually_lt_const ((le_max_right _ _).trans_lt hlt))
      have far : ∀ s ∈ I, s ∉ K → f s < f x := by
        intro s hs hsK
        rcases hI hs with (h | h) | h
        · exact absurd h hsK
        · exact EReal.coe_lt_coe_iff.mp h
        · exact EReal.coe_lt_coe_iff.mp h
      have xK : x ∈ K := by
        by_contra hn; exact lt_irrefl _ (far x hx hn)
      obtain ⟨y, hy, hmax⟩ := cK.exists_isMaxOn ⟨x, xK⟩ (hc.mono hK)
      refine ⟨y, hK hy, fun s hs => ?_⟩
      by_cases hsK : s ∈ K
      · exact hmax hsK
      · exact (far s hs hsK).le.trans (hmax xK)
    · push Not at hx
      exact ⟨r, hr, fun s hs => EReal.coe_le_coe_iff.mp ((hx s hs).trans h)⟩

/-- The two ends of an open stretch. -/
lemma cover_stretch {a b : ℝ} : ∀ U ∈ 𝓝[>] a, ∀ V ∈ 𝓝[<] b, ∃ K ⊆ Ioo a b, IsCompact K ∧
    Ioo a b ⊆ K ∪ U ∪ V := by
  intro U hU V hV
  obtain ⟨x, hx, hU⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp hU
  obtain ⟨y, hy, hV⟩ := mem_nhdsLT_iff_exists_Ioo_subset.mp hV
  refine ⟨Icc x y ∩ Ioo a b ∩ Icc x y, fun z hz => hz.1.2, ?_, ?_⟩
  · have : Icc x y ∩ Ioo a b ∩ Icc x y = Icc x y := by
      ext z
      simp only [mem_inter_iff, mem_Icc, mem_Ioo]
      constructor
      · exact fun h => h.2
      · exact fun h => ⟨⟨h, (mem_Ioi.mp hx).trans_le h.1, h.2.trans_lt (mem_Iio.mp hy)⟩, h⟩
    rw [this]; exact isCompact_Icc
  · intro z hz
    rcases lt_or_ge z x with h | h
    · exact Or.inl (Or.inr (hU ⟨hz.1, h⟩))
    rcases lt_or_ge y z with h' | h'
    · exact Or.inr (hV ⟨h', hz.2⟩)
    · exact Or.inl (Or.inl ⟨⟨⟨h, h'⟩, hz⟩, ⟨h, h'⟩⟩)

/-- The two ends of the line. -/
lemma cover_line : ∀ U ∈ (atBot : Filter ℝ), ∀ V ∈ (atTop : Filter ℝ), ∃ K ⊆ (univ : Set ℝ),
    IsCompact K ∧ (univ : Set ℝ) ⊆ K ∪ U ∪ V := by
  intro U hU V hV
  obtain ⟨x, hx⟩ := mem_atBot_sets.mp hU
  obtain ⟨y, hy⟩ := mem_atTop_sets.mp hV
  refine ⟨Icc x y, subset_univ _, isCompact_Icc, fun z _ => ?_⟩
  rcases le_total z x with h | h
  · exact Or.inl (Or.inr (hx z h))
  rcases le_total y z with h' | h'
  · exact Or.inr (hy z h')
  · exact Or.inl (Or.inl ⟨h, h'⟩)

/-- What the limit at an end is, of a sum of rows that go or die. -/
theorem end_limit (hθ : Tendsto θ l atTop) {rows : List (ℝ × (ι → ℝ))} (hn : ∀ r ∈ rows, 0 < r.1)
    {p : (ℝ × (ι → ℝ)) → ℝ} {out : (ℝ × (ι → ℝ)) → Prop}
    (h1 : ∀ r ∈ rows, ¬out r → Goes l θ r.2 (p r)) (h2 : ∀ r ∈ rows, out r → Dies l θ r.2) :
    ∃ B : EReal, Tendsto (fun i => (total rows i : EReal)) l (𝓝 B) ∧
      ((∃ r ∈ rows, out r) → B = ⊥) ∧
      ((∀ r ∈ rows, ¬out r) →
        (0 < (rows.map fun r => r.1 * p r).sum → B = ⊤) ∧
        ((rows.map fun r => r.1 * p r).sum < 0 → B = ⊥) ∧
        ((rows.map fun r => r.1 * p r).sum = 0 → B ≠ ⊥ ∧ B ≠ ⊤)) := by
  classical
  by_cases h : ∃ r ∈ rows, out r
  · obtain ⟨r, hr, ho⟩ := h
    refine ⟨⊥, EReal.tendsto_coe_nhds_bot_iff.mpr (total_dies hθ hn (fun q hq => ?_)
      ⟨r, hr, h2 r hr ho⟩), fun _ => rfl, fun h' => absurd ho (h' r hr)⟩
    by_cases hq' : out q
    · exact Or.inr (h2 q hq hq')
    · exact Or.inl ⟨_, h1 q hq hq'⟩
  · push Not at h
    obtain ⟨c, hc⟩ := total_goes (p := p) fun r hr => h1 r hr (h r hr)
    set S := (rows.map fun r => r.1 * p r).sum
    have lg := Real.tendsto_log_atTop.comp hθ
    have back : ∀ i, total rows i - S * Real.log (θ i) + S * Real.log (θ i) = total rows i :=
      fun i => by ring
    rcases lt_trichotomy S 0 with s | s | s
    · refine ⟨⊥, EReal.tendsto_coe_nhds_bot_iff.mpr
        ((hc.add_atBot (lg.const_mul_atTop_of_neg s)).congr back), fun _ => rfl, fun _ =>
        ⟨fun h => absurd h (not_lt.mpr s.le), fun _ => rfl, fun h => absurd h s.ne⟩⟩
    · refine ⟨(c : EReal), (continuous_coe_real_ereal.tendsto c).comp (by simpa [s] using hc),
        fun ⟨r, hr, ho⟩ => absurd ho (h r hr), fun _ => ⟨fun h => absurd h (by simp [s]),
        fun h => absurd h (by simp [s]), fun _ => ⟨EReal.coe_ne_bot c, EReal.coe_ne_top c⟩⟩⟩
    · refine ⟨⊤, EReal.tendsto_coe_nhds_top_iff.mpr
        ((hc.add_atTop (lg.const_mul_atTop s)).congr back),
        fun ⟨r, hr, ho⟩ => absurd ho (h r hr), fun _ => ⟨fun _ => rfl,
        fun h => absurd h (not_lt.mpr s.le), fun h => absurd h s.ne'⟩⟩

end Surpyval.CopulasTwoEnds
