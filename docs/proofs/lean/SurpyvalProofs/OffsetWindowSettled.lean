import SurpyvalProofs.OffsetWindowBest
import SurpyvalProofs.OffsetWindowPassed
import SurpyvalProofs.OffsetWindowCorner
import SurpyvalProofs.OffsetWindowSharp

/-!
# The best Weibull with an offset in windows: how the ceilings settle a strip

What Theorem 11h (a) of `docs/proofs/offsets_mixtures.rst` asks of a strip (`Strip.Settled` in `OffsetWindowBest.lean`), from the theorems before it.

* `settled_large`: every `b ≥ b₀` of a strip, from the sums of Theorem 11f over the stretches of places.
* `settled_cell`: a cell, from a ceiling on the function of Theorem 11d that Theorem 11e (b) makes of it, each row with a set `V i` of held ages of its own; `settled_cell_ceiling` is that with the ceiling of
  Theorem 11d (a), for a cell with two sides in which the ages of a row that the offset reaches are in its set or are those of Theorem 11e (c). `cell_of` is such a cell in the coordinates `(s, b)`.
  With Theorem 11d (b) and (c): `OffsetWindowJoined.lean`.
* `settled_corner_sum`: the corner of small `s` and `b`, from the numbers of Theorem 11g (a); `settled_corner` that there is such a corner for every `M`, where a row makes the log-likelihood go to minus
  infinity there.
* `settled_can_hold`: where there is a ceiling there are such strips.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetWindow

variable {ι : Type*} [Fintype ι] {rows : ι → WindowRow}

/-- Before `s∞` the offset is before the first known age. -/
lemma before_last {m u e0 s : ℝ} (hu : 0 < u) (hm : e0 < m) (hs : s < lastPlace m u e0) : 0 < 1 + s * ((e0 - m) / u) := by
  have hd : (e0 - m) / u < 0 := div_neg_of_neg_of_pos (by linarith) hu
  have h := mul_lt_mul_of_neg_right hs hd
  have e : lastPlace m u e0 * ((e0 - m) / u) = -1 := by unfold lastPlace; exact div_mul_cancel₀ _ hd.ne
  linarith

/-- **Large shapes**: the sums of Theorem 11f over the stretches of places settle every `b ≥ b₀` of the strip. -/
theorem settled_large {c : PlaceCell} (hr : ∀ i, (rows i).Legal) (hm : c.e₀ < c.m) {t : ℕ → ℝ} {n : ℕ} (ht0 : t 0 = c.T₀) (ht : ∀ i < n, t i < t (i + 1)) (hg : (c.on ⊥ c.T₀).Good rows) {M : ℝ}
    (hM : ∀ (T₁ : WithBot ℝ) (T₂ : WithTop ℝ), (T₁ = ⊥ ∧ T₂ = c.T₀ ∨ (∃ i < n, T₁ = t i ∧ T₂ = t (i + 1)) ∨ T₁ = t n ∧ T₂ = ⊤) → ∃ k lam, (c.on T₁ T₂).Sums rows k lam ∧
      ∑ i, (rows i).n * (c.on T₁ T₂).ceil (rows i) (lam i) (k i) ≤ M) :
    ∀ s ∈ Icc c.s₁ c.s₂, 0 < s → s < lastPlace c.m c.u c.e₀ → ∀ b, c.b₀ ≤ b → s ≤ b → ∀ a, chartWindow rows c.m c.u s a b ≤ M :=
  fun _ hs _ hl _ hb hsb _ => PlaceCell.sharp_strip hr ht0 ht hg hM hs (before_last (hg.unit : 0 < c.u) hm hl) hb hsb

/-- A cell in the coordinates `(s, b)`. -/
def cell_of (c : WindowCell) : Set (ℝ × ℝ) := (fun ω => (ω.1, c.b ω)) '' c.Ω

/-- **A cell**: a ceiling on the function that Theorem 11e (b) makes of it is one on the log-likelihood, at every scale. -/
theorem settled_cell {c : WindowCell} {V : ι → Set ℝ} (hg : c.Good) (hr : ∀ i, (rows i).Legal) (hf : ∀ i, (c.holding (V i)).Fits (rows i))
    (hC : ∀ i, (c.holding (V i)).Clear (rows i)) {e0 : ℝ} (hm : e0 < c.m) (h0 : FirstKnown rows e0)
    {P : ℝ × ℝ → ℝ} {M : ℝ} (hM : ∀ ω ∈ c.Ω, ∀ x, 0 < x → (c.toSum V P rows).f ω x ≤ M) :
    ∀ p ∈ cell_of c, 0 < p.1 → p.1 < lastPlace c.m c.u e0 → p.1 ≤ p.2 → ∀ a, chartWindow rows c.m c.u p.1 a p.2 ≤ M := by
  rintro _ ⟨ω, hω, rfl⟩ - hl - a
  refine (WindowCell.chart_le_sum hg hr hf hC P hω (fun i t ht => ?_) a).trans (hM ω hω _ (exp_pos _))
  have h1 := h0.1 i
  rw [ht] at h1
  exact WindowCell.ahead_later hg hω (WithTop.coe_le_coe.mp h1) (before_last hg.unit hm hl)

/-- **A cell, with the ceiling of Theorem 11d (a).** The conditions on the function are those of `cell_ceiling`; that it is concave in the scale and that its parts are smooth is proved. -/
theorem settled_cell_ceiling {c : WindowCell} {V : ι → Set ℝ} {lo hi ω0 : ℝ × ℝ} (hΩ : c.Ω = Icc lo hi) (h1 : lo.1 < hi.1) (h2 : lo.2 < hi.2) (hin : ω0 ∈ Icc lo hi) (hg : c.Good) (hr : ∀ i, (rows i).Legal)
    (hf : ∀ i, (c.holding (V i)).Fits (rows i)) (hC : ∀ i, (c.holding (V i)).Clear (rows i)) {e0 : ℝ} (hm : e0 < c.m) (h0 : FirstKnown rows e0) (hlaw : ∃ ω ∈ c.Ω, ω.1 < lastPlace c.m c.u e0) {P : ℝ × ℝ → ℝ} (hP : ContDiff ℝ 2 P) :
    ∃ φ' ζ', GradOn (Icc lo hi) (c.toSum V P rows).φ φ' ∧ (∀ j, GradOn (Icc lo hi) ((c.toSum V P rows).ζ j) (ζ' j)) ∧
      ∀ {𝒦 : Set (ℝ × ℝ × ℝ)}, (c.toSum V P rows).BendsWithin (Icc lo hi) ω0 𝒦 → ∀ {κ₁ κ₂ μ ρ C : ℝ},
        (∀ ω ∈ Icc lo hi, |(c.toSum V P rows).gradS ζ' ω (1, 0)| ≤ κ₁ ∧ |(c.toSum V P rows).gradS ζ' ω (0, 1)| ≤ κ₂) → 0 < μ →
        (∀ ω ∈ Icc lo hi, ∀ x, 0 < x → |x - 1| ≤ ρ → μ ≤ -deriv (deriv ((c.toSum V P rows).f ω)) x) →
        ((∀ ω ∈ Icc lo hi, |(c.toSum V P rows).S ω| ≤ ρ * μ) ∨ 1 ≤ ρ ∧ ∀ ω ∈ Icc lo hi, (c.toSum V P rows).S ω ≤ ρ * μ) →
        (∀ ω ∈ Icc lo hi, ∀ K ∈ 𝒦, (c.toSum V P rows).gradF φ' ζ' ω0 (ω - ω0) + quadForm K (ω - ω0) / 2 +
          (|(c.toSum V P rows).S ω0| + κ₁ * |(ω - ω0).1| + κ₂ * |(ω - ω0).2|) ^ 2 / (2 * μ) ≤ C) →
        ∀ p ∈ cell_of c, 0 < p.1 → p.1 < lastPlace c.m c.u e0 → p.1 ≤ p.2 → ∀ a, chartWindow rows c.m c.u p.1 a p.2 ≤ (c.toSum V P rows).F ω0 + C := by
  obtain ⟨ω1, hω1, hl1⟩ := hlaw
  have known : ∃ ω ∈ c.Ω, ∀ i, c.KnownAt (rows i) ω := ⟨ω1, hω1, fun i t ht => by
    have h3 := h0.1 i
    rw [ht] at h3
    exact WindowCell.ahead_later hg hω1 (WithTop.coe_le_coe.mp h3) (before_last hg.unit hm hl1)⟩
  obtain ⟨s1, s2⟩ := WindowCell.changed_smooth hg hr hf hC known hP
  have conc : ∀ ω ∈ c.Ω, ConcaveOn ℝ (Ioi 0) ((c.toSum V P rows).f ω) := fun ω hω => WindowCell.changed_concave hg hr hf hC known P hω
  rw [hΩ] at s1 s2 conc
  refine ⟨_, _, s1.gradOn h1 h2, fun j => (s2 j).gradOn h1 h2, fun {𝒦} hK {κ₁ κ₂ μ ρ C} hκ hμ hcurve near hC' => ?_⟩
  refine settled_cell hg hr hf hC hm h0 (P := P) ?_
  rw [hΩ]
  exact cell_ceiling conc (s1.gradOn h1 h2) (fun j => (s2 j).gradOn h1 h2) hin hK hκ hμ hcurve near hC'

/-- **The corner, with the numbers of Theorem 11g (a)**: the cell `s ≤ s₂`, `b ≤ b₀`, on which the offset reaches none of the ages, is settled for every `M` that the sum of the numbers is at most, for all its `s`. -/
theorem settled_corner_sum {m u e0 s₂ b₀ M : ℝ} (hu : 0 < u) (hr : ∀ i, (rows i).Legal)
    (ahead : ∀ s ∈ Icc 0 s₂, ∀ i, ∀ t : ℝ, (rows i).l = t ∨ (rows i).known = t ∨ (∃ q, (rows i).seen = .range t q) → 0 < 1 + s * ((t - m) / u))
    (hM : ∀ s ∈ Icc 0 s₂, ∑ i, (rows i).n * cornerTop m u s b₀ (rows i) ≤ M) :
    ∀ p ∈ Icc 0 s₂ ×ˢ Iic b₀, 0 < p.1 → p.1 < lastPlace m u e0 → p.1 ≤ p.2 → ∀ a, chartWindow rows m u p.1 a p.2 ≤ M :=
  fun _ hp h1 _ h2 a => (corner_sum hu hr hp.1.1 (h1.trans_le h2) hp.2 (ahead _ hp.1) a).trans (hM _ hp.1)

/-- **The corner**: with a row as in Theorem 11g (a), for every `M` there are `s₂` and `b₀` above `0` so that the cell `s ≤ s₂`, `b ≤ b₀` is settled for `M`. -/
theorem settled_corner {m u e0 : ℝ} (hu : 0 < u) (hr : ∀ i, (rows i).Legal) (hf : ∃ i, (rows i).Falls) (M : ℝ) : ∃ s₂ > 0, ∃ b₀ > 0, ∀ p ∈ Icc 0 s₂ ×ˢ Iic b₀, 0 < p.1 → p.1 < lastPlace m u e0 →
    p.1 ≤ p.2 → ∀ a, chartWindow rows m u p.1 a p.2 ≤ M := by
  obtain ⟨s₂, h1, b₀, h2, h⟩ := corner_falls hu hr hf m M
  exact ⟨s₂, h1, b₀, h2, fun p hp h3 _ h4 a => h p.1 hp.1 p.2 ⟨h3.trans_le h4, hp.2⟩ a⟩

/-- What Theorem 11h (a) asks for can always be had where there is a ceiling: if no Weibull with an offset and a shape of 1 or more is above `M`, one strip with one cell is settled. So the conditions of
`offsets_by_cells` hold for some strips exactly if its conclusion does. -/
theorem settled_can_hold {m u e0 M : ℝ} (hu : 0 < u) (hm : e0 < m) (h0 : FirstKnown rows e0) (hM : ∀ y ∈ heights rows, y + exactCount rows * log u ≤ M) :
    (⟨0, lastPlace m u e0, 1, {univ}⟩ : Strip).Settled rows m u e0 M := by
  have all : ∀ s, 0 < s → s < lastPlace m u e0 → ∀ b, s ≤ b → ∀ a, chartWindow rows m u s a b ≤ M := fun s hs hl b hb a => by
    have hg : Before rows (m - u / s) := (before_iff h0 _).mpr ((ahead_iff hu hs).mp (before_last hu hm hl))
    rw [chart_is_weibull hu hs (hs.trans_le hb) hg]
    exact hM _ ⟨_, _, _, hg, mul_pos hu (farScale_pos hs a b), (one_le_div hs).mpr hb, rfl⟩
  exact ⟨fun s _ h1 h2 b _ h3 a => all s h1 h2 b h3 a, fun _ _ p _ h1 h2 h3 a => all _ h1 h2 _ h3 a, fun s _ b _ _ => ⟨univ, rfl, mem_univ _⟩⟩

end Surpyval.OffsetWindow
