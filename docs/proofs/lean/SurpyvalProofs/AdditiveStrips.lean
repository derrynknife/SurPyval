import SurpyvalProofs.AdditivePeak
import SurpyvalProofs.BoxHalving

/-!
# Additive hazards: what the code has checked when it reports a peak

`_peak.py` covers a range of spreads by strips, and each strip by two far regions (Theorem A8) and boxes that it halves (Theorem A7). `strip_nowhere_above`: if every number
that it worked out is at most the level, no fit of the strip is above it. `additive_peak_checked` puts Theorem A9 of `docs/proofs/additive_distributional.rst` on that:
all that it asks is those numbers. `near_balance` is what the page says of `μ` that do not balance quite.

`InHand` are the numbers that the code has in the place of a balanced `μ`: no less than some that balance, and a constant for the ceiling. The rounding of each sum is not
here: the numbers are taken as real numbers.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveStrips

open Surpyval.AdditiveDefinitions Surpyval.AdditiveCeiling Surpyval.AdditiveCeilingFar Surpyval.AdditivePeak

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-! ## The numbers in hand -/

/-- Numbers `m` no less than some `μ` that balance, and a `c` no less than the constant of the ceiling of `μ`. -/
def InHand (D : AddData ι p) (m : ι → ℝ) (c : ℝ) : Prop :=
  ∃ μ, Balanced D μ ∧ (∀ i ∈ D.failed, μ i ≤ m i) ∧ -∑ i ∈ D.failed, D.n i * (1 + log (μ i)) ≤ c

/-- What the page says of **Theorem A7**, for `μ` that do not balance quite. Say that `μ > 0` misses the balance by `r`, and that `w` solves `(sum n μ ^ 2 z z') w = r`. If
no `δ i = μ i ^ 2 |w' z i|` is above a hundredth of `μ i`, the numbers `μ + δ` with the constant `-sum n (1 + log μ) + 1.02 sum n δ / μ` are as good as balanced ones. -/
theorem near_balance {D : AddData ι p} (hD : D.Legal) {μ : ι → ℝ} (hμ : ∀ i ∈ D.failed, 0 < μ i) {w : Fin p → ℝ}
    (hw : ∑ i ∈ D.failed, (D.n i * μ i ^ 2 * (w ⬝ᵥ D.z i)) • D.z i = ∑ i, (D.n i * D.x i) • D.z i - ∑ i ∈ D.failed, (D.n i * μ i) • D.z i)
    {δ : ι → ℝ} (hδ : ∀ i ∈ D.failed, μ i ^ 2 * |w ⬝ᵥ D.z i| ≤ δ i) (hsmall : ∀ i ∈ D.failed, δ i ≤ μ i / 100) :
    InHand D (fun i => μ i + δ i) (-∑ i ∈ D.failed, D.n i * (1 + log (μ i)) + 102 / 100 * ∑ i ∈ D.failed, D.n i * (δ i / μ i)) := by
  have hab : ∀ i ∈ D.failed, |μ i ^ 2 * (w ⬝ᵥ D.z i)| ≤ δ i := fun i hi => by rw [abs_mul, abs_of_nonneg (sq_nonneg _)]; exact hδ i hi
  refine ⟨fun i => μ i + μ i ^ 2 * (w ⬝ᵥ D.z i), ⟨fun i hi => ?_, ?_⟩, fun i hi => by linarith [(abs_le.1 (hab i hi)).2], ?_⟩
  · have := (abs_le.1 (hab i hi)).1; have := hsmall i hi; have := hμ i hi; linarith
  · have : ∑ i ∈ D.failed, (D.n i * (μ i + μ i ^ 2 * (w ⬝ᵥ D.z i))) • D.z i = ∑ i ∈ D.failed, (D.n i * μ i) • D.z i + ∑ i ∈ D.failed, (D.n i * μ i ^ 2 * (w ⬝ᵥ D.z i)) • D.z i := by
      rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by rw [← add_smul]; congr 1; ring
    rw [this, hw]; abel
  · rw [Finset.mul_sum, ← Finset.sum_neg_distrib, ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i hi => ?_
    have h0 := hμ i hi
    have h1 := hab i hi
    have h2 : δ i / μ i ≤ 1 / 100 := by rw [div_le_iff₀ h0]; linarith [hsmall i hi]
    set t := μ i * (w ⬝ᵥ D.z i) with ht
    have h3 : |t| ≤ δ i / μ i := by
      have : μ i ^ 2 * (w ⬝ᵥ D.z i) = t * μ i := by rw [ht]; ring
      rw [this, abs_mul, abs_of_pos h0] at h1
      rwa [le_div_iff₀ h0]
    have ht1 := abs_le.1 (h3.trans h2)
    have h4 : 0 < 1 + t := by linarith [ht1.1]
    have e : log (μ i + μ i ^ 2 * (w ⬝ᵥ D.z i)) = log (μ i) + log (1 + t) := by rw [← log_mul h0.ne' h4.ne']; congr 1; rw [ht]; ring
    -- `-log (1 + t) ≤ 1.02 |t|`
    have h5 : -log (1 + t) ≤ 102 / 100 * |t| := by
      have := one_sub_inv_le_log_of_pos h4
      have h6 : (1 + t)⁻¹ - 1 ≤ 102 / 100 * |t| := by
        rw [sub_le_iff_le_add, inv_le_iff_one_le_mul₀ h4]
        rcases abs_cases t with ⟨a, _⟩ | ⟨a, _⟩ <;> rw [a] <;> nlinarith [ht1.1, ht1.2]
      linarith
    rw [e]
    have h7 : -log (1 + t) ≤ 102 / 100 * (δ i / μ i) := h5.trans (by linarith)
    have := mul_le_mul_of_nonneg_left h7 (hD.n_pos i).le
    linarith

/-- What the code works out at a corner `(da, ds)` of a box around `(a0, s0)`, without the constant. -/
noncomputable def cornerTop (D : AddData ι p) (L : Law) (m : ι → ℝ) (a0 s0 da ds : ℝ) : ℝ :=
  ∑ i ∈ D.failed, D.n i * m i * (lineBase L a0 s0).haz (D.x i) * exp (ds / s0 + q L (a0 + s0 * L.y (D.x i)) * (da + ds * L.y (D.x i))) -
    ∑ i, D.n i * (L.G (a0 + s0 * L.y (D.x i)) + L.g (a0 + s0 * L.y (D.x i)) * (da + ds * L.y (D.x i)))

lemma corner_mono (L : Law) {D : AddData ι p} (hD : D.Legal) {μ m : ι → ℝ} (h : ∀ i ∈ D.failed, μ i ≤ m i) {a0 s0 : ℝ} (hs0 : 0 < s0) (da ds : ℝ) :
    cornerTop D L μ a0 s0 da ds ≤ cornerTop D L m a0 s0 da ds := by
  refine sub_le_sub_right (Finset.sum_le_sum fun i hi => ?_) _
  have h1 : 0 ≤ (lineBase L a0 s0).haz (D.x i) := mul_nonneg (mul_nonneg hs0.le (L.g_pos _).le) (L.J_pos (hD.x_pos i)).le
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (h i hi) (hD.n_pos i).le) h1) (exp_pos _).le

/-! ## Boxes -/

/-- The check of a box: some numbers in hand put all four corners at `M` or below. -/
def BoxBelow (D : AddData ι p) (L : Law) (M a0 s0 α τ : ℝ) : Prop :=
  0 < s0 ∧ ∃ m c, InHand D m c ∧ ∀ da ∈ ({-α, α} : Set ℝ), ∀ ds ∈ ({-τ, τ} : Set ℝ), cornerTop D L m a0 s0 da ds + c ≤ M

/-- Numbers in hand that put the corners of a box at `M` or below put the log-likelihood there. -/
lemma box_below (L : Law) {D : AddData ι p} (hD : D.Legal) {M a0 s0 α τ : ℝ} (hs0 : 0 < s0) {m : ι → ℝ} {c : ℝ} (hm : InHand D m c)
    (h : ∀ da ∈ ({-α, α} : Set ℝ), ∀ ds ∈ ({-τ, τ} : Set ℝ), cornerTop D L m a0 s0 da ds + c ≤ M) :
    ∃ μ, Balanced D μ ∧ (∀ i ∈ D.failed, μ i ≤ m i) ∧ ∀ a s, 0 ≤ s → |a - a0| ≤ α → |s - s0| ≤ τ → ceil D μ (lineBase L a s) ≤ M := by
  obtain ⟨μ, h1, h2, h3⟩ := hm
  refine ⟨μ, h1, h2, fun a s hs ha hs' => ceiling_box L hD h1.1 hs0 (fun da hda ds hds => ?_) hs ha hs'⟩
  have h4 := h da hda ds hds
  have h5 := corner_mono L (a0 := a0) hD h2 hs0 da ds
  have : cornerValue D L μ a0 s0 da ds = cornerTop D L μ a0 s0 da ds - ∑ i ∈ D.failed, D.n i * (1 + log (μ i)) := rfl
  rw [this]; linarith

/-- No fit in a box that is done is above the level. -/
lemma box_nowhere_above {L : Law} {D : AddData ι p} (hD : D.Legal) {M a0 s0 α τ : ℝ} (h : BoxHalving.Halved (BoxBelow D L M) a0 s0 α τ) {a s : ℝ} (hs : 0 ≤ s) (ha : |a - a0| ≤ α)
    (hs' : |s - s0| ≤ τ) {β : Fin p → ℝ} (hf : D.Finite (lineBase L a s) β) : D.logLik (lineBase L a s) β ≤ M := by
  obtain ⟨a1, s1, α1, τ1, ⟨h0, m, c, hm, hc⟩, h1, h2⟩ := h.somewhere ha hs'
  obtain ⟨μ, h3, -, h4⟩ := box_below L hD h0 hm hc
  exact (additive_ceiling hD h3 _ hf).trans (h4 a s hs h1 h2)

/-! ## A strip -/

/-- What the code checks to the right of `A`: the box `a = A`, `s1 ≤ s ≤ s2` has its corners at `M` or below, and the ceiling falls from there: for a Weibull and a Gumbel, that
the corners without the constant are below 0; for the others the sums of Theorem A8 (3). -/
def RightDone (D : AddData ι p) (L : Law) (M A s1 s2 : ℝ) : Prop :=
  ∃ m c, InHand D m c ∧ s1 ≤ s2 ∧ 0 < s2 ∧ (∀ ds ∈ ({-((s2 - s1) / 2), (s2 - s1) / 2} : Set ℝ), cornerTop D L m A ((s1 + s2) / 2) 0 ds + c ≤ M) ∧
    ((L = .weibull ∨ L = .gumbel) ∧ (∀ ds ∈ ({-((s2 - s1) / 2), (s2 - s1) / 2} : Set ℝ), cornerTop D L m A ((s1 + s2) / 2) 0 ds < 0) ∨
      L ≠ .weibull ∧ L ≠ .gumbel ∧ ∑ i ∈ D.failed, D.n i * m i * L.J (D.x i) * s2 * slopeCap L (low L A s1 s2 (D.x i)) < ∑ i, D.n i * L.g (low L A s1 s2 (D.x i)))

/-- What it checks to the left of `A`: Theorem A8 (1). -/
def LeftDone (D : AddData ι p) (L : Law) (M A s1 s2 : ℝ) : Prop :=
  ∃ m c, InHand D m c ∧ ∑ i ∈ D.failed, D.n i * (m i * (s2 * L.g (high L A s1 s2 (D.x i)) * L.J (D.x i))) + c ≤ M

/-- A strip `s1 ≤ s ≤ s2` is done: both far regions, and the box between them. -/
def StripDone (D : AddData ι p) (L : Law) (M s1 s2 : ℝ) : Prop :=
  0 ≤ s1 ∧ ∃ A1 A2 α τ, LeftDone D L M A1 s1 s2 ∧ RightDone D L M A2 s1 s2 ∧ (A2 - A1) / 2 ≤ α ∧ (s2 - s1) / 2 ≤ τ ∧ BoxHalving.Halved (BoxBelow D L M) ((A1 + A2) / 2) ((s1 + s2) / 2) α τ

lemma left_nowhere_above {L : Law} {D : AddData ι p} (hD : D.Legal) {M A s1 s2 : ℝ} (h : LeftDone D L M A s1 s2) {a s : ℝ} (hs : 0 < s) (h1 : s1 ≤ s) (h2 : s ≤ s2) (ha : a ≤ A)
    {β : Fin p → ℝ} (hf : D.Finite (lineBase L a s) β) : D.logLik (lineBase L a s) β ≤ M := by
  obtain ⟨m, c, ⟨μ, k1, k2, k3⟩, h⟩ := h
  refine (additive_ceiling_left L hD k1 hs h1 h2 ha hf).trans (le_trans ?_ h)
  have h3 : ∑ i ∈ D.failed, D.n i * (μ i * (s2 * L.g (high L A s1 s2 (D.x i)) * L.J (D.x i)) - 1 - log (μ i)) =
      ∑ i ∈ D.failed, D.n i * (μ i * (s2 * L.g (high L A s1 s2 (D.x i)) * L.J (D.x i))) + -∑ i ∈ D.failed, D.n i * (1 + log (μ i)) := by
    rw [← sub_eq_add_neg, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [h3]
  refine add_le_add (Finset.sum_le_sum fun i hi => ?_) k3
  refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (k2 i hi) ?_) (hD.n_pos i).le
  exact mul_nonneg (mul_nonneg (hs.le.trans h2) (L.g_pos _).le) (L.J_pos (hD.x_pos i)).le

lemma right_nowhere_above {L : Law} {D : AddData ι p} (hD : D.Legal) {M A s1 s2 : ℝ} (hs1 : 0 ≤ s1) (h : RightDone D L M A s1 s2) :
    ∃ μ, Balanced D μ ∧ RightHolds D L μ A s1 s2 ∧ ∀ s, s1 ≤ s → s ≤ s2 → ∀ a, A ≤ a → ceil D μ (lineBase L a s) ≤ M := by
  obtain ⟨m, c, hm, h12, hs2, hbox, hfall⟩ := h
  have hmid : 0 < (s1 + s2) / 2 := by linarith
  have hcor : ∀ {P : ℝ → ℝ → Prop}, (∀ ds ∈ ({-((s2 - s1) / 2), (s2 - s1) / 2} : Set ℝ), P 0 ds) →
      ∀ da ∈ ({-0, 0} : Set ℝ), ∀ ds ∈ ({-((s2 - s1) / 2), (s2 - s1) / 2} : Set ℝ), P da ds := fun h da hda ds hds => by
    have : da = 0 := by simpa using hda
    rw [this]; exact h ds hds
  obtain ⟨μ, k1, k2, k3⟩ := box_below L hD hmid hm (hcor (P := fun da ds => cornerTop D L m A ((s1 + s2) / 2) da ds + c ≤ M) hbox)
  have hat : ∀ s, s1 ≤ s → s ≤ s2 → |s - (s1 + s2) / 2| ≤ (s2 - s1) / 2 := fun s a1 a2 => abs_le.2 ⟨by linarith, by linarith⟩
  have hA : ∀ s, s1 ≤ s → s ≤ s2 → ceil D μ (lineBase L A s) ≤ M := fun s a1 a2 => k3 A s (hs1.trans a1) (by simp) (hat s a1 a2)
  rcases hfall with ⟨hL, hneg⟩ | ⟨hL1, hL2, hsum⟩
  · -- the ceiling without its constant is below 0 on the line `a = A`
    have hexp : ∀ s, s1 ≤ s → s ≤ s2 → expPart D L μ A s < 0 := by
      intro s a1 a2
      set N := max (cornerTop D L m A ((s1 + s2) / 2) 0 (-((s2 - s1) / 2))) (cornerTop D L m A ((s1 + s2) / 2) 0 ((s2 - s1) / 2)) with hN
      have hN0 : N < 0 := max_lt (hneg _ (by simp)) (hneg _ (by simp))
      have h1 : ceil D μ (lineBase L A s) ≤ N - ∑ i ∈ D.failed, D.n i * (1 + log (μ i)) := by
        refine ceiling_box L hD k1.1 hmid (α := 0) (τ := (s2 - s1) / 2) (hcor (P := fun da ds => cornerValue D L μ A ((s1 + s2) / 2) da ds ≤ _) fun ds hds => ?_) (hs1.trans a1) (by simp) (hat s a1 a2)
        have h2 := corner_mono L (a0 := A) hD k2 hmid 0 ds
        have h3 : cornerTop D L m A ((s1 + s2) / 2) 0 ds ≤ N := by
          rcases hds with rfl | rfl
          exacts [le_max_left _ _, le_max_right _ _]
        have : cornerValue D L μ A ((s1 + s2) / 2) 0 ds = cornerTop D L μ A ((s1 + s2) / 2) 0 ds - ∑ i ∈ D.failed, D.n i * (1 + log (μ i)) := rfl
        rw [this]; linarith
      have h2 := ceil_exp hL D μ A A s
      rw [sub_self, exp_zero, one_mul] at h2
      linarith
    exact ⟨μ, k1, Or.inl ⟨hL, hexp⟩, fun s a1 a2 a ha => ((additive_ceiling_right_exp hL D (hexp s a1 a2)).1 a ha).trans (hA s a1 a2)⟩
  · have hsum' : ∑ i ∈ D.failed, D.n i * μ i * L.J (D.x i) * s2 * slopeCap L (low L A s1 s2 (D.x i)) < ∑ i, D.n i * L.g (low L A s1 s2 (D.x i)) := by
      refine lt_of_le_of_lt (Finset.sum_le_sum fun i hi => ?_) hsum
      have h0 : 0 ≤ slopeCap L (low L A s1 s2 (D.x i)) := by unfold slopeCap; split <;> positivity
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (k2 i hi) (hD.n_pos i).le) (L.J_pos (hD.x_pos i)).le) hs2.le) h0
    obtain ⟨ρ, hρ, hf⟩ := additive_ceiling_right hL1 hL2 hD k1.1 hs1 hsum'
    refine ⟨μ, k1, Or.inr ⟨hL1, hL2, hsum'⟩, fun s a1 a2 a ha => ?_⟩
    have := hf s a1 a2 A a le_rfl ha
    have := mul_nonneg hρ.le (sub_nonneg.2 ha)
    linarith [hA s a1 a2]

/-- **Theorems A6 to A8** of additive_distributional.rst together, as the page puts it under "What the code works out". If a strip is done with the level `M`, no fit in it, at
any place and any coefficients, is above `M`. -/
theorem strip_nowhere_above {L : Law} {D : AddData ι p} (hD : D.Legal) {M s1 s2 : ℝ} (h : StripDone D L M s1 s2) {a s : ℝ} (hs : 0 < s) (h1 : s1 ≤ s) (h2 : s ≤ s2)
    {β : Fin p → ℝ} (hf : D.Finite (lineBase L a s) β) : D.logLik (lineBase L a s) β ≤ M := by
  obtain ⟨hs1, A1, A2, α, τ, hl, hr, hα, hτ, hb⟩ := h
  rcases le_total a A1 with ha | ha
  · exact left_nowhere_above hD hl hs h1 h2 ha hf
  rcases le_total A2 a with ha' | ha'
  · obtain ⟨μ, k1, -, k2⟩ := right_nowhere_above hD hs1 hr
    exact (additive_ceiling hD k1 _ hf).trans (k2 s h1 h2 a ha')
  · exact box_nowhere_above hD hb hs.le (abs_le.2 ⟨by linarith, by linarith⟩) (abs_le.2 ⟨by linarith, by linarith⟩) hf

/-- **Theorem A9** of additive_distributional.rst, on the numbers of the code alone. Strips that cover the spreads `1 / s` with `0 < s ≤ S` are done with the level `lvl + δ`; a strip
from 0 to `ε` and one at `S` are done with a level `lo` below `lvl`, the log-likelihood of the fit in hand. Then no fit with `s ≤ S` is more than `δ` higher, and the
log-likelihood has a peak on the support, with `s` between `ε` and `S`, that is as high as the fit and at most `δ` higher. -/
theorem additive_peak_checked (L : Law) {D : AddData ι p} (hD : D.Legal) (hi : D.Independent) {ε S lo lvl δ : ℝ} (he : 0 < ε) (hlo : lo < lvl) {strips : List (ℝ × ℝ)}
    (hcover : ∀ s, 0 < s → s ≤ S → ∃ t ∈ strips, t.1 ≤ s ∧ s ≤ t.2) (hdone : ∀ t ∈ strips, StripDone D L (lvl + δ) t.1 t.2)
    (hflat : StripDone D L lo 0 ε) (hend : StripDone D L lo S S)
    (hfit : ∃ a s β, 0 < s ∧ s ≤ S ∧ D.Finite (lineBase L a s) β ∧ D.logLik (lineBase L a s) β = lvl) :
    (∀ m s β, 0 < s → s ≤ S → D.Finite (L.base m s) β → D.logLik (L.base m s) β ≤ lvl + δ) ∧
    ∃ m s β, ε < s ∧ s < S ∧ D.Finite (L.base m s) β ∧ lvl ≤ D.logLik (L.base m s) β ∧ D.logLik (L.base m s) β ≤ lvl + δ ∧
      ∀ᶠ q : ℝ × ℝ × (Fin p → ℝ) in 𝓝 (m, s, β), D.Finite (L.base q.1 q.2.1) q.2.2 → D.logLik (L.base q.1 q.2.1) q.2.2 ≤ D.logLik (L.base m s) β := by
  classical
  have hall : ∀ a s β, 0 < s → s ≤ S → D.Finite (lineBase L a s) β → D.logLik (lineBase L a s) β ≤ lvl + δ := fun a s β h1 h2 hf => by
    obtain ⟨t, ht, t1, t2⟩ := hcover s h1 h2
    exact strip_nowhere_above hD (hdone t ht) h1 t1 t2 hf
  have hS : 0 < S := by obtain ⟨-, s, -, h1, h2, -⟩ := hfit; exact h1.trans_le h2
  refine ⟨fun m s β h1 h2 hf => by rw [lineBase_eq] at hf ⊢; exact hall _ s β h1 h2 hf, ?_⟩
  have hex : ∀ t : ℝ × ℝ, ∃ r : CodeStrip ι, t ∈ strips → r.s1 = t.1 ∧ r.s2 = t.2 ∧ 0 ≤ r.s1 ∧ Balanced D r.μ ∧ RightHolds D L r.μ r.A r.s1 r.s2 := fun t => by
    by_cases ht : t ∈ strips
    · obtain ⟨hs1, A1, A2, α, τ, -, hr, -⟩ := hdone t ht
      obtain ⟨μ, k1, k2, -⟩ := right_nowhere_above hD hs1 hr
      exact ⟨⟨t.1, t.2, μ, A2⟩, fun _ => ⟨rfl, rfl, hs1, k1, k2⟩⟩
    · exact ⟨⟨0, 0, 0, 0⟩, fun h => absurd h ht⟩
  choose r hr using hex
  refine additive_peak_there L hD hi (strips := strips.map r) he hlo (fun s h1 h2 => ?_) (fun t ht => ?_) hall (fun a s β h1 h2 hf => strip_nowhere_above hD hflat h1 h1.le h2 hf)
    (fun a β hf => strip_nowhere_above hD hend hS le_rfl le_rfl hf) hfit
  · obtain ⟨t, ht, t1, t2⟩ := hcover s (he.trans_le h1) h2
    obtain ⟨e1, e2, -⟩ := hr t ht
    exact ⟨r t, List.mem_map.2 ⟨t, ht, rfl⟩, by rw [e1]; exact t1, by rw [e2]; exact t2⟩
  · obtain ⟨t', ht', rfl⟩ := List.mem_map.1 ht
    exact (hr t' ht').2.2

end Surpyval.AdditiveStrips

#print axioms Surpyval.AdditiveStrips.near_balance
#print axioms Surpyval.AdditiveStrips.strip_nowhere_above
#print axioms Surpyval.AdditiveStrips.additive_peak_checked
