import SurpyvalProofs.OffsetsMixturesLaws
import SurpyvalProofs.OffsetsMixturesParts

/-!
# A mixture of a family with a place and a scale has no best answer

Theorem 14 of `docs/proofs/offsets_mixtures.rst`, for the Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel and
GumbelLEV (`Law` and `Axis` of `OffsetsMixturesLaws`, where they are shown to be the package's), on every kind of row.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesScale

open GeneralLogConcave LS OffsetsMixturesNoBest OffsetsMixturesParts OffsetsMixturesLaws

variable {ι : Type*} [Fintype ι]

/-- The likelihood of row `i` for the member `(a, b)`. -/
noncomputable def member (F g : ℝ → ℝ) (t : Axis) (seen : ι → Seen) (i : ι) (r : ℝ × ℝ) : ℝ :=
  seenChance (lineF F t r.1 r.2) (linef g t r.1 r.2) (seen i)

/-- **Theorem 14** of offsets_mixtures.rst, for any law with a log-concave density. With an exact failure and `k + 2` parts
the log-likelihood goes over every number: there are weights above 0, places and scales for it. -/
theorem mixture_no_limit_of_law {F g ψ : ℝ → ℝ} (h : LogConcaveLaw F g ψ) (t : Axis) {seen : ι → Seen}
    (hs : ∀ i, t.Allows (seen i)) {n : ι → ℝ} (hn : ∀ i, 0 < n i) {x₁ : ℝ} (h1 : ∃ i, seen i = .failedAt x₁) (k : ℕ) (C : ℝ) :
    ∃ w : Fin (k + 2) → ℝ, ∃ r : Fin (k + 2) → ℝ × ℝ, (∀ j, 0 < w j) ∧ ∑ j, w j = 1 ∧ (∀ j, 0 < (r j).2) ∧
      (∀ i, 0 < mix (member F g t seen) w r i) ∧ C < rowsLik n (mix (member F g t seen) w r) := by
  classical
  obtain ⟨i₁, hi₁⟩ := h1
  have hx₁ : t.Has x₁ := by have := hs i₁; rw [hi₁] at this; exact this
  -- the parts that are held still
  let still : ι → ℝ := fun i => ∑ j : Fin (k + 1), 1 / (2 * ((k : ℝ) + 1)) * member F g t seen i ((j : ℝ), 1)
  have hk : (0 : ℝ) < 1 / (2 * ((k : ℝ) + 1)) := by positivity
  have still_pos (i : ι) : 0 < still i :=
    Finset.sum_pos (fun j _ => mul_pos hk (chance_pos h one_pos (hs i))) Finset.univ_nonempty
  let w : Fin (k + 2) → ℝ := Fin.cons (1 / 2) fun _ => 1 / (2 * ((k : ℝ) + 1))
  let r : ℝ → Fin (k + 2) → ℝ × ℝ := fun b => Fin.cons (-(b * t.y x₁), b) fun j => ((j : ℝ), 1)
  have hmix (b : ℝ) (i : ι) : mix (member F g t seen) w (r b) i = 1 / 2 * member F g t seen i (-(b * t.y x₁), b) + still i := by
    simp only [mix, w, r, still]
    rw [Fin.sum_univ_succ]
    simp
  -- a floor for each row, the failures at `x₁` growing with `b`
  let c : ℝ := g 0 * t.J x₁ / 2
  have hc : 0 < c := half_pos (mul_pos (h.pos 0) (Axis.J_pos hx₁))
  let floor : ι → ℝ → ℝ := fun i b => if seen i = .failedAt x₁ then n i * log (c * b) else n i * log (still i)
  have hfloor (b : ℝ) (hb : 0 < b) (i : ι) : floor i b ≤ n i * log (mix (member F g t seen) w (r b) i) := by
    rw [hmix]
    have hm := chance_pos (a := -(b * t.y x₁)) h hb (hs i)
    simp only [floor]
    split_ifs with hi
    · refine mul_le_mul_of_nonneg_left (log_le_log (mul_pos hc hb) ?_) (hn i).le
      have e : member F g t seen i (-(b * t.y x₁), b) = b * g 0 * t.J x₁ := by
        simp only [member, hi, seenChance, linef, neg_add_cancel]
      rw [e]; have := still_pos i; simp only [c]; linarith
    · refine mul_le_mul_of_nonneg_left (log_le_log (still_pos i) ?_) (hn i).le
      simp only [member]; linarith
  have hgrow : Tendsto (fun b => ∑ i, floor i b) atTop atTop := by
    have := sum_atTop (l := atTop) (Finset.univ : Finset ι).toList floor (fun i _ => by
      simp only [floor]
      split_ifs with hi
      · exact Or.inl ((tendsto_log_atTop.comp (tendsto_id.const_mul_atTop hc)).const_mul_atTop (hn i))
      · exact Or.inr ⟨_, tendsto_const_nhds⟩) ⟨i₁, by simp, by
        simp only [floor, hi₁, if_true]
        exact (tendsto_log_atTop.comp (tendsto_id.const_mul_atTop hc)).const_mul_atTop (hn i₁)⟩
    simpa only [Finset.sum_map_toList] using this
  obtain ⟨b, hb, hC⟩ := ((eventually_gt_atTop (0 : ℝ)).and (hgrow.eventually_gt_atTop C)).exists
  refine ⟨w, r b, fun j => ?_, ?_, fun j => ?_, fun i => ?_, lt_of_lt_of_le hC (Finset.sum_le_sum fun i _ => hfloor b hb i)⟩
  · refine Fin.cases ?_ (fun j => ?_) j
    · simp [w]
    · simpa [w] using hk
  · rw [Fin.sum_univ_succ]; simp only [w, Fin.cons_zero, Fin.cons_succ, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    push_cast; field_simp; ring
  · refine Fin.cases ?_ (fun j => ?_) j
    · simpa [r] using hb
    · simp [r]
  · rw [hmix]; have := chance_pos (a := -(b * t.y x₁)) h hb (hs i); have := still_pos i
    simp only [member]; linarith

/-- **Theorem 14** of offsets_mixtures.rst. A mixture of two or more Weibulls, LogNormals, LogLogistics, Normals, Logistics,
Gumbels or GumbelLEVs has no upper limit of its likelihood on data with an exact failure. -/
theorem mixture_no_upper_limit (l : Law) (t : Axis) {seen : ι → Seen} (hs : ∀ i, t.Allows (seen i)) {n : ι → ℝ}
    (hn : ∀ i, 0 < n i) {x₁ : ℝ} (h1 : ∃ i, seen i = .failedAt x₁) {m : ℕ} (hm : 2 ≤ m) (C : ℝ) :
    ∃ w : Fin m → ℝ, ∃ r : Fin m → ℝ × ℝ, (∀ j, 0 < w j) ∧ ∑ j, w j = 1 ∧ (∀ j, 0 < (r j).2) ∧
      (∀ i, 0 < mix (member l.F l.g t seen) w r i) ∧ C < rowsLik n (mix (member l.F l.g t seen) w r) := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hm
  exact mixture_no_limit_of_law l.ok t hs hn h1 k C

/-- **Theorem 14**, in other words: no mixture is the best one. -/
theorem mixture_no_best (l : Law) (t : Axis) {seen : ι → Seen} (hs : ∀ i, t.Allows (seen i)) {n : ι → ℝ}
    (hn : ∀ i, 0 < n i) {x₁ : ℝ} (h1 : ∃ i, seen i = .failedAt x₁) {m : ℕ} (hm : 2 ≤ m) (w : Fin m → ℝ) (r : Fin m → ℝ × ℝ) :
    ∃ w' : Fin m → ℝ, ∃ r' : Fin m → ℝ × ℝ, (∀ j, 0 < w' j) ∧ ∑ j, w' j = 1 ∧ (∀ j, 0 < (r' j).2) ∧
      rowsLik n (mix (member l.F l.g t seen) w r) < rowsLik n (mix (member l.F l.g t seen) w' r') := by
  obtain ⟨w', r', a, b, c, _, e⟩ := mixture_no_upper_limit l t hs hn h1 hm (rowsLik n (mix (member l.F l.g t seen) w r))
  exact ⟨w', r', a, b, c, e⟩

end Surpyval.OffsetsMixturesScale

#print axioms Surpyval.OffsetsMixturesScale.mixture_no_limit_of_law
#print axioms Surpyval.OffsetsMixturesScale.mixture_no_upper_limit
#print axioms Surpyval.OffsetsMixturesScale.mixture_no_best
