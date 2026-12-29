import SurpyvalProofs.TruncatedSaundersLimits
import SurpyvalProofs.TruncatedKnownOther

/-!
# The BirnbaumSaunders on failures without windows

The example after **Theorem 15** of `docs/proofs/truncated.rst`: exact failures without windows have a highest point exactly if they are not all at one time (`saunders_known_no_windows`). On the edge `v = 0` the best `u` is explicit, and a little `v` is
better; the edge `u = 0` is the mirror image.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedSaundersKnown

open TruncatedDefinitions TruncatedPlanes TruncatedTiltLaws TruncatedLimits TruncatedLimitsWhole TruncatedGoesOut TruncatedSaunders TruncatedTiltMembers TruncatedSaundersLimits TruncatedTiltKnown TruncatedKnownOther

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-- The log-likelihood of failures at the ages `exp (y i)`. -/
lemma lik_known {y : ι → ℝ} (hy : ∀ i, (D i).seen = .at (y i)) (hw : ∀ i, (D i).l = ⊥ ∧ (D i).r = ⊤) {θ : ℝ × ℝ} (hθ : θ ∈ Quadrant) :
    saundersLik D θ = ∑ i, (D i).n * (log (normal.f 0) - place θ (y i) ^ 2 / 2 + log (placeSlope θ (y i))) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hy i, (hw i).1, (hw i).2]
  simp only [saundersSeen, saundersChance, saundersUpTo_top, saundersUpTo_bot, sub_zero, log_one]
  rw [log_mul (normal.pos _).ne' (placeSlope_pos hθ _).ne', normal_ratio (place θ (y i)) 0, log_mul (normal.pos _).ne' (exp_pos _).ne', log_exp]
  ring

/-- `z² = u² eʸ - 2 u v + v² e⁻ʸ`. -/
lemma place_sq (u v y : ℝ) : place (u, v) y ^ 2 = u ^ 2 * exp y - 2 * (u * v) + v ^ 2 * exp (-y) := by
  have e1 : exp y = exp (y / 2) ^ 2 := by rw [← exp_nat_mul]; congr 1; push_cast; ring
  have e2 : exp (-y) = exp (-(y / 2)) ^ 2 := by rw [← exp_nat_mul]; congr 1; push_cast; ring
  have e3 : exp (y / 2) * exp (-(y / 2)) = 1 := by rw [← exp_add]; simp
  rw [e1, e2]; simp only [place]; linear_combination -2 * u * v * e3

variable {y : ι → ℝ} (hD : ∀ i, 0 < (D i).n) [Nonempty ι] (hy : ∀ i, (D i).seen = .at (y i)) (hw : ∀ i, (D i).l = ⊥ ∧ (D i).r = ⊤)
include hD hy hw

/-- A little of the other parameter is better than none. -/
lemma better_inside {u : ℝ} (hu : 0 < u) : (∃ θ : Inside, saundersLik D (u, 0) < saundersLik D θ) ∧ ∃ θ : Inside, saundersLik D (0, u) < saundersLik D θ := by
  have N0 : 0 < ∑ i, (D i).n := Finset.sum_pos (fun i _ => hD i) Finset.univ_nonempty
  constructor
  · set R := ∑ i, (D i).n * exp (-(y i)) with hR
    have R0 : 0 < R := Finset.sum_pos (fun i _ => mul_pos (hD i) (exp_pos _)) Finset.univ_nonempty
    set v := (∑ i, (D i).n) * u / R with hv
    have v0 : 0 < v := by positivity
    refine ⟨⟨(u, v), hu, v0⟩, ?_⟩
    rw [lik_known hy hw ⟨hu.le, le_rfl, by simpa using hu⟩, lik_known hy hw ⟨hu.le, v0.le, by simp only; linarith⟩]
    have gain : ∑ i, (D i).n * (u * v - v ^ 2 * exp (-(y i)) / 2) = v * ((∑ i, (D i).n) * u) / 2 := by
      have : ∑ i, (D i).n * (u * v - v ^ 2 * exp (-(y i)) / 2) = (∑ i, (D i).n) * (u * v) - v ^ 2 / 2 * R := by
        rw [hR, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
      rw [this]
      have : v * R = (∑ i, (D i).n) * u := by rw [hv]; field_simp
      linear_combination (-v / 2) * this
    have pos : 0 < v * ((∑ i, (D i).n) * u) / 2 := by positivity
    rw [← gain] at pos
    refine lt_of_lt_of_le (lt_add_of_pos_right _ pos) ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [← mul_add]
    refine mul_le_mul_of_nonneg_left ?_ (hD i).le
    have s : log (placeSlope (u, 0) (y i)) ≤ log (placeSlope (u, v) (y i)) := log_le_log (placeSlope_pos ⟨hu.le, le_rfl, by simpa using hu⟩ _) (by simp only [placeSlope]; have := mul_pos v0 (exp_pos (-(y i / 2))); linarith)
    rw [place_sq, place_sq]; linarith
  · set R := ∑ i, (D i).n * exp (y i) with hR
    have R0 : 0 < R := Finset.sum_pos (fun i _ => mul_pos (hD i) (exp_pos _)) Finset.univ_nonempty
    set v := (∑ i, (D i).n) * u / R with hv
    have v0 : 0 < v := by positivity
    refine ⟨⟨(v, u), v0, hu⟩, ?_⟩
    rw [lik_known hy hw ⟨le_rfl, hu.le, by simpa using hu⟩, lik_known hy hw ⟨v0.le, hu.le, by simp only; linarith⟩]
    have gain : ∑ i, (D i).n * (u * v - v ^ 2 * exp (y i) / 2) = v * ((∑ i, (D i).n) * u) / 2 := by
      have : ∑ i, (D i).n * (u * v - v ^ 2 * exp (y i) / 2) = (∑ i, (D i).n) * (u * v) - v ^ 2 / 2 * R := by
        rw [hR, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
      rw [this]
      have : v * R = (∑ i, (D i).n) * u := by rw [hv]; field_simp
      linear_combination (-v / 2) * this
    have pos : 0 < v * ((∑ i, (D i).n) * u) / 2 := by positivity
    rw [← gain] at pos
    refine lt_of_lt_of_le (lt_add_of_pos_right _ pos) ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [← mul_add]
    refine mul_le_mul_of_nonneg_left ?_ (hD i).le
    have s : log (placeSlope (0, u) (y i)) ≤ log (placeSlope (v, u) (y i)) := log_le_log (placeSlope_pos ⟨le_rfl, hu.le, by simpa using hu⟩ _) (by simp only [placeSlope]; have := mul_pos v0 (exp_pos (y i / 2)); linarith)
    rw [place_sq, place_sq]; linarith

/-- Each edge has a best point. -/
lemma edge_best : (∃ a : ℝ, 0 < a ∧ ∀ b : ℝ, 0 < b → saundersLik D (b, 0) ≤ saundersLik D (a, 0)) ∧ ∃ a : ℝ, 0 < a ∧ ∀ b : ℝ, 0 < b → saundersLik D (0, b) ≤ saundersLik D (0, a) := by
  have N0 : 0 < ∑ i, (D i).n := Finset.sum_pos (fun i _ => hD i) Finset.univ_nonempty
  -- `N log a - a² R / 2` is highest at `a² = N / R`
  have calc' : ∀ R : ℝ, 0 < R → ∀ b : ℝ, 0 < b → (∑ i, (D i).n) * log b - b ^ 2 * R / 2 ≤ (∑ i, (D i).n) * log √((∑ i, (D i).n) / R) - √((∑ i, (D i).n) / R) ^ 2 * R / 2 := fun R R0 b hb => by
    set N := ∑ i, (D i).n
    have q : 0 < N / R := by positivity
    rw [sq_sqrt q.le, log_sqrt q.le]
    have k := log_le_sub_one_of_pos (show 0 < b ^ 2 / (N / R) by positivity)
    rw [log_div (by positivity) q.ne', log_pow] at k
    have k2 := mul_le_mul_of_nonneg_left k N0.le
    have e : N * (b ^ 2 / (N / R) - 1) = b ^ 2 * R - N := by field_simp
    rw [e] at k2
    have e3 : N / R * R / 2 = N / 2 := by field_simp
    push_cast at k2; rw [e3]; linarith
  constructor
  · set R := ∑ i, (D i).n * exp (y i) with hR
    have R0 : 0 < R := Finset.sum_pos (fun i _ => mul_pos (hD i) (exp_pos _)) Finset.univ_nonempty
    have form : ∀ b : ℝ, 0 < b → saundersLik D (b, 0) = ((∑ i, (D i).n) * log b - b ^ 2 * R / 2) + ∑ i, (D i).n * (log (normal.f 0) + log (exp (y i / 2) / 2)) := fun b hb => by
      rw [lik_known hy hw ⟨hb.le, le_rfl, by simpa using hb⟩, hR, Finset.mul_sum, Finset.sum_mul, Finset.sum_div, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      have : placeSlope (b, 0) (y i) = b * (exp (y i / 2) / 2) := by simp only [placeSlope]; ring
      rw [place_sq, this, log_mul hb.ne' (by positivity)]; ring
    have a0 : 0 < √((∑ i, (D i).n) / R) := sqrt_pos.mpr (by positivity)
    exact ⟨_, a0, fun b hb => by rw [form b hb, form _ a0]; linarith [calc' R R0 b hb]⟩
  · set R := ∑ i, (D i).n * exp (-(y i)) with hR
    have R0 : 0 < R := Finset.sum_pos (fun i _ => mul_pos (hD i) (exp_pos _)) Finset.univ_nonempty
    have form : ∀ b : ℝ, 0 < b → saundersLik D (0, b) = ((∑ i, (D i).n) * log b - b ^ 2 * R / 2) + ∑ i, (D i).n * (log (normal.f 0) + log (exp (-(y i / 2)) / 2)) := fun b hb => by
      rw [lik_known hy hw ⟨le_rfl, hb.le, by simpa using hb⟩, hR, Finset.mul_sum, Finset.sum_mul, Finset.sum_div, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      have : placeSlope (0, b) (y i) = b * (exp (-(y i / 2)) / 2) := by simp only [placeSlope]; ring
      rw [place_sq, this, log_mul hb.ne' (by positivity)]; ring
    have a0 : 0 < √((∑ i, (D i).n) / R) := sqrt_pos.mpr (by positivity)
    exact ⟨_, a0, fun b hb => by rw [form b hb, form _ a0]; linarith [calc' R R0 b hb]⟩

omit hD hy hw [Nonempty ι] in
/-- **The example after Theorem 15** of truncated.rst: with exact failures only and no windows, the BirnbaumSaunders has a highest point exactly if the failures are not all at one time. -/
theorem saunders_known_no_windows (hD : Data D) (hk : AllKnown D) (hw : ∀ i, (D i).l = ⊥ ∧ (D i).r = ⊤) : SaundersHasBest D ↔ ¬ ∃ t : ℝ, Explains D t := by
  have := hD.nonempty
  choose y hy using hk
  have some : SomeKnown D := ⟨Classical.arbitrary ι, _, hy _⟩
  constructor
  · rintro hb ⟨t, ht⟩; exact (saunders_window_one_time hD ht (.inr some)).1 hb
  · intro hN
    have hN : NoTime D := .inl (known_apart hD (fun i => ⟨y i, hy i⟩) hN)
    have hn := fun i => (hD.legal i).1
    obtain ⟨⟨a, a0, ha⟩, b, b0, hb⟩ := edge_best hn hy hw
    obtain ⟨θ₁, h1⟩ := (better_inside hn hy hw a0).1
    obtain ⟨θ₂, h2⟩ := (better_inside hn hy hw b0).2
    -- the better of the two is above every limit
    have key : ∀ θ : Inside, saundersLik D θ₁ ≤ saundersLik D θ → saundersLik D θ₂ ≤ saundersLik D θ → saundersTop D ≤ (saundersLik D θ : EReal) := fun θ k1 k2 => by
      refine sSup_le ?_
      rintro x ((⟨c, hc, -⟩ | ⟨c, c0, rfl | rfl⟩) | ⟨hA, -⟩)
      · exact absurd some hc.2.2
      · exact EReal.coe_le_coe_iff.mpr (((ha c c0).trans h1.le).trans k1)
      · exact EReal.coe_le_coe_iff.mpr (((hb c c0).trans h2.le).trans k2)
      · set i := Classical.arbitrary ι
        exact absurd (hw i).1 (hA i (y i) (y i) (by simp [LineRow.starts, hy]) (by simp [LineRow.stops, hy])).1
    refine (saunders_limits hD hN).2.mpr ?_
    rcases le_total (saundersLik D θ₁) (saundersLik D θ₂) with h | h
    · exact ⟨θ₂, key θ₂ h le_rfl⟩
    · exact ⟨θ₁, key θ₁ le_rfl h⟩

end Surpyval.TruncatedSaundersKnown

#print axioms Surpyval.TruncatedSaundersKnown.saunders_known_no_windows
