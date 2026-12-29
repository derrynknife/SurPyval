import SurpyvalProofs.FirstPageClimb
import SurpyvalProofs.OffsetsMixturesHeld

/-!
# A known hazard ratio: the other statements

After Theorem 1 of `docs/proofs/offsets_mixtures.rst`: "So the other three statements are those of the family without the option".
Theorems 3 and 4 of "Proofs That a Fit Has a Solution" for a law with a known hazard ratio. (Theorems 5 and 6 of that page are
for any concave function, `FirstPageCeiling`, so `known_ratio_concave` is all that they need.)
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesRatio

open FirstPageRows FirstPageLooked FirstPageClimb OffsetsMixturesLaws OffsetsMixturesHeld

/-- The log density of each of the four laws is smooth. -/
lemma std_smooth (l : Law) : ContDiff ℝ 2 (stdLaw l).h := by
  cases l with
  | normal =>
    have e : (stdLaw .normal).h = fun z => -(z ^ 2 / 2) - log allArea := by
      funext z; change log (bell z / allArea) = _
      rw [log_div (bell_pos z).ne' ((area_pos 0).trans (area_lt_all 0)).ne', bell, log_exp]; ring
    rw [e]; fun_prop
  | smallest =>
    have e : (stdLaw .smallest).h = fun z => z - exp z := by funext z; exact log_exp _
    rw [e]; fun_prop
  | largest =>
    have e : (stdLaw .largest).h = fun z => -z - exp (-z) := by funext z; exact log_exp _
    rw [e]; fun_prop
  | logistic =>
    have e : (stdLaw .logistic).h = fun z => -z - 2 * log (1 + exp (-z)) := by
      funext z
      change log ((1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹)) = _
      have h1 : 0 < 1 + exp (-z) := by positivity
      have : (1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹) = exp (-z) / (1 + exp (-z)) ^ 2 := by field_simp; ring
      rw [this, log_div (exp_ne_zero _) (by positivity), log_exp, log_pow]; push_cast; ring
    rw [e]
    exact contDiff_neg.sub (contDiff_const.mul (ContDiff.log (by fun_prop) fun z => by positivity))

/-- So is that of the law with the ratio. -/
lemma ratio_smooth (l : Law) {r : ℝ} (hr : 0 < r) : ContDiff ℝ 2 (withRatio l hr).h := by
  set L := stdLaw l
  have hh : ContDiff ℝ 2 L.h := std_smooth l
  have hF : ContDiff ℝ 2 L.F := by
    have hd : deriv L.F = fun w => exp (L.h w) := funext fun w => (L.dens w).deriv
    have : ContDiff ℝ (1 + 1) L.F := by
      refine contDiff_succ_iff_deriv.mpr ⟨fun w => (L.dens w).differentiableAt, by simp, ?_⟩
      rw [hd]; exact (hh.of_le (by norm_num)).exp
    simpa [one_add_one_eq_two] using this
  change ContDiff ℝ 2 fun w => log r + L.h w + (r - 1) * log (1 - L.F w)
  exact (contDiff_const.add hh).add (contDiff_const.mul ((contDiff_const.sub hF).log fun w => (sub_pos.mpr (L.F_lt_one w)).ne'))

/-- Theorem 3 of the first page with a known hazard ratio: on units found failed and units still running alone there is one best
answer exactly where no single time explains every row and the running units were seen earlier in the mean. -/
theorem known_ratio_looked_iff (l : Law) {r : ℝ} (hr : 0 < r) {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal)
    (hl : ∀ row ∈ rows, Looked row) :
    (∃! p, p ∈ half ∧ ∀ q ∈ half, ell (withRatio l hr) rows q ≤ ell (withRatio l hr) rows p) ↔
      (¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t) ∧ meanRunning rows < meanFound rows := looked_best_iff _ h hl

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- Theorem 4 of the first page with a known hazard ratio: a climb converges to the best answer from any start. -/
theorem known_ratio_climb (l : Law) {r : ℝ} (hr : 0 < r) {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal)
    (hb : ∃ row ∈ rows, row.Bounded) (hn : ¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t) {V : Set E} {T : E → ℝ × ℝ} {T' : ℝ × ℝ → E}
    (hT : Parameters V T T') {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → E →ₗ[ℝ] E} {x : ℕ → E}
    (hx : IsClimb V (fun x => ell (withRatio l hr) rows (T x)) lo hi P x) (h0 : x 0 ∈ V) :
    ∃ p ∈ half, (∀ q ∈ half, q ≠ p → ell (withRatio l hr) rows q < ell (withRatio l hr) rows p) ∧ Tendsto x atTop (𝓝 (T' p)) :=
  climb_to_best (ratio_smooth l hr) h hb hn hT hlo hx h0

/-- The same on units found failed and units still running alone, from a start that is better than every flat law. -/
theorem known_ratio_climb_looked (l : Law) {r : ℝ} (hr : 0 < r) {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal)
    (hl : ∀ row ∈ rows, Looked row) (hn : ¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t) {V : Set E} {T : E → ℝ × ℝ} {T' : ℝ × ℝ → E}
    (hT : Parameters V T T') {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → E →ₗ[ℝ] E} {x : ℕ → E}
    (hx : IsClimb V (fun x => ell (withRatio l hr) rows (T x)) lo hi P x) (h0 : x 0 ∈ V)
    (hflat : ∀ a, ell (withRatio l hr) rows (a, 0) < ell (withRatio l hr) rows (T (x 0))) :
    ∃ p ∈ half, (∀ q ∈ half, q ≠ p → ell (withRatio l hr) rows q < ell (withRatio l hr) rows p) ∧ Tendsto x atTop (𝓝 (T' p)) :=
  climb_to_best_looked (ratio_smooth l hr) h hl hn hT hlo hx h0 hflat

end Surpyval.OffsetsMixturesRatio

#print axioms Surpyval.OffsetsMixturesRatio.known_ratio_looked_iff
#print axioms Surpyval.OffsetsMixturesRatio.known_ratio_climb
#print axioms Surpyval.OffsetsMixturesRatio.known_ratio_climb_looked
