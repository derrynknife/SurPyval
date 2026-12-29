import SurpyvalProofs.LargerFamiliesOneSided

/-!
Lemma 1 of larger_families.rst: at fixed shapes the log-likelihood is concave in the spread `ρ` and the place `a`, and strictly where the rows
have two different finite ends or a failure at a known age. So there is one peak at most, and what a climb finds is the best.
-/

open Real Set MeasureTheory
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesOneSided
open Surpyval.LargerFamiliesGamma Surpyval.LargerFamiliesExpoShape
open Surpyval.GeneralLogConcave

namespace Surpyval.LargerFamiliesPlace

/-- The spread and the place, `(ρ, a)`. -/
def Places : Set (ℝ × ℝ) := {p | 0 < p.1}

lemma convex_places : Convex ℝ Places := by
  refine convex_iff_forall_pos.2 fun x hx y hy a b ha hb _ => ?_
  exact add_pos (mul_pos ha hx) (mul_pos hb hy)

/-- The finite ends of what is known. -/
def ends : Known → Set ℝ
  | .failedAt y => {y} | .running y => {y} | .failedBy y => {y} | .failedBetween l r => {l, r}

/-- A failure at a known age. -/
def Known.isFailure : Known → Prop
  | .failedAt _ => True | _ => False

/-- The rows have a failure at a known age, or two different finite ends. -/
def Pinned (rows : List Row) : Prop :=
  (∃ row ∈ rows, Known.isFailure row.known) ∨
    ∃ row ∈ rows, ∃ row' ∈ rows, ∃ y ∈ ends row.known, ∃ y' ∈ ends row'.known, y ≠ y'

variable {d D ψ : ℝ → ℝ}

/-- The log of what is known of a row, at a spread and a place. -/
noncomputable def rowLog (d : ℝ → ℝ) (k : Known) (p : ℝ × ℝ) : ℝ := log (k.lik (placed d p.1 p.2))

/-- One row: concave between two points, and strictly if an end moves on the scale of `u`, or if it is a failure. -/
lemma row_between (law : LogConcaveLaw D d ψ) (hψ : StrictAnti ψ) (hD : ∀ z, D z = ∫ u in Iic z, d u) (hi : Integrable d) (h1 : ∫ u, d u = 1)
    {row : Row} (hrow : row.Legal) {p q : ℝ × ℝ} (hp : p ∈ Places) (hq : q ∈ Places) (hpq : p ≠ q) {s t : ℝ} (hs : 0 < s) (ht : 0 < t)
    (hst : s + t = 1) :
    s * rowLog d row.known p + t * rowLog d row.known q ≤ rowLog d row.known (s • p + t • q) ∧
      ((Known.isFailure row.known ∨ ∃ y ∈ ends row.known, p.1 * y - p.2 ≠ q.1 * y - q.2) →
        s * rowLog d row.known p + t * rowLog d row.known q < rowLog d row.known (s • p + t • q)) := by
  have hsq : (s • p + t • q) ∈ Places := convex_places hp hq hs.le ht.le hst
  have at_ : ∀ y, (s • p + t • q).1 * y - (s • p + t • q).2 = s * (p.1 * y - p.2) + t * (q.1 * y - q.2) := fun y => by
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
  have strict : ∀ {h : ℝ → ℝ}, StrictConcaveOn ℝ univ h → ∀ x y, s * h x + t * h y ≤ h (s * x + t * y) ∧
      (x ≠ y → s * h x + t * h y < h (s * x + t * y)) := fun hh x y =>
    ⟨hh.concaveOn.2 (mem_univ x) (mem_univ y) hs.le ht.le hst, fun hne => hh.2 (mem_univ x) (mem_univ y) hne hs ht hst⟩
  have up : ∀ r : ℝ × ℝ, r ∈ Places → ∀ y, ∫ z in Iic y, placed d r.1 r.2 z = D (r.1 * y - r.2) := fun r hr y => by
    rw [upto_placed d hr, hD]
  have pi : ∀ r : ℝ × ℝ, r ∈ Places → Integrable (placed d r.1 r.2) ∧ ∫ y, placed d r.1 r.2 y = 1 := fun r hr =>
    ⟨placed_integrable hi hr _, placed_one h1 hr _⟩
  obtain ⟨known, n⟩ := row
  match known with
  | .failedAt y =>
    have e : ∀ r ∈ Places, rowLog d (.failedAt y) r = log r.1 + log (d (r.1 * y - r.2)) := fun r hr => by
      show log (r.1 * d (r.1 * y - r.2)) = _
      exact log_mul (ne_of_gt hr) (law.pos _).ne'
    rw [e p hp, e q hq, e _ hsq, at_]
    have a := strict (law.log_density_strictConcave hψ) (p.1 * y - p.2) (q.1 * y - q.2)
    have b : s * log p.1 + t * log q.1 ≤ log (s • p + t • q).1 :=
      strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hp) (mem_Ioi.2 hq) hs.le ht.le hst
    refine ⟨by linarith [a.1], fun _ => ?_⟩
    rcases eq_or_ne p.1 q.1 with h0 | h0
    · have hne : p.1 * y - p.2 ≠ q.1 * y - q.2 := fun h => hpq (Prod.ext h0 (by rw [h0] at h; linarith))
      linarith [a.2 hne]
    · have b' : s * log p.1 + t * log q.1 < log (s • p + t • q).1 :=
        strictConcaveOn_log_Ioi.2 (mem_Ioi.2 hp) (mem_Ioi.2 hq) h0 hs ht hst
      linarith [a.1]
  | .running y =>
    have e : ∀ r ∈ Places, rowLog d (.running y) r = log (1 - D (r.1 * y - r.2)) := fun r hr => by
      show log (∫ z in Ici y, placed d r.1 r.2 z) = _
      rw [chance_after (pi r hr).1 (pi r hr).2, up r hr]
    rw [e p hp, e q hq, e _ hsq, at_]
    have a := strict (law.log_above_strictConcave hψ) (p.1 * y - p.2) (q.1 * y - q.2)
    refine ⟨a.1, fun h => a.2 ?_⟩
    rcases h with h | ⟨z, hz, h⟩
    · exact h.elim
    · obtain rfl : z = y := hz; exact h
  | .failedBy y =>
    have e : ∀ r ∈ Places, rowLog d (.failedBy y) r = log (D (r.1 * y - r.2)) := fun r hr => by
      show log (∫ z in Iic y, placed d r.1 r.2 z) = _
      rw [up r hr]
    rw [e p hp, e q hq, e _ hsq, at_]
    have a := strict (law.log_below_strictConcave hψ) (p.1 * y - p.2) (q.1 * y - q.2)
    refine ⟨a.1, fun h => a.2 ?_⟩
    rcases h with h | ⟨z, hz, h⟩
    · exact h.elim
    · obtain rfl : z = y := hz; exact h
  | .failedBetween l r =>
    have hlr : l < r := hrow.2
    have e : ∀ w ∈ Places, rowLog d (.failedBetween l r) w = log (D (w.1 * r - w.2) - D (w.1 * l - w.2)) := fun w hw => by
      show log (∫ z in Icc l r, placed d w.1 w.2 z) = _
      rw [integral_Icc_eq_integral_Ioc, ← up w hw, ← up w hw]
      congr 1
      rw [← Iic_union_Ioc_eq_Iic hlr.le, setIntegral_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc (pi w hw).1.integrableOn
        (pi w hw).1.integrableOn]; ring
    have lt : ∀ w ∈ Places, w.1 * l - w.2 < w.1 * r - w.2 := fun w hw => by
      have : 0 < w.1 := hw
      nlinarith
    rw [e p hp, e q hq, e _ hsq, at_, at_]
    have hc := law.log_range_strictConcave hψ
    have hx : (p.1 * l - p.2, p.1 * r - p.2) ∈ {q : ℝ × ℝ | q.1 < q.2} := lt p hp
    have hy : (q.1 * l - q.2, q.1 * r - q.2) ∈ {q : ℝ × ℝ | q.1 < q.2} := lt q hq
    refine ⟨hc.concaveOn.2 hx hy hs.le ht.le hst, fun h => hc.2 hx hy (fun he => ?_) hs ht hst⟩
    have h1 := congrArg Prod.fst he
    have h2 := congrArg Prod.snd he
    rcases h with h | ⟨z, hz, h⟩
    · exact h.elim
    · rcases hz with rfl | hz
      · exact h h1
      · obtain rfl : z = r := hz; exact h h2

/-- **Lemma 1** of larger_families.rst. At fixed shapes (a law of `u` with a strictly log-concave density `d`) the log-likelihood is concave in
`(ρ, a)`, and strictly where the rows have two different finite ends or a failure at a known age. -/
theorem families_place_concave (law : LogConcaveLaw D d ψ) (hψ : StrictAnti ψ) (hD : ∀ z, D z = ∫ u in Iic z, d u) (hi : Integrable d)
    (h1 : ∫ u, d u = 1) {rows : List Row} (h : ∀ row ∈ rows, row.Legal) :
    ConcaveOn ℝ Places (fun p => logLik rows (placed d p.1 p.2)) ∧
      (Pinned rows → StrictConcaveOn ℝ Places fun p => logLik rows (placed d p.1 p.2)) := by
  have sum : ∀ p q : ℝ × ℝ, ∀ s t : ℝ, s * logLik rows (placed d p.1 p.2) + t * logLik rows (placed d q.1 q.2) =
      (rows.map fun row => row.n * (s * log (row.known.lik (placed d p.1 p.2)) + t * log (row.known.lik (placed d q.1 q.2)))).sum := by
    intro p q s t
    simp only [logLik]
    rw [← List.sum_map_mul_left, ← List.sum_map_mul_left, ← List.sum_map_add]
    exact congrArg List.sum (List.map_congr_left fun row _ => by ring)
  constructor
  · refine concaveOn_iff_forall_pos.2 ⟨convex_places, fun p hp q hq s t hs ht hst => ?_⟩
    rcases eq_or_ne p q with rfl | hne
    · rw [← add_smul, hst, one_smul, ← add_smul, hst, one_smul]
    simp only [smul_eq_mul]
    rw [sum]
    exact List.sum_le_sum fun row hr => mul_le_mul_of_nonneg_left
      (row_between law hψ hD hi h1 (h row hr) hp hq hne hs ht hst).1 (h row hr).1.le
  · intro hpin
    refine ⟨convex_places, fun p hp q hq hne s t hs ht hst => ?_⟩
    simp only [smul_eq_mul]
    rw [sum]
    have key : ∃ row ∈ rows, Known.isFailure row.known ∨ ∃ y ∈ ends row.known, p.1 * y - p.2 ≠ q.1 * y - q.2 := by
      rcases hpin with ⟨row, hr, hf⟩ | ⟨row, hr, row', hr', y, hy, y', hy', hyy⟩
      · exact ⟨row, hr, Or.inl hf⟩
      · by_cases h0 : p.1 * y - p.2 = q.1 * y - q.2
        · refine ⟨row', hr', Or.inr ⟨y', hy', fun h0' => hne ?_⟩⟩
          have h2 : (p.1 - q.1) * (y - y') = 0 := by linear_combination h0 - h0'
          have h3 : p.1 = q.1 := by
            rcases mul_eq_zero.1 h2 with h | h
            · linarith
            · exact absurd (sub_eq_zero.1 h) hyy
          exact Prod.ext h3 (by rw [h3] at h0; linarith)
        · exact ⟨row, hr, Or.inr ⟨y, hy, h0⟩⟩
    obtain ⟨row, hr, hk⟩ := key
    refine List.sum_lt_sum _ _ (fun row hr => mul_le_mul_of_nonneg_left
      (row_between law hψ hD hi h1 (h row hr) hp hq hne hs ht hst).1 (h row hr).1.le) ⟨row, hr, ?_⟩
    exact mul_lt_mul_of_pos_left ((row_between law hψ hD hi h1 (h row hr) hp hq hne hs ht hst).2 hk) (h row hr).1

/-- For the `GeneralizedGamma` at any `Q`, with `ρ = 1 / sigma` and `a = mu / sigma`. -/
theorem gg_place_concave (Q : ℝ) {rows : List Row} (h : ∀ row ∈ rows, row.Legal) :
    ConcaveOn ℝ Places (fun p => logLik rows (ggLaw (p.2 / p.1) (1 / p.1) Q)) ∧
      (Pinned rows → StrictConcaveOn ℝ Places fun p => logLik rows (ggLaw (p.2 / p.1) (1 / p.1) Q)) := by
  obtain ⟨ψ, law, hψ⟩ := gg_logConcave _ ⟨0, 1, Q, one_pos, rfl⟩
  have base := families_place_concave law hψ (fun _ => rfl) (ggLaw_law Q one_pos).2.1 (ggLaw_law Q one_pos).2.2 h
  have e : ∀ p ∈ Places, logLik rows (placed (ggLaw 0 1 Q) p.1 p.2) = logLik rows (ggLaw (p.2 / p.1) (1 / p.1) Q) := fun p hp => by
    rw [ggLaw_placed 0 Q one_pos hp, zero_add]
  exact ⟨base.1.congr e, fun hpin => (base.2 hpin).congr e⟩

/-- For the `ExpoWeibull` at any `mu`, with `ρ = mu beta` and `a = ρ log alpha + mu log mu`. -/
theorem ew_place_concave {m : ℝ} (hm : 0 < m) {rows : List Row} (h : ∀ row ∈ rows, row.Legal) :
    ConcaveOn ℝ Places (fun p => logLik rows (expow (exp ((p.2 - m * log m) / p.1)) (p.1 / m) m)) ∧
      (Pinned rows → StrictConcaveOn ℝ Places fun p => logLik rows (expow (exp ((p.2 - m * log m) / p.1)) (p.1 / m) m)) := by
  have hmem : expow (exp ((0 - m * log m) / 1)) (1 / m) m ∈ EW := ⟨_, _, m, exp_pos _, by positivity, hm, rfl⟩
  have e0 : expow (exp ((0 - m * log m) / 1)) (1 / m) m = efamily.dens m := by
    rw [expow_eq_placed hm one_pos 0]; ext y; simp [placed]
  rw [e0] at hmem
  obtain ⟨ψ, law, hψ⟩ := ew_logConcave _ hmem
  have base := families_place_concave law hψ (fun _ => rfl) (ew_laws.integrable _ hmem) (ew_laws.one _ hmem) h
  have e : ∀ p ∈ Places, logLik rows (placed (efamily.dens m) p.1 p.2) = logLik rows (expow (exp ((p.2 - m * log m) / p.1)) (p.1 / m) m) :=
    fun p hp => by rw [expow_eq_placed hm hp]
  exact ⟨base.1.congr e, fun hpin => (base.2 hpin).congr e⟩

end Surpyval.LargerFamiliesPlace

#print axioms Surpyval.LargerFamiliesPlace.families_place_concave
#print axioms Surpyval.LargerFamiliesPlace.gg_place_concave
#print axioms Surpyval.LargerFamiliesPlace.ew_place_concave
