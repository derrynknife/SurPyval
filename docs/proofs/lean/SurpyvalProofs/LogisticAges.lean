import SurpyvalProofs.LogisticSolved
import SurpyvalProofs.LogisticEntry

/-!
# The solved Logistic without covariates, and the LogLogistic

The last part of Theorem 2 of `docs/proofs/logistic_solved.rst`, as the fit asks it (`logistic_plain_iff`, `logistic_plain_iff_looked`), and Theorems 1 and 2 for the LogLogistic, which is the Logistic on the logs of the ages.
-/

open Real Set Filter Topology

namespace Surpyval.LS

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-! ## Without covariates -/

/-- One age `t` explains the row: every unit of it can have failed at `t`. -/
def SeenRow.ExplainedBy (t : ℝ) (row : SeenRow p) : Prop :=
  match row.seen with
  | .failedAt x => x = t
  | .running x => x ≤ t
  | .failedBy x => t ≤ x
  | .failedBetween x y => x ≤ t ∧ t ≤ y

lemma odds_plain (θ : Fin (0 + 2) → ℝ) (x : ℝ) (z : Fin 0 → ℝ) : odds θ x z = θ 0 * x + θ 1 := by simp [odds, dotProduct]

section Plain

variable {D : ι → SeenRow 0}

omit [Fintype ι] in
/-- A direction with `b` rising that agrees with every row is an age that explains them. -/
lemma agrees_iff_age {h : Fin (0 + 2) → ℝ} (hb : 0 < h 0) (row : SeenRow 0) : row.AgreesWith h ↔ row.ExplainedBy (-h 1 / h 0) := by
  have key : ∀ x z, odds h x z = h 0 * (x - -h 1 / h 0) := fun x z => by rw [odds_plain]; field_simp; ring
  simp only [SeenRow.AgreesWith, SeenRow.ExplainedBy]
  cases row.seen <;> simp only [key]
  · rw [mul_eq_zero, sub_eq_zero]; exact or_iff_right hb.ne'
  · refine ⟨fun h' => ?_, fun h' => mul_nonpos_of_nonneg_of_nonpos hb.le (sub_nonpos.2 h')⟩
    by_contra hc; exact absurd h' (not_le.2 (mul_pos hb (sub_pos.2 (not_le.1 hc))))
  · rw [mul_nonneg_iff_of_pos_left hb, sub_nonneg]
  · rw [mul_nonneg_iff_of_pos_left hb, sub_nonneg]
    refine and_congr_left fun _ => ⟨fun h' => ?_, fun h' => mul_nonpos_of_nonneg_of_nonpos hb.le (sub_nonpos.2 h')⟩
    by_contra hc; exact absurd h' (not_le.2 (mul_pos hb (sub_pos.2 (not_le.1 hc))))

/-- The direction that goes with the age `t`. -/
def ageDir (t : ℝ) : Fin (0 + 2) → ℝ := ![1, -t]

lemma ageDir_spec (t : ℝ) : ageDir t ≠ 0 ∧ 0 < ageDir t 0 ∧ -ageDir t 1 / ageDir t 0 = t :=
  ⟨fun e => one_ne_zero (congrFun e 0 : (1 : ℝ) = 0), one_pos, by simp [ageDir]⟩

lemma ext_two {h : Fin (0 + 2) → ℝ} (h0 : h 0 = 0) (h1 : h 1 = 0) : h = 0 := by
  funext i; fin_cases i <;> assumption

omit [Fintype ι] in
lemma determine_of_ended (hD : ∀ i, (D i).Legal) (hE : ∃ i, (D i).Ended) : RowsDetermine D := by
  obtain ⟨i, hi⟩ := hE
  intro h hh
  have h1 := hh i
  have hl := (hD i).2
  simp only [SeenRow.Ended] at hi
  cases hs : (D i).seen <;> simp only [hs, odds_plain] at h1 hi hl
  · exact ext_two h1.2 (by have := h1.1; rw [h1.2] at this; linarith)
  · rename_i x y
    have : h 0 * (y - x) = 0 := by linarith [h1.1, h1.2]
    have h0 := (mul_eq_zero.1 this).resolve_right (sub_pos.2 hl).ne'
    exact ext_two h0 (by have := h1.1; rw [h0] at this; linarith)

/-- **Theorem 2 without covariates (a).** With a failure at a known age or between two, there is a best Logistic exactly if no one age explains every row. -/
theorem logistic_plain_iff (hD : ∀ i, (D i).Legal) (hE : ∃ i, (D i).Ended) : (∃ s k, IsLogisBest D s k) ↔ ¬ ∃ t, ∀ i, (D i).ExplainedBy t := by
  rw [logistic_best_iff hD (determine_of_ended hD hE) hE]
  refine not_congr ⟨?_, ?_⟩
  · rintro ⟨h, h0, hb, ha⟩
    rcases hb.eq_or_lt with e | hb
    · exfalso
      obtain ⟨i, hi⟩ := hE
      have h1 := ha i
      simp only [SeenRow.Ended] at hi
      simp only [SeenRow.AgreesWith] at h1
      cases hs : (D i).seen <;> simp only [hs, odds_plain, ← e] at h1 hi
      · exact h0 (ext_two e.symm (by linarith))
      · exact h0 (ext_two e.symm (by linarith [h1.1, h1.2]))
    · exact ⟨_, fun i => (agrees_iff_age hb _).1 (ha i)⟩
  · rintro ⟨t, ht⟩
    obtain ⟨h1, h2, h3⟩ := ageDir_spec t
    exact ⟨ageDir t, h1, h2.le, fun i => (agrees_iff_age h2 _).2 (h3.symm ▸ ht i)⟩

/-- What a row adds to the number of units found failed, to the sum of the ages at which they were, and to the same for those still running. -/
def SeenRow.fN (row : SeenRow p) : ℝ := match row.seen with | .failedBy _ => row.n | _ => 0
def SeenRow.fA (row : SeenRow p) : ℝ := match row.seen with | .failedBy x => row.n * x | _ => 0
def SeenRow.rN (row : SeenRow p) : ℝ := match row.seen with | .running _ => row.n | _ => 0
def SeenRow.rA (row : SeenRow p) : ℝ := match row.seen with | .running x => row.n * x | _ => 0

/-- How many units were found failed, and the sum of the ages at which they were; and the same for those still running. -/
noncomputable def foundN (D : ι → SeenRow p) : ℝ := ∑ i, (D i).fN
noncomputable def foundAge (D : ι → SeenRow p) : ℝ := ∑ i, (D i).fA
noncomputable def runN (D : ι → SeenRow p) : ℝ := ∑ i, (D i).rN
noncomputable def runAge (D : ι → SeenRow p) : ℝ := ∑ i, (D i).rA

/-- The best place with `b = 0`, and the slope there. -/
lemma slope_flat (hE : ¬ ∃ i, (D i).Ended) (hF : 0 < foundN D) (hR : 0 < runN D) (h : Fin (0 + 2) → ℝ) :
    (looksOf D).slope ![0, log (foundN D / runN D)] h = h 0 * ((foundN D * runAge D - runN D * foundAge D) / (foundN D + runN D)) := by
  set a := log (foundN D / runN D) with ha
  have ea : exp a = foundN D / runN D := exp_log (div_pos hF hR)
  have ea' : exp (-a) = runN D / foundN D := by rw [exp_neg, ea, inv_div]
  have s1 : lookSlope a = -(runN D / (foundN D + runN D)) := by rw [lookSlope, ea]; field_simp; ring
  have s2 : lookSlope (-a) = -(foundN D / (foundN D + runN D)) := by rw [lookSlope, ea']; field_simp
  have e : (looksOf D).slope ![0, a] h = ∑ i, (-(runN D / (foundN D + runN D)) * (h 0 * (D i).fA + h 1 * (D i).fN) + (foundN D / (foundN D + runN D)) * (h 0 * (D i).rA + h 1 * (D i).rN)) := by
    rw [Looks.slope, Fintype.sum_prod_type, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hi : ¬ (D i).Ended := fun h => hE ⟨i, h⟩
    have o : ∀ x z, odds (![0, a] : Fin (0 + 2) → ℝ) x z = a := fun x z => by rw [odds_plain]; simp
    rw [Fintype.sum_bool]
    simp only [looksOf, rowLook, rowEnd, SeenRow.fA, SeenRow.fN, SeenRow.rA, SeenRow.rN]
    simp only [SeenRow.Ended] at hi
    cases hs : (D i).seen <;> simp only [hs, not_true] at hi ⊢ <;> simp only [neg_dotProduct, zero_dotProduct, oddsVec_dot, o, s1, s2, End.slope] <;> simp only [odds_plain] <;> ring
  have e2 : ∀ c d : ℝ, ∀ f g f' g' : ι → ℝ, ∑ i, (c * (h 0 * f i + h 1 * g i) + d * (h 0 * f' i + h 1 * g' i)) =
      c * (h 0 * ∑ i, f i + h 1 * ∑ i, g i) + d * (h 0 * ∑ i, f' i + h 1 * ∑ i, g' i) := fun c d f g f' g' => by
    simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [e, e2]
  show -(runN D / (foundN D + runN D)) * (h 0 * foundAge D + h 1 * foundN D) + foundN D / (foundN D + runN D) * (h 0 * runAge D + h 1 * runN D) = _
  ring

/-- The highest place of all has `b > 0` exactly if the units found failed were found, on average, at a later age than those still running were seen. -/
lemma right_iff_means (hD : ∀ i, (D i).Legal) (hd : RowsDetermine D) (hE : ¬ ∃ i, (D i).Ended) (hF : 0 < foundN D) (hR : 0 < runN D) {θ : Fin (0 + 2) → ℝ} (hθ : ∀ θ', lookedLik D θ' ≤ lookedLik D θ) :
    0 < θ 0 ↔ runAge D / runN D < foundAge D / foundN D := by
  have hl := looksOf_legal hD
  have low : ∀ θ', (looksOf D).G θ ≤ (looksOf D).G θ' := fun θ' => by have := hθ θ'; rw [lookedLik_eq hE, lookedLik_eq hE] at this; linarith
  have all : ∀ θ, θ ∈ (looksOf D).Dom := fun θ => by rw [dom_univ hE]; trivial
  set u : Fin (0 + 2) → ℝ := ![0, log (foundN D / runN D)] with hu
  have u0 : u 0 = 0 := rfl
  set c := (foundN D * runAge D - runN D * foundAge D) / (foundN D + runN D) with hc
  have cs : ∀ h, (looksOf D).slope u h = h 0 * c := slope_flat hE hF hR
  have mean : runAge D / runN D < foundAge D / foundN D ↔ c < 0 := by
    rw [div_lt_div_iff₀ hR hF, hc, div_neg_iff]
    constructor
    · intro h; exact .inr ⟨by linarith, by linarith⟩
    · rintro (⟨_, h⟩ | ⟨h, _⟩) <;> linarith
  rw [mean]
  have ne : u ≠ θ → (looksOf D).G θ < (looksOf D).G u := fun hne => by
    refine lt_of_le_of_ne (low u) fun e => hne ?_
    exact ((looksOf D).strictConvexOn_G hl (determined_of hd)).eq_of_isMinOn (fun x _ => e.symm.le.trans (low x)) (fun x _ => low x) (all u) (all θ)
  have tan := (looksOf D).above_tangent hl (all u) (all θ)
  rw [cs] at tan
  have d0 : (θ - u) 0 = θ 0 := by simp [u0]
  rw [d0] at tan
  constructor
  · intro hb
    have := ne fun e => by rw [← e, u0] at hb; exact lt_irrefl _ hb
    by_contra hc'
    nlinarith [mul_nonneg hb.le (not_lt.1 hc')]
  · intro hc'
    by_contra hb
    have eu : u = θ := by by_contra hne; have := ne hne; nlinarith [mul_nonneg_of_nonpos_of_nonpos (not_lt.1 hb) hc'.le]
    -- then the slope at `u` would be 0
    have h1 := (looksOf D).hasDeriv_G hl (θ := u) (h := ageDir 0) (t := 0) (all _)
    have h2 : IsLocalMin (fun t : ℝ => (looksOf D).G (u + t • ageDir 0)) 0 := Eventually.of_forall fun t => by
      simp only [zero_smul, add_zero]; rw [eu]; exact low _
    have h3 := h2.hasDerivAt_eq_zero h1
    rw [zero_smul, add_zero, cs] at h3
    have : ageDir 0 0 = 1 := rfl
    rw [this, one_mul] at h3
    exact hc'.ne h3

/-- **Theorem 2 without covariates (b).** If all units are running or failed by an age, there is a best Logistic, and one only, exactly if no one age explains every row and the units found failed were found, on average, at a later age than those
still running were seen. -/
theorem logistic_plain_iff_looked (hD : ∀ i, (D i).Legal) (hE : ¬ ∃ i, (D i).Ended) :
    (∃! q : ℝ × (ℝ × (Fin 0 → ℝ)), IsLogisBest D q.1 q.2) ↔ (¬ ∃ t, ∀ i, (D i).ExplainedBy t) ∧ runAge D / runN D < foundAge D / foundN D := by
  have kind : ∀ i, (∃ x, (D i).seen = .running x) ∨ ∃ x, (D i).seen = .failedBy x := fun i => by
    have hi : ¬ (D i).Ended := fun h => hE ⟨i, h⟩
    simp only [SeenRow.Ended] at hi
    cases hs : (D i).seen <;> simp [hs] at hi ⊢
  have w := fun i => (hD i).1
  -- if no age explains every row there are both kinds, and two ages
  have facts : (¬ ∃ t, ∀ i, (D i).ExplainedBy t) → RowsDetermine D ∧ 0 < foundN D ∧ 0 < runN D := by
    intro hno
    have bothF : ∃ i x, (D i).seen = .failedBy x := by
      by_contra hc
      push Not at hc
      have run : ∀ i, ∃ x, (D i).seen = .running x := fun i => (kind i).resolve_right fun ⟨x, hx⟩ => hc i x hx
      choose x hx using run
      refine hno ⟨∑ i, |x i|, fun i => ?_⟩
      simp only [SeenRow.ExplainedBy, hx]
      exact (le_abs_self _).trans (Finset.single_le_sum (fun j _ => abs_nonneg (x j)) (Finset.mem_univ i))
    have bothR : ∃ i x, (D i).seen = .running x := by
      by_contra hc
      push Not at hc
      have fnd : ∀ i, ∃ x, (D i).seen = .failedBy x := fun i => (kind i).resolve_left fun ⟨x, hx⟩ => hc i x hx
      choose x hx using fnd
      refine hno ⟨-∑ i, |x i|, fun i => ?_⟩
      simp only [SeenRow.ExplainedBy, hx]
      have := Finset.single_le_sum (fun j _ => abs_nonneg (x j)) (Finset.mem_univ i)
      linarith [neg_abs_le (x i)]
    refine ⟨fun h hh => ?_, ?_, ?_⟩
    · by_cases h0 : h 0 = 0
      · obtain ⟨i, x, hx⟩ := bothF
        have := hh i
        simp only [hx, odds_plain, h0] at this
        exact ext_two h0 (by linarith)
      · exfalso
        refine hno ⟨-h 1 / h 0, fun i => ?_⟩
        have := hh i
        rcases kind i with ⟨x, hx⟩ | ⟨x, hx⟩
        all_goals
          simp only [hx, odds_plain] at this
          have e : x = -h 1 / h 0 := by field_simp; linarith
          simp only [SeenRow.ExplainedBy, hx]; linarith
    · obtain ⟨i, x, hx⟩ := bothF
      refine Finset.sum_pos' (fun j _ => ?_) ⟨i, Finset.mem_univ i, by simp only [SeenRow.fN, hx]; exact w i⟩
      simp only [SeenRow.fN]; split; exacts [(w j).le, le_rfl]
    · obtain ⟨i, x, hx⟩ := bothR
      refine Finset.sum_pos' (fun j _ => ?_) ⟨i, Finset.mem_univ i, by simp only [SeenRow.rN, hx]; exact w i⟩
      simp only [SeenRow.rN]; split; exacts [(w j).le, le_rfl]
  constructor
  · rintro ⟨⟨s, k⟩, hbest, huniq⟩
    dsimp only at hbest huniq
    have hno : ¬ ∃ t, ∀ i, (D i).ExplainedBy t := by
      rintro ⟨t, ht⟩
      obtain ⟨a1, a2, a3⟩ := ageDir_spec t
      by_cases hd : RowsDetermine D
      · exact ((logistic_best_iff_looked hD hd hE).1 ⟨s, k, hbest⟩).1 ⟨ageDir t, a1, fun i => (agrees_iff_age a2 _).2 (a3.symm ▸ ht i)⟩
      · -- a direction that changes nothing gives other best answers
        unfold RowsDetermine at hd
        push Not at hd
        obtain ⟨h, hh, h0⟩ := hd
        set θ := toLine s k with hθ
        have hb : 0 < θ 0 := toLine_pos hbest.1 k
        obtain ⟨c, c0, hc⟩ : ∃ c : ℝ, 0 < c ∧ 0 < (θ + c • h) 0 := by
          have ct : Continuous fun t : ℝ => (θ + t • h) 0 := by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; fun_prop
          have := ((ct.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))).eventually (lt_mem_nhds (by simpa using hb))
          obtain ⟨c, h1, h2⟩ := (this.and self_mem_nhdsWithin).exists
          exact ⟨c, h2, h1⟩
        have same : lineLogLik D (θ + c • h) = lineLogLik D θ := by
          rw [← lookedLik_eq_line hD hE hc, ← lookedLik_eq_line hD hE hb]
          refine Finset.sum_congr rfl fun i _ => ?_
          have := hh i
          rcases kind i with ⟨x, hx⟩ | ⟨x, hx⟩
          all_goals
            simp only [hx, odds_plain] at this ⊢
            have e : (θ + c • h) 0 * x + (θ + c • h) 1 = θ 0 * x + θ 1 := by
              simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; linear_combination c * this
            rw [e]
        have hbest' : IsLogisBest D (1 / (θ + c • h) 0) (-(θ + c • h) 1 / (θ + c • h) 0, fun i => -(θ + c • h) i.succ.succ / (θ + c • h) 0) := by
          refine (isLogisBest_iff (by positivity) _).2 fun θ' hθ' => ?_
          rw [toLine_surj hc, same]; exact (isLogisBest_iff hbest.1 k).1 hbest θ' hθ'
        have e := huniq (_, _) hbest'
        have e1 := congrArg (fun q : ℝ × (ℝ × (Fin 0 → ℝ)) => toLine q.1 q.2) e
        simp only [toLine_surj hc] at e1
        have : c • h = 0 := by rw [← hθ] at e1; simpa using e1
        exact h0 ((smul_eq_zero.1 this).resolve_left c0.ne')
    obtain ⟨hd, hF, hR⟩ := facts hno
    obtain ⟨-, θ, hθ, hb⟩ := (logistic_best_iff_looked hD hd hE).1 ⟨s, k, hbest⟩
    exact ⟨hno, (right_iff_means hD hd hE hF hR hθ).1 hb⟩
  · rintro ⟨hno, hm⟩
    obtain ⟨hd, hF, hR⟩ := facts hno
    have nodir : ¬ ∃ h : Fin (0 + 2) → ℝ, h ≠ 0 ∧ ∀ i, (D i).AgreesWith h := by
      rintro ⟨h, h0, ha⟩
      rcases lt_trichotomy (h 0) 0 with hb | hb | hb
      · -- found failed before `t`, and running after it
        set t := -h 1 / h 0 with ht
        have key : ∀ x, h 0 * x + h 1 = h 0 * (x - t) := fun x => by have := hb.ne; rw [ht]; field_simp; ring
        have h1 : foundAge D ≤ t * foundN D := by
          rw [foundAge, foundN, Finset.mul_sum]
          refine Finset.sum_le_sum fun i _ => ?_
          have := ha i
          rcases kind i with ⟨x, hx⟩ | ⟨x, hx⟩ <;> simp only [hx, SeenRow.AgreesWith, SeenRow.fN, SeenRow.fA, odds_plain, key] at this ⊢
          · simp
          · have : x ≤ t := by by_contra hc; nlinarith [mul_neg_of_neg_of_pos hb (sub_pos.2 (not_le.1 hc))]
            nlinarith [w i]
        have h2 : t * runN D ≤ runAge D := by
          rw [runAge, runN, Finset.mul_sum]
          refine Finset.sum_le_sum fun i _ => ?_
          have := ha i
          rcases kind i with ⟨x, hx⟩ | ⟨x, hx⟩ <;> simp only [hx, SeenRow.AgreesWith, SeenRow.rN, SeenRow.rA, odds_plain, key] at this ⊢
          · have : t ≤ x := by by_contra hc; nlinarith [mul_pos_of_neg_of_neg hb (sub_neg.2 (not_le.1 hc))]
            nlinarith [w i]
          · simp
        have h3 := (div_le_iff₀ hF).2 h1
        have h4 := (le_div_iff₀ hR).2 h2
        linarith
      · rcases lt_or_ge (h 1) 0 with h1 | h1
        · -- all running
          have : foundN D = 0 := Finset.sum_eq_zero fun i _ => by
            have := ha i
            rcases kind i with ⟨x, hx⟩ | ⟨x, hx⟩ <;> simp only [hx, SeenRow.AgreesWith, SeenRow.fN, odds_plain, hb] at this ⊢
            linarith
          linarith
        · have h1 : 0 < h 1 := lt_of_le_of_ne h1 fun e => h0 (ext_two hb e.symm)
          have : runN D = 0 := Finset.sum_eq_zero fun i _ => by
            have := ha i
            rcases kind i with ⟨x, hx⟩ | ⟨x, hx⟩ <;> simp only [hx, SeenRow.AgreesWith, SeenRow.rN, odds_plain, hb] at this ⊢
            linarith
          linarith
      · exact hno ⟨_, fun i => (agrees_iff_age hb _).1 (ha i)⟩
    obtain ⟨θ, hθ, -⟩ := looked_highest hD hd hE nodir
    obtain ⟨s, k, hbest⟩ := (logistic_best_iff_looked hD hd hE).2 ⟨nodir, θ, hθ, (right_iff_means hD hd hE hF hR hθ).2 hm⟩
    exact ⟨(s, k), hbest, fun q hq => by obtain ⟨a, b⟩ := logistic_one_best hD hd hq hbest; exact Prod.ext a b⟩

end Plain

/-! ## The LogLogistic -/

/-- What is known, on the logs of the ages. -/
noncomputable def seenOnLog : Seen → Seen
  | .failedAt x => .failedAt (log x)
  | .running x => .running (log x)
  | .failedBy x => .failedBy (log x)
  | .failedBetween x y => .failedBetween (log x) (log y)

noncomputable def onLog (D : ι → SeenRow p) : ι → SeenRow p := fun i => ⟨seenOnLog (D i).seen, (D i).n, (D i).z⟩

/-- The ages are above 0. -/
def SeenRow.AgesPos (row : SeenRow p) : Prop :=
  match row.seen with
  | .failedAt x => 0 < x
  | .running x => 0 < x
  | .failedBy x => 0 < x
  | .failedBetween x y => 0 < x ∧ 0 < y

/-- The log-likelihood of the LogLogistic, or of a regression: `log alpha` of a unit is `k.1 + k.2 ⬝ᵥ z`, the shape `beta`. -/
noncomputable def loglogisLik (D : ι → SeenRow p) (beta : ℝ) (k : ℝ × (Fin p → ℝ)) : ℝ :=
  ∑ i, (D i).n * log (seenChance (fun x => 1 - llSurv (exp (k.1 + k.2 ⬝ᵥ (D i).z)) beta x) (llDens (exp (k.1 + k.2 ⬝ᵥ (D i).z)) beta) (D i).seen)

/-- What does not hang on the parameters. -/
noncomputable def logAges (D : ι → SeenRow p) : ℝ := ∑ i, (D i).n * match (D i).seen with | .failedAt x => log x | _ => 0

variable {D : ι → SeenRow p}

omit [Fintype ι] in
lemma onLog_legal (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) : ∀ i, (onLog D i).Legal := fun i => by
  have h1 := hD i; have h2 := hp i
  simp only [SeenRow.Legal, SeenRow.AgesPos, onLog] at *
  refine ⟨h1.1, ?_⟩
  cases hs : (D i).seen <;> simp only [hs, seenOnLog] at *
  exact log_lt_log h2.1 h1.2

/-- The likelihood is that of the Logistic with the spread `1 / beta` on the logs of the ages, less what does not hang on the parameters. -/
theorem loglogisLik_eq (hp : ∀ i, (D i).AgesPos) {beta : ℝ} (hb : 0 < beta) (k : ℝ × (Fin p → ℝ)) :
    loglogisLik D beta k = logisLik (onLog D) (1 / beta) k - logAges D := by
  rw [loglogisLik, logisLik, logAges, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  show _ = (D i).n * _ - (D i).n * _
  rw [← mul_sub]
  have h2 := hp i
  simp only [SeenRow.AgesPos] at h2
  simp only [onLog]
  congr 1
  set m := k.1 + k.2 ⬝ᵥ (D i).z
  have pw : ∀ x : ℝ, 0 < x → ∀ c : ℝ, (x / exp m) ^ c = exp (c * (log x - m)) := fun x hx c => by
    rw [rpow_def_of_pos (by positivity), log_div hx.ne' (exp_ne_zero _), log_exp, mul_comm]
  have eF : ∀ x, 0 < x → 1 - llSurv (exp m) beta x = logisF m (1 / beta) (log x) := fun x hx => by
    have e : -((log x - m) / (1 / beta)) = -(beta * (log x - m)) := by field_simp
    rw [llSurv, logisF, pw x hx, e, share_eq]
  have ed : ∀ x, 0 < x → llDens (exp m) beta x = logisDens m (1 / beta) (log x) / x := fun x hx => by
    have e : -((log x - m) / (1 / beta)) = -(beta * (log x - m)) := by field_simp
    have e2 : exp ((beta - 1) * (log x - m)) = exp (beta * (log x - m)) * exp m / x := by
      rw [show (beta - 1) * (log x - m) = beta * (log x - m) + m - log x by ring, exp_sub, exp_add, exp_log hx]
    have e3 : exp (-(beta * (log x - m))) * exp (beta * (log x - m)) = 1 := by rw [← exp_add]; simp
    rw [llDens, logisDens, pw x hx, pw x hx, e, e2]
    have a := exp_pos (beta * (log x - m)); have b := exp_pos (-(beta * (log x - m))); have c := exp_pos m
    set A := exp (beta * (log x - m)); set B := exp (-(beta * (log x - m)))
    have : (1 + B) ^ 2 * A = (1 + A) ^ 2 * B := by linear_combination (A - B) * e3 * (-1) + 0 * e3
    field_simp
    linear_combination this
  cases hs : (D i).seen <;> simp only [hs, seenOnLog, seenChance] at h2 ⊢
  · rename_i x
    have : 0 < logisDens m (1 / beta) (log x) := by unfold logisDens; positivity
    rw [ed x h2, log_div this.ne' h2.ne']
  · rename_i x; rw [eF x h2, sub_zero]
  · rename_i x; rw [eF x h2, sub_zero]
  · rename_i x y; rw [eF x h2.1, eF y h2.2, sub_zero]

/-- `(beta, k)` is a best answer. -/
def IsLoglogisBest (D : ι → SeenRow p) (beta : ℝ) (k : ℝ × (Fin p → ℝ)) : Prop := 0 < beta ∧ ∀ b k', 0 < b → loglogisLik D b k' ≤ loglogisLik D beta k

/-- The best LogLogistic is the best Logistic of the logs of the ages. So each theorem on the Logistic, of the rows `onLog D`, is one on the LogLogistic. -/
theorem isLoglogisBest_iff (hp : ∀ i, (D i).AgesPos) {beta : ℝ} (hb : 0 < beta) (k : ℝ × (Fin p → ℝ)) : IsLoglogisBest D beta k ↔ IsLogisBest (onLog D) (1 / beta) k := by
  constructor
  · intro h
    refine ⟨by positivity, fun s k' hs => ?_⟩
    have := h.2 (1 / s) k' (by positivity)
    rw [loglogisLik_eq hp (by positivity), loglogisLik_eq hp hb, one_div_one_div] at this; linarith
  · intro h
    refine ⟨hb, fun b k' hb' => ?_⟩
    have := h.2 (1 / b) k' (by positivity)
    rw [loglogisLik_eq hp hb', loglogisLik_eq hp hb]; linarith

lemma exists_loglogis_iff (hp : ∀ i, (D i).AgesPos) : (∃ beta k, IsLoglogisBest D beta k) ↔ ∃ s k, IsLogisBest (onLog D) s k := by
  constructor
  · rintro ⟨b, k, h⟩; exact ⟨1 / b, k, (isLoglogisBest_iff hp h.1 k).1 h⟩
  · rintro ⟨s, k, h⟩
    have hs := h.1
    exact ⟨1 / s, k, (isLoglogisBest_iff hp (by positivity) k).2 (by rwa [one_div_one_div])⟩

/-- **Theorem 1**, LogLogistic: one best answer at most. -/
theorem loglogistic_one_best (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) (hd : RowsDetermine (onLog D)) {beta beta' : ℝ} {k k' : ℝ × (Fin p → ℝ)}
    (h : IsLoglogisBest D beta k) (h' : IsLoglogisBest D beta' k') : beta = beta' ∧ k = k' := by
  obtain ⟨a, b⟩ := logistic_one_best (onLog_legal hD hp) hd ((isLoglogisBest_iff hp h.1 k).1 h) ((isLoglogisBest_iff hp h'.1 k').1 h')
  exact ⟨by simpa using a, b⟩

/-- **Theorem 2 (a)**, LogLogistic. -/
theorem loglogistic_best_iff_dir (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) (hd : RowsDetermine (onLog D)) (hE : ∃ i, (onLog D i).Ended) :
    (∃ beta k, IsLoglogisBest D beta k) ↔ ¬ ∃ h : Fin (p + 2) → ℝ, h ≠ 0 ∧ 0 ≤ h 0 ∧ ∀ i, (onLog D i).AgreesWith h :=
  (exists_loglogis_iff hp).trans (logistic_best_iff (onLog_legal hD hp) hd hE)

omit [Fintype ι] in
lemma ended_onLog : (∃ i, (onLog D i).Ended) ↔ ∃ i, (D i).Ended := exists_congr fun i => by
  simp only [onLog, SeenRow.Ended]; cases (D i).seen <;> simp [seenOnLog]

omit [Fintype ι] in
lemma explained_onLog (hp : ∀ i, (D i).AgesPos) : (∃ t, ∀ i, (onLog D i).ExplainedBy t) ↔ ∃ t, 0 < t ∧ ∀ i, (D i).ExplainedBy t := by
  have key : ∀ t, 0 < t → ∀ i, ((onLog D i).ExplainedBy (log t) ↔ (D i).ExplainedBy t) := fun t ht i => by
    have h2 := hp i
    simp only [onLog, SeenRow.ExplainedBy, SeenRow.AgesPos] at *
    cases hs : (D i).seen <;> simp only [hs, seenOnLog] at *
    · exact ⟨fun e => log_injOn_pos h2 ht e, fun e => e ▸ rfl⟩
    · exact log_le_log_iff h2 ht
    · exact log_le_log_iff ht h2
    · exact and_congr (log_le_log_iff h2.1 ht) (log_le_log_iff ht h2.2)
  constructor
  · rintro ⟨t, h⟩; exact ⟨exp t, exp_pos t, fun i => (key _ (exp_pos t) i).1 (by rw [log_exp]; exact h i)⟩
  · rintro ⟨t, ht, h⟩; exact ⟨log t, fun i => (key t ht i).2 (h i)⟩

/-- **Theorem 2 without covariates (a)**, LogLogistic, with `alpha = exp k.1`. -/
theorem loglogistic_plain_iff {D : ι → SeenRow 0} (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) (hE : ∃ i, (D i).Ended) :
    (∃ beta k, IsLoglogisBest D beta k) ↔ ¬ ∃ t, 0 < t ∧ ∀ i, (D i).ExplainedBy t := by
  rw [exists_loglogis_iff hp, logistic_plain_iff (onLog_legal hD hp) (ended_onLog.2 hE), explained_onLog hp]

/-- **Theorem 2 without covariates (b)**, LogLogistic: the means are of the logs of the ages. -/
theorem loglogistic_plain_iff_looked {D : ι → SeenRow 0} (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) (hE : ¬ ∃ i, (D i).Ended) :
    (∃! q : ℝ × (ℝ × (Fin 0 → ℝ)), IsLoglogisBest D q.1 q.2) ↔
      (¬ ∃ t, 0 < t ∧ ∀ i, (D i).ExplainedBy t) ∧ runAge (onLog D) / runN (onLog D) < foundAge (onLog D) / foundN (onLog D) := by
  rw [← explained_onLog hp, ← logistic_plain_iff_looked (onLog_legal hD hp) (fun h => hE (ended_onLog.1 h))]
  constructor
  · rintro ⟨⟨b, k⟩, h, hu⟩
    refine ⟨(1 / b, k), (isLoglogisBest_iff hp h.1 k).1 h, fun q hq => ?_⟩
    have h0 := hq.1
    have := hu (1 / q.1, q.2) ((isLoglogisBest_iff hp (by positivity) q.2).2 (by rwa [one_div_one_div]))
    rw [Prod.ext_iff] at this ⊢
    have h1 := this.1
    dsimp only at h1 ⊢
    exact ⟨by rw [← h1, one_div_one_div], this.2⟩
  · rintro ⟨⟨s, k⟩, h, hu⟩
    have h0 := h.1
    refine ⟨(1 / s, k), (isLoglogisBest_iff hp (by positivity) k).2 (by rwa [one_div_one_div]), fun q hq => ?_⟩
    have := hu (1 / q.1, q.2) ((isLoglogisBest_iff hp hq.1 q.2).1 hq)
    rw [Prod.ext_iff] at this ⊢
    have h1 := this.1
    dsimp only at h1 ⊢
    exact ⟨by rw [← h1, one_div_one_div], this.2⟩

end Surpyval.LS

#print axioms Surpyval.LS.logistic_plain_iff
#print axioms Surpyval.LS.logistic_plain_iff_looked
#print axioms Surpyval.LS.isLoglogisBest_iff
#print axioms Surpyval.LS.loglogistic_one_best
#print axioms Surpyval.LS.loglogistic_best_iff_dir
#print axioms Surpyval.LS.loglogistic_plain_iff
#print axioms Surpyval.LS.loglogistic_plain_iff_looked
