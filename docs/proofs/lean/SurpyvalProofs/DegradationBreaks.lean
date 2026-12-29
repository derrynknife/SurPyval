import SurpyvalProofs.GeneralLogConcave
import SurpyvalProofs.DegradationInequalities

/-!
# Destructive degradation: the likelihood, and directions that are free

Units are broken at transformed times `φ i`, with readings `y i` (their logs for a LogNormal response) that are exact, or
known to be at least or at most a value; `y = β₀ + β₁ φ + σ W`, `W` of a law with a log-concave density (`LogConcaveLaw`: the
Normal, the Logistic, and the smallest and the largest extreme value). Theorem 11 (a) of `degradation_joint.rst`, and that a
free direction leaves no best answer.
-/

open Set Filter Topology Real

namespace Surpyval.DegradationBreaks

open Surpyval.GeneralBest Surpyval.GeneralLogConcave Surpyval.DegradationInequalities

/-- What is known of a reading. -/
inductive Reading
  /-- it is the value -/
  | exact
  /-- it is at least the value -/
  | atLeast
  /-- it is at most the value -/
  | atMost
  deriving DecidableEq

variable {ι : Type*} [Fintype ι]

/-- What a row adds at `W = w`, less the `log b` of an exact one. -/
noncomputable def part (F g : ℝ → ℝ) : Reading → ℝ → ℝ
  | .exact, w => log (g w)
  | .atLeast, w => log (1 - F w)
  | .atMost, w => log (F w)

/-- The log-likelihood of `y = β₀ + β₁ φ + σ W`: a density for an exact reading, and a chance for another. -/
noncomputable def breakLogLik (F g : ℝ → ℝ) (φ y : ι → ℝ) (know : ι → Reading) (β₀ β₁ σ : ℝ) : ℝ :=
  ∑ i, match know i with
    | .exact => log (g ((y i - (β₀ + β₁ * φ i)) / σ) / σ)
    | .atLeast => log (1 - F ((y i - (β₀ + β₁ * φ i)) / σ))
    | .atMost => log (F ((y i - (β₀ + β₁ * φ i)) / σ))

/-- A *best answer*: no other parameters have a higher likelihood. -/
def IsBreakBest (F g : ℝ → ℝ) (φ y : ι → ℝ) (know : ι → Reading) (β₀ β₁ σ : ℝ) : Prop :=
  0 < σ ∧ ∀ β₀' β₁' σ', 0 < σ' → breakLogLik F g φ y know β₀' β₁' σ' ≤ breakLogLik F g φ y know β₀ β₁ σ

/-- `d(i) = d_a + d_c φ i + d_b y i`, for `d = (d_a, d_c, d_b)`. -/
def along (φ y : ι → ℝ) (d : ℝ × ℝ × ℝ) (i : ι) : ℝ := d.1 + d.2.1 * φ i + d.2.2 * y i

/-- The log-likelihood in `(a, c, b)`, `b = 1 / σ`, `a = -β₀ / σ` and `c = -β₁ / σ`. -/
noncomputable def lineLik (F g : ℝ → ℝ) (φ y : ι → ℝ) (know : ι → Reading) (θ : ℝ × ℝ × ℝ) : ℝ :=
  ∑ i, (part F g (know i) (along φ y θ i) + if know i = .exact then log θ.2.2 else 0)

/-- A direction is *free*. -/
def Free (φ y : ι → ℝ) (know : ι → Reading) (d : ℝ × ℝ × ℝ) : Prop :=
  0 ≤ d.2.2 ∧ (∀ i, know i = .exact → along φ y d i = 0) ∧ (∀ i, know i = .atLeast → along φ y d i ≤ 0) ∧
    (∀ i, know i = .atMost → 0 ≤ along φ y d i) ∧
    ((∃ i, along φ y d i ≠ 0) ∨ (0 < d.2.2 ∧ ∃ i, know i = .exact))

variable {F g ψ : ℝ → ℝ} {φ y : ι → ℝ} {know : ι → Reading}

omit [Fintype ι] in
lemma along_add (x d : ℝ × ℝ × ℝ) (i : ι) : along φ y (x + d) i = along φ y x i + along φ y d i := by
  simp only [along, Prod.fst_add, Prod.snd_add]; ring

omit [Fintype ι] in
lemma along_smul (r : ℝ) (d : ℝ × ℝ × ℝ) (i : ι) : along φ y (r • d) i = r * along φ y d i := by
  simp only [along, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring

/-- The two sets of parameters give the same. -/
lemma lineLik_eq (h : LogConcaveLaw F g ψ) {σ : ℝ} (hσ : 0 < σ) (β₀ β₁ : ℝ) :
    breakLogLik F g φ y know β₀ β₁ σ = lineLik F g φ y know (-β₀ / σ, -β₁ / σ, 1 / σ) := by
  unfold breakLogLik lineLik
  refine Finset.sum_congr rfl fun i _ => ?_
  have e : along φ y (-β₀ / σ, -β₁ / σ, 1 / σ) i = (y i - (β₀ + β₁ * φ i)) / σ := by
    simp only [along]; field_simp; ring
  rw [e]
  cases hi : know i with
  | exact =>
    simp only [part, ite_true]
    rw [log_div (h.pos _).ne' hσ.ne', one_div, log_inv]; ring
  | atLeast => simp [part]
  | atMost => simp [part]

/-- A best answer is a highest place over `b > 0`. -/
lemma best_iff_highest (h : LogConcaveLaw F g ψ) {σ : ℝ} (hσ : 0 < σ) (β₀ β₁ : ℝ) :
    IsBreakBest F g φ y know β₀ β₁ σ ↔ Highest (lineLik F g φ y know) {θ | 0 < θ.2.2} (-β₀ / σ, -β₁ / σ, 1 / σ) := by
  constructor
  · rintro ⟨_, hb⟩
    refine ⟨by simpa using hσ, fun θ hθ => ?_⟩
    have hθ : 0 < θ.2.2 := hθ
    have := hb (-θ.1 / θ.2.2) (-θ.2.1 / θ.2.2) (1 / θ.2.2) (by positivity)
    rw [lineLik_eq h hσ, lineLik_eq h (by positivity)] at this
    have e : (-(-θ.1 / θ.2.2) / (1 / θ.2.2), -(-θ.2.1 / θ.2.2) / (1 / θ.2.2), 1 / (1 / θ.2.2)) = θ := by
      ext <;> simp <;> field_simp
    rwa [e] at this
  · rintro ⟨_, hb⟩
    refine ⟨hσ, fun β₀' β₁' σ' hσ' => ?_⟩
    rw [lineLik_eq h hσ, lineLik_eq h hσ']
    exact hb _ (show 0 < 1 / σ' by positivity)

lemma exists_best_iff (h : LogConcaveLaw F g ψ) :
    (∃ β₀ β₁ σ, IsBreakBest F g φ y know β₀ β₁ σ) ↔ ∃ θ, Highest (lineLik F g φ y know) {θ | 0 < θ.2.2} θ := by
  constructor
  · rintro ⟨β₀, β₁, σ, hb⟩; exact ⟨_, (best_iff_highest h hb.1 β₀ β₁).1 hb⟩
  · rintro ⟨θ, hθ⟩
    have hb : 0 < θ.2.2 := hθ.1
    refine ⟨-θ.1 / θ.2.2, -θ.2.1 / θ.2.2, 1 / θ.2.2, (best_iff_highest h (by positivity) _ _).2 ?_⟩
    have e : (-(-θ.1 / θ.2.2) / (1 / θ.2.2), -(-θ.2.1 / θ.2.2) / (1 / θ.2.2), 1 / (1 / θ.2.2)) = θ := by
      ext <;> simp <;> field_simp
    rwa [e]

/-! ## (a) -/

/-- What each row adds is strictly concave in `W`. -/
lemma part_concave (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (k : Reading) : StrictConcaveOn ℝ univ (part F g k) := by
  cases k with
  | exact => exact h.log_density_strictConcave hs
  | atLeast => exact h.log_above_strictConcave hs
  | atMost => exact h.log_below_strictConcave hs

lemma half_convex : Convex ℝ {θ : ℝ × ℝ × ℝ | 0 < θ.2.2} :=
  (convex_Ioi (0 : ℝ)).is_linear_preimage (f := fun θ : ℝ × ℝ × ℝ => θ.2.2)
    ⟨fun _ _ => rfl, fun _ _ => rfl⟩

/-- **Theorem 11 (a)** of degradation_joint.rst. The log-likelihood is concave in `(a, c, b)`. -/
theorem breaks_concave (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) :
    ConcaveOn ℝ {θ : ℝ × ℝ × ℝ | 0 < θ.2.2} (lineLik F g φ y know) := by
  refine ⟨half_convex, fun x hx w hw α β hα hβ hαβ => ?_⟩
  unfold lineLik
  simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have h1 := (part_concave h hs (know i)).concaveOn.2 (mem_univ (along φ y x i)) (mem_univ (along φ y w i)) hα hβ hαβ
  have h2 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hx) (mem_Ioi.2 hw) hα hβ hαβ
  rw [along_add, along_smul, along_smul]
  simp only [smul_eq_mul, Prod.snd_add, Prod.smul_snd] at h1 h2 ⊢
  split_ifs <;> linarith

/-! ## A free direction leaves none -/

/-- Along a free direction every row gains or stays, and one gains. -/
lemma free_rises (h : LogConcaveLaw F g ψ) {d : ℝ × ℝ × ℝ} (hd : Free φ y know d) {θ : ℝ × ℝ × ℝ} (hθ : 0 < θ.2.2) :
    lineLik F g φ y know θ < lineLik F g φ y know (θ + d) := by
  obtain ⟨h0, h1, h2, h3, h4⟩ := hd
  have hle : log θ.2.2 ≤ log (θ + d).2.2 := log_le_log hθ (by simpa using h0)
  have each : ∀ i, part F g (know i) (along φ y θ i) + (if know i = .exact then log θ.2.2 else 0)
      ≤ part F g (know i) (along φ y (θ + d) i) + (if know i = .exact then log (θ + d).2.2 else 0) := by
    intro i
    rw [along_add]
    cases hi : know i with
    | exact => rw [h1 i hi, add_zero]; simpa using hle
    | atLeast =>
      simp only [part, reduceCtorEq, ite_false, add_zero]
      refine log_le_log (sub_pos.2 (h.F_lt_one _)) (sub_le_sub_left (h.strictMono.monotone ?_) 1)
      linarith [h2 i hi]
    | atMost =>
      simp only [part, reduceCtorEq, ite_false, add_zero]
      exact log_le_log (h.F_pos _) (h.strictMono.monotone (by linarith [h3 i hi]))
  refine Finset.sum_lt_sum (fun i _ => each i) ?_
  rcases h4 with ⟨i, hi⟩ | ⟨hb, i, hi⟩
  · refine ⟨i, Finset.mem_univ i, ?_⟩
    rw [along_add]
    cases hk : know i with
    | exact => exact absurd (h1 i hk) hi
    | atLeast =>
      simp only [part, reduceCtorEq, ite_false, add_zero]
      refine log_lt_log (sub_pos.2 (h.F_lt_one _)) (sub_lt_sub_left (h.strictMono ?_) 1)
      linarith [lt_of_le_of_ne (h2 i hk) hi]
    | atMost =>
      simp only [part, reduceCtorEq, ite_false, add_zero]
      exact log_lt_log (h.F_pos _) (h.strictMono (by linarith [lt_of_le_of_ne (h3 i hk) (Ne.symm hi)]))
  · refine ⟨i, Finset.mem_univ i, ?_⟩
    rw [along_add, h1 i hi, add_zero, hi]
    simp only [ite_true]
    have : log θ.2.2 < log (θ + d).2.2 := log_lt_log hθ (by simpa using hb)
    linarith

/-- **Theorem 11 (none)** of degradation_joint.rst. A free direction leaves no best answer. -/
theorem breaks_none_if_free (h : LogConcaveLaw F g ψ) {d : ℝ × ℝ × ℝ} (hd : Free φ y know d) :
    ¬∃ β₀ β₁ σ, IsBreakBest F g φ y know β₀ β₁ σ := by
  rw [exists_best_iff h]
  rintro ⟨θ, hθ, hb⟩
  have hθ : 0 < θ.2.2 := hθ
  have h1 := free_rises (φ := φ) (y := y) (know := know) h hd hθ
  have hmem : 0 < (θ + d).2.2 := by
    have := hd.1
    simp only [Prod.snd_add]; linarith
  exact absurd (hb (θ + d) hmem) (not_le.2 h1)

/-! ## Far out every row falls -/

omit [Fintype ι] in
/-- A concave function lies below its tangent. -/
lemma below_line {f : ℝ → ℝ} (hf : ConcaveOn ℝ univ f) {m x : ℝ} (hd : HasDerivAt f m x) (w : ℝ) :
    f w ≤ f x + m * (w - x) := by
  have hn := hf.neg
  rcases lt_trichotomy x w with h | h | h
  · have := hn.le_slope_of_hasDerivAt (mem_univ x) (mem_univ w) h hd.neg
    rw [slope_def_field, le_div_iff₀ (sub_pos.2 h)] at this
    simp only [Pi.neg_apply] at this
    linarith
  · subst h; simp
  · have := hn.slope_le_of_hasDerivAt (mem_univ w) (mem_univ x) h hd.neg
    rw [slope_def_field, div_le_iff₀ (sub_pos.2 h)] at this
    simp only [Pi.neg_apply] at this
    linarith

/-- The density rises somewhere: else there would be more than all below. -/
lemma rises_somewhere (h : LogConcaveLaw F g ψ) : ∃ z, 0 < ψ z := by
  by_contra hcon
  push Not at hcon
  have hg : Antitone g := antitone_of_hasDerivAt_nonpos h.slope fun z =>
    mul_nonpos_of_nonneg_of_nonpos (h.pos z).le (hcon z)
  have hm : MonotoneOn (fun z => F z - g 0 * z) (Iic 0) := by
    have hd : ∀ z, HasDerivAt (fun z => F z - g 0 * z) (g z - g 0) z := fun z => by
      simpa using (h.density z).fun_sub ((hasDerivAt_id' z).const_mul (g 0))
    refine monotoneOn_of_deriv_nonneg (convex_Iic 0) (fun z _ => (hd z).continuousAt.continuousWithinAt)
      (fun z _ => (hd z).differentiableAt.differentiableWithinAt) fun z hz => ?_
    rw [(hd z).deriv, sub_nonneg]
    exact hg (interior_subset hz)
  have hF := h.F_pos 0
  have hz : -(F 0 + 1) / g 0 ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) (h.pos 0).le
  have := hm (mem_Iic.2 hz) (mem_Iic.2 le_rfl) hz
  simp only [mul_zero, sub_zero] at this
  rw [mul_div_cancel₀ _ (h.pos 0).ne'] at this
  linarith [h.F_pos (-(F 0 + 1) / g 0)]

/-- How far `w` is on the wrong side of a row. -/
def wrong : Reading → ℝ → ℝ
  | .exact, w => |w|
  | .atLeast, w => max w 0
  | .atMost, w => max (-w) 0

lemma wrong_nonneg (k : Reading) (w : ℝ) : 0 ≤ wrong k w := by
  cases k with
  | exact => exact abs_nonneg _
  | atLeast => exact le_max_right _ _
  | atMost => exact le_max_right _ _

/-- Each row falls at least in proportion to how far `W` is on the wrong side (Lemma 2 of the page cited). -/
lemma part_le (h : LogConcaveLaw F g ψ) : ∃ C B : ℝ, 0 ≤ C ∧ 0 < B ∧ ∀ k w, part F g k w ≤ C - B * wrong k w := by
  have hlg : ∀ z, HasDerivAt (fun z => log (g z)) (ψ z) z := fun z =>
    ((h.slope z).log (h.pos z).ne').congr_deriv (mul_div_cancel_left₀ _ (h.pos z).ne')
  obtain ⟨u, hu⟩ := rises_somewhere h
  obtain ⟨v, hv⟩ := rises_somewhere h.flip
  have hv : ψ (-v) < 0 := by linarith
  have t1 := below_line h.log_density_concave (hlg u)
  have t2 := below_line h.log_density_concave (hlg (-v))
  have t3 := below_line h.log_below_concave (h.hasDeriv_log_below 0).1
  have hF0 := h.F_pos 0
  have hF1 := h.F_lt_one 0
  have t4 := below_line h.log_above_concave (((h.density 0).const_sub 1).log (sub_pos.2 hF1).ne')
  have m3 : 0 < g 0 / F 0 := div_pos (h.pos 0) hF0
  have m4 : -g 0 / (1 - F 0) < 0 := div_neg_of_neg_of_pos (by linarith [h.pos 0]) (sub_pos.2 hF1)
  set m₃ := g 0 / F 0
  set m₄ := -g 0 / (1 - F 0)
  let B := min (min (ψ u) (-ψ (-v))) (min m₃ (-m₄))
  have hB : 0 < B := lt_min (lt_min hu (by linarith)) (lt_min m3 (by linarith))
  let C := max 0 (max (log (g u) - ψ u * u) (log (g (-v)) - ψ (-v) * -v))
  have hC : 0 ≤ C := le_max_left _ _
  have b1 : B ≤ ψ u := (min_le_left _ _).trans (min_le_left _ _)
  have b2 : B ≤ -ψ (-v) := (min_le_left _ _).trans (min_le_right _ _)
  have b3 : B ≤ m₃ := (min_le_right _ _).trans (min_le_left _ _)
  have b4 : B ≤ -m₄ := (min_le_right _ _).trans (min_le_right _ _)
  have c1 : log (g u) - ψ u * u ≤ C := (le_max_left _ _).trans (le_max_right _ _)
  have c2 : log (g (-v)) - ψ (-v) * -v ≤ C := (le_max_right _ _).trans (le_max_right _ _)
  have l0 : log (F 0) ≤ 0 := log_nonpos hF0.le hF1.le
  have l1 : log (1 - F 0) ≤ 0 := log_nonpos (sub_pos.2 hF1).le (by linarith)
  refine ⟨C, B, hC, hB, fun k w => ?_⟩
  cases k with
  | exact =>
    simp only [part, wrong]
    rcases le_total 0 w with hw | hw
    · rw [abs_of_nonneg hw]
      have := t2 w
      nlinarith [mul_le_mul_of_nonneg_right b2 hw]
    · rw [abs_of_nonpos hw]
      have := t1 w
      nlinarith [mul_le_mul_of_nonneg_right b1 (neg_nonneg.2 hw)]
  | atLeast =>
    simp only [part, wrong]
    rcases le_total 0 w with hw | hw
    · rw [max_eq_left hw]
      have := t4 w
      nlinarith [mul_le_mul_of_nonneg_right b4 hw]
    · rw [max_eq_right hw, mul_zero, sub_zero]
      exact (log_nonpos (sub_pos.2 (h.F_lt_one w)).le (by linarith [h.F_pos w])).trans hC
  | atMost =>
    simp only [part, wrong]
    rcases le_total 0 w with hw | hw
    · rw [max_eq_right (by linarith), mul_zero, sub_zero]
      exact (log_nonpos (h.F_pos w).le (h.F_lt_one w).le).trans hC
    · rw [max_eq_left (by linarith)]
      have := t3 w
      nlinarith [mul_le_mul_of_nonneg_right b3 (neg_nonneg.2 hw)]

/-- Without a free direction the rows see every way out with `b ≥ 0`. -/
lemma ways_seen (hne : ∀ d : ℝ × ℝ × ℝ, 0 ≤ d.2.2 → (∀ i, wrong (know i) (along φ y d i) = 0) → d = 0) :
    ∃ m > 0, ∀ θ : ℝ × ℝ × ℝ, 0 ≤ θ.2.2 → m * ‖θ‖ ≤ ∑ i, wrong (know i) (along φ y θ i) := by
  have hc : ∀ i, Continuous fun d : ℝ × ℝ × ℝ => wrong (know i) (along φ y d i) := fun i => by
    unfold along
    cases know i <;> simp only [wrong] <;> fun_prop
  obtain ⟨m, hm, h⟩ := least_multiple_of_norm
    (h := fun d : ℝ × ℝ × ℝ => (∑ i, wrong (know i) (along φ y d i)) + max (-d.2.2) 0)
    ((continuous_finsetSum _ fun i _ => hc i).add (by fun_prop)) (fun r d hr => by
      simp only [along_smul, Prod.smul_snd, smul_eq_mul]
      rw [mul_add, Finset.mul_sum]
      congr 1
      · refine Finset.sum_congr rfl fun i _ => ?_
        cases know i <;> simp only [wrong]
        · rw [abs_mul, abs_of_nonneg hr]
        · rw [mul_max_of_nonneg _ _ hr, mul_zero]
        · rw [mul_max_of_nonneg _ _ hr, mul_zero, mul_neg]
      · rw [mul_max_of_nonneg _ _ hr, mul_zero, mul_neg]) (fun d hd => by
      have n1 : 0 ≤ ∑ i, wrong (know i) (along φ y d i) := Finset.sum_nonneg fun i _ => wrong_nonneg _ _
      refine lt_of_le_of_ne (add_nonneg n1 (le_max_right _ _)) fun he => hd (hne d ?_ fun i => ?_)
      · have : max (-d.2.2) 0 = 0 := by linarith [le_max_right (-d.2.2) (0 : ℝ)]
        linarith [max_eq_right_iff.1 this]
      · refine (Finset.sum_eq_zero_iff_of_nonneg fun i _ => wrong_nonneg _ _).1 ?_ i (Finset.mem_univ i)
        linarith [le_max_right (-d.2.2) (0 : ℝ)])
  refine ⟨m, hm, fun θ hθ => (h θ).trans (le_of_eq ?_)⟩
  rw [max_eq_right (by linarith), add_zero]

end Surpyval.DegradationBreaks

#print axioms Surpyval.DegradationBreaks.breaks_concave
#print axioms Surpyval.DegradationBreaks.breaks_none_if_free
