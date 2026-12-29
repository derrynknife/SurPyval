import SurpyvalProofs.RecurrentFrailtyJointBest

/-!
# The joint frailty: there is a best answer

The rest of Theorem 24 of `recurrent_frailty.rst`: the slope in the variance next to `B'`, that the mean of the
frailty is monotone in the terminal age, and the condition on the partial sums of the counts that the package
asks for.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyBounded Surpyval.RecurrentFrailtyConcave
open Surpyval.RecurrentFrailtyGumbel Surpyval.RecurrentFrailtyMix Surpyval.RecurrentFrailtyJoint
open Surpyval.RecurrentFrailtyJointLimit Surpyval.RecurrentFrailtyJointBest

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyJointCounts

/-! ## The mean of the frailty, given the terminal age -/

/-- The weight of `z`, given the terminal log age `y`. -/
noncomputable def weight (k c β y z : ℝ) : ℝ := nor z * gum (k * (y - c) + β * z)

/-- `E[z | y]` of the page. -/
noncomputable def zmean (k c β y : ℝ) : ℝ := (∫ z, z * weight k c β y z) / ∫ z, weight k c β y z

lemma gum_le_one (x : ℝ) : gum x ≤ 1 := (gum_le x).trans (exp_le_one_iff.2 (by simp))

lemma weight_pos (k c β y z : ℝ) : 0 < weight k c β y z := mul_pos (nor_pos z) (gum_pos _)

lemma weight_continuous (k c β y : ℝ) : Continuous (weight k c β y) := by
  unfold weight; exact nor_continuous.mul (gum_continuous.comp (by fun_prop))

lemma z_integrable : Integrable fun z => |z| * nor z := by
  have h := (exp_abs_integrable (show (0 : ℝ) < 1 / 2 by norm_num)).const_mul 2
  refine h.mono' (by have := nor_continuous; fun_prop) (ae_of_all _ fun z => ?_)
  rw [Real.norm_of_nonneg (mul_nonneg (abs_nonneg z) (nor_pos z).le)]
  have h1 : |z| ≤ 2 * exp (1 / 2 * |z|) := by have := add_one_le_exp (1 / 2 * |z|); linarith
  calc _ ≤ 2 * exp (1 / 2 * |z|) * exp (-|z|) := mul_le_mul h1 (nor_le z) (nor_pos z).le (by positivity)
    _ = 2 * exp (-(1 / 2 * |z|)) := by rw [mul_assoc, ← exp_add]; ring_nf

lemma weight_integrable (k c β y : ℝ) : Integrable (weight k c β y) :=
  nor_integrable.mono' (weight_continuous k c β y).aestronglyMeasurable (ae_of_all _ fun z => by
    rw [Real.norm_of_nonneg (weight_pos k c β y z).le]
    exact mul_le_of_le_one_right (nor_pos z).le (gum_le_one _))

lemma zweight_integrable (k c β y : ℝ) : Integrable fun z => z * weight k c β y z :=
  z_integrable.mono' (continuous_id.mul (weight_continuous k c β y)).aestronglyMeasurable (ae_of_all _ fun z => by
    rw [norm_mul, Real.norm_eq_abs, Real.norm_of_nonneg (weight_pos k c β y z).le]
    exact mul_le_mul_of_nonneg_left (mul_le_of_le_one_right (nor_pos z).le (gum_le_one _)) (abs_nonneg z))

lemma weight_mass (k c β y : ℝ) : 0 < ∫ z, weight k c β y z := by
  refine (integral_pos_iff_support_of_nonneg (fun z => (weight_pos k c β y z).le) (weight_integrable k c β y)).2 ?_
  rw [show Function.support (weight k c β y) = univ from Set.eq_univ_of_forall fun z => (weight_pos k c β y z).ne']
  simp

/-- The mean of the frailty falls strictly with the terminal age where the coefficient is above 0. -/
lemma zmean_falls {k β : ℝ} (hk : 0 < k) (hβ : 0 < β) (c : ℝ) : StrictAnti (zmean k c β) := by
  intro y₁ y₂ hy
  set w₁ := weight k c β y₁ with hw₁
  set w₂ := weight k c β y₂ with hw₂
  set m := zmean k c β y₁ with hm
  have p1 := weight_mass k c β y₁
  have p2 := weight_mass k c β y₂
  have i1 := weight_integrable k c β y₁
  have i2 := weight_integrable k c β y₂
  have j1 := zweight_integrable k c β y₁
  have j2 := zweight_integrable k c β y₂
  -- the ratio of the two weights falls
  set δ := k * (y₂ - y₁) with hδ
  have hδ0 : 0 < δ := mul_pos hk (sub_pos.2 hy)
  set R : ℝ → ℝ := fun z => exp (δ - exp (k * (y₁ - c) + β * z) * (exp δ - 1)) with hR
  have e : ∀ z, w₂ z = w₁ z * R z := fun z => by
    simp only [hw₁, hw₂, weight, gum, hR]
    rw [mul_assoc, ← exp_add]
    congr 2
    have : k * (y₂ - c) + β * z = k * (y₁ - c) + β * z + δ := by rw [hδ]; ring
    rw [this, exp_add]; ring
  have hRa : ∀ z z', z < z' → R z' < R z := fun z z' h => by
    simp only [hR]
    refine exp_lt_exp.2 ?_
    have h1 : exp (k * (y₁ - c) + β * z) < exp (k * (y₁ - c) + β * z') := exp_lt_exp.2 (by
      have := mul_lt_mul_of_pos_left h hβ; linarith)
    have h2 : 0 < exp δ - 1 := by have := add_one_lt_exp hδ0.ne'; linarith
    have := mul_lt_mul_of_pos_right h1 h2
    linarith
  have zero : ∫ z, (z - m) * w₁ z = 0 := by
    simp only [sub_mul]
    rw [integral_sub j1 (i1.const_mul m), integral_const_mul, hm, zmean, div_mul_cancel₀ _ p1.ne', sub_self]
  have i3 : Integrable fun z => (z - m) * w₂ z := by
    simp only [sub_mul]; exact j2.sub (i2.const_mul m)
  have i4 : Integrable fun z => (z - m) * w₁ z := by
    simp only [sub_mul]; exact j1.sub (i1.const_mul m)
  have neg : ∫ z, (z - m) * w₂ z < 0 := by
    have h1 : 0 < ∫ z, (R m * ((z - m) * w₁ z) - (z - m) * w₂ z) := by
      have e2 : ∀ z, R m * ((z - m) * w₁ z) - (z - m) * w₂ z = (z - m) * (R m - R z) * w₁ z := fun z => by
        rw [e]; ring
      have nn : ∀ z, 0 ≤ (z - m) * (R m - R z) := fun z => by
        rcases lt_trichotomy z m with h | h | h
        · exact mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith [hRa _ _ h])
        · rw [h]; simp
        · exact mul_nonneg (by linarith) (by linarith [hRa _ _ h])
      refine (integral_pos_iff_support_of_nonneg (fun z => ?_) ((i4.const_mul _).sub i3)).2 ?_
      · show 0 ≤ R m * ((z - m) * w₁ z) - (z - m) * w₂ z
        rw [e2]; exact mul_nonneg (nn z) (weight_pos _ _ _ _ _).le
      · refine lt_of_lt_of_le (b := volume (Ioi m)) (by simp) (measure_mono fun z hz => ?_)
        have hz : m < z := hz
        show R m * ((z - m) * w₁ z) - (z - m) * w₂ z ≠ 0
        rw [e2]
        exact (mul_pos (mul_pos (sub_pos.2 hz) (sub_pos.2 (hRa _ _ hz))) (weight_pos _ _ _ _ _)).ne'
    rw [integral_sub (i4.const_mul _) i3, integral_const_mul, zero, mul_zero] at h1
    linarith
  show zmean k c β y₂ < m
  rw [zmean, div_lt_iff₀ p2]
  simp only [sub_mul] at neg
  rw [integral_sub j2 (i2.const_mul m), integral_const_mul] at neg
  linarith

lemma zmean_neg (k c β y : ℝ) : zmean k c (-β) y = -zmean k c β y := by
  have e : ∀ z, weight k c (-β) y z = weight k c β y (-z) := fun z => by
    unfold weight; rw [show nor (-z) = nor z by simp [nor], neg_mul_comm]
  unfold zmean
  simp only [e]
  have h1 := integral_neg_eq_self (μ := volume) (f := fun z => z * weight k c β y z)
  have h2 := integral_neg_eq_self (μ := volume) (f := weight k c β y)
  rw [h2, ← h1]
  have : ∀ z, -z * weight k c β y (-z) = -(z * weight k c β y (-z)) := fun z => by ring
  simp only [this, integral_neg, neg_div, neg_neg]

/-! ## Summation by parts -/

lemma parts {e d : ℝ → ℝ} (he : StrictAnti e) (T : Finset ℝ) : (∀ v ∈ T, 0 ≤ ∑ u ∈ T with u ≤ v, d u) →
    ∀ E, (∀ u ∈ T, E < e u) → 0 ≤ ∑ u ∈ T, d u * (e u - E) ∧
      ((∃ v ∈ T, 0 < ∑ u ∈ T with u ≤ v, d u) → 0 < ∑ u ∈ T, d u * (e u - E)) := by
  induction T using Finset.induction_on_max with
  | empty => intro _ E _; simp
  | insert m T hm ih =>
    intro h E hE
    have hmT : m ∉ T := fun hh => lt_irrefl m (hm m hh)
    have same : ∀ v ∈ T, ∑ u ∈ insert m T with u ≤ v, d u = ∑ u ∈ T with u ≤ v, d u := fun v hv => by
      rw [Finset.filter_insert, ite_eq_right (not_le.2 (hm v hv))]
    have all : ∑ u ∈ insert m T with u ≤ m, d u = d m + ∑ u ∈ T, d u := by
      rw [Finset.filter_true_of_mem fun u hu => ?_, Finset.sum_insert hmT]
      rcases Finset.mem_insert.1 hu with h | h
      · exact h.le
      · exact (hm u h).le
    obtain ⟨i1, i2⟩ := ih (fun v hv => by rw [← same v hv]; exact h v (Finset.mem_insert_of_mem hv)) (e m)
      fun u hu => he (hm u hu)
    have hme : 0 < e m - E := sub_pos.2 (hE m (Finset.mem_insert_self m T))
    have hS := h m (Finset.mem_insert_self m T)
    rw [all] at hS
    have split : ∑ u ∈ insert m T, d u * (e u - E) = ∑ u ∈ T, d u * (e u - e m) + (e m - E) * (d m + ∑ u ∈ T, d u) := by
      rw [Finset.sum_insert hmT, mul_add, Finset.mul_sum]
      have : ∀ u, d u * (e u - E) = d u * (e u - e m) + (e m - E) * d u := fun u => by ring
      simp only [this, Finset.sum_add_distrib]; ring
    rw [split]
    refine ⟨add_nonneg i1 (mul_nonneg hme.le hS), ?_⟩
    rintro ⟨v, hv, hpos⟩
    rcases Finset.mem_insert.1 hv with rfl | hv
    · rw [all] at hpos; exact add_pos_of_nonneg_of_pos i1 (mul_pos hme hpos)
    · rw [same v hv] at hpos; exact add_pos_of_pos_of_nonneg (i2 ⟨v, hv, hpos⟩) (mul_nonneg hme.le hS)

section units
variable {γ : Type*} [Fintype γ]

/-- The sum of `x g` over the units whose `y` is at most `v`. -/
noncomputable def upTo (y x : γ → ℝ) (v : ℝ) : ℝ := ∑ g with y g ≤ v, x g

/-- The partial sums, in the order of `y`, are never of both signs, and not all 0. -/
def OneSign (y x : γ → ℝ) : Prop := ((∀ v, 0 ≤ upTo y x v) ∨ ∀ v, upTo y x v ≤ 0) ∧ ∃ g, upTo y x (y g) ≠ 0

lemma parts_units {y x : γ → ℝ} {e : ℝ → ℝ} (he : StrictAnti e) (h0 : ∑ g, x g = 0) (h : ∀ v, 0 ≤ upTo y x v)
    (h1 : ∃ g, 0 < upTo y x (y g)) : 0 < ∑ g, x g * e (y g) := by
  classical
  set T := Finset.univ.image y with hT
  set d : ℝ → ℝ := fun u => ∑ g with y g = u, x g with hd
  have hin : ∀ g, y g ∈ T := fun g => Finset.mem_image_of_mem y (Finset.mem_univ g)
  have hpart : ∀ v, ∑ u ∈ T with u ≤ v, d u = upTo y x v := fun v => by
    simp only [hd, upTo]
    rw [← Finset.sum_fiberwise_of_maps_to (s := Finset.univ.filter fun g => y g ≤ v) (t := T.filter fun u => u ≤ v)
      (g := y) (fun g hg => by simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hg ⊢; exact ⟨hin g, hg⟩)]
    refine Finset.sum_congr rfl fun u hu => Finset.sum_congr ?_ fun _ _ => rfl
    have hu := (Finset.mem_filter.1 hu).2
    ext g; simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨fun h => ⟨h ▸ hu, h⟩, fun h => h.2⟩
  obtain ⟨g₁, hg₁⟩ := h1
  have hne : T.Nonempty := ⟨_, hin g₁⟩
  set E := e (T.max' hne + 1) with hE
  have h2 := (parts he T (fun v _ => by rw [hpart]; exact h v) E fun u hu => he (by
    have := T.le_max' u hu; linarith)).2 ⟨y g₁, hin g₁, by rw [hpart]; exact hg₁⟩
  have h3 : ∑ u ∈ T, d u * (e u - E) = ∑ g, x g * (e (y g) - E) := by
    rw [← Finset.sum_fiberwise_of_maps_to (s := Finset.univ) (t := T) (g := y) fun g _ => hin g]
    refine Finset.sum_congr rfl fun u _ => ?_
    simp only [hd]
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun g hg => ?_
    rw [(Finset.mem_filter.1 hg).2]
  rw [h3] at h2
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, h0, zero_mul, sub_zero] at h2
  exact h2

/-- With partial sums of one sign the sum against a strictly monotone function is not 0. -/
lemma oneSign_ne {y x : γ → ℝ} (h0 : ∑ g, x g = 0) (h : OneSign y x) {e : ℝ → ℝ} (he : StrictAnti e ∨ StrictMono e) :
    ∑ g, x g * e (y g) ≠ 0 := by
  have key : ∀ e : ℝ → ℝ, StrictAnti e → ∑ g, x g * e (y g) ≠ 0 := by
    intro e he
    obtain ⟨h1, g, hg⟩ := h
    rcases h1 with h1 | h1
    · exact (parts_units he h0 h1 ⟨g, lt_of_le_of_ne (h1 _) hg.symm⟩).ne'
    · have hn : ∀ v, upTo y (fun g => -x g) v = -upTo y x v := fun v => by simp [upTo]
      have := parts_units (x := fun g => -x g) he (by simp [h0]) (fun v => by rw [hn]; linarith [h1 v])
        ⟨g, by rw [hn]; have := lt_of_le_of_ne (h1 (y g)) hg; linarith⟩
      simp only [neg_mul, Finset.sum_neg_distrib] at this
      linarith
  rcases he with he | he
  · exact key e he
  · have := key (fun v => -e v) he.neg
    simpa using this

end units

/-! ## Next to the limit `B'` -/

variable {γ F : Type*} [Fintype γ] [Fintype F] [DecidableEq γ] (D : Joint γ F)

/-- `(a₀, b₀)` is the best fit of the recurrent events alone. -/
def BestAlone (a₀ b₀ : ℝ) : Prop := 0 < b₀ ∧ ∀ a b, 0 < b →
  D.bare.logLik (a, b, 0) (Measure.dirac 1) ≤ D.bare.logLik (a₀, b₀, 0) (Measure.dirac 1)

/-- `(k, c, β)` is the best fit of the terminal ages with a frailty of their own. -/
def BestOwn (k c β : ℝ) : Prop := 0 < k ∧ ∀ k' c' β', 0 < k' → ownEnds D k' c' β' ≤ ownEnds D k c β

/-- The expected counts `A_g` of a fit of the recurrent events alone. -/
noncomputable def alonely (a b : ℝ) (g : γ) : ℝ := exp (D.logA a b g)

/-- The slope of the likelihood in `σ` at a frailty of the terminal events alone. -/
lemma slope_at_zero (a b ρ c : ℝ) {q : ℝ} (hq : 0 < q) :
    HasDerivAt (fun σ => D.ext a b σ ρ q c)
      (∑ g, (D.num g - alonely D a b g) * zmean (1 / q) c (ρ / q) (D.y g)) 0 := by
  have e : ∀ g σ, mix (body D a b σ g) q ρ (D.y g - c) =
      ∫ z, D.own a b g (σ * z) * (weight (1 / q) c (ρ / q) (D.y g) z / q) := fun g σ => by
    rw [mix_left hq]
    congr 1; ext z
    unfold body weight
    rw [show (D.y g - c + ρ * z) / q = 1 / q * (D.y g - c) + ρ / q * z by ring]; ring
  have hd : ∀ g, HasDerivAt (fun σ => mix (body D a b σ g) q ρ (D.y g - c))
      (∫ z, D.own a b g 0 * ((D.num g - alonely D a b g) * z) * (weight (1 / q) c (ρ / q) (D.y g) z / q)) 0 := by
    intro g
    simp only [e]
    set w := weight (1 / q) c (ρ / q) (D.y g) with hw
    have own' : ∀ v, HasDerivAt (D.own a b g) (D.own a b g v * (D.num g - exp (D.logA a b g + v))) v := fun v => by
      have h1 : HasDerivAt (fun v => D.start a b g + D.num g * v - exp (D.logA a b g + v))
          (D.num g * 1 - exp (D.logA a b g + v) * 1) v :=
        (((hasDerivAt_id v).const_mul _).const_add _).sub (((hasDerivAt_id v).const_add _).exp)
      refine HasDerivAt.congr_deriv (f := D.own a b g) h1.exp ?_
      unfold Joint.own; ring
    -- a bound of the slope, for all `σ`
    set H := height D a b g with hH
    obtain ⟨C, hC, hCb⟩ : ∃ C, 0 ≤ C ∧ ∀ v, |D.own a b g v * (D.num g - exp (D.logA a b g + v))| ≤ C := by
      refine ⟨H * D.num g + exp (D.start a b g - D.num g * D.logA a b g) * (D.num g + 1).factorial,
        add_nonneg (mul_nonneg (exp_pos _).le (Nat.cast_nonneg _)) (by positivity), fun v => ?_⟩
      have h1 := own_le D a b g v
      have h2 := pow_mul_exp_le (D.num g + 1) (exp_pos (D.logA a b g + v)).le one_pos
      simp only [mul_one, one_pow, div_one] at h2
      have h3 : D.own a b g v * exp (D.logA a b g + v) = exp (D.start a b g - D.num g * D.logA a b g) *
          (exp (D.logA a b g + v) ^ (D.num g + 1) * exp (-exp (D.logA a b g + v))) := by
        rw [← exp_natCast_mul, Joint.own, ← exp_add, ← exp_add, ← exp_add]; push_cast; ring_nf
      have h4 := own_pos D a b g v
      rw [mul_sub]
      refine (abs_sub _ _).trans ?_
      rw [abs_of_nonneg (mul_nonneg h4.le (Nat.cast_nonneg _)), abs_of_pos (mul_pos h4 (exp_pos _)), h3]
      gcongr
      exact h1
    have wc : Continuous w := weight_continuous _ _ _ _
    have h := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (x₀ := (0 : ℝ)) (s := univ)
      (F := fun σ z => D.own a b g (σ * z) * (w z / q))
      (F' := fun σ z => D.own a b g (σ * z) * (D.num g - exp (D.logA a b g + σ * z)) * z * (w z / q))
      (bound := fun z => C / q * (|z| * nor z)) Filter.univ_mem ?_ ?_ ?_ ?_ (z_integrable.const_mul _) ?_
    · convert h.2 using 1
      congr 1; ext z
      simp only [zero_mul, add_zero, alonely]; ring
    · exact Filter.Eventually.of_forall fun σ =>
        (((own_continuous D a b g).comp (by fun_prop)).mul (wc.div_const _)).aestronglyMeasurable
    · simp only [zero_mul]
      exact ((weight_integrable _ _ _ _).div_const _).const_mul _
    · have := own_continuous D a b g
      exact (by fun_prop : Continuous fun z => D.own a b g (0 * z) * (D.num g - exp (D.logA a b g + 0 * z)) * z *
        (w z / q)).aestronglyMeasurable
    · refine ae_of_all _ fun z σ _ => ?_
      rw [norm_mul, norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, Real.norm_of_nonneg (div_pos (weight_pos _ _ _ _ _) hq).le]
      have h1 : w z ≤ nor z := mul_le_of_le_one_right (nor_pos z).le (gum_le_one _)
      calc _ ≤ C * |z| * (nor z / q) := mul_le_mul (mul_le_mul_of_nonneg_right (hCb _) (abs_nonneg z))
              (div_le_div_of_nonneg_right h1 hq.le) (div_pos (weight_pos _ _ _ _ _) hq).le (mul_nonneg hC (abs_nonneg z))
        _ = _ := by ring
    · refine ae_of_all _ fun z σ _ => ?_
      have h1 : HasDerivAt (fun σ : ℝ => σ * z) (1 * z) σ := (hasDerivAt_id σ).mul_const z
      have h2 := (HasDerivAt.comp σ (h₂ := D.own a b g) (own' (σ * z)) h1).mul_const (w z / q)
      refine HasDerivAt.congr_deriv (f := fun σ => D.own a b g (σ * z) * (w z / q)) h2 ?_
      ring
  have h := HasDerivAt.fun_sum fun g (_ : g ∈ Finset.univ) =>
    (hd g).log (unit_pos D a b 0 c hq.le (Or.inl hq.ne') g).ne'
  refine HasDerivAt.congr_deriv (f := fun σ => D.ext a b σ ρ q c) h ?_
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [e]
  simp only [zero_mul]
  have o := own_pos D a b g 0
  have m := weight_mass (1 / q) c (ρ / q) (D.y g)
  have e1 : ∫ z, D.own a b g 0 * ((D.num g - alonely D a b g) * z) * (weight (1 / q) c (ρ / q) (D.y g) z / q) =
      D.own a b g 0 * (D.num g - alonely D a b g) / q * ∫ z, z * weight (1 / q) c (ρ / q) (D.y g) z := by
    rw [← integral_const_mul]; congr 1; ext z; ring
  rw [e1, integral_const_mul, integral_div, zmean]
  field_simp

/-! ## Theorem 24 -/

/-- **Theorem 24** of recurrent_frailty.rst (enough). Let the data be as in Theorem 23, and let `μ_g` be the
expected counts of the best fit of the recurrent events with the covariate `y g`, whose coefficient `τ` is not 0.
If `∑ (n_g - μ_g) ^ 2 > ∑ μ_g`, there is a best answer, but for the case that `Λ` is reached at a `β ≠ 0`
(`ρ ≠ 0` of the page) with `∑ (n_g - A_g) E[z | y_g] = 0`, `A_g` being the expected counts of the best fit without
the covariate: `hB'` leaves that case out. -/
theorem recurrent_joint_best (he : ∃ f, D.v f < D.y (D.at f)) (hn : ∀ x, ¬ D.withEnd.Direction x)
    (hy : ∃ g g', D.y g ≠ D.y g') {a₁ b₁ τ : ℝ} (h : BestWithEnd D a₁ b₁ τ) (hτ : τ ≠ 0)
    (hs : ∑ g, expected D a₁ b₁ τ g < ∑ g, (D.num g - expected D a₁ b₁ τ g) ^ 2)
    (hB' : ∀ a₀ b₀ k c β, BestAlone D a₀ b₀ → BestOwn D k c β → β ≠ 0 →
      ∑ g, (D.num g - alonely D a₀ b₀ g) * zmean k c β (D.y g) ≠ 0) :
    ∃ a b θ α k c, JointBest D a b θ α k c := by
  have : Nonempty γ := ⟨hy.choose⟩
  obtain ⟨p, hp, hmax⟩ := value_highest D he hn hy
  obtain ⟨a', b', θ', α', k', c', j1, -, j3, j4⟩ := recurrent_joint_above D hy h hτ hs
  obtain ⟨p₁, hp₁, j5⟩ := lik_eq_value D a' b' θ' α' c' j1 j3
  have hS : limitB D a₁ b₁ τ < value D p := (j5 ▸ j4).trans_le (hmax p₁ hp₁)
  obtain ⟨a, b, σ, ρ, q, c⟩ := p
  obtain ⟨hb, hq, hqρ⟩ := hp
  have hb : 0 < b := hb
  have hq : 0 ≤ q := hq
  have hqρ : q ≠ 0 ∨ ρ ≠ 0 := hqρ
  rcases hq.eq_or_lt with h0 | h0
  · -- at `q = 0` it would be at most `B`
    subst h0
    have hρ : ρ ≠ 0 := hqρ.resolve_left (fun h => h rfl)
    have h2 : value D (a, b, σ, ρ, 0, c) = _ := ext_at_end D a σ c hb hρ
    rw [h2] at hS
    exact absurd (limitB_highest D hy h hb (abs_pos.2 hρ)) (not_le.2 hS)
  by_cases hσ : σ ≠ 0 ∨ ρ = 0
  · obtain ⟨θ, α, h2, h3⟩ := ext_eq_lik D a b σ ρ c h0 hσ
    refine ⟨a, b, θ, α, 1 / q, c, hb, h2, by positivity, fun a' b' θ' α' k' c' k1 _ k3 => ?_⟩
    obtain ⟨p', hp', e⟩ := lik_eq_value D a' b' θ' α' c' k1 k3
    rw [e, ← h3]; exact hmax p' hp'
  · -- a frailty of the terminal events alone: the slope is not 0 there
    push Not at hσ
    obtain ⟨rfl, hρ⟩ := hσ
    have hval : value D (a, b, 0, ρ, q, c) = _ := ext_at_zero D a ρ c hb h0
    have r1 : BestAlone D a b := ⟨hb, fun a' b' hb' => by
      have := hmax (a', b', 0, ρ, q, c) ⟨hb', hq, hqρ⟩
      rw [hval, show value D (a', b', 0, ρ, q, c) = _ from ext_at_zero D a' ρ c hb' h0] at this
      linarith⟩
    have r2 : BestOwn D (1 / q) c (ρ / q) := ⟨by positivity, fun k' c' β' hk' => by
      have h4 : (0 : ℝ) < 1 / k' := by positivity
      have := hmax (a, b, 0, β' / k', 1 / k', c') ⟨hb, h4.le, Or.inl h4.ne'⟩
      rw [hval, show value D (a, b, 0, β' / k', 1 / k', c') = _ from ext_at_zero D a (β' / k') c' hb h4,
        one_div_one_div, show β' / k' / (1 / k') = β' by field_simp] at this
      linarith⟩
    have hm : IsLocalMax (fun σ => D.ext a b σ ρ q c) 0 := Filter.Eventually.of_forall fun σ =>
      hmax (a, b, σ, ρ, q, c) ⟨hb, hq, hqρ⟩
    exact absurd (hm.hasDerivAt_eq_zero (slope_at_zero D a b ρ c h0)) (hB' a b _ c _ r1 r2 (div_ne_zero hρ h0.ne'))

/-- After **Theorem 24**: `E[z | y]` is strictly monotone in `y`, so where the partial sums of `n_g - A_g`, in the
order of the `y g`, are never of both signs and not all 0, the slope there is not 0. (They end at 0.) -/
theorem recurrent_joint_slope {a₀ b₀ k c β : ℝ} (h : BestAlone D a₀ b₀) (hk : 0 < k) (hβ : β ≠ 0)
    (hx : OneSign D.y fun g => D.num g - alonely D a₀ b₀ g) :
    ∑ g, (D.num g - alonely D a₀ b₀ g) = 0 ∧ ∑ g, (D.num g - alonely D a₀ b₀ g) * zmean k c β (D.y g) ≠ 0 := by
  have h0 : ∑ g, (D.num g - alonely D a₀ b₀ g) = 0 := by
    have := score (s := fun g => D.start a₀ b₀ g) (n := fun g => (D.num g : ℝ)) (μ := alonely D a₀ b₀)
      (w := fun _ => 1) fun t => by
        have h1 := h.2 (a₀ + t) b₀ h.1
        rw [Joint.bare, alone_value D _ _ h.1, alone_value D _ _ h.1] at h1
        simp only [dotProduct_zero, mul_zero, add_zero] at h1
        refine le_trans (le_of_eq (Finset.sum_congr rfl fun g _ => ?_)) h1
        have e : alonely D a₀ b₀ g * exp (t * 1) = exp (D.logA (a₀ + t) b₀ g) := by
          unfold alonely Joint.logA; rw [← exp_add]; ring_nf
        rw [e, start_shift]; ring
    simpa using this
  refine ⟨h0, oneSign_ne h0 hx ?_⟩
  rcases lt_or_gt_of_ne hβ with h1 | h1
  · right
    intro y₁ y₂ hy
    have := zmean_falls hk (neg_pos.2 h1) c hy
    rw [zmean_neg, zmean_neg] at this
    linarith
  · exact Or.inl (zmean_falls hk h1 c)

/-- **What the package asks for.** With the data of Theorem 23, let `(a₁, b₁, τ)` be the best fit of the recurrent
events with the covariate `y g` and `(a₀, b₀)` that without it. If the counts differ from the first more than
Poisson counts, and the partial sums of their differences from the second are never of both signs and not all 0,
there is a best answer. (That `τ` is not 0 follows.) -/
theorem recurrent_joint_counts (he : ∃ f, D.v f < D.y (D.at f)) (hn : ∀ x, ¬ D.withEnd.Direction x)
    (hy : ∃ g g', D.y g ≠ D.y g') {a₁ b₁ τ a₀ b₀ : ℝ} (h : BestWithEnd D a₁ b₁ τ) (h₀ : BestAlone D a₀ b₀)
    (hs : ∑ g, expected D a₁ b₁ τ g < ∑ g, (D.num g - expected D a₁ b₁ τ g) ^ 2)
    (hx : OneSign D.y fun g => D.num g - alonely D a₀ b₀ g) : ∃ a b θ α k c, JointBest D a b θ α k c := by
  have : Nonempty γ := ⟨hy.choose⟩
  -- the best fit without the covariate is one
  have uniq : ∀ a b, BestAlone D a b → (a, b) = (a₀, b₀) := fun a b hab => by
    by_contra hne
    have hsp : D.bare.Spans := fun x hx => by
      obtain ⟨g⟩ := ‹Nonempty γ›
      have h1 : ∀ v, v ≤ D.y g → x.1 + x.2.1 * v = 0 := fun v hv => by
        have := hx g v (by rw [stretch_none D.bare (i := g) rfl]; exact hv)
        simpa [Watch.lin, Joint.bare, Joint.alone, shared, dotProduct, mul_comm] using this
      have k1 := h1 (D.y g) le_rfl
      have k2 := h1 (D.y g - 1) (by linarith)
      have k3 : x.2.1 = 0 := by linarith
      exact Prod.ext (by rw [k3] at k1; simpa using k1) (Prod.ext k3 (Subsingleton.elim _ _))
    have hc := recurrent_strictly_concave D.bare recurrent_gamma_bent hsp le_rfl
    rw [gammaLaw_zero] at hc
    have hne' : ((a, b, 0) : ℝ × ℝ × (Empty → ℝ)) ≠ (a₀, b₀, 0) := fun h => hne (by
      have h1 := congrArg (fun p => p.1) h
      have h2 := congrArg (fun p => p.2.1) h
      exact Prod.ext h1 h2)
    have h1 := hc.2 (alone_range D (a, b, 0) hab.1) (alone_range D (a₀, b₀, 0) h₀.1) hne'
      (show (0 : ℝ) < 1 / 2 by norm_num) (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num)
    have h2 := h₀.2 (1 / 2 * a + 1 / 2 * a₀) (1 / 2 * b + 1 / 2 * b₀) (by have := hab.1; have := h₀.1; positivity)
    have h3 := hab.2 a₀ b₀ h₀.1
    have e : (1 / 2 : ℝ) • ((a, b, 0) : ℝ × ℝ × (Empty → ℝ)) + (1 / 2 : ℝ) • (a₀, b₀, 0) =
        (1 / 2 * a + 1 / 2 * a₀, 1 / 2 * b + 1 / 2 * b₀, 0) := by
      simp
    rw [e] at h1
    simp only [smul_eq_mul] at h1
    linarith
  have hτ : τ ≠ 0 := by
    rintro rfl
    have e : ∀ a b, 0 < b → D.withEnd.logLik (a, b, fun _ => (0 : ℝ)) (Measure.dirac 1) =
        D.bare.logLik (a, b, 0) (Measure.dirac 1) := fun a b hb => by
      rw [withEnd_value D _ _ hb, Joint.bare, alone_value D _ _ hb]; simp [expected]
    have h1 : BestAlone D a₁ b₁ := ⟨h.1, fun a b hb => by rw [← e a b hb, ← e a₁ b₁ h.1]; exact h.2 a b 0 hb⟩
    have h2 := uniq a₁ b₁ h1
    have h3 : a₁ = a₀ := congrArg (fun p => p.1) h2
    have h4 : b₁ = b₀ := congrArg (fun p => p.2) h2
    subst h3 h4
    obtain ⟨s1, s2⟩ := scores D h
    have e2 : ∀ g, expected D a₁ b₁ 0 g = alonely D a₁ b₁ g := fun g => by simp [expected, alonely]
    simp only [e2] at s1 s2
    refine oneSign_ne s1 hx (Or.inr strictMono_id) ?_
    rw [← s2]; exact Finset.sum_congr rfl fun g _ => mul_comm _ _
  refine recurrent_joint_best D he hn hy h hτ hs fun a b k c β hab hown hβ => ?_
  have h1 := uniq a b hab
  have h3 : a = a₀ := congrArg (fun p => p.1) h1
  have h4 : b = b₀ := congrArg (fun p => p.2) h1
  subst h3 h4
  exact (recurrent_joint_slope D hab hown.1 hβ hx).2

end Surpyval.RecurrentFrailtyJointCounts

#print axioms Surpyval.RecurrentFrailtyJointCounts.recurrent_joint_best
#print axioms Surpyval.RecurrentFrailtyJointCounts.recurrent_joint_slope
#print axioms Surpyval.RecurrentFrailtyJointCounts.recurrent_joint_counts
