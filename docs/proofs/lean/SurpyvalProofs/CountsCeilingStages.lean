import SurpyvalProofs.CountsChord
import SurpyvalProofs.CountsTwoPeaks

/-!
# The ceiling over two stages

**Theorem 15c** of `docs/proofs/counts.rst`: `two_stages_ceiling`. The rates are `u (1 + c)` and `u (1 - c)`, and at a given `c` one `u` is best (Theorem 11). In `c` a unit still running does not bend down, and one that failed bends down by no more than
`log (1 - c ^ 2)` does (`row_bends`). So Theorem 15 gives a ceiling on each range of `c`. Next to `c = 1` the law is an Exponential with a short stage before it, and no row is much likelier than under that Exponential (`two_stages_next_to_one`).

That the log of a sum or an integral of functions with convex logs is convex is had in this way: `f > 0` has a convex log exactly if every `e ^ (α x) f x` is convex (`Bends`), which sums and integrals keep.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CountsCeilingStages

open CountsChord CountsStages CountsStagesExist CountsTwoStages CountsTwoStagesPeak CountsTwoStagesBest CountsTwoPeaks

/-! ## Convex logs -/

/-- `e ^ (α x) f x` is convex for every `α`. -/
def Bends (f : ℝ → ℝ) : Prop := ∀ α : ℝ, ConvexOn ℝ univ fun x => exp (α * x) * f x

lemma Bends.log_convex {f : ℝ → ℝ} (h : Bends f) (pos : ∀ x, 0 < f x) : ConvexOn ℝ univ fun x => log (f x) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  simp only [smul_eq_mul]
  rcases eq_or_ne x y with rfl | hne
  · rw [← add_mul, ← add_mul, hab, one_mul, one_mul]
  -- the `α` that makes the two ends as high as each other
  have d : y - x ≠ 0 := sub_ne_zero.2 hne.symm
  set α := (log (f x) - log (f y)) / (y - x) with hα
  have e : α * x + log (f x) = α * y + log (f y) := by rw [hα]; field_simp; ring
  have k := (h α).2 (mem_univ x) (mem_univ y) ha hb hab
  simp only [smul_eq_mul] at k
  have v : ∀ z, exp (α * z) * f z = exp (α * z + log (f z)) := fun z => by rw [exp_add, exp_log (pos z)]
  rw [v, v, v, ← e, ← add_mul, hab, one_mul, exp_le_exp] at k
  have : α * (a * x + b * y) = a * (α * x) + b * (α * y) := by ring
  have e' : a * (α * x + log (f x)) + b * (α * y + log (f y)) = α * x + log (f x) := by rw [← e, ← add_mul, hab, one_mul]
  linarith

lemma Bends.add {f g : ℝ → ℝ} (hf : Bends f) (hg : Bends g) : Bends fun x => f x + g x := fun α => by
  refine ((hf α).add (hg α)).congr fun x _ => ?_
  simp only [Pi.add_apply]; ring

lemma Bends.mul_left {f : ℝ → ℝ} (hf : Bends f) {a : ℝ} (ha : 0 ≤ a) : Bends fun x => a * f x := fun α => by
  refine ((hf α).smul ha).congr fun x _ => ?_
  simp only [smul_eq_mul]; ring

lemma bends_exp (t : ℝ) : Bends fun x => exp (t * x) := fun α => by
  have h : ConvexOn ℝ univ fun x : ℝ => exp ((α + t) * x) := by
    have := convexOn_exp.comp_linearMap ((α + t) • (LinearMap.id : ℝ →ₗ[ℝ] ℝ))
    simpa [Function.comp_def] using this
  refine h.congr fun x _ => ?_
  simp only; rw [← exp_add]; ring_nf

lemma bends_cosh (t : ℝ) : Bends fun x => cosh (x * t) := by
  have h := ((bends_exp t).add (bends_exp (-t))).mul_left (a := 1 / 2) (by norm_num)
  refine fun α => (h α).congr fun x _ => ?_
  simp only [cosh_eq]; ring_nf

lemma bends_integral {g : ℝ → ℝ → ℝ} {a b : ℝ} (hab : a ≤ b) (h : ∀ t ∈ Icc a b, Bends fun x => g x t) (hc : ∀ x, Continuous (g x)) : Bends fun x => ∫ t in a..b, g x t := fun α => by
  refine ⟨convex_univ, fun x _ y _ p q hp hq hpq => ?_⟩
  simp only [smul_eq_mul]
  have i : ∀ (m z : ℝ), IntervalIntegrable (fun t => m * g z t) volume a b := fun m z => ((hc z).const_mul m).intervalIntegrable _ _
  have e : p * (exp (α * x) * ∫ t in a..b, g x t) + q * (exp (α * y) * ∫ t in a..b, g y t) = ∫ t in a..b, (p * exp (α * x) * g x t + q * exp (α * y) * g y t) := by
    rw [intervalIntegral.integral_add (i _ _) (i _ _), intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul]; ring
  rw [e, ← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_mono_on hab (i _ _) ((i _ _).add (i _ _)) fun t ht => ?_
  have := (h t ht α).2 (mem_univ x) (mem_univ y) hp hq hpq
  simp only [smul_eq_mul] at this
  linarith

/-! ## One row, in `c` -/

lemma swell_continuous (c : ℝ) : Continuous (swell c) := continuous_iff_continuousAt.2 fun z => (swell_deriv c z).continuousAt

lemma swell_zero (c : ℝ) : swell c 0 = 0 := by unfold swell; split_ifs <;> simp

lemma bends_swell {z : ℝ} (hz : 0 ≤ z) : Bends fun c => swell c z := by
  have h := bends_integral hz (g := fun c t => cosh (c * t)) (fun t _ => bends_cosh t) fun c => by fun_prop
  have e : ∀ c, ∫ t in (0:ℝ)..z, cosh (c * t) = swell c z := fun c => by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => swell_deriv c t) ((by fun_prop : Continuous fun t => cosh (c * t)).intervalIntegrable _ _), swell_zero, sub_zero]
  simpa only [e] using h

lemma bends_outlive {z : ℝ} (hz : 0 ≤ z) : Bends fun c => outlive c z := ((bends_cosh z).add (bends_swell hz)).mul_left (exp_pos _).le

/-- The chance to fail between two ages: `1 - c ^ 2` times an integral of functions with convex logs. -/
noncomputable def within (u l r c : ℝ) : ℝ := ∫ x in l..r, u * exp (-(u * x)) * swell c (u * x)

lemma bends_within {u l r : ℝ} (hu : 0 < u) (hl : 0 ≤ l) (hr : l ≤ r) : Bends (within u l r) := by
  refine bends_integral hr (fun t ht => (bends_swell (mul_nonneg hu.le (hl.trans ht.1))).mul_left (by positivity)) fun c => ?_
  have := swell_continuous c
  fun_prop

lemma within_eq (u l r c : ℝ) : (1 - c ^ 2) * within u l r c = outlive c (u * l) - outlive c (u * r) := by
  have := swell_continuous c
  rw [within, ← intervalIntegral.integral_const_mul]
  have h := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := l) (b := r) (f := fun x => -outlive c (u * x)) (f' := fun x => (1 - c ^ 2) * (u * exp (-(u * x)) * swell c (u * x)))
    (fun x _ => (((outlive_deriv c (u * x)).comp x ((hasDerivAt_id x).const_mul u)).neg).congr_deriv (by ring)) ((by fun_prop : Continuous _).intervalIntegrable _ _)
  rw [h]; ring

lemma within_pos {u l r : ℝ} (hu : 0 < u) (hl : 0 ≤ l) (hr : l < r) (c : ℝ) : 0 < within u l r c := by
  have := swell_continuous c
  refine intervalIntegral.intervalIntegral_pos_of_pos_on ((by fun_prop : Continuous fun x => u * exp (-(u * x)) * swell c (u * x)).intervalIntegrable _ _) (fun x hx => ?_) hr
  have := swell_pos c (mul_pos hu (hl.trans_lt hx.1))
  positivity

lemma outlive_zero (c : ℝ) : outlive c 0 = 1 := by simp [outlive, swell_zero]

/-- 1 for a unit that failed, and 0 for one still running. -/
def out : LifeRow → ℝ
  | .seen _ _ => 1
  | .between _ _ _ => 1
  | .after _ _ => 0

/-- The page's `2 (1 + c ^ 2) / (1 - c ^ 2) ^ 2`. -/
noncomputable def dip (c : ℝ) : ℝ := 2 * (1 + c ^ 2) / (1 - c ^ 2) ^ 2

/-- `log (1 - c ^ 2)` bends down by no more than `dip` at the outer end. -/
lemma dip_convex {x₀ x₁ : ℝ} (h0 : 0 ≤ x₀) (h1 : x₁ < 1) : ConvexOn ℝ (Icc x₀ x₁) fun c => log (1 - c ^ 2) + dip x₁ / 2 * c ^ 2 := by
  have pos : ∀ c ∈ Icc x₀ x₁, 0 < 1 - c ^ 2 := fun c hc => by nlinarith [hc.1, hc.2]
  have d1 : ∀ c ∈ Icc x₀ x₁, HasDerivAt (fun c => log (1 - c ^ 2) + dip x₁ / 2 * c ^ 2) (-(2 * c) / (1 - c ^ 2) + dip x₁ * c) c := fun c hc => by
    have a := ((hasDerivAt_pow 2 c).const_sub 1).log (pos c hc).ne'
    exact (a.add ((hasDerivAt_pow 2 c).const_mul (dip x₁ / 2))).congr_deriv (by push_cast; ring)
  have d2 : ∀ c ∈ Icc x₀ x₁, HasDerivAt (fun c => -(2 * c) / (1 - c ^ 2) + dip x₁ * c) (-dip c + dip x₁) c := fun c hc => by
    have a := (((hasDerivAt_id c).const_mul 2).neg).div ((hasDerivAt_pow 2 c).const_sub 1) (pos c hc).ne'
    refine (a.add ((hasDerivAt_id c).const_mul (dip x₁))).congr_deriv ?_
    have := (pos c hc).ne'
    simp only [dip, id, Pi.neg_apply]; field_simp; push_cast; ring
  refine convexOn_of_hasDerivWithinAt2_nonneg (f' := fun c => -(2 * c) / (1 - c ^ 2) + dip x₁ * c) (f'' := fun c => -dip c + dip x₁) (convex_Icc _ _)
    (fun c hc => (d1 c hc).continuousAt.continuousWithinAt) (fun c hc => (d1 c (interior_subset hc)).hasDerivWithinAt) (fun c hc => (d2 c (interior_subset hc)).hasDerivWithinAt) fun c hc => ?_
  have hc' := interior_subset hc
  have p := pos c hc'
  have p1 := pos x₁ ⟨hc'.1.trans hc'.2, le_rfl⟩
  have s : c ^ 2 ≤ x₁ ^ 2 := pow_le_pow_left₀ (h0.trans hc'.1) hc'.2 2
  have : dip c ≤ dip x₁ := div_le_div₀ (by positivity) (by linarith) (by positivity) (pow_le_pow_left₀ p1.le (by linarith) 2)
  linarith

variable {rows : List LifeRow}

/-- What a row adds, by `log u`. -/
noncomputable def rowLog (r : LifeRow) (c t : ℝ) : ℝ := r.weight * log (r.chance (failBy fun i => (pair (exp t) c i)⁻¹) (density fun i => (pair (exp t) c i)⁻¹))

set_option maxHeartbeats 800000 in
/-- One row bends down by no more than `log (1 - c ^ 2)` if its unit failed, and not at all if it is still running. -/
lemma row_bends {r : LifeRow} (hr : r.Legal) {x₀ x₁ : ℝ} (h0 : 0 ≤ x₀) (h1 : x₁ < 1) (t : ℝ) : ConvexOn ℝ (Icc x₀ x₁) fun c => rowLog r c t + r.weight * (out r) * dip x₁ / 2 * c ^ 2 := by
  have u0 := exp_pos t
  have rg : ∀ c ∈ Icc x₀ x₁, -1 < c ∧ c < 1 ∧ 0 < 1 - c ^ 2 := fun c hc => ⟨by linarith [hc.1], hc.2.trans_lt h1, by nlinarith [hc.1, hc.2]⟩
  have sub : Icc x₀ x₁ ⊆ univ := subset_univ _
  -- a unit that failed: the chance is `1 - c ^ 2` times one with a convex log
  have failed : ∀ (n : ℝ) (_ : 0 < n) (q : ℝ → ℝ) (B : ℝ → ℝ), Bends B → (∀ c, 0 < B c) → (∀ c ∈ Icc x₀ x₁, q c = (1 - c ^ 2) * B c) → ConvexOn ℝ (Icc x₀ x₁) fun c => n * log (q c) + n * 1 * dip x₁ / 2 * c ^ 2 :=
    fun n hn q B hB pB e => by
      have k := ((dip_convex h0 h1).add ((hB.log_convex pB).subset sub (convex_Icc _ _))).smul hn.le
      refine k.congr fun c hc => ?_
      simp only [Pi.add_apply, smul_eq_mul]
      rw [e c hc, log_mul (rg c hc).2.2.ne' (pB c).ne']; ring
  cases r with
  | seen x n =>
    refine failed n hr.2 (fun c => LifeRow.chance (failBy fun i => (pair (exp t) c i)⁻¹) (density fun i => (pair (exp t) c i)⁻¹) (.seen x n)) (fun c => exp t * exp (-(exp t * x)) * swell c (exp t * x)) ((bends_swell (mul_pos u0 hr.1).le).mul_left (by positivity)) (fun c => ?_) fun c hc => ?_
    · have := swell_pos c (mul_pos u0 hr.1); positivity
    · simp only [LifeRow.chance]; rw [two_density u0 (rg c hc).1 (rg c hc).2.1 hr.1]; ring
  | between l r n =>
    refine failed n hr.2.2 (fun c => LifeRow.chance (failBy fun i => (pair (exp t) c i)⁻¹) (density fun i => (pair (exp t) c i)⁻¹) (.between l r n)) (within (exp t) l r) (bends_within u0 hr.1 hr.2.1.le) (within_pos u0 hr.1 hr.2.1) fun c hc => ?_
    obtain ⟨a, b, -⟩ := rg c hc
    simp only [LifeRow.chance]
    rw [within_eq, two_failBy u0 a b (hr.1.trans_lt hr.2.1)]
    rcases hr.1.eq_or_lt with e | hl
    · rw [← e, mul_zero, outlive_zero, failBy, ite_eq_right (lt_irrefl 0)]; ring
    · rw [two_failBy u0 a b hl]; ring
  | after l n =>
    have pB : ∀ c, 0 < outlive c (exp t * l) := fun c => by
      have := swell_pos c (mul_pos u0 hr.1)
      have := cosh_pos (c * (exp t * l))
      unfold outlive; positivity
    have k := (((bends_outlive (mul_pos u0 hr.1).le).log_convex pB).subset sub (convex_Icc _ _)).smul hr.2.le
    refine k.congr fun c hc => ?_
    obtain ⟨a, b, -⟩ := rg c hc
    simp only [rowLog, LifeRow.chance, LifeRow.weight, out, smul_eq_mul]
    rw [two_failBy u0 a b hr.1, sub_sub_cancel]; ring

/-- The weight that failed, `F`. -/
noncomputable def outWeight (rows : List LifeRow) : ℝ := (rows.map fun r => r.weight * (out r)).sum

/-- The page's `K` for a range that ends at `x₁`. -/
noncomputable def bendAt (rows : List LifeRow) (x₁ : ℝ) : ℝ := outWeight rows * dip x₁

lemma all_bend (hr : ∀ r ∈ rows, r.Legal) {x₀ x₁ : ℝ} (h0 : 0 ≤ x₀) (h1 : x₁ < 1) (t : ℝ) : ConvexOn ℝ (Icc x₀ x₁) fun c => log (stageLik rows (pair (exp t) c)) + bendAt rows x₁ / 2 * c ^ 2 := by
  have k : ConvexOn ℝ (Icc x₀ x₁) fun c => logTwo rows c t + bendAt rows x₁ / 2 * c ^ 2 := by
    induction rows with
    | nil => simpa [logTwo, bendAt, outWeight] using convexOn_const (0:ℝ) (convex_Icc x₀ x₁)
    | cons r s ih =>
      refine ((row_bends (hr r (by simp)) h0 h1 t).add (ih fun q hq => hr q (by simp [hq]))).congr fun c _ => ?_
      simp only [Pi.add_apply, logTwo, bendAt, outWeight, rowLog, List.map_cons, List.sum_cons]; ring
  refine k.congr fun c hc => ?_
  rw [(two_lik (by linarith [hc.1]) (hc.2.trans_lt h1) hr t).2]

lemma out_nonneg (r : LifeRow) : 0 ≤ (out r) := by cases r <;> simp [out]

lemma bendAt_nonneg (hr : ∀ r ∈ rows, r.Legal) (x : ℝ) : 0 ≤ bendAt rows x := by
  refine mul_nonneg (List.sum_nonneg fun a ha => ?_) (by unfold dip; positivity)
  obtain ⟨r, m, rfl⟩ := List.mem_map.1 ha
  exact mul_nonneg (Legal.weight_pos (hr r m)).le (out_nonneg r)

/-! ## A range of `c` -/

/-- **Theorem 15c** of counts.rst, one range. Let `A` and `B` be no less than the log-likelihood at `c = x₀` and at `c = x₁`, whatever `u` is. Then at every `c` between it is at most the ceiling of Theorem 15 with these and the page's `K`, or a larger one. -/
theorem two_stages_range (hr : ∀ r ∈ rows, r.Legal) (hf : ∃ r ∈ rows, r.Failed) (hn : ∃ r ∈ rows, NotAtOnce r) {x₀ x₁ A B K : ℝ} (hK : bendAt rows x₁ ≤ K) (h0 : 0 ≤ x₀) (h1 : x₁ < 1) (hA : ∀ u, 0 < u → log (stageLik rows (pair u x₀)) ≤ A)
    (hB : ∀ u, 0 < u → log (stageLik rows (pair u x₁)) ≤ B) {c : ℝ} (hc : c ∈ Icc x₀ x₁) {u : ℝ} (hu : 0 < u) : log (stageLik rows (pair u c)) ≤ ceiling K x₀ x₁ A B := by
  have h01 := hc.1.trans hc.2
  -- the best `u` at each `c`
  have best : ∀ c ∈ Icc x₀ x₁, ∃ t, ∀ s, log (stageLik rows (pair (exp s) c)) ≤ log (stageLik rows (pair (exp t) c)) := fun c hc => by
    have c0 : -1 < c := by linarith [hc.1]
    have c1 := hc.2.trans_lt h1
    obtain ⟨u, u0, hu, -⟩ := two_stages_one_best c0 c1 hr hf hn
    refine ⟨log u, fun s => log_le_log (two_lik c0 c1 hr s).1 ?_⟩
    rw [exp_log u0]
    rcases eq_or_ne (exp s) u with e | e
    · rw [e]
    · exact (hu _ (exp_pos s) e).le
  choose! T hT using best
  have hm : IsMaxOver (fun c t => log (stageLik rows (pair (exp t) c))) (fun c => log (stageLik rows (pair (exp (T c)) c))) x₀ x₁ := ⟨fun c hc s => hT c hc s, fun c _ => ⟨T c, rfl⟩⟩
  have step : log (stageLik rows (pair u c)) ≤ log (stageLik rows (pair (exp (T c)) c)) := by have := hT c hc (log u); rwa [exp_log hu] at this
  refine step.trans ?_
  have a := hA _ (exp_pos (T x₀))
  have b := hB _ (exp_pos (T x₁))
  have K0 := (bendAt_nonneg hr x₁).trans hK
  rcases h01.eq_or_lt with e | hlt
  · have : c = x₀ := le_antisymm (e ▸ hc.2) hc.1
    subst this; subst e
    refine a.trans ?_
    unfold ceiling; simp
  have w : 0 < x₁ - x₀ := sub_pos.2 hlt
  have l0 : 0 ≤ (c - x₀) / (x₁ - x₀) := div_nonneg (sub_nonneg.2 hc.1) w.le
  have l1 : (c - x₀) / (x₁ - x₀) ≤ 1 := by rw [div_le_one w]; linarith [hc.2]
  have conv : ∀ t, ConvexOn ℝ (Icc x₀ x₁) fun c => log (stageLik rows (pair (exp t) c)) + K / 2 * c ^ 2 := fun t => by
    refine ((all_bend hr h0 h1 t).add ((((even_two (α := ℕ)).convexOn_pow (𝕜 := ℝ)).subset (subset_univ _) (convex_Icc x₀ x₁)).smul (show 0 ≤ (K - bendAt rows x₁) / 2 by linarith))).congr fun c _ => ?_
    simp only [Pi.add_apply, smul_eq_mul]; ring
  have key := below_chord_convex hm (K := K) (fun t _ => conv t) l0 l1 h01
  rw [div_mul_cancel₀ _ w.ne', add_sub_cancel, mul_assoc (1 / 2) K] at key
  obtain ⟨p, q⟩ := parabola A B (c := K * (x₁ - x₀) ^ 2) (by positivity) l0 l1
  have mono := add_le_add (mul_le_mul_of_nonneg_left a (sub_nonneg.2 l1)) (mul_le_mul_of_nonneg_left b l0)
  unfold ceiling
  split_ifs with hs
  · exact (key.trans (by linarith)).trans (p hs)
  · exact (key.trans (by linarith)).trans (q (not_le.1 hs))

/-! ## Next to `c = 1` -/

/-- The weight of all units, `N`. -/
noncomputable def allWeight (rows : List LifeRow) : ℝ := (rows.map fun r => r.weight).sum

/-- A likelihood of which no factor is more than `m` times that of another. -/
lemma lik_share {F f F' f' : ℝ → ℝ} {m : ℝ} (hm : 0 < m) (hr : ∀ r ∈ rows, r.Legal) (h : ∀ r ∈ rows, 0 < r.chance F f ∧ r.chance F f ≤ m * r.chance F' f') :
    0 < lifeLik rows F' f' ∧ log (lifeLik rows F f) ≤ allWeight rows * log m + log (lifeLik rows F' f') ∧ 0 < lifeLik rows F f := by
  unfold lifeLik allWeight
  induction rows with
  | nil => simp
  | cons r t ih =>
    obtain ⟨a, b, c⟩ := ih (fun q hq => hr q (by simp [hq])) fun q hq => h q (by simp [hq])
    obtain ⟨d, e⟩ := h r (by simp)
    have w := Legal.weight_pos (hr r (by simp))
    have g : 0 < r.chance F' f' := pos_of_mul_pos_right (d.trans_le e) hm.le
    have p := rpow_pos_of_pos d r.weight
    have p' := rpow_pos_of_pos g r.weight
    simp only [List.map_cons, List.prod_cons, List.sum_cons]
    refine ⟨mul_pos p' a, ?_, mul_pos p c⟩
    rw [log_mul p.ne' c.ne', log_mul p'.ne' a.ne', log_rpow d, log_rpow g]
    have k := mul_le_mul_of_nonneg_left (log_le_log d e) w.le
    rw [log_mul hm.ne' g.ne'] at k
    linarith

/-- Next to `c = 1`: with `ε = (1 - c) / (1 + c)`, the ratio of the smaller rate to the larger, the log-likelihood is at most that of the Exponential with the smaller rate, and `- N log (1 - ε)`. -/
theorem two_stages_next_to_one (hr : ∀ r ∈ rows, r.Legal) {u c : ℝ} (hu : 0 < u) (h0 : 0 < c) (h1 : c < 1) :
    log (stageLik rows (pair u c)) ≤ log (stageLik rows fun _ : Fin 1 => u * (1 - c)) - allWeight rows * log (1 - (1 - c) / (1 + c)) := by
  set b := u * (1 - c) with hb
  set a := u * (1 + c) with ha
  have b0 : 0 < b := mul_pos hu (by linarith)
  have ab : b < a := mul_lt_mul_of_pos_left (by linarith) hu
  have a0 := b0.trans ab
  have d0 : 0 < a - b := sub_pos.2 ab
  have e : 1 - (1 - c) / (1 + c) = (a - b) / a := by rw [ha, hb]; have : 1 + c ≠ 0 := by linarith
                                                     field_simp
  have m0 : 0 < a / (a - b) := div_pos a0 d0
  have c0 : -1 < c := by linarith
  have ex : ∀ x : ℝ, 0 < exp (-(a * x)) := fun x => exp_pos _
  have dens : ∀ x, u * (1 - c ^ 2) * exp (-(u * x)) * swell c (u * x) ≤ a / (a - b) * (b * exp (-(b * x))) := fun x => by
    rw [(two_split hu h0.ne' x).1]
    rw [show a / (a - b) * (b * exp (-(b * x))) = a * b / (a - b) * exp (-(b * x)) by ring]
    exact mul_le_mul_of_nonneg_left (by linarith [ex x]) (by positivity)
  have key := lik_share (rows := rows) (F := failBy fun i => (pair u c i)⁻¹) (f := density fun i => (pair u c i)⁻¹) (F' := failBy fun _ : Fin 1 => b⁻¹) (f' := density fun _ : Fin 1 => b⁻¹) m0 hr fun r m => ?_
  · obtain ⟨p, q, -⟩ := key
    rw [e, show (a - b) / a = (a / (a - b))⁻¹ by rw [inv_div], log_inv]
    unfold stageLik meanLik
    linarith
  · have hq := hr r m
    have pos := (row_strict c0 h1 hq).2 (log u)
    rw [exp_log hu] at pos
    refine ⟨pos, ?_⟩
    have one : (fun _ : Fin 1 => b⁻¹) = (Fin.cons b⁻¹ Fin.elim0 : Fin 1 → ℝ) := by ext i; fin_cases i; rfl
    rw [one]
    cases r with
    | seen x n =>
      simp only [LifeRow.chance]; rw [two_density hu c0 h1 hq.1, one_density b0 hq.1]; exact dens x
    | after l n =>
      simp only [LifeRow.chance]; rw [two_failBy hu c0 h1 hq.1, one_failBy b0 hq.1, sub_sub_cancel, sub_sub_cancel, (two_split hu h0.ne' l).2, ← ha, ← hb, div_mul_eq_mul_div]
      exact div_le_div_of_nonneg_right (by linarith [mul_pos b0 (ex l)]) d0.le
    | between l r n =>
      have r0 := hq.1.trans_lt hq.2.1
      -- by the two exponentials
      have S : ∀ x, outlive c (u * x) = (a * exp (-(b * x)) - b * exp (-(a * x))) / (a - b) := fun x => (two_split hu h0.ne' x).2
      have fall : exp (-(a * r)) ≤ exp (-(a * l)) := exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left hq.2.1.le a0.le))
      have goal : outlive c (u * l) - outlive c (u * r) ≤ a / (a - b) * (exp (-(b * l)) - exp (-(b * r))) := by
        rw [S, S, ← sub_div, div_mul_eq_mul_div]
        exact div_le_div_of_nonneg_right (by nlinarith) d0.le
      simp only [LifeRow.chance]
      rw [two_failBy hu c0 h1 r0, one_failBy b0 r0]
      rcases hq.1.eq_or_lt with z | hl
      · subst z
        rw [failBy, failBy, ite_eq_right (lt_irrefl 0), ite_eq_right (lt_irrefl 0)]
        rw [mul_zero, mul_zero, outlive_zero, neg_zero, exp_zero] at goal
        linarith
      · rw [two_failBy hu c0 h1 hl, one_failBy b0 hl]; linarith

/-! ## The theorem -/

lemma swell_even (c z : ℝ) : swell (-c) z = swell c z := by
  unfold swell
  rcases eq_or_ne c 0 with rfl | h
  · simp
  · rw [ite_eq_right h, ite_eq_right (neg_ne_zero.2 h), neg_mul, sinh_neg, neg_div_neg_eq]

/-- The two rates can be named the other way round. -/
lemma swap (hr : ∀ r ∈ rows, r.Legal) {u c : ℝ} (hu : 0 < u) (h0 : -1 < c) (h1 : c < 1) : stageLik rows (pair u (-c)) = stageLik rows (pair u c) := by
  have o : ∀ z, outlive (-c) z = outlive c z := fun z => by rw [outlive, outlive, swell_even, neg_mul, cosh_neg]
  have F : ∀ x, 0 < x → failBy (fun i => (pair u (-c) i)⁻¹) x = failBy (fun i => (pair u c i)⁻¹) x := fun x hx => by rw [two_failBy hu (by linarith) (by linarith) hx, two_failBy hu h0 h1 hx, o]
  have F0 : ∀ m : Fin 2 → ℝ, failBy m 0 = 0 := fun m => by rw [failBy, ite_eq_right (lt_irrefl 0)]
  unfold stageLik meanLik lifeLik
  congr 1
  refine List.map_congr_left fun r m => ?_
  have hq := hr r m
  cases r with
  | seen x n => simp only [LifeRow.chance]; rw [two_density hu (by linarith) (by linarith) hq.1, two_density hu h0 h1 hq.1, swell_even, neg_sq]
  | after l n => simp only [LifeRow.chance]; rw [F l hq.1]
  | between l r n =>
    simp only [LifeRow.chance]; rw [F r (hq.1.trans_lt hq.2.1)]
    rcases hq.1.eq_or_lt with z | hl
    · rw [← z, F0, F0]
    · rw [F l hl]

/-- What the code has for a range of `c`: its ends, and a number at each that the log-likelihood there does not pass, whatever `u` is; and a `K` that is no less than the page's. -/
structure StageRange (rows : List LifeRow) where
  x₀ : ℝ
  x₁ : ℝ
  A : ℝ
  B : ℝ
  K : ℝ
  hK : bendAt rows x₁ ≤ K
  low : 0 ≤ x₀
  high : x₁ < 1
  hA : ∀ u, 0 < u → log (stageLik rows (pair u x₀)) ≤ A
  hB : ∀ u, 0 < u → log (stageLik rows (pair u x₁)) ≤ B

/-- The page's `ε*`. -/
noncomputable def ratioAt (rows : List LifeRow) (l₀ l₁ : ℝ) : ℝ := 1 - exp (-((l₀ - l₁) / allWeight rows))

/-- **Theorem 15c** of counts.rst. Let some unit have failed and some row not allow a failure right after age 0. Let a law with two stages have the log-likelihood `l₀` or more, above `l₁`, which no Exponential passes. Let ranges cover all `c` from 0 to `c* = (1 - ε*) / (1 + ε*)`, with
`ε* = 1 - e ^ (- (l₀ - l₁) / N)`, and let the ceiling of Theorem 15 be at most `l₀ + δ` on each. Then there is a best law with two stages, and none is above `l₀ + δ`. -/
theorem two_stages_ceiling (hr : ∀ r ∈ rows, r.Legal) (hf : ∃ r ∈ rows, r.Failed) (hn : ∃ r ∈ rows, NotAtOnce r) {l₀ l₁ δ : ℝ} (hδ : 0 ≤ δ) {r₀ : Fin 2 → ℝ} (h0 : r₀ ∈ Rates 2) (e0 : l₀ ≤ log (stageLik rows r₀))
    (h1 : ∀ r ∈ Rates 1, log (stageLik rows r) ≤ l₁) (hl : l₁ < l₀) {ranges : List (StageRange rows)} (cover : ∀ c, 0 ≤ c → c ≤ (1 - ratioAt rows l₀ l₁) / (1 + ratioAt rows l₀ l₁) → ∃ R ∈ ranges, c ∈ Icc R.x₀ R.x₁)
    (hc : ∀ R ∈ ranges, ceiling R.K R.x₀ R.x₁ R.A R.B ≤ l₀ + δ) : (∃ r, Highest (stageLik (k := 2) rows) (Rates 2) r) ∧ ∀ r ∈ Rates 2, log (stageLik rows r) ≤ l₀ + δ := by
  have pos2 : ∀ r ∈ Rates 2, 0 < stageLik rows r := fun r h => by
    obtain ⟨e, v0, c0, c1⟩ := pair_of r h
    rw [e, ← exp_log v0]; exact (two_lik c0 c1 hr _).1
  constructor
  · refine (stages_best_iff (k := 1) hr hf).2 ⟨r₀, h0, fun r' h' => ?_⟩
    rcases le_or_gt (stageLik rows r') 0 with z | p
    · exact z.trans (pos2 r₀ h0).le
    · exact (log_le_log_iff p (pos2 r₀ h0)).1 (((h1 r' h').trans hl.le).trans e0)
  · -- for `c` from 0 on
    have N0 : 0 < allWeight rows := by
      obtain ⟨r, m, -⟩ := hf
      have := List.sum_lt_sum (l := rows) (f := fun _ => (0:ℝ)) (g := fun r => r.weight) (fun r m => (Legal.weight_pos (hr r m)).le) ⟨r, m, Legal.weight_pos (hr r m)⟩
      simpa [allWeight] using this
    have main : ∀ u c, 0 < u → 0 ≤ c → c < 1 → log (stageLik rows (pair u c)) ≤ l₀ + δ := fun u c hu c0 c1 => by
      set ε := ratioAt rows l₀ l₁ with hε
      have e1 : 1 - ε = exp (-((l₀ - l₁) / allWeight rows)) := by rw [hε, ratioAt]; ring
      have e2 : 0 < 1 - ε := by rw [e1]; exact exp_pos _
      have e3 : 0 < ε := by
        have : exp (-((l₀ - l₁) / allWeight rows)) < 1 := exp_lt_one_iff.2 (neg_neg_of_pos (div_pos (sub_pos.2 hl) N0))
        linarith
      rcases le_or_gt c ((1 - ε) / (1 + ε)) with h | h
      · obtain ⟨R, m, hR⟩ := cover c c0 h
        exact (two_stages_range hr hf hn R.hK R.low R.high R.hA R.hB hR hu).trans (hc R m)
      · have c0' : 0 < c := lt_trans (by positivity) h
        have far := two_stages_next_to_one hr hu c0' c1
        have b := h1 (fun _ : Fin 1 => u * (1 - c)) fun _ => mul_pos hu (by linarith)
        rw [div_lt_iff₀ (by linarith)] at h
        have q : 1 - ε ≤ 1 - (1 - c) / (1 + c) := by
          have : (1 - c) / (1 + c) ≤ ε := by rw [div_le_iff₀ (by linarith)]; nlinarith
          linarith
        have k := log_le_log e2 q
        rw [e1, log_exp] at k
        have k' := mul_le_mul_of_nonneg_left k N0.le
        have : allWeight rows * -((l₀ - l₁) / allWeight rows) = l₁ - l₀ := by field_simp; ring
        linarith
    intro r h
    obtain ⟨e, v0, c0, c1⟩ := pair_of r h
    rw [e]
    rcases le_total 0 ((r 0 - r 1) / (r 0 + r 1)) with s | s
    · exact main _ _ v0 s c1
    · rw [← swap hr v0 c0 c1]; exact main _ _ v0 (by linarith) (by linarith)

end Surpyval.CountsCeilingStages

#print axioms Surpyval.CountsCeilingStages.two_stages_range
#print axioms Surpyval.CountsCeilingStages.two_stages_next_to_one
#print axioms Surpyval.CountsCeilingStages.two_stages_ceiling
