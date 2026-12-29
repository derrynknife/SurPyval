import SurpyvalProofs.RecurrentFrailtyManyLimit
import SurpyvalProofs.RecurrentFrailtyConcave

/-!
# Many peaks: the counts

For Theorem 26 of `recurrent_frailty.rst`: for every `K` there are clusters, with whole numbers of items and of
events, for which the highest likelihood at a held variance rises and falls again `K` times.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.FrailtyCeiling Surpyval.RecurrentFrailtyConcave Surpyval.RecurrentFrailtyManyLimit

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyMany

/-! ## The limit has many peaks -/

section limit
variable {K : ℕ} {r : ℝ}

/-- `F(s)` of the page, with `a_j = r ^ (2 j)` and `t_j ^ 2 = (4 K + 1) a_j`. -/
noncomputable def hill (K : ℕ) (r s : ℝ) : ℝ :=
  ∑ j : Fin K, (-log (r ^ (2 * (j : ℕ)) + s) - (4 * K + 1) * r ^ (2 * (j : ℕ)) / (r ^ (2 * (j : ℕ)) + s))

lemma hill_hasDerivAt (hr : 0 < r) {s : ℝ} (hs : 0 < s) : HasDerivAt (hill K r)
    (∑ j : Fin K, (-(1 / (r ^ (2 * (j : ℕ)) + s)) + (4 * K + 1) * r ^ (2 * (j : ℕ)) / (r ^ (2 * (j : ℕ)) + s) ^ 2)) s := by
  refine HasDerivAt.fun_sum fun j _ => ?_
  have hp : 0 < r ^ (2 * (j : ℕ)) + s := by positivity
  have h1 : HasDerivAt (fun s => r ^ (2 * (j : ℕ)) + s) 1 s := (hasDerivAt_id s).const_add _
  have h2 := (h1.log hp.ne').neg.sub ((hasDerivAt_const s ((4 * K + 1) * r ^ (2 * (j : ℕ)))).div h1 hp.ne')
  refine h2.congr_deriv ?_
  field_simp; ring

/-- Between `r ^ (2 i)` and `r ^ (2 i + 1)` it is somewhere higher than at both. -/
lemma hill_between (hr : 4 * (K : ℝ) * (4 * K + 1) < r) (hr1 : 1 < r) (i : Fin K) :
    ∃ c, r ^ (2 * (i : ℕ)) < c ∧ c < r ^ (2 * (i : ℕ) + 1) ∧ hill K r (r ^ (2 * (i : ℕ))) < hill K r c ∧
      hill K r (r ^ (2 * (i : ℕ) + 1)) < hill K r c := by
  have hr0 : 0 < r := by linarith
  have hK : (1 : ℝ) ≤ K := by exact_mod_cast (Nat.one_le_iff_ne_zero.2 (by rintro rfl; exact i.elim0))
  set a := r ^ (2 * (i : ℕ)) with ha
  have ha0 : 0 < a := by positivity
  have hb : r ^ (2 * (i : ℕ) + 1) = a * r := pow_succ _ _
  rw [hb]
  have hab : a < a * r := lt_mul_of_one_lt_right ha0 hr1
  have hbp : 0 < a * r := by positivity
  -- the slope at the lower end is above 0
  have d1 : 0 < ∑ j : Fin K, (-(1 / (r ^ (2 * (j : ℕ)) + a)) + (4 * K + 1) * r ^ (2 * (j : ℕ)) / (r ^ (2 * (j : ℕ)) + a) ^ 2) := by
    rw [Finset.sum_add_distrib]
    have h1 : -(K / a) < ∑ j : Fin K, -(1 / (r ^ (2 * (j : ℕ)) + a)) := by
      have h2 : ∑ _j : Fin K, -(1 / a) = -(K / a) := by simp; ring
      rw [← h2]
      refine Finset.sum_lt_sum_of_nonempty ⟨i, Finset.mem_univ i⟩ fun j _ => neg_lt_neg ?_
      have : 0 < r ^ (2 * (j : ℕ)) := by positivity
      exact one_div_lt_one_div_of_lt ha0 (by linarith)
    have h3 : (4 * K + 1) * a / (a + a) ^ 2 ≤ ∑ j : Fin K, (4 * K + 1) * r ^ (2 * (j : ℕ)) / (r ^ (2 * (j : ℕ)) + a) ^ 2 :=
      Finset.single_le_sum (f := fun j : Fin K => (4 * K + 1) * r ^ (2 * (j : ℕ)) / (r ^ (2 * (j : ℕ)) + a) ^ 2)
        (fun j _ => by positivity) (Finset.mem_univ i)
    have h4 : K / a < (4 * K + 1) * a / (a + a) ^ 2 := by
      rw [div_lt_div_iff₀ ha0 (by positivity)]; nlinarith [sq_nonneg a, mul_pos ha0 ha0]
    linarith
  -- and at the upper one below
  have d2 : ∑ j : Fin K, (-(1 / (r ^ (2 * (j : ℕ)) + a * r)) + (4 * K + 1) * r ^ (2 * (j : ℕ)) / (r ^ (2 * (j : ℕ)) + a * r) ^ 2) < 0 := by
    rw [Finset.sum_add_distrib]
    have h1 : ∑ j : Fin K, -(1 / (r ^ (2 * (j : ℕ)) + a * r)) ≤ -(1 / (a + a * r)) := by
      have := Finset.single_le_sum (f := fun j : Fin K => 1 / (r ^ (2 * (j : ℕ)) + a * r)) (fun j _ => by positivity) (Finset.mem_univ i)
      rw [Finset.sum_neg_distrib]; linarith
    have h2 : ∀ j : Fin K, (4 * K + 1) * r ^ (2 * (j : ℕ)) / (r ^ (2 * (j : ℕ)) + a * r) ^ 2 ≤ (4 * K + 1) / (a * r * r) := fun j => by
      have hj : 0 < r ^ (2 * (j : ℕ)) := by positivity
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      -- `a_j` is at most `a`, or at least `a r ^ 2`
      have key : r ^ (2 * (j : ℕ)) * (a * r * r) ≤ (r ^ (2 * (j : ℕ)) + a * r) ^ 2 := by
        rcases le_or_gt (j : ℕ) (i : ℕ) with h | h
        · have h3 : r ^ (2 * (j : ℕ)) ≤ a := pow_le_pow_right₀ hr1.le (by omega)
          have h4 : r ^ (2 * (j : ℕ)) * (a * r * r) ≤ a * (a * r * r) := by gcongr
          nlinarith [mul_pos hj hbp, sq_nonneg (r ^ (2 * (j : ℕ)))]
        · have h3 : a * r * r ≤ r ^ (2 * (j : ℕ)) := by
            have : a * r * r = r ^ (2 * (i : ℕ) + 2) := by rw [ha]; ring
            rw [this]; exact pow_le_pow_right₀ hr1.le (by omega)
          have h4 : r ^ (2 * (j : ℕ)) * (a * r * r) ≤ r ^ (2 * (j : ℕ)) * r ^ (2 * (j : ℕ)) := by gcongr
          nlinarith [mul_pos hj hbp, sq_nonneg (a * r)]
      calc _ = (4 * K + 1) * (r ^ (2 * (j : ℕ)) * (a * r * r)) := by ring
        _ ≤ _ := by gcongr
    have h3 : ∑ j : Fin K, (4 * K + 1) * r ^ (2 * (j : ℕ)) / (r ^ (2 * (j : ℕ)) + a * r) ^ 2 ≤ K * ((4 * K + 1) / (a * r * r)) := by
      refine (Finset.sum_le_sum fun j _ => h2 j).trans (le_of_eq ?_)
      simp
    have h4 : K * ((4 * K + 1) / (a * r * r)) < 1 / (a + a * r) := by
      rw [← mul_div_assoc, div_lt_div_iff₀ (by positivity) (by positivity), one_mul]
      have h5 : (K : ℝ) * (4 * K + 1) < r / 4 := by linarith
      have h6 : a + a * r ≤ 2 * (a * r) := by linarith
      calc K * (4 * K + 1) * (a + a * r) ≤ K * (4 * K + 1) * (2 * (a * r)) := by gcongr
        _ < r / 4 * (2 * (a * r)) := by gcongr
        _ ≤ _ := by nlinarith [mul_pos hbp hr0]
    linarith
  have hd1 := hill_hasDerivAt (K := K) hr0 ha0
  have hd2 := hill_hasDerivAt (K := K) hr0 hbp
  -- so its highest value is inside
  have hc : ContinuousOn (hill K r) (Icc a (a * r)) := fun s hs =>
    (hill_hasDerivAt hr0 (ha0.trans_le hs.1)).continuousAt.continuousWithinAt
  obtain ⟨c, hcm, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨a, le_rfl, hab.le⟩ hc
  have up1 : ∃ s ∈ Icc a (a * r), hill K r a < hill K r s := by
    have h1 := (hasDerivAt_iff_tendsto_slope.1 hd1).eventually (lt_mem_nhds d1)
    have h2 : ∀ᶠ s in 𝓝[>] a, 0 < slope (hill K r) a s := h1.filter_mono (nhdsWithin_mono _ fun x hx => ne_of_gt hx)
    obtain ⟨s, hs, hs1⟩ := (h2.and (Ioo_mem_nhdsGT hab)).exists
    refine ⟨s, ⟨hs1.1.le, hs1.2.le⟩, ?_⟩
    rw [slope_def_field] at hs
    have := (div_pos_iff_of_pos_right (sub_pos.2 hs1.1)).1 hs
    linarith
  have up2 : ∃ s ∈ Icc a (a * r), hill K r (a * r) < hill K r s := by
    have h1 := (hasDerivAt_iff_tendsto_slope.1 hd2).eventually (gt_mem_nhds d2)
    have h2 : ∀ᶠ s in 𝓝[<] (a * r), slope (hill K r) (a * r) s < 0 := h1.filter_mono (nhdsWithin_mono _ fun x hx => ne_of_lt hx)
    obtain ⟨s, hs, hs1⟩ := (h2.and (Ioo_mem_nhdsLT hab)).exists
    refine ⟨s, ⟨hs1.1.le, hs1.2.le⟩, ?_⟩
    rw [slope_def_field] at hs
    have := (div_neg_iff.1 hs).resolve_right fun h => absurd h.2 (not_lt.2 (by linarith [hs1.2]))
    linarith [this.1]
  obtain ⟨s₁, m1, l1⟩ := up1
  obtain ⟨s₂, m2, l2⟩ := up2
  have l1 := l1.trans_le (isMaxOn_iff.1 hmax s₁ m1)
  have l2 := l2.trans_le (isMaxOn_iff.1 hmax s₂ m2)
  exact ⟨c, lt_of_le_of_ne hcm.1 fun h => by rw [← h] at l1; exact lt_irrefl _ l1,
    lt_of_le_of_ne hcm.2 fun h => by rw [h] at l2; exact lt_irrefl _ l2, l1, l2⟩

end limit

/-! ## The counts -/

/-- The log-likelihood of the counts `D g` at the exposures `T g`, at the log `l` of the rate. -/
noncomputable def counts {γ : Type*} [Fintype γ] (law : ℝ → Measure ℝ) (T D : γ → ℕ) (l θ : ℝ) : ℝ :=
  ∑ g, adds law (T g) (D g) l θ

lemma counts_concave {γ : Type*} [Fintype γ] {law : ℝ → Measure ℝ} (hl : Bent law) (T D : γ → ℕ) (hT : ∀ g, 0 < T g)
    {θ : ℝ} (hθ : 0 ≤ θ) : ConcaveOn ℝ univ fun l => counts law T D l θ := by
  refine ⟨convex_univ, fun x _ y _ s t hs ht hst => ?_⟩
  simp only [counts, smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun g _ => ?_
  have hT' : (0 : ℝ) < T g := by exact_mod_cast hT g
  have e : ∀ l, (T g : ℝ) * exp l = exp (log (T g) + l) := fun l => by rw [exp_add, exp_log hT']
  have h := (hl.concave θ hθ (D g)).concaveOn.2 (mem_univ (log (T g) + x)) (mem_univ (log (T g) + y)) hs ht hst
  simp only [smul_eq_mul] at h
  unfold adds
  rw [e, e, e]
  have e2 : s * (log (T g) + x) + t * (log (T g) + y) = log (T g) + (s * x + t * y) := by
    have : s * log (T g) + t * log (T g) = log (T g) := by rw [← add_mul, hst, one_mul]
    linarith
  rw [e2] at h
  linarith

/-- The range between two places next to each other bounds a concave function everywhere. -/
lemma concave_bound {f : ℝ → ℝ} (hf : ConcaveOn ℝ univ f) {h : ℝ} (hh : 0 < h) (h1 : f h < f 0) (h2 : f (-h) < f 0)
    (l : ℝ) : f l ≤ f 0 + (f 0 - f (-h)) + (f 0 - f h) := by
  have key : ∀ f : ℝ → ℝ, ConcaveOn ℝ univ f → f h < f 0 → f (-h) < f 0 → ∀ l, 0 ≤ l → f l ≤ f 0 + (f 0 - f (-h)) := by
    intro f hf h1 h2 l hl
    rcases le_total l h with h3 | h3
    · -- `0` is between `-h` and `l`
      rcases hl.eq_or_lt with rfl | hl
      · linarith
      have g1 : 0 ≤ l / (l + h) := by positivity
      have g2 : 0 ≤ h / (l + h) := by positivity
      have h4 := hf.2 (mem_univ (-h)) (mem_univ l) g1 g2 (by field_simp)
      have e : (l / (l + h)) • (-h) + (h / (l + h)) • l = 0 := by simp only [smul_eq_mul]; field_simp; ring
      rw [e] at h4
      simp only [smul_eq_mul] at h4
      have h5 : l / (l + h) * f (-h) + h / (l + h) * f l = (l * f (-h) + h * f l) / (l + h) := by field_simp
      rw [h5, div_le_iff₀ (by positivity)] at h4
      have h6 : h * (f l - f 0) ≤ l * (f 0 - f (-h)) := by linarith
      have h7 : l * (f 0 - f (-h)) ≤ h * (f 0 - f (-h)) := mul_le_mul_of_nonneg_right h3 (by linarith)
      have := le_of_mul_le_mul_left (h6.trans h7) hh
      linarith
    · -- `h` is between `0` and `l`
      have hl0 : 0 < l := hh.trans_le h3
      have g1 : 0 ≤ 1 - h / l := by rw [sub_nonneg, div_le_one hl0]; exact h3
      have g2 : 0 ≤ h / l := by positivity
      have h4 := hf.2 (mem_univ 0) (mem_univ l) g1 g2 (sub_add_cancel 1 (h / l))
      have e : (1 - h / l) • (0 : ℝ) + (h / l) • l = h := by simp only [smul_eq_mul]; field_simp; ring
      rw [e] at h4
      simp only [smul_eq_mul] at h4
      have h5 : 0 < h / l := by positivity
      have h6 : h / l * f l < h / l * f 0 := by linarith
      have := lt_of_mul_lt_mul_left h6 h5.le
      linarith
  rcases le_total 0 l with hl | hl
  · linarith [key f hf h1 h2 l hl]
  · have hf' : ConcaveOn ℝ univ fun x => f (-x) := ⟨convex_univ, fun x _ y _ a b ha hb hab => by
      have := hf.2 (mem_univ (-x)) (mem_univ (-y)) ha hb hab
      have e : a • -x + b • -y = -(a • x + b • y) := by simp only [smul_eq_mul]; ring
      rwa [e] at this⟩
    have := key (fun x => f (-x)) hf' (by simpa using h2) (by simpa using h1) (-l) (by linarith)
    simp only [neg_neg, neg_zero] at this
    linarith

/-- The clusters of the example. -/
abbrev Pairs (K : ℕ) := Fin K × Bool

/-- **The data of Theorem 26.** For every `K` there are clusters with whole numbers of items and events, both above
0, and `K` ranges of the variance, one after the other and above 0, such that some place inside each is higher at
the level `0` than either end is at any level. -/
theorem many_counts {law : ℝ → Measure ℝ} {A r q : ℝ → ℝ} (hM : Mixes law A r q) (hN : Near r q) (hl : Bent law) (K : ℕ) :
    ∃ (T D : Pairs K → ℕ) (α β c : Fin K → ℝ), (∀ g, 0 < T g) ∧ (∀ g, 0 < D g) ∧
      (∀ i, 0 < α i ∧ α i < c i ∧ c i < β i) ∧ (∀ i j, i < j → β i < α j) ∧
      ∀ i l, counts law T D l (α i) < counts law T D 0 (c i) ∧ counts law T D l (β i) < counts law T D 0 (c i) := by
  -- the scale
  obtain ⟨R, hR⟩ : ∃ R : ℕ, R = 4 * K * (4 * K + 1) + 2 := ⟨_, rfl⟩
  have hRr : 4 * (K : ℝ) * (4 * K + 1) < R := by rw [hR]; push_cast; linarith
  have hR1 : (1 : ℝ) < R := by have : (0 : ℝ) ≤ 4 * K * (4 * K + 1) := by positivity
                               linarith [show 4 * (K : ℝ) * (4 * K + 1) + 2 = R by rw [hR]; push_cast; ring]
  have hR0 : (0 : ℝ) < R := by linarith
  choose u hu1 hu2 hu3 hu4 using fun i : Fin K => hill_between hRr hR1 i
  set a : Fin K → ℝ := fun j => (R : ℝ) ^ (2 * (j : ℕ)) with ha
  have ha0 : ∀ j, 0 < a j := fun j => by simp only [ha]; positivity
  set τ : Pairs K → ℝ := fun g => (if g.2 then 1 else -1) * √((4 * K + 1) * a g.1) with hτ
  -- the data for a whole number `n`
  set ε : ℕ → ℝ := fun n => √(1 / ((n + 1 : ℕ) * (R : ℝ) ^ (2 * K))) with hε
  have hεsq : ∀ n, ε n ^ 2 = 1 / ((n + 1 : ℕ) * (R : ℝ) ^ (2 * K)) := fun n => sq_sqrt (by positivity)
  have hε0 : ∀ n, 0 < ε n := fun n => sqrt_pos.2 (by positivity)
  have hε1 : ∀ n, ε n ≤ 1 := fun n => by
    rw [hε]; refine sqrt_le_one.2 ?_
    rw [div_le_one (by positivity)]
    have h1 : (1 : ℝ) ≤ (n + 1 : ℕ) := by push_cast; linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
    exact one_le_mul_of_one_le_of_one_le h1 (one_le_pow₀ hR1.le)
  have hεlim : Tendsto ε atTop (𝓝 0) := by
    have h1 : Tendsto (fun n : ℕ => 1 / (((n + 1 : ℕ) : ℝ) * (R : ℝ) ^ (2 * K))) atTop (𝓝 0) :=
      ((tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 1)).atTop_mul_const (by positivity)).const_div_atTop 1
    have := (continuous_sqrt.tendsto 0).comp h1
    rwa [sqrt_zero] at this
  set T : ℕ → Pairs K → ℕ := fun n g => (n + 1) * R ^ (2 * (K - (g.1 : ℕ))) with hT
  have hTe : ∀ n g, (T n g : ℝ) = 1 / (ε n ^ 2 * a g.1) := fun n g => by
    rw [hεsq]
    simp only [hT, ha]
    have h1 : 2 * K = 2 * (K - (g.1 : ℕ)) + 2 * (g.1 : ℕ) := by have := g.1.2; omega
    push_cast
    rw [h1, pow_add]; field_simp
  have hTp : ∀ n g, 0 < T n g := fun n g => by
    have : 0 < R := by exact_mod_cast hR0
    simp only [hT]; positivity
  set D : ℕ → Pairs K → ℕ := fun n g => ⌊(T n g : ℝ) * exp (τ g * ε n)⌋₊ + 1 with hD
  have hDp : ∀ n g, 0 < D n g := fun n g => Nat.succ_pos _
  have hDn : ∀ n g, |(D n g : ℝ) - T n g * exp (τ g * ε n)| ≤ 1 := fun n g => by
    have h0 : 0 ≤ (T n g : ℝ) * exp (τ g * ε n) := by positivity
    have h1 := Nat.floor_le h0
    have h2 := Nat.lt_floor_add_one ((T n g : ℝ) * exp (τ g * ε n))
    simp only [hD]; push_cast
    exact abs_le.2 ⟨by linarith, by linarith⟩
  -- the limit of the whole
  set κ : ℕ → ℝ := fun n => ∑ g, (D n g * log (D n g / T n g) - D n g) with hκ
  set Φ : ℝ → ℝ → ℝ := fun m s => ∑ g : Pairs K, bell (a g.1) (m - τ g) s with hΦ
  have hlim : ∀ m s, 0 < s → Tendsto (fun n => counts law (T n) (D n) (m * ε n) (ε n ^ 2 * s) - κ n) atTop (𝓝 (Φ m s)) :=
    fun m s hs => by
      simp only [counts, hκ, ← Finset.sum_sub_distrib]
      exact tendsto_finsetSum _ fun g _ => adds_limit hM hN (ha0 g.1) (τ g) hε0 hε1 hεlim (fun n => hTe n g)
        (fun n => hDp n g) (fun n => hDn n g) m hs
  -- it is the page's `F`, less a square of the level
  have hform : ∀ m s, 0 < s → Φ m s = ∑ j, log (a j) + hill K R s - m ^ 2 * ∑ j, 1 / (a j + s) := fun m s hs => by
    simp only [hΦ, Fintype.sum_prod_type, Fintype.sum_bool]
    rw [hill, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hp : 0 < a j + s := add_pos (ha0 j) hs
    obtain ⟨x, hx⟩ : ∃ x, x = √((4 * K + 1) * a j) := ⟨_, rfl⟩
    have h1 : x ^ 2 = (4 * K + 1) * a j := by rw [hx]; exact sq_sqrt (by have := ha0 j; positivity)
    simp only [hτ, bell, ite_true, Bool.false_eq_true, ite_false, one_mul, neg_one_mul, sub_neg_eq_add]
    show _ = log (a j) + (-log (a j + s) - (4 * K + 1) * a j / (a j + s)) - m ^ 2 * (1 / (a j + s))
    rw [← hx, ← h1]; field_simp; ring
  -- at a place `s` on an end, and `u i` inside
  have near : ∀ (i : Fin K) (s : ℝ), 0 < s → hill K R s < hill K R (u i) →
      ∀ᶠ n in atTop, ∀ l, counts law (T n) (D n) l (ε n ^ 2 * s) < counts law (T n) (D n) 0 (ε n ^ 2 * u i) := by
    intro i s hs hlt
    have hui : 0 < u i := (show (0 : ℝ) < (R : ℝ) ^ (2 * (i : ℕ)) by positivity).trans (hu1 i)
    set W := ∑ j, 1 / (a j + s) with hW
    have hW0 : 0 < W := Finset.sum_pos (fun j _ => by have := ha0 j; positivity) ⟨i, Finset.mem_univ i⟩
    set gap := hill K R (u i) - hill K R s with hgap
    have hgap0 : 0 < gap := sub_pos.2 hlt
    obtain ⟨m, hm, hm2⟩ : ∃ m : ℝ, 0 < m ∧ m ^ 2 * W = gap / 4 :=
      ⟨√(gap / (4 * W)), sqrt_pos.2 (by positivity), by rw [sq_sqrt (by positivity)]; field_simp⟩
    have e0 := hform 0 s hs
    have e1 := hform m s hs
    have e2 := hform (-m) s hs
    have e3 := hform 0 (u i) hui
    rw [neg_sq, hm2] at e2
    rw [hm2] at e1
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_mul, sub_zero] at e0 e3
    have t0 := hlim 0 s hs
    have t1 := hlim m s hs
    have t2 := hlim (-m) s hs
    have t3 := hlim 0 (u i) hui
    have c1 := ((t1.sub t0).eventually (gt_mem_nhds (show Φ m s - Φ 0 s < 0 by linarith)))
    have c2 := ((t2.sub t0).eventually (gt_mem_nhds (show Φ (-m) s - Φ 0 s < 0 by linarith)))
    have c3 := (((((t0.add t0).add t0).sub t1).sub t2).sub t3).eventually
      (gt_mem_nhds (show Φ 0 s + Φ 0 s + Φ 0 s - Φ m s - Φ (-m) s - Φ 0 (u i) < 0 by linarith))
    filter_upwards [c1, c2, c3] with n h1 h2 h3 l
    have hθ : 0 ≤ ε n ^ 2 * s := by positivity
    have hh : 0 < m * ε n := mul_pos hm (hε0 n)
    rw [neg_mul] at h2 h3
    simp only [zero_mul] at h1 h2 h3
    have h4 := concave_bound (counts_concave hl (T n) (D n) (hTp n) hθ) hh (by linarith) (by linarith) l
    linarith
  have ev : ∀ᶠ n in atTop, ∀ (i : Fin K) l,
      counts law (T n) (D n) l (ε n ^ 2 * (R : ℝ) ^ (2 * (i : ℕ))) < counts law (T n) (D n) 0 (ε n ^ 2 * u i) ∧
      counts law (T n) (D n) l (ε n ^ 2 * (R : ℝ) ^ (2 * (i : ℕ) + 1)) < counts law (T n) (D n) 0 (ε n ^ 2 * u i) :=
    eventually_all.2 fun i => by
      filter_upwards [near i _ (by positivity) (hu3 i), near i _ (by positivity) (hu4 i)] with n h1 h2 l using ⟨h1 l, h2 l⟩
  obtain ⟨n, hn⟩ := ev.exists
  have he : 0 < ε n ^ 2 := by have := hε0 n; positivity
  refine ⟨T n, D n, fun i => ε n ^ 2 * (R : ℝ) ^ (2 * (i : ℕ)), fun i => ε n ^ 2 * (R : ℝ) ^ (2 * (i : ℕ) + 1),
    fun i => ε n ^ 2 * u i, hTp n, hDp n, fun i => ⟨by positivity, mul_lt_mul_of_pos_left (hu1 i) he,
      mul_lt_mul_of_pos_left (hu2 i) he⟩,
    fun i j hij => ?_, hn⟩
  have : 2 * (i : ℕ) + 1 < 2 * (j : ℕ) := by have : (i : ℕ) < j := hij; omega
  have h1 := pow_lt_pow_right₀ hR1 this
  exact mul_lt_mul_of_pos_left h1 he

/-- For each of the three laws. -/
theorem many_counts_three (K : ℕ) : ∀ law ∈ ({gammaLaw, lognormalLaw, invGaussLaw} : Set (ℝ → Measure ℝ)),
    ∃ (T D : Pairs K → ℕ) (α β c : Fin K → ℝ), (∀ g, 0 < T g) ∧ (∀ g, 0 < D g) ∧
      (∀ i, 0 < α i ∧ α i < c i ∧ c i < β i) ∧ (∀ i j, i < j → β i < α j) ∧
      ∀ i l, counts law T D l (α i) < counts law T D 0 (c i) ∧ counts law T D l (β i) < counts law T D 0 (c i) := by
  rintro law (rfl | rfl | rfl)
  · exact many_counts gamma_mixes gamma_near recurrent_gamma_bent K
  · exact many_counts lognormal_mixes lognormal_near recurrent_lognormal_bent K
  · exact many_counts invGauss_mixes invGauss_near recurrent_invGauss_bent K

end Surpyval.RecurrentFrailtyMany

#print axioms Surpyval.RecurrentFrailtyMany.many_counts_three
