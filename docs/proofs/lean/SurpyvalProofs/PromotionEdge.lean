import SurpyvalProofs.PromotionHazard

/-!
# A best answer inside, or at an edge

The argument of Theorem 22 of `docs/proofs/counts.rst`, for any hazard that is log-linear in the numbers `t`. The members have `t_j < 0`, and `t_j = 0` is an edge that is not theirs (the page's `q = -t_j`). The likelihood has one highest point on the edge; there is a best member exactly if the slope into the members is above 0 there.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.PromotionEdge

open PromotionHazard

variable {κ : Type} [Fintype κ] [DecidableEq κ] {H : Haz κ} {D : Watched}

/-- One number alone. -/
abbrev unit (o : κ) : κ → ℝ := Pi.single o 1

lemma unit_ne {i o : κ} (h : i ≠ o) : (unit o : κ → ℝ) i = 0 := Pi.single_eq_of_ne h 1
lemma unit_same (o : κ) : (unit o : κ → ℝ) o = 1 := Pi.single_eq_same o 1

lemma dot_unit (o : κ) (u : ℝ) : dot H (unit o) u = H.T u o := by
  unfold dot
  rw [Finset.sum_eq_single o (fun i _ hi => by rw [unit_ne hi, zero_mul]) (by simp), unit_same, one_mul]

/-- What is asked of the direction `δ` at `t`: a small step leads to a point of `K`, and slopes can be taken under the integral. -/
def Smooth (H : Haz κ) (D : Watched) (K : Set (κ → ℝ)) (t δ : κ → ℝ) : Prop :=
  ∃ ε₀ : ℝ, 0 < ε₀ ∧ (∀ ε, 0 ≤ ε → ε ≤ ε₀ → t + ε • δ ∈ K) ∧ IntegrableOn (fun u => load H D t u * (|dot H δ u| * max 1 (exp (ε₀ * dot H δ u)))) (Ioi 0)

omit [DecidableEq κ] in
lemma Smooth.integrable (hD : D.Good) {K : Set (κ → ℝ)} {t δ : κ → ℝ} (h : Smooth H D K t δ) : IntegrableOn (fun u => load H D t u * dot H δ u) (Ioi 0) := by
  obtain ⟨ε₀, -, -, hi⟩ := h
  refine Integrable.mono' hi ((load_meas hD t).mul ((cont_dot δ).aestronglyMeasurable measurableSet_Ioi)) (ae_of_all _ fun u => ?_)
  rw [norm_mul, Real.norm_of_nonneg (load_nonneg hD t u), Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left (le_mul_of_one_le_right (abs_nonneg _) (le_max_left _ _)) (load_nonneg hD t u)

omit [DecidableEq κ] in
lemma slopeAt_add {t δ δ' : κ → ℝ} (h1 : IntegrableOn (fun u => load H D t u * dot H δ u) (Ioi 0)) (h2 : IntegrableOn (fun u => load H D t u * dot H δ' u) (Ioi 0)) :
    slopeAt H D t (δ + δ') = slopeAt H D t δ + slopeAt H D t δ' := by
  unfold slopeAt
  have e : (fun u => load H D t u * dot H (δ + δ') u) = fun u => load H D t u * dot H δ u + load H D t u * dot H δ' u := by funext u; rw [dot_add]; ring
  rw [e, integral_add h1 h2, rise_add]; ring

/-- A slope is the sum of those in the single numbers. -/
lemma slopeAt_sum {t δ : κ → ℝ} (h : ∀ o, IntegrableOn (fun u => load H D t u * dot H (unit o) u) (Ioi 0)) :
    IntegrableOn (fun u => load H D t u * dot H δ u) (Ioi 0) ∧ slopeAt H D t δ = ∑ o, δ o * slopeAt H D t (unit o) := by
  have hs : ∀ (c : ℝ) o, IntegrableOn (fun u => load H D t u * dot H (c • unit o) u) (Ioi 0) := fun c o => by
    have e : (fun u => load H D t u * dot H (c • unit o) u) = fun u => c * (load H D t u * dot H (unit o) u) := by funext u; rw [dot_smul]; ring
    rw [e]; exact (h o).const_mul c
  have key : ∀ s : Finset κ, IntegrableOn (fun u => load H D t u * dot H (∑ o ∈ s, δ o • unit o) u) (Ioi 0) ∧ slopeAt H D t (∑ o ∈ s, δ o • unit o) = ∑ o ∈ s, δ o * slopeAt H D t (unit o) := fun s => by
    induction s using Finset.induction_on with
    | empty =>
      have z : ∀ u, dot H (0 : κ → ℝ) u = 0 := fun u => by simp [dot]
      have r : rise H D (0 : κ → ℝ) = 0 := by have := rise_smul (H := H) (D := D) 0 0; rwa [zero_smul, zero_mul] at this
      simp only [Finset.sum_empty, z, mul_zero]
      refine ⟨integrableOn_zero, ?_⟩
      unfold slopeAt; simp only [z, mul_zero, integral_zero, r, sub_zero]
    | insert o s ho ih =>
      rw [Finset.sum_insert ho, Finset.sum_insert ho]
      refine ⟨?_, by rw [slopeAt_add (hs _ o) ih.1, slopeAt_smul, ih.2]⟩
      have e : (fun u => load H D t u * dot H (δ o • unit o + ∑ o ∈ s, δ o • unit o) u) = fun u => load H D t u * dot H (δ o • unit o) u + load H D t u * dot H (∑ o ∈ s, δ o • unit o) u := by funext u; rw [dot_add]; ring
      rw [e]; exact (hs _ o).add ih.1
  have e : δ = ∑ o, δ o • unit o := by
    funext i; simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    rw [Finset.sum_eq_single i (fun o _ ho => by rw [unit_ne (Ne.symm ho), mul_zero]) (by simp), unit_same, mul_one]
  have := key Finset.univ
  rwa [← e] at this

/-- What the family has to be. `T` are the members, `j` the number that is below 0 for them and 0 on the edge. -/
structure Setting (H : Haz κ) (D : Watched) (K T : Set (κ → ℝ)) (j : κ) (X : ℝ) : Prop where
  good : D.Good
  front : ∀ u ∈ Ioo 0 X, 0 < D.W u
  closed : IsClosed K
  convex : Convex ℝ K
  low : ∀ t ∈ K, t j ≤ 0
  member : ∀ t, t ∈ T ↔ t ∈ K ∧ t j < 0 ∧ Finite' H D t
  some_member : T.Nonempty
  /-- two sets of numbers have different hazards at ages at which units are under watch -/
  differ : ∀ δ : κ → ℝ, δ ≠ 0 → ∃ a b, a < b ∧ Ioo a b ⊆ Ioi 0 ∧ ∀ u ∈ Ioo a b, 0 < D.W u ∧ dot H δ u ≠ 0
  /-- a point of the edge from which every ray in `K` leads to 0 -/
  start : ∃ x0 ∈ K, x0 j = 0 ∧ Finite' H D x0 ∧ ∀ δ : κ → ℝ, δ ≠ 0 → (∀ lam : ℝ, 0 ≤ lam → x0 + lam • δ ∈ K) → (∃ u ∈ Ioo 0 X, 0 < dot H δ u) ∨ rise H D δ < 0
  /-- slopes can be taken on the edge: both ways in the other numbers, and into the members -/
  along : ∀ t ∈ K, t j = 0 → Finite' H D t → ∀ o, o ≠ j → Smooth H D K t (unit o) ∧ Smooth H D K t (-unit o)
  into : ∀ t ∈ K, t j = 0 → Finite' H D t → Smooth H D K t (-unit j)

/-- The slope into the members, the page's `s`. -/
noncomputable def inward (H : Haz κ) (D : Watched) (t : κ → ℝ) (j : κ) : ℝ := slopeAt H D t (-unit j)

/-- **A best member, or a better edge.** -/
theorem edge_or_member {K T : Set (κ → ℝ)} {j : κ} {X : ℝ} (S : Setting H D K T j X) :
    ∃ t ∈ K, t j = 0 ∧ Finite' H D t ∧ (∀ y ∈ K, y j = 0 → Finite' H D y → y ≠ t → logLik H D y < logLik H D t) ∧
      ((∃ x ∈ T, ∀ y ∈ T, logLik H D y ≤ logLik H D x) ↔ 0 < inward H D t j) ∧
      (inward H D t j ≤ 0 → (∀ m ∈ T, logLik H D m < logLik H D t) ∧ ∀ η : ℝ, 0 < η → ∃ m ∈ T, logLik H D t - η < logLik H D m) := by
  obtain ⟨x0, hx0, hx0j, fx0, ray⟩ := S.start
  have hD := S.good
  have p0 : 0 < Lik H D x0 := by rw [lik_fin fx0]; exact exp_pos _
  have rays : ∀ K' ⊆ K, ∀ δ : κ → ℝ, δ ≠ 0 → (∀ lam : ℝ, 0 ≤ lam → x0 + lam • δ ∈ K') → Tendsto (fun lam : ℝ => Lik H D (x0 + lam • δ)) atTop (𝓝 0) := fun K' hK' δ hδ h => lik_ray hD S.front x0 δ (ray δ hδ fun lam hl => hK' (h lam hl))
  have toLog : ∀ {x y : κ → ℝ}, Finite' H D x → Finite' H D y → (Lik H D y ≤ Lik H D x ↔ logLik H D y ≤ logLik H D x) := fun fx fy => by rw [lik_fin fx, lik_fin fy, exp_le_exp]
  -- the highest point of the edge
  set E : Set (κ → ℝ) := {t ∈ K | t j = 0} with hE
  have Ec : IsClosed E := S.closed.inter (isClosed_eq (continuous_apply j) continuous_const)
  have Ev : Convex ℝ E := fun x hx y hy a b ha hb hab => ⟨S.convex hx.1 hy.1 ha hb hab, by simp only [Pi.add_apply, Pi.smul_apply, hx.2, hy.2, smul_zero, add_zero]⟩
  obtain ⟨t, htE, htop⟩ := lik_exists hD Ec Ev (x0 := x0) ⟨hx0, hx0j⟩ p0 (rays E (sep_subset _ _))
  obtain ⟨htK, htj⟩ := htE
  have ft : Finite' H D t := fin_of_pos (p0.trans_le (htop x0 ⟨hx0, hx0j⟩))
  -- the slopes in the other numbers are 0 there
  have flat : ∀ o, o ≠ j → slopeAt H D t (unit o) = 0 := fun o ho => by
    obtain ⟨s1, s2⟩ := S.along t htK htj ft o ho
    have no : ∀ σ : κ → ℝ, σ j = 0 → Smooth H D K t σ → slopeAt H D t σ ≤ 0 := fun σ hσ ⟨ε₀, h1, h2, h3⟩ => by
      by_contra h
      push Not at h
      obtain ⟨ε, ⟨hf, hlt⟩, e1, e2⟩ := ((lik_gain hD ft h1 h3 h).and (by filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (Iic_mem_nhds h1)] with ε h1 h2 using (⟨h1, h2⟩ : 0 < ε ∧ ε ≤ ε₀))).exists
      have := htop (t + ε • σ) ⟨h2 ε e1.le e2, by simp [htj, hσ]⟩
      exact absurd ((toLog ft hf).mp this) (not_le.mpr hlt)
    have u0 : (unit o : κ → ℝ) j = 0 := Pi.single_eq_of_ne (Ne.symm ho) 1
    have h1 := no _ u0 s1
    have h2 := no (-unit o) (by rw [Pi.neg_apply, u0, neg_zero]) s2
    rw [show -unit o = (-1 : ℝ) • (unit o : κ → ℝ) by rw [neg_smul, one_smul], slopeAt_smul] at h2
    linarith
  have ints : ∀ o, IntegrableOn (fun u => load H D t u * dot H (unit o) u) (Ioi 0) := fun o => by
    by_cases ho : o = j
    · subst ho
      have := (S.into t htK htj ft).integrable hD
      have e : (fun u => load H D t u * dot H (unit o) u) = fun u => -1 * (load H D t u * dot H (-unit o) u) := by
        funext u; rw [show -unit o = (-1 : ℝ) • (unit o : κ → ℝ) by rw [neg_smul, one_smul], dot_smul]; ring
      rw [e]; exact this.const_mul (-1)
    · exact (S.along t htK htj ft o ho).1.integrable hD
  have inw : slopeAt H D t (unit j) = -inward H D t j := by
    unfold inward; rw [show -unit j = (-1 : ℝ) • (unit j : κ → ℝ) by rw [neg_smul, one_smul], slopeAt_smul]; ring
  -- the slope towards a point is that in the number `j` alone
  have towards : ∀ δ : κ → ℝ, IntegrableOn (fun u => load H D t u * dot H δ u) (Ioi 0) ∧ slopeAt H D t δ = -δ j * inward H D t j := fun δ => by
    obtain ⟨h1, h2⟩ := slopeAt_sum (δ := δ) ints
    refine ⟨h1, ?_⟩
    rw [h2, Finset.sum_eq_single j (fun o _ ho => by rw [flat o ho, mul_zero]) (by simp), inw]; ring
  have under : ∀ y, Finite' H D y → y ≠ t → logLik H D y < logLik H D t + -(y j) * inward H D t j := fun y fy hy => by
    have ne := S.differ (y - t) (sub_ne_zero.mpr hy)
    obtain ⟨h1, h2⟩ := towards (y - t)
    have := lik_tangent hD ft h1 (by rw [add_sub_cancel]; exact fy) ne
    rw [add_sub_cancel, h2, Pi.sub_apply, htj, sub_zero] at this
    exact this
  -- members next to `t`
  have next : ∀ η : ℝ, 0 < η → ∃ m ∈ T, logLik H D t - η < logLik H D m := fun η hη => by
    obtain ⟨m, hm⟩ := S.some_member
    obtain ⟨hmK, hmj, fm⟩ := (S.member m).mp hm
    set d := logLik H D t - logLik H D m with hd
    obtain ⟨ε, e0, e1, e2⟩ : ∃ ε : ℝ, 0 < ε ∧ ε ≤ 1 ∧ ε * d < η := by
      refine ⟨min 1 (η / (2 * (|d| + 1))), lt_min one_pos (by positivity), min_le_left _ _, ?_⟩
      have h1 := min_le_right (1 : ℝ) (η / (2 * (|d| + 1)))
      have h0 : 0 < min (1 : ℝ) (η / (2 * (|d| + 1))) := lt_min one_pos (by positivity)
      calc min 1 (η / (2 * (|d| + 1))) * d ≤ min 1 (η / (2 * (|d| + 1))) * (|d| + 1) := mul_le_mul_of_nonneg_left (by linarith [le_abs_self d]) h0.le
        _ ≤ η / (2 * (|d| + 1)) * (|d| + 1) := mul_le_mul_of_nonneg_right h1 (by positivity)
        _ = η / 2 := by field_simp
        _ < η := by linarith
    have hb := fin_between hD ft fm (by linarith : 0 ≤ 1 - ε) e0.le (by ring)
    refine ⟨(1 - ε) • t + ε • m, (S.member _).mpr ⟨S.convex htK hmK (by linarith) e0.le (by ring), ?_, hb.1⟩, ?_⟩
    · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, htj, mul_zero, zero_add]; exact mul_neg_of_pos_of_neg e0 hmj
    · have := logLik_concave hD ft fm (by linarith : 0 ≤ 1 - ε) e0.le (by ring)
      have e3 : (1 - ε) * logLik H D t + ε * logLik H D m = logLik H D t - ε * d := by rw [hd]; ring
      linarith
  have lower : inward H D t j ≤ 0 → ∀ m ∈ T, logLik H D m < logLik H D t := fun hs m hm => by
    obtain ⟨hmK, hmj, fm⟩ := (S.member m).mp hm
    have := under m fm fun e => by rw [e, htj] at hmj; exact lt_irrefl _ hmj
    nlinarith
  refine ⟨t, htK, htj, ft, fun y hyK hyj fy hy => ?_, ⟨?_, fun hs => ?_⟩, fun hs => ⟨lower hs, next⟩⟩
  · have := under y fy hy; rw [hyj, neg_zero, zero_mul, add_zero] at this; exact this
  · -- a best member would be below the edge, and members come as near to it as wanted
    rintro ⟨x, hx, hb⟩
    by_contra hs
    push Not at hs
    have h1 := lower hs x hx
    obtain ⟨m, hm, h2⟩ := next _ (sub_pos.mpr h1)
    have := hb m hm; linarith
  · -- some member is above the edge
    obtain ⟨ε₀, h1, h2, h3⟩ := S.into t htK htj ft
    obtain ⟨ε, ⟨hf, hlt⟩, e1, e2⟩ := ((lik_gain hD ft h1 h3 hs).and (by filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (Iic_mem_nhds h1)] with ε h1 h2 using (⟨h1, h2⟩ : 0 < ε ∧ ε ≤ ε₀))).exists
    obtain ⟨x, hxK, hb⟩ := lik_exists hD S.closed S.convex hx0 p0 (rays K subset_rfl)
    have fx : Finite' H D x := fin_of_pos (p0.trans_le (hb x0 hx0))
    have h4 := (toLog fx hf).mp (hb _ (h2 ε e1.le e2))
    have hxj : x j < 0 := by
      refine lt_of_le_of_ne (S.low x hxK) fun e => ?_
      have := (toLog ft fx).mp (htop x ⟨hxK, e⟩)
      linarith
    refine ⟨x, (S.member x).mpr ⟨hxK, hxj, fx⟩, fun y hy => ?_⟩
    obtain ⟨hyK, -, fy⟩ := (S.member y).mp hy
    exact (toLog fx fy).mp (hb y hyK)

end Surpyval.PromotionEdge

#print axioms Surpyval.PromotionEdge.edge_or_member
