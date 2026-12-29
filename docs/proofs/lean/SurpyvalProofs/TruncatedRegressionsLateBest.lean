import SurpyvalProofs.TruncatedRegressionsEdgeSmall

/-!
# Theorem 11 (a), an Exponential, and a climb

The statement of Theorem 11 of `docs/proofs/truncated_regressions.rst` for the smallest value's law (`late_best_iff`) and an Exponential (`exponential_late_best_iff`), and the rest of Theorem 13 for the
first.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave FirstPageClimb

/-- At the shape 0 the mean of `v` on a stretch is its middle. -/
lemma meanIn_zero {A B : ℝ} (h : A < B) : meanIn A B 0 = (A + B) / 2 := by
  -- `J` turned round about the middle: `J(b) - b (A + B) / 2` is even
  set m := (A + B) / 2 with hm
  have even : ∀ b, J A B (-b) = J A B b - 2 * m * b := fun b => by
    rw [J_eq h, J_eq h]
    have e : ∫ v in A..B, exp (-b * v) = exp (-(2 * m * b)) * ∫ v in A..B, exp (b * v) := by
      rw [← intervalIntegral.integral_const_mul]
      have := intervalIntegral.integral_comp_sub_left (fun v => exp (-(2 * m * b)) * exp (b * v)) (A + B) (a := A) (b := B)
      rw [show A + B - B = A by ring, show A + B - A = B by ring] at this
      rw [← this]
      refine intervalIntegral.integral_congr fun v _ => ?_
      rw [← exp_add]; congr 1; rw [hm]; ring
    have p : 0 < ∫ v in A..B, exp (b * v) := by have := whole_pos h b; rwa [tiltInt_stretch h] at this
    rw [e, log_mul (exp_pos _).ne' p.ne', log_exp]; ring
  have d1 : HasDerivAt (fun b => J A B (-b)) (-(meanIn A B 0)) 0 := by
    have := (show HasDerivAt (J A B) (meanIn A B 0) (-0) by rw [neg_zero]; exact (J_slopes h 0).1).comp (0 : ℝ) (hasDerivAt_neg 0)
    exact this.congr_deriv (by ring)
  have d2 : HasDerivAt (fun b => J A B b - 2 * m * b) (meanIn A B 0 - 2 * m) 0 := by
    have := (J_slopes h 0).1.sub ((hasDerivAt_id (0 : ℝ)).const_mul (2 * m))
    exact this.congr_deriv (by ring)
  rw [funext even] at d1
  have := d1.unique d2
  linarith

section rows
variable {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ}

/-- Where every unit came late: the law at the edge with the coefficients `y`, whose hazard is constant in `v`, is the best of these. -/
def LateBest (rows : ι → LineRow) (x : ι → Fin p → ℝ) (y : Fin p → ℝ) : Prop := (∀ i, (rows i).l ≠ ⊥) ∧ ∀ y', lateSum rows x (y', 0) ≤ lateSum rows x (y, 0)

/-- The slope of the log-likelihood in `b` at that law: the age of a failure, less `e^μ (s² - l²) / 2`. -/
noncomputable def lateRise (rows : ι → LineRow) (x : ι → Fin p → ℝ) (y : Fin p → ℝ) : ℝ :=
  ∑ i, (rows i).n * (didFail (rows i) * lastAge (rows i) - exp (x i ⬝ᵥ y) * ((lastAge (rows i) ^ 2 - (rows i).l.toReal ^ 2) / 2))

/-- The slope inwards along `d`. -/
noncomputable def lateInwards (rows : ι → LineRow) (x : ι → Fin p → ℝ) (y : Fin p → ℝ) (d : (Fin p → ℝ) × ℝ) : ℝ :=
  ∑ i, (rows i).n * (didFail (rows i) - exp (x i ⬝ᵥ y) * (lastAge (rows i) - (rows i).l.toReal)) * (x i ⬝ᵥ d.1) + d.2 * lateRise rows x y

lemma lateInwards_neg (y u : Fin p → ℝ) : lateInwards rows x y (-u, 0) = -lateInwards rows x y (u, 0) := by
  simp only [lateInwards, dotProduct_neg, mul_neg, Finset.sum_neg_distrib, zero_mul, add_zero]

variable (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hf : ∀ i, Followed (rows i))
include hr hsay hf

lemma late_slope (hl : ∀ i, (rows i).l ≠ ⊥) (y : Fin p → ℝ) (d : (Fin p → ℝ) × ℝ) : HasDerivAt (fun t : ℝ => lateSum rows x ((y, 0) + t • d)) (lateInwards rows x y d) 0 := by
  have each : ∀ i, HasDerivAt (fun t : ℝ => ranRow (rows i) (atRow (x i) ((y, 0) + t • d)))
      ((didFail (rows i) - exp (x i ⬝ᵥ y) * (lastAge (rows i) - (rows i).l.toReal)) * (x i ⬝ᵥ d.1) +
        d.2 * (didFail (rows i) * lastAge (rows i) - exp (x i ⬝ᵥ y) * ((lastAge (rows i) ^ 2 - (rows i).l.toReal ^ 2) / 2))) 0 := fun i => by
    obtain ⟨a, ha, has⟩ := last_real (last_facts (hr i) (hsay i) (hf i)).1 (hl i)
    set s := lastAge (rows i)
    have e : (fun t : ℝ => ranRow (rows i) (atRow (x i) ((y, 0) + t • d))) = fun t : ℝ => didFail (rows i) * ((x i ⬝ᵥ y + t * (x i ⬝ᵥ d.1)) + (t * d.2) * s) -
        exp (x i ⬝ᵥ y + t * (x i ⬝ᵥ d.1) + J a s (t * d.2)) := funext fun t => by
      simp only [ranRow, atRow, hazIn, ha, JE_coe, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, dotProduct_add, dotProduct_smul, smul_eq_mul, zero_add]; rfl
    rw [e]
    have l1 : HasDerivAt (fun t : ℝ => x i ⬝ᵥ y + t * (x i ⬝ᵥ d.1)) (x i ⬝ᵥ d.1) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (x i ⬝ᵥ d.1)).const_add (x i ⬝ᵥ y)
    have l2 : HasDerivAt (fun t : ℝ => t * d.2) d.2 0 := by simpa using (hasDerivAt_id (0 : ℝ)).mul_const d.2
    have l3 : HasDerivAt (fun t : ℝ => J a s (t * d.2)) (meanIn a s 0 * d.2) 0 := HasDerivAt.comp (h₂ := J a s) (0 : ℝ) (by rw [zero_mul]; exact (J_slopes has 0).1) l2
    have := ((l1.add (l2.mul_const s)).const_mul (didFail (rows i))).sub ((l1.add l3).exp)
    refine this.congr_deriv ?_
    simp only [Pi.add_apply, zero_mul, add_zero]
    rw [meanIn_zero has, J_zero has, exp_add, exp_log (sub_pos.2 has), ha, EReal.toReal_coe]; ring
  have := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => (each i).const_mul (rows i).n
  refine this.congr_deriv ?_
  simp only [lateInwards, lateRise, Finset.mul_sum]
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

lemma late_quotient (hl : ∀ i, (rows i).l ≠ ⊥) (y : Fin p → ℝ) (d : (Fin p → ℝ) × ℝ) :
    Tendsto (fun t : ℝ => (lateSum rows x ((y, 0) + t • d) - lateSum rows x (y, 0)) / t) (𝓝[>] 0) (𝓝 (lateInwards rows x y d)) := by
  have := (hasDerivAt_iff_tendsto_slope_zero.1 (late_slope hr hsay hf (x := x) hl y d)).mono_left (nhdsGT_le_nhdsNE 0)
  refine this.congr fun t => ?_
  simp only [zero_add, zero_smul, add_zero, smul_eq_mul]; ring

lemma late_flat {y : Fin p → ℝ} (hy : LateBest rows x y) (u : Fin p → ℝ) : lateInwards rows x y (u, 0) = 0 := by
  have le : ∀ u : Fin p → ℝ, lateInwards rows x y (u, 0) ≤ 0 := fun u => by
    refine le_of_tendsto (late_quotient hr hsay hf hy.1 y (u, 0)) ?_
    filter_upwards [self_mem_nhdsWithin] with t h2
    have e : ((y, 0) : (Fin p → ℝ) × ℝ) + t • (u, 0) = (y + t • u, 0) := by ext <;> simp
    rw [e]
    exact div_nonpos_of_nonpos_of_nonneg (sub_nonpos.2 (hy.2 _)) (le_of_lt h2)
  have a := le u
  have b := le (-u)
  rw [lateInwards_neg] at b
  linarith

lemma late_below [Nonempty ι] (hrank : LawFullRank x) (hl : ∀ i, (rows i).l ≠ ⊥) (y : Fin p → ℝ) {θ : (Fin p → ℝ) × ℝ} (hθ : θ ∈ LateGoes rows p) :
    lateSum rows x θ - lateSum rows x (y, 0) ≤ lateInwards rows x y (θ - (y, 0)) := by
  refine ge_of_tendsto (late_quotient hr hsay hf hl y _) ?_
  filter_upwards [Ioo_mem_nhdsGT (zero_lt_one' ℝ)] with t ht
  have := (late_strict hr hsay hf hrank).concaveOn.2 (show ((y, 0) : (Fin p → ℝ) × ℝ) ∈ LateGoes rows p from ⟨le_rfl, fun _ => hl⟩) hθ (sub_nonneg.2 ht.2.le) ht.1.le (sub_add_cancel 1 t)
  have e : (1 - t) • ((y, 0) : (Fin p → ℝ) × ℝ) + t • θ = (y, 0) + t • (θ - (y, 0)) := by module
  rw [e] at this
  simp only [smul_eq_mul] at this
  rw [le_div_iff₀ ht.1]; linarith

variable {o : Fin p → ℝ} (ho : ∀ i, x i ⬝ᵥ o = 1)
include ho

lemma lawLik_late {θ : (Fin p → ℝ) × ℝ} (hθ : 0 < θ.2) : lawLik smallF smallDens rows x θ = lateSum rows x (intoConstant o θ) := by
  rw [lateSum_eq hr hsay hf ho (show 0 < (intoConstant o θ).2 from hθ)]
  congr 1; simp [intoConstant, outOfConstant]

lemma late_best_coords : (∃ θ, IsBest smallF smallDens rows x θ) ↔ ∃ θ : (Fin p → ℝ) × ℝ, 0 < θ.2 ∧ ∀ θ' : (Fin p → ℝ) × ℝ, 0 < θ'.2 → lateSum rows x θ' ≤ lateSum rows x θ := by
  constructor
  · rintro ⟨θ, h0, h⟩
    refine ⟨intoConstant o θ, h0, fun θ' h' => ?_⟩
    rw [← lawLik_late hr hsay hf ho h0, lateSum_eq hr hsay hf ho h']; exact h _ h'
  · rintro ⟨θ, h0, h⟩
    refine ⟨outOfConstant o θ, h0, fun θ' h' => ?_⟩
    rw [← lateSum_eq hr hsay hf ho h0, lawLik_late hr hsay hf ho h']; exact h _ h'

omit ho in
lemma late_no_rule (ho : ∃ o, ∀ i, x i ⬝ᵥ o = 1) [Nonempty ι] (hb : ∃ θ, IsBest smallF smallDens rows x θ) : (¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0) ∧ ¬∃ γ, RuleExplains rows x γ := by
  have h1 : ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0 := fun ⟨κ, a, b⟩ => none_if_one_way small_tame.toLogConcaveLaw small_tame.strict hr hsay a b hb
  refine ⟨h1, fun ⟨γ, hγ⟩ => ?_⟩
  by_cases hex : ∃ i y, (rows i).seen = .at y
  · exact (no_limit_if_rule small_tame.toPeaked hr hγ hex).2 hb
  · -- all are running units: less of the constant
    obtain ⟨o, ho⟩ := ho
    refine h1 ⟨-o, fun i => ⟨fun _ => by rw [dotProduct_neg, ho]; norm_num, fun he => ?_⟩, Classical.arbitrary ι, by rw [dotProduct_neg, ho]; norm_num⟩
    exfalso
    have := (last_facts (hr i) (hsay i) (hf i)).2.2.2.2.1.1 he
    unfold didFail at this
    cases e : (rows i).seen with
    | «at» y => exact hex ⟨i, y, e⟩
    | within A B => rw [e] at this; simp at this

omit ho in
/-- **Theorem 11 (a)** of truncated_regressions.rst. The law is the smallest value's, each row an exact failure or a unit still running, in a window without an upper end, and the covariates have full
rank, with a constant among their mixes. There is a best answer exactly if (1) no mix of the covariates is as in Theorem 6 (b), (2) no rule explains every row, and (3) either some unit was watched
from the start (then every law at the edge adds minus infinity: `late_edge_is_the_limit`), or at the best law whose hazard is constant in `v` the slope of the log-likelihood in `b` is above 0. -/
theorem late_best_iff [Nonempty ι] (hrank : LawFullRank x) (ho : ∃ o, ∀ i, x i ⬝ᵥ o = 1) : (∃ θ, IsBest smallF smallDens rows x θ) ↔
    (¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0) ∧ (¬∃ γ, RuleExplains rows x γ) ∧ ((∃ i, (rows i).l = ⊥) ∨ ∃ y, LateBest rows x y ∧ 0 < lateRise rows x y) := by
  constructor
  · intro hb
    obtain ⟨h1, h2⟩ := late_no_rule hr hsay hf ho hb
    refine ⟨h1, h2, ?_⟩
    by_cases hall : ∃ i, (rows i).l = ⊥
    · exact Or.inl hall
    right
    push Not at hall
    obtain ⟨o, ho⟩ := ho
    obtain ⟨θb, b0, hbest⟩ := (late_best_coords hr hsay hf ho).1 hb
    have edge : ∀ y : Fin p → ℝ, ((y, 0) : (Fin p → ℝ) × ℝ) ∈ LateGoes rows p := fun y => ⟨le_rfl, fun _ => hall⟩
    -- the best law at the edge
    obtain ⟨θm, m1, m2⟩ := highest_of_levels (W := LateGoes rows p) (G := lateSum rows x) (fun _ _ h => late_upper hr hsay hf _ h) (S := {θ | θ ∈ LateGoes rows p ∧ θ.2 = 0}) (fun θ h => h.1)
      (θ1 := (0, 0)) ⟨edge 0, rfl⟩ (by
        have := (late_level_compact hr hsay hf hrank h1 h2 (lateSum rows x (0, 0))).inter_right (isClosed_eq (continuous_snd (X := Fin p → ℝ) (Y := ℝ)) (continuous_const (y := (0 : ℝ))))
        refine this.of_isClosed_subset ?_ ?_
        · have e : {θ : (Fin p → ℝ) × ℝ | θ ∈ {θ | θ ∈ LateGoes rows p ∧ θ.2 = 0} ∧ lateSum rows x (0, 0) ≤ lateSum rows x θ} =
              {θ | θ ∈ LateGoes rows p ∧ lateSum rows x (0, 0) ≤ lateSum rows x θ} ∩ {θ | θ.2 = 0} := by ext θ; simp only [mem_ofPred_eq, mem_inter_iff]; tauto
          rw [e]; exact this.isClosed
        · rintro θ ⟨⟨a, b⟩, c⟩; exact ⟨⟨a, c⟩, b⟩)
    have em : θm = (θm.1, 0) := Prod.ext rfl m1.2
    have best : LateBest rows x θm.1 := ⟨hall, fun y' => by rw [← em]; exact m2 _ ⟨edge y', rfl⟩⟩
    refine ⟨θm.1, best, ?_⟩
    by_contra hn
    have hn := not_lt.1 hn
    have k := late_below hr hsay hf hrank hall θm.1 (pos_late b0)
    have flat := late_flat hr hsay hf best (θb - (θm.1, 0)).1
    have split : lateInwards rows x θm.1 (θb - (θm.1, 0)) = (θb - (θm.1, 0)).2 * lateRise rows x θm.1 := by
      simp only [lateInwards, zero_mul, add_zero] at flat ⊢; rw [flat, zero_add]
    rw [split] at k
    have k2 : (θb - (θm.1, 0)).2 * lateRise rows x θm.1 ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by simpa using b0.le) hn
    have ne : ((θm.1, 0) : (Fin p → ℝ) × ℝ) ≠ θb := fun e => by rw [← e] at b0; exact lt_irrefl _ b0
    have mid := (late_strict hr hsay hf hrank).2 (edge θm.1) (pos_late b0) ne (one_half_pos (α := ℝ)) one_half_pos (by norm_num)
    have up := hbest ((1 / 2 : ℝ) • (θm.1, 0) + (1 / 2 : ℝ) • θb) (by simpa using b0)
    simp only [smul_eq_mul] at mid
    linarith
  · rintro ⟨h1, h2, h3⟩
    obtain ⟨o, ho⟩ := ho
    rw [late_best_coords hr hsay hf ho]
    obtain ⟨θm, m1, top⟩ := highest_of_levels (W := LateGoes rows p) (G := lateSum rows x) (fun _ _ h => late_upper hr hsay hf _ h) (S := LateGoes rows p) subset_rfl (θ1 := (0, 1)) (pos_late one_pos)
      (late_level_compact hr hsay hf hrank h1 h2 _)
    rcases m1.1.eq_or_lt with e | e
    · exfalso
      have em : θm = (θm.1, 0) := Prod.ext rfl e.symm
      rcases h3 with ⟨i, hi⟩ | ⟨y, hy, rise⟩
      · exact m1.2 e.symm i hi
      · have ge : lateSum rows x θm ≤ lateSum rows x (y, 0) := by rw [em]; exact hy.2 _
        have s := late_quotient hr hsay hf (x := x) hy.1 y ((0, 1) : (Fin p → ℝ) × ℝ)
        have flat : lateInwards rows x y (0, 1) = lateRise rows x y := by simp [lateInwards]
        rw [flat] at s
        obtain ⟨t, a, c⟩ := ((s.eventually (lt_mem_nhds rise)).and self_mem_nhdsWithin).exists
        have c : 0 < t := c
        have := top ((y, 0) + t • (0, 1)) (pos_late (by simpa using c))
        rw [lt_div_iff₀ c, zero_mul] at a
        linarith
    · exact ⟨θm, e, fun θ' h' => top θ' (pos_late h')⟩

/-- **A check of the laws at the edge**: `lateSum` at `b = 0` is the limit of the log-likelihood as `b → 0` with `y` the coefficients that have `log b` in the constant, if every unit came late; if
some was watched from the start the limit is minus infinity. -/
theorem late_edge_is_the_limit (y : Fin p → ℝ) :
    ((∀ i, (rows i).l ≠ ⊥) → Tendsto (fun b : ℝ => lawLik smallF smallDens rows x (outOfConstant o (y, b))) (𝓝[>] 0) (𝓝 (lateSum rows x (y, 0)))) ∧
      ((∃ i, (rows i).l = ⊥) → Tendsto (fun b : ℝ => lawLik smallF smallDens rows x (outOfConstant o (y, b))) (𝓝[>] 0) atBot) := by
  have e : ∀ᶠ b : ℝ in 𝓝[>] 0, lateSum rows x (y, b) = lawLik smallF smallDens rows x (outOfConstant o (y, b)) := by
    filter_upwards [self_mem_nhdsWithin] with b hb using lateSum_eq hr hsay hf ho hb
  constructor
  · intro hl
    have := (late_slope hr hsay hf (x := x) hl y (0, 1)).continuousAt.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    have e2 : ∀ t : ℝ, ((y, 0) : (Fin p → ℝ) × ℝ) + t • (0, 1) = (y, t) := fun t => by ext <;> simp
    simp only [e2] at this
    exact this.congr' e
  · rintro ⟨i, hi⟩
    refine (tendsto_atBot.2 fun Y => ?_ : Tendsto (fun b : ℝ => lateSum rows x (y, b)) (𝓝[>] 0) atBot).congr' e
    have c : Tendsto (fun q : ℝ => ((y, q) : (Fin p → ℝ) × ℝ)) (𝓝[>] 0) (𝓝 (y, 0)) := ((by fun_prop : Continuous fun q : ℝ => ((y, q) : (Fin p → ℝ) × ℝ)).tendsto 0).mono_left nhdsWithin_le_nhds
    filter_upwards [c.eventually (late_upper hr hsay hf (x := x) (y, 0) (Y := Y) fun h => absurd hi (h.2 rfl i)), self_mem_nhdsWithin] with q h1 h2
    exact (h1 (pos_late h2)).le

omit ho in
/-- **Theorem 11, an Exponential** and data of the kind (a), with the shape held at any `b > 0` (for an Exponential at 1, `v` the log age): 1 alone is the condition for a best answer. -/
theorem exponential_late_best_iff [Nonempty ι] (hrank : LawFullRank x) (ho : ∃ o, ∀ i, x i ⬝ᵥ o = 1) {b : ℝ} (hb : 0 < b) :
    (∃ k, IsBestAt smallF smallDens rows x b k) ↔ ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0 := by
  refine ⟨fun hk ⟨κ, a, c⟩ => held_none_if_one_way small_tame hr hsay a c hb hk, fun h1 => ?_⟩
  have st := (one_peak_held hr hsay hf hrank ho hb).1
  obtain ⟨o, ho⟩ := ho
  set G := fun k : Fin p → ℝ => lawLik smallF smallDens rows x (k, b) with hG
  have cont : Continuous G := continuous_iff_continuousAt.2 fun k =>
    ContinuousAt.comp (f := fun k : Fin p → ℝ => (k, b)) (lawLik_continuousAt small_tame.toLogConcaveLaw hr hb) (by fun_prop)
  have up : ∀ (k0 : Fin p → ℝ) (Y : ℝ), (k0 ∈ (univ : Set (Fin p → ℝ)) → G k0 < Y) → ∀ᶠ k in 𝓝 k0, k ∈ (univ : Set (Fin p → ℝ)) → G k < Y := fun k0 Y h =>
    (cont.continuousAt.eventually (gt_mem_nhds (h (mem_univ _)))).mono fun _ h _ => h
  have K := fun c => concave_level_compact (W := univ) (G := G) st.concaveOn (θ1 := 0) (mem_univ _) up (D := univ) isClosed_univ (fun _ _ _ _ => mem_univ _) (fun κ _ h0 => by
    have e : ∀ t : ℝ, G (0 + t • κ) = lateSum rows x (intoConstant o (0, b) + t • (κ, 0)) := fun t => by
      rw [hG]; simp only
      rw [lawLik_late hr hsay hf ho (θ := (0 + t • κ, b)) hb]
      congr 1
      ext j <;> simp [intoConstant]; ring
    simp only [e]
    refine late_falls hr hsay hf (show 0 < (intoConstant o (0, b)).2 from hb) (d := (κ, 0)) le_rfl ?_
    obtain ⟨i, hi⟩ := late_sideways hr hsay hf hrank h1 h0
    exact ⟨i, by simpa [zAt_apply] using hi⟩) c
  obtain ⟨k, -, hk⟩ := highest_of_levels up (S := univ) subset_rfl (θ1 := 0) (mem_univ _) (K _)
  exact ⟨k, fun k' => hk k' (mem_univ _)⟩

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] {V : Set E} {T : E → (Fin p → ℝ) × ℝ} {T' : (Fin p → ℝ) × ℝ → E}

omit ho in
/-- **Theorem 13** under Theorem 11 (a): with 1 and 2 of that theorem a climb goes to the best answer from any start if some unit was watched from the start, and in the other case from any start
that is better than every law at the edge. -/
theorem late_climb_arrives [Nonempty ι] (hrank : LawFullRank x) (ho : ∃ o, ∀ i, x i ⬝ᵥ o = 1) (h1 : ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0) (h2 : ¬∃ γ, RuleExplains rows x γ)
    (hT : RegressionParameters V T T') {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → E →ₗ[ℝ] E} {y : ℕ → E} (hy : IsClimb V (fun y => lawLik smallF smallDens rows x (T y)) lo hi P y) (h0 : y 0 ∈ V)
    (hstart : (∀ i, (rows i).l ≠ ⊥) → ∀ e, lateSum rows x (e, 0) < lawLik smallF smallDens rows x (T (y 0))) :
    ∃ θ, IsBest smallF smallDens rows x θ ∧ (∀ θ' : (Fin p → ℝ) × ℝ, 0 < θ'.2 → θ' ≠ θ → lawLik smallF smallDens rows x θ' < lawLik smallF smallDens rows x θ) ∧
      Tendsto y atTop (𝓝 (T' θ)) := by
  refine climb_arrives small_tame.toLogConcaveLaw small_smooth hr hT (fun θ hθ hz => one_peak_followed hr hsay hf hrank ho hθ (Or.inl hz)) hlo hy h0 ?_
  obtain ⟨o, ho⟩ := ho
  set c := lawLik smallF smallDens rows x (T (y 0)) with hc
  have K := late_level_compact hr hsay hf hrank h1 h2 c
  have pos : ∀ θ ∈ {θ | θ ∈ LateGoes rows p ∧ c ≤ lateSum rows x θ}, 0 < θ.2 := fun θ hθ => by
    refine lt_of_le_of_ne hθ.1.1 fun e => ?_
    have em : θ = (θ.1, 0) := Prod.ext rfl e.symm
    have := hstart (hθ.1.2 e.symm) θ.1
    rw [← em] at this
    exact absurd hθ.2 (not_le.2 this)
  have im : {θ : (Fin p → ℝ) × ℝ | 0 < θ.2 ∧ c ≤ lawLik smallF smallDens rows x θ} = outOfConstant o '' {θ | θ ∈ LateGoes rows p ∧ c ≤ lateSum rows x θ} := by
    ext θ
    constructor
    · rintro ⟨a, b⟩
      exact ⟨intoConstant o θ, ⟨pos_late a, by rw [← lawLik_late hr hsay hf ho a]; exact b⟩, by simp [intoConstant, outOfConstant]⟩
    · rintro ⟨q, hq, rfl⟩
      exact ⟨pos q hq, by rw [← lateSum_eq hr hsay hf ho (pos q hq)]; exact hq.2⟩
  rw [im]
  refine K.image_of_continuousOn fun θ hθ => ContinuousAt.continuousWithinAt ?_
  unfold outOfConstant
  exact (continuousAt_fst.sub ((continuousAt_snd.log (pos θ hθ).ne').smul continuousAt_const)).prodMk continuousAt_snd

end rows

#print axioms late_best_iff
#print axioms late_edge_is_the_limit
#print axioms exponential_late_best_iff
#print axioms late_climb_arrives

end Surpyval.TruncatedRegressions
