import SurpyvalProofs.RidgeConcave

/-!
# General lemmas: the best answer

Nothing here is a statement of a page. These are the steps that most pages take, for any function, so that a file about one
family has only to give its own slopes and limits.

* **Concave.** `concaveOn_of_derivs`, `strictConcaveOn_of_derivs`: from the second derivative;
  `concaveOn_of_lines`, `strictConcaveOn_of_lines`: the same for any number of numbers, line by line. `highest_of_flat`: a flat place
  of a concave function is a highest one. `highest_unique`. `highest_of_top`, `highest_of_peak`: no peak but the best.
* **There is a best answer.** `exists_highest_of_bounded`: the places as high as one given place are in a compact part.
  `exists_highest_line`, `exists_highest_pos`, `exists_highest_Ioo`: the function falls to `-∞` at both ends.
* **One crossing.** `one_root_of_anti`, `risesFalls_of_slope`, `highest_iff_slope`: a slope that crosses zero once, downwards.
* **Change of parameters.** `highest_comp`, `isPeakOf_comp`, `isTopOf_comp`, and `highest_exp`, `isPeakOf_exp` for a parameter
  and its log.
* **Coercive.** `tendsto_add_atBot_of_le`, `sum_tendsto_atBot`: one term that falls to `-∞` takes a sum with it when the other
  terms are bounded above.
-/

open Set Filter Topology Real

namespace Surpyval.GeneralBest

/-! ## Concave functions of one number -/

section Derivs

variable {D : Set ℝ} {f f' f'' : ℝ → ℝ}

/-- A function whose second derivative is nowhere above zero is concave. -/
lemma concaveOn_of_derivs (hD : Convex ℝ D)
    (h : ∀ t ∈ D, HasDerivAt f (f' t) t ∧ HasDerivAt f' (f'' t) t ∧ f'' t ≤ 0) : ConcaveOn ℝ D f := by
  have ha : AntitoneOn f' D := by
    apply antitoneOn_of_deriv_nonpos hD
    · exact fun t ht => (h t ht).2.1.continuousAt.continuousWithinAt
    · exact fun t ht => (h t (interior_subset ht)).2.1.differentiableAt.differentiableWithinAt
    · intro t ht
      rw [(h t (interior_subset ht)).2.1.deriv]; exact (h t (interior_subset ht)).2.2
  apply AntitoneOn.concaveOn_of_deriv hD
  · exact fun t ht => (h t ht).1.continuousAt.continuousWithinAt
  · exact fun t ht => (h t (interior_subset ht)).1.differentiableAt.differentiableWithinAt
  · intro a har b hbr hab
    rw [(h a (interior_subset har)).1.deriv, (h b (interior_subset hbr)).1.deriv]
    exact ha (interior_subset har) (interior_subset hbr) hab

/-- A function whose second derivative is below zero is strictly concave. -/
lemma strictConcaveOn_of_derivs (hD : Convex ℝ D)
    (h : ∀ t ∈ D, HasDerivAt f (f' t) t ∧ HasDerivAt f' (f'' t) t ∧ f'' t < 0) : StrictConcaveOn ℝ D f := by
  have ha : StrictAntiOn f' D := by
    apply strictAntiOn_of_deriv_neg hD
    · exact fun t ht => (h t ht).2.1.continuousAt.continuousWithinAt
    · intro t ht
      rw [(h t (interior_subset ht)).2.1.deriv]; exact (h t (interior_subset ht)).2.2
  apply StrictAntiOn.strictConcaveOn_of_deriv hD
  · exact fun t ht => (h t ht).1.continuousAt.continuousWithinAt
  · intro a har b hbr hab
    rw [(h a (interior_subset har)).1.deriv, (h b (interior_subset hbr)).1.deriv]
    exact ha (interior_subset har) (interior_subset hbr) hab

end Derivs

/-! ## Concave functions of any number of numbers -/

section Concave

variable {E : Type*} [AddCommGroup E] [Module ℝ E] {J : Set E} {f : E → ℝ} {x y : E}

/-- Along the line from `x` to `y`, a concave function lies below its tangent: with the slope `m` at `x` in that direction,
`f y ≤ f x + m`. -/
lemma le_tangent (hf : ConcaveOn ℝ J f) (hx : x ∈ J) (hy : y ∈ J) {m : ℝ}
    (hm : HasDerivAt (fun t : ℝ => f (x + t • (y - x))) m 0) : f y ≤ f x + m := by
  have hslope : Tendsto (fun t : ℝ => t⁻¹ * (f (x + t • (y - x)) - f x)) (𝓝[>] 0) (𝓝 m) := by
    have := (hasDerivAt_iff_tendsto_slope_zero.1 hm).mono_left (nhdsGT_le_nhdsNE 0)
    simpa using this
  have hev : ∀ᶠ t : ℝ in 𝓝[>] 0, f y - f x ≤ t⁻¹ * (f (x + t • (y - x)) - f x) := by
    filter_upwards [Ioo_mem_nhdsGT (zero_lt_one' ℝ)] with t ht
    have h1 := hf.2 hx hy (by linarith [ht.2] : (0 : ℝ) ≤ 1 - t) ht.1.le (by ring)
    have h2 : (1 - t) • x + t • y = x + t • (y - x) := by rw [smul_sub, sub_smul, one_smul]; abel
    rw [h2, smul_eq_mul, smul_eq_mul] at h1
    rw [le_inv_mul_iff₀ ht.1]; nlinarith
  linarith [ge_of_tendsto hslope hev]

/-- A flat place of a concave function is a highest one. "Flat" is asked for along each line only. -/
lemma highest_of_flat (hf : ConcaveOn ℝ J f) (hx : x ∈ J)
    (h0 : ∀ y ∈ J, HasDerivAt (fun t : ℝ => f (x + t • (y - x))) 0 0) : Highest f J x :=
  ⟨hx, fun y hy => by simpa using le_tangent hf hx hy (h0 y hy)⟩

/-- A strictly concave function has one highest place at most. -/
lemma highest_unique (hf : StrictConcaveOn ℝ J f) (hx : Highest f J x) (hy : Highest f J y) : x = y :=
  hf.eq_of_isMaxOn hx.2 hy.2 hx.1 hy.1

/-- Another place is strictly lower. -/
lemma highest_lt (hf : StrictConcaveOn ℝ J f) (hx : Highest f J x) (hy : y ∈ J) (hne : y ≠ x) : f y < f x := by
  refine lt_of_le_of_ne (hx.2 y hy) fun he => hne ?_
  exact highest_unique hf ⟨hy, fun z hz => by rw [he]; exact hx.2 z hz⟩ hx

/-- A function is concave if it is concave along each line, seen from its slopes: `d1`, `d2` are the first and the second one on
the way from `x` to `y`. -/
lemma concaveOn_of_lines (hJ : Convex ℝ J)
    (h : ∀ x ∈ J, ∀ y ∈ J, ∃ d1 d2 : ℝ → ℝ, ∀ t ∈ Icc (0 : ℝ) 1,
      HasDerivAt (fun t : ℝ => f (x + t • (y - x))) (d1 t) t ∧ HasDerivAt d1 (d2 t) t ∧ d2 t ≤ 0) : ConcaveOn ℝ J f := by
  refine ⟨hJ, fun x hx y hy a b ha hb hab => ?_⟩
  obtain ⟨d1, d2, hd⟩ := h x hx y hy
  have := (concaveOn_of_derivs (convex_Icc (0 : ℝ) 1) hd).2 (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) ha hb hab
  have e : x + (a • (0 : ℝ) + b • (1 : ℝ)) • (y - x) = a • x + b • y := by
    obtain rfl : a = 1 - b := by linarith
    simp only [smul_eq_mul, mul_zero, mul_one, zero_add, smul_sub, sub_smul, one_smul]; abel
  beta_reduce at this; rw [e] at this; simpa using this

/-- The same, strictly. -/
lemma strictConcaveOn_of_lines (hJ : Convex ℝ J)
    (h : ∀ x ∈ J, ∀ y ∈ J, x ≠ y → ∃ d1 d2 : ℝ → ℝ, ∀ t ∈ Icc (0 : ℝ) 1,
      HasDerivAt (fun t : ℝ => f (x + t • (y - x))) (d1 t) t ∧ HasDerivAt d1 (d2 t) t ∧ d2 t < 0) : StrictConcaveOn ℝ J f := by
  refine ⟨hJ, fun x hx y hy hne a b ha hb hab => ?_⟩
  obtain ⟨d1, d2, hd⟩ := h x hx y hy hne
  have := (strictConcaveOn_of_derivs (convex_Icc (0 : ℝ) 1) hd).2 (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one)
    zero_ne_one ha hb hab
  have e : x + (a • (0 : ℝ) + b • (1 : ℝ)) • (y - x) = a • x + b • y := by
    obtain rfl : a = 1 - b := by linarith
    simp only [smul_eq_mul, mul_zero, mul_one, zero_add, smul_sub, sub_smul, one_smul]; abel
  beta_reduce at this; rw [e] at this; simpa using this

variable [TopologicalSpace E] [IsTopologicalAddGroup E] [ContinuousSMul ℝ E]

/-- A top of a concave function is a highest place: nothing better elsewhere. -/
lemma highest_of_top (hf : ConcaveOn ℝ J f) (hx : IsTopOf f J x) : Highest f J x := by
  refine ⟨hx.1, fun y hy => ?_⟩
  have hc : Tendsto (fun t : ℝ => x + t • (y - x)) (𝓝[>] 0) (𝓝 x) := by
    have : Continuous fun t : ℝ => x + t • (y - x) := by fun_prop
    simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
  obtain ⟨t, ht, ht01⟩ := ((hc.eventually hx.2).and (Ioo_mem_nhdsGT (zero_lt_one' ℝ))).exists
  have h2 : (1 - t) • x + t • y = x + t • (y - x) := by rw [smul_sub, sub_smul, one_smul]; abel
  have hin := hf.1 hx.1 hy (by linarith [ht01.2] : (0 : ℝ) ≤ 1 - t) ht01.1.le (by ring)
  have h1 := hf.2 hx.1 hy (by linarith [ht01.2] : (0 : ℝ) ≤ 1 - t) ht01.1.le (by ring)
  rw [h2] at hin h1
  have h3 := ht hin
  rw [smul_eq_mul, smul_eq_mul] at h1
  linarith [le_of_mul_le_mul_left (by linarith : t * f y ≤ t * f x) ht01.1]

/-- A peak of a concave function is a highest place. -/
lemma highest_of_peak (hf : ConcaveOn ℝ J f) (hx : IsPeakOf f J x) : Highest f J x := highest_of_top hf hx.isTop

end Concave

/-! ## There is a highest place -/

section Exists

variable {X : Type*} [TopologicalSpace X] {J : Set X} {f : X → ℝ}

/-- If the places of `J` that are as high as the place `x₀` lie in a compact part of `J`, there is a highest place. -/
lemma exists_highest_of_bounded {K : Set X} (hK : IsCompact K) (hKJ : K ⊆ J) (hc : ContinuousOn f K) {x₀ : X}
    (hx₀ : x₀ ∈ J) (h : ∀ x ∈ J, f x₀ ≤ f x → x ∈ K) : ∃ x, Highest f J x := by
  obtain ⟨x, hx, hm⟩ := hK.exists_isMaxOn ⟨x₀, h x₀ hx₀ le_rfl⟩ hc
  refine ⟨x, hKJ hx, fun y hy => ?_⟩
  rcases le_total (f x₀) (f y) with h1 | h1
  · exact hm (h y hy h1)
  · exact h1.trans (hm (h x₀ hx₀ le_rfl))

/-- A continuous function on the open interval from `a` to `b` that falls to `-∞` at both ends has a highest place. -/
lemma exists_highest_Ioo {f : ℝ → ℝ} {a b : ℝ} (hab : a < b) (hc : ContinuousOn f (Ioo a b))
    (h0 : Tendsto f (𝓝[>] a) atBot) (h1 : Tendsto f (𝓝[<] b) atBot) : ∃ x, Highest f (Ioo a b) x := by
  obtain ⟨m, hm⟩ := exists_between hab
  obtain ⟨u, hu, hu'⟩ := (mem_nhdsGT_iff_exists_Ioo_subset).1 (h0.eventually (eventually_lt_atBot (f m)))
  obtain ⟨v, hv, hv'⟩ := (mem_nhdsLT_iff_exists_Ioo_subset).1 (h1.eventually (eventually_lt_atBot (f m)))
  refine exists_highest_of_bounded (K := Icc u v) isCompact_Icc (fun x hx => ⟨lt_of_lt_of_le hu hx.1, lt_of_le_of_lt hx.2 hv⟩)
    (hc.mono fun x hx => ⟨lt_of_lt_of_le hu hx.1, lt_of_le_of_lt hx.2 hv⟩) (x₀ := m) hm fun x hx hle => ?_
  constructor <;> by_contra hlt
  · exact absurd hle (not_le.2 (hu' ⟨hx.1, not_le.1 hlt⟩))
  · exact absurd hle (not_le.2 (hv' ⟨not_le.1 hlt, hx.2⟩))

/-- The same on the numbers above `a`. -/
lemma exists_highest_Ioi {f : ℝ → ℝ} {a : ℝ} (hc : ContinuousOn f (Ioi a))
    (h0 : Tendsto f (𝓝[>] a) atBot) (h1 : Tendsto f atTop atBot) : ∃ x, Highest f (Ioi a) x := by
  have hm : a < a + 1 := by linarith
  obtain ⟨u, hu, hu'⟩ := (mem_nhdsGT_iff_exists_Ioo_subset).1 (h0.eventually (eventually_lt_atBot (f (a + 1))))
  obtain ⟨v, hv⟩ := eventually_atTop.1 (h1.eventually (eventually_lt_atBot (f (a + 1))))
  refine exists_highest_of_bounded (K := Icc u v) isCompact_Icc (fun x hx => lt_of_lt_of_le hu hx.1)
    (hc.mono fun x hx => lt_of_lt_of_le hu hx.1) (x₀ := a + 1) hm fun x hx hle => ?_
  constructor <;> by_contra hlt
  · exact absurd hle (not_le.2 (hu' ⟨hx, not_le.1 hlt⟩))
  · exact absurd hle (not_le.2 (hv x (not_le.1 hlt).le))

/-- The same on the numbers above 0: for a scale, a shape or a rate. -/
lemma exists_highest_pos {f : ℝ → ℝ} (hc : ContinuousOn f (Ioi 0))
    (h0 : Tendsto f (𝓝[>] 0) atBot) (h1 : Tendsto f atTop atBot) : ∃ x, Highest f (Ioi 0) x := exists_highest_Ioi hc h0 h1

/-- The same on all numbers. -/
lemma exists_highest_line {f : ℝ → ℝ} (hc : Continuous f) (h0 : Tendsto f atBot atBot) (h1 : Tendsto f atTop atBot) :
    ∃ x, Highest f univ x := by
  obtain ⟨u, hu⟩ := eventually_atBot.1 (h0.eventually (eventually_lt_atBot (f 0)))
  obtain ⟨v, hv⟩ := eventually_atTop.1 (h1.eventually (eventually_lt_atBot (f 0)))
  refine exists_highest_of_bounded (K := Icc u v) isCompact_Icc (subset_univ _) hc.continuousOn (x₀ := 0) (mem_univ _)
    fun x _ hle => ?_
  constructor <;> by_contra hlt
  · exact absurd hle (not_le.2 (hu x (not_le.1 hlt).le))
  · exact absurd hle (not_le.2 (hv x (not_le.1 hlt).le))

/-- The same for any number of numbers (`cocompact` is "far out in any direction"). -/
lemma exists_highest_far {f : X → ℝ} [Nonempty X] (hc : Continuous f) (h : Tendsto f (cocompact X) atBot) :
    ∃ x, Highest f univ x := by
  obtain ⟨x, hx⟩ := hc.exists_forall_ge h
  exact ⟨x, mem_univ _, fun y _ => hx y⟩

end Exists

/-! ## A slope that crosses zero once -/

section Slope

variable {J : Set ℝ} {f g : ℝ → ℝ} {a : ℝ}

/-- A continuous function that falls strictly on an interval, above zero at one place and below it at another, is zero at one
place exactly. -/
lemma one_root_of_anti (hJ : J.OrdConnected) (hc : ContinuousOn g J) (hg : StrictAntiOn g J)
    (h0 : ∃ x ∈ J, 0 < g x) (h1 : ∃ x ∈ J, g x < 0) : ∃! x, x ∈ J ∧ g x = 0 := by
  obtain ⟨u, hu, hu0⟩ := h0
  obtain ⟨v, hv, hv0⟩ := h1
  have huv : u < v := by
    by_contra hn
    rcases eq_or_lt_of_le (not_lt.1 hn) with he | hl
    · rw [he] at hv0; linarith
    · linarith [hg hv hu hl]
  have hsub : Icc u v ⊆ J := hJ.out hu hv
  obtain ⟨x, hx, hx0⟩ := intermediate_value_Icc' huv.le (hc.mono hsub) ⟨hv0.le, hu0.le⟩
  exact ⟨x, ⟨hsub hx, hx0⟩, fun y hy => hg.injOn hy.1 (hsub hx) (by rw [hy.2, hx0])⟩

/-- With a slope above zero before `a` and below it after `a`, `f` rises strictly up to `a` and falls strictly from there on.
(The slope need not fall all the way.) -/
lemma risesFalls_of_slope (hJ : Convex ℝ J) (ha : a ∈ J) (hd : ∀ x ∈ J, HasDerivAt f (g x) x)
    (h0 : ∀ x ∈ J, x < a → 0 < g x) (h1 : ∀ x ∈ J, a < x → g x < 0) : RisesFalls f J a := by
  have hcont : ContinuousOn f J := fun x hx => (hd x hx).continuousAt.continuousWithinAt
  refine ⟨ha, ?_, ?_⟩
  · apply strictMonoOn_of_deriv_pos (hJ.inter (convex_Iic a)) (hcont.mono inter_subset_left)
    intro x hx
    rw [interior_inter, interior_Iic] at hx
    rw [(hd x (interior_subset hx.1)).deriv]; exact h0 x (interior_subset hx.1) hx.2
  · apply strictAntiOn_of_deriv_neg (hJ.inter (convex_Ici a)) (hcont.mono inter_subset_left)
    intro x hx
    rw [interior_inter, interior_Ici] at hx
    rw [(hd x (interior_subset hx.1)).deriv]; exact h1 x (interior_subset hx.1) hx.2

/-- A function that rises strictly to `a` and falls strictly after it has its one highest place, its one peak and its one top
at `a`. -/
lemma risesFalls_highest (h : RisesFalls f J a) {x : ℝ} : Highest f J x ↔ x = a := by
  constructor
  · intro hx
    by_contra hne
    exact absurd (hx.2 a h.1) (not_le.2 (h.lt hx.1 hne))
  · rintro rfl; exact ⟨h.1, fun y hy => h.le hy⟩

lemma risesFalls_top (hJ : J.OrdConnected) (h : RisesFalls f J a) {x : ℝ} : IsTopOf f J x ↔ x = a := by
  constructor
  · intro hx
    rcases lt_trichotomy x a with hlt | he | hgt
    · exfalso
      have : ∀ᶠ y in 𝓝[>] x, y ∈ Ioo x a := Ioo_mem_nhdsGT hlt
      obtain ⟨y, hy, hy'⟩ := (this.and (hx.2.filter_mono nhdsWithin_le_nhds)).exists
      have hyJ : y ∈ J := hJ.out hx.1 h.1 ⟨hy.1.le, hy.2.le⟩
      exact absurd (hy' hyJ) (not_le.2 (h.2.1 ⟨hx.1, hlt.le⟩ ⟨hyJ, hy.2.le⟩ hy.1))
    · exact he
    · exfalso
      have : ∀ᶠ y in 𝓝[<] x, y ∈ Ioo a x := Ioo_mem_nhdsLT hgt
      obtain ⟨y, hy, hy'⟩ := (this.and (hx.2.filter_mono nhdsWithin_le_nhds)).exists
      have hyJ : y ∈ J := hJ.out h.1 hx.1 ⟨hy.1.le, hy.2.le⟩
      exact absurd (hy' hyJ) (not_le.2 (h.2.2 ⟨hyJ, hy.1.le⟩ ⟨hx.1, hgt.le⟩ hy.2))
  · rintro rfl; exact ⟨h.1, Eventually.of_forall fun y hy => h.le hy⟩

/-- For a strictly concave function with the slope `g` on an open interval, the highest place is where the slope is zero. -/
lemma highest_iff_slope (hJ : IsOpen J) (hf : StrictConcaveOn ℝ J f) (hd : ∀ x ∈ J, HasDerivAt f (g x) x) {x : ℝ}
    (hx : x ∈ J) : Highest f J x ↔ g x = 0 := by
  constructor
  · intro h
    have : IsLocalMax f x := by filter_upwards [hJ.mem_nhds hx] with y hy using h.2 y hy
    exact this.hasDerivAt_eq_zero (hd x hx)
  · intro h0
    refine highest_of_flat hf.concaveOn hx fun y _ => ?_
    have h1 : HasDerivAt (fun t : ℝ => x + t • (y - x)) (y - x) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (y - x)).const_add x
    have h2 : HasDerivAt f (g x) (x + (0 : ℝ) • (y - x)) := by simpa using hd x hx
    have h3 := h2.comp (0 : ℝ) h1
    rwa [h0, zero_mul] at h3

end Slope

/-! ## Change of parameters -/

section Change

variable {X Y : Type*} {f : Y → ℝ} {J : Set Y} {φ : X → Y} {I : Set X}

/-- The highest places of `f` in other parameters: `φ` takes `I` onto `J`. (It need not be one to one.) -/
lemma highest_comp (hφ : φ '' I = J) {x : X} (hx : x ∈ I) : Highest (f ∘ φ) I x ↔ Highest f J (φ x) := by
  subst hφ
  constructor
  · rintro ⟨_, h⟩
    refine ⟨mem_image_of_mem φ hx, ?_⟩
    rintro _ ⟨y, hy, rfl⟩; exact h y hy
  · rintro ⟨_, h⟩; exact ⟨hx, fun y hy => h _ (mem_image_of_mem φ hy)⟩

variable [TopologicalSpace X] [TopologicalSpace Y]

/-- The tops of `f` in other parameters. -/
lemma isTopOf_comp (e : OpenPartialHomeomorph X Y) {x : X} (hx : x ∈ e.source) :
    IsTopOf (f ∘ e) e.source x ↔ IsTopOf f e.target (e x) := by
  constructor
  · rintro ⟨_, h⟩
    refine ⟨e.map_source hx, ?_⟩
    rw [← e.symm_map_nhds_eq hx, eventually_map] at h
    filter_upwards [h] with y hy hyt
    simpa [e.right_inv hyt] using hy (e.map_target hyt)
  · rintro ⟨_, h⟩
    refine ⟨hx, ?_⟩
    filter_upwards [(e.continuousAt hx).eventually h] with y hy hys
    exact hy (e.map_source hys)

/-- The peaks of `f` in other parameters. -/
lemma isPeakOf_comp (e : OpenPartialHomeomorph X Y) {x : X} (hx : x ∈ e.source) :
    IsPeakOf (f ∘ e) e.source x ↔ IsPeakOf f e.target (e x) := by
  constructor
  · rintro ⟨_, h⟩
    refine ⟨e.map_source hx, ?_⟩
    rw [← e.symm_map_nhds_eq hx, eventually_map] at h
    filter_upwards [h] with y hy hyt hne
    have := hy (e.map_target hyt) fun he => hne (by rw [← he, e.right_inv hyt])
    simpa [e.right_inv hyt] using this
  · rintro ⟨_, h⟩
    refine ⟨hx, ?_⟩
    filter_upwards [(e.continuousAt hx).eventually h] with y hy hys hne
    exact hy (e.map_source hys) fun he => hne (e.injOn hys hx he)

/-- For a parameter above 0 and its log. -/
lemma highest_exp {f : ℝ → ℝ} {s : ℝ} : Highest (fun u => f (exp u)) univ s ↔ Highest f (Ioi 0) (exp s) :=
  highest_comp (f := f) (φ := exp) (by rw [image_univ, range_exp]) (mem_univ s)

lemma isTopOf_exp {f : ℝ → ℝ} {s : ℝ} : IsTopOf (fun u => f (exp u)) univ s ↔ IsTopOf f (Ioi 0) (exp s) :=
  isTopOf_comp (f := f) expPartialHomeomorph (mem_univ s)

lemma isPeakOf_exp {f : ℝ → ℝ} {s : ℝ} : IsPeakOf (fun u => f (exp u)) univ s ↔ IsPeakOf f (Ioi 0) (exp s) :=
  isPeakOf_comp (f := f) expPartialHomeomorph (mem_univ s)

/-- Two parameters, the first above 0 and taken as its log, the second any number: `(log b, k)` for `(b, k)`. -/
lemma isPeakOf_exp_fst {f : ℝ × Y → ℝ} {s : ℝ} {k : Y} :
    IsPeakOf (fun u : ℝ × Y => f (exp u.1, u.2)) univ (s, k) ↔ IsPeakOf f (Ioi 0 ×ˢ univ) (exp s, k) := by
  have := isPeakOf_comp (f := f) (expPartialHomeomorph.prod (OpenPartialHomeomorph.refl Y)) (x := (s, k)) (by simp)
  simpa [Function.comp_def] using this

/-- Two parameters, both above 0 and taken as their logs. -/
lemma isPeakOf_exp_both {f : ℝ × ℝ → ℝ} {s t : ℝ} :
    IsPeakOf (fun u : ℝ × ℝ => f (exp u.1, exp u.2)) univ (s, t) ↔ IsPeakOf f (Ioi 0 ×ˢ Ioi 0) (exp s, exp t) := by
  have := isPeakOf_comp (f := f) (expPartialHomeomorph.prod expPartialHomeomorph) (x := (s, t)) (by simp)
  simpa [Function.comp_def] using this

end Change

/-! ## One term that falls takes the sum with it -/

section Coercive

variable {X : Type*} {l : Filter X}

/-- A term that falls to `-∞`, and another that is bounded above. -/
lemma tendsto_add_atBot_of_le {f g : X → ℝ} {C : ℝ} (hf : Tendsto f l atBot) (hg : ∀ᶠ x in l, g x ≤ C) :
    Tendsto (fun x => f x + g x) l atBot := tendsto_atBot_add_right_of_ge' l C hf hg

/-- A sum of terms bounded above, one of which falls to `-∞`, falls to `-∞`: one row is enough. -/
lemma sum_tendsto_atBot {ι : Type*} (s : Finset ι) {f : ι → X → ℝ} {C : ι → ℝ} (hC : ∀ i ∈ s, ∀ᶠ x in l, f i x ≤ C i)
    {j : ι} (hj : j ∈ s) (hf : Tendsto (f j) l atBot) : Tendsto (fun x => ∑ i ∈ s, f i x) l atBot := by
  classical
  have h1 : ∀ᶠ x in l, ∑ i ∈ s.erase j, f i x ≤ ∑ i ∈ s.erase j, C i := by
    have : ∀ᶠ x in l, ∀ i ∈ s.erase j, f i x ≤ C i :=
      (Finset.eventually_all _).2 fun i hi => hC i (Finset.mem_of_mem_erase hi)
    filter_upwards [this] with x hx using Finset.sum_le_sum hx
  refine (tendsto_add_atBot_of_le hf h1).congr fun x => ?_
  exact Finset.add_sum_erase s (fun i => f i x) hj

end Coercive

end Surpyval.GeneralBest
