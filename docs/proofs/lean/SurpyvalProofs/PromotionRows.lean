import SurpyvalProofs.PromotionHazard
import SurpyvalProofs.LimitedShareFamiliesMore

/-!
# PromotionTime: the rows, the likelihood, and one peak

Theorem 21 of `docs/proofs/counts.rst`. A unit lives longer than `x` with the chance `e^(-θ F₀(x))`: a share `e^(-θ)` never fails. `F₀` is a law on the ages above 0 with the density `dens m`, `m` its parameters. For a family of `LimitedShareFamilies.lean` (an exponential family) the log of the hazard `θ f₀` is linear in `log θ` less a function of `m`, and the natural parameters of `m`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.PromotionRows

open PromotionHazard LimitedShareOnePeak LimitedShareOwn

/-- A failure at the age `x`, or a unit still running at `x`, under watch from the age `e` on, with the weight `n`. -/
structure PRow where
  x : ℝ
  e : ℝ
  n : ℝ
  failed : Bool

def PRow.Legal (r : PRow) : Prop := 0 ≤ r.e ∧ r.e < r.x ∧ 0 < r.n

/-- `F₀(x)`. -/
noncomputable def chanceBy (f : ℝ → ℝ) (x : ℝ) : ℝ := ∫ u in Ioc 0 x, f u

/-- The log-likelihood of SurPyval's `PromotionTime`: the survival is `e^(-θ F₀)`, its density `θ f₀ e^(-θ F₀)`, and each row is given that the unit lived to its age of entry. -/
noncomputable def promoLik (rows : List PRow) (θ : ℝ) (f : ℝ → ℝ) : ℝ :=
  (rows.map fun r => r.n * (log ((if r.failed then θ * f r.x else 1) * exp (-(θ * chanceBy f r.x))) - log (exp (-(θ * chanceBy f r.e))))).sum

/-- The weight under watch at each age, and the failures. -/
noncomputable def seenOf (rows : List PRow) : Watched where
  W u := (rows.map fun r => (Ioc r.e r.x).indicator (fun _ => r.n) u).sum
  fails := (rows.filter fun r => r.failed).map fun r => (r.x, r.n)

variable {rows : List PRow}

lemma seen_good (h : ∀ r ∈ rows, r.Legal) : (seenOf rows).Good := by
  refine ⟨?_, fun u => ?_, fun f hf => ?_⟩
  · unfold seenOf; simp only
    clear h
    induction rows with
    | nil => simp
    | cons r rows ih => simp only [List.map_cons, List.sum_cons]; exact (measurable_const.indicator measurableSet_Ioc).add ih
  · refine List.sum_nonneg fun y hy => ?_
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hy
    exact indicator_nonneg (fun _ _ => (h r hr).2.2.le) _
  · obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hf
    have := h r (List.mem_filter.mp hr).1
    exact ⟨this.1.trans_lt this.2.1, this.2.2⟩

/-- While a unit is under watch the weight is above 0. -/
lemma seen_pos (h : ∀ r ∈ rows, r.Legal) {r : PRow} (hr : r ∈ rows) {u : ℝ} (hu : u ∈ Ioc r.e r.x) : 0 < (seenOf rows).W u := by
  have : (Ioc r.e r.x).indicator (fun _ => r.n) u ≤ (seenOf rows).W u := List.single_le_sum (fun y hy => by
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hy
    exact indicator_nonneg (fun _ _ => (h s hs).2.2.le) _) _ (List.mem_map_of_mem (f := fun r : PRow => (Ioc r.e r.x).indicator (fun _ => r.n) u) hr)
  rw [indicator_of_mem hu] at this
  exact (h r hr).2.2.trans_le this

/-- The integral over the ages with the weight under watch is the sum of the integrals over the units. -/
lemma seen_integral (h : ∀ r ∈ rows, r.Legal) {f : ℝ → ℝ} (hf : ∀ r ∈ rows, IntegrableOn f (Ioc r.e r.x)) :
    IntegrableOn (fun u => (seenOf rows).W u * f u) (Ioi 0) ∧ ∫ u in Ioi (0 : ℝ), (seenOf rows).W u * f u = (rows.map fun r => r.n * ∫ u in Ioc r.e r.x, f u).sum := by
  unfold seenOf; simp only
  induction rows with
  | nil => simp
  | cons r rows ih =>
    obtain ⟨i1, e1⟩ := ih (fun s hs => h s (List.mem_cons_of_mem _ hs)) fun s hs => hf s (List.mem_cons_of_mem _ hs)
    have hr := h r List.mem_cons_self
    have hsub : Ioc r.e r.x ⊆ Ioi 0 := fun u hu => hr.1.trans_lt hu.1
    have e : (fun u => (Ioc r.e r.x).indicator (fun _ => r.n) u * f u) = (Ioc r.e r.x).indicator fun u => r.n * f u := by
      funext u; by_cases hu : u ∈ Ioc r.e r.x <;> simp [hu]
    have i2 : IntegrableOn (fun u => (Ioc r.e r.x).indicator (fun _ => r.n) u * f u) (Ioi 0) := by
      have i3 : IntegrableOn (fun u => r.n * f u) (Ioc r.e r.x) := (hf r List.mem_cons_self).const_mul r.n
      rw [e]; exact (i3.integrable_indicator measurableSet_Ioc).integrableOn
    simp only [List.map_cons, List.sum_cons, add_mul]
    refine ⟨i2.add i1, ?_⟩
    rw [integral_add i2 i1, e1, e, setIntegral_indicator measurableSet_Ioc, inter_eq_self_of_subset_right hsub, integral_const_mul]

/-! ## From an exponential family -/

variable {κ M : Type} [Fintype κ] [TopologicalSpace M]

/-- The hazards `θ f₀` of an exponential family on the ages above 0: the first number is free, the others are the natural parameters. -/
noncomputable def hazOf (F : ExpFam κ) (hX : F.X = Ioi 0) : Haz (Option κ) where
  T u o := match o with
    | none => 1
    | some i => F.T u i
  h u := log (F.k u)
  cont_T := continuousOn_pi.mpr fun o => by
    cases o with
    | none => exact continuousOn_const
    | some i => have := continuousOn_pi.mp F.cont_T i; rwa [hX] at this
  cont_h := by have := F.cont_k.log fun x hx => (F.pos x hx).ne'; rwa [hX] at this

/-- The numbers `(k, θ)` of a member. -/
noncomputable def numbers (F : ExpFam κ) (nat : M → κ → ℝ) (q : ℝ × M) : Option κ → ℝ
  | none => log q.1 - F.A (nat q.2)
  | some i => nat q.2 i

/-- The numbers that are those of members. -/
def natural (F : ExpFam κ) : Set (Option κ → ℝ) := {t | (fun i => t (some i)) ∈ F.Ω}

lemma natural_convex (F : ExpFam κ) : Convex ℝ (natural F) := fun _ hs _ ht _ _ ha hb hab => F.convex hs ht ha hb hab
lemma natural_open (F : ExpFam κ) : IsOpen (natural F) := F.open_Ω.preimage (continuous_pi fun i => continuous_apply (some i))

variable {F : ExpFam κ} {hX : F.X = Ioi 0}

lemma haz_exp {t : Option κ → ℝ} {u : ℝ} (hu : 0 < u) : exp ((hazOf F hX).v t u) = exp (t none) * F.raw (fun i => t (some i)) u := by
  have hu' : u ∈ F.X := by rw [hX]; exact hu
  have e : (hazOf F hX).v t u = t none + ∑ i, t (some i) * F.T u i + log (F.k u) := by
    unfold Haz.v dot; rw [Fintype.sum_option]; simp only [hazOf, mul_one]
  rw [e, exp_add, exp_add, exp_log (F.pos u hu')]; unfold ExpFam.raw; ring

lemma natural_fin (h : ∀ r ∈ rows, r.Legal) {t : Option κ → ℝ} (ht : t ∈ natural F) : Finite' (hazOf F hX) (seenOf rows) t := by
  have hi : IntegrableOn (fun u => exp ((hazOf F hX).v t u)) (Ioi 0) := by
    have := (F.there _ ht).const_mul (exp (t none))
    rw [← IntegrableOn, hX] at this
    exact this.congr_fun (fun u hu => (haz_exp hu).symm) measurableSet_Ioi
  exact (seen_integral h fun r hr => hi.mono_set fun u hu => (h r hr).1.trans_lt hu.1).1

variable {S : Set M} {nat : M → κ → ℝ} {inv : (κ → ℝ) → M} {dens : M → ℝ → ℝ}

lemma numbers_natural (ho : Own F S nat inv dens) {q : ℝ × M} (hq : q.2 ∈ S) : numbers F nat q ∈ natural F := ho.onto _ hq

/-- **The page's form of the log-likelihood**: it is that of `PromotionTime`. -/
lemma promo_eq (ho : Own F S nat inv dens) (h : ∀ r ∈ rows, r.Legal) {q : ℝ × M} (h1 : 0 < q.1) (h2 : q.2 ∈ S) : promoLik rows q.1 (dens q.2) = PromotionHazard.logLik (hazOf F hX) (seenOf rows) (numbers F nat q) := by
  have one : (1 : ℝ) ∈ F.X := by rw [hX]; exact (one_pos : (0 : ℝ) < 1)
  -- the hazard
  have hz : ∀ u, 0 < u → exp ((hazOf F hX).v (numbers F nat q) u) = q.1 * dens q.2 u := fun u hu => by
    have hu' : u ∈ F.X := by rw [hX]; exact hu
    rw [haz_exp hu, ho.eq ⟨1, one⟩ h2 u hu']
    simp only [numbers]; rw [exp_sub, exp_log h1, exp_neg]; ring
  have di : IntegrableOn (dens q.2) (Ioi 0) := by
    have t := ho.total _ h2
    rw [hX] at t
    by_contra hn; rw [integral_undef hn] at t; exact zero_ne_one t
  have dp : ∀ u, 0 < u → 0 < dens q.2 u := fun u hu => by
    have := hz u hu ▸ exp_pos ((hazOf F hX).v (numbers F nat q) u)
    exact (mul_pos_iff_of_pos_left h1).mp this
  have hv : ∀ u, 0 < u → (hazOf F hX).v (numbers F nat q) u = log (q.1 * dens q.2 u) := fun u hu => by rw [← hz u hu, log_exp]
  have i1 : IntegrableOn (fun u => q.1 * dens q.2 u) (Ioi 0) := di.const_mul q.1
  have i0 : IntegrableOn (fun u => exp ((hazOf F hX).v (numbers F nat q) u)) (Ioi 0) := i1.congr_fun (fun u hu => (hz u hu).symm) measurableSet_Ioi
  have int := seen_integral h (f := fun u => exp ((hazOf F hX).v (numbers F nat q) u)) fun r hr => i0.mono_set fun u hu => (h r hr).1.trans_lt hu.1
  unfold PromotionHazard.logLik load
  rw [int.2]
  unfold gain promoLik seenOf; simp only
  clear int
  induction rows with
  | nil => simp
  | cons r rows ih =>
    have ih := ih fun s hs => h s (List.mem_cons_of_mem _ hs)
    obtain ⟨h0, hx, hn⟩ := h r List.mem_cons_self
    have x0 := h0.trans_lt hx
    have cut : ∫ u in Ioc r.e r.x, exp ((hazOf F hX).v (numbers F nat q) u) = q.1 * chanceBy (dens q.2) r.x - q.1 * chanceBy (dens q.2) r.e := by
      rw [setIntegral_congr_fun measurableSet_Ioc fun u hu => hz u (h0.trans_lt hu.1), integral_const_mul, ← mul_sub]
      congr 1
      have e : Ioc 0 r.x = Ioc 0 r.e ∪ Ioc r.e r.x := (Ioc_union_Ioc_eq_Ioc h0 hx.le).symm
      unfold chanceBy
      rw [e, setIntegral_union (Ioc_disjoint_Ioc_of_le le_rfl) measurableSet_Ioc (di.mono_set fun u hu => hu.1) (di.mono_set fun u hu => h0.trans_lt hu.1)]; ring
    simp only [List.map_cons, List.sum_cons, ih, cut]
    by_cases hf : r.failed = true
    · simp only [List.filter_cons, hf, ite_true, List.map_cons, List.sum_cons]
      rw [hv r.x x0, log_mul (mul_pos h1 (dp _ x0)).ne' (exp_pos _).ne', log_exp, log_exp]; ring
    · simp only [Bool.not_eq_true] at hf
      simp only [List.filter_cons, hf, Bool.false_eq_true, ite_false, one_mul, log_exp]; ring

/-- Two different sets of numbers have different hazards while some unit is under watch. -/
lemma hazards_differ (h : ∀ r ∈ rows, r.Legal) (hne : rows ≠ []) {δ : Option κ → ℝ} (hδ : δ ≠ 0) : ∃ a b, a < b ∧ Ioo a b ⊆ Ioi 0 ∧ ∀ u ∈ Ioo a b, 0 < (seenOf rows).W u ∧ dot (hazOf F hX) δ u ≠ 0 := by
  obtain ⟨r, hr⟩ := List.exists_mem_of_ne_nil rows hne
  obtain ⟨h0, hx, hn⟩ := h r hr
  have dt : ∀ u, dot (hazOf F hX) δ u = δ none + ∑ i, δ (some i) * F.T u i := fun u => by unfold dot; rw [Fintype.sum_option]; simp only [hazOf, mul_one]
  obtain ⟨c, hc1, hc2⟩ := exists_between hx
  have cX : Icc c r.x ⊆ F.X := fun u hu => by rw [hX]; exact (h0.trans_lt hc1).trans_le hu.1
  obtain ⟨u, hu, hu0⟩ : ∃ u ∈ Icc c r.x, dot (hazOf F hX) δ u ≠ 0 := by
    by_contra hn
    push Not at hn
    have e := F.indep (fun i => δ (some i)) c r.x hc2 cX fun u hu => by
      have h1 := hn u hu
      have h2 := hn c (left_mem_Icc.mpr hc2.le)
      rw [dt] at h1 h2; linarith
    refine hδ (funext fun o => ?_)
    cases o with
    | some i => exact congrFun e i
    | none =>
      have h1 := hn c (left_mem_Icc.mpr hc2.le)
      rw [dt] at h1
      have h2 : ∀ i, δ (some i) = 0 := fun i => congrFun e i
      simpa [h2] using h1
  -- near that age too
  have u0 : 0 < u := (h0.trans_lt hc1).trans_le hu.1
  have hcont : ContinuousAt (dot (hazOf F hX) δ) u := (cont_dot δ).continuousAt (Ioi_mem_nhds u0)
  obtain ⟨ε, hε, hb⟩ := Metric.eventually_nhds_iff_ball.mp ((hcont.eventually_ne hu0).and (Ioi_mem_nhds (hc1.trans_le hu.1)))
  refine ⟨u - ε, u, by linarith, fun w hw => ?_, fun w hw => ?_⟩
  · exact h0.trans_lt (hb w (by rw [Metric.mem_ball, Real.dist_eq, abs_lt]; constructor <;> linarith [hw.1, hw.2])).2
  · obtain ⟨b1, b2⟩ := hb w (by rw [Metric.mem_ball, Real.dist_eq, abs_lt]; constructor <;> linarith [hw.1, hw.2])
    exact ⟨seen_pos h hr ⟨b2, hw.2.le.trans hu.2⟩, b1⟩

/-- **Theorem 21** of counts.rst, in the numbers `(k, θ)`: the log-likelihood is strictly concave, with late entry too. -/
theorem promotion_concave (h : ∀ r ∈ rows, r.Legal) (hne : rows ≠ []) : StrictConcaveOn ℝ (natural F) (PromotionHazard.logLik (hazOf F hX) (seenOf rows)) := by
  refine ⟨natural_convex F, fun x hx y hy hxy s t hs ht hst => ?_⟩
  exact logLik_strict (seen_good h) (natural_fin h hx) (natural_fin h hy) (hazards_differ h hne (sub_ne_zero.mpr hxy)) hs ht hst

lemma numbers_inj (ho : Own F S nat inv dens) {q q' : ℝ × M} (h1 : 0 < q.1) (h2 : q.2 ∈ S) (h1' : 0 < q'.1) (h2' : q'.2 ∈ S) (h : numbers F nat q = numbers F nat q') : q = q' := by
  have e : nat q.2 = nat q'.2 := funext fun i => congrFun h (some i)
  have e1 := congrFun h none
  simp only [numbers, e] at e1
  refine Prod.ext ?_ (by rw [← ho.left _ h2, ← ho.left _ h2', e])
  rw [← exp_log h1, ← exp_log h1']; congr 1; linarith

/-- **Theorem 21** of counts.rst, one peak, in the own parameters `(θ, m)`. A top is above every other member, so there is one at most, and it is the only best answer. -/
theorem promotion_one_peak (hX : F.X = Ioi 0) (ho : Own F S nat inv dens) (h : ∀ r ∈ rows, r.Legal) (hne : rows ≠ []) {q : ℝ × M} (hq : IsTopOf (fun q : ℝ × M => promoLik rows q.1 (dens q.2)) (Ioi 0 ×ˢ S) q) {q' : ℝ × M} (hq' : q' ∈ Ioi (0 : ℝ) ×ˢ S) (hd : q' ≠ q) :
    promoLik rows q'.1 (dens q'.2) < promoLik rows q.1 (dens q.2) := by
  obtain ⟨⟨h1, h2⟩, near⟩ := hq
  obtain ⟨h1', h2'⟩ := hq'
  have h1 : 0 < q.1 := h1
  have h1' : 0 < q'.1 := h1'
  rw [promo_eq (hX := hX) ho h h1 h2, promo_eq (hX := hX) ho h h1' h2']
  have c := promotion_concave (F := F) (hX := hX) h hne
  have n1 := numbers_natural ho h2
  have n2 := numbers_natural ho h2'
  have ne : numbers F nat q' ≠ numbers F nat q := fun e => hd (numbers_inj ho h1' h2' h1 h2 e)
  -- the way back is continuous
  set back : (Option κ → ℝ) → ℝ × M := fun t => (exp (t none + F.A fun i => t (some i)), inv fun i => t (some i)) with hback
  have A : ContinuousOn F.A F.Ω := (ExpFam.part_univ ⟨1, by rw [hX]; exact (one_pos : (0 : ℝ) < 1)⟩).strictConvex.convexOn.continuousOn F.open_Ω
  have pr : Continuous fun t : Option κ → ℝ => fun i => t (some i) := continuous_pi fun i => continuous_apply (some i)
  have bc : ContinuousOn back (natural F) := by
    have a1 : ContinuousOn (fun t : Option κ → ℝ => F.A fun i => t (some i)) (natural F) := A.comp pr.continuousOn fun t ht => ht
    have a2 : ContinuousOn (fun t : Option κ → ℝ => inv fun i => t (some i)) (natural F) := ho.cont_fro.comp pr.continuousOn fun t ht => ht
    exact (((continuous_apply none).continuousOn.add a1).rexp).prodMk a2
  have b1 : back (numbers F nat q) = q := by
    refine Prod.ext ?_ (ho.left _ h2)
    simp only [hback, numbers]; rw [sub_add_cancel, exp_log h1]
  have near' : ∀ᶠ t in 𝓝 (numbers F nat q), t ∈ natural F → PromotionHazard.logLik (hazOf F hX) (seenOf rows) t ≤ PromotionHazard.logLik (hazOf F hX) (seenOf rows) (numbers F nat q) := by
    have t := (bc.continuousAt ((natural_open F).mem_nhds n1)).tendsto
    rw [b1] at t
    filter_upwards [t.eventually near] with t ht htn
    have m1 : 0 < (back t).1 := exp_pos _
    have m2 : (back t).2 ∈ S := ho.fro _ htn
    have := ht ⟨m1, m2⟩
    have e : numbers F nat (back t) = t := by
      funext o
      have er := ho.right _ htn
      cases o with
      | none => simp only [numbers, hback]; rw [er, log_exp]; ring
      | some i => exact congrFun er i
    rw [promo_eq (hX := hX) ho h m1 m2, promo_eq (hX := hX) ho h h1 h2, e] at this
    exact this
  have top : ∀ t ∈ natural F, PromotionHazard.logLik (hazOf F hX) (seenOf rows) t ≤ PromotionHazard.logLik (hazOf F hX) (seenOf rows) (numbers F nat q) := by
    have loc : IsLocalMaxOn (PromotionHazard.logLik (hazOf F hX) (seenOf rows)) (natural F) (numbers F nat q) := eventually_nhdsWithin_of_eventually_nhds near' |>.mp (Eventually.of_forall fun t h => h) |> fun h => by
      filter_upwards [h, self_mem_nhdsWithin] with t h1 h2 using h1 h2
    exact fun t ht => IsMaxOn.of_isLocalMaxOn_of_concaveOn n1 loc c.concaveOn ht
  by_contra hle
  push Not at hle
  have hm := c.2 n2 n1 ne (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
  have := top _ (c.1 n2 n1 (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num))
  simp only [smul_eq_mul] at hm
  linarith

/-- **Theorem 21** of counts.rst, points of zero slope: one at which the slope in `(k, θ)` is 0 is above every other. -/
theorem promotion_flat_best (h : ∀ r ∈ rows, r.Legal) (hne : rows ≠ []) {t : Option κ → ℝ} (ht : t ∈ natural F) (flat : HasFDerivAt (PromotionHazard.logLik (hazOf F hX) (seenOf rows)) (0 : (Option κ → ℝ) →L[ℝ] ℝ) t) {t' : Option κ → ℝ} (ht' : t' ∈ natural F) (hd : t' ≠ t) :
    PromotionHazard.logLik (hazOf F hX) (seenOf rows) t' < PromotionHazard.logLik (hazOf F hX) (seenOf rows) t := by
  have c := promotion_concave (F := F) (hX := hX) h hne
  have top : ∀ z ∈ natural F, PromotionHazard.logLik (hazOf F hX) (seenOf rows) z ≤ PromotionHazard.logLik (hazOf F hX) (seenOf rows) t := fun z hz => by
    set L := PromotionHazard.logLik (hazOf F hX) (seenOf rows) with hL
    have hline : HasDerivAt (fun s : ℝ => L (t + s • (z - t))) 0 0 := by
      have h1 : HasDerivAt (fun s : ℝ => t + s • (z - t)) (z - t) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (z - t)).const_add t
      have h2 : HasFDerivAt L (0 : (Option κ → ℝ) →L[ℝ] ℝ) (t + (0 : ℝ) • (z - t)) := by simpa using flat
      exact h2.comp_hasDerivAt (0 : ℝ) h1
    have hc : ConcaveOn ℝ (Icc (0 : ℝ) 1) fun s : ℝ => L (t + s • (z - t)) := by
      refine ⟨convex_Icc 0 1, fun x hx y hy a b ha hb hab => ?_⟩
      have inn : ∀ x ∈ Icc (0 : ℝ) 1, t + x • (z - t) ∈ natural F := fun x hx => by
        have := c.1 ht hz (sub_nonneg.mpr hx.2) hx.1 (by ring)
        have e : (1 - x) • t + x • z = t + x • (z - t) := by rw [sub_smul, one_smul, smul_sub]; abel
        rwa [e] at this
      have := c.concaveOn.2 (inn x hx) (inn y hy) ha hb hab
      have e : a • (t + x • (z - t)) + b • (t + y • (z - t)) = t + (a • x + b • y) • (z - t) := by
        rw [smul_add, smul_add, smul_smul, smul_smul, smul_eq_mul, smul_eq_mul, add_smul, add_add_add_comm, ← add_smul, hab, one_smul]
      rw [e] at this; exact this
    have := flat_line hc hline (right_mem_Icc.mpr zero_le_one)
    simpa using this
  by_contra hle
  push Not at hle
  have hm := c.2 ht' ht hd (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
  have := top _ (c.1 ht' ht (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num))
  simp only [smul_eq_mul] at hm
  linarith

end Surpyval.PromotionRows

#print axioms Surpyval.PromotionRows.promotion_concave
#print axioms Surpyval.PromotionRows.promotion_one_peak
#print axioms Surpyval.PromotionRows.promotion_flat_best
