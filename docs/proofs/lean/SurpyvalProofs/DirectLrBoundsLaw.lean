import Mathlib

/-!
# The laws of `direct_lr_bounds.rst`, and Prékopa's theorem for the chance of a range

A `Law` is what the page asks of its density `f₀`: above 0 on the whole line, continuous, bounded, log-concave,
and a density. `F v` is the chance to be below `v` and `S v` that to be above.

`between_logconcave` is the part of the theorem of Prékopa (1973) that Lemma 1 rests on, proven here and not quoted:
the chance of the range from `(1 - t) a₀ + t a₁` to `(1 - t) b₀ + t b₁` is at least the weighted geometric mean of
those of the two ranges. The proof goes from one range to the other by equal shares of their chances.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.DirectLrBoundsLaw

/-- What the page asks of the law of a standard value. -/
structure Law where
  /-- the density `f₀` -/
  f : ℝ → ℝ
  pos : ∀ v, 0 < f v
  cont : Continuous f
  bdd : ∃ M, ∀ v, f v ≤ M
  logConcave : ConcaveOn ℝ univ fun v => log (f v)
  int : Integrable f
  total : ∫ v, f v = 1

namespace Law

variable (L : Law)

/-- The chance to be at most `v`. -/
noncomputable def F (v : ℝ) : ℝ := ∫ u in Iic v, L.f u

/-- The chance to be above `v`. -/
noncomputable def S (v : ℝ) : ℝ := ∫ u in Ioi v, L.f u

lemma F_add_S (v : ℝ) : L.F v + L.S v = 1 := by
  rw [F, S, ← L.total, ← compl_Iic]
  exact integral_add_compl measurableSet_Iic L.int

lemma S_eq (v : ℝ) : L.S v = 1 - L.F v := by linarith [L.F_add_S v]

lemma F_sub (a b : ℝ) : L.F b - L.F a = ∫ u in a..b, L.f u :=
  intervalIntegral.integral_Iic_sub_Iic L.int.integrableOn L.int.integrableOn

lemma hasDeriv_F (v : ℝ) : HasDerivAt L.F (L.f v) v := by
  have h : HasDerivAt (fun x => L.F 0 + ∫ u in (0 : ℝ)..x, L.f u) (L.f v) v :=
    (L.cont.integral_hasStrictDerivAt 0 v).hasDerivAt.const_add _
  refine h.congr_of_eventuallyEq (Eventually.of_forall fun x => ?_)
  show L.F x = L.F 0 + ∫ u in (0 : ℝ)..x, L.f u
  rw [← L.F_sub 0 x]; ring

lemma cont_F : Continuous L.F := continuous_iff_continuousAt.2 fun v => (L.hasDeriv_F v).continuousAt

lemma mono_F : StrictMono L.F :=
  strictMono_of_hasDerivAt_pos (fun v => L.hasDeriv_F v) fun v => L.pos v

lemma cont_S : Continuous L.S := by
  have : L.S = fun v => 1 - L.F v := funext L.S_eq
  rw [this]; exact continuous_const.sub L.cont_F

lemma hasDeriv_S (v : ℝ) : HasDerivAt L.S (-L.f v) v := by
  have : L.S = fun v => 1 - L.F v := funext L.S_eq
  rw [this]; exact (L.hasDeriv_F v).const_sub 1

lemma anti_S : StrictAnti L.S := fun a b h => by
  rw [L.S_eq, L.S_eq]; linarith [L.mono_F h]

lemma F_nonneg (v : ℝ) : 0 ≤ L.F v :=
  setIntegral_nonneg measurableSet_Iic fun u _ => (L.pos u).le

lemma S_nonneg (v : ℝ) : 0 ≤ L.S v :=
  setIntegral_nonneg measurableSet_Ioi fun u _ => (L.pos u).le

lemma F_pos (v : ℝ) : 0 < L.F v := (L.F_nonneg (v - 1)).trans_lt (L.mono_F (by linarith))

lemma S_pos (v : ℝ) : 0 < L.S v := (L.S_nonneg (v + 1)).trans_lt (L.anti_S (by linarith))

lemma F_lt_one (v : ℝ) : L.F v < 1 := by linarith [L.F_add_S v, L.S_pos v]

lemma S_lt_one (v : ℝ) : L.S v < 1 := by linarith [L.F_add_S v, L.F_pos v]

lemma F_top : Tendsto L.F atTop (𝓝 1) := by
  have := tendsto_setIntegral_of_monotone (μ := volume) (f := L.f) (s := fun v : ℝ => Iic v)
    (fun v => measurableSet_Iic) (fun a b h => Iic_subset_Iic.2 h) L.int.integrableOn
  rw [iUnion_Iic, setIntegral_univ, L.total] at this
  exact this

lemma S_top : Tendsto L.S atTop (𝓝 0) := by
  have : L.S = fun v => 1 - L.F v := funext L.S_eq
  rw [this]; simpa using L.F_top.const_sub 1

lemma S_bot : Tendsto L.S atBot (𝓝 1) := by
  have h : Tendsto (fun v : ℝ => ∫ u in Ioi (-v), L.f u) atTop (𝓝 (∫ u in ⋃ v : ℝ, Ioi (-v), L.f u)) :=
    tendsto_setIntegral_of_monotone (fun v => measurableSet_Ioi)
      (fun a b h => Ioi_subset_Ioi (neg_le_neg h)) L.int.integrableOn
  have u : (⋃ v : ℝ, Ioi (-v)) = univ :=
    eq_univ_of_forall fun x => mem_iUnion.2 ⟨-x + 1, by simp⟩
  rw [u, setIntegral_univ, L.total] at h
  have := h.comp tendsto_neg_atBot_atTop
  simp only [Function.comp_def, neg_neg] at this
  exact this

lemma F_bot : Tendsto L.F atBot (𝓝 0) := by
  have : L.F = fun v => 1 - L.S v := funext fun v => by linarith [L.F_add_S v]
  rw [this]; simpa using L.S_bot.const_sub 1

/-- A chance is at most the greatest density times the length. -/
lemma F_sub_le {M : ℝ} (hM : ∀ v, L.f v ≤ M) {a b : ℝ} (h : a ≤ b) : L.F b - L.F a ≤ M * (b - a) := by
  refine Convex.image_sub_le_mul_sub_of_deriv_le convex_univ L.cont_F.continuousOn
    (fun v _ => (L.hasDeriv_F v).differentiableAt.differentiableWithinAt) (fun v _ => ?_) a trivial b trivial h
  rw [(L.hasDeriv_F v).deriv]; exact hM v

end Law

/-! ## The place at which a share is reached -/

section Inverse

variable {F : ℝ → ℝ} (mono : StrictMono F) (cont : Continuous F)

include mono cont in
lemma inv_right {a b p : ℝ} (hp : p ∈ Icc (F a) (F b)) : F (Function.invFun F p) = p := by
  have hab : a ≤ b := mono.le_iff_le.1 (hp.1.trans hp.2)
  obtain ⟨x, -, hx⟩ := intermediate_value_Icc hab cont.continuousOn hp
  exact Function.invFun_eq ⟨x, hx⟩

include mono in
lemma inv_left (x : ℝ) : Function.invFun F (F x) = x := Function.leftInverse_invFun mono.injective x

include mono cont in
lemma inv_near (x : ℝ) : ∀ᶠ p in 𝓝 (F x), F (Function.invFun F p) = p := by
  filter_upwards [Icc_mem_nhds (mono (sub_one_lt x)) (mono (lt_add_one x))] with p hp
  exact inv_right mono cont hp

include mono cont in
lemma inv_cont (x : ℝ) : ContinuousAt (Function.invFun F) (F x) := by
  rw [Metric.continuousAt_iff']
  intro e he
  filter_upwards [Ioo_mem_nhds (mono (show x - e < x by linarith)) (mono (show x < x + e by linarith))] with p hp
  have h := inv_right mono cont ⟨hp.1.le, hp.2.le⟩
  rw [inv_left mono, Real.dist_eq, abs_lt]
  constructor
  · have := mono.lt_iff_lt.1 (h.symm ▸ hp.1); linarith
  · have := mono.lt_iff_lt.1 (h.symm ▸ hp.2); linarith

end Inverse

namespace Law

variable (L : Law)

/-- The place with the share `F a + s (F b - F a)` below it. -/
noncomputable def place (a b s : ℝ) : ℝ := Function.invFun L.F (L.F a + s * (L.F b - L.F a))

lemma place_zero (a b : ℝ) : L.place a b 0 = a := by simp [place, inv_left L.mono_F]

lemma place_one (a b : ℝ) : L.place a b 1 = b := by simp [place, inv_left L.mono_F]

lemma F_place {a b s : ℝ} (h : a ≤ b) (hs : s ∈ Icc (0 : ℝ) 1) :
    L.F (L.place a b s) = L.F a + s * (L.F b - L.F a) := by
  have hm := L.mono_F.monotone h
  refine inv_right L.mono_F L.cont_F (a := a) (b := b) ⟨?_, ?_⟩
  · nlinarith [mul_nonneg hs.1 (sub_nonneg.2 hm)]
  · nlinarith [mul_nonneg (sub_nonneg.2 hs.2) (sub_nonneg.2 hm)]

lemma hasDeriv_place {a b s : ℝ} (h : a ≤ b) (hs : s ∈ Icc (0 : ℝ) 1) :
    HasDerivAt (L.place a b) ((L.F b - L.F a) / L.f (L.place a b s)) s := by
  have e := L.F_place h hs
  have h1 : HasDerivAt (Function.invFun L.F) (L.f (L.place a b s))⁻¹ (L.F (L.place a b s)) := by
    refine HasDerivAt.of_local_left_inverse (f := L.F) (inv_cont L.mono_F L.cont_F _) ?_ (L.pos _).ne'
      (inv_near L.mono_F L.cont_F _)
    rw [inv_left L.mono_F]; exact L.hasDeriv_F _
  have h2 : HasDerivAt (fun s : ℝ => L.F a + s * (L.F b - L.F a)) (L.F b - L.F a) s := by
    simpa using ((hasDerivAt_id s).mul_const (L.F b - L.F a)).const_add (L.F a)
  rw [e] at h1
  have := h1.comp s h2
  rwa [inv_mul_eq_div] at this

/-- **Prékopa's theorem, for the chance of a range.** The chance of the range between is at least the weighted
geometric mean of the chances of the two. -/
theorem between_logconcave {a₀ b₀ a₁ b₁ t : ℝ} (h₀ : a₀ < b₀) (h₁ : a₁ < b₁) (ht : t ∈ Icc (0 : ℝ) 1) :
    (L.F b₀ - L.F a₀) ^ (1 - t) * (L.F b₁ - L.F a₁) ^ t ≤
      L.F ((1 - t) * b₀ + t * b₁) - L.F ((1 - t) * a₀ + t * a₁) := by
  set A := L.F b₀ - L.F a₀ with hA
  set B := L.F b₁ - L.F a₁ with hB
  have A0 : 0 < A := sub_pos.2 (L.mono_F h₀)
  have B0 : 0 < B := sub_pos.2 (L.mono_F h₁)
  have t0 : 0 ≤ 1 - t := by linarith [ht.2]
  let z : ℝ → ℝ := fun s => (1 - t) * L.place a₀ b₀ s + t * L.place a₁ b₁ s
  have dz : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt (fun s => L.F (z s))
      (L.f (z s) * ((1 - t) * (A / L.f (L.place a₀ b₀ s)) + t * (B / L.f (L.place a₁ b₁ s)))) s := fun s hs =>
    (L.hasDeriv_F (z s)).comp s
      (((L.hasDeriv_place h₀.le hs).const_mul (1 - t)).add ((L.hasDeriv_place h₁.le hs).const_mul t))
  have key : ∀ s ∈ Icc (0 : ℝ) 1, A ^ (1 - t) * B ^ t ≤
      L.f (z s) * ((1 - t) * (A / L.f (L.place a₀ b₀ s)) + t * (B / L.f (L.place a₁ b₁ s))) := fun s _ => by
    set x := L.place a₀ b₀ s
    set y := L.place a₁ b₁ s
    have fx := L.pos x; have fy := L.pos y
    have c : L.f x ^ (1 - t) * L.f y ^ t ≤ L.f (z s) := by
      have := L.logConcave.2 (mem_univ x) (mem_univ y) t0 ht.1 (by ring)
      simp only [smul_eq_mul] at this
      rw [← Real.log_le_log_iff (by positivity) (L.pos _), Real.log_mul (by positivity) (by positivity),
        Real.log_rpow fx, Real.log_rpow fy]
      exact this
    have g : (A / L.f x) ^ (1 - t) * (B / L.f y) ^ t ≤ (1 - t) * (A / L.f x) + t * (B / L.f y) :=
      Real.geom_mean_le_arith_mean2_weighted t0 ht.1 (by positivity) (by positivity) (by ring)
    calc A ^ (1 - t) * B ^ t
        = (L.f x ^ (1 - t) * L.f y ^ t) * ((A / L.f x) ^ (1 - t) * (B / L.f y) ^ t) := by
          rw [Real.div_rpow A0.le fx.le, Real.div_rpow B0.le fy.le]; field_simp
      _ ≤ _ := mul_le_mul c g (by positivity) (L.pos _).le
  have := Convex.mul_sub_le_image_sub_of_le_deriv (convex_Icc (0 : ℝ) 1)
    (f := fun s => L.F (z s)) (C := A ^ (1 - t) * B ^ t)
    (fun s hs => (dz s hs).continuousAt.continuousWithinAt)
    (fun s hs => (dz s (interior_subset hs)).differentiableAt.differentiableWithinAt)
    (fun s hs => by rw [(dz s (interior_subset hs)).deriv]; exact key s (interior_subset hs))
    0 (left_mem_Icc.2 zero_le_one) 1 (right_mem_Icc.2 zero_le_one) zero_le_one
  simpa [z, place_zero, place_one] using this

/-- The log of the chance of a range, as a function of where it starts and how long it is. -/
theorem log_between_concave :
    ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => log (L.F (p.1 + p.2) - L.F p.1) := by
  refine ⟨fun p hp q hq a b ha hb hab => ?_, fun p hp q hq a b ha hb hab => ?_⟩
  · simp only [mem_ofPred_eq, Prod.snd_add, Prod.smul_snd, smul_eq_mul] at *
    rcases ha.eq_or_lt with rfl | ha'
    · have : b = 1 := by linarith
      subst this; simpa using hq
    · nlinarith [mul_pos ha' hp, mul_nonneg hb hq.le]
  · simp only [mem_ofPred_eq] at hp hq
    have e : a = 1 - b := by linarith
    subst e
    have := L.between_logconcave (a₀ := p.1) (b₀ := p.1 + p.2) (a₁ := q.1) (b₁ := q.1 + q.2) (t := b)
      (by linarith) (by linarith) ⟨hb, by linarith⟩
    have P : 0 < L.F (p.1 + p.2) - L.F p.1 := sub_pos.2 (L.mono_F (by linarith))
    have Q : 0 < L.F (q.1 + q.2) - L.F q.1 := sub_pos.2 (L.mono_F (by linarith))
    have l := Real.log_le_log (by positivity) this
    rw [Real.log_mul (by positivity) (by positivity), Real.log_rpow P, Real.log_rpow Q] at l
    simp only [smul_eq_mul, Prod.fst_add, Prod.smul_fst, Prod.snd_add, Prod.smul_snd]
    convert l using 3
    · ring_nf

/-- `log S₀` is concave. -/
theorem log_S_concave : ConcaveOn ℝ univ fun v => log (L.S v) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  have lim : ∀ v, Tendsto (fun n : ℝ => log (L.F (v + n) - L.F v)) atTop (𝓝 (log (L.S v))) := fun v => by
    have h : Tendsto (fun n : ℝ => L.F (v + n) - L.F v) atTop (𝓝 (1 - L.F v)) :=
      (L.F_top.comp (tendsto_atTop_add_const_left _ v tendsto_id)).sub_const _
    rw [← L.S_eq] at h
    exact h.log (L.S_pos v).ne'
  refine le_of_tendsto_of_tendsto (((lim x).const_smul a).add ((lim y).const_smul b)) (lim (a • x + b • y)) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have := L.log_between_concave.2 (show ((x, n) : ℝ × ℝ) ∈ {p : ℝ × ℝ | 0 < p.2} from hn)
    (show ((y, n) : ℝ × ℝ) ∈ {p : ℝ × ℝ | 0 < p.2} from hn) ha hb hab
  have e : a * n + b * n = n := by rw [← add_mul, hab, one_mul]
  simpa [e] using this

/-- `log F₀` is concave. -/
theorem log_F_concave : ConcaveOn ℝ univ fun v => log (L.F v) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  have lim : ∀ v, Tendsto (fun n : ℝ => log (L.F (v - n + n) - L.F (v - n))) atTop (𝓝 (log (L.F v))) := fun v => by
    have h : Tendsto (fun n : ℝ => L.F v - L.F (v - n)) atTop (𝓝 (L.F v - 0)) :=
      (L.F_bot.comp (tendsto_atBot_add_const_left _ v tendsto_neg_atTop_atBot)).const_sub _
    rw [sub_zero] at h
    simpa using h.log (L.F_pos v).ne'
  refine le_of_tendsto_of_tendsto (((lim x).const_smul a).add ((lim y).const_smul b)) (lim (a • x + b • y)) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have := L.log_between_concave.2 (show ((x - n, n) : ℝ × ℝ) ∈ {p : ℝ × ℝ | 0 < p.2} from hn)
    (show ((y - n, n) : ℝ × ℝ) ∈ {p : ℝ × ℝ | 0 < p.2} from hn) ha hb hab
  have e : a * n + b * n = n := by rw [← add_mul, hab, one_mul]
  have e' : a * (x - n) + b * (y - n) = a * x + b * y - n := by linear_combination -e
  simpa [e, e'] using this

end Law

end Surpyval.DirectLrBoundsLaw

#print axioms Surpyval.DirectLrBoundsLaw.Law.between_logconcave
#print axioms Surpyval.DirectLrBoundsLaw.Law.log_between_concave
#print axioms Surpyval.DirectLrBoundsLaw.Law.log_S_concave
#print axioms Surpyval.DirectLrBoundsLaw.Law.log_F_concave
