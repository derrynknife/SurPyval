import SurpyvalProofs.OffsetWindowRows
import SurpyvalProofs.OffsetWindowCeiling

/-!
# The best Weibull with an offset in windows: the log of a stretch is smooth, also where the offset passes its start

**Theorem 11e (c)** of `docs/proofs/offsets_mixtures.rst`, and what Theorem 11d asks of the logs of the stretches.

* `age_falls`: `y(d; s)` falls in `s` for every `d ≠ 0` (the page's *Coordinates*).
* `Smooth Ω g`: `g` has a continuous gradient on `Ω`, and along every segment in `Ω` a continuous second derivative but at finitely many points. That is what Theorem 11d asks of `φ` and the `ζ_j`.
* `passPow s b d` is `W^β = e^(b y(d; s))`, `W = (1 + s d)_+`, which is `0` from the passing on. `passPow_smooth`: on a cell with `β = b / s ≥ 2` it is smooth, also where the offset passes the age.
* `stretchLog`, the log of the stretch from `l` to `t`; `stretchLog_eq` is `ζ = B + log(1 - θ)`; `stretchLog_smooth` that it is smooth; `stretchLog_grad` its gradient; `stretchLog_second` its second
  derivatives, where the offset is before `l`; `passed_products`, `passed_bounds` that the products in them are bounded. All of it: `OffsetWindowBounds.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetWindow

/-! ## `y(d; s)` -/

/-- **`y(d; s)` falls in `s`** for every `d ≠ 0`, as long as the offset is before the age. -/
theorem age_falls {d : ℝ} (hd : d ≠ 0) : StrictAntiOn (fun s => farAge s d) {s | 0 < 1 + s * d} := by
  have hconv : Convex ℝ {s : ℝ | 0 < 1 + s * d} := by
    intro x hx y hy a b ha hb hab
    have hx : 0 < 1 + x * d := hx
    have hy : 0 < 1 + y * d := hy
    change 0 < 1 + (a * x + b * y) * d
    rw [show 1 + (a * x + b * y) * d = a * (1 + x * d) + b * (1 + y * d) by linear_combination (-1 : ℝ) * hab]
    rcases ha.eq_or_lt with rfl | ha
    · have : b = 1 := by linarith
      subst this; linarith
    · have := mul_pos ha hx
      have := mul_nonneg hb hy.le
      linarith
  refine strictAntiOn_of_deriv_neg hconv (fun s hs => (farAge_deriv hs).continuousAt.continuousWithinAt) fun s hs => ?_
  have hs : 0 < 1 + s * d := interior_subset hs
  rw [(farAge_deriv hs).deriv]
  have := rayMean_pos (t := s * d) (by linarith) 1
  have h2 : 0 < d ^ 2 := by positivity
  nlinarith [mul_pos h2 this]

lemma age_anti {s s' d : ℝ} (hs : 0 < 1 + s * d) (hs' : 0 < 1 + s' * d) (h : s ≤ s') : farAge s' d ≤ farAge s d := by
  rcases eq_or_ne d 0 with rfl | hd
  · simp [farAge]
  · exact (age_falls hd).antitoneOn hs hs' h

lemma rayMean_contDiffOn (n : ℕ) : ∀ k, ContDiffOn ℝ n (rayMean k) (Ioi (-1)) := by
  induction n with
  | zero => exact fun k => contDiffOn_zero.mpr fun t ht => (rayMean_continuousAt ht k).continuousWithinAt
  | succ n ih =>
    intro k
    rw [Nat.cast_add, Nat.cast_one, contDiffOn_succ_iff_deriv_of_isOpen isOpen_Ioi]
    refine ⟨fun t ht => (rayMean_deriv ht k).differentiableAt.differentiableWithinAt, by simp, ?_⟩
    exact (contDiffOn_const.mul (ih (k + 1))).congr fun t ht => (rayMean_deriv ht k).deriv

/-- It has two continuous derivatives in `s`, also at `s = 0`. -/
lemma farAge_contDiffAt {s d : ℝ} (h : 0 < 1 + s * d) : ContDiffAt ℝ 2 (fun s => farAge s d) s := by
  have h1 : ContDiffAt ℝ 2 (rayMean 0) (s * d) := (rayMean_contDiffOn 2 0).contDiffAt (Ioi_mem_nhds (by linarith))
  have h2 : ContDiffAt ℝ 2 (fun s => d * rayMean 0 (s * d)) s := contDiffAt_const.mul (ContDiffAt.comp (f := fun s : ℝ => s * d) s h1 (by fun_prop))
  refine h2.congr_of_eventuallyEq ?_
  have : ∀ᶠ s' in 𝓝 s, 0 < 1 + s' * d := (continuous_const.add (continuous_id.mul continuous_const)).continuousAt.eventually (lt_mem_nhds h)
  filter_upwards [this] with s' hs' using farAge_mean hs'

/-! ## Smooth functions on a cell -/

/-- What Theorem 11d asks of `φ` and the `ζ_j`: a continuous gradient on `Ω`, and along each segment in `Ω` two continuous derivatives at all but finitely many points. -/
structure Smooth (Ω : Set (ℝ × ℝ)) (g : ℝ × ℝ → ℝ) : Prop where
  once : ContDiffOn ℝ 1 g Ω
  twice : ∀ ω0 ∈ Ω, ∀ ω ∈ Ω, ∃ E : Finset ℝ, ∀ t ∈ Ioo (0:ℝ) 1, t ∉ E → ContDiffAt ℝ 2 (fun t : ℝ => g (ω0 + t • (ω - ω0))) t

section Closure

variable {Ω : Set (ℝ × ℝ)} {f g : ℝ × ℝ → ℝ}

lemma Smooth.of_contDiff (h : ContDiff ℝ 2 g) : Smooth Ω g where
  once := (h.of_le (by norm_num)).contDiffOn
  twice ω0 _ ω _ := ⟨∅, fun t _ _ => (h.comp (contDiff_const.add (contDiff_id.smul contDiff_const))).contDiffAt⟩

lemma Smooth.const (c : ℝ) : Smooth Ω fun _ => c := .of_contDiff contDiff_const

open Classical in
lemma Smooth.add (hf : Smooth Ω f) (hg : Smooth Ω g) : Smooth Ω fun ω => f ω + g ω where
  once := hf.once.add hg.once
  twice ω0 h0 ω h := by
    obtain ⟨E1, h1⟩ := hf.twice ω0 h0 ω h
    obtain ⟨E2, h2⟩ := hg.twice ω0 h0 ω h
    exact ⟨E1 ∪ E2, fun t ht hE => (h1 t ht fun h => hE (Finset.mem_union_left _ h)).add (h2 t ht fun h => hE (Finset.mem_union_right _ h))⟩

open Classical in
lemma Smooth.mul (hf : Smooth Ω f) (hg : Smooth Ω g) : Smooth Ω fun ω => f ω * g ω where
  once := hf.once.mul hg.once
  twice ω0 h0 ω h := by
    obtain ⟨E1, h1⟩ := hf.twice ω0 h0 ω h
    obtain ⟨E2, h2⟩ := hg.twice ω0 h0 ω h
    exact ⟨E1 ∪ E2, fun t ht hE => (h1 t ht fun h => hE (Finset.mem_union_left _ h)).mul (h2 t ht fun h => hE (Finset.mem_union_right _ h))⟩

lemma Smooth.neg (hf : Smooth Ω f) : Smooth Ω fun ω => -f ω := by simpa using (Smooth.const (-1)).mul hf

lemma Smooth.sub (hf : Smooth Ω f) (hg : Smooth Ω g) : Smooth Ω fun ω => f ω - g ω := by simpa [sub_eq_add_neg] using hf.add hg.neg

/-- A function of one number with two continuous derivatives, of a smooth one. -/
lemma Smooth.comp (hΩ : Convex ℝ Ω) {h : ℝ → ℝ} (hh : ∀ ω ∈ Ω, ContDiffAt ℝ 2 h (f ω)) (hf : Smooth Ω f) : Smooth Ω fun ω => h (f ω) where
  once ω hω := ((hh ω hω).of_le (by norm_num)).comp_contDiffWithinAt ω (hf.once ω hω)
  twice ω0 h0 ω hω := by
    obtain ⟨E, h1⟩ := hf.twice ω0 h0 ω hω
    exact ⟨E, fun t ht hE => (hh _ (seg_mem hΩ h0 hω (Ioo_subset_Icc_self ht))).comp t (h1 t ht hE)⟩

lemma Smooth.exp (hΩ : Convex ℝ Ω) (hf : Smooth Ω f) : Smooth Ω fun ω => Real.exp (f ω) := hf.comp hΩ fun _ _ => contDiff_exp.contDiffAt

lemma Smooth.log (hΩ : Convex ℝ Ω) (hf : Smooth Ω f) (hp : ∀ ω ∈ Ω, 0 < f ω) : Smooth Ω fun ω => Real.log (f ω) := hf.comp hΩ fun ω hω => contDiffAt_log.mpr (hp ω hω).ne'

lemma Smooth.congr (hΩ : Convex ℝ Ω) (hf : Smooth Ω f) (h : ∀ ω ∈ Ω, g ω = f ω) : Smooth Ω g where
  once := hf.once.congr h
  twice ω0 h0 ω hω := by
    obtain ⟨E, h1⟩ := hf.twice ω0 h0 ω hω
    refine ⟨E, fun t ht hE => (h1 t ht hE).congr_of_eventuallyEq ?_⟩
    filter_upwards [Ioo_mem_nhds ht.1 ht.2] with u hu using h _ (seg_mem hΩ h0 hω (Ioo_subset_Icc_self hu))

lemma Smooth.fst : Smooth Ω fun ω => ω.1 := .of_contDiff contDiff_fst

lemma Smooth.snd : Smooth Ω fun ω => ω.2 := .of_contDiff contDiff_snd

lemma Smooth.sum {κ : Type*} (s : Finset κ) {f : κ → ℝ × ℝ → ℝ} (h : ∀ j ∈ s, Smooth Ω (f j)) : Smooth Ω fun ω => ∑ j ∈ s, f j ω := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using Smooth.const (Ω := Ω) 0
  | insert j s hj ih =>
    simp only [Finset.sum_insert hj]
    exact (h j (Finset.mem_insert_self j s)).add (ih fun i hi => h i (Finset.mem_insert_of_mem hi))

/-- The coordinate `y` of an age that the offset does not reach on the cell. -/
lemma Smooth.age (hΩ : Convex ℝ Ω) {d : ℝ} (h : ∀ ω ∈ Ω, 0 < 1 + ω.1 * d) : Smooth Ω fun ω => farAge ω.1 d := Smooth.fst.comp hΩ fun ω hω => farAge_contDiffAt (h ω hω)

/-- On a rectangle with two sides the gradient is a function, as `GradOn` has it. -/
lemma Smooth.gradOn {lo hi : ℝ × ℝ} (h1 : lo.1 < hi.1) (h2 : lo.2 < hi.2) (hg : Smooth (Icc lo hi) g) : GradOn (Icc lo hi) g (fderivWithin ℝ g (Icc lo hi)) := by
  have hu : UniqueDiffOn ℝ (Icc lo hi) := by
    rw [← Prod.mk.eta (p := lo), ← Prod.mk.eta (p := hi), ← Icc_prod_Icc]
    exact (uniqueDiffOn_Icc h1).prod (uniqueDiffOn_Icc h2)
  exact ⟨hg.once.continuousOn_fderivWithin hu le_rfl, fun ω hω => (hg.once.differentiableOn_one ω hω).hasFDerivWithinAt⟩

lemma second_exists {h : ℝ → ℝ} {t : ℝ} (hh : ContDiffAt ℝ 2 h t) : HasDerivAt (deriv h) (deriv (deriv h) t) t :=
  ((hh.derivWithin (m := 1) (by norm_num)).differentiableAt (by norm_num)).hasDerivAt

end Closure

/-! ## The power of an age that the offset passes -/

/-- `W^β = e^(b y(d; s))` with `W = (1 + s d)_+`: the cumulative hazard at the age `d` but for `e^a`. -/
noncomputable def passPow (s b d : ℝ) : ℝ := chartCum s 0 b d

lemma chartCum_scale (s a b d : ℝ) : chartCum s a b d = exp a * passPow s b d := by
  unfold passPow chartCum
  split_ifs <;> simp [exp_add]

lemma passPow_nonneg (s b d : ℝ) : 0 ≤ passPow s b d := by unfold passPow chartCum; split_ifs <;> positivity

lemma passPow_ahead {s d : ℝ} (b : ℝ) (h : 0 < 1 + s * d) : passPow s b d = exp (b * farAge s d) := by rw [passPow, chartCum, ite_eq_left h, zero_add]

lemma passPow_past {s d : ℝ} (b : ℝ) (h : 1 + s * d ≤ 0) : passPow s b d = 0 := by rw [passPow, chartCum, ite_eq_right (not_lt.mpr h)]

/-- It is `W^β`, as the page writes it. -/
lemma passPow_eq {s b d : ℝ} (hs : 0 < s) (hb : 0 < b) : passPow s b d = max (1 + s * d) 0 ^ (b / s) := by
  rcases lt_or_ge 0 (1 + s * d) with h | h
  · rw [passPow_ahead b h, max_eq_left h.le, rpow_def_of_pos h, farAge, ite_eq_right hs.ne']
    congr 1; ring
  · rw [passPow_past b h, max_eq_right h, zero_rpow (by positivity)]

/-- With a shape of 2 or more it is at most `W²`, for an age before the middle `m` of the chart. -/
lemma passPow_le_sq {s b d : ℝ} (hs : 0 ≤ s) (hb : 0 < b) (h2 : 2 * s ≤ b) (hd : d ≤ 0) : passPow s b d ≤ (max (1 + s * d) 0) ^ 2 := by
  rcases lt_or_ge 0 (1 + s * d) with h | h
  · rw [passPow_ahead b h, max_eq_left h.le]
    have hW : 1 + s * d ≤ 1 := by nlinarith
    rcases hs.eq_or_lt with rfl | hs
    · simp only [farAge, ite_true]
      have : exp (b * d) ≤ 1 := by rw [exp_le_one_iff]; nlinarith
      simpa using this
    · have hl : log (1 + s * d) ≤ 0 := log_nonpos h.le hW
      have e : (1 + s * d) ^ 2 = exp (2 * log (1 + s * d)) := by rw [two_mul, exp_add, exp_log h, sq]
      rw [e, exp_le_exp, farAge, ite_eq_right hs.ne', mul_div_assoc', div_le_iff₀ hs]
      nlinarith
  · rw [passPow_past b h, max_eq_right h]; norm_num

/-- The gradient of `b y(d; s)`, where the offset is before the age; `-(d² rayMean 1 (s d))` is the derivative of `y` in `s` (`farAge_deriv`). -/
noncomputable def timeGrad (b : ℝ × ℝ → ℝ) (d : ℝ) (ω : ℝ × ℝ) : ℝ × ℝ →L[ℝ] ℝ :=
  b ω • (-(d ^ 2 * rayMean 1 (ω.1 * d))) • ContinuousLinearMap.fst ℝ ℝ ℝ + farAge ω.1 d • fderiv ℝ b ω

open Classical in
/-- The gradient of the power: `W^β` times that, and `0` from the passing on. -/
noncomputable def passGrad (b : ℝ × ℝ → ℝ) (d : ℝ) (ω : ℝ × ℝ) : ℝ × ℝ →L[ℝ] ℝ := if 0 < 1 + ω.1 * d then passPow ω.1 (b ω) d • timeGrad b d ω else 0

section Passing

variable {Ω : Set (ℝ × ℝ)} {b : ℝ × ℝ → ℝ} {d : ℝ}

lemma time_grad {ω : ℝ × ℝ} (hb : DifferentiableAt ℝ b ω) (h : 0 < 1 + ω.1 * d) : HasFDerivAt (fun ω : ℝ × ℝ => b ω * farAge ω.1 d) (timeGrad b d ω) ω := by
  have h1 : HasFDerivAt (fun ω : ℝ × ℝ => farAge ω.1 d) ((-(d ^ 2 * rayMean 1 (ω.1 * d))) • ContinuousLinearMap.fst ℝ ℝ ℝ) ω :=
    HasDerivAt.comp_hasFDerivAt (f := fun ω : ℝ × ℝ => ω.1) ω (farAge_deriv h) hasFDerivAt_fst
  exact hb.hasFDerivAt.mul h1

lemma time_contDiffAt {ω : ℝ × ℝ} (hb : ContDiff ℝ 2 b) (h : 0 < 1 + ω.1 * d) : ContDiffAt ℝ 2 (fun ω : ℝ × ℝ => b ω * farAge ω.1 d) ω := by
  have h3 : ContDiffAt ℝ 2 (fun ω : ℝ × ℝ => farAge ω.1 d) ω := ContDiffAt.comp ω (f := fun ω : ℝ × ℝ => ω.1) (farAge_contDiffAt h) contDiff_fst.contDiffAt
  exact hb.contDiffAt.mul h3

/-- **The gradient of the power on a cell with shapes of 2 or more**, also where the offset passes the age; it is continuous. -/
theorem passPow_grad (hb : ContDiff ℝ 2 b) (hs : ∀ ω ∈ Ω, 0 ≤ ω.1) (hb0 : ∀ ω ∈ Ω, 0 < b ω) (hb2 : ∀ ω ∈ Ω, 2 * ω.1 ≤ b ω) (hd : d < 0) :
    GradOn Ω (fun ω => passPow ω.1 (b ω) d) (passGrad b d) := by
  have hdb : Differentiable ℝ b := hb.differentiable (by norm_num)
  have hcW : Continuous fun ω : ℝ × ℝ => 1 + ω.1 * d := by fun_prop
  have aheadev : ∀ ω : ℝ × ℝ, 0 < 1 + ω.1 * d → (fun ω : ℝ × ℝ => passPow ω.1 (b ω) d) =ᶠ[𝓝 ω] fun ω => exp (b ω * farAge ω.1 d) := fun ω h => by
    filter_upwards [hcW.continuousAt.eventually (lt_mem_nhds h)] with ω' h' using passPow_ahead _ h'
  have pastev : ∀ ω : ℝ × ℝ, 1 + ω.1 * d < 0 → (fun ω : ℝ × ℝ => passPow ω.1 (b ω) d) =ᶠ[𝓝 ω] fun _ => 0 := fun ω h => by
    filter_upwards [hcW.continuousAt.eventually (gt_mem_nhds h)] with ω' h' using passPow_past _ (le_of_lt h')
  have far2 : ∀ ω : ℝ × ℝ, 0 < 1 + ω.1 * d → ContDiffAt ℝ 2 (fun ω : ℝ × ℝ => passPow ω.1 (b ω) d) ω := fun ω h =>
    ContDiffAt.congr_of_eventuallyEq (time_contDiffAt hb h).exp (aheadev ω h)
  set G : ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ := passGrad b d with hG
  have sqbound : ∀ ω ∈ Ω, passPow ω.1 (b ω) d ≤ (max (1 + ω.1 * d) 0) ^ 2 := fun ω hω => passPow_le_sq (hs ω hω) (hb0 ω hω) (hb2 ω hω) hd.le
  have grad : ∀ ω ∈ Ω, HasFDerivWithinAt (fun ω : ℝ × ℝ => passPow ω.1 (b ω) d) (G ω) Ω ω := by
    intro ω hω
    rcases lt_trichotomy 0 (1 + ω.1 * d) with h | h | h
    · have h2 := (time_grad (hdb ω) h).exp
      refine HasFDerivAt.hasFDerivWithinAt ?_
      have h3 := h2.congr_of_eventuallyEq (aheadev ω h)
      simp only [hG, passGrad, ite_eq_left h]
      rw [passPow_ahead _ h]
      exact h3
    · -- at the passing
      simp only [hG, passGrad, ← h, lt_irrefl, ite_false]
      refine Asymptotics.IsBigO.hasFDerivWithinAt (n := 2) ?_ hω one_lt_two
      refine Asymptotics.IsBigO.of_bound (d ^ 2) ?_
      filter_upwards [self_mem_nhdsWithin] with ω' hω'
      rw [norm_eq_abs, abs_of_nonneg (passPow_nonneg _ _ _), norm_pow, norm_norm]
      refine (sqbound ω' hω').trans ?_
      have e : 1 + ω'.1 * d = (ω' - ω).1 * d := by simp; linarith
      have h4 : |max (1 + ω'.1 * d) 0| ≤ |d| * ‖ω' - ω‖ := by
        have h5 : |(ω' - ω).1| ≤ ‖ω' - ω‖ := norm_fst_le (ω' - ω)
        rw [abs_of_nonneg (le_max_right _ _), e]
        refine max_le ((le_abs_self _).trans ?_) (by positivity)
        rw [abs_mul, mul_comm]
        exact mul_le_mul_of_nonneg_left h5 (abs_nonneg d)
      calc (max (1 + ω'.1 * d) 0) ^ 2 = |max (1 + ω'.1 * d) 0| ^ 2 := (sq_abs _).symm
        _ ≤ (|d| * ‖ω' - ω‖) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h4 2
        _ = d ^ 2 * ‖ω' - ω‖ ^ 2 := by rw [mul_pow, sq_abs]
    · simp only [hG, passGrad, ite_eq_right (not_lt.mpr h.le)]
      exact ((hasFDerivAt_const (0:ℝ) ω).congr_of_eventuallyEq (pastev ω h)).hasFDerivWithinAt
  have gradc : ContinuousOn G Ω := by
    intro ω hω
    rcases lt_trichotomy 0 (1 + ω.1 * d) with h | h | h
    · have h1 : ContinuousAt (fun ω : ℝ × ℝ => passPow ω.1 (b ω) d) ω := (far2 ω h).continuousAt
      have h2 : ContinuousAt (fun ω : ℝ × ℝ => rayMean 1 (ω.1 * d)) ω :=
        ContinuousAt.comp (f := fun ω : ℝ × ℝ => ω.1 * d) (rayMean_continuousAt (by linarith) 1) (by fun_prop)
      have h3 : ContinuousAt (fun ω : ℝ × ℝ => farAge ω.1 d) ω := ContinuousAt.comp (f := fun ω : ℝ × ℝ => ω.1) (farAge_deriv h).continuousAt continuous_fst.continuousAt
      have h4 : ContinuousAt (fderiv ℝ b) ω := (hb.continuous_fderiv (by norm_num)).continuousAt
      have h5 : ContinuousAt (fun ω : ℝ × ℝ => b ω • (-(d ^ 2 * rayMean 1 (ω.1 * d))) • ContinuousLinearMap.fst ℝ ℝ ℝ) ω :=
        hdb.continuous.continuousAt.smul ((continuousAt_const.mul h2).neg.smul continuousAt_const)
      have h6 := h1.smul (h5.add (h3.smul h4))
      refine (h6.congr_of_eventuallyEq ?_).continuousWithinAt
      filter_upwards [hcW.continuousAt.eventually (lt_mem_nhds h)] with ω' h'
      simp only [hG, passGrad, ite_eq_left h']
      rfl
    · -- the gradient goes to `0` at the passing
      have hs0 : 0 < ω.1 := by
        rcases (hs ω hω).eq_or_lt with h0 | h0
        · rw [← h0] at h; linarith
        · exact h0
      have g0 : G ω = 0 := by simp only [hG, passGrad, ← h, lt_irrefl, ite_false]
      unfold ContinuousWithinAt
      rw [g0, tendsto_zero_iff_norm_tendsto_zero]
      set K : ℝ × ℝ → ℝ := fun ω => max (1 + ω.1 * d) 0 * (|b ω| * (|d| / ω.1 + 1 / ω.1 ^ 2) + 1 / ω.1 * ‖fderiv ℝ b ω‖) with hK
      have hKc : ContinuousAt K ω := by
        have h4 : ContinuousAt (fderiv ℝ b) ω := (hb.continuous_fderiv (by norm_num)).continuousAt
        have h5 : ContinuousAt (fun ω : ℝ × ℝ => ω.1) ω := continuous_fst.continuousAt
        exact (hcW.continuousAt.max continuousAt_const).mul ((hdb.continuous.continuousAt.abs.mul ((continuousAt_const.div h5 hs0.ne').add
          (continuousAt_const.div (h5.pow 2) (pow_pos hs0 2).ne'))).add ((continuousAt_const.div h5 hs0.ne').mul h4.norm))
      have hK0 : K ω = 0 := by simp only [hK, ← h]; simp
      have hlim : Tendsto K (𝓝[Ω] ω) (𝓝 0) := by rw [← hK0]; exact hKc.continuousWithinAt
      refine squeeze_zero' (Eventually.of_forall fun ω => norm_nonneg _) ?_ hlim
      have hpos : ∀ᶠ ω' : ℝ × ℝ in 𝓝[Ω] ω, 0 < ω'.1 := (continuous_fst.continuousAt.eventually (lt_mem_nhds hs0)).filter_mono nhdsWithin_le_nhds
      filter_upwards [self_mem_nhdsWithin, hpos] with ω' hω' hs'
      by_cases h' : 0 < 1 + ω'.1 * d
      · have hW1 : 1 + ω'.1 * d ≤ 1 := by nlinarith
        simp only [hG, passGrad, timeGrad, ite_eq_left h', hK, max_eq_left h'.le]
        set W := 1 + ω'.1 * d with hW
        have hP := sqbound ω' hω'
        rw [max_eq_left h'.le] at hP
        have hP0 := passPow_nonneg ω'.1 (b ω') d
        -- `|W log W| ≤ 1`
        have hlog : |W * log W| ≤ 1 := by
          have := abs_log_mul_self_lt W h' hW1
          rw [mul_comm]; exact this.le
        have hy : W * |farAge ω'.1 d| ≤ 1 / ω'.1 := by
          rw [farAge, ite_eq_right hs'.ne', abs_div, abs_of_pos hs', mul_div_assoc', div_le_div_iff_of_pos_right hs']
          rwa [abs_mul, abs_of_pos h'] at hlog
        have hy' : W * |d ^ 2 * rayMean 1 (ω'.1 * d)| ≤ |d| / ω'.1 + 1 / ω'.1 ^ 2 := by
          have hne : ω'.1 * d ≠ 0 := mul_ne_zero hs'.ne' hd.ne
          have e : W * (d ^ 2 * rayMean 1 (ω'.1 * d)) = W * log W / ω'.1 ^ 2 - d / ω'.1 := by
            rw [rayMean_one (by linarith) hne]
            have h0 : rayMean 0 (ω'.1 * d) = log W / (ω'.1 * d) := by
              rw [eq_div_iff hne, hW, ← rayMean_log (by linarith : -1 < ω'.1 * d), mul_comm]
            rw [h0]
            have h1 : W ≠ 0 := h'.ne'
            have h2 := hd.ne
            rw [← hW]
            field_simp
          have e2 : W * |d ^ 2 * rayMean 1 (ω'.1 * d)| = |W * (d ^ 2 * rayMean 1 (ω'.1 * d))| :=
            (by rw [abs_of_pos h'] : W * |d ^ 2 * rayMean 1 (ω'.1 * d)| = |W| * |d ^ 2 * rayMean 1 (ω'.1 * d)|).trans (abs_mul _ _).symm
          rw [e2, e]
          refine (abs_sub _ _).trans ?_
          rw [abs_div, abs_div, abs_of_pos hs', abs_of_pos (by positivity : 0 < ω'.1 ^ 2), add_comm]
          gcongr
        rw [norm_smul, norm_eq_abs, abs_of_nonneg hP0]
        have n1 : ‖ContinuousLinearMap.fst ℝ ℝ ℝ‖ ≤ 1 := ContinuousLinearMap.norm_fst_le ℝ ℝ ℝ
        have n2 : ‖b ω' • (-(d ^ 2 * rayMean 1 (ω'.1 * d))) • ContinuousLinearMap.fst ℝ ℝ ℝ + farAge ω'.1 d • fderiv ℝ b ω'‖ ≤
            |b ω'| * |d ^ 2 * rayMean 1 (ω'.1 * d)| + |farAge ω'.1 d| * ‖fderiv ℝ b ω'‖ := by
          refine (norm_add_le _ _).trans ?_
          rw [norm_smul, norm_smul, norm_smul, norm_eq_abs, norm_eq_abs, norm_eq_abs, abs_neg]
          have := mul_le_mul_of_nonneg_left n1 (mul_nonneg (abs_nonneg (b ω')) (abs_nonneg (d ^ 2 * rayMean 1 (ω'.1 * d))))
          linarith [this]
        have hX0 : 0 ≤ |b ω'| * |d ^ 2 * rayMean 1 (ω'.1 * d)| + |farAge ω'.1 d| * ‖fderiv ℝ b ω'‖ := by positivity
        calc passPow ω'.1 (b ω') d * _ ≤ W ^ 2 * (|b ω'| * |d ^ 2 * rayMean 1 (ω'.1 * d)| + |farAge ω'.1 d| * ‖fderiv ℝ b ω'‖) :=
              mul_le_mul hP n2 (norm_nonneg _) (by positivity)
          _ = W * (|b ω'| * (W * |d ^ 2 * rayMean 1 (ω'.1 * d)|) + (W * |farAge ω'.1 d|) * ‖fderiv ℝ b ω'‖) := by ring
          _ ≤ W * (|b ω'| * (|d| / ω'.1 + 1 / ω'.1 ^ 2) + 1 / ω'.1 * ‖fderiv ℝ b ω'‖) := by gcongr
      · simp only [hG, passGrad, ite_eq_right h', norm_zero, hK, max_eq_right (not_lt.mp h'), zero_mul, le_refl]
    · have h1 : G =ᶠ[𝓝 ω] fun _ => 0 := by
        filter_upwards [hcW.continuousAt.eventually (gt_mem_nhds h)] with ω' h'
        simp only [hG, passGrad, ite_eq_right (not_lt.mpr (le_of_lt h'))]
      exact (continuousAt_const.congr h1.symm).continuousWithinAt
  exact ⟨gradc, grad⟩

/-- **The power is smooth on such a cell.** -/
theorem passPow_smooth (hb : ContDiff ℝ 2 b) (hs : ∀ ω ∈ Ω, 0 ≤ ω.1) (hb0 : ∀ ω ∈ Ω, 0 < b ω) (hb2 : ∀ ω ∈ Ω, 2 * ω.1 ≤ b ω) (hd : d < 0) :
    Smooth Ω fun ω => passPow ω.1 (b ω) d := by
  have hcW : Continuous fun ω : ℝ × ℝ => 1 + ω.1 * d := by fun_prop
  have pastev : ∀ ω : ℝ × ℝ, 1 + ω.1 * d < 0 → (fun ω : ℝ × ℝ => passPow ω.1 (b ω) d) =ᶠ[𝓝 ω] fun _ => 0 := fun ω h => by
    filter_upwards [hcW.continuousAt.eventually (gt_mem_nhds h)] with ω' h' using passPow_past _ (le_of_lt h')
  have far2 : ∀ ω : ℝ × ℝ, 0 < 1 + ω.1 * d → ContDiffAt ℝ 2 (fun ω : ℝ × ℝ => passPow ω.1 (b ω) d) ω := fun ω h => by
    refine ContDiffAt.congr_of_eventuallyEq (time_contDiffAt hb h).exp ?_
    filter_upwards [hcW.continuousAt.eventually (lt_mem_nhds h)] with ω' h' using passPow_ahead _ h'
  obtain ⟨gradc, grad⟩ := passPow_grad hb hs hb0 hb2 hd
  refine ⟨?_, ?_⟩
  · have h1 : ContDiffOn ℝ (0 + 1) (fun ω : ℝ × ℝ => passPow ω.1 (b ω) d) Ω := by
      rw [contDiffOn_succ_iff_hasFDerivWithinAt (by simp)]
      intro ω hω
      refine ⟨Ω, by rw [insert_eq_of_mem hω]; exact self_mem_nhdsWithin, by simp, passGrad b d, grad, contDiffOn_zero.mpr gradc⟩
    simpa using h1
  · intro ω0 h0 ω hω
    have hline : ContDiff ℝ 2 fun t : ℝ => ω0 + t • (ω - ω0) := contDiff_const.add (contDiff_id.smul contDiff_const)
    have hW : ∀ t : ℝ, 1 + (ω0 + t • (ω - ω0)).1 * d = 1 + ω0.1 * d + t * ((ω - ω0).1 * d) := fun t => by simp; ring
    have away : ∀ t : ℝ, 1 + (ω0 + t • (ω - ω0)).1 * d ≠ 0 → ContDiffAt ℝ 2 (fun t : ℝ => passPow (ω0 + t • (ω - ω0)).1 (b (ω0 + t • (ω - ω0))) d) t := fun t ht => by
      rcases lt_or_gt_of_ne ht with h | h
      · have h1 : ContDiffAt ℝ 2 (fun ω : ℝ × ℝ => passPow ω.1 (b ω) d) (ω0 + t • (ω - ω0)) := contDiffAt_const.congr_of_eventuallyEq (pastev _ h)
        exact ContDiffAt.comp (f := fun t : ℝ => ω0 + t • (ω - ω0)) t h1 hline.contDiffAt
      · exact ContDiffAt.comp (f := fun t : ℝ => ω0 + t • (ω - ω0)) t (far2 _ h) hline.contDiffAt
    by_cases hδ : (ω - ω0).1 * d = 0
    · refine ⟨∅, fun t _ _ => ?_⟩
      by_cases ht : 1 + (ω0 + t • (ω - ω0)).1 * d = 0
      · have h0 : 1 + ω0.1 * d = 0 := by rw [hW, hδ] at ht; linarith
        have e : (fun t : ℝ => passPow (ω0 + t • (ω - ω0)).1 (b (ω0 + t • (ω - ω0))) d) = fun _ => 0 := funext fun t => passPow_past _ (by rw [hW, hδ, h0]; simp)
        rw [e]; exact contDiffAt_const
      · exact away t ht
    · refine ⟨{-(1 + ω0.1 * d) / ((ω - ω0).1 * d)}, fun t _ hE => away t fun h => hE ?_⟩
      rw [Finset.mem_singleton, eq_div_iff hδ]
      rw [hW] at h
      linarith

/-- An age that the offset does not reach on the cell has a smooth power as well, for any shape. -/
lemma passPow_smooth_ahead (hΩ : Convex ℝ Ω) (hb : Smooth Ω b) (h : ∀ ω ∈ Ω, 0 < 1 + ω.1 * d) : Smooth Ω fun ω => passPow ω.1 (b ω) d :=
  ((hb.mul (Smooth.age hΩ h)).exp hΩ).congr hΩ fun ω hω => passPow_ahead _ (h ω hω)

end Passing

/-! ## Theorem 11e (c): the log of a stretch -/

/-- The log of the stretch from the age `l` to `t`, `log((H(t) - H(l)) / e^a)`, in the ages `d` of the chart. -/
noncomputable def stretchLog (s b dl dt : ℝ) : ℝ := log (passPow s b dt - passPow s b dl)

/-- It is that, for any `a`. -/
lemma stretchLog_is (s a b dl dt : ℝ) : log ((chartCum s a b dt - chartCum s a b dl) / exp a) = stretchLog s b dl dt := by
  rw [chartCum_scale, chartCum_scale, stretchLog]
  congr 1
  field_simp

/-- The power rises with the age, once the offset is before it. -/
lemma passPow_lt {s b dl dt : ℝ} (hs : 0 ≤ s) (hb : 0 < b) (hd : dl < dt) (ht : 0 < 1 + s * dt) : passPow s b dl < passPow s b dt := by
  rw [passPow_ahead b ht]
  rcases lt_or_ge 0 (1 + s * dl) with h | h
  · rw [passPow_ahead b h, exp_lt_exp]
    exact mul_lt_mul_of_pos_left (farAge_lt hs h hd) hb
  · rw [passPow_past b h]; exact exp_pos _

/-- **Theorem 11e (c)**: `ζ = B + log(1 - θ)`, `B = b y(t; s)` and `θ = W^β e^(-B)`, with `0 ≤ θ < 1`; and where the offset is before `l` it is the page's `b y(t) + log(1 - e^(-w))`, `w = b (y(t) - y(l))`. -/
theorem stretchLog_eq {s b dl dt : ℝ} (hs : 0 ≤ s) (hb : 0 < b) (hd : dl < dt) (ht : 0 < 1 + s * dt) :
    0 ≤ passPow s b dl * exp (-(b * farAge s dt)) ∧ passPow s b dl * exp (-(b * farAge s dt)) < 1 ∧
      stretchLog s b dl dt = b * farAge s dt + log (1 - passPow s b dl * exp (-(b * farAge s dt))) ∧
      (0 < 1 + s * dl → stretchLog s b dl dt = b * farAge s dt + log (1 - exp (-(b * (farAge s dt - farAge s dl))))) := by
  have h1 := passPow_lt hs hb hd ht
  have h0 := passPow_nonneg s b dl
  have e : exp (b * farAge s dt) * exp (-(b * farAge s dt)) = 1 := by rw [← exp_add]; simp
  have h2 : passPow s b dl * exp (-(b * farAge s dt)) < 1 := by
    rw [passPow_ahead b ht] at h1
    have := mul_lt_mul_of_pos_right h1 (exp_pos (-(b * farAge s dt)))
    rwa [e] at this
  have h3 : stretchLog s b dl dt = b * farAge s dt + log (1 - passPow s b dl * exp (-(b * farAge s dt))) := by
    rw [stretchLog, passPow_ahead b ht]
    have e2 : exp (b * farAge s dt) - passPow s b dl = exp (b * farAge s dt) * (1 - passPow s b dl * exp (-(b * farAge s dt))) := by
      rw [mul_sub, mul_one, mul_left_comm, e, mul_one]
    rw [e2, log_mul (exp_ne_zero _) (by linarith), log_exp]
  refine ⟨mul_nonneg h0 (exp_nonneg _), h2, h3, fun h => ?_⟩
  rw [h3, passPow_ahead b h, ← exp_add]
  congr 3; ring_nf

open Classical in
/-- `σ = W^(β - 2) e^(-B) / (1 - θ)`, and `0` where `W = 0`. -/
noncomputable def sigmaAt (s b dl dt : ℝ) : ℝ :=
  if 0 < 1 + s * dl then (1 + s * dl) ^ (b / s - 2) * exp (-(b * farAge s dt)) / (1 - passPow s b dl * exp (-(b * farAge s dt))) else 0

/-- `σ W² = θ / (1 - θ)`. -/
lemma sigmaAt_sq {s b dl dt : ℝ} (hs : 0 < s) (h : 0 < 1 + s * dl) :
    sigmaAt s b dl dt * (1 + s * dl) ^ 2 = passPow s b dl * exp (-(b * farAge s dt)) / (1 - passPow s b dl * exp (-(b * farAge s dt))) := by
  have e : (1 + s * dl) ^ (b / s - 2) * (1 + s * dl) ^ 2 = passPow s b dl := by
    have h2 : passPow s b dl = (1 + s * dl) ^ (b / s) := by
      rw [passPow_ahead b h, rpow_def_of_pos h, farAge, ite_eq_right hs.ne']; congr 1; ring
    rw [h2, ← rpow_natCast, ← rpow_add h]; norm_num
  rw [sigmaAt, ite_eq_left h, ← e]
  ring

section Stretch

variable {Ω : Set (ℝ × ℝ)} {b : ℝ × ℝ → ℝ} {dl dt : ℝ}

/-- **Theorem 11e (c): the log of a stretch is smooth** on a cell with `β = b / s ≥ 2` on which the offset does not reach `t`, also where it passes `l`. -/
theorem stretchLog_smooth (hΩ : Convex ℝ Ω) (hb : ContDiff ℝ 2 b) (hs : ∀ ω ∈ Ω, 0 ≤ ω.1) (hb0 : ∀ ω ∈ Ω, 0 < b ω) (hb2 : ∀ ω ∈ Ω, 2 * ω.1 ≤ b ω) (hl : dl < 0) (hd : dl < dt)
    (ht : ∀ ω ∈ Ω, 0 < 1 + ω.1 * dt) : Smooth Ω fun ω => stretchLog ω.1 (b ω) dl dt :=
  ((passPow_smooth_ahead hΩ (.of_contDiff hb) ht).sub (passPow_smooth hb hs hb0 hb2 hl)).log hΩ fun ω hω => by linarith [passPow_lt (hs ω hω) (hb0 ω hω) hd (ht ω hω)]

/-- **Theorem 11e (c): its gradient**, `∂ζ = ∂B + σ W Δ` with `Δ = W (∂B - ∂G)`, `G = b y(l; s)`, all over the cell. The `σ` term is `0` where the offset is at `l` or past it. -/
theorem stretchLog_grad (hb : ContDiff ℝ 2 b) (hs : ∀ ω ∈ Ω, 0 < ω.1) (hb0 : ∀ ω ∈ Ω, 0 < b ω) (hb2 : ∀ ω ∈ Ω, 2 * ω.1 ≤ b ω) (hl : dl < 0) (hd : dl < dt)
    (ht : ∀ ω ∈ Ω, 0 < 1 + ω.1 * dt) {ω : ℝ × ℝ} (hω : ω ∈ Ω) :
    HasFDerivWithinAt (fun ω => stretchLog ω.1 (b ω) dl dt)
      (timeGrad b dt ω + (sigmaAt ω.1 (b ω) dl dt * (1 + ω.1 * dl)) • (1 + ω.1 * dl) • (timeGrad b dt ω - timeGrad b dl ω)) Ω ω := by
  have hdb : Differentiable ℝ b := hb.differentiable (by norm_num)
  have h1 := (passPow_grad hb (fun ω hω => (hs ω hω).le) hb0 hb2 hl).2 ω hω
  have hpos := passPow_lt (hs ω hω).le (hb0 ω hω) hd (ht ω hω)
  have h2 : HasFDerivWithinAt (fun ω => passPow ω.1 (b ω) dt) (passPow ω.1 (b ω) dt • timeGrad b dt ω) Ω ω := by
    have h3 := (time_grad (hdb ω) (ht ω hω)).exp.hasFDerivWithinAt (s := Ω)
    rw [← passPow_ahead _ (ht ω hω)] at h3
    exact h3.congr (fun ω' hω' => passPow_ahead _ (ht ω' hω')) (passPow_ahead _ (ht ω hω))
  have h4 := (h2.sub h1).log (by linarith : passPow ω.1 (b ω) dt - passPow ω.1 (b ω) dl ≠ 0)
  refine h4.congr_fderiv ?_
  change (passPow ω.1 (b ω) dt - passPow ω.1 (b ω) dl)⁻¹ • (passPow ω.1 (b ω) dt • timeGrad b dt ω - passGrad b dl ω) = _
  have hD : passPow ω.1 (b ω) dt - passPow ω.1 (b ω) dl ≠ 0 := by linarith
  rcases lt_or_ge 0 (1 + ω.1 * dl) with h | h
  · have e1 : passPow ω.1 (b ω) dl * exp (-(b ω * farAge ω.1 dt)) / (1 - passPow ω.1 (b ω) dl * exp (-(b ω * farAge ω.1 dt))) =
        passPow ω.1 (b ω) dl / (passPow ω.1 (b ω) dt - passPow ω.1 (b ω) dl) := by
      have h5 := (stretchLog_eq (hs ω hω).le (hb0 ω hω) hd (ht ω hω)).2.1
      have e : passPow ω.1 (b ω) dt * exp (-(b ω * farAge ω.1 dt)) = 1 := by rw [passPow_ahead _ (ht ω hω), ← exp_add]; simp
      rw [div_eq_div_iff (by linarith) hD]
      linear_combination passPow ω.1 (b ω) dl * e
    rw [smul_smul, mul_assoc, ← sq, sigmaAt_sq (hs ω hω) h, e1, passGrad, ite_eq_left h]
    refine ContinuousLinearMap.ext fun v => ?_
    simp only [_root_.add_apply, _root_.sub_apply, _root_.smul_apply, smul_eq_mul]
    field_simp
    ring
  · have e0 : passPow ω.1 (b ω) dl = 0 := passPow_past _ h
    rw [passGrad, ite_eq_right (not_lt.mpr h), sigmaAt, ite_eq_right (not_lt.mpr h), zero_mul, zero_smul, add_zero, sub_zero, e0, sub_zero, smul_smul, inv_mul_cancel₀, one_smul]
    rw [passPow_ahead _ (ht ω hω)]; exact exp_ne_zero _

/-- **Theorem 11e (c): its second derivatives** where the offset is before `l`, in any two directions `i` and `j`:
`∂ᵢⱼζ = ∂ᵢⱼB + σ (W² ∂ᵢⱼB - W² ∂ᵢⱼG) - σ / (1 - θ) Δᵢ Δⱼ`. Past `l` it is `∂ᵢⱼB`, as `ζ = B` there (`stretchLog_past`). -/
theorem stretchLog_second (hb : ContDiff ℝ 2 b) {ω : ℝ × ℝ} (hs : 0 < ω.1) (hb0 : 0 < b ω) (hd : dl < dt) (hW : 0 < 1 + ω.1 * dl) (i j : ℝ × ℝ) :
    HasDerivAt (fun τ : ℝ => fderiv ℝ (fun ω => stretchLog ω.1 (b ω) dl dt) (ω + τ • j) i)
      (fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dt) ω j i +
        sigmaAt ω.1 (b ω) dl dt * ((1 + ω.1 * dl) ^ 2 * fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dt) ω j i -
          (1 + ω.1 * dl) ^ 2 * fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dl) ω j i) -
        sigmaAt ω.1 (b ω) dl dt / (1 - passPow ω.1 (b ω) dl * exp (-(b ω * farAge ω.1 dt))) *
          (((1 + ω.1 * dl) * (timeGrad b dt ω i - timeGrad b dl ω i)) * ((1 + ω.1 * dl) * (timeGrad b dt ω j - timeGrad b dl ω j)))) 0 := by
  have hdb : Differentiable ℝ b := hb.differentiable (by norm_num)
  have ht : 0 < 1 + ω.1 * dt := by nlinarith
  set B : ℝ × ℝ → ℝ := fun ω => b ω * farAge ω.1 dt with hB
  set G : ℝ × ℝ → ℝ := fun ω => b ω * farAge ω.1 dl with hG
  have line0 : ω + (0:ℝ) • j = ω := by simp
  have lineD : HasDerivAt (fun τ : ℝ => ω + τ • j) j 0 := line_deriv ω j 0
  have lineC : ContinuousAt (fun τ : ℝ => ω + τ • j) 0 := lineD.continuousAt
  -- near `ω` the offset is before both ages
  have near : ∀ᶠ ω' in 𝓝 ω, 0 < 1 + ω'.1 * dl ∧ 0 < 1 + ω'.1 * dt ∧ 0 < ω'.1 ∧ 0 < b ω' := by
    have h1 : Continuous fun ω : ℝ × ℝ => 1 + ω.1 * dl := by fun_prop
    have h2 : Continuous fun ω : ℝ × ℝ => 1 + ω.1 * dt := by fun_prop
    exact (h1.continuousAt.eventually (lt_mem_nhds hW)).and ((h2.continuousAt.eventually (lt_mem_nhds ht)).and
      ((continuous_fst.continuousAt.eventually (lt_mem_nhds hs)).and (hdb.continuous.continuousAt.eventually (lt_mem_nhds hb0))))
  -- the gradient near `ω`
  have gradz : ∀ᶠ ω' in 𝓝 ω, fderiv ℝ (fun ω => stretchLog ω.1 (b ω) dl dt) ω' i =
      timeGrad b dt ω' i + exp (G ω' - B ω') / (1 - exp (G ω' - B ω')) * (timeGrad b dt ω' i - timeGrad b dl ω' i) := by
    filter_upwards [near.eventually_nhds] with ω' hn
    obtain ⟨n1, n2, n3, n4⟩ := hn.self_of_nhds
    have hlt : exp (G ω' - B ω') < 1 := by
      rw [exp_lt_one_iff]
      have := mul_lt_mul_of_pos_left (farAge_lt n3.le n1 hd) n4
      simp only [hB, hG]; linarith
    have g1 := time_grad (d := dt) (hdb ω') n2
    have g2 := time_grad (d := dl) (hdb ω') n1
    have g3 := g1.add (((g2.sub g1).exp.const_sub 1).log (by
      change (1 : ℝ) - exp (G ω' - B ω') ≠ 0
      linarith))
    have e : (fun ω => stretchLog ω.1 (b ω) dl dt) =ᶠ[𝓝 ω'] fun ω => B ω + log (1 - exp (G ω - B ω)) := by
      filter_upwards [hn] with ω'' h''
      obtain ⟨k1, k2, k3, k4⟩ := h''
      rw [(stretchLog_eq k3.le k4 hd k2).2.2.2 k1]
      simp only [hB, hG]
      congr 3; ring_nf
    rw [(g3.congr_of_eventuallyEq e).fderiv]
    change (timeGrad b dt ω' + (1 - exp (G ω' - B ω'))⁻¹ • -(exp (G ω' - B ω') • (timeGrad b dl ω' - timeGrad b dt ω'))) i = _
    simp only [_root_.add_apply, _root_.sub_apply, _root_.smul_apply, _root_.neg_apply, smul_eq_mul]
    have : (1:ℝ) - exp (G ω' - B ω') ≠ 0 := by linarith
    field_simp
    ring
  -- the derivatives of its parts along the line
  have second : ∀ d : ℝ, 0 < 1 + ω.1 * d → HasDerivAt (fun τ : ℝ => timeGrad b d (ω + τ • j) i) (fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 d) ω j i) 0 := fun d h => by
    have h1 : ContDiffAt ℝ 1 (fderiv ℝ fun ω : ℝ × ℝ => b ω * farAge ω.1 d) ω := (time_contDiffAt hb h).fderiv_right (by norm_num)
    have h2 : HasFDerivAt (fderiv ℝ fun ω : ℝ × ℝ => b ω * farAge ω.1 d) (fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 d) ω) (ω + (0:ℝ) • j) := by
      rw [line0]; exact (h1.differentiableAt (by norm_num)).hasFDerivAt
    have h3 : HasDerivAt (fun τ : ℝ => fderiv ℝ (fun ω : ℝ × ℝ => b ω * farAge ω.1 d) (ω + τ • j)) (fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 d) ω j) 0 :=
      HasFDerivAt.comp_hasDerivAt (f := fun τ : ℝ => ω + τ • j) 0 h2 lineD
    have h4 := h3.clm_apply (hasDerivAt_const (0:ℝ) i)
    have h5 : HasDerivAt (fun τ : ℝ => fderiv ℝ (fun ω : ℝ × ℝ => b ω * farAge ω.1 d) (ω + τ • j) i) (fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 d) ω j i) 0 := by simpa using h4
    refine h5.congr_of_eventuallyEq ?_
    have h6 : Continuous fun ω : ℝ × ℝ => 1 + ω.1 * d := by fun_prop
    have h7 : ∀ᶠ ω' in 𝓝 (ω + (0:ℝ) • j), 0 < 1 + ω'.1 * d := by rw [line0]; exact h6.continuousAt.eventually (lt_mem_nhds h)
    filter_upwards [lineC.eventually h7] with τ hτ
    rw [(time_grad (hdb _) hτ).fderiv]
  have along : ∀ d : ℝ, 0 < 1 + ω.1 * d → HasDerivAt (fun τ : ℝ => b (ω + τ • j) * farAge (ω + τ • j).1 d) (timeGrad b d ω j) 0 := fun d h => by
    have h1 : HasFDerivAt (fun ω : ℝ × ℝ => b ω * farAge ω.1 d) (timeGrad b d ω) (ω + (0:ℝ) • j) := by rw [line0]; exact time_grad (hdb ω) h
    exact HasFDerivAt.comp_hasDerivAt (f := fun τ : ℝ => ω + τ • j) 0 h1 lineD
  have hlt : exp (G ω - B ω) < 1 := by
    rw [exp_lt_one_iff]
    have := mul_lt_mul_of_pos_left (farAge_lt hs.le hW hd) hb0
    simp only [hB, hG]; linarith
  have hne : (1:ℝ) - exp (G ω - B ω) ≠ 0 := by linarith
  have hu : HasDerivAt (fun τ : ℝ => exp (G (ω + τ • j) - B (ω + τ • j))) (exp (G ω - B ω) * (timeGrad b dl ω j - timeGrad b dt ω j)) 0 := by
    have h1 := ((along dl hW).sub (along dt ht)).exp
    simpa [hB, hG] using h1
  have hr := hu.div (hu.const_sub 1) (by rw [line0]; exact hne)
  have hall := (second dt ht).add (hr.mul ((second dt ht).sub (second dl hW)))
  have hnear : ∀ᶠ τ : ℝ in 𝓝 0, fderiv ℝ (fun ω => stretchLog ω.1 (b ω) dl dt) (ω + τ • j) i =
      timeGrad b dt (ω + τ • j) i + exp (G (ω + τ • j) - B (ω + τ • j)) / (1 - exp (G (ω + τ • j) - B (ω + τ • j))) * (timeGrad b dt (ω + τ • j) i - timeGrad b dl (ω + τ • j) i) := by
    have h1 := lineC.tendsto
    rw [line0] at h1
    exact h1.eventually gradz
  refine (hall.congr_of_eventuallyEq hnear).congr_deriv ?_
  have e1 : passPow ω.1 (b ω) dl * exp (-(b ω * farAge ω.1 dt)) = exp (G ω - B ω) := by rw [passPow_ahead _ hW, ← exp_add]; congr 1
  have e2 : sigmaAt ω.1 (b ω) dl dt * (1 + ω.1 * dl) ^ 2 = exp (G ω - B ω) / (1 - exp (G ω - B ω)) := by rw [sigmaAt_sq hs hW, e1]
  rw [e1]
  simp only [line0, Pi.sub_apply, Pi.div_apply]
  have e3 : ∀ X Y : ℝ, sigmaAt ω.1 (b ω) dl dt * ((1 + ω.1 * dl) ^ 2 * X - (1 + ω.1 * dl) ^ 2 * Y) = exp (G ω - B ω) / (1 - exp (G ω - B ω)) * (X - Y) := fun X Y => by rw [← e2]; ring
  have e4 : ∀ X Y : ℝ, sigmaAt ω.1 (b ω) dl dt / (1 - exp (G ω - B ω)) * (((1 + ω.1 * dl) * X) * ((1 + ω.1 * dl) * Y)) =
      exp (G ω - B ω) / (1 - exp (G ω - B ω)) / (1 - exp (G ω - B ω)) * (X * Y) := fun X Y => by rw [← e2]; ring
  rw [e3, e4]
  field_simp
  ring

/-- Past `l` the log of the stretch is that from the start, `B`. -/
lemma stretchLog_past {s b : ℝ} (h : 1 + s * dl ≤ 0) (ht : 0 < 1 + s * dt) : stretchLog s b dl dt = b * farAge s dt := by
  rw [stretchLog, passPow_past _ h, sub_zero, passPow_ahead _ ht, log_exp]

/-- **Theorem 11e (c): the three products with `W`** that keep the derivatives bounded as the offset comes to the age: `W y`, `W ∂y` and `W² ∂²y`, `∂` the derivative in `s`. -/
theorem passed_products {s d : ℝ} (hs : 0 < s) (hW : 0 < 1 + s * d) :
    (1 + s * d) * farAge s d = (1 + s * d) * log (1 + s * d) / s ∧
      (1 + s * d) * deriv (fun s => farAge s d) s = d / s - (1 + s * d) * log (1 + s * d) / s ^ 2 ∧
      (1 + s * d) ^ 2 * deriv (deriv fun s => farAge s d) s = -d ^ 2 / s - 2 * d * (1 + s * d) / s ^ 2 + 2 * (1 + s * d) ^ 2 * log (1 + s * d) / s ^ 3 := by
  have e2 : deriv (fun s => farAge s d) =ᶠ[𝓝 s] fun s => -(d ^ 2 * rayMean 1 (s * d)) := by
    have h : Continuous fun s : ℝ => 1 + s * d := by fun_prop
    filter_upwards [h.continuousAt.eventually (lt_mem_nhds hW)] with s' h' using (farAge_deriv h').deriv
  rw [e2.deriv_eq, (farAge_deriv2 hW).deriv, (farAge_deriv hW).deriv, farAge, ite_eq_right hs.ne']
  rcases eq_or_ne d 0 with rfl | hd
  · simp
  · have hne : s * d ≠ 0 := mul_ne_zero hs.ne' hd
    have h0 : rayMean 0 (s * d) = log (1 + s * d) / (s * d) := by rw [eq_div_iff hne, mul_comm, rayMean_log (by linarith)]
    have hW' := hW.ne'
    refine ⟨by ring, ?_, ?_⟩
    · rw [rayMean_one (by linarith) hne, h0]; field_simp; ring
    · rw [rayMean_two (by linarith) hne, rayMean_one (by linarith) hne, h0]; field_simp; ring

/-- **Theorem 11e (c): all of it is bounded.** `W log W` and `W² log W` are at most `1` in size on the way to the passing, and for shapes of 2 or more `σ` is at most `e^(-B) / (1 - θ̄)` where `θ ≤ θ̄ < 1`. -/
theorem passed_bounds {s b θ : ℝ} (hs : 0 < s) (hb2 : 2 * s ≤ b) (hl : dl < 0) (hW : 0 < 1 + s * dl) (hθ : passPow s b dl * exp (-(b * farAge s dt)) ≤ θ) (hθ1 : θ < 1) :
    |(1 + s * dl) * log (1 + s * dl)| ≤ 1 ∧ |(1 + s * dl) ^ 2 * log (1 + s * dl)| ≤ 1 ∧ 0 ≤ sigmaAt s b dl dt ∧ sigmaAt s b dl dt ≤ exp (-(b * farAge s dt)) / (1 - θ) := by
  have hW1 : 1 + s * dl ≤ 1 := by nlinarith
  have h1 : |(1 + s * dl) * log (1 + s * dl)| ≤ 1 := by rw [mul_comm]; exact (abs_log_mul_self_lt _ hW hW1).le
  have hx : 0 ≤ b / s - 2 := by rw [sub_nonneg, le_div_iff₀ hs]; exact hb2
  have hp : 0 ≤ (1 + s * dl) ^ (b / s - 2) := rpow_nonneg hW.le _
  have hp1 : (1 + s * dl) ^ (b / s - 2) ≤ 1 := rpow_le_one hW.le hW1 hx
  refine ⟨h1, ?_, ?_, ?_⟩
  · rw [sq, mul_assoc, abs_mul, abs_of_pos hW]
    nlinarith [abs_nonneg ((1 + s * dl) * log (1 + s * dl))]
  · rw [sigmaAt, ite_eq_left hW]
    exact div_nonneg (mul_nonneg hp (exp_nonneg _)) (by linarith)
  · rw [sigmaAt, ite_eq_left hW]
    have h2 := exp_pos (-(b * farAge s dt))
    exact div_le_div₀ h2.le (by nlinarith) (by linarith) (by linarith)

end Stretch

end Surpyval.OffsetWindow
