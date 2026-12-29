import Mathlib

/-!
# One peak with a limited share, for the families that are exponential in some parameters

Lemma 2 and Theorem 5 of `docs/proofs/limited_share.rst`. The density of a unit that can fail is `k(x) exp (e θ x - A θ)`, where `e θ x` is linear in the parameters `θ`, `κ` is the measure `k(x) dx` on the support, and `A θ = log ∫ exp (e θ x) dκ`. A share `p = exp φ`, `φ ≤ 0`, of the units can fail.
The data are failures at known times and units still running.

* `logSum_strictConvex` (Lemma 2): `log ∫_{x ≤ c} exp (e θ x) dκ` is strictly convex in `θ`, if no two members have a constant ratio of densities up to `c`.
* `only_highest` (Theorem 5): a peak is the only highest point; there is no other peak, nor any other place at which the slopes are 0 (or that in `φ` above 0 with `φ = 0`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.LateShareNatural

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- `B` of the page: the log of the integral, over a measure. -/
noncomputable def logSum (κ : Measure ℝ) (e : E →ₗ[ℝ] (ℝ → ℝ)) (θ : E) : ℝ := log (∫ x, exp (e θ x) ∂κ)

/-- What is asked of the measure for the parameters of `Θ`: finite integrals, some weight, and that two members differ by more than a factor. -/
structure Spread (κ : Measure ℝ) (e : E →ₗ[ℝ] (ℝ → ℝ)) (Θ : Set E) : Prop where
  int : ∀ θ ∈ Θ, Integrable (fun x => exp (e θ x)) κ
  ne : κ ≠ 0
  differ : ∀ θ ∈ Θ, ∀ θ' ∈ Θ, θ ≠ θ' → ∀ c : ℝ, ¬∀ᵐ x ∂κ, e θ x - e θ' x = c

lemma Spread.pos {κ : Measure ℝ} {e : E →ₗ[ℝ] (ℝ → ℝ)} {Θ : Set E} (H : Spread κ e Θ) {θ : E} (h : θ ∈ Θ) : 0 < ∫ x, exp (e θ x) ∂κ := by
  have := H.ne
  rw [integral_pos_iff_support_of_nonneg (fun x => (exp_pos _).le) (H.int θ h)]
  have : Function.support (fun x => exp (e θ x)) = Set.univ := by ext x; simp [(exp_pos _).ne']
  rw [this]; exact Measure.measure_univ_pos.mpr H.ne

/-- **Lemma 2.** -/
theorem logSum_strictConvex {κ : Measure ℝ} {e : E →ₗ[ℝ] (ℝ → ℝ)} {Θ : Set E} (hΘ : Convex ℝ Θ) (H : Spread κ e Θ) : StrictConvexOn ℝ Θ (logSum κ e) := by
  refine ⟨hΘ, fun x hx y hy hne s t hs ht hst => ?_⟩
  have hm := hΘ hx hy hs.le ht.le hst
  have p := H.pos hx
  have q := H.pos hy
  have pm := H.pos hm
  set A := logSum κ e x with hA
  set B := logSum κ e y with hB
  have eA : exp A = ∫ z, exp (e x z) ∂κ := by rw [hA]; unfold logSum; exact exp_log p
  have eB : exp B = ∫ z, exp (e y z) ∂κ := by rw [hB]; unfold logSum; exact exp_log q
  -- the arithmetic mean is above the geometric one, at each time
  set a : ℝ → ℝ := fun z => e x z - A
  set b : ℝ → ℝ := fun z => e y z - B
  have point : ∀ z, exp (s * a z + t * b z) ≤ s * exp (a z) + t * exp (b z) := fun z => by
    have := convexOn_exp.2 (mem_univ (a z)) (mem_univ (b z)) hs.le ht.le hst
    simpa only [smul_eq_mul] using this
  have strict : ∀ z, a z ≠ b z → exp (s * a z + t * b z) < s * exp (a z) + t * exp (b z) := fun z h => by
    have := strictConvexOn_exp.2 (mem_univ (a z)) (mem_univ (b z)) h hs ht hst
    simpa only [smul_eq_mul] using this
  have ia : Integrable (fun z => exp (a z)) κ := by
    refine ((H.int x hx).mul_const (exp (-A))).congr (Eventually.of_forall fun z => ?_)
    simp only [a]; rw [← exp_add]; rfl
  have ib : Integrable (fun z => exp (b z)) κ := by
    refine ((H.int y hy).mul_const (exp (-B))).congr (Eventually.of_forall fun z => ?_)
    simp only [b]; rw [← exp_add]; rfl
  have em : ∀ z, exp (s * a z + t * b z) = exp (e (s • x + t • y) z) * exp (-(s * A + t * B)) := fun z => by
    rw [← exp_add, map_add, map_smul, map_smul]
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, a, b]; congr 1; ring
  have im : Integrable (fun z => exp (s * a z + t * b z)) κ := by
    simp_rw [em]; exact (H.int _ hm).mul_const _
  have sum : ∫ z, (s * exp (a z) + t * exp (b z)) ∂κ = 1 := by
    rw [integral_add (ia.const_mul s) (ib.const_mul t), integral_const_mul, integral_const_mul]
    have k1 : ∫ z, exp (a z) ∂κ = 1 := by
      have : ∀ z, exp (a z) = exp (e x z) * exp (-A) := fun z => by rw [← exp_add]; rfl
      simp_rw [this]; rw [integral_mul_const, ← eA, ← exp_add]; simp
    have k2 : ∫ z, exp (b z) ∂κ = 1 := by
      have : ∀ z, exp (b z) = exp (e y z) * exp (-B) := fun z => by rw [← exp_add]; rfl
      simp_rw [this]; rw [integral_mul_const, ← eB, ← exp_add]; simp
    rw [k1, k2]; linarith
  have lt : ∫ z, exp (s * a z + t * b z) ∂κ < 1 := by
    rw [← sum]
    refine lt_of_le_of_ne (integral_mono im ((ia.const_mul s).add (ib.const_mul t)) point) fun heq => ?_
    have z0 : ∫ z, (s * exp (a z) + t * exp (b z) - exp (s * a z + t * b z)) ∂κ = 0 := by
      have := integral_sub (f := fun z => s * exp (a z) + t * exp (b z)) (g := fun z => exp (s * a z + t * b z)) ((ia.const_mul s).add (ib.const_mul t)) im
      rw [this, heq, sub_self]
    have ae := (integral_eq_zero_iff_of_nonneg (fun z => sub_nonneg.mpr (point z)) (((ia.const_mul s).add (ib.const_mul t)).sub im)).mp z0
    refine H.differ x hx y hy hne (A - B) (ae.mono fun z hz => ?_)
    by_contra hcon
    have hz : s * exp (a z) + t * exp (b z) - exp (s * a z + t * b z) = 0 := hz
    have := strict z fun h => hcon (by simp only [a, b] at h; linarith)
    linarith
  simp_rw [em] at lt
  rw [integral_mul_const] at lt
  have l := log_lt_log (mul_pos pm (exp_pos _)) lt
  rw [log_mul pm.ne' (exp_ne_zero _), log_exp, log_one] at l
  simp only [smul_eq_mul]
  change log _ < _
  linarith

/-! ## The likelihood -/

/-- A member: its parameters and the log of the share. `fails` are the failures, a time and a weight each, `runs` the units still running. -/
structure Data where
  fails : List (ℝ × ℝ)
  runs : List (ℝ × ℝ)

/-- `log F(c)` -/
noncomputable def logF (κ : Measure ℝ) (e : E →ₗ[ℝ] (ℝ → ℝ)) (c : ℝ) (θ : E) : ℝ := logSum (κ.restrict (Set.Iic c)) e θ - logSum κ e θ

/-- The log-likelihood, but for the numbers `log k(x)`: a failure at `x` adds `φ + log f(x)`, a unit running at `c` adds `log (1 - p F(c))`. -/
noncomputable def lik (κ : Measure ℝ) (e : E →ₗ[ℝ] (ℝ → ℝ)) (d : Data) (θ : E) (φ : ℝ) : ℝ :=
  (d.fails.map fun x => x.2 * (φ + e θ x.1 - logSum κ e θ)).sum + (d.runs.map fun c => c.2 * log (1 - exp (φ + logF κ e c.1 θ))).sum

/-- The number of failures. -/
noncomputable def failed (d : Data) : ℝ := (d.fails.map Prod.snd).sum

/-- `w_j`: what a running unit counts for, `n p F / (1 - p F)`. -/
noncomputable def weightOf (u : ℝ) : ℝ := exp u / (1 - exp u)

/-- `W`. -/
noncomputable def expected (κ : Measure ℝ) (e : E →ₗ[ℝ] (ℝ → ℝ)) (d : Data) (θ : E) (φ : ℝ) : ℝ := (d.runs.map fun c => c.2 * weightOf (φ + logF κ e c.1 θ)).sum

/-- The slopes at `(θ, φ)`, `φ ≤ 0`: the likelihood does not rise in any direction of the parameters, and that in `φ` is 0, or at least 0 with `φ = 0`. The slope in `φ` is `failed - expected` (`slope_phi`). -/
structure Flat (κ : Measure ℝ) (e : E →ₗ[ℝ] (ℝ → ℝ)) (d : Data) (Θ : Set E) (θ : E) (φ : ℝ) : Prop where
  mem : θ ∈ Θ
  le : φ ≤ 0
  along : ∀ θ' ∈ Θ, ∀ ε > 0, ∀ᶠ t : ℝ in 𝓝[>] 0, lik κ e d (θ + t • (θ' - θ)) φ ≤ lik κ e d θ φ + ε * t
  share : expected κ e d θ φ ≤ failed d
  share' : φ < 0 → expected κ e d θ φ = failed d

/-- What is asked of the family and the data. -/
structure Setting (κ : Measure ℝ) (e : E →ₗ[ℝ] (ℝ → ℝ)) (d : Data) (Θ : Set E) : Prop where
  conv : Convex ℝ Θ
  /-- `Θ` is open: from each point some way is left in each direction -/
  room : ∀ θ ∈ Θ, ∀ v : E, ∃ s : ℝ, 0 < s ∧ θ + s • v ∈ Θ
  all : Spread κ e Θ
  upto : ∀ c ∈ d.runs, Spread (κ.restrict (Set.Iic c.1)) e Θ
  /-- a running unit's time is before the end of the support -/
  beyond : ∀ c ∈ d.runs, κ (Set.Ioi c.1) ≠ 0
  fpos : ∀ x ∈ d.fails, 0 < x.2
  rpos : ∀ c ∈ d.runs, 0 < c.2
  somef : d.fails ≠ []
  somer : d.runs ≠ []

/-- `h` of the page. -/
noncomputable def left (u : ℝ) : ℝ := log (1 - exp u)

lemma left_deriv {u : ℝ} (hu : u < 0) : HasDerivAt left (-weightOf u) u := by
  have p : 0 < 1 - exp u := by have := exp_lt_one_iff.mpr hu; linarith
  refine (((Real.hasDerivAt_exp u).const_sub 1).log p.ne').congr_deriv ?_
  unfold weightOf; ring

lemma weight_mono : StrictMonoOn weightOf (Set.Iio 0) := fun u hu v hv huv => by
  have p : 0 < 1 - exp u := by have := exp_lt_one_iff.mpr hu; linarith
  have q : 0 < 1 - exp v := by have := exp_lt_one_iff.mpr hv; linarith
  have := exp_lt_exp.mpr huv
  unfold weightOf
  rw [div_lt_div_iff₀ p q]; linarith

/-- It is below its tangents, strictly away from the point. -/
lemma left_tangent {u v : ℝ} (hu : u < 0) (hv : v < 0) : left v ≤ left u - weightOf u * (v - u) ∧ (v ≠ u → left v < left u - weightOf u * (v - u)) := by
  have conc : StrictConcaveOn ℝ (Set.Iio (0:ℝ)) left := by
    refine StrictAntiOn.strictConcaveOn_of_deriv (convex_Iio 0) (fun x hx => (left_deriv hx).continuousAt.continuousWithinAt) ?_
    rw [interior_Iio]
    intro x hx y hy hxy
    rw [(left_deriv hx).deriv, (left_deriv hy).deriv]
    exact neg_lt_neg (weight_mono hx hy hxy)
  have key : v ≠ u → left v < left u - weightOf u * (v - u) := fun hne => by
    rcases lt_or_gt_of_ne hne with h | h
    · have := StrictConcaveOn.lt_slope_of_hasDerivAt conc hv hu h (left_deriv hu)
      rw [slope_def_field, lt_div_iff₀ (by linarith)] at this
      linarith
    · have := StrictConcaveOn.slope_lt_of_hasDerivAt conc hu hv h (left_deriv hu)
      rw [slope_def_field, div_lt_iff₀ (by linarith)] at this
      linarith
  refine ⟨?_, key⟩
  by_cases h : v = u
  · rw [h]; simp
  · exact (key h).le

/-! ## The proof -/

section

variable {κ : Measure ℝ} {e : E →ₗ[ℝ] (ℝ → ℝ)} {d : Data} {Θ : Set E} (S : Setting κ e d Θ)

include S

lemma logF_neg {c : ℝ × ℝ} (hc : c ∈ d.runs) {θ : E} (hθ : θ ∈ Θ) : logF κ e c.1 θ < 0 := by
  have p := (S.upto c hc).pos hθ
  have int := S.all.int θ hθ
  have split := integral_add_compl (measurableSet_Iic (a := c.1)) int
  rw [Set.compl_Iic] at split
  have q : 0 < ∫ x in Set.Ioi c.1, exp (e θ x) ∂κ := by
    rw [integral_pos_iff_support_of_nonneg (fun x => (exp_pos _).le) int.integrableOn]
    have : Function.support (fun x => exp (e θ x)) = Set.univ := by ext x; simp [(exp_pos _).ne']
    rw [this, Measure.restrict_apply_univ]; exact pos_iff_ne_zero.mpr (S.beyond c hc)
  unfold logF logSum
  have := log_lt_log p (show _ < ∫ x, exp (e θ x) ∂κ by linarith)
  linarith

lemma weight_pos {c : ℝ × ℝ} (hc : c ∈ d.runs) {θ : E} (hθ : θ ∈ Θ) {φ : ℝ} (hφ : φ ≤ 0) : φ + logF κ e c.1 θ < 0 ∧ 0 < weightOf (φ + logF κ e c.1 θ) := by
  have k : φ + logF κ e c.1 θ < 0 := by linarith [logF_neg S hc hθ]
  refine ⟨k, div_pos (exp_pos _) ?_⟩
  have := exp_lt_one_iff.mpr k; linarith

/-- `U` of the page, with the weights at `(θ, φ)`. -/
noncomputable def upperU (κ : Measure ℝ) (e : E →ₗ[ℝ] (ℝ → ℝ)) (d : Data) (θ : E) (φ : ℝ) (θ' : E) : ℝ :=
  (d.fails.map fun x => x.2 * (e θ' x.1 - logSum κ e θ')).sum - (d.runs.map fun c => c.2 * weightOf (φ + logF κ e c.1 θ) * logF κ e c.1 θ').sum

omit S in
lemma upperU_eq (θ : E) (φ : ℝ) (θ' : E) : upperU κ e d θ φ θ' = (d.fails.map fun x => x.2 * e θ' x.1).sum - (failed d - expected κ e d θ φ) * logSum κ e θ' -
    (d.runs.map fun c => c.2 * weightOf (φ + logF κ e c.1 θ) * logSum (κ.restrict (Set.Iic c.1)) e θ').sum := by
  unfold upperU failed expected
  have k1 : ∀ l : List (ℝ × ℝ), (l.map fun x => x.2 * (e θ' x.1 - logSum κ e θ')).sum = (l.map fun x => x.2 * e θ' x.1).sum - (l.map Prod.snd).sum * logSum κ e θ' := fun l => by
    induction l with
    | nil => simp
    | cons x l ih => simp only [List.map_cons, List.sum_cons, ih]; ring
  have k2 : ∀ l : List (ℝ × ℝ), (l.map fun c => c.2 * weightOf (φ + logF κ e c.1 θ) * logF κ e c.1 θ').sum =
      (l.map fun c => c.2 * weightOf (φ + logF κ e c.1 θ) * logSum (κ.restrict (Set.Iic c.1)) e θ').sum - (l.map fun c => c.2 * weightOf (φ + logF κ e c.1 θ)).sum * logSum κ e θ' := fun l => by
    induction l with
    | nil => simp
    | cons x l ih => simp only [List.map_cons, List.sum_cons, ih]; unfold logF; ring
  rw [k1, k2]; ring

omit S in
/-- The likelihood at the parameters `θ'` and the share `φ'`, with the weights of `(θ, φ)`. -/
lemma lik_split (θ : E) (φ : ℝ) (θ' : E) (φ' : ℝ) : lik κ e d θ' φ' = lik κ e d θ φ + (failed d - expected κ e d θ φ) * (φ' - φ) + (upperU κ e d θ φ θ' - upperU κ e d θ φ θ) +
    (d.runs.map fun c => c.2 * (left (φ' + logF κ e c.1 θ') - left (φ + logF κ e c.1 θ) + weightOf (φ + logF κ e c.1 θ) * (φ' + logF κ e c.1 θ' - (φ + logF κ e c.1 θ)))).sum := by
  unfold lik upperU failed expected left
  have k1 : ∀ l : List (ℝ × ℝ), (l.map fun x => x.2 * (φ' + e θ' x.1 - logSum κ e θ')).sum = (l.map fun x => x.2 * (φ + e θ x.1 - logSum κ e θ)).sum + (l.map Prod.snd).sum * (φ' - φ) +
      (l.map fun x => x.2 * (e θ' x.1 - logSum κ e θ')).sum - (l.map fun x => x.2 * (e θ x.1 - logSum κ e θ)).sum := fun l => by
    induction l with
    | nil => simp
    | cons x l ih => simp only [List.map_cons, List.sum_cons, ih]; ring
  have k2 : ∀ (l : List (ℝ × ℝ)) (h h' u u' w : ℝ × ℝ → ℝ), (l.map fun c => c.2 * h' c).sum = (l.map fun c => c.2 * h c).sum - (l.map fun c => c.2 * w c).sum * (φ' - φ) -
      (l.map fun c => c.2 * w c * u' c).sum + (l.map fun c => c.2 * w c * u c).sum + (l.map fun c => c.2 * (h' c - h c + w c * (φ' + u' c - (φ + u c)))).sum := fun l h h' u u' w => by
    induction l with
    | nil => simp
    | cons x l ih => simp only [List.map_cons, List.sum_cons, ih]; ring
  have k3 := k2 d.runs (fun c => log (1 - exp (φ + logF κ e c.1 θ))) (fun c => log (1 - exp (φ' + logF κ e c.1 θ'))) (fun c => logF κ e c.1 θ) (fun c => logF κ e c.1 θ') (fun c => weightOf (φ + logF κ e c.1 θ))
  rw [k1, k3]; ring

/-- `U` is strictly concave. -/
lemma upperU_concave {θ : E} (hθ : θ ∈ Θ) {φ : ℝ} (hφ : φ ≤ 0) (hW : expected κ e d θ φ ≤ failed d) : StrictConcaveOn ℝ Θ (upperU κ e d θ φ) := by
  have hA := logSum_strictConvex S.conv S.all
  have hl : ∀ l : List (ℝ × ℝ), ∀ x y : E, ∀ s t : ℝ, (l.map fun z => z.2 * e (s • x + t • y) z.1).sum = s * (l.map fun z => z.2 * e x z.1).sum + t * (l.map fun z => z.2 * e y z.1).sum := fun l x y s t => by
    induction l with
    | nil => simp
    | cons z l ih => rw [List.map_cons, List.sum_cons, ih, map_add, map_smul, map_smul]; simp only [List.map_cons, List.sum_cons, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  refine ⟨S.conv, fun x hx y hy hne s t hs ht hst => ?_⟩
  simp only [smul_eq_mul]
  rw [upperU_eq, upperU_eq, upperU_eq, hl]
  have a := mul_le_mul_of_nonneg_left (hA.2 hx hy hne hs ht hst).le (sub_nonneg.mpr hW)
  simp only [smul_eq_mul] at a
  have run : ∀ c ∈ d.runs, c.2 * weightOf (φ + logF κ e c.1 θ) * logSum (κ.restrict (Set.Iic c.1)) e (s • x + t • y) <
      s * (c.2 * weightOf (φ + logF κ e c.1 θ) * logSum (κ.restrict (Set.Iic c.1)) e x) + t * (c.2 * weightOf (φ + logF κ e c.1 θ) * logSum (κ.restrict (Set.Iic c.1)) e y) := fun c hc => by
    have := mul_lt_mul_of_pos_left ((logSum_strictConvex S.conv (S.upto c hc)).2 hx hy hne hs ht hst) (mul_pos (S.rpos c hc) (weight_pos S hc hθ hφ).2)
    simp only [smul_eq_mul] at this; linarith
  obtain ⟨c0, hc0⟩ := List.exists_mem_of_ne_nil _ S.somer
  have b := List.sum_lt_sum _ _ (fun c hc => (run c hc).le) ⟨c0, hc0, run c0 hc0⟩
  rw [List.sum_map_add, List.sum_map_mul_left, List.sum_map_mul_left] at b
  linarith

omit S in
/-- A convex function changes at most in proportion on the way from a point with room behind it. -/
lemma change_le {g : E → ℝ} (hg : ConvexOn ℝ Θ g) {θ v : E} (h1 : θ + v ∈ Θ) (h0 : θ ∈ Θ) {s : ℝ} (hs : 0 < s) (h2 : θ + s • -v ∈ Θ) :
    ∃ K, 0 ≤ K ∧ ∀ t ∈ Set.Icc (0:ℝ) 1, |g (θ + t • v) - g θ| ≤ K * t := by
  refine ⟨|g (θ + v) - g θ| + |g θ - g (θ + s • -v)| / s, by positivity, fun t ht => ?_⟩
  have m : θ + t • v = (1 - t) • θ + t • (θ + v) := by module
  have up := hg.2 h0 h1 (sub_nonneg.mpr ht.2) ht.1 (by ring)
  rw [← m] at up
  have hin : θ + t • v ∈ Θ := by rw [m]; exact hg.1 h0 h1 (sub_nonneg.mpr ht.2) ht.1 (by ring)
  have st : 0 < s + t := by linarith [ht.1]
  have m2 : θ = (s / (s + t)) • (θ + t • v) + (t / (s + t)) • (θ + s • -v) := by
    have e1 : s / (s + t) + t / (s + t) = 1 := by field_simp
    have e2 : (s / (s + t)) • (θ + t • v) + (t / (s + t)) • (θ + s • -v) = (s / (s + t) + t / (s + t)) • θ + (s / (s + t) * t - t / (s + t) * s) • v := by module
    rw [e2, e1, show s / (s + t) * t - t / (s + t) * s = 0 by ring]; simp
  have low := hg.2 hin h2 (div_nonneg hs.le st.le) (div_nonneg ht.1 st.le) (by field_simp)
  rw [← m2] at low
  simp only [smul_eq_mul] at up low
  have low' : g θ * (s + t) ≤ s * g (θ + t • v) + t * g (θ + s • -v) := by
    have := mul_le_mul_of_nonneg_right low st.le
    refine this.trans (le_of_eq ?_); field_simp
  rw [abs_le]
  have p1 := le_abs_self (g (θ + v) - g θ)
  have p2 := neg_abs_le (g θ - g (θ + s • -v))
  have n1 := abs_nonneg (g (θ + v) - g θ)
  have n2 : 0 ≤ |g θ - g (θ + s • -v)| / s := by positivity
  constructor
  · have k := mul_le_mul_of_nonneg_left p2 ht.1
    have k2 : -(t * (|g θ - g (θ + s • -v)| / s)) ≤ g (θ + t • v) - g θ := by
      have : g (θ + t • v) - g θ + t * (|g θ - g (θ + s • -v)| / s) = (s * (g (θ + t • v) - g θ) + t * |g θ - g (θ + s • -v)|) / s := by field_simp
      have : 0 ≤ g (θ + t • v) - g θ + t * (|g θ - g (θ + s • -v)| / s) := by rw [this]; exact div_nonneg (by linarith) hs.le
      linarith
    have := mul_nonneg n1 ht.1
    linarith
  · have := mul_le_mul_of_nonneg_left p1 ht.1
    have := mul_nonneg n2 ht.1
    linarith

/-- Where the slopes are 0, `U` is at its highest. -/
lemma upperU_le {θ : E} {φ : ℝ} (F : Flat κ e d Θ θ φ) {θ' : E} (hθ' : θ' ∈ Θ) : upperU κ e d θ φ θ' ≤ upperU κ e d θ φ θ := by
  by_contra hcon
  set δ := upperU κ e d θ φ θ' - upperU κ e d θ φ θ with hδ
  have δ0 : 0 < δ := sub_pos.mpr (not_le.mp hcon)
  have conc := (upperU_concave S F.mem F.le F.share).concaveOn
  set v := θ' - θ with hv
  have e1 : θ + v = θ' := by rw [hv]; abel
  have hin : ∀ t ∈ Set.Icc (0:ℝ) 1, θ + t • v ∈ Θ ∧ δ * t ≤ upperU κ e d θ φ (θ + t • v) - upperU κ e d θ φ θ := fun t ht => by
    have m : θ + t • v = (1 - t) • θ + t • θ' := by rw [hv]; module
    have := conc.2 F.mem hθ' (sub_nonneg.mpr ht.2) ht.1 (by ring)
    simp only [smul_eq_mul] at this
    rw [m]
    exact ⟨S.conv F.mem hθ' (sub_nonneg.mpr ht.2) ht.1 (by ring), by rw [hδ]; linarith⟩
  obtain ⟨s, s0, hs⟩ := S.room θ F.mem (-v)
  -- each running unit is near its tangent
  have run : ∀ c ∈ d.runs, ∀ ε > 0, ∀ᶠ t : ℝ in 𝓝[>] 0, -(ε * t) ≤ c.2 * (left (φ + logF κ e c.1 (θ + t • v)) - left (φ + logF κ e c.1 θ) +
      weightOf (φ + logF κ e c.1 θ) * (φ + logF κ e c.1 (θ + t • v) - (φ + logF κ e c.1 θ))) := fun c hc ε hε => by
    have hu := (weight_pos S hc F.mem F.le).1
    set u := φ + logF κ e c.1 θ with hud
    obtain ⟨K1, k1, hK1⟩ := change_le (v := v) (s := s) (logSum_strictConvex S.conv (S.upto c hc)).convexOn (by rw [e1]; exact hθ') F.mem s0 hs
    obtain ⟨K2, k2, hK2⟩ := change_le (v := v) (s := s) (logSum_strictConvex S.conv S.all).convexOn (by rw [e1]; exact hθ') F.mem s0 hs
    have near : ∀ t ∈ Set.Icc (0:ℝ) 1, |φ + logF κ e c.1 (θ + t • v) - u| ≤ (K1 + K2) * t := fun t ht => by
      have a1 := hK1 t ht
      have a2 := hK2 t ht
      have : φ + logF κ e c.1 (θ + t • v) - u = (logSum (κ.restrict (Set.Iic c.1)) e (θ + t • v) - logSum (κ.restrict (Set.Iic c.1)) e θ) - (logSum κ e (θ + t • v) - logSum κ e θ) := by
        rw [hud]; unfold logF; ring
      rw [this]
      have := abs_sub (logSum (κ.restrict (Set.Iic c.1)) e (θ + t • v) - logSum (κ.restrict (Set.Iic c.1)) e θ) (logSum κ e (θ + t • v) - logSum κ e θ)
      linarith
    have cn := S.rpos c hc
    have η0 : 0 < ε / (c.2 * (K1 + K2 + 1)) := by positivity
    have lo := (hasDerivAt_iff_isLittleO.mp (left_deriv hu)).def η0
    have t0 : Tendsto (fun t : ℝ => φ + logF κ e c.1 (θ + t • v)) (𝓝[>] 0) (𝓝 u) := by
      rw [tendsto_iff_dist_tendsto_zero]
      have z : Tendsto (fun t : ℝ => (K1 + K2) * t) (𝓝[>] 0) (𝓝 0) := by
        have : Tendsto (fun t : ℝ => (K1 + K2) * t) (𝓝 0) (𝓝 ((K1 + K2) * 0)) := tendsto_id.const_mul _
        rw [mul_zero] at this; exact this.mono_left nhdsWithin_le_nhds
      refine squeeze_zero' (Eventually.of_forall fun _ => dist_nonneg) ?_ z
      filter_upwards [Ioc_mem_nhdsGT (show (0:ℝ) < 1 by norm_num)] with t ht
      rw [Real.dist_eq]; exact near t ⟨ht.1.le, ht.2⟩
    filter_upwards [t0.eventually lo, Ioc_mem_nhdsGT (show (0:ℝ) < 1 by norm_num)] with t h1 ht
    have h2 := near t ⟨ht.1.le, ht.2⟩
    rw [Real.norm_eq_abs, Real.norm_eq_abs, smul_eq_mul] at h1
    have h3 := h1.trans (mul_le_mul_of_nonneg_left h2 η0.le)
    have h4 := (abs_le.mp h3).1
    have h5 : c.2 * (ε / (c.2 * (K1 + K2 + 1)) * ((K1 + K2) * t)) ≤ ε * t := by
      have : c.2 * (ε / (c.2 * (K1 + K2 + 1)) * ((K1 + K2) * t)) = ε * t * ((K1 + K2) / (K1 + K2 + 1)) := by field_simp
      rw [this]
      refine mul_le_of_le_one_right (mul_nonneg hε.le ht.1.le) ?_
      rw [div_le_one (by positivity)]; linarith
    have h6 := mul_le_mul_of_nonneg_left h4 cn.le
    have : c.2 * (left (φ + logF κ e c.1 (θ + t • v)) - left u + weightOf u * (φ + logF κ e c.1 (θ + t • v) - u)) =
        c.2 * (left (φ + logF κ e c.1 (θ + t • v)) - left u - (φ + logF κ e c.1 (θ + t • v) - u) * -weightOf u) := by ring
    rw [this]; linarith
  have runs : ∀ l : List (ℝ × ℝ), (∀ c ∈ l, c ∈ d.runs) → ∀ ε > 0, ∀ᶠ t : ℝ in 𝓝[>] 0, -(ε * t) ≤ (l.map fun c => c.2 * (left (φ + logF κ e c.1 (θ + t • v)) - left (φ + logF κ e c.1 θ) +
      weightOf (φ + logF κ e c.1 θ) * (φ + logF κ e c.1 (θ + t • v) - (φ + logF κ e c.1 θ)))).sum := by
    intro l
    induction l with
    | nil => intro _ ε hε; filter_upwards [self_mem_nhdsWithin] with t ht; simp only [List.map_nil, List.sum_nil]; have ht : 0 < t := ht; have := mul_pos hε ht; linarith
    | cons c l ih =>
      intro hl ε hε
      filter_upwards [run c (hl c List.mem_cons_self) (ε / 2) (by positivity), ih (fun c hc => hl c (List.mem_cons_of_mem _ hc)) (ε / 2) (by positivity)] with t h1 h2
      rw [List.map_cons, List.sum_cons]; linarith
  obtain ⟨t, ⟨h1, h2⟩, ht⟩ := (((runs d.runs (fun _ h => h) (δ / 4) (by positivity)).and (F.along θ' hθ' (δ / 4) (by positivity))).and (Ioc_mem_nhdsGT (show (0:ℝ) < 1 by norm_num))).exists
  have h3 := (hin t ⟨ht.1.le, ht.2⟩).2
  rw [lik_split θ φ (θ + t • v) φ, sub_self, mul_zero] at h2
  have := mul_pos δ0 ht.1
  linarith

/-- **Theorem 5.** Where the slopes are 0 every other member and share is lower. -/
theorem only_highest {θ : E} {φ : ℝ} (F : Flat κ e d Θ θ φ) {θ' : E} (hθ' : θ' ∈ Θ) {φ' : ℝ} (hφ' : φ' ≤ 0) (hne : ¬(θ' = θ ∧ φ' = φ)) : lik κ e d θ' φ' < lik κ e d θ φ := by
  rw [lik_split θ φ θ' φ']
  have a1 : (failed d - expected κ e d θ φ) * (φ' - φ) ≤ 0 := by
    rcases F.le.eq_or_lt with h | h
    · exact mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr F.share) (by linarith)
    · rw [F.share' h]; simp
  have term : ∀ c ∈ d.runs, c.2 * (left (φ' + logF κ e c.1 θ') - left (φ + logF κ e c.1 θ) + weightOf (φ + logF κ e c.1 θ) * (φ' + logF κ e c.1 θ' - (φ + logF κ e c.1 θ))) ≤ 0 ∧
      (φ' + logF κ e c.1 θ' ≠ φ + logF κ e c.1 θ → c.2 * (left (φ' + logF κ e c.1 θ') - left (φ + logF κ e c.1 θ) + weightOf (φ + logF κ e c.1 θ) * (φ' + logF κ e c.1 θ' - (φ + logF κ e c.1 θ))) < 0) := fun c hc => by
    obtain ⟨k1, k2⟩ := left_tangent (weight_pos S hc F.mem F.le).1 (weight_pos S hc hθ' hφ').1
    exact ⟨mul_nonpos_of_nonneg_of_nonpos (S.rpos c hc).le (by linarith), fun h => mul_neg_of_pos_of_neg (S.rpos c hc) (by linarith [k2 h])⟩
  have a3 : (d.runs.map fun c => c.2 * (left (φ' + logF κ e c.1 θ') - left (φ + logF κ e c.1 θ) + weightOf (φ + logF κ e c.1 θ) * (φ' + logF κ e c.1 θ' - (φ + logF κ e c.1 θ)))).sum ≤ 0 := by
    have := List.sum_le_sum (l := d.runs) (g := fun _ => (0:ℝ)) fun c hc => (term c hc).1
    simpa using this
  by_cases h : θ' = θ
  · subst h
    have hφ : φ' ≠ φ := fun e => hne ⟨rfl, e⟩
    obtain ⟨c0, hc0⟩ := List.exists_mem_of_ne_nil _ S.somer
    have := List.sum_lt_sum (l := d.runs) (fun c => c.2 * (left (φ' + logF κ e c.1 θ') - left (φ + logF κ e c.1 θ') + weightOf (φ + logF κ e c.1 θ') * (φ' + logF κ e c.1 θ' - (φ + logF κ e c.1 θ')))) (fun _ => 0)
      (fun c hc => (term c hc).1) ⟨c0, hc0, (term c0 hc0).2 fun e => hφ (by linarith)⟩
    simp only [List.map_const', List.sum_replicate, smul_zero] at this
    linarith
  · have k := upperU_le S F hθ'
    have conc := upperU_concave S F.mem F.le F.share
    have : upperU κ e d θ φ θ' < upperU κ e d θ φ θ := by
      refine lt_of_le_of_ne k fun heq => ?_
      have m := conc.2 hθ' F.mem h (show (0:ℝ) < 1 / 2 by norm_num) (show (0:ℝ) < 1 / 2 by norm_num) (by norm_num)
      simp only [smul_eq_mul] at m
      have := upperU_le S F (S.conv hθ' F.mem (show (0:ℝ) ≤ 1 / 2 by norm_num) (show (0:ℝ) ≤ 1 / 2 by norm_num) (by norm_num))
      linarith
    linarith

/-- The slope in `φ`. -/
theorem slope_phi {θ : E} (hθ : θ ∈ Θ) {φ : ℝ} (hφ : φ ≤ 0) : HasDerivAt (lik κ e d θ) (failed d - expected κ e d θ φ) φ := by
  have k1 : ∀ l : List (ℝ × ℝ), HasDerivAt (fun φ => (l.map fun x => x.2 * (φ + e θ x.1 - logSum κ e θ)).sum) (l.map Prod.snd).sum φ := fun l => by
    induction l with
    | nil => simpa using hasDerivAt_const φ (0:ℝ)
    | cons x l ih =>
      simp only [List.map_cons, List.sum_cons]
      refine HasDerivAt.add ?_ ih
      exact ((((hasDerivAt_id φ).add_const (e θ x.1)).sub_const (logSum κ e θ)).const_mul x.2).congr_deriv (mul_one _)
  have k2 : ∀ l : List (ℝ × ℝ), (∀ c ∈ l, c ∈ d.runs) → HasDerivAt (fun φ => (l.map fun c => c.2 * log (1 - exp (φ + logF κ e c.1 θ))).sum) (-(l.map fun c => c.2 * weightOf (φ + logF κ e c.1 θ)).sum) φ := fun l => by
    induction l with
    | nil => intro _; simpa using hasDerivAt_const φ (0:ℝ)
    | cons c l ih =>
      intro hl
      simp only [List.map_cons, List.sum_cons]
      have hc := hl c List.mem_cons_self
      have := ((left_deriv (weight_pos S hc hθ hφ).1).comp φ ((hasDerivAt_id φ).add_const (logF κ e c.1 θ))).const_mul c.2
      refine (this.add (ih fun c hc => hl c (List.mem_cons_of_mem _ hc))).congr_deriv ?_
      ring
  exact ((k1 d.fails).add (k2 d.runs fun _ h => h)).congr_deriv (by unfold failed expected; ring)

/-- A peak is such a place: no member and share near it is higher. -/
theorem flat_of_top [TopologicalSpace E] [ContinuousAdd E] [ContinuousSMul ℝ E] {θ : E} (hθ : θ ∈ Θ) {φ : ℝ} (hφ : φ ≤ 0)
    (top : ∀ᶠ p : E × ℝ in 𝓝 (θ, φ), p.1 ∈ Θ → p.2 ≤ 0 → lik κ e d p.1 p.2 ≤ lik κ e d θ φ) : Flat κ e d Θ θ φ := by
  have d1 := slope_phi S hθ hφ
  have t2 : ∀ᶠ y : ℝ in 𝓝 φ, y ≤ 0 → lik κ e d θ y ≤ lik κ e d θ φ := by
    have c : Tendsto (fun y : ℝ => (θ, y)) (𝓝 φ) (𝓝 (θ, φ)) := (Continuous.prodMk_right θ).tendsto φ
    exact (c.eventually top).mono fun y h => h hθ
  refine ⟨hθ, hφ, fun θ' hθ' ε hε => ?_, ?_, fun h => ?_⟩
  · have c : Tendsto (fun t : ℝ => (θ + t • (θ' - θ), φ)) (𝓝[>] 0) (𝓝 (θ, φ)) := by
      have : Continuous fun t : ℝ => (θ + t • (θ' - θ), φ) := by fun_prop
      have := this.tendsto 0
      simp only [zero_smul, add_zero] at this
      exact this.mono_left nhdsWithin_le_nhds
    filter_upwards [c.eventually top, Ioc_mem_nhdsGT (show (0:ℝ) < 1 by norm_num)] with t h1 ht
    have m : θ + t • (θ' - θ) = (1 - t) • θ + t • θ' := by module
    have := h1 (by rw [m]; exact S.conv hθ hθ' (sub_nonneg.mpr ht.2) ht.1.le (by ring)) hφ
    have := mul_pos hε ht.1
    linarith
  · by_contra hcon
    have neg : failed d - expected κ e d θ φ < 0 := by linarith [not_le.mp hcon]
    have s := (hasDerivAt_iff_tendsto_slope.mp d1).eventually (gt_mem_nhds neg)
    have s' : ∀ᶠ y in 𝓝[<] φ, slope (lik κ e d θ) φ y < 0 := s.filter_mono (nhdsWithin_mono φ fun y hy => ne_of_lt hy)
    obtain ⟨y, ⟨h1, h2⟩, h3⟩ := ((s'.and (t2.filter_mono nhdsWithin_le_nhds)).and self_mem_nhdsWithin).exists
    have h3 : y < φ := h3
    have h2 := h2 (h3.le.trans hφ)
    rw [slope_def_field, div_neg_iff] at h1
    rcases h1 with h1 | h1 <;> linarith [h1.1, h1.2]
  · have : IsLocalMax (lik κ e d θ) φ := by
      filter_upwards [t2, gt_mem_nhds h] with y h1 h2 using h1 h2.le
    linarith [this.hasDerivAt_eq_zero d1]

end

end Surpyval.LateShareNatural

#print axioms Surpyval.LateShareNatural.logSum_strictConvex
#print axioms Surpyval.LateShareNatural.only_highest
#print axioms Surpyval.LateShareNatural.slope_phi
#print axioms Surpyval.LateShareNatural.flat_of_top
