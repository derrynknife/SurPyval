import Mathlib

/-!
# Strictly convex functions on a half-space, and Newton's steps down them

What Theorem 2 of `docs/proofs/weibull_direct_regressions.rst` says, of any function that is given with its slope and the matrix of its
second slopes (`Bowl`) and has the properties of `Bowl.Good`. That minus the log-likelihood of a Weibull regression is one is in
`WeibullRegressionsRows.lean`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.WeibullRegressions

variable {m : Type*} [Fintype m] [DecidableEq m]

/-- A function `G` of the unknowns, its slope, the matrix of its second slopes, and the vector `v` with `v'θ` the shape `b`. -/
structure Bowl (m : Type*) [Fintype m] where
  v : m → ℝ
  G : (m → ℝ) → ℝ
  grad : (m → ℝ) → m → ℝ
  hess : (m → ℝ) → Matrix m m ℝ

namespace Bowl

omit [DecidableEq m] in
/-- `b > 0`. -/
def Dom (B : Bowl m) : Set (m → ℝ) := {θ | 0 < B.v ⬝ᵥ θ}

/-- What is asked of it. `edge`: `G` goes to infinity as `b` goes to 0 with the other unknowns bounded. -/
structure Good (B : Bowl m) : Prop where
  dG : ∀ θ ∈ B.Dom, HasFDerivAt B.G (LinearMap.toContinuousLinearMap (dotProductBilin ℝ ℝ (B.grad θ))) θ
  dg : ∀ θ ∈ B.Dom, HasFDerivAt B.grad (LinearMap.toContinuousLinearMap (B.hess θ).mulVecLin) θ
  smooth : ∀ θ ∈ B.Dom, ContDiffAt ℝ 1 (fun θ => (fun i j => B.hess θ i j : m → m → ℝ)) θ
  pos : ∀ θ ∈ B.Dom, (B.hess θ).PosDef

/-- `G` goes to infinity as `b` goes to 0 with the other unknowns bounded. -/
def Edge (B : Bowl m) : Prop := ∀ θ, B.v ⬝ᵥ θ = 0 → ∀ c, ∀ᶠ x in 𝓝 θ, x ∈ B.Dom → c < B.G x

/-- A lowest point. -/
def Lowest (B : Bowl m) (θ : m → ℝ) : Prop := θ ∈ B.Dom ∧ ∀ θ' ∈ B.Dom, B.G θ ≤ B.G θ'

variable {B : Bowl m} {θ θ' h : m → ℝ}

omit [DecidableEq m] in
lemma continuous_dot (r : m → ℝ) : Continuous fun θ : m → ℝ => r ⬝ᵥ θ := by unfold dotProduct; fun_prop

omit [DecidableEq m] in
lemma isOpen_dom (B : Bowl m) : IsOpen B.Dom := isOpen_lt continuous_const (continuous_dot _)

omit [DecidableEq m] in
lemma dot_line (r θ h : m → ℝ) (t : ℝ) : r ⬝ᵥ (θ + t • h) = r ⬝ᵥ θ + t * (r ⬝ᵥ h) := by rw [dotProduct_add, dotProduct_smul, smul_eq_mul]

omit [DecidableEq m] in
lemma convex_dom (B : Bowl m) : Convex ℝ B.Dom := fun x hx y hy a b ha hb hab => by
  have h1 : 0 < B.v ⬝ᵥ x := hx
  have h2 : 0 < B.v ⬝ᵥ y := hy
  show 0 < B.v ⬝ᵥ (a • x + b • y)
  rw [dotProduct_add, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul]
  rcases ha.eq_or_lt with rfl | ha
  · rw [zero_add] at hab; rw [hab]; linarith
  · have := mul_pos ha h1; have := mul_nonneg hb h2.le; linarith

omit [DecidableEq m] in
lemma line_mem {t : ℝ} (hθ : θ ∈ B.Dom) (hθ' : θ' ∈ B.Dom) (h0 : 0 ≤ t) (h1 : t ≤ 1) : θ + t • (θ' - θ) ∈ B.Dom := by
  have := B.convex_dom hθ hθ' (sub_nonneg.2 h1) h0 (by ring)
  convert this using 1
  module

omit [DecidableEq m] in
lemma hasDeriv_line (θ h : m → ℝ) (t : ℝ) : HasDerivAt (fun t : ℝ => θ + t • h) h t := by
  simpa using ((hasDerivAt_id t).smul_const h).const_add θ

omit [DecidableEq m] in
/-- The slope along a line. -/
lemma Good.line (hB : B.Good) {t : ℝ} (ht : θ + t • h ∈ B.Dom) : HasDerivAt (fun t : ℝ => B.G (θ + t • h)) (B.grad (θ + t • h) ⬝ᵥ h) t :=
  HasFDerivAt.comp_hasDerivAt (l := B.G) t (hB.dG _ ht) (hasDeriv_line θ h t)

omit [DecidableEq m] in
/-- And its own. -/
lemma Good.line2 (hB : B.Good) {t : ℝ} (ht : θ + t • h ∈ B.Dom) :
    HasDerivAt (fun t : ℝ => B.grad (θ + t • h) ⬝ᵥ h) (h ⬝ᵥ (B.hess (θ + t • h) *ᵥ h)) t := by
  have a : HasDerivAt (fun t : ℝ => B.grad (θ + t • h)) (B.hess (θ + t • h) *ᵥ h) t := HasFDerivAt.comp_hasDerivAt (l := B.grad) t (hB.dg _ ht) (hasDeriv_line θ h t)
  have b := HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => ((hasDerivAt_pi.1 a) i).mul_const (h i)
  refine b.congr_deriv ?_
  rw [dotProduct_comm]; rfl

omit [DecidableEq m] in
lemma Good.bend_pos (hB : B.Good) (hθ : θ ∈ B.Dom) (hh : h ≠ 0) : 0 < h ⬝ᵥ (B.hess θ *ᵥ h) := by
  simpa using (hB.pos θ hθ).dotProduct_mulVec_pos hh

omit [DecidableEq m] in
/-- `G` is above its tangent plane. -/
lemma Good.above_tangent (hB : B.Good) (hθ : θ ∈ B.Dom) (hθ' : θ' ∈ B.Dom) (hne : θ' ≠ θ) : B.G θ + B.grad θ ⬝ᵥ (θ' - θ) < B.G θ' := by
  have mem : ∀ t ∈ Icc (0 : ℝ) 1, θ + t • (θ' - θ) ∈ B.Dom := fun t ht => line_mem hθ hθ' ht.1 ht.2
  have mono : StrictMonoOn (fun t : ℝ => B.grad (θ + t • (θ' - θ)) ⬝ᵥ (θ' - θ)) (Icc 0 1) :=
    strictMonoOn_of_deriv_pos (convex_Icc 0 1) (fun t ht => (hB.line2 (mem t ht)).continuousAt.continuousWithinAt)
      fun t ht => by rw [(hB.line2 (mem t (interior_subset ht))).deriv]; exact hB.bend_pos (mem t (interior_subset ht)) (sub_ne_zero.2 hne)
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => B.G (θ + t • (θ' - θ))) _ one_pos
    (fun t ht => (hB.line (mem t ht)).continuousAt.continuousWithinAt) fun t ht => hB.line (mem t ⟨ht.1.le, ht.2.le⟩)
  have := mono (left_mem_Icc.2 zero_le_one) ⟨hc.1.le, hc.2.le⟩ hc.1
  simp only [zero_smul, add_zero, one_smul, sub_zero, div_one, add_sub_cancel] at this e
  linarith

omit [DecidableEq m] in
lemma Good.above_tangent' (hB : B.Good) (hθ : θ ∈ B.Dom) (hθ' : θ' ∈ B.Dom) : B.G θ + B.grad θ ⬝ᵥ (θ' - θ) ≤ B.G θ' := by
  by_cases h : θ' = θ
  · rw [h]; simp
  · exact (hB.above_tangent hθ hθ' h).le

omit [DecidableEq m] in
/-- It is strictly convex. -/
theorem Good.strictConvexOn (hB : B.Good) : StrictConvexOn ℝ B.Dom B.G := by
  refine ⟨B.convex_dom, fun x hx y hy hxy a b ha hb hab => ?_⟩
  have hz := B.convex_dom hx hy ha.le hb.le hab
  obtain rfl : b = 1 - a := by linarith
  have h1 := hB.above_tangent hz hx fun e => hxy (by
    have : (1 - a) • (x - y) = 0 := by
      have : x - (a • x + (1 - a) • y) = 0 := sub_eq_zero.2 e
      rw [← this]; module
    exact sub_eq_zero.1 ((smul_eq_zero.1 this).resolve_left hb.ne'))
  have h2 := hB.above_tangent' hz hy
  have e : a * (B.grad (a • x + (1 - a) • y) ⬝ᵥ (x - (a • x + (1 - a) • y))) + (1 - a) * (B.grad (a • x + (1 - a) • y) ⬝ᵥ (y - (a • x + (1 - a) • y))) = 0 := by
    rw [← smul_eq_mul, ← smul_eq_mul, ← dotProduct_smul, ← dotProduct_smul, ← dotProduct_add]
    have : a • (x - (a • x + (1 - a) • y)) + (1 - a) • (y - (a • x + (1 - a) • y)) = 0 := by module
    rw [this, dotProduct_zero]
  simp only [smul_eq_mul]
  nlinarith [mul_lt_mul_of_pos_left h1 ha, mul_le_mul_of_nonneg_left h2 hb.le]

omit [DecidableEq m] in
lemma Good.continuousAt (hB : B.Good) (hθ : θ ∈ B.Dom) : ContinuousAt B.G θ := (hB.dG θ hθ).continuousAt

omit [DecidableEq m] in
/-- There is one lowest point at most. -/
theorem Good.lowest_unique (hB : B.Good) (h1 : B.Lowest θ) (h2 : B.Lowest θ') : θ = θ' :=
  hB.strictConvexOn.eq_of_isMinOn (fun x hx => h1.2 x hx) (fun x hx => h2.2 x hx) h1.1 h2.1

omit [DecidableEq m] in
/-- The slope is 0 at the lowest point. -/
lemma Good.flat (hB : B.Good) (hs : B.Lowest θ) : B.grad θ = 0 := by
  have a : IsLocalMin B.G θ := Filter.mem_of_superset (B.isOpen_dom.mem_nhds hs.1) fun x hx => hs.2 x hx
  have b := a.hasFDerivAt_eq_zero (hB.dG θ hs.1)
  have c : B.grad θ ⬝ᵥ B.grad θ = 0 := by simpa using DFunLike.congr_fun b (B.grad θ)
  exact dotProduct_self_eq_zero.1 c

omit [DecidableEq m] in
/-- Where it is no higher than some number, `G` stays in a compact part of `b > 0`. -/
lemma Good.compact_sublevel (hB : B.Good) (hE : B.Edge) (hs : B.Lowest θ) (c : ℝ) : IsCompact {x | x ∈ B.Dom ∧ B.G x ≤ c} := by
  -- a small sphere about the lowest point, on which `G` is higher by some `d`
  obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.1 B.isOpen_dom θ hs.1
  have sub : Metric.sphere θ (r / 2) ⊆ B.Dom := fun x hx => hball (by rw [Metric.mem_ball, Metric.mem_sphere.1 hx]; linarith)
  have cS : ContinuousOn B.G (Metric.sphere θ (r / 2)) := fun x hx => (hB.continuousAt (sub hx)).continuousWithinAt
  obtain ⟨d, hd, hS⟩ : ∃ d > 0, ∀ x ∈ Metric.sphere θ (r / 2), B.G θ + d ≤ B.G x := by
    rcases (Metric.sphere θ (r / 2)).eq_empty_or_nonempty with he | hne
    · exact ⟨1, one_pos, fun x hx => by rw [he] at hx; exact hx.elim⟩
    · obtain ⟨y, hy, hmin⟩ := (isCompact_sphere θ (r / 2)).exists_isMinOn hne cS
      have hyn : y ≠ θ := fun e => by rw [e, Metric.mem_sphere, dist_self] at hy; linarith
      have := hB.above_tangent hs.1 (sub hy) hyn
      rw [hB.flat hs, zero_dotProduct, add_zero] at this
      exact ⟨B.G y - B.G θ, by linarith, fun x hx => by have : B.G y ≤ B.G x := hmin hx; linarith⟩
  -- so it is bounded
  have bounded : ∀ x, x ∈ B.Dom → B.G x ≤ c → dist x θ ≤ r / 2 + r / 2 * ((c - B.G θ) / d) := fun x hx hc => by
    have c0 : 0 ≤ c - B.G θ := by linarith [hs.2 x hx]
    rcases le_or_gt (dist x θ) (r / 2) with h | h
    · have : 0 ≤ r / 2 * ((c - B.G θ) / d) := by positivity
      linarith
    · have p : 0 < dist x θ := (half_pos hr).trans h
      set t := r / 2 / dist x θ with ht
      have t0 : 0 < t := by positivity
      have t1 : t < 1 := (div_lt_one p).2 h
      have on : θ + t • (x - θ) ∈ Metric.sphere θ (r / 2) := by
        rw [Metric.mem_sphere, dist_eq_norm, add_sub_cancel_left, norm_smul, Real.norm_of_nonneg t0.le, ← dist_eq_norm, ht]; field_simp
      have cv := hB.strictConvexOn.convexOn.2 hs.1 hx (sub_nonneg.2 t1.le) t0.le (by ring)
      have e : (1 - t) • θ + t • x = θ + t • (x - θ) := by module
      rw [e] at cv; simp only [smul_eq_mul] at cv
      have a := hS _ on
      have : d ≤ t * (c - B.G θ) := by nlinarith
      rw [ht, div_mul_eq_mul_div, le_div_iff₀ p] at this
      have : dist x θ ≤ r / 2 * ((c - B.G θ) / d) := by rw [← mul_div_assoc, le_div_iff₀ hd]; linarith
      linarith
  refine Metric.isCompact_of_isClosed_isBounded ?_ ((Metric.isBounded_iff_subset_closedBall θ).2 ⟨_, fun x hx => bounded x hx.1 hx.2⟩)
  -- and closed: nothing in it comes near `b = 0`
  refine isClosed_iff_frequently.2 fun x hx => ?_
  have ge : 0 ≤ B.v ⬝ᵥ x := by
    by_contra hneg
    have := (continuous_dot B.v).continuousAt.eventually (gt_mem_nhds (not_le.1 hneg))
    obtain ⟨y, hy, hy'⟩ := (hx.and_eventually this).exists
    exact absurd hy.1 (not_lt.2 hy'.le)
  rcases ge.eq_or_lt with h0 | h0
  · obtain ⟨y, hy, hy'⟩ := (hx.and_eventually (hE x h0.symm c)).exists
    exact absurd (hy' hy.1) (not_lt.2 hy.2)
  · refine ⟨h0, ?_⟩
    by_contra hgt
    obtain ⟨y, hy, hy'⟩ := (hx.and_eventually ((hB.continuousAt h0).eventually (lt_mem_nhds (not_le.1 hgt)))).exists
    exact absurd hy' (not_lt.2 hy.2)

/-! ## The steps -/

/-- The direction `-H⁻¹ G`. -/
noncomputable def dir (B : Bowl m) (θ : m → ℝ) : m → ℝ := -((B.hess θ)⁻¹ *ᵥ B.grad θ)

/-- `λ²`. -/
noncomputable def dec2 (B : Bowl m) (θ : m → ℝ) : ℝ := B.grad θ ⬝ᵥ ((B.hess θ)⁻¹ *ᵥ B.grad θ)

open Classical in
/-- The first length to try: 1; or, if the whole step brings `b` to 0 or below, 0.9 of what would bring it to 0. -/
noncomputable def firstLen (B : Bowl m) (θ : m → ℝ) : ℝ :=
  if B.v ⬝ᵥ (θ + B.dir θ) ≤ 0 then 0.9 * (B.v ⬝ᵥ θ / -(B.v ⬝ᵥ B.dir θ)) else 1

/-- `G` falls by at least `s λ² / 10`. -/
def Enough (B : Bowl m) (θ : m → ℝ) (s : ℝ) : Prop := B.G (θ + s • B.dir θ) ≤ B.G θ - s * B.dec2 θ / 10

open Classical in
/-- How often the length is halved: until `G` falls enough. (That this ends is `bowl_halving_ends`.) -/
noncomputable def halvings (B : Bowl m) (θ : m → ℝ) : ℕ := if h : ∃ i : ℕ, B.Enough θ (B.firstLen θ / 2 ^ i) then Nat.find h else 0

/-- The length `s` that is taken. -/
noncomputable def taken (B : Bowl m) (θ : m → ℝ) : ℝ := B.firstLen θ / 2 ^ B.halvings θ

/-- One step. -/
noncomputable def newton (B : Bowl m) (θ : m → ℝ) : m → ℝ := θ + B.taken θ • B.dir θ

omit [DecidableEq m] in
lemma Good.continuousAt_grad (hB : B.Good) (hθ : θ ∈ B.Dom) : ContinuousAt B.grad θ := (hB.dg θ hθ).continuousAt

omit [DecidableEq m] in
lemma Good.continuousAt_hess (hB : B.Good) (hθ : θ ∈ B.Dom) : ContinuousAt B.hess θ := (hB.smooth θ hθ).continuousAt

lemma Good.isUnit (hB : B.Good) (hθ : θ ∈ B.Dom) : IsUnit (B.hess θ).det := (hB.pos θ hθ).det_pos.ne'.isUnit

lemma Good.continuousAt_inv (hB : B.Good) (hθ : θ ∈ B.Dom) : ContinuousAt (fun θ => (B.hess θ)⁻¹) θ := by
  have hdet : (B.hess θ).det ≠ 0 := (hB.pos θ hθ).det_pos.ne'
  have cH := hB.continuousAt_hess hθ
  have e : (fun θ => (B.hess θ)⁻¹) = fun θ => ((B.hess θ).det)⁻¹ • (B.hess θ).adjugate := by
    funext θ; rw [Matrix.inv_def, Ring.inverse_eq_inv']
  rw [e]
  have c1 : ContinuousAt (fun θ => (B.hess θ).det) θ := ContinuousAt.comp (f := B.hess) (g := Matrix.det) (continuous_id.matrix_det.continuousAt) cH
  have c2 : ContinuousAt (fun θ => (B.hess θ).adjugate) θ := ContinuousAt.comp (f := B.hess) (g := Matrix.adjugate) (continuous_id.matrix_adjugate.continuousAt) cH
  exact (c1.inv₀ hdet).smul c2

lemma Good.continuousAt_dir (hB : B.Good) (hθ : θ ∈ B.Dom) : ContinuousAt B.dir θ := by
  have mv : Continuous fun q : Matrix m m ℝ × (m → ℝ) => q.1 *ᵥ q.2 := continuous_fst.matrix_mulVec continuous_snd
  exact (ContinuousAt.comp (f := fun θ => ((B.hess θ)⁻¹, B.grad θ)) mv.continuousAt ((hB.continuousAt_inv hθ).prodMk (hB.continuousAt_grad hθ))).neg

lemma dec2_eq (B : Bowl m) (θ : m → ℝ) : B.grad θ ⬝ᵥ B.dir θ = -B.dec2 θ := by rw [dir, dotProduct_neg, dec2]

/-- `H` times the direction is minus the slope. -/
lemma Good.hess_dir (hB : B.Good) (hθ : θ ∈ B.Dom) : B.hess θ *ᵥ B.dir θ = -B.grad θ := by
  rw [dir, mulVec_neg, mulVec_mulVec, mul_nonsing_inv _ (hB.isUnit hθ), one_mulVec]

lemma Good.dec2_nonneg (hB : B.Good) (hθ : θ ∈ B.Dom) : 0 ≤ B.dec2 θ := by
  simpa [dec2] using (hB.pos θ hθ).inv.posSemidef.dotProduct_mulVec_nonneg (B.grad θ)

/-- Where `λ = 0` the slope is 0. -/
lemma Good.flat_of_dec2 (hB : B.Good) (hθ : θ ∈ B.Dom) (h0 : B.dec2 θ = 0) : B.grad θ = 0 := by
  by_contra hne
  have : 0 < B.dec2 θ := by simpa [dec2] using (hB.pos θ hθ).inv.dotProduct_mulVec_pos hne
  exact this.ne' h0

lemma Good.continuousAt_dec2 (hB : B.Good) (hθ : θ ∈ B.Dom) : ContinuousAt B.dec2 θ := by
  have e : B.dec2 = fun z => -(B.grad z ⬝ᵥ B.dir z) := by funext z; rw [B.dec2_eq, neg_neg]
  rw [e]
  have dot : Continuous fun w : (m → ℝ) × (m → ℝ) => w.1 ⬝ᵥ w.2 := by unfold dotProduct; fun_prop
  exact (ContinuousAt.comp (f := fun z => (B.grad z, B.dir z)) dot.continuousAt ((hB.continuousAt_grad hθ).prodMk (hB.continuousAt_dir hθ))).neg

/-- Around a place that is not the lowest every short step brings `G` down enough. -/
lemma Good.short_steps (hB : B.Good) (hθ : θ ∈ B.Dom) (h0 : 0 < B.dec2 θ) :
    ∃ r > 0, ∀ᶠ x in 𝓝 θ, x ∈ B.Dom ∧ ∀ s, 0 < s → s ≤ r → B.Enough x s := by
  have cd := hB.continuousAt_dir hθ
  have cg := hB.continuousAt_grad hθ
  let q : (m → ℝ) × ℝ → (m → ℝ) := fun z => z.1 + z.2 • B.dir z.1
  have cd' : ContinuousAt (fun z : (m → ℝ) × ℝ => B.dir z.1) (θ, 0) := ContinuousAt.comp (f := Prod.fst) (x := ((θ, 0) : (m → ℝ) × ℝ)) cd continuousAt_fst
  have cq : ContinuousAt q (θ, 0) := continuousAt_fst.add (continuousAt_snd.smul cd')
  have q0 : q (θ, 0) = θ := by simp [q]
  have cgq : ContinuousAt (fun z => B.grad (q z)) (θ, 0) := ContinuousAt.comp (g := B.grad) (f := q) (x := ((θ, 0) : (m → ℝ) × ℝ)) (by rw [q0]; exact cg) cq
  have dot : Continuous fun w : (m → ℝ) × (m → ℝ) => w.1 ⬝ᵥ w.2 := by unfold dotProduct; fun_prop
  have cs : ContinuousAt (fun z : (m → ℝ) × ℝ => B.grad (q z) ⬝ᵥ B.dir z.1) (θ, 0) := ContinuousAt.comp (f := fun z : (m → ℝ) × ℝ => (B.grad (q z), B.dir z.1)) dot.continuousAt (cgq.prodMk cd')
  have c2 : ContinuousAt (fun z : (m → ℝ) × ℝ => B.dec2 z.1) (θ, 0) := ContinuousAt.comp (f := Prod.fst) (x := ((θ, 0) : (m → ℝ) × ℝ)) (hB.continuousAt_dec2 hθ) continuousAt_fst
  have down : ∀ᶠ z : (m → ℝ) × ℝ in 𝓝 (θ, 0), B.grad (q z) ⬝ᵥ B.dir z.1 < -(B.dec2 z.1 / 10) := by
    refine cs.eventually_lt (c2.div_const 10).neg ?_
    rw [q0, B.dec2_eq]; dsimp only; linarith
  have dom : ∀ᶠ z in 𝓝 ((θ, 0) : (m → ℝ) × ℝ), q z ∈ B.Dom := cq.eventually (by rw [q0]; exact B.isOpen_dom.mem_nhds hθ)
  rw [nhds_prod_eq] at down dom
  obtain ⟨pa, ha, pb, hb, hab⟩ := eventually_prod_iff.1 (down.and dom)
  obtain ⟨r, hr, hball⟩ := Metric.eventually_nhds_iff.1 hb
  refine ⟨r / 2, half_pos hr, (ha.and (B.isOpen_dom.mem_nhds hθ)).mono fun x hx => ⟨hx.2, fun s hs hsr => ?_⟩⟩
  have ok : ∀ t ∈ Icc 0 s, B.grad (x + t • B.dir x) ⬝ᵥ B.dir x < -(B.dec2 x / 10) ∧ x + t • B.dir x ∈ B.Dom := fun t ht =>
    hab hx.1 (hball (by rw [Real.dist_eq, sub_zero, abs_of_nonneg ht.1]; linarith [ht.2]))
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => B.G (x + t • B.dir x)) (fun t => B.grad (x + t • B.dir x) ⬝ᵥ B.dir x) hs
    (fun t ht => (hB.line (ok t ht).2).continuousAt.continuousWithinAt) fun t ht => hB.line (ok t ⟨ht.1.le, ht.2.le⟩).2
  have k := (ok c ⟨hc.1.le, hc.2.le⟩).1
  rw [e, div_lt_iff₀ (by linarith)] at k
  simp only [zero_smul, add_zero, sub_zero] at k
  unfold Enough; nlinarith

lemma firstLen_spec (hθ : θ ∈ B.Dom) : 0 < B.firstLen θ ∧ ∀ s, 0 ≤ s → s ≤ B.firstLen θ → θ + s • B.dir θ ∈ B.Dom := by
  have hb : 0 < B.v ⬝ᵥ θ := hθ
  by_cases hc : B.v ⬝ᵥ (θ + B.dir θ) ≤ 0
  · have e : B.firstLen θ = 0.9 * (B.v ⬝ᵥ θ / -(B.v ⬝ᵥ B.dir θ)) := ite_eq_left hc
    have hneg : 0 < -(B.v ⬝ᵥ B.dir θ) := by rw [dotProduct_add] at hc; linarith
    refine ⟨by rw [e]; positivity, fun s h0 hs => ?_⟩
    show 0 < B.v ⬝ᵥ (θ + s • B.dir θ)
    rw [dot_line]
    rw [e, ← mul_div_assoc, le_div_iff₀ hneg] at hs
    linarith
  · have e : B.firstLen θ = 1 := ite_eq_right hc
    refine ⟨by rw [e]; exact one_pos, fun s h0 hs => ?_⟩
    show 0 < B.v ⬝ᵥ (θ + s • B.dir θ)
    rw [dot_line]
    rw [e] at hs
    have : 0 < B.v ⬝ᵥ (θ + B.dir θ) := not_le.1 hc
    rw [dotProduct_add] at this
    rcases le_total 0 (B.v ⬝ᵥ B.dir θ) with c | c
    · have := mul_nonneg h0 c; linarith
    · nlinarith

/-- The halving ends. -/
theorem Good.bowl_halving_ends (hB : B.Good) (hθ : θ ∈ B.Dom) : ∃ i : ℕ, B.Enough θ (B.firstLen θ / 2 ^ i) := by
  rcases (hB.dec2_nonneg hθ).eq_or_lt with h0 | h0
  · refine ⟨0, ?_⟩
    have : B.dir θ = 0 := by rw [dir, hB.flat_of_dec2 hθ h0.symm]; simp
    unfold Enough; rw [this, ← h0]; simp
  · obtain ⟨r, hr, hev⟩ := hB.short_steps hθ h0
    have hx := hev.self_of_nhds
    have f0 := (firstLen_spec hθ).1
    obtain ⟨i, hi⟩ := pow_unbounded_of_one_lt (B.firstLen θ / r) (one_lt_two)
    refine ⟨i, hx.2 _ (by positivity) ?_⟩
    rw [div_le_iff₀ (by positivity)]
    rw [div_lt_iff₀ hr] at hi; linarith

lemma Good.newton_spec (hB : B.Good) (hθ : θ ∈ B.Dom) :
    B.newton θ ∈ B.Dom ∧ 0 < B.taken θ ∧ B.G (B.newton θ) ≤ B.G θ - B.taken θ * B.dec2 θ / 10 := by
  classical
  have hex := hB.bowl_halving_ends hθ
  have f0 := firstLen_spec hθ
  have p : 0 < B.taken θ := div_pos f0.1 (by positivity)
  refine ⟨f0.2 _ p.le (div_le_self f0.1.le (one_le_pow₀ one_le_two)), p, ?_⟩
  have := Nat.find_spec hex
  have e : B.halvings θ = Nat.find hex := by rw [halvings, dite_eq_left hex]
  rw [← e] at this; exact this

/-- Around a place that is not the lowest every step brings `G` down by some fixed amount. -/
lemma Good.newton_falls (hB : B.Good) (hθ : θ ∈ B.Dom) (h0 : 0 < B.dec2 θ) : ∃ d > 0, ∀ᶠ x in 𝓝 θ, B.G (B.newton x) ≤ B.G x - d := by
  classical
  obtain ⟨r, hr, hev⟩ := hB.short_steps hθ h0
  have cd := hB.continuousAt_dir hθ
  have cv : ContinuousAt (fun x => B.v ⬝ᵥ x) θ := (continuous_dot _).continuousAt
  have cvd : ContinuousAt (fun x => |B.v ⬝ᵥ B.dir x|) θ := (ContinuousAt.comp (f := B.dir) (continuous_dot B.v).continuousAt cd).abs
  let A := |B.v ⬝ᵥ B.dir θ| + 1
  have hA : 0 < A := by positivity
  have hb : 0 < B.v ⬝ᵥ θ := hθ
  -- the first length is not short
  obtain ⟨f, hf, hfirst⟩ : ∃ f > 0, ∀ᶠ x in 𝓝 θ, f ≤ B.firstLen x := by
    refine ⟨min 1 (0.9 * (B.v ⬝ᵥ θ / 2 / A)), lt_min one_pos (by positivity), ?_⟩
    filter_upwards [cv.eventually (lt_mem_nhds (half_lt_self hb)), cvd.eventually (gt_mem_nhds (lt_add_one _))] with x h1 h2
    by_cases hc : B.v ⬝ᵥ (x + B.dir x) ≤ 0
    · have e : B.firstLen x = 0.9 * (B.v ⬝ᵥ x / -(B.v ⬝ᵥ B.dir x)) := ite_eq_left hc
      have hneg : 0 < -(B.v ⬝ᵥ B.dir x) := by rw [dotProduct_add] at hc; linarith [half_pos hb]
      rw [e]
      refine (min_le_right _ _).trans (mul_le_mul_of_nonneg_left ?_ (by norm_num))
      exact div_le_div₀ ((half_pos hb).trans h1).le h1.le hneg ((neg_le_abs _).trans h2.le)
    · rw [show B.firstLen x = 1 from ite_eq_right hc]; exact min_le_left _ _
  let c := min f (r / 2)
  have hc : 0 < c := lt_min hf (half_pos hr)
  refine ⟨c * (B.dec2 θ / 2) / 10, by positivity, ?_⟩
  filter_upwards [hev, hfirst, (hB.continuousAt_dec2 hθ).eventually (lt_mem_nhds (half_lt_self h0))] with x hx hfx h2
  obtain ⟨-, p, hfall⟩ := hB.newton_spec hx.1
  have len : c ≤ B.taken x := by
    have hex := hB.bowl_halving_ends hx.1
    have e : B.halvings x = Nat.find hex := by rw [halvings, dite_eq_left hex]
    rw [taken]
    rcases Nat.eq_zero_or_pos (B.halvings x) with h1 | h1
    · rw [h1, pow_zero, div_one]; exact (min_le_left _ _).trans hfx
    · -- the length before was too long, so above `r`
      obtain ⟨i, hi⟩ := Nat.exists_eq_succ_of_ne_zero h1.ne'
      have no := Nat.find_min hex (m := i) (by rw [← e, hi]; exact Nat.lt_succ_self i)
      have big : r < B.firstLen x / 2 ^ i := by
        by_contra hle
        exact no (hx.2 _ (div_pos (firstLen_spec hx.1).1 (by positivity)) (not_lt.1 hle))
      rw [hi, pow_succ, ← div_div]
      exact (min_le_right _ _).trans (by linarith)
  have : c * (B.dec2 θ / 2) ≤ B.taken x * B.dec2 x := mul_le_mul len h2.le (half_pos h0).le p.le
  linarith

/-- The steps go to the lowest point, from any start. -/
theorem Good.newton_converges (hB : B.Good) (hE : B.Edge) {θs : m → ℝ} (hs : B.Lowest θs) {θ0 : m → ℝ} (h0 : θ0 ∈ B.Dom) :
    Tendsto (fun i => B.newton^[i] θ0) atTop (𝓝 θs) := by
  set x : ℕ → m → ℝ := fun i => B.newton^[i] θ0 with hxd
  have hx : ∀ i, x (i + 1) = B.newton (x i) := fun i => Function.iterate_succ_apply' _ _ _
  have mem : ∀ i, x i ∈ B.Dom := fun i => by
    induction i with
    | zero => exact h0
    | succ i ih => rw [hx]; exact (hB.newton_spec ih).1
  have step : ∀ i, B.G (x (i + 1)) ≤ B.G (x i) := fun i => by
    rw [hx]
    obtain ⟨-, a, b⟩ := hB.newton_spec (mem i)
    have := mul_nonneg a.le (hB.dec2_nonneg (mem i))
    linarith
  have anti : Antitone fun i => B.G (x i) := antitone_nat_of_succ_le step
  have bdd : BddBelow (range fun i => B.G (x i)) := ⟨B.G θs, by rintro _ ⟨i, rfl⟩; exact hs.2 _ (mem i)⟩
  have hl := tendsto_atTop_ciInf anti bdd
  have hK := hB.compact_sublevel hE hs (B.G (x 0))
  have inK : ∀ i, x i ∈ {θ | θ ∈ B.Dom ∧ B.G θ ≤ B.G (x 0)} := fun i => ⟨mem i, anti (Nat.zero_le i)⟩
  refine hK.tendsto_nhds_of_unique_mapClusterPt (Eventually.of_forall inK) fun y hy hc => ?_
  have flat : B.dec2 y = 0 := by
    by_contra hne
    have pos := lt_of_le_of_ne (hB.dec2_nonneg hy.1) (Ne.symm hne)
    obtain ⟨d, hd0, hev⟩ := hB.newton_falls hy.1 pos
    have often := (mapClusterPt_iff_frequently.1 hc) _ hev
    have small : ∀ᶠ i in atTop, B.G (x i) - B.G (x (i + 1)) < d := by
      have := hl.sub ((tendsto_add_atTop_iff_nat 1).2 hl)
      rw [sub_self] at this
      exact this.eventually (gt_mem_nhds hd0)
    obtain ⟨i, h1, h2⟩ := (often.and_eventually small).exists
    rw [hx] at h2
    have h1 : B.G (B.newton (x i)) ≤ B.G (x i) - d := h1
    linarith
  have g0 := hB.flat_of_dec2 hy.1 flat
  by_contra hne
  have a := hB.above_tangent hy.1 hs.1 (Ne.symm hne)
  rw [g0, zero_dotProduct, add_zero] at a
  exact absurd (hs.2 y hy.1) (not_le.2 a)

end Bowl

end Surpyval.WeibullRegressions

#print axioms Surpyval.WeibullRegressions.Bowl.Good.newton_converges
