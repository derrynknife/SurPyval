import Mathlib

/-!
# Newton's steps, halved, for a convex function on a half space, or everywhere

What Theorem 2 of `docs/proofs/normal_direct.rst` says of the steps, for any function `G` of finitely many numbers that is smooth and strictly convex where `b = v'θ > 0` (or everywhere, without an `edge`). That minus the log-likelihood of the page is
one is in `NormalDirectRows.lean`.

A `Fall` has the function `G`, its slope `g`, the matrix `H` of its second slopes and the vector `v`; `Fall.Smooth` says that they are that.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.NormalDirectSteps

variable {m : Type*} [Fintype m]

/-- A function to be made small, with its slope, the matrix of its second slopes, and the vector that gives `b`. -/
structure Fall (m : Type*) where
  G : (m → ℝ) → ℝ
  g : (m → ℝ) → m → ℝ
  H : (m → ℝ) → Matrix m m ℝ
  v : m → ℝ
  /-- whether there is an edge, at `b = 0` -/
  edge : Prop := True

/-- Where it is asked for: `b > 0`, if there is an edge. -/
def Fall.Dom (S : Fall m) : Set (m → ℝ) := {θ | S.edge → 0 < S.v ⬝ᵥ θ}

/-- `g` is the slope of `G` and `H` that of `g`, along every line; both are smooth; and `H` is positive definite. -/
structure Fall.Smooth (S : Fall m) : Prop where
  d1 : ∀ θ ∈ S.Dom, ∀ h, HasDerivAt (fun t : ℝ => S.G (θ + t • h)) (S.g θ ⬝ᵥ h) 0
  d2 : ∀ θ ∈ S.Dom, ∀ h k, HasDerivAt (fun t : ℝ => S.g (θ + t • h) ⬝ᵥ k) (k ⬝ᵥ (S.H θ *ᵥ h)) 0
  cg : ∀ θ ∈ S.Dom, ∀ i, ContDiffAt ℝ 1 (fun x => S.g x i) θ
  cH : ∀ θ ∈ S.Dom, ∀ i j, ContDiffAt ℝ 1 (fun x => S.H x i j) θ
  cG : ContinuousOn S.G S.Dom
  pos : ∀ θ ∈ S.Dom, (S.H θ).PosDef

/-- A lowest point. -/
def Fall.Lowest (S : Fall m) (θ : m → ℝ) : Prop := θ ∈ S.Dom ∧ ∀ θ' ∈ S.Dom, S.G θ ≤ S.G θ'

variable {S : Fall m} {θ θ' h : m → ℝ}

lemma dot_line (r θ h : m → ℝ) (t : ℝ) : r ⬝ᵥ (θ + t • h) = r ⬝ᵥ θ + t * (r ⬝ᵥ h) := by rw [dotProduct_add, dotProduct_smul, smul_eq_mul]

lemma continuous_dot (v : m → ℝ) : Continuous fun θ : m → ℝ => v ⬝ᵥ θ := by unfold dotProduct; fun_prop

lemma dot_le (v θ : m → ℝ) : |v ⬝ᵥ θ| ≤ (∑ i, |v i|) * ‖θ‖ := by
  rw [Finset.sum_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (norm_le_pi_norm θ i) (abs_nonneg _)

lemma Fall.isOpen_dom : IsOpen S.Dom := by
  by_cases hE : S.edge
  · have : S.Dom = {θ | 0 < S.v ⬝ᵥ θ} := by ext θ; exact ⟨fun h => h hE, fun h _ => h⟩
    rw [this]; exact isOpen_lt continuous_const (continuous_dot _)
  · have : S.Dom = univ := eq_univ_of_forall fun _ h => absurd h hE
    rw [this]; exact isOpen_univ

lemma Fall.convex_dom : Convex ℝ S.Dom := fun x hx y hy a b ha hb hab hE => by
  show 0 < S.v ⬝ᵥ (a • x + b • y)
  have h1 : 0 < S.v ⬝ᵥ x := hx hE
  have h2 : 0 < S.v ⬝ᵥ y := hy hE
  rw [dotProduct_add, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul]
  rcases ha.eq_or_lt with rfl | ha
  · rw [zero_add] at hab; rw [hab]; linarith
  · have := mul_pos ha h1; have := mul_nonneg hb h2.le; linarith

lemma Fall.line_mem {t : ℝ} (hθ : θ ∈ S.Dom) (hh : θ + h ∈ S.Dom) (h0 : 0 ≤ t) (h1 : t ≤ 1) : θ + t • h ∈ S.Dom := by
  have := S.convex_dom hθ hh (sub_nonneg.2 h1) h0 (by ring)
  convert this using 1
  module

/-! ## Along a line -/

lemma Fall.Smooth.line1 (hS : S.Smooth) {t : ℝ} (ht : θ + t • h ∈ S.Dom) : HasDerivAt (fun t : ℝ => S.G (θ + t • h)) (S.g (θ + t • h) ⬝ᵥ h) t := by
  have a := hS.d1 _ ht h
  have b : HasDerivAt (fun s : ℝ => s - t) 1 t := (hasDerivAt_id t).sub_const t
  have c := HasDerivAt.comp t (h₂ := fun s : ℝ => S.G (θ + t • h + s • h)) (by rw [sub_self]; exact a) b
  rw [mul_one] at c
  refine c.congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)
  simp only [Function.comp]; congr 1; module

lemma Fall.Smooth.line2 (hS : S.Smooth) {t : ℝ} (ht : θ + t • h ∈ S.Dom) (k : m → ℝ) :
    HasDerivAt (fun t : ℝ => S.g (θ + t • h) ⬝ᵥ k) (k ⬝ᵥ (S.H (θ + t • h) *ᵥ h)) t := by
  have a := hS.d2 _ ht h k
  have b : HasDerivAt (fun s : ℝ => s - t) 1 t := (hasDerivAt_id t).sub_const t
  have c := HasDerivAt.comp t (h₂ := fun s : ℝ => S.g (θ + t • h + s • h) ⬝ᵥ k) (by rw [sub_self]; exact a) b
  rw [mul_one] at c
  refine c.congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)
  simp only [Function.comp]; congr 2; module

lemma Fall.Smooth.quad_pos (hS : S.Smooth) (hθ : θ ∈ S.Dom) (hh : h ≠ 0) : 0 < h ⬝ᵥ (S.H θ *ᵥ h) := by
  simpa using (hS.pos θ hθ).dotProduct_mulVec_pos hh

lemma Fall.Smooth.quad_nonneg (hS : S.Smooth) (hθ : θ ∈ S.Dom) (h : m → ℝ) : 0 ≤ h ⬝ᵥ (S.H θ *ᵥ h) := by
  simpa using (hS.pos θ hθ).posSemidef.dotProduct_mulVec_nonneg h

/-- `G` is above its tangent planes. -/
lemma Fall.Smooth.above_tangent (hS : S.Smooth) (hθ : θ ∈ S.Dom) (hθ' : θ' ∈ S.Dom) (hne : θ' ≠ θ) : S.G θ + S.g θ ⬝ᵥ (θ' - θ) < S.G θ' := by
  have mem : ∀ t ∈ Icc (0 : ℝ) 1, θ + t • (θ' - θ) ∈ S.Dom := fun t ht => S.line_mem hθ (by rwa [add_sub_cancel]) ht.1 ht.2
  have mono : StrictMonoOn (fun t : ℝ => S.g (θ + t • (θ' - θ)) ⬝ᵥ (θ' - θ)) (Icc 0 1) :=
    strictMonoOn_of_deriv_pos (convex_Icc 0 1) (fun t ht => (hS.line2 (mem t ht) _).continuousAt.continuousWithinAt)
      fun t ht => by rw [(hS.line2 (mem t (interior_subset ht)) _).deriv]; exact hS.quad_pos (mem t (interior_subset ht)) (sub_ne_zero.2 hne)
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => S.G (θ + t • (θ' - θ))) _ one_pos
    (fun t ht => (hS.line1 (mem t ht)).continuousAt.continuousWithinAt) fun t ht => hS.line1 (mem t ⟨ht.1.le, ht.2.le⟩)
  have := mono (left_mem_Icc.2 zero_le_one) ⟨hc.1.le, hc.2.le⟩ hc.1
  simp only [zero_smul, add_zero, one_smul, sub_zero, div_one, add_sub_cancel] at this e
  linarith

lemma Fall.Smooth.above_tangent' (hS : S.Smooth) (hθ : θ ∈ S.Dom) (hθ' : θ' ∈ S.Dom) : S.G θ + S.g θ ⬝ᵥ (θ' - θ) ≤ S.G θ' := by
  by_cases hne : θ' = θ
  · rw [hne]; simp
  · exact (hS.above_tangent hθ hθ' hne).le

/-- `G` is strictly convex. -/
theorem Fall.Smooth.strictConvexOn (hS : S.Smooth) : StrictConvexOn ℝ S.Dom S.G := by
  refine ⟨S.convex_dom, fun x hx y hy hxy a b ha hb hab => ?_⟩
  have hz := S.convex_dom hx hy ha.le hb.le hab
  obtain rfl : b = 1 - a := by linarith
  set z := a • x + (1 - a) • y with hzd
  have h1 := hS.above_tangent hz hx fun e => hxy (by
    have : (1 - a) • (x - y) = 0 := by
      have : x - z = 0 := sub_eq_zero.2 e
      rw [← this, hzd]; module
    exact sub_eq_zero.1 ((smul_eq_zero.1 this).resolve_left hb.ne'))
  have h2 := hS.above_tangent' hz hy
  have e : a * (S.g z ⬝ᵥ (x - z)) + (1 - a) * (S.g z ⬝ᵥ (y - z)) = 0 := by
    rw [← smul_eq_mul, ← smul_eq_mul, ← dotProduct_smul, ← dotProduct_smul, ← dotProduct_add]
    have : a • (x - z) + (1 - a) • (y - z) = 0 := by rw [hzd]; module
    rw [this]; simp
  simp only [smul_eq_mul]
  nlinarith [mul_lt_mul_of_pos_left h1 ha, mul_le_mul_of_nonneg_left h2 hb.le]

/-- There is one lowest point at most. -/
theorem Fall.Smooth.one_lowest (hS : S.Smooth) (a : S.Lowest θ) (b : S.Lowest θ') : θ = θ' :=
  hS.strictConvexOn.eq_of_isMinOn (fun x hx => a.2 x hx) (fun x hx => b.2 x hx) a.1 b.1

/-- At a lowest point the slope is 0. -/
lemma Fall.Smooth.slope_lowest (hS : S.Smooth) (a : S.Lowest θ) : S.g θ = 0 := by
  have key : S.g θ ⬝ᵥ S.g θ = 0 := by
    have d := hS.d1 θ a.1 (S.g θ)
    have loc : IsLocalMin (fun t : ℝ => S.G (θ + t • S.g θ)) 0 := by
      have c : Continuous fun t : ℝ => θ + t • S.g θ := by fun_prop
      have : ∀ᶠ t : ℝ in 𝓝 0, θ + t • S.g θ ∈ S.Dom := c.continuousAt.eventually (S.isOpen_dom.mem_nhds (by simpa using a.1))
      filter_upwards [this] with t ht
      simpa using a.2 _ ht
    exact loc.hasDerivAt_eq_zero d
  exact dotProduct_self_eq_zero.1 key

/-- Where the slope is 0 it is the lowest point. -/
lemma Fall.Smooth.lowest_of_flat (hS : S.Smooth) (hθ : θ ∈ S.Dom) (h0 : S.g θ = 0) : S.Lowest θ :=
  ⟨hθ, fun θ' h' => by have := hS.above_tangent' hθ h'; rwa [h0, zero_dotProduct, add_zero] at this⟩

/-! ## The places that are not above a number -/

/-- If there is a lowest point they are bounded. -/
theorem Fall.Smooth.bounded_sublevel (hS : S.Smooth) {θs : m → ℝ} (hs : S.Lowest θs) (c : ℝ) : ∃ R, ∀ θ ∈ S.Dom, S.G θ ≤ c → ‖θ‖ ≤ R := by
  rcases subsingleton_or_nontrivial (m → ℝ) with hsub | hnon
  · exact ⟨0, fun θ _ _ => by rw [Subsingleton.elim θ 0, norm_zero]⟩
  obtain ⟨ρ, hρ, hball⟩ := Metric.nhds_basis_closedBall.mem_iff.1 (S.isOpen_dom.mem_nhds hs.1)
  have hne : (Metric.sphere θs ρ).Nonempty := NormedSpace.sphere_nonempty.2 hρ.le
  obtain ⟨q, hq, hmin⟩ := (isCompact_sphere θs ρ).exists_isMinOn hne (hS.cG.mono (Metric.sphere_subset_closedBall.trans hball))
  have hqD := hball (Metric.sphere_subset_closedBall hq)
  have hqs : q ≠ θs := fun e => by rw [e] at hq; simp at hq; exact hρ.ne hq
  have up : S.G θs < S.G q := by
    refine lt_of_le_of_ne (hs.2 q hqD) fun e => hqs ?_
    exact (hS.one_lowest hs ⟨hqD, fun θ' h' => e ▸ hs.2 θ' h'⟩).symm
  set d := S.G q - S.G θs with hd
  have d0 : 0 < d := sub_pos.2 up
  refine ⟨‖θs‖ + ρ + ρ * |c - S.G θs| / d, fun θ hθ hc => ?_⟩
  have tri : ‖θ‖ ≤ ‖θs‖ + ‖θ - θs‖ := by simpa using norm_add_le θs (θ - θs)
  have n0 : 0 ≤ ρ * |c - S.G θs| / d := by positivity
  rcases le_total ‖θ - θs‖ ρ with h1 | h1
  · linarith
  · have L0 : 0 < ‖θ - θs‖ := hρ.trans_le h1
    set s := ρ / ‖θ - θs‖ with hsd
    have s0 : 0 < s := div_pos hρ L0
    have s1 : s ≤ 1 := (div_le_one L0).2 h1
    have on : (1 - s) • θs + s • θ ∈ Metric.sphere θs ρ := by
      rw [mem_sphere_iff_norm, show (1 - s) • θs + s • θ - θs = s • (θ - θs) by module, norm_smul, Real.norm_of_nonneg s0.le, hsd]
      field_simp
    have a := hmin on
    have b := hS.strictConvexOn.convexOn.2 hs.1 hθ (sub_nonneg.2 s1) s0.le (by ring)
    simp only [smul_eq_mul, mem_ofPred_eq] at a b
    have e : d ≤ s * |c - S.G θs| := by
      have : s * (S.G θ - S.G θs) ≤ s * |c - S.G θs| := mul_le_mul_of_nonneg_left ((by linarith : _ ≤ c - S.G θs).trans (le_abs_self _)) s0.le
      rw [hd]; linarith
    have : ‖θ - θs‖ ≤ ρ * |c - S.G θs| / d := by
      rw [le_div_iff₀ d0]
      calc ‖θ - θs‖ * d ≤ ‖θ - θs‖ * (s * |c - S.G θs|) := mul_le_mul_of_nonneg_left e L0.le
        _ = _ := by rw [hsd]; field_simp
    linarith

/-- What are no higher than `c` are closed and bounded, if they are no further out than `R` and `b` is at least `δ` there. -/
lemma fall_compact_of (hS : S.Smooth) {R δ c : ℝ} (hR : ∀ θ ∈ S.Dom, S.G θ ≤ c → ‖θ‖ ≤ R) (hδ : 0 < δ) (low : ∀ θ ∈ S.Dom, ‖θ‖ ≤ R → S.G θ ≤ c → S.edge → δ ≤ S.v ⬝ᵥ θ) :
    IsCompact {θ | θ ∈ S.Dom ∧ S.G θ ≤ c} := by
  let Q : Set (m → ℝ) := Metric.closedBall 0 R ∩ {θ | S.edge → δ ≤ S.v ⬝ᵥ θ}
  have hQ : IsCompact Q := (isCompact_closedBall _ _).inter_right (by
    by_cases hE : S.edge
    · simp only [hE, true_imp_iff]; exact isClosed_le continuous_const (continuous_dot _)
    · simp only [hE, false_imp_iff]; exact isClosed_univ)
  have hQD : Q ⊆ S.Dom := fun θ hθ hE => hδ.trans_le (hθ.2 hE)
  have e : {θ | θ ∈ S.Dom ∧ S.G θ ≤ c} = Q ∩ S.G ⁻¹' Iic c := by
    ext θ
    exact ⟨fun h' => ⟨⟨mem_closedBall_zero_iff.2 (hR θ h'.1 h'.2), low θ h'.1 (hR θ h'.1 h'.2) h'.2⟩, h'.2⟩, fun h' => ⟨hQD h'.1, h'.2⟩⟩
  rw [e]
  exact hQ.of_isClosed_subset ((hS.cG.mono hQD).preimage_isClosed_of_isClosed hQ.isClosed isClosed_Iic) inter_subset_left

/-- `G` is high near `b = 0`, on any bounded set. -/
def Fall.Wall (S : Fall m) : Prop := S.edge → ∀ R c, ∃ δ > 0, ∀ θ ∈ S.Dom, ‖θ‖ ≤ R → S.G θ ≤ c → δ ≤ S.v ⬝ᵥ θ

/-- With a lowest point and high near `b = 0`, they are closed and bounded. -/
theorem Fall.Smooth.fall_compact (hS : S.Smooth) (hw : S.Wall) {θs : m → ℝ} (hs : S.Lowest θs) (c : ℝ) : IsCompact {θ | θ ∈ S.Dom ∧ S.G θ ≤ c} := by
  obtain ⟨R, hR⟩ := hS.bounded_sublevel hs c
  obtain ⟨δ, hδ, low⟩ : ∃ δ > 0, ∀ θ ∈ S.Dom, ‖θ‖ ≤ R → S.G θ ≤ c → S.edge → δ ≤ S.v ⬝ᵥ θ := by
    by_cases hE : S.edge
    · obtain ⟨δ, hδ, low⟩ := hw hE R c; exact ⟨δ, hδ, fun θ a b c _ => low θ a b c⟩
    · exact ⟨1, one_pos, fun _ _ _ _ h => absurd h hE⟩
  exact fall_compact_of hS hR hδ low

/-! ## The steps -/

section Steps

variable [DecidableEq m]

/-- The direction `-H⁻¹ g`. -/
noncomputable def Fall.dir (S : Fall m) (θ : m → ℝ) : m → ℝ := -((S.H θ)⁻¹ *ᵥ S.g θ)

/-- `λ²`. -/
noncomputable def Fall.dec2 (S : Fall m) (θ : m → ℝ) : ℝ := S.g θ ⬝ᵥ ((S.H θ)⁻¹ *ᵥ S.g θ)

open Classical in
/-- The first length to try: 1; or, if there is an edge and the whole step brings `b` to 0 or below, 0.9 of what would bring it to 0. -/
noncomputable def Fall.firstLen (S : Fall m) (θ : m → ℝ) : ℝ :=
  if S.edge ∧ S.v ⬝ᵥ (θ + S.dir θ) ≤ 0 then 0.9 * (S.v ⬝ᵥ θ / -(S.v ⬝ᵥ S.dir θ)) else 1

/-- `G` falls by at least `s λ² / 10`. -/
def Fall.Enough (S : Fall m) (θ : m → ℝ) (s : ℝ) : Prop := S.G (θ + s • S.dir θ) ≤ S.G θ - s * S.dec2 θ / 10

open Classical in
/-- How often a length is halved: until `G` falls enough. (That this ends is `Fall.Smooth.fall_halving_ends`.) -/
noncomputable def Fall.halvings (S : Fall m) (θ : m → ℝ) (r : ℝ) : ℕ := if h : ∃ i : ℕ, S.Enough θ (r / 2 ^ i) then Nat.find h else 0

/-- The length of a step. -/
noncomputable def Fall.stepLen (S : Fall m) (θ : m → ℝ) : ℝ := S.firstLen θ / 2 ^ S.halvings θ (S.firstLen θ)

/-- One step. -/
noncomputable def Fall.newton (S : Fall m) (θ : m → ℝ) : m → ℝ := θ + S.stepLen θ • S.dir θ

lemma Fall.Smooth.continuousAt_g (hS : S.Smooth) (hθ : θ ∈ S.Dom) : ContinuousAt S.g θ :=
  continuousAt_pi.2 fun i => (hS.cg θ hθ i).continuousAt

lemma Fall.Smooth.continuousAt_H (hS : S.Smooth) (hθ : θ ∈ S.Dom) : ContinuousAt S.H θ :=
  continuousAt_pi.2 fun i => continuousAt_pi.2 fun j => (hS.cH θ hθ i j).continuousAt

lemma Fall.Smooth.continuousAt_inv (hS : S.Smooth) (hθ : θ ∈ S.Dom) : ContinuousAt (fun θ => (S.H θ)⁻¹) θ := by
  have hdet : (S.H θ).det ≠ 0 := (hS.pos θ hθ).det_pos.ne'
  have cH := hS.continuousAt_H hθ
  have e : (fun θ => (S.H θ)⁻¹) = fun θ => ((S.H θ).det)⁻¹ • (S.H θ).adjugate := by
    funext θ; rw [Matrix.inv_def, Ring.inverse_eq_inv']
  rw [e]
  have c1 : ContinuousAt (fun θ => (S.H θ).det) θ := ContinuousAt.comp (f := S.H) (g := Matrix.det) (continuous_id.matrix_det.continuousAt) cH
  have c2 : ContinuousAt (fun θ => (S.H θ).adjugate) θ := ContinuousAt.comp (f := S.H) (g := Matrix.adjugate) (continuous_id.matrix_adjugate.continuousAt) cH
  exact (c1.inv₀ hdet).smul c2

lemma Fall.Smooth.continuousAt_dir (hS : S.Smooth) (hθ : θ ∈ S.Dom) : ContinuousAt S.dir θ := by
  have mv : Continuous fun q : Matrix m m ℝ × (m → ℝ) => q.1 *ᵥ q.2 := continuous_fst.matrix_mulVec continuous_snd
  exact (ContinuousAt.comp (f := fun θ => ((S.H θ)⁻¹, S.g θ)) mv.continuousAt ((hS.continuousAt_inv hθ).prodMk (hS.continuousAt_g hθ))).neg

lemma Fall.dec2_eq (θ : m → ℝ) : S.g θ ⬝ᵥ S.dir θ = -S.dec2 θ := by rw [Fall.dir, dotProduct_neg, Fall.dec2]

lemma Fall.Smooth.H_dir (hS : S.Smooth) (hθ : θ ∈ S.Dom) : S.H θ *ᵥ S.dir θ = -S.g θ := by
  have hu : IsUnit (S.H θ).det := (hS.pos θ hθ).det_pos.ne'.isUnit
  rw [Fall.dir, mulVec_neg, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]

/-- `λ²` is the second slope along the step. -/
lemma Fall.Smooth.dec2_quad (hS : S.Smooth) (hθ : θ ∈ S.Dom) : S.dir θ ⬝ᵥ (S.H θ *ᵥ S.dir θ) = S.dec2 θ := by
  rw [hS.H_dir hθ, dotProduct_neg, dotProduct_comm, S.dec2_eq, neg_neg]

lemma Fall.Smooth.dec2_nonneg (hS : S.Smooth) (hθ : θ ∈ S.Dom) : 0 ≤ S.dec2 θ := by
  rw [← hS.dec2_quad hθ]; exact hS.quad_nonneg hθ _

/-- Where `λ = 0` the slope is 0. -/
lemma Fall.Smooth.flat_of_dec2 (hS : S.Smooth) (hθ : θ ∈ S.Dom) (h0 : S.dec2 θ = 0) : S.g θ = 0 := by
  by_contra hne
  have : 0 < S.dec2 θ := by simpa [Fall.dec2] using (hS.pos θ hθ).inv.dotProduct_mulVec_pos hne
  exact this.ne' h0

lemma Fall.Smooth.continuousAt_dec2 (hS : S.Smooth) (hθ : θ ∈ S.Dom) : ContinuousAt S.dec2 θ := by
  have e : S.dec2 = fun z => -(S.g z ⬝ᵥ S.dir z) := by funext z; rw [S.dec2_eq, neg_neg]
  rw [e]
  have dot : Continuous fun w : (m → ℝ) × (m → ℝ) => w.1 ⬝ᵥ w.2 := by unfold dotProduct; fun_prop
  exact (ContinuousAt.comp (f := fun z => (S.g z, S.dir z)) dot.continuousAt ((hS.continuousAt_g hθ).prodMk (hS.continuousAt_dir hθ))).neg

/-- Around a place that is not the lowest every short step brings `G` down enough. -/
lemma Fall.Smooth.short_steps (hS : S.Smooth) (hθ : θ ∈ S.Dom) (h0 : 0 < S.dec2 θ) :
    ∃ r > 0, ∀ᶠ x in 𝓝 θ, x ∈ S.Dom ∧ ∀ s, 0 < s → s ≤ r → S.Enough x s := by
  have cd := hS.continuousAt_dir hθ
  have cg := hS.continuousAt_g hθ
  let q : (m → ℝ) × ℝ → (m → ℝ) := fun z => z.1 + z.2 • S.dir z.1
  have cd' : ContinuousAt (fun z : (m → ℝ) × ℝ => S.dir z.1) (θ, 0) := ContinuousAt.comp (f := Prod.fst) (x := ((θ, 0) : (m → ℝ) × ℝ)) cd continuousAt_fst
  have cq : ContinuousAt q (θ, 0) := continuousAt_fst.add (continuousAt_snd.smul cd')
  have q0 : q (θ, 0) = θ := by simp [q]
  have cgq : ContinuousAt (fun z => S.g (q z)) (θ, 0) := ContinuousAt.comp (g := S.g) (f := q) (x := ((θ, 0) : (m → ℝ) × ℝ)) (by rw [q0]; exact cg) cq
  have dot : Continuous fun w : (m → ℝ) × (m → ℝ) => w.1 ⬝ᵥ w.2 := by unfold dotProduct; fun_prop
  have cs : ContinuousAt (fun z : (m → ℝ) × ℝ => S.g (q z) ⬝ᵥ S.dir z.1) (θ, 0) := ContinuousAt.comp (f := fun z : (m → ℝ) × ℝ => (S.g (q z), S.dir z.1)) dot.continuousAt (cgq.prodMk cd')
  have c2 : ContinuousAt (fun z : (m → ℝ) × ℝ => S.dec2 z.1) (θ, 0) := ContinuousAt.comp (f := Prod.fst) (x := ((θ, 0) : (m → ℝ) × ℝ)) (hS.continuousAt_dec2 hθ) continuousAt_fst
  have down : ∀ᶠ z : (m → ℝ) × ℝ in 𝓝 (θ, 0), S.g (q z) ⬝ᵥ S.dir z.1 < -(S.dec2 z.1 / 10) := by
    refine cs.eventually_lt (c2.div_const 10).neg ?_
    rw [q0, S.dec2_eq]; dsimp only; linarith
  have dom : ∀ᶠ z in 𝓝 ((θ, 0) : (m → ℝ) × ℝ), q z ∈ S.Dom := cq.eventually (by rw [q0]; exact S.isOpen_dom.mem_nhds hθ)
  rw [nhds_prod_eq] at down dom
  obtain ⟨pa, ha, pb, hb, hab⟩ := eventually_prod_iff.1 (down.and dom)
  obtain ⟨r, hr, hball⟩ := Metric.eventually_nhds_iff.1 hb
  refine ⟨r / 2, half_pos hr, (ha.and (S.isOpen_dom.mem_nhds hθ)).mono fun x hx => ⟨hx.2, fun s hs hsr => ?_⟩⟩
  have ok : ∀ t ∈ Icc 0 s, S.g (x + t • S.dir x) ⬝ᵥ S.dir x < -(S.dec2 x / 10) ∧ x + t • S.dir x ∈ S.Dom := fun t ht =>
    hab hx.1 (hball (by rw [Real.dist_eq, sub_zero, abs_of_nonneg ht.1]; linarith [ht.2]))
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => S.G (x + t • S.dir x)) (fun t => S.g (x + t • S.dir x) ⬝ᵥ S.dir x) hs
    (fun t ht => (hS.line1 (ok t ht).2).continuousAt.continuousWithinAt) fun t ht => hS.line1 (ok t ⟨ht.1.le, ht.2.le⟩).2
  have k := (ok c ⟨hc.1.le, hc.2.le⟩).1
  rw [e, div_lt_iff₀ (by linarith)] at k
  simp only [zero_smul, add_zero, sub_zero] at k
  unfold Fall.Enough; nlinarith

lemma Fall.firstLen_spec (hθ : θ ∈ S.Dom) : 0 < S.firstLen θ ∧ ∀ s, 0 ≤ s → s ≤ S.firstLen θ → θ + s • S.dir θ ∈ S.Dom := by
  by_cases hc : S.edge ∧ S.v ⬝ᵥ (θ + S.dir θ) ≤ 0
  · have e : S.firstLen θ = 0.9 * (S.v ⬝ᵥ θ / -(S.v ⬝ᵥ S.dir θ)) := ite_eq_left hc
    have hb := hθ hc.1
    have hneg : 0 < -(S.v ⬝ᵥ S.dir θ) := by have := hc.2; rw [dotProduct_add] at this; linarith
    refine ⟨by rw [e]; positivity, fun s h0 hs _ => ?_⟩
    rw [dot_line]
    rw [e, ← mul_div_assoc, le_div_iff₀ hneg] at hs
    linarith
  · have e : S.firstLen θ = 1 := ite_eq_right hc
    exact ⟨by rw [e]; exact one_pos, fun s h0 hs => S.line_mem hθ (fun hE => not_le.1 fun h' => hc ⟨hE, h'⟩) h0 (e ▸ hs)⟩

/-- The halving ends, from any first length that is allowed. -/
theorem Fall.Smooth.fall_halving_ends (hS : S.Smooth) (hθ : θ ∈ S.Dom) {r0 : ℝ} (h1 : 0 < r0) : ∃ i : ℕ, S.Enough θ (r0 / 2 ^ i) := by
  rcases (hS.dec2_nonneg hθ).eq_or_lt with h0 | h0
  · refine ⟨0, ?_⟩
    have : S.dir θ = 0 := by rw [Fall.dir, hS.flat_of_dec2 hθ h0.symm]; simp
    unfold Fall.Enough; rw [this, ← h0]; simp
  · obtain ⟨r, hr, hev⟩ := hS.short_steps hθ h0
    have hx := hev.self_of_nhds
    obtain ⟨i, hi⟩ := pow_unbounded_of_one_lt (r0 / r) (one_lt_two)
    refine ⟨i, hx.2 _ (by positivity) ?_⟩
    rw [div_le_iff₀ (by positivity)]
    rw [div_lt_iff₀ hr] at hi; linarith

/-- What a halved length is: it is enough, and either it is the first or twice of it is not enough. -/
lemma Fall.Smooth.halved_spec (hS : S.Smooth) (hθ : θ ∈ S.Dom) {r0 : ℝ} (h1 : 0 < r0) :
    S.Enough θ (r0 / 2 ^ S.halvings θ r0) ∧ (S.halvings θ r0 = 0 ∨ ¬ S.Enough θ (2 * (r0 / 2 ^ S.halvings θ r0)) ∧ 2 * (r0 / 2 ^ S.halvings θ r0) ≤ r0) := by
  classical
  have hex := hS.fall_halving_ends hθ h1
  have e : S.halvings θ r0 = Nat.find hex := by rw [Fall.halvings, dite_eq_left hex]
  have := Nat.find_spec hex
  rw [← e] at this
  refine ⟨this, ?_⟩
  rcases Nat.eq_zero_or_pos (S.halvings θ r0) with h2 | h2
  · exact .inl h2
  · right
    obtain ⟨i, hi⟩ := Nat.exists_eq_succ_of_ne_zero h2.ne'
    have no := Nat.find_min hex (m := i) (by rw [← e, hi]; exact Nat.lt_succ_self i)
    have e2 : 2 * (r0 / 2 ^ S.halvings θ r0) = r0 / 2 ^ i := by rw [hi, pow_succ]; field_simp
    rw [e2]
    exact ⟨no, div_le_self h1.le (one_le_pow₀ one_le_two)⟩

lemma Fall.Smooth.newton_spec (hS : S.Smooth) (hθ : θ ∈ S.Dom) :
    S.newton θ ∈ S.Dom ∧ 0 < S.stepLen θ ∧ S.G (S.newton θ) ≤ S.G θ - S.stepLen θ * S.dec2 θ / 10 := by
  have f0 := S.firstLen_spec hθ
  have p : 0 < S.stepLen θ := div_pos f0.1 (by positivity)
  exact ⟨f0.2 _ p.le (div_le_self f0.1.le (one_le_pow₀ one_le_two)), p, (hS.halved_spec hθ f0.1).1⟩

/-- Around any place the first length is not short. -/
lemma Fall.Smooth.firstLen_ge (hS : S.Smooth) (hθ : θ ∈ S.Dom) : ∃ f > 0, ∀ᶠ x in 𝓝 θ, f ≤ S.firstLen x := by
  by_cases hE : S.edge
  · have cd := hS.continuousAt_dir hθ
    have cv : ContinuousAt (fun x => S.v ⬝ᵥ x) θ := (continuous_dot _).continuousAt
    have cvd : ContinuousAt (fun x => |S.v ⬝ᵥ S.dir x|) θ := (ContinuousAt.comp (f := S.dir) (continuous_dot S.v).continuousAt cd).abs
    let A := |S.v ⬝ᵥ S.dir θ| + 1
    have hA : 0 < A := by positivity
    have hb := hθ hE
    refine ⟨min 1 (0.9 * (S.v ⬝ᵥ θ / 2 / A)), lt_min one_pos (by positivity), ?_⟩
    filter_upwards [cv.eventually (lt_mem_nhds (half_lt_self hb)), cvd.eventually (gt_mem_nhds (lt_add_one _))] with x h1 h2
    by_cases hc : S.edge ∧ S.v ⬝ᵥ (x + S.dir x) ≤ 0
    · have e : S.firstLen x = 0.9 * (S.v ⬝ᵥ x / -(S.v ⬝ᵥ S.dir x)) := ite_eq_left hc
      have hneg : 0 < -(S.v ⬝ᵥ S.dir x) := by have := hc.2; rw [dotProduct_add] at this; linarith [half_pos hb]
      rw [e]
      refine (min_le_right _ _).trans (mul_le_mul_of_nonneg_left ?_ (by norm_num))
      exact div_le_div₀ ((half_pos hb).trans h1).le h1.le hneg ((neg_le_abs _).trans h2.le)
    · rw [show S.firstLen x = 1 from ite_eq_right hc]; exact min_le_left _ _
  · exact ⟨1, one_pos, Eventually.of_forall fun x => (show S.firstLen x = 1 from ite_eq_right fun h => hE h.1).ge⟩

/-- Around a place that is not the lowest every step brings `G` down by some fixed amount. -/
lemma Fall.Smooth.newton_falls (hS : S.Smooth) (hθ : θ ∈ S.Dom) (h0 : 0 < S.dec2 θ) : ∃ d > 0, ∀ᶠ x in 𝓝 θ, S.G (S.newton x) ≤ S.G x - d := by
  obtain ⟨r, hr, hev⟩ := hS.short_steps hθ h0
  obtain ⟨f, hf, hfirst⟩ := hS.firstLen_ge hθ
  let c := min f (r / 2)
  have hc : 0 < c := lt_min hf (half_pos hr)
  refine ⟨c * (S.dec2 θ / 2) / 10, by positivity, ?_⟩
  filter_upwards [hev, hfirst, (hS.continuousAt_dec2 hθ).eventually (lt_mem_nhds (half_lt_self h0))] with x hx hfx h2
  obtain ⟨-, p, hfall⟩ := hS.newton_spec hx.1
  have len : c ≤ S.stepLen x := by
    rcases (hS.halved_spec hx.1 (S.firstLen_spec hx.1).1).2 with h1 | ⟨no, -⟩
    · rw [Fall.stepLen, h1, pow_zero, div_one]; exact (min_le_left _ _).trans hfx
    · have big : r < 2 * S.stepLen x := by
        by_contra hle
        exact no (hx.2 _ (by have := p; unfold Fall.stepLen at this; linarith) (not_lt.1 hle))
      exact (min_le_right _ _).trans (by linarith)
  have : c * (S.dec2 θ / 2) ≤ S.stepLen x * S.dec2 x := mul_le_mul len h2.le (half_pos h0).le p.le
  linarith

/-- Any places that follow each other by a step go to the lowest point, if those no higher than the first are closed and bounded. -/
theorem Fall.Smooth.fall_newton_from (hS : S.Smooth) {θs : m → ℝ} (hs : S.Lowest θs) {x : ℕ → m → ℝ} (h0 : x 0 ∈ S.Dom) (hx : ∀ i, x (i + 1) = S.newton (x i)) (hK : IsCompact {θ | θ ∈ S.Dom ∧ S.G θ ≤ S.G (x 0)}) :
    (∀ i, x i ∈ S.Dom) ∧ Tendsto x atTop (𝓝 θs) := by
  have mem : ∀ i, x i ∈ S.Dom := fun i => by
    induction i with
    | zero => exact h0
    | succ i ih => rw [hx]; exact (hS.newton_spec ih).1
  refine ⟨mem, ?_⟩
  have step : ∀ i, S.G (x (i + 1)) ≤ S.G (x i) := fun i => by
    rw [hx]
    obtain ⟨-, a, b⟩ := hS.newton_spec (mem i)
    have := mul_nonneg a.le (hS.dec2_nonneg (mem i))
    linarith
  have anti : Antitone fun i => S.G (x i) := antitone_nat_of_succ_le step
  have bdd : BddBelow (range fun i => S.G (x i)) := ⟨S.G θs, by rintro _ ⟨i, rfl⟩; exact hs.2 _ (mem i)⟩
  have hl := tendsto_atTop_ciInf anti bdd
  have inK : ∀ i, x i ∈ {θ | θ ∈ S.Dom ∧ S.G θ ≤ S.G (x 0)} := fun i => ⟨mem i, anti (Nat.zero_le i)⟩
  refine hK.tendsto_nhds_of_unique_mapClusterPt (Eventually.of_forall inK) fun y hy hc => ?_
  have flat : S.dec2 y = 0 := by
    by_contra hne
    have pos := lt_of_le_of_ne (hS.dec2_nonneg hy.1) (Ne.symm hne)
    obtain ⟨d, hd0, hev⟩ := hS.newton_falls hy.1 pos
    have often := (mapClusterPt_iff_frequently.1 hc) _ hev
    have small : ∀ᶠ i in atTop, S.G (x i) - S.G (x (i + 1)) < d := by
      have := hl.sub ((tendsto_add_atTop_iff_nat 1).2 hl)
      rw [sub_self] at this
      exact this.eventually (gt_mem_nhds hd0)
    obtain ⟨i, h1, h2⟩ := (often.and_eventually small).exists
    rw [hx] at h2
    have h1 : S.G (S.newton (x i)) ≤ S.G (x i) - d := h1
    linarith
  exact hS.one_lowest (hS.lowest_of_flat hy.1 (hS.flat_of_dec2 hy.1 flat)) hs

/-- Any places that follow each other by a step go to the lowest point. -/
theorem Fall.Smooth.fall_newton_seq (hS : S.Smooth) (hw : S.Wall) {θs : m → ℝ} (hs : S.Lowest θs) {x : ℕ → m → ℝ} (h0 : x 0 ∈ S.Dom) (hx : ∀ i, x (i + 1) = S.newton (x i)) :
    (∀ i, x i ∈ S.Dom) ∧ Tendsto x atTop (𝓝 θs) :=
  hS.fall_newton_from hs h0 hx (hS.fall_compact hw hs _)

end Steps

end Surpyval.NormalDirectSteps

#print axioms Surpyval.NormalDirectSteps.Fall.Smooth.fall_newton_seq
