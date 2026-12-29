import SurpyvalProofs.RegressionsCeiling

/-!
# The other baselines: far out, and the cover

Theorems 14 (`wedge_ceiling`) and 15 (`cover_within`, `cover_exists`) of `docs/proofs/regressions.rst`, and that a ceiling for the parts of the rows is one for the rows (`range_parts`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsCover

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine Surpyval.RegressionsConcave Surpyval.RegressionsBent Surpyval.RegressionsCurves Surpyval.RegressionsCeiling

variable {ι : Type*} [Fintype ι] {p : ℕ} {D : ι → PartRow p} {K : Law} {C : Curve}

/-! ## Theorem 14: far out -/

/-- `B_s` along the ray with the direction `φ`: `v = r (sin φ y + cos φ)`, `b = r sin φ`. -/
noncomputable def ray (φ r : ℝ) : Fin (p + 2) → ℝ := vecCons (r * sin φ) (vecCons (r * cos φ) 0)

lemma ray_v (φ r y : ℝ) : vOf (ray (p := p) φ r) y = r * (sin φ * y + cos φ) := by show r * sin φ * y + r * cos φ = _; ring

/-- The ceiling hangs on `a` and `b` alone. -/
lemma ceil_congr {s : ι → ℝ} {θ θ' : Fin (p + 2) → ℝ} (h0 : θ 0 = θ' 0) (h1 : θ 1 = θ' 1) : ceil K C D s θ = ceil K C D s θ' := by
  have v : ∀ y, vOf θ y = vOf θ' y := fun y => by rw [vOf, vOf, h0, h1]
  unfold ceil; simp only [h0, v]

/-- **Theorem 14** of regressions.rst (far out). On the ray `φ`, `sin φ > 0`, let `B_s` be at most `lbar` at `r0`, and let `N + Σ n v λ'(v) + Σ n s v ψ'(v) ≤ 0` for every `r ≥ r0`: `r` times the slope of `B_s` along the ray. Then the likelihood is at most `lbar` at every place of the ray from `r0` on, at every `γ`.
A wedge is the rays between two directions. Rows of running and found failed units are left out of `B_s` by the number 0 (`conj_zero`). -/
theorem wedge_ceiling (hn : ∀ i, 0 ≤ (D i).n) {lam1 : ℝ → ℝ} (hl1 : ∀ v, HasDerivAt (fun v => log (C.ψ' v)) (lam1 v) v) {s : ι → ℝ} (hf : ∀ i, Finite K (D i).part (s i)) (hs : Cancels D s) {φ r0 lbar : ℝ} (hφ : 0 < sin φ) (hr : 0 < r0)
    (harc : ceil K C D s (ray φ r0) ≤ lbar)
    (hslope : ∀ r, r0 ≤ r → exactN D + ∑ i, (D i).n * (match (D i).part with | .exact => vOf (ray (p := p) φ r) (D i).y * lam1 (vOf (ray (p := p) φ r) (D i).y) | _ => 0) + ∑ i, (D i).n * (s i * (vOf (ray (p := p) φ r) (D i).y * C.ψ' (vOf (ray (p := p) φ r) (D i).y))) ≤ 0)
    {θ : Fin (p + 2) → ℝ} {r : ℝ} (hrr : r0 ≤ r) (h0 : θ 0 = r * sin φ) (h1 : θ 1 = r * cos φ) : partLik K C D θ ≤ lbar := by
  refine (ceiling_above (C := C) hn hf hs θ).trans ?_
  rw [ceil_congr (θ' := ray φ r) h0 h1]
  have d : ∀ r, 0 < r → HasDerivAt (fun r => ceil K C D s (ray φ r)) (r⁻¹ * (exactN D + ∑ i, (D i).n * (match (D i).part with | .exact => vOf (ray (p := p) φ r) (D i).y * lam1 (vOf (ray (p := p) φ r) (D i).y) | _ => 0) + ∑ i, (D i).n * (s i * (vOf (ray (p := p) φ r) (D i).y * C.ψ' (vOf (ray (p := p) φ r) (D i).y))))) r := fun r rp => by
    have dv : ∀ y, HasDerivAt (fun r => vOf (ray (p := p) φ r) y) (sin φ * y + cos φ) r := fun y => by
      simp only [ray_v]; simpa using (hasDerivAt_id r).mul_const (sin φ * y + cos φ)
    have ev : ∀ y, sin φ * y + cos φ = r⁻¹ * vOf (ray (p := p) φ r) y := fun y => by rw [ray_v]; field_simp
    have db : HasDerivAt (fun r => log (ray (p := p) φ r 0)) r⁻¹ r := by
      have a : HasDerivAt (fun r : ℝ => r * sin φ) (sin φ) r := by simpa using (hasDerivAt_id r).mul_const (sin φ)
      refine (a.log (mul_pos rp hφ).ne').congr_deriv ?_
      field_simp
    unfold ceil
    refine (HasDerivAt.fun_sum fun i _ => HasDerivAt.const_mul (D i).n (d' := (match (D i).part with | .exact => r⁻¹ + lam1 (vOf (ray (p := p) φ r) (D i).y) * (sin φ * (D i).y + cos φ) | _ => 0) + s i * (C.ψ' (vOf (ray (p := p) φ r) (D i).y) * (sin φ * (D i).y + cos φ))) ?_).congr_deriv ?_
    · have dc : HasDerivAt (fun r => C.ψ (vOf (ray (p := p) φ r) (D i).y)) (C.ψ' (vOf (ray (p := p) φ r) (D i).y) * (sin φ * (D i).y + cos φ)) r := by
        have := (C.slope _).comp r (dv (D i).y); exact this
      have dψ := (dc.const_mul (s i)).const_add (conj K (D i).part (s i))
      cases hp : (D i).part with
      | exact => exact (db.add ((hl1 _).comp r (dv (D i).y))).add (by simpa only [hp] using dψ)
      | running => exact (hasDerivAt_const r (0 : ℝ)).add (by simpa only [hp] using dψ)
      | found => exact (hasDerivAt_const r (0 : ℝ)).add (by simpa only [hp] using dψ)
    · rw [exactN, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [ev (D i).y]
      cases (D i).part <;> simp only <;> ring
  have anti := antitoneOn_of_deriv_nonpos (convex_Ici r0) (fun r hr' => (d r (hr.trans_le hr')).continuousAt.continuousWithinAt) (fun r hr' => (d r (hr.trans_le (interior_subset hr'))).differentiableAt.differentiableWithinAt) fun r hr' => by
    have hr2 : r0 ≤ r := interior_subset hr'
    rw [(d r (hr.trans_le hr2)).deriv]
    exact mul_nonpos_of_nonneg_of_nonpos (inv_pos.2 (hr.trans_le hr2)).le (hslope r hr2)
  exact (anti (mem_Ici.2 le_rfl) (mem_Ici.2 hrr) hrr).trans harc

/-! ## With ranges: the two parts of a range are above it -/

/-- The parts of a row, as rows: the second is 0 units unless the row is a range. -/
def partsOf (D : ι → SeenRow p) : ι × Bool → PartRow p := fun j => match (D j.1).seen, j.2 with
  | .failedAt x, false => ⟨.exact, x, (D j.1).n, (D j.1).z⟩
  | .running x, false => ⟨.running, x, (D j.1).n, (D j.1).z⟩
  | .failedBy x, false => ⟨.found, x, (D j.1).n, (D j.1).z⟩
  | .failedBetween l _, false => ⟨.running, l, (D j.1).n, (D j.1).z⟩
  | .failedBetween _ r, true => ⟨.found, r, (D j.1).n, (D j.1).z⟩
  | .failedAt x, true => ⟨.running, x, 0, (D j.1).z⟩
  | .running x, true => ⟨.running, x, 0, (D j.1).z⟩
  | .failedBy x, true => ⟨.running, x, 0, (D j.1).z⟩

/-- The likelihood of any rows is at most that of their parts, and the same if there are no ranges. So a ceiling for the parts is one for the rows. -/
theorem range_parts {D : ι → SeenRow p} (hD : ∀ i, (D i).Legal) {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) : bentLik K C D θ ≤ partLik K C (partsOf D) θ ∧ ((∀ i l r, (D i).seen ≠ .failedBetween l r) → bentLik K C D θ = partLik K C (partsOf D) θ) := by
  have e : partLik K C (partsOf D) θ = ∑ i, ((partsOf D (i, false)).n * partVal K C (partsOf D (i, false)) θ + (partsOf D (i, true)).n * partVal K C (partsOf D (i, true)) θ) := by
    rw [partLik, Fintype.sum_prod_type]
    exact Finset.sum_congr rfl fun i _ => by rw [Fintype.sum_bool, add_comm]
  have key : ∀ i, (D i).n * bentVal K C (D i) θ ≤ (partsOf D (i, false)).n * partVal K C (partsOf D (i, false)) θ + (partsOf D (i, true)).n * partVal K C (partsOf D (i, true)) θ ∧
      ((∀ l r, (D i).seen ≠ .failedBetween l r) → (D i).n * bentVal K C (D i) θ = (partsOf D (i, false)).n * partVal K C (partsOf D (i, false)) θ + (partsOf D (i, true)).n * partVal K C (partsOf D (i, true)) θ) := fun i => by
    have hr := (hD i).2
    unfold partsOf bentVal
    cases hs : (D i).seen <;> simp only [hs, partVal, gOf, zero_mul, add_zero, zero_add] at hr ⊢
    · exact ⟨le_rfl, fun _ => trivial⟩
    · exact ⟨le_rfl, fun _ => trivial⟩
    · exact ⟨le_rfl, fun _ => trivial⟩
    · rename_i l r
      refine ⟨?_, fun h => absurd rfl (h l r)⟩
      rw [← mul_add]
      refine mul_le_mul_of_nonneg_left ?_ (hD i).1.le
      set F1 := K.F (C.ψ (vOf θ l) + gam θ ⬝ᵥ (D i).z)
      set F2 := K.F (C.ψ (vOf θ r) + gam θ ⬝ᵥ (D i).z)
      have lt : F1 < F2 := K.F_strictMono (by have := C.rises (vOf_mono hb hr); linarith)
      have p1 : 0 < F1 := K.F_pos _
      have q1 : F1 < 1 := K.F_lt_one _
      have q2 : F2 < 1 := K.F_lt_one _
      rw [← log_mul (by linarith) (by linarith)]
      exact log_le_log (by linarith) (by nlinarith)
  rw [e]
  exact ⟨Finset.sum_le_sum fun i _ => (key i).1, fun h => Finset.sum_congr rfl fun i _ => (key i).2 (h i)⟩

/-! ## Theorem 15: the cover -/

/-- **Theorem 15** of regressions.rst, first sentence: if sets of parameters cover `b > 0`, and on each the likelihood is at most `ℓ(θ̂) + ε`, no parameters are better than `θ̂` by more than `ε`. -/
theorem cover_within {D : ι → SeenRow p} {J : Type*} {S : J → Set (Fin (p + 2) → ℝ)} (hcov : ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → ∃ j, θ ∈ S j) {θh : Fin (p + 2) → ℝ} {ε : ℝ} (hc : ∀ j, ∀ θ ∈ S j, 0 < θ 0 → bentLik K C D θ ≤ bentLik K C D θh + ε)
    (θ : Fin (p + 2) → ℝ) (h : 0 < θ 0) : bentLik K C D θ ≤ bentLik K C D θh + ε := by
  obtain ⟨j, hj⟩ := hcov θ h; exact hc j θ hj h

/-- `θ` with `t κ` added to its coefficients. -/
def moved (θ : Fin (p + 2) → ℝ) (κ : Fin p → ℝ) (t : ℝ) : Fin (p + 2) → ℝ := vecCons (θ 0) (vecCons (θ 1) (gam θ + t • κ))

/-- **Theorem 15**, second sentence. Let there be an exact failure. At `θ̂` let `γ̂` be the best for its `a` and `b`, reached with a strictly negative second slope along every direction of `γ`. Let the likelihood be at most `ℓ(θ̂)` on the wedges `W`, and `a` and `b` be bounded outside of them. Then the likelihood has a highest point. -/
theorem cover_exists {D : ι → SeenRow p} (hD : ∀ i, (D i).Legal) (hE : ∃ i x, (D i).seen = .failedAt x) {θh : Fin (p + 2) → ℝ} (hh : 0 < θh 0) (hbest : ∀ κ, bentLik K C D (moved θh κ 1) ≤ bentLik K C D θh)
    (hbend : ∀ κ : Fin p → ℝ, κ ≠ 0 → ∃ (φ1 : ℝ → ℝ) (d : ℝ), (∀ t, HasDerivAt (fun t => bentLik K C D (moved θh κ t)) (φ1 t) t) ∧ HasDerivAt φ1 d 0 ∧ d < 0) {W : Set (Fin (p + 2) → ℝ)} (hW : ∀ θ ∈ W, 0 < θ 0 → bentLik K C D θ ≤ bentLik K C D θh) {R : ℝ}
    (hR : ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → θ ∉ W → |θ 0| ≤ R ∧ |θ 1| ≤ R) : ∃ θ, IsSummit (bentLik K C D) {θ | 0 < θ 0} θ := by
  -- no direction of `γ` along which no row falls
  have nosep : ∀ κ : Fin p → ℝ, κ ≠ 0 → ¬ ∀ i, match (D i).seen with | .failedAt _ => κ ⬝ᵥ (D i).z = 0 | .running _ => κ ⬝ᵥ (D i).z ≤ 0 | .failedBy _ => 0 ≤ κ ⬝ᵥ (D i).z | .failedBetween _ _ => κ ⬝ᵥ (D i).z = 0 := fun κ hκ hsep => by
    obtain ⟨φ1, d, h1, h2, h3⟩ := hbend κ hκ
    have up : ∀ t : ℝ, 0 ≤ t → bentLik K C D θh ≤ bentLik K C D (moved θh κ t) := fun t ht => by
      refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hD i).1.le
      have v : ∀ y, vOf (moved θh κ t) y = vOf θh y := fun _ => rfl
      have g : ∀ z, gam (moved θh κ t) ⬝ᵥ z = gam θh ⬝ᵥ z + t * (κ ⬝ᵥ z) := fun z => by
        rw [show gam (moved θh κ t) = gam θh + t • κ from rfl, add_dotProduct, smul_dotProduct, smul_eq_mul]
      have b0 : moved θh κ t 0 = θh 0 := rfl
      have a := hsep i
      have F := K.F_strictMono.monotone
      unfold bentVal
      cases hk : (D i).seen <;> simp only [hk, v, g, b0] at a ⊢
      · rw [a, mul_zero, add_zero]
      · rename_i x
        have := mul_nonpos_of_nonneg_of_nonpos ht a
        exact log_le_log (one_sub K _) (by linarith [F (show C.ψ (vOf θh x) + (gam θh ⬝ᵥ (D i).z + t * (κ ⬝ᵥ (D i).z)) ≤ C.ψ (vOf θh x) + gam θh ⬝ᵥ (D i).z by linarith)])
      · have := mul_nonneg ht a
        exact log_le_log (K.F_pos _) (F (by linarith))
      · rw [a, mul_zero, add_zero]
    have flat : ∀ t : ℝ, 0 ≤ t → bentLik K C D (moved θh κ t) = bentLik K C D θh := fun t ht => by
      refine le_antisymm ?_ (up t ht)
      have := hbest (t • κ)
      have e : moved θh (t • κ) 1 = moved θh κ t := by unfold moved; rw [one_smul]
      rwa [e] at this
    -- so the slope is 0 for `t > 0`, and the second slope at 0 is 0
    have s0 : ∀ t : ℝ, 0 < t → φ1 t = 0 := fun t ht => by
      have : (fun t => bentLik K C D (moved θh κ t)) =ᶠ[𝓝 t] fun _ => bentLik K C D θh := by filter_upwards [lt_mem_nhds ht] with u hu using flat u hu.le
      exact (h1 t).unique ((hasDerivAt_const t _).congr_of_eventuallyEq this)
    have s00 : φ1 0 = 0 := by
      have c := h2.continuousAt.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
      have e : Tendsto φ1 (𝓝[>] 0) (𝓝 0) := tendsto_const_nhds.congr' (by filter_upwards [self_mem_nhdsWithin] with t ht using (s0 t ht).symm)
      exact tendsto_nhds_unique c e
    have t := h2.tendsto_slope_zero_right
    have e : Tendsto (fun t : ℝ => t⁻¹ • (φ1 (0 + t) - φ1 0)) (𝓝[>] 0) (𝓝 0) := tendsto_const_nhds.congr' (by
      filter_upwards [self_mem_nhdsWithin] with t ht
      rw [zero_add, s0 t ht, s00]; simp)
    exact h3.ne (tendsto_nhds_unique t e)
  -- the rows are out by a multiple of `γ`, at `b = 0`, `a = 0`
  obtain ⟨c, c0, hc⟩ := off_least hD (C := {θ : Fin (p + 2) → ℝ | θ 0 = 0 ∧ θ 1 = 0}) ((isClosed_eq (continuous_apply 0) continuous_const).inter (isClosed_eq (continuous_apply 1) continuous_const))
    (fun θ hθ t _ => ⟨by show t * θ 0 = 0; rw [hθ.1, mul_zero], by show t * θ 1 = 0; rw [hθ.2, mul_zero]⟩) fun θ hθ hne ha => by
      refine nosep (gam θ) (fun h => hne (funext fun j => Fin.cases hθ.1 (fun j => Fin.cases hθ.2 (fun j => congrFun h j) j) j)) fun i => ?_
      have o : ∀ y, odds θ y (D i).z = gam θ ⬝ᵥ (D i).z := fun y => by rw [odds, hθ.1, hθ.2]; show 0 * y + 0 + gam θ ⬝ᵥ (D i).z = _; ring
      have a := ha i
      unfold SeenRow.AgreesWith at a
      cases hk : (D i).seen <;> simp only [hk, o] at a ⊢
      · exact a
      · exact a
      · exact a
      · exact le_antisymm a.1 a.2
  -- far out in `γ`
  obtain ⟨A, B, B0, h1, h2, h3⟩ := K.F_far
  set R' := max R (max |θh 0| |θh 1|) with hR'
  obtain ⟨Y, hY⟩ : ∃ Y, ∀ i y, (D i).seen = .failedAt y ∨ (D i).seen = .running y ∨ (D i).seen = .failedBy y ∨ (∃ r, (D i).seen = .failedBetween y r) ∨ (∃ l, (D i).seen = .failedBetween l y) → |y| ≤ Y := by
    set fa : ι → ℝ := fun i => match (D i).seen with | .failedAt x => |x| | .running x => |x| | .failedBy x => |x| | .failedBetween l r => |l| + |r| with hfa
    have f0 : ∀ i, 0 ≤ fa i := fun i => by simp only [hfa]; cases (D i).seen <;> simp only <;> positivity
    refine ⟨∑ i, fa i, fun i y h => ?_⟩
    have h1 := Finset.single_le_sum (fun i _ => f0 i) (Finset.mem_univ i)
    refine le_trans ?_ h1
    simp only [hfa]
    rcases h with h | h | h | ⟨r, h⟩ | ⟨l, h⟩ <;> simp only [h, le_refl]
    · linarith [abs_nonneg r]
    · linarith [abs_nonneg l]
  set Vm := R' * |Y| + R' with hVm
  have R0 : 0 ≤ R' := (abs_nonneg _).trans ((le_max_left |θh 0| |θh 1|).trans (le_max_right _ _))
  have vb : ∀ θ : Fin (p + 2) → ℝ, |θ 0| ≤ R' → |θ 1| ≤ R' → ∀ y, |y| ≤ Y → |vOf θ y| ≤ Vm := fun θ a b y hy => by
    unfold vOf
    refine (abs_add_le _ _).trans (add_le_add ?_ b)
    rw [abs_mul]; exact mul_le_mul a (hy.trans (le_abs_self Y)) (abs_nonneg _) R0
  obtain ⟨P, hP⟩ : ∃ P, ∀ v, |v| ≤ Vm → |C.ψ v| ≤ P ∧ log (C.ψ' v) ≤ P := by
    obtain ⟨P1, hP1⟩ := (isCompact_Icc.image_of_continuousOn (s := Icc (-Vm) Vm) (f := fun v => |C.ψ v|) C.continuous.abs.continuousOn).bddAbove
    obtain ⟨P2, hP2⟩ := (isCompact_Icc.image_of_continuousOn (s := Icc (-Vm) Vm) (f := fun v => log (C.ψ' v)) fun v _ => (C.cont.continuousAt.log (C.pos v).ne').continuousWithinAt).bddAbove
    exact ⟨max P1 P2, fun v hv => ⟨(hP1 ⟨v, abs_le.1 hv, rfl⟩).trans (le_max_left _ _), (hP2 ⟨v, abs_le.1 hv, rfl⟩).trans (le_max_right _ _)⟩⟩
  set W0 := ∑ i, (D i).n with hW0
  have W00 : 0 ≤ W0 := Finset.sum_nonneg fun i _ => (hD i).1.le
  -- one ceiling where `a` and `b` are bounded
  have ceilg : ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → |θ 0| ≤ R' → |θ 1| ≤ R' → bentLik K C D θ ≤ exactWeight D * (log (θ 0) + P) + W0 * (2 * |A| + 2 * B * P) - B * c * ‖gam θ‖ := fun θ hb ha0 ha1 => by
    set θg : Fin (p + 2) → ℝ := vecCons 0 (vecCons 0 (gam θ)) with hθg
    have og : ∀ y z, odds θg y z = gam θ ⬝ᵥ z := fun y z => by show 0 * y + 0 + gam θ ⬝ᵥ z = _; ring
    have ng : ‖gam θ‖ ≤ ‖θg‖ := (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => norm_le_pi_norm θg j.succ.succ
    have hoff := hc θg ⟨rfl, rfl⟩
    have P0 : 0 ≤ P := (abs_nonneg _).trans (hP 0 (by rw [abs_zero, hVm]; positivity)).1
    have key : ∀ i, bentVal K C (D i) θ ≤ (match (D i).seen with | .failedAt _ => log (θ 0) + P | _ => 0) + (2 * |A| + 2 * B * P) - B * off (D i) θg := fun i => by
      have hr := (hD i).2
      have aA := le_abs_self A; have aA0 := abs_nonneg A
      have BP : 0 ≤ B * P := by positivity
      have bd : ∀ y, |y| ≤ Y → |C.ψ (vOf θ y)| ≤ P ∧ log (C.ψ' (vOf θ y)) ≤ P := fun y hy => hP _ (vb θ ha0 ha1 y hy)
      have m1 : ∀ y, |y| ≤ Y → max (gam θ ⬝ᵥ (D i).z) 0 - P ≤ max (C.ψ (vOf θ y) + gam θ ⬝ᵥ (D i).z) 0 := fun y hy => by
        have := (abs_le.1 (bd y hy).1).1
        rcases le_total 0 (gam θ ⬝ᵥ (D i).z) with h | h
        · rw [max_eq_left h]; exact le_trans (by linarith) (le_max_left _ _)
        · rw [max_eq_right h]; exact le_trans (by linarith) (le_max_right _ _)
      have m2 : ∀ y, |y| ≤ Y → max (-(gam θ ⬝ᵥ (D i).z)) 0 - P ≤ max (-(C.ψ (vOf θ y) + gam θ ⬝ᵥ (D i).z)) 0 := fun y hy => by
        have := (abs_le.1 (bd y hy).1).2
        rcases le_total 0 (-(gam θ ⬝ᵥ (D i).z)) with h | h
        · rw [max_eq_left h]; exact le_trans (by linarith) (le_max_left _ _)
        · rw [max_eq_right h]; exact le_trans (by linarith) (le_max_right _ _)
      unfold bentVal off
      cases hk : (D i).seen <;> simp only [hk, og] at hr ⊢
      · rename_i y
        have hy := hY i y (.inl hk)
        have a := h1 (C.ψ (vOf θ y) + gam θ ⬝ᵥ (D i).z)
        have b := (bd y hy).2
        have e : |gam θ ⬝ᵥ (D i).z| - P ≤ |C.ψ (vOf θ y) + gam θ ⬝ᵥ (D i).z| := by
          have := abs_sub_abs_le_abs_sub (gam θ ⬝ᵥ (D i).z) (-C.ψ (vOf θ y))
          rw [abs_neg, sub_neg_eq_add, add_comm (gam θ ⬝ᵥ (D i).z)] at this; linarith [(bd y hy).1]
        have := mul_le_mul_of_nonneg_left e B0.le
        linarith
      · rename_i y
        have a := h3 (C.ψ (vOf θ y) + gam θ ⬝ᵥ (D i).z)
        have := mul_le_mul_of_nonneg_left (m1 y (hY i y (.inr (.inl hk)))) B0.le
        linarith
      · rename_i y
        have a := h2 (C.ψ (vOf θ y) + gam θ ⬝ᵥ (D i).z)
        have := mul_le_mul_of_nonneg_left (m2 y (hY i y (.inr (.inr (.inl hk))))) B0.le
        linarith
      · rename_i l r
        have a1 := h3 (C.ψ (vOf θ l) + gam θ ⬝ᵥ (D i).z)
        have a2 := h2 (C.ψ (vOf θ r) + gam θ ⬝ᵥ (D i).z)
        have b1 := mul_le_mul_of_nonneg_left (m1 l (hY i l (.inr (.inr (.inr (.inl ⟨r, hk⟩)))))) B0.le
        have b2 := mul_le_mul_of_nonneg_left (m2 r (hY i r (.inr (.inr (.inr (.inr ⟨l, hk⟩)))))) B0.le
        set F1 := K.F (C.ψ (vOf θ l) + gam θ ⬝ᵥ (D i).z)
        set F2 := K.F (C.ψ (vOf θ r) + gam θ ⬝ᵥ (D i).z)
        have lt : F1 < F2 := K.F_strictMono (by have := C.rises (vOf_mono hb hr); linarith)
        have p1 : 0 < F1 := K.F_pos _
        have q1 : F1 < 1 := K.F_lt_one _
        have q2 : F2 < 1 := K.F_lt_one _
        have two : log (F2 - F1) ≤ log (1 - F1) + log F2 := by
          rw [← log_mul (by linarith) (by linarith)]
          exact log_le_log (by linarith) (by nlinarith)
        linarith
    refine (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (key i) (hD i).1.le).trans ?_
    have e : ∑ i, (D i).n * ((match (D i).seen with | .failedAt _ => log (θ 0) + P | _ => 0) + (2 * |A| + 2 * B * P) - B * off (D i) θg) = exactWeight D * (log (θ 0) + P) + W0 * (2 * |A| + 2 * B * P) - B * ∑ i, (D i).n * off (D i) θg := by
      rw [exactWeight, hW0, Finset.sum_mul, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      cases (D i).seen <;> simp only <;> ring
    rw [e]
    have := mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_left ng c0.le).trans hoff) B0.le
    linarith
  -- so what is as good as `θ̂` outside of the wedges is in one closed and bounded set
  have Np := exactWeight_pos hD hE
  set K0 := bentLik K C D θh with hK0
  set Q := W0 * (2 * |A| + 2 * B * P) with hQ
  set δ := exp ((K0 - Q) / exactWeight D - P) with hδ
  set G := (exactWeight D * (log (max R' 1) + P) + Q - K0) / (B * c) with hG
  set S : Set (Fin (p + 2) → ℝ) := Metric.closedBall 0 (max R' |G|) ∩ {θ | δ ≤ θ 0} with hS
  have inS : ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → |θ 0| ≤ R' → |θ 1| ≤ R' → K0 ≤ bentLik K C D θ → θ ∈ S := fun θ hb ha0 ha1 hK => by
    have u := hK.trans (ceilg θ hb ha0 ha1)
    have g0 : 0 ≤ B * c * ‖gam θ‖ := by positivity
    have lR : log (θ 0) ≤ log (max R' 1) := log_le_log hb (((le_abs_self _).trans ha0).trans (le_max_left _ _))
    have lR' := mul_le_mul_of_nonneg_left lR Np.le
    have gB : ‖gam θ‖ ≤ G := by rw [hG, le_div_iff₀ (by positivity)]; linarith
    refine ⟨?_, ?_⟩
    · rw [mem_closedBall_zero_iff, pi_norm_le_iff_of_nonneg (R0.trans (le_max_left _ _))]
      intro j
      refine Fin.cases (ha0.trans (le_max_left _ _)) (fun j => Fin.cases (ha1.trans (le_max_left _ _)) (fun j => ?_) j) j
      exact (norm_le_pi_norm (gam θ) j).trans ((gB.trans (le_abs_self G)).trans (le_max_right _ _))
    · show δ ≤ θ 0
      rw [hδ, ← le_log_iff_exp_le hb, sub_le_iff_le_add, div_le_iff₀ Np]; linarith
  have compS : IsCompact S := (isCompact_closedBall _ _).inter_right (isClosed_le continuous_const (continuous_apply 0))
  have posS : ∀ θ ∈ S, 0 < θ 0 := fun θ h => (exp_pos _).trans_le h.2
  have hin : θh ∈ S := inS θh hh ((le_max_left _ _).trans (le_max_right _ _)) ((le_max_right _ _).trans (le_max_right _ _)) le_rfl
  obtain ⟨θm, hm, hmax⟩ := compS.exists_isMaxOn ⟨θh, hin⟩ fun θ h => (bent_continuousAt K C hD (posS θ h)).continuousWithinAt
  refine ⟨θm, posS θm hm, fun θ hb => ?_⟩
  have top : K0 ≤ bentLik K C D θm := hmax hin
  rcases le_total (bentLik K C D θ) K0 with h | h
  · exact h.trans top
  · by_cases hw : θ ∈ W
    · exact (hW θ hw hb).trans top
    · obtain ⟨a, b⟩ := hR θ hb hw
      exact hmax (inS θ hb (a.trans (le_max_left _ _)) (b.trans (le_max_left _ _)) h)

end Surpyval.RegressionsCover

#print axioms Surpyval.RegressionsCover.wedge_ceiling
#print axioms Surpyval.RegressionsCover.range_parts
#print axioms Surpyval.RegressionsCover.cover_within
#print axioms Surpyval.RegressionsCover.cover_exists
