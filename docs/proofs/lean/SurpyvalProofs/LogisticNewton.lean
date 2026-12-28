import SurpyvalProofs.LogisticVerified

/-!
# The solved Logistic: Newton's steps, halved

Theorem 3 of `docs/proofs/logistic_solved.rst`: from any start the steps go to the lowest point. First for the sum `Looks.G` of `LogisticConvex.lean`, then for the rows (`logistic_newton`, `loglogistic_newton`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.LS

variable {m J K : Type*} [Fintype m] [DecidableEq m] [Fintype J] [Fintype K] {S : Looks m J K} {θ θ' h : m → ℝ}

/-! ## The steps -/

/-- The direction `-H⁻¹ g`. -/
noncomputable def Looks.dir (S : Looks m J K) (θ : m → ℝ) : m → ℝ := -((S.hess θ)⁻¹ *ᵥ S.grad θ)

/-- `λ²`. -/
noncomputable def Looks.dec2 (S : Looks m J K) (θ : m → ℝ) : ℝ := S.grad θ ⬝ᵥ ((S.hess θ)⁻¹ *ᵥ S.grad θ)

open Classical in
/-- The first length to try: 1; or, if a unit failed at a known age or between two and the whole step brings `b` to 0 or below, 0.9 of what would bring it to 0. -/
noncomputable def Looks.firstLen (S : Looks m J K) (θ : m → ℝ) : ℝ :=
  if S.HasEnd ∧ S.v ⬝ᵥ (θ + S.dir θ) ≤ 0 then 0.9 * (S.v ⬝ᵥ θ / -(S.v ⬝ᵥ S.dir θ)) else 1

/-- `G` falls by at least `s λ² / 10`. -/
def Looks.Enough (S : Looks m J K) (θ : m → ℝ) (s : ℝ) : Prop := S.G (θ + s • S.dir θ) ≤ S.G θ - s * S.dec2 θ / 10

open Classical in
/-- How often the length is halved: until `G` falls enough. (That this ends is `Looks.halving_ends`.) -/
noncomputable def Looks.halvings (S : Looks m J K) (θ : m → ℝ) : ℕ := if h : ∃ i : ℕ, S.Enough θ (S.firstLen θ / 2 ^ i) then Nat.find h else 0

/-- One step. -/
noncomputable def Looks.newton (S : Looks m J K) (θ : m → ℝ) : m → ℝ := θ + (S.firstLen θ / 2 ^ S.halvings θ) • S.dir θ

/-! ## They depend on the place without a jump -/

lemma continuous_lookSlope : Continuous lookSlope := continuous_iff_continuousAt.2 fun z => (hasDeriv_lookSlope z).continuousAt

lemma continuous_lookBend : Continuous lookBend := by
  have a : Continuous fun z : ℝ => 1 / (1 + exp z) := Continuous.div continuous_const (continuous_const.add continuous_exp) fun z => (add_pos one_pos (exp_pos z)).ne'
  have b : Continuous fun z : ℝ => 1 / (1 + exp (-z)) := a.comp continuous_neg
  exact a.mul b

lemma End.continuousAt_bend {e : End} (he : e.Legal) {b : ℝ} (hb : e ≠ .free → 0 < b) : ContinuousAt e.bend b := by
  cases e with
  | free => exact continuousAt_const
  | spread => exact (continuousAt_inv₀ (hb (by simp)).ne').pow 2
  | gap τ =>
    have h0 : 0 < τ := he
    have h1 := hb (by simp)
    have : 0 < sinh (τ * b / 2) := sinh_pos_iff.2 (by positivity)
    have a : Continuous fun b : ℝ => 2 * sinh (τ * b / 2) := continuous_const.mul (continuous_sinh.comp ((continuous_const.mul continuous_id).div_const 2))
    exact (ContinuousAt.div continuousAt_const a.continuousAt (mul_pos two_pos this).ne').pow 2

omit [DecidableEq m] in
lemma Looks.continuousAt_grad (hS : S.Legal) (hθ : θ ∈ S.Dom) : ContinuousAt S.grad θ := by
  refine (tendsto_finsetSum _ fun j _ => ?_).add (tendsto_finsetSum _ fun k _ => ?_)
  · exact ((continuous_const.mul (continuous_lookSlope.comp (continuous_dot (S.r j)))).smul (continuous_const (y := S.r j))).continuousAt
  · refine ContinuousAt.smul (f := fun x => S.w k * (S.e k).slope (S.v ⬝ᵥ x)) (g := fun _ => S.v) (continuousAt_const.mul ?_) continuousAt_const
    exact ContinuousAt.comp (f := fun θ : m → ℝ => S.v ⬝ᵥ θ) (End.hasDeriv_slope (hS.legal k) fun hk => hθ ⟨k, hk⟩).continuousAt (continuous_dot _).continuousAt

omit [DecidableEq m] in
lemma Looks.continuousAt_hess (hS : S.Legal) (hθ : θ ∈ S.Dom) : ContinuousAt S.hess θ := by
  refine (tendsto_finsetSum _ fun j _ => ?_).add (tendsto_finsetSum _ fun k _ => ?_)
  · exact ((continuous_const.mul (continuous_lookBend.comp (continuous_dot (S.r j)))).smul (continuous_const (y := vecMulVec (S.r j) (S.r j)))).continuousAt
  · refine ContinuousAt.smul (f := fun x => S.w k * (S.e k).bend (S.v ⬝ᵥ x)) (g := fun _ => vecMulVec S.v S.v) (continuousAt_const.mul ?_) continuousAt_const
    exact ContinuousAt.comp (f := fun θ : m → ℝ => S.v ⬝ᵥ θ) (End.continuousAt_bend (hS.legal k) fun hk => hθ ⟨k, hk⟩) (continuous_dot _).continuousAt

omit [DecidableEq m] in
lemma Looks.hess_posDef (hS : S.Legal) (hd : S.Determined) (hθ : θ ∈ S.Dom) : (S.hess θ).PosDef := by
  refine Matrix.PosDef.of_dotProduct_mulVec_pos ?_ fun x hx => ?_
  · have one : ∀ (c : ℝ) (r : m → ℝ), (c • vecMulVec r r)ᴴ = c • vecMulVec r r := fun c r => by
      ext i j; simp [vecMulVec_apply, mul_comm]
    rw [IsHermitian, Looks.hess, conjTranspose_add, conjTranspose_sum, conjTranspose_sum]
    simp only [one]
  · rw [star_trivial, S.hess_quad]; exact S.bend_pos hS hd hθ hx

lemma Looks.continuousAt_dir (hS : S.Legal) (hd : S.Determined) (hθ : θ ∈ S.Dom) : ContinuousAt S.dir θ := by
  have hdet : (S.hess θ).det ≠ 0 := (S.hess_posDef hS hd hθ).det_pos.ne'
  have cH := S.continuousAt_hess hS hθ
  have inv : ContinuousAt (fun θ => (S.hess θ)⁻¹) θ := by
    have e : (fun θ => (S.hess θ)⁻¹) = fun θ => ((S.hess θ).det)⁻¹ • (S.hess θ).adjugate := by
      funext θ; rw [Matrix.inv_def, Ring.inverse_eq_inv']
    rw [e]
    have c1 : ContinuousAt (fun θ => (S.hess θ).det) θ := ContinuousAt.comp (f := S.hess) (g := Matrix.det) (continuous_id.matrix_det.continuousAt) cH
    have c2 : ContinuousAt (fun θ => (S.hess θ).adjugate) θ := ContinuousAt.comp (f := S.hess) (g := Matrix.adjugate) (continuous_id.matrix_adjugate.continuousAt) cH
    exact (c1.inv₀ hdet).smul c2
  have mv : Continuous fun q : Matrix m m ℝ × (m → ℝ) => q.1 *ᵥ q.2 := continuous_fst.matrix_mulVec continuous_snd
  exact (ContinuousAt.comp (f := fun θ => ((S.hess θ)⁻¹, S.grad θ)) mv.continuousAt (inv.prodMk (S.continuousAt_grad hS hθ))).neg

lemma Looks.dec2_eq (θ : m → ℝ) : S.slope θ (S.dir θ) = -S.dec2 θ := by rw [← S.grad_dot, Looks.dir, dotProduct_neg, Looks.dec2]

lemma Looks.dec2_nonneg (hS : S.Legal) (hd : S.Determined) (hθ : θ ∈ S.Dom) : 0 ≤ S.dec2 θ := by
  have := (S.hess_posDef hS hd hθ).inv.posSemidef.dotProduct_mulVec_nonneg (S.grad θ)
  simpa [Looks.dec2] using this

/-- Where `λ = 0` the slope is 0. -/
lemma Looks.flat_of_dec2 (hS : S.Legal) (hd : S.Determined) (hθ : θ ∈ S.Dom) (h0 : S.dec2 θ = 0) : S.grad θ = 0 := by
  by_contra hne
  have : 0 < S.dec2 θ := by simpa [Looks.dec2] using (S.hess_posDef hS hd hθ).inv.dotProduct_mulVec_pos hne
  exact this.ne' h0

omit [DecidableEq m] [Fintype J] [Fintype K] in
lemma Looks.isOpen_dom : IsOpen S.Dom := by
  by_cases hE : S.HasEnd
  · have : S.Dom = {θ | 0 < S.v ⬝ᵥ θ} := by ext θ; exact ⟨fun h => h hE, fun h _ => h⟩
    rw [this]; exact isOpen_lt continuous_const (continuous_dot _)
  · have : S.Dom = univ := eq_univ_of_forall fun _ h => absurd h hE
    rw [this]; exact isOpen_univ

/-- Around a place that is not the lowest every short step brings `G` down enough. -/
lemma Looks.short_steps (hS : S.Legal) (hd : S.Determined) (hθ : θ ∈ S.Dom) (h0 : 0 < S.dec2 θ) :
    ∃ r > 0, ∀ᶠ x in 𝓝 θ, x ∈ S.Dom ∧ ∀ s, 0 < s → s ≤ r → S.Enough x s := by
  have cd := S.continuousAt_dir hS hd hθ
  have cg := S.continuousAt_grad hS hθ
  -- the slope at a place on the way
  let q : (m → ℝ) × ℝ → (m → ℝ) := fun z => z.1 + z.2 • S.dir z.1
  have cd' : ContinuousAt (fun z : (m → ℝ) × ℝ => S.dir z.1) (θ, 0) := ContinuousAt.comp (f := Prod.fst) (x := ((θ, 0) : (m → ℝ) × ℝ)) cd continuousAt_fst
  have cq : ContinuousAt q (θ, 0) := continuousAt_fst.add (continuousAt_snd.smul cd')
  have q0 : q (θ, 0) = θ := by simp [q]
  have cgq : ContinuousAt (fun z => S.grad (q z)) (θ, 0) := ContinuousAt.comp (g := S.grad) (f := q) (x := ((θ, 0) : (m → ℝ) × ℝ)) (by rw [q0]; exact cg) cq
  have dot : Continuous fun w : (m → ℝ) × (m → ℝ) => w.1 ⬝ᵥ w.2 := by unfold dotProduct; fun_prop
  have cs : ContinuousAt (fun z : (m → ℝ) × ℝ => S.grad (q z) ⬝ᵥ S.dir z.1) (θ, 0) := ContinuousAt.comp (f := fun z : (m → ℝ) × ℝ => (S.grad (q z), S.dir z.1)) dot.continuousAt (cgq.prodMk cd')
  have c2 : ContinuousAt (fun z : (m → ℝ) × ℝ => S.dec2 z.1) (θ, 0) := by
    have e : (fun z : (m → ℝ) × ℝ => S.dec2 z.1) = fun z => -(S.grad z.1 ⬝ᵥ S.dir z.1) := by
      funext z; rw [S.grad_dot, S.dec2_eq, neg_neg]
    rw [e]
    have cg' : ContinuousAt (fun z : (m → ℝ) × ℝ => S.grad z.1) (θ, 0) := ContinuousAt.comp (f := Prod.fst) (x := ((θ, 0) : (m → ℝ) × ℝ)) cg continuousAt_fst
    exact (ContinuousAt.comp (f := fun z : (m → ℝ) × ℝ => (S.grad z.1, S.dir z.1)) dot.continuousAt (cg'.prodMk cd')).neg
  have down : ∀ᶠ z : (m → ℝ) × ℝ in 𝓝 (θ, 0), S.grad (q z) ⬝ᵥ S.dir z.1 < -(S.dec2 z.1 / 10) := by
    refine cs.eventually_lt (c2.div_const 10).neg ?_
    rw [q0, S.grad_dot, S.dec2_eq]; dsimp only; linarith
  have dom : ∀ᶠ z in 𝓝 ((θ, 0) : (m → ℝ) × ℝ), q z ∈ S.Dom := cq.eventually (by rw [q0]; exact S.isOpen_dom.mem_nhds hθ)
  rw [nhds_prod_eq] at down dom
  obtain ⟨pa, ha, pb, hb, hab⟩ := eventually_prod_iff.1 (down.and dom)
  obtain ⟨r, hr, hball⟩ := Metric.eventually_nhds_iff.1 hb
  refine ⟨r / 2, half_pos hr, (ha.and (S.isOpen_dom.mem_nhds hθ)).mono fun x hx => ⟨hx.2, fun s hs hsr => ?_⟩⟩
  have ok : ∀ t ∈ Icc 0 s, S.grad (x + t • S.dir x) ⬝ᵥ S.dir x < -(S.dec2 x / 10) ∧ x + t • S.dir x ∈ S.Dom := fun t ht =>
    hab hx.1 (hball (by rw [Real.dist_eq, sub_zero, abs_of_nonneg ht.1]; linarith [ht.2]))
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => S.G (x + t • S.dir x)) (fun t => S.slope (x + t • S.dir x) (S.dir x)) hs
    (fun t ht => (S.hasDeriv_G hS (ok t ht).2).continuousAt.continuousWithinAt) fun t ht => S.hasDeriv_G hS (ok t ⟨ht.1.le, ht.2.le⟩).2
  have k := (ok c ⟨hc.1.le, hc.2.le⟩).1
  rw [S.grad_dot, e, div_lt_iff₀ (by linarith)] at k
  simp only [zero_smul, add_zero, sub_zero] at k
  unfold Looks.Enough; nlinarith

omit [DecidableEq m] [Fintype J] [Fintype K] in
lemma Looks.dom_iff_line {t : ℝ} : θ + t • h ∈ S.Dom ↔ (S.HasEnd → 0 < S.v ⬝ᵥ θ + t * (S.v ⬝ᵥ h)) := by
  show (S.HasEnd → 0 < S.v ⬝ᵥ (θ + t • h)) ↔ _
  rw [dot_line]

lemma Looks.firstLen_spec (hθ : θ ∈ S.Dom) : 0 < S.firstLen θ ∧ ∀ s, 0 ≤ s → s ≤ S.firstLen θ → θ + s • S.dir θ ∈ S.Dom := by
  by_cases hc : S.HasEnd ∧ S.v ⬝ᵥ (θ + S.dir θ) ≤ 0
  · have e : S.firstLen θ = 0.9 * (S.v ⬝ᵥ θ / -(S.v ⬝ᵥ S.dir θ)) := ite_eq_left hc
    have hb := hθ hc.1
    have hneg : 0 < -(S.v ⬝ᵥ S.dir θ) := by have := hc.2; rw [dotProduct_add] at this; linarith
    refine ⟨by rw [e]; positivity, fun s h0 hs => S.dom_iff_line.2 fun _ => ?_⟩
    rw [e, ← mul_div_assoc, le_div_iff₀ hneg] at hs
    linarith
  · have e : S.firstLen θ = 1 := ite_eq_right hc
    refine ⟨by rw [e]; exact one_pos, fun s h0 hs => S.dom_iff_line.2 fun hE => ?_⟩
    rw [e] at hs
    have hb := hθ hE
    have : 0 < S.v ⬝ᵥ (θ + S.dir θ) := not_le.1 fun h' => hc ⟨hE, h'⟩
    rw [dotProduct_add] at this
    rcases le_total 0 (S.v ⬝ᵥ S.dir θ) with c | c
    · have := mul_nonneg h0 c; linarith
    · nlinarith

/-- **Theorem 3**, first part: the halving ends. -/
theorem Looks.halving_ends (hS : S.Legal) (hd : S.Determined) (hθ : θ ∈ S.Dom) : ∃ i : ℕ, S.Enough θ (S.firstLen θ / 2 ^ i) := by
  rcases (S.dec2_nonneg hS hd hθ).eq_or_lt with h0 | h0
  · refine ⟨0, ?_⟩
    have : S.dir θ = 0 := by rw [Looks.dir, S.flat_of_dec2 hS hd hθ h0.symm]; simp
    unfold Looks.Enough; rw [this, ← h0]; simp
  · obtain ⟨r, hr, hev⟩ := S.short_steps hS hd hθ h0
    have hx := hev.self_of_nhds
    have f0 := (S.firstLen_spec hθ).1
    obtain ⟨i, hi⟩ := pow_unbounded_of_one_lt (S.firstLen θ / r) (one_lt_two)
    refine ⟨i, hx.2 _ (by positivity) ?_⟩
    rw [div_le_iff₀ (by positivity)]
    rw [div_lt_iff₀ hr] at hi; linarith

lemma Looks.newton_spec (hS : S.Legal) (hd : S.Determined) (hθ : θ ∈ S.Dom) :
    S.newton θ ∈ S.Dom ∧ 0 < S.firstLen θ / 2 ^ S.halvings θ ∧ S.G (S.newton θ) ≤ S.G θ - S.firstLen θ / 2 ^ S.halvings θ * S.dec2 θ / 10 := by
  classical
  have hex := S.halving_ends hS hd hθ
  have f0 := S.firstLen_spec hθ
  have p : 0 < S.firstLen θ / 2 ^ S.halvings θ := div_pos f0.1 (by positivity)
  refine ⟨f0.2 _ p.le (div_le_self f0.1.le (one_le_pow₀ one_le_two)), p, ?_⟩
  have := Nat.find_spec hex
  have e : S.halvings θ = Nat.find hex := by rw [Looks.halvings, dite_eq_left hex]
  rw [← e] at this; exact this

/-- Around a place that is not the lowest every step brings `G` down by some fixed amount. -/
lemma Looks.newton_falls (hS : S.Legal) (hd : S.Determined) (hθ : θ ∈ S.Dom) (h0 : 0 < S.dec2 θ) : ∃ d > 0, ∀ᶠ x in 𝓝 θ, S.G (S.newton x) ≤ S.G x - d := by
  classical
  obtain ⟨r, hr, hev⟩ := S.short_steps hS hd hθ h0
  have cd := S.continuousAt_dir hS hd hθ
  have cv : ContinuousAt (fun x => S.v ⬝ᵥ x) θ := (continuous_dot _).continuousAt
  have cvd : ContinuousAt (fun x => |S.v ⬝ᵥ S.dir x|) θ := (ContinuousAt.comp (f := S.dir) (continuous_dot S.v).continuousAt cd).abs
  have c2 : ContinuousAt S.dec2 θ := by
    have e : S.dec2 = fun z => -(S.grad z ⬝ᵥ S.dir z) := by funext z; rw [S.grad_dot, S.dec2_eq, neg_neg]
    rw [e]
    have dot : Continuous fun w : (m → ℝ) × (m → ℝ) => w.1 ⬝ᵥ w.2 := by unfold dotProduct; fun_prop
    exact (ContinuousAt.comp (f := fun z => (S.grad z, S.dir z)) dot.continuousAt ((S.continuousAt_grad hS hθ).prodMk cd)).neg
  let A := |S.v ⬝ᵥ S.dir θ| + 1
  have hA : 0 < A := by positivity
  -- the first length is not short
  obtain ⟨f, hf, hfirst⟩ : ∃ f > 0, ∀ᶠ x in 𝓝 θ, f ≤ S.firstLen x := by
    by_cases hE : S.HasEnd
    · have hb := hθ hE
      refine ⟨min 1 (0.9 * (S.v ⬝ᵥ θ / 2 / A)), lt_min one_pos (by positivity), ?_⟩
      filter_upwards [cv.eventually (lt_mem_nhds (half_lt_self hb)), cvd.eventually (gt_mem_nhds (lt_add_one _))] with x h1 h2
      by_cases hc : S.HasEnd ∧ S.v ⬝ᵥ (x + S.dir x) ≤ 0
      · have e : S.firstLen x = 0.9 * (S.v ⬝ᵥ x / -(S.v ⬝ᵥ S.dir x)) := ite_eq_left hc
        have hneg : 0 < -(S.v ⬝ᵥ S.dir x) := by have := hc.2; rw [dotProduct_add] at this; linarith [half_pos hb]
        rw [e]
        refine (min_le_right _ _).trans (mul_le_mul_of_nonneg_left ?_ (by norm_num))
        exact div_le_div₀ ((half_pos hb).trans h1).le h1.le hneg ((neg_le_abs _).trans h2.le)
      · rw [show S.firstLen x = 1 from ite_eq_right hc]; exact min_le_left _ _
    · exact ⟨1, one_pos, Eventually.of_forall fun x => (show S.firstLen x = 1 from ite_eq_right fun h' => hE h'.1).ge⟩
  let c := min f (r / 2)
  have hc : 0 < c := lt_min hf (half_pos hr)
  refine ⟨c * (S.dec2 θ / 2) / 10, by positivity, ?_⟩
  filter_upwards [hev, hfirst, c2.eventually (lt_mem_nhds (half_lt_self h0))] with x hx hfx h2
  obtain ⟨-, p, hfall⟩ := S.newton_spec hS hd hx.1
  have len : c ≤ S.firstLen x / 2 ^ S.halvings x := by
    have hex := S.halving_ends hS hd hx.1
    have e : S.halvings x = Nat.find hex := by rw [Looks.halvings, dite_eq_left hex]
    rcases Nat.eq_zero_or_pos (S.halvings x) with h1 | h1
    · rw [h1, pow_zero, div_one]; exact (min_le_left _ _).trans hfx
    · -- the length before was too long, so above `r`
      obtain ⟨i, hi⟩ := Nat.exists_eq_succ_of_ne_zero h1.ne'
      have no := Nat.find_min hex (m := i) (by rw [← e, hi]; exact Nat.lt_succ_self i)
      have big : r < S.firstLen x / 2 ^ i := by
        by_contra hle
        exact no (hx.2 _ (div_pos (S.firstLen_spec hx.1).1 (by positivity)) (not_lt.1 hle))
      rw [hi, pow_succ, ← div_div]
      exact (min_le_right _ _).trans (by linarith)
  have : c * (S.dec2 θ / 2) ≤ S.firstLen x / 2 ^ S.halvings x * S.dec2 x := mul_le_mul len h2.le (half_pos h0).le p.le
  linarith

/-- Any places that follow each other by a step go to the lowest point. -/
lemma Looks.newton_seq (hS : S.Legal) (hd : S.Determined) {θs : m → ℝ} (hs : S.Lowest θs) {x : ℕ → m → ℝ} (h0 : x 0 ∈ S.Dom) (hx : ∀ i, x (i + 1) = S.newton (x i)) :
    Tendsto x atTop (𝓝 θs) := by
  have hno : ¬ ∃ h, S.Agrees h := fun ⟨h, hh⟩ => S.no_lowest_of_agrees hS hd hh ⟨θs, hs⟩
  have mem : ∀ i, x i ∈ S.Dom := fun i => by
    induction i with
    | zero => exact h0
    | succ i ih => rw [hx]; exact (S.newton_spec hS hd ih).1
  have step : ∀ i, S.G (x (i + 1)) ≤ S.G (x i) := fun i => by
    rw [hx]
    obtain ⟨-, a, b⟩ := S.newton_spec hS hd (mem i)
    have := mul_nonneg a.le (S.dec2_nonneg hS hd (mem i))
    linarith
  have anti : Antitone fun i => S.G (x i) := antitone_nat_of_succ_le step
  have bdd : BddBelow (range fun i => S.G (x i)) := ⟨S.G θs, by rintro _ ⟨i, rfl⟩; exact hs.2 _ (mem i)⟩
  have hl := tendsto_atTop_ciInf anti bdd
  have hK := S.compact_sublevel hS hno (S.G (x 0))
  have inK : ∀ i, x i ∈ {θ | θ ∈ S.Dom ∧ S.G θ ≤ S.G (x 0)} := fun i => ⟨mem i, anti (Nat.zero_le i)⟩
  refine hK.tendsto_nhds_of_unique_mapClusterPt (Eventually.of_forall inK) fun y hy hc => ?_
  -- a place that the steps come back to is the lowest
  have flat : S.dec2 y = 0 := by
    by_contra hne
    have pos := lt_of_le_of_ne (S.dec2_nonneg hS hd hy.1) (Ne.symm hne)
    obtain ⟨d, hd0, hev⟩ := S.newton_falls hS hd hy.1 pos
    have often := (mapClusterPt_iff_frequently.1 hc) _ hev
    have small : ∀ᶠ i in atTop, S.G (x i) - S.G (x (i + 1)) < d := by
      have := hl.sub ((tendsto_add_atTop_iff_nat 1).2 hl)
      rw [sub_self] at this
      exact this.eventually (gt_mem_nhds hd0)
    obtain ⟨i, h1, h2⟩ := (often.and_eventually small).exists
    rw [hx] at h2
    have h1 : S.G (S.newton (x i)) ≤ S.G (x i) - d := h1
    linarith
  have g0 := S.flat_of_dec2 hS hd hy.1 flat
  by_contra hne
  have a := S.flat_lowest hS hd hy.1 (fun h => by rw [← S.grad_dot, g0, zero_dotProduct]) hs.1 (Ne.symm hne)
  exact absurd (hs.2 y hy.1) (not_le.2 a)

/-- **Theorem 3.** If there is a lowest point the steps go to it, from any start. -/
theorem Looks.newton_converges (hS : S.Legal) (hd : S.Determined) {θs : m → ℝ} (hs : S.Lowest θs) {θ0 : m → ℝ} (h0 : θ0 ∈ S.Dom) :
    Tendsto (fun i => S.newton^[i] θ0) atTop (𝓝 θs) :=
  S.newton_seq hS hd hs (x := fun i => S.newton^[i] θ0) h0 fun _ => Function.iterate_succ_apply' _ _ _

/-! ## Of the rows -/

section Rows

variable {ι : Type*} [Fintype ι] {p : ℕ} {D : ι → SeenRow p}

/-- One step of the fit, in the numbers of the line. -/
noncomputable def lineNewton (D : ι → SeenRow p) : (Fin (p + 2) → ℝ) → Fin (p + 2) → ℝ := (looksOf D).newton

/-- **Theorem 3.** If the rows determine the unknowns and there is a best Logistic, the steps go to it from any start with `b > 0`. (With units that were only looked at `b` can be 0 or less on the way.) -/
theorem logistic_newton (hD : ∀ i, (D i).Legal) (hd : RowsDetermine D) {s : ℝ} {k : ℝ × (Fin p → ℝ)} (hbest : IsLogisBest D s k) {θ0 : Fin (p + 2) → ℝ} (h0 : 0 < θ0 0) :
    Tendsto (fun i => (lineNewton D)^[i] θ0) atTop (𝓝 (toLine s k)) := by
  have hl := looksOf_legal hD
  have hdd := determined_of hd
  have pos := toLine_pos hbest.1 k
  have a := (best_iff_lowest hD hbest.1 k).1 hbest
  have low : (looksOf D).Lowest (toLine s k) := by
    by_cases hE : (looksOf D).HasEnd
    · exact ⟨right_sub_dom pos, fun θ' h' => a θ' (by have := h' hE; rwa [v_dot] at this)⟩
    · obtain ⟨-, t, ht, htb⟩ := ((looksOf D).lowest_right_iff hl hdd hE).1 ⟨toLine s k, by rw [v_dot]; exact pos, fun θ' h' => a θ' (by rwa [v_dot] at h')⟩
      rw [v_dot] at htb
      have e : toLine s k = t := by
        refine ((looksOf D).strictConvexOn_G hl hdd).subset right_sub_dom right_convex |>.eq_of_isMinOn (fun x hx => a x hx) (fun x hx => ht.2 x (right_sub_dom hx)) pos htb
      rw [e]; exact ht
  exact (looksOf D).newton_converges hl hdd low (right_sub_dom h0)

/-- **Theorem 3** for the LogLogistic: the same steps, on the logs of the ages. -/
theorem loglogistic_newton (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) (hd : RowsDetermine (onLog D)) {beta : ℝ} {k : ℝ × (Fin p → ℝ)} (hbest : IsLoglogisBest D beta k)
    {θ0 : Fin (p + 2) → ℝ} (h0 : 0 < θ0 0) : Tendsto (fun i => (lineNewton (onLog D))^[i] θ0) atTop (𝓝 (toLine (1 / beta) k)) :=
  logistic_newton (onLog_legal hD hp) hd ((isLoglogisBest_iff hp hbest.1 k).1 hbest) h0

end Rows

end Surpyval.LS

#print axioms Surpyval.LS.Looks.halving_ends
#print axioms Surpyval.LS.logistic_newton
#print axioms Surpyval.LS.loglogistic_newton
