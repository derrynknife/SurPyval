import SurpyvalProofs.RegressionsConcave
import SurpyvalProofs.RegressionsModels

/-!
# Laws on the whole line whose scale the covariates move

Part 3 of `docs/proofs/regressions.rst`: `NormalAFT`, `LogisticAFT`, `GumbelAFT` and `AFT(GumbelLEV)`, where the covariates only name groups: `p` coefficients and `p + 1` groups. With `θ = (m, r_0, …, r_p)` a unit of the group `g` has `W = r_g y - m`, and an age `y` can have any sign.

`scaled_best_iff` is Theorem 8 and `scaled_best_iff_plain` what it says in plain words, for any law of `RegressionsLaw.lean`; `group_aft_best_iff`, `group_aft_climb` and `group_aft_ceiling` are for the models in their own parameters.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsScaled

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine Surpyval.RegressionsClimb Surpyval.RegressionsConcave Surpyval.RegressionsModels

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- `n` units of the group `g` of which the same is known. -/
structure GroupRow (p : ℕ) where
  seen : Seen
  n : ℝ
  g : Fin (p + 1)

/-- A weight above 0; and the ages of a range differ. -/
def GroupRow.Legal (row : GroupRow p) : Prop := 0 < row.n ∧ match row.seen with | .failedBetween x y => x < y | _ => True

/-- `W` of the group `g` at the age `y`. -/
def wOf (θ : Fin (p + 2) → ℝ) (g : Fin (p + 1)) (y : ℝ) : ℝ := θ g.succ * y - θ 0

/-- What one unit adds. -/
noncomputable def gVal (L : Law) (row : GroupRow p) (θ : Fin (p + 2) → ℝ) : ℝ :=
  match row.seen with
  | .failedAt x => log (θ row.g.succ) + L.h (wOf θ row.g x)
  | .running x => log (1 - L.F (wOf θ row.g x))
  | .failedBy x => log (L.F (wOf θ row.g x))
  | .failedBetween x y => log (L.F (wOf θ row.g y) - L.F (wOf θ row.g x))

/-- The log-likelihood. -/
noncomputable def gLik (L : Law) (D : ι → GroupRow p) (θ : Fin (p + 2) → ℝ) : ℝ := ∑ i, (D i).n * gVal L (D i) θ

/-- The places: every `r_g > 0`. -/
def Right (p : ℕ) : Set (Fin (p + 2) → ℝ) := {θ | ∀ g : Fin (p + 1), 0 < θ g.succ}

/-- The direction `(ν, q)` of Theorem 8: not 0, every `q_g ≥ 0`, `q_g y = ν` at the exact failures and `ν` between `q_g l` and `q_g r` at the finite ends of the others. -/
def GroupWayOut (D : ι → GroupRow p) (h : Fin (p + 2) → ℝ) : Prop :=
  h ≠ 0 ∧ (∀ g : Fin (p + 1), 0 ≤ h g.succ) ∧ ∀ i, match (D i).seen with
    | .failedAt x => wOf h (D i).g x = 0
    | .running x => wOf h (D i).g x ≤ 0
    | .failedBy x => 0 ≤ wOf h (D i).g x
    | .failedBetween x y => wOf h (D i).g x ≤ 0 ∧ 0 ≤ wOf h (D i).g y

/-- Every group has an exact failure. -/
def EveryExact (D : ι → GroupRow p) : Prop := ∀ g, ∃ i x, (D i).g = g ∧ (D i).seen = .failedAt x

variable {D : ι → GroupRow p} {L : Law}

/-! ## The numbers -/

lemma w_add (θ h : Fin (p + 2) → ℝ) (g : Fin (p + 1)) (y : ℝ) : wOf (θ + h) g y = wOf θ g y + wOf h g y := by simp only [wOf, Pi.add_apply]; ring
lemma w_smul (t : ℝ) (h : Fin (p + 2) → ℝ) (g : Fin (p + 1)) (y : ℝ) : wOf (t • h) g y = t * wOf h g y := by simp only [wOf, Pi.smul_apply, smul_eq_mul]; ring
lemma w_gap (θ : Fin (p + 2) → ℝ) (g : Fin (p + 1)) (x y : ℝ) : wOf θ g y - wOf θ g x = θ g.succ * (y - x) := by simp only [wOf]; ring
@[fun_prop] lemma continuous_w (g : Fin (p + 1)) (y : ℝ) : Continuous fun θ : Fin (p + 2) → ℝ => wOf θ g y := by unfold wOf; fun_prop
lemma smooth_w (g : Fin (p + 1)) (y : ℝ) : ContDiff ℝ 1 fun θ : Fin (p + 2) → ℝ => wOf θ g y := by unfold wOf; fun_prop

lemma right_isOpen : IsOpen (Right p) := by
  have : Right p = ⋂ g : Fin (p + 1), {θ | 0 < θ g.succ} := by ext θ; simp [Right]
  rw [this]; exact isOpen_iInter_of_finite fun g => isOpen_lt continuous_const (continuous_apply _)

lemma right_isConvex : Convex ℝ (Right p) := by
  refine convex_iff_forall_pos.2 fun θ hθ θ' hθ' a b ha hb _ g => ?_
  have := mul_pos ha (hθ g); have := mul_pos hb (hθ' g)
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; linarith

/-! ## Smooth and strictly concave -/

lemma law_smooth (L : Law) : ContDiff ℝ 1 L.F ∧ ContDiff ℝ 1 L.h := by
  constructor
  · refine contDiff_one_iff_deriv.2 ⟨fun w => (L.slope_F w).differentiableAt, ?_⟩
    have : deriv L.F = L.f := funext fun w => (L.slope_F w).deriv
    rw [this]; exact L.continuous_f
  · refine contDiff_one_iff_deriv.2 ⟨fun w => (L.slope_h w).differentiableAt, ?_⟩
    have : deriv L.h = L.h' := funext fun w => (L.slope_h w).deriv
    rw [this]; exact L.smooth

lemma gLik_smooth (hD : ∀ i, (D i).Legal) : ContDiffOn ℝ 1 (gLik L D) (Right p) := by
  obtain ⟨sF, sh⟩ := law_smooth L
  refine ContDiffOn.sum fun i _ => contDiffOn_const.mul ?_
  have hr := (hD i).2
  have cF : ∀ x, ContDiffOn ℝ 1 (fun θ : Fin (p + 2) → ℝ => L.F (wOf θ (D i).g x)) (Right p) := fun x => (sF.comp (smooth_w _ x)).contDiffOn
  unfold gVal
  cases hs : (D i).seen <;> simp only [hs] at hr ⊢
  · rename_i x
    refine ContDiffOn.add (ContDiffOn.log (by fun_prop) fun θ hθ => (hθ _).ne') (sh.comp (smooth_w _ x)).contDiffOn
  · rename_i x; exact (contDiffOn_const.sub (cF x)).log fun θ _ => by have := L.F_lt_one (wOf θ (D i).g x); linarith
  · rename_i x; exact (cF x).log fun θ _ => (L.F_pos _).ne'
  · rename_i x y
    refine ((cF y).sub (cF x)).log fun θ hθ => (sub_pos.2 (L.F_strictMono ?_)).ne'
    have := mul_pos (hθ (D i).g) (sub_pos.2 hr); rw [← w_gap] at this; linarith

/-- One row between two places; equal only where it does not tell them apart. -/
lemma g_mean {row : GroupRow p} (hr : row.Legal) {θ θ' : Fin (p + 2) → ℝ} (h0 : 0 < θ row.g.succ) (h1 : 0 < θ' row.g.succ) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) :
    a * gVal L row θ + b * gVal L row θ' ≤ gVal L row (a • θ + b • θ') ∧ (∀ x, row.seen = .failedAt x → ¬ (θ row.g.succ = θ' row.g.succ ∧ θ 0 = θ' 0) → a * gVal L row θ + b * gVal L row θ' < gVal L row (a • θ + b • θ')) := by
  obtain ⟨seen, n, g⟩ := row
  have o : ∀ x, wOf (a • θ + b • θ') g x = a * wOf θ g x + b * wOf θ' g x := fun x => by rw [w_add, w_smul, w_smul]
  have o0 : (a • θ + b • θ') g.succ = a * θ g.succ + b * θ' g.succ := by simp
  cases seen with
  | failedAt x =>
    simp only [gVal, o, o0] at *
    obtain ⟨m1, m2⟩ := mean_le L.strictConcave_h ha hb hab (wOf θ g x) (wOf θ' g x)
    have l1 : a * log (θ g.succ) + b * log (θ' g.succ) ≤ log (a * θ g.succ + b * θ' g.succ) := by
      simpa using strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 h0) (mem_Ioi.2 h1) ha.le hb.le hab
    refine ⟨by linarith, fun _ _ hne => ?_⟩
    by_cases e : θ g.succ = θ' g.succ
    · have : wOf θ g x ≠ wOf θ' g x := fun e' => hne ⟨e, by unfold wOf at e'; rw [e] at e'; linarith⟩
      have := m2 this; linarith
    · have l2 : a * log (θ g.succ) + b * log (θ' g.succ) < log (a * θ g.succ + b * θ' g.succ) := by
        simpa using strictConcaveOn_log_Ioi.2 (mem_Ioi.2 h0) (mem_Ioi.2 h1) e ha hb hab
      linarith
  | running x => simp only [gVal, o]; exact ⟨(mean_le L.strictConcave_logS ha hb hab _ _).1, fun _ h => by cases h⟩
  | failedBy x => simp only [gVal, o]; exact ⟨(mean_le L.strictConcave_logF ha hb hab _ _).1, fun _ h => by cases h⟩
  | failedBetween x y =>
    have hxy : 0 < y - x := sub_pos.2 hr.2
    have p0 := mul_pos h0 hxy
    have p1 := mul_pos h1 hxy
    simp only at p0 p1
    rw [← w_gap θ g x y] at p0
    rw [← w_gap θ' g x y] at p1
    simp only [gVal, o]
    refine ⟨?_, fun _ h => by cases h⟩
    by_cases hne : wOf θ g x ≠ wOf θ' g x ∨ wOf θ g y ≠ wOf θ' g y
    · exact (L.logRange_strict (sub_pos.1 p0) (sub_pos.1 p1) ha hb hab hne).le
    · push Not at hne
      rw [hne.1, hne.2, ← add_mul, ← add_mul, ← add_mul, hab, one_mul, one_mul, one_mul]

/-- **Theorem 8** of regressions.rst, first sentence: with an exact failure in every group the log-likelihood is strictly concave. -/
theorem scaled_strictConcave (hD : ∀ i, (D i).Legal) (hE : EveryExact D) : StrictConcaveOn ℝ (Right p) (gLik L D) := by
  refine ⟨right_isConvex, fun θ hθ θ' hθ' hne a b ha hb hab => ?_⟩
  have m := fun i => g_mean (L := L) (hD i) (hθ (D i).g) (hθ' (D i).g) ha hb hab
  obtain ⟨g, hg⟩ : ∃ g : Fin (p + 1), ¬ (θ g.succ = θ' g.succ ∧ θ 0 = θ' 0) := by
    by_contra hc; push Not at hc
    exact hne (funext fun j => Fin.cases (hc 0).2 (fun g => (hc g).1) j)
  obtain ⟨j, x, e1, e2⟩ := hE g
  simp only [smul_eq_mul]
  have e : a * gLik L D θ + b * gLik L D θ' = ∑ i, (D i).n * (a * gVal L (D i) θ + b * gVal L (D i) θ') := by
    rw [gLik, gLik, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [e]
  exact Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (m i).1 (hD i).1.le) ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left ((m j).2 x e2 (by rw [e1]; exact hg)) (hD j).1⟩

/-! ## Along the direction -/

/-- The likelihood rises along it, from any place. -/
lemma group_way_up (hD : ∀ i, (D i).Legal) (hE : EveryExact D) {h θ : Fin (p + 2) → ℝ} (hw : GroupWayOut D h) (hθ : θ ∈ Right p) : gLik L D θ < gLik L D (θ + h) := by
  obtain ⟨hne, h0, hs⟩ := hw
  have mono := L.F_strictMono
  -- some `q_g > 0`
  obtain ⟨g, hg⟩ : ∃ g : Fin (p + 1), 0 < h g.succ := by
    by_contra hc; push Not at hc
    have z : ∀ g : Fin (p + 1), h g.succ = 0 := fun g => le_antisymm (hc g) (h0 g)
    obtain ⟨i, x, e1, e2⟩ := hE 0
    have := hs i; simp only [e2, wOf, e1, z, zero_mul, zero_sub, neg_eq_zero] at this
    exact hne (funext fun j => Fin.cases this z j)
  have le : ∀ i, gVal L (D i) θ ≤ gVal L (D i) (θ + h) := fun i => by
    have a := hs i; have hr := (hD i).2; have q0 := h0 (D i).g; have p0 := hθ (D i).g
    unfold gVal
    cases hk : (D i).seen <;> simp only [hk, w_add] at a hr ⊢
    · rw [a, add_zero, Pi.add_apply]; linarith [log_le_log p0 (show θ (D i).g.succ ≤ θ (D i).g.succ + h (D i).g.succ by linarith)]
    · rename_i x
      exact log_le_log (by linarith [L.F_lt_one (wOf θ (D i).g x)]) (by linarith [mono.monotone (show wOf θ (D i).g x + wOf h (D i).g x ≤ wOf θ (D i).g x by linarith)])
    · exact log_le_log (L.F_pos _) (mono.monotone (by linarith))
    · rename_i x y
      have g := mul_pos p0 (sub_pos.2 hr); rw [← w_gap] at g
      have g' := mono (sub_pos.1 g)
      have m1 := mono.monotone (show wOf θ (D i).g x + wOf h (D i).g x ≤ wOf θ (D i).g x by linarith)
      have m2 := mono.monotone (show wOf θ (D i).g y ≤ wOf θ (D i).g y + wOf h (D i).g y by linarith)
      exact log_le_log (by linarith) (by linarith)
  obtain ⟨j, x, e1, e2⟩ := hE g
  refine Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (le i) (hD i).1.le) ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left ?_ (hD j).1⟩
  have a := hs j; have p0 := hθ (D j).g
  simp only [gVal, e2, w_add] at a ⊢
  rw [a, add_zero, Pi.add_apply]
  have := log_lt_log p0 (show θ (D j).g.succ < θ (D j).g.succ + h (D j).g.succ by rw [e1]; linarith)
  linarith

/-! ## Far out -/

noncomputable def gOff (row : GroupRow p) (θ : Fin (p + 2) → ℝ) : ℝ :=
  match row.seen with
  | .failedAt x => |wOf θ row.g x|
  | .running x => max (wOf θ row.g x) 0
  | .failedBy x => max (-wOf θ row.g x) 0
  | .failedBetween x y => max (wOf θ row.g x) 0 + max (-wOf θ row.g y) 0

lemma gOff_nonneg (row : GroupRow p) (θ : Fin (p + 2) → ℝ) : 0 ≤ gOff row θ := by unfold gOff; cases row.seen <;> simp only <;> positivity
lemma gOff_continuous (row : GroupRow p) : Continuous (gOff row) := by unfold gOff; cases row.seen <;> simp only <;> fun_prop

lemma gOff_smul (row : GroupRow p) {t : ℝ} (ht : 0 ≤ t) (θ : Fin (p + 2) → ℝ) : gOff row (t • θ) = t * gOff row θ := by
  have m : ∀ x : ℝ, max (t * x) 0 = t * max x 0 := fun x => by rw [mul_max_of_nonneg _ _ ht, mul_zero]
  have m' : ∀ x : ℝ, max (-(t * x)) 0 = t * max (-x) 0 := fun x => by rw [← mul_neg, m]
  unfold gOff
  cases row.seen <;> simp only [w_smul, abs_mul, abs_of_nonneg ht, m, m']
  ring

/-- The rows are out by at least a multiple of the length. -/
lemma gOff_least (hD : ∀ i, (D i).Legal) (hno : ¬ ∃ h, GroupWayOut D h) : ∃ c, 0 < c ∧ ∀ θ : Fin (p + 2) → ℝ, (∀ g : Fin (p + 1), 0 ≤ θ g.succ) → c * ‖θ‖ ≤ ∑ i, (D i).n * gOff (D i) θ := by
  set O := fun θ => ∑ i, (D i).n * gOff (D i) θ with hO
  have cont : Continuous O := continuous_finsetSum _ fun i _ => (gOff_continuous _).const_mul _
  have nn : ∀ θ, 0 ≤ O θ := fun θ => Finset.sum_nonneg fun i _ => mul_nonneg (hD i).1.le (gOff_nonneg _ _)
  have cl : IsClosed {θ : Fin (p + 2) → ℝ | ∀ g : Fin (p + 1), 0 ≤ θ g.succ} := by
    have : {θ : Fin (p + 2) → ℝ | ∀ g : Fin (p + 1), 0 ≤ θ g.succ} = ⋂ g : Fin (p + 1), {θ | 0 ≤ θ g.succ} := by ext θ; simp
    rw [this]; exact isClosed_iInter fun g => isClosed_le continuous_const (continuous_apply _)
  have comp := (isCompact_sphere (0 : Fin (p + 2) → ℝ) 1).inter_right cl
  have ne : (Metric.sphere (0 : Fin (p + 2) → ℝ) 1 ∩ {θ | ∀ g : Fin (p + 1), 0 ≤ θ g.succ}).Nonempty := ⟨Pi.single 0 1, by simp [Pi.norm_single], fun g => by simp⟩
  obtain ⟨u, hu, hmin⟩ := comp.exists_isMinOn ne cont.continuousOn
  have pos : 0 < O u := by
    refine lt_of_le_of_ne (nn u) fun h0 => ?_
    have hz := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => mul_nonneg (hD i).1.le (gOff_nonneg (D i) u)).1 h0.symm
    refine hno ⟨u, fun h => ?_, hu.2, fun i => ?_⟩
    · have := hu.1; rw [h] at this; simp at this
    · have h := (mul_eq_zero.1 (hz i (Finset.mem_univ i))).resolve_left (hD i).1.ne'
      have m : ∀ x : ℝ, max x 0 = 0 → x ≤ 0 := fun x hx => hx ▸ le_max_left x 0
      unfold gOff at h
      cases hs : (D i).seen <;> simp only [hs] at h ⊢
      · exact abs_eq_zero.1 h
      · exact m _ h
      · linarith [m _ h]
      · rename_i x y
        have a := le_max_right (wOf u (D i).g x) 0; have b := le_max_right (-wOf u (D i).g y) 0
        exact ⟨m _ (by linarith), by linarith [m _ (show max (-wOf u (D i).g y) 0 = 0 by linarith)]⟩
  refine ⟨O u, pos, fun θ hθ => ?_⟩
  rcases eq_or_ne θ 0 with rfl | h
  · rw [norm_zero, mul_zero]; exact nn _
  · have hn : 0 < ‖θ‖ := norm_pos_iff.2 h
    have mem : ‖θ‖⁻¹ • θ ∈ Metric.sphere (0 : Fin (p + 2) → ℝ) 1 ∩ {θ | ∀ g : Fin (p + 1), 0 ≤ θ g.succ} := ⟨by simp [norm_smul, hn.ne'], fun g => mul_nonneg (inv_nonneg.2 hn.le) (hθ g)⟩
    have h1 : O u ≤ O (‖θ‖⁻¹ • θ) := hmin mem
    have h2 : O (‖θ‖⁻¹ • θ) = ‖θ‖⁻¹ * O θ := by
      simp only [hO, gOff_smul _ (inv_nonneg.2 hn.le), Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [h2, inv_mul_eq_div, le_div_iff₀ hn] at h1; exact h1

/-- The weight of the exact failures in a group. -/
noncomputable def exactIn (D : ι → GroupRow p) (g : Fin (p + 1)) : ℝ := ∑ i, if (D i).g = g then (match (D i).seen with | .failedAt _ => (D i).n | _ => 0) else 0

lemma exactIn_pos (hD : ∀ i, (D i).Legal) (hE : EveryExact D) (g : Fin (p + 1)) : 0 < exactIn D g := by
  obtain ⟨i, x, e1, e2⟩ := hE g
  refine Finset.sum_pos' (fun j _ => ?_) ⟨i, Finset.mem_univ i, by simp only [e1, e2, ite_true]; exact (hD i).1⟩
  split
  · split; exacts [(hD j).1.le, le_rfl]
  · exact le_rfl

lemma gLik_far (L : Law) (hD : ∀ i, (D i).Legal) : ∃ A B : ℝ, 0 < B ∧ ∀ θ ∈ Right p, gLik L D θ ≤ ∑ g, exactIn D g * log (θ g.succ) + A - B * ∑ i, (D i).n * gOff (D i) θ := by
  obtain ⟨A, B, B0, h1, h2, h3⟩ := L.F_far
  refine ⟨(∑ i, (D i).n) * A, B, B0, fun θ hθ => ?_⟩
  have e1 : ∑ g, exactIn D g * log (θ g.succ) = ∑ i, (D i).n * (match (D i).seen with | .failedAt _ => log (θ (D i).g.succ) | _ => 0) := by
    simp only [exactIn, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_eq_single (D i).g (fun g _ hne => by rw [ite_eq_right (Ne.symm hne), zero_mul]) fun h => absurd (Finset.mem_univ _) h]
    rw [ite_eq_left rfl]; cases (D i).seen <;> simp
  rw [e1, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have key : gVal L (D i) θ ≤ (match (D i).seen with | .failedAt _ => log (θ (D i).g.succ) | _ => 0) + A - B * gOff (D i) θ := by
    have hr := (hD i).2; have p0 := hθ (D i).g
    unfold gVal gOff
    cases hs : (D i).seen <;> simp only [hs] at hr ⊢
    · rename_i x; linarith [h1 (wOf θ (D i).g x)]
    · rename_i x; linarith [h3 (wOf θ (D i).g x)]
    · rename_i x; linarith [h2 (wOf θ (D i).g x)]
    · rename_i x y
      have g := mul_pos p0 (sub_pos.2 hr); rw [← w_gap] at g
      have g' := L.F_strictMono (sub_pos.1 g)
      have a1 := log_le_log (sub_pos.2 g') (show _ ≤ L.F (wOf θ (D i).g y) by linarith [L.F_pos (wOf θ (D i).g x)])
      have a2 := log_le_log (sub_pos.2 g') (show _ ≤ 1 - L.F (wOf θ (D i).g x) by linarith [L.F_lt_one (wOf θ (D i).g y)])
      rcases le_total (wOf θ (D i).g x) 0 with hx | hx
      · rw [max_eq_right hx]; linarith [h2 (wOf θ (D i).g y)]
      · rw [max_eq_right (show -wOf θ (D i).g y ≤ 0 by linarith)]; linarith [h3 (wOf θ (D i).g x)]
  have := mul_le_mul_of_nonneg_left key (hD i).1.le
  linarith

/-- The places as good as a level are a closed and bounded set inside `r > 0`. -/
theorem scaled_compact (hD : ∀ i, (D i).Legal) (hE : EveryExact D) (hno : ¬ ∃ h, GroupWayOut D h) (K : ℝ) : IsCompact {θ | θ ∈ Right p ∧ K ≤ gLik L D θ} := by
  obtain ⟨A, B, B0, h1⟩ := gLik_far L hD
  obtain ⟨c, c0, h2⟩ := gOff_least hD hno
  have Np := exactIn_pos hD hE
  set d := B * c / (2 * (p + 1)) with hd
  have d0 : 0 < d := by positivity
  choose C C0 hC using fun g => log_le_line (Np g).le d0
  -- bounded
  have norm_le : ∀ θ ∈ Right p, K ≤ gLik L D θ → ‖θ‖ ≤ 2 * (∑ g, C g + A - K) / (B * c) := fun θ hθ hK => by
    have a1 := h1 θ hθ
    have a2 := mul_le_mul_of_nonneg_left (h2 θ fun g => (hθ g).le) B0.le
    have a3 : ∑ g, exactIn D g * log (θ g.succ) ≤ B * c / 2 * ‖θ‖ + ∑ g, C g := by
      have : ∀ g ∈ (Finset.univ : Finset (Fin (p + 1))), exactIn D g * log (θ g.succ) ≤ d * ‖θ‖ + C g := fun g _ =>
        (hC g _ (hθ g).le).trans (by have := mul_le_mul_of_nonneg_left ((le_abs_self _).trans (norm_le_pi_norm θ g.succ)) d0.le; linarith)
      refine (Finset.sum_le_sum this).trans_eq ?_
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hd]; push_cast; field_simp
    rw [le_div_iff₀ (by positivity)]; linarith
  set R := max 1 (2 * (∑ g, C g + A - K) / (B * c)) with hR
  have R1 : 1 ≤ R := le_max_left _ _
  -- and away from `r_g = 0`
  set T := ∑ g, exactIn D g * log R with hT
  have T0 : ∀ g, 0 ≤ exactIn D g * log R := fun g => mul_nonneg (Np g).le (log_nonneg R1)
  have away : ∀ θ ∈ Right p, K ≤ gLik L D θ → ∀ g : Fin (p + 1), exp ((K - A - T) / exactIn D g) ≤ θ g.succ := fun θ hθ hK g => by
    have a1 := h1 θ hθ
    have a2 : 0 ≤ B * ∑ i, (D i).n * gOff (D i) θ := mul_nonneg B0.le (Finset.sum_nonneg fun i _ => mul_nonneg (hD i).1.le (gOff_nonneg _ _))
    have each : ∀ g, exactIn D g * log (θ g.succ) ≤ exactIn D g * log R := fun g => mul_le_mul_of_nonneg_left (log_le_log (hθ g) ((((le_abs_self _).trans (norm_le_pi_norm θ g.succ)).trans (norm_le θ hθ hK)).trans (le_max_right _ _))) (Np g).le
    have a3 : ∑ g, exactIn D g * log (θ g.succ) ≤ exactIn D g * log (θ g.succ) + T := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ g)]
      refine add_le_add_right ((Finset.sum_le_sum fun g _ => each g).trans ?_) _
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _) fun g _ _ => T0 g
    rw [← le_log_iff_exp_le (hθ g), div_le_iff₀ (Np g)]
    linarith
  set S : Set (Fin (p + 2) → ℝ) := Metric.closedBall 0 R ∩ ⋂ g : Fin (p + 1), {θ | exp ((K - A - T) / exactIn D g) ≤ θ g.succ} with hS
  have clS : IsClosed (⋂ g : Fin (p + 1), {θ : Fin (p + 2) → ℝ | exp ((K - A - T) / exactIn D g) ≤ θ g.succ}) := isClosed_iInter fun g => isClosed_le continuous_const (continuous_apply _)
  have compS : IsCompact S := (isCompact_closedBall _ _).inter_right clS
  have sub : S ⊆ Right p := fun θ hθ g => (exp_pos _).trans_le (mem_iInter.1 hθ.2 g)
  have e : {θ | θ ∈ Right p ∧ K ≤ gLik L D θ} = {θ | θ ∈ S ∧ K ≤ gLik L D θ} := by
    ext θ
    refine ⟨fun ⟨a, b⟩ => ⟨⟨?_, mem_iInter.2 (away θ a b)⟩, b⟩, fun ⟨a, b⟩ => ⟨sub a, b⟩⟩
    rw [mem_closedBall_zero_iff]; exact (norm_le θ a b).trans (le_max_right _ _)
  rw [e]
  exact compS.of_isClosed_subset (compS.isClosed.isClosed_le continuousOn_const ((gLik_smooth hD).continuousOn.mono sub)) fun θ h => h.1

/-! ## Theorem 8 -/

/-- **Theorem 8** of regressions.rst. With an exact failure in every group there is a highest point, the only one, exactly if there is no such direction. -/
theorem scaled_best_iff (hD : ∀ i, (D i).Legal) (hE : EveryExact D) :
    ((∃ θ, IsSummit (gLik L D) (Right p) θ) ↔ ¬ ∃ h, GroupWayOut D h) ∧ ∀ θ θ', IsSummit (gLik L D) (Right p) θ → IsSummit (gLik L D) (Right p) θ' → θ = θ' := by
  refine ⟨⟨?_, fun hno => ?_⟩, fun θ θ' h h' => top_unique (scaled_strictConcave hD hE) h h'⟩
  · rintro ⟨θ, hθ, hb⟩ ⟨h, hw⟩
    exact absurd (hb (θ + h) fun g => by have := hθ g; have := hw.2.1 g; simp only [Pi.add_apply]; linarith) (not_le.2 (group_way_up hD hE hw hθ))
  · have h0 : (fun _ => 1 : Fin (p + 2) → ℝ) ∈ Right p := fun _ => one_pos
    exact top_of_compact (gLik_smooth hD).continuousOn h0 (scaled_compact hD hE hno _)

/-- The age `t` explains the row: the unit can have failed at `t`. -/
def Explains (t : ℝ) (s : Seen) : Prop :=
  match s with
  | .failedAt x => x = t
  | .running x => x ≤ t
  | .failedBy x => t ≤ x
  | .failedBetween x y => x ≤ t ∧ t ≤ y

/-- **Theorem 8 in plain words**: there is none exactly where each group has an age that explains all its rows, and these ages are all above 0 or all below 0; or the age 0 explains every row of some group. -/
theorem scaled_best_iff_plain (hD : ∀ i, (D i).Legal) (hE : EveryExact D) :
    (¬ ∃ θ, IsSummit (gLik L D) (Right p) θ) ↔
      (∃ t : Fin (p + 1) → ℝ, ((∀ g, 0 < t g) ∨ ∀ g, t g < 0) ∧ ∀ i, Explains (t (D i).g) (D i).seen) ∨ ∃ g, ∀ i, (D i).g = g → Explains 0 (D i).seen := by
  rw [(scaled_best_iff hD hE).1, not_not]
  constructor
  · rintro ⟨h, hne, h0, hs⟩
    rcases eq_or_ne (h 0) 0 with hν | hν
    · right
      obtain ⟨g, hg⟩ : ∃ g : Fin (p + 1), 0 < h g.succ := by
        by_contra hc; push Not at hc
        exact hne (funext fun j => Fin.cases hν (fun g => le_antisymm (hc g) (h0 g)) j)
      refine ⟨g, fun i hi => ?_⟩
      have a := hs i
      simp only [wOf, hν, sub_zero, hi] at a
      unfold Explains
      cases hk : (D i).seen <;> simp only [hk] at a ⊢
      · exact (mul_eq_zero.1 a).resolve_left hg.ne'
      · exact nonpos_of_mul_nonpos_right a hg
      · exact nonneg_of_mul_nonneg_right a hg
      · exact ⟨nonpos_of_mul_nonpos_right a.1 hg, nonneg_of_mul_nonneg_right a.2 hg⟩
    · left
      -- every `q_g > 0`, as every group has an exact failure
      have qp : ∀ g : Fin (p + 1), 0 < h g.succ := fun g => by
        refine lt_of_le_of_ne (h0 g) fun e => hν ?_
        obtain ⟨i, x, e1, e2⟩ := hE g
        have a := hs i; simp only [e2, wOf, e1, ← e, zero_mul, zero_sub, neg_eq_zero] at a; exact a
      refine ⟨fun g => h 0 / h g.succ, ?_, fun i => ?_⟩
      · rcases lt_or_gt_of_ne hν with h1 | h1
        · exact .inr fun g => div_neg_of_neg_of_pos h1 (qp g)
        · exact .inl fun g => div_pos h1 (qp g)
      · have a := hs i; have q := qp (D i).g
        unfold Explains
        cases hk : (D i).seen <;> simp only [hk, wOf] at a ⊢
        · rw [eq_div_iff q.ne']; linarith
        · rw [le_div_iff₀ q]; linarith
        · rw [div_le_iff₀ q]; linarith
        · rw [le_div_iff₀ q, div_le_iff₀ q]; constructor <;> linarith [a.1, a.2]
  · rintro (⟨t, ht, he⟩ | ⟨g, hg⟩)
    · -- `ν = 1` or `-1`, `q_g = ν / t_g`
      obtain ⟨ν, hν, qp⟩ : ∃ ν : ℝ, ν ≠ 0 ∧ ∀ g, 0 < ν / t g := by
        rcases ht with h | h
        · exact ⟨1, one_ne_zero, fun g => div_pos one_pos (h g)⟩
        · exact ⟨-1, by norm_num, fun g => div_pos_of_neg_of_neg (by norm_num) (h g)⟩
      have tn : ∀ g, t g ≠ 0 := fun g e => by have := qp g; rw [e, div_zero] at this; exact lt_irrefl _ this
      have w : ∀ g x, wOf (vecCons ν fun g => ν / t g) g x = ν / t g * (x - t g) := fun g x => by
        show ν / t g * x - ν = _
        have := tn g; field_simp
      refine ⟨vecCons ν fun g => ν / t g, fun e => hν (congrFun e 0), fun g => (qp g).le, fun i => ?_⟩
      have a := he i; have q := qp (D i).g
      unfold Explains at a
      cases hk : (D i).seen <;> simp only [hk, w] at a ⊢
      · rw [a, sub_self, mul_zero]
      · exact mul_nonpos_of_nonneg_of_nonpos q.le (by linarith)
      · exact mul_nonneg q.le (by linarith)
      · exact ⟨mul_nonpos_of_nonneg_of_nonpos q.le (by linarith [a.1]), mul_nonneg q.le (by linarith [a.2])⟩
    · refine ⟨Pi.single g.succ 1, fun e => by have := congrFun e g.succ; simp at this, fun g' => ?_, fun i => ?_⟩
      · by_cases e : g' = g
        · rw [e]; simp
        · rw [Pi.single_eq_of_ne (fun h => e (Fin.succ_injective _ h))]
      · have w0 : (Pi.single g.succ 1 : Fin (p + 2) → ℝ) 0 = 0 := Pi.single_eq_of_ne (Fin.succ_ne_zero g).symm _
        by_cases e : (D i).g = g
        · have a := hg i e
          unfold Explains at a
          cases hk : (D i).seen <;> simp only [hk, wOf, w0, e, Pi.single_eq_same, one_mul, sub_zero] at a ⊢ <;> exact a
        · have z : (Pi.single g.succ 1 : Fin (p + 2) → ℝ) (D i).g.succ = 0 := Pi.single_eq_of_ne (fun h => e (Fin.succ_injective _ h)) _
          cases hk : (D i).seen <;> simp only [wOf, w0, z] <;> simp

/-! ## The models -/

/-- A law with a middle `mu` and a spread `sigma`: the chance to live longer than `x`, and the density. -/
noncomputable def locS (L : Law) (mu sigma x : ℝ) : ℝ := 1 - L.F ((x - mu) / sigma)
noncomputable def locf (L : Law) (mu sigma x : ℝ) : ℝ := L.f ((x - mu) / sigma) / sigma

/-- The rows with the covariates of their groups. -/
def withZ (X : Fin (p + 1) → Fin p → ℝ) (D : ι → GroupRow p) : ι → SeenRow p := fun i => ⟨(D i).seen, (D i).n, X (D i).g⟩

/-- (R) for the groups: no mix of the covariates is the same number in every group. -/
def GroupsRanked (X : Fin (p + 1) → Fin p → ℝ) : Prop := ∀ (c : Fin p → ℝ) (α : ℝ), (∀ g, c ⬝ᵥ X g = α) → c = 0

/-- The log-likelihood of the accelerated failure time of the law, as a function of the list `(mu, sigma, coefficients)`. -/
noncomputable def groupAftLik (L : Law) (X : Fin (p + 1) → Fin p → ℝ) (D : ι → GroupRow p) (η : Fin (p + 2) → ℝ) : ℝ :=
  modelLik (withZ X D) (aftS (locS L (η 0) (η 1)) (coefs η)) (aftf (locf L (η 0) (η 1)) (coefs η))

/-- The number `a + c'X` of each group. -/
def perGroup (X : Fin (p + 1) → Fin p → ℝ) : (Fin (p + 1) → ℝ) →ₗ[ℝ] (Fin (p + 1) → ℝ) where
  toFun κ g := κ 0 + vecTail κ ⬝ᵥ X g
  map_add' κ κ' := by funext g; simp only [Pi.add_apply, vecTail, dotProduct, Function.comp, add_mul, Finset.sum_add_distrib]; ring
  map_smul' t κ := by funext g; simp only [Pi.smul_apply, smul_eq_mul, vecTail, dotProduct, Function.comp, RingHom.id_apply, mul_add, Finset.mul_sum, mul_assoc]

lemma perGroup_injective {X : Fin (p + 1) → Fin p → ℝ} (hR : GroupsRanked X) : Function.Injective (perGroup X) := by
  rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
  intro κ hκ
  have h1 : ∀ g, κ 0 + vecTail κ ⬝ᵥ X g = 0 := fun g => congrFun hκ g
  have h2 := hR (vecTail κ) (-κ 0) fun g => by linarith [h1 g]
  have h3 := h1 0
  rw [h2, zero_dotProduct, add_zero] at h3
  funext j; exact Fin.cases h3 (fun j => congrFun h2 j) j

/-- `(mu, sigma, c)`, `sigma > 0`, and `(m, r)`: `m = mu / sigma` and `log r_g = c'X_g - log sigma`. -/
noncomputable def groupChange {X : Fin (p + 1) → Fin p → ℝ} (hR : GroupsRanked X) : Change {η : Fin (p + 2) → ℝ | 0 < η 1} (Right p) where
  ψ η := vecCons (η 0 / η 1) fun g => exp (perGroup X (vecCons (-log (η 1)) (coefs η)) g)
  χ θ :=
    let κ := (LinearEquiv.ofInjectiveEndo (perGroup X) (perGroup_injective hR)).symm fun g => log (θ g.succ)
    parts (θ 0 * exp (-κ 0)) (exp (-κ 0)) (vecTail κ)
  openV := isOpen_lt continuous_const (continuous_apply 1)
  openU := right_isOpen
  into η hη := by
    have h1 : 0 < η 1 := hη
    refine ⟨fun g => exp_pos _, ?_⟩
    have e : (LinearEquiv.ofInjectiveEndo (perGroup X) (perGroup_injective hR)).symm (fun g => log (exp (perGroup X (vecCons (-log (η 1)) (coefs η)) g))) = vecCons (-log (η 1)) (coefs η) := by
      rw [LinearEquiv.symm_apply_eq]; funext g; rw [log_exp]; rfl
    simp only [cons_val_zero, cons_val_succ, e, neg_neg, exp_log h1]
    exact parts_ext (by field_simp) rfl fun _ => rfl
  back θ hθ := by
    refine ⟨exp_pos _, ?_⟩
    set κ := (LinearEquiv.ofInjectiveEndo (perGroup X) (perGroup_injective hR)).symm fun g => log (θ g.succ) with hκ
    have e : perGroup X κ = fun g => log (θ g.succ) := (LinearEquiv.symm_apply_eq (LinearEquiv.ofInjectiveEndo (perGroup X) (perGroup_injective hR))).1 rfl |>.symm
    funext j
    refine Fin.cases ?_ (fun g => ?_) j
    · show θ 0 * exp (-κ 0) / exp (-κ 0) = θ 0
      have := exp_pos (-κ 0); field_simp
    · show exp (perGroup X (vecCons (-log (exp (-κ 0))) (vecTail κ)) g) = θ g.succ
      have e2 : vecCons (-log (exp (-κ 0))) (vecTail κ) = κ := by rw [log_exp, neg_neg]; funext j; exact Fin.cases rfl (fun _ => rfl) j
      rw [e2, e, exp_log (hθ g)]
  smooth := by
    have lg : ContDiffOn ℝ 1 (fun η : Fin (p + 2) → ℝ => log (η 1)) {η | 0 < η 1} := (coord 1 _).log fun η (hη : 0 < η 1) => hη.ne'
    refine contDiffOn_pi.2 fun j => Fin.cases ((coord 0 _).div (coord 1 _) fun η (hη : 0 < η 1) => hη.ne') (fun g => ?_) j
    refine ContDiffOn.exp ?_
    show ContDiffOn ℝ 1 (fun η : Fin (p + 2) → ℝ => -log (η 1) + coefs η ⬝ᵥ X g) _
    refine lg.neg.add ?_
    unfold coefs dotProduct; fun_prop
  smooth' := by
    have lin : ContDiff ℝ 1 fun v : Fin (p + 1) → ℝ => (LinearEquiv.ofInjectiveEndo (perGroup X) (perGroup_injective hR)).symm v :=
      (LinearMap.toContinuousLinearMap ((LinearEquiv.ofInjectiveEndo (perGroup X) (perGroup_injective hR)).symm : (Fin (p + 1) → ℝ) →ₗ[ℝ] (Fin (p + 1) → ℝ))).contDiff
    have logs : ContDiffOn ℝ 1 (fun (θ : Fin (p + 2) → ℝ) (g : Fin (p + 1)) => log (θ g.succ)) (Right p) := contDiffOn_pi.2 fun g => (coord g.succ _).log fun θ hθ => (hθ g).ne'
    have k := lin.comp_contDiffOn logs
    have kj := fun j => (contDiffOn_pi.1 k) j
    exact parts_contDiffOn ((coord 0 _).mul (kj 0).neg.exp) (kj 0).neg.exp fun j => kj j.succ

/-- The likelihood of the model is the sum above. -/
theorem group_aft_eq {X : Fin (p + 1) → Fin p → ℝ} (hR : GroupsRanked X) : ∀ η ∈ {η : Fin (p + 2) → ℝ | 0 < η 1}, groupAftLik L X D η = gLik L D ((groupChange hR).ψ η) - 0 := fun η hη => by
  have h1 : 0 < η 1 := hη
  rw [sub_zero]
  refine Finset.sum_congr rfl fun i _ => ?_
  have r : (groupChange hR).ψ η (D i).g.succ = exp (coefs η ⬝ᵥ X (D i).g) / η 1 := by
    show exp (-log (η 1) + coefs η ⬝ᵥ X (D i).g) = _
    rw [exp_add, exp_neg, exp_log h1]; field_simp
  have w : ∀ x, (exp (coefs η ⬝ᵥ X (D i).g) * x - η 0) / η 1 = wOf ((groupChange hR).ψ η) (D i).g x := fun x => by
    rw [wOf, r]; show _ = _ - η 0 / η 1; field_simp
  simp only [withZ, gVal]
  congr 1
  cases hs : (D i).seen <;> simp only [seenChance, aftS, aftf, locS, locf, w, sub_sub_cancel]
  · rename_i x
    have a := L.f_pos (wOf ((groupChange hR).ψ η) (D i).g x)
    rw [r, show ∀ y, exp (coefs η ⬝ᵥ X (D i).g) * (y / η 1) = exp (coefs η ⬝ᵥ X (D i).g) / η 1 * y from fun y => by ring, log_mul (by positivity) a.ne']
    rw [Law.f, log_exp]

/-- **Theorem 8** for the model in its own parameters, in plain words: `NormalAFT`, `LogisticAFT`, `GumbelAFT` and `AFT(GumbelLEV)`, with covariates that only name groups and an exact failure in every group. -/
theorem group_aft_best_iff {X : Fin (p + 1) → Fin p → ℝ} (hR : GroupsRanked X) (hD : ∀ i, (D i).Legal) (hE : EveryExact D) :
    ((¬ ∃ η, IsSummit (groupAftLik L X D) {η | 0 < η 1} η) ↔
      (∃ t : Fin (p + 1) → ℝ, ((∀ g, 0 < t g) ∨ ∀ g, t g < 0) ∧ ∀ i, Explains (t (D i).g) (D i).seen) ∨ ∃ g, ∀ i, (D i).g = g → Explains 0 (D i).seen) ∧
      ∀ η η', IsSummit (groupAftLik L X D) {η | 0 < η 1} η → IsSummit (groupAftLik L X D) {η | 0 < η 1} η' → η = η' :=
  ⟨(not_congr (exists_top_iff (groupChange hR) (group_aft_eq hR))).trans (scaled_best_iff_plain hD hE), fun _ _ h h' => one_top (groupChange hR) (scaled_strictConcave hD hE) (group_aft_eq hR) h h'⟩

/-- **Theorem 8**: a climb gets to it from any start. -/
theorem group_aft_climb {X : Fin (p + 1) → Fin p → ℝ} (hR : GroupsRanked X) (hD : ∀ i, (D i).Legal) (hE : EveryExact D) {ηs : Fin (p + 2) → ℝ} (htop : IsSummit (groupAftLik L X D) {η | 0 < η 1} ηs) {G : (Fin (p + 2) → ℝ) → Fin (p + 2) → ℝ}
    (hG : ∀ η ∈ {η : Fin (p + 2) → ℝ | 0 < η 1}, HasFDerivAt (groupAftLik L X D) (dotMap (G η)) η) {lo hi : ℝ} (hlo : 0 < lo) {x : ℕ → Fin (p + 2) → ℝ} (h0 : 0 < x 0 1) (hc : IsClimb (groupAftLik L X D) G {η | 0 < η 1} lo hi x) : Tendsto x atTop (𝓝 ηs) :=
  concave_climb (groupChange hR) (scaled_strictConcave hD hE) (gLik_smooth hD) (group_aft_eq hR) hG hlo h0
    (scaled_compact hD hE ((scaled_best_iff hD hE).1.1 ((exists_top_iff (groupChange hR) (group_aft_eq hR)).1 ⟨_, htop⟩)) _) htop hc

/-- **The ceiling of Part 1** holds here too: if the slopes in `(m, r)` at some places mix to 0, the mix of the tangents is above the model's likelihood at all its parameters. -/
theorem group_aft_ceiling {X : Fin (p + 1) → Fin p → ℝ} (hR : GroupsRanked X) (hD : ∀ i, (D i).Legal) (hE : EveryExact D) {J : Type*} [Fintype J] {θs g : J → Fin (p + 2) → ℝ} {c : J → ℝ} (h0 : ∀ j, θs j ∈ Right p) (hg : ∀ j, HasFDerivAt (gLik L D) (dotMap (g j)) (θs j))
    (hc : ∀ j, 0 ≤ c j) (h1 : ∑ j, c j = 1) (hz : ∑ j, c j • g j = 0) {η : Fin (p + 2) → ℝ} (hη : 0 < η 1) : groupAftLik L X D η ≤ ∑ j, c j * (gLik L D (θs j) - g j ⬝ᵥ θs j) := by
  rw [group_aft_eq hR η hη, sub_zero]
  exact concave_ceiling (scaled_strictConcave hD hE).concaveOn h0 hg hc h1 hz ((groupChange hR).into η hη).1

/-- The four laws as SurPyval has them. -/
theorem group_aft_laws (mu : ℝ) {sigma : ℝ} (hs : 0 < sigma) :
    (locS minLaw mu sigma = guSurv mu sigma ∧ locf minLaw mu sigma = guDens mu sigma) ∧
      (locS logisticLaw mu sigma = (fun x => 1 - LS.logisF mu sigma x) ∧ locf logisticLaw mu sigma = LS.logisDens mu sigma) ∧
        (locS normalLaw mu sigma = (fun x => 1 - area ((x - mu) / sigma) / allArea) ∧ locf normalLaw mu sigma = fun x => bell ((x - mu) / sigma) / (sigma * allArea)) ∧
          (locS maxLaw mu sigma = (fun x => 1 - exp (-exp (-((x - mu) / sigma)))) ∧ locf maxLaw mu sigma = fun x => 1 / sigma * exp (-((x - mu) / sigma) - exp (-((x - mu) / sigma)))) := by
  have p0 : 0 < allArea := (area_pos 0).trans (area_lt_all 0)
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_, ?_⟩ <;> funext x
  · simp [locS, minLaw, guSurv]
  · simp only [locf, Law.f, minLaw, guDens]; ring
  · simp [locS, logisticLaw, LS.logisF]
  · simp only [locf, Law.f, logisticLaw, LS.logisDens]
    generalize (x - mu) / sigma = w
    have q : 0 < 1 + exp w := by positivity
    rw [exp_sub, two_mul, exp_add (log _), exp_log q, exp_neg]
    have := exp_pos w; field_simp; ring
  · simp [locS, normalLaw]
  · simp only [locf, Law.f, normalLaw]; rw [exp_sub, exp_log p0, bell]; field_simp
  · simp [locS, maxLaw]
  · simp only [locf, Law.f, maxLaw]; ring

end Surpyval.RegressionsScaled

#print axioms Surpyval.RegressionsScaled.scaled_strictConcave
#print axioms Surpyval.RegressionsScaled.scaled_best_iff
#print axioms Surpyval.RegressionsScaled.scaled_best_iff_plain
#print axioms Surpyval.RegressionsScaled.group_aft_eq
#print axioms Surpyval.RegressionsScaled.group_aft_best_iff
#print axioms Surpyval.RegressionsScaled.group_aft_climb
#print axioms Surpyval.RegressionsScaled.group_aft_ceiling
#print axioms Surpyval.RegressionsScaled.group_aft_laws
