import SurpyvalProofs.FrailtyInspected
import SurpyvalProofs.FrailtyExists
import SurpyvalProofs.FrailtyLognormal
import SurpyvalProofs.FrailtyInvGaussBest

/-!
# Shared frailty: when there is a best answer, with units inspected

Theorem 16 of `docs/proofs/frailty.rst`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails Surpyval.FrailtyExists Surpyval.FrailtyCeiling
  Surpyval.FrailtyInspected

namespace Surpyval.FrailtyInspectedBest

set_option linter.unusedSectionVars false

variable {κ ι γ : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [DecidableEq γ]

/-! ## The conditions -/

/-- Along `v` a failure stays, no floor rises and no roof falls. (Floors are the atoms of the running
units and those of the first of two looks; roofs those of the look that found the unit failed.) -/
def Keeps (v : κ → ℝ) : Unit κ → Prop
  | .failed y _ => y ⬝ᵥ v = 0
  | .running y _ => y ⬝ᵥ v ≤ 0
  | .between yL _ yR _ => yL ⬝ᵥ v ≤ 0 ∧ 0 ≤ yR ⬝ᵥ v
  | .foundFailed yR _ => 0 ≤ yR ⬝ᵥ v

/-- Along `v` a floor falls or a roof rises. -/
def Moves (v : κ → ℝ) : Unit κ → Prop
  | .failed _ _ => False
  | .running y _ => y ⬝ᵥ v < 0
  | .between yL _ yR _ => yL ⬝ᵥ v < 0 ∨ 0 < yR ⬝ᵥ v
  | .foundFailed yR _ => 0 < yR ⬝ᵥ v

/-- Along `v` no atom of the unit moves. -/
def Still (v : κ → ℝ) : Unit κ → Prop
  | .failed y _ => y ⬝ᵥ v = 0
  | .running y _ => y ⬝ᵥ v = 0
  | .between yL _ yR _ => yL ⬝ᵥ v = 0 ∧ yR ⬝ᵥ v = 0
  | .foundFailed yR _ => yR ⬝ᵥ v = 0

lemma still_of_keeps {v : κ → ℝ} {x : Unit κ} (h : Keeps v x) (h' : ¬ Moves v x) : Still v x := by
  cases x with
  | failed y o => exact h
  | running y o => exact le_antisymm h (not_lt.mp h')
  | between yL oL yR oR =>
    have h' := not_or.mp h'
    exact ⟨le_antisymm h.1 (not_lt.mp h'.1), le_antisymm (not_lt.mp h'.2) h.2⟩
  | foundFailed yR oR => exact le_antisymm (not_lt.mp h') h

/-- The direction `v` *separates*, with units inspected. -/
def Separates (d : Inspected κ ι γ) (v : κ → ℝ) : Prop :=
  (∀ i, Keeps v (d.unit i)) ∧ (∀ k, d.shape = some k → 0 ≤ v k) ∧
    ((∃ i, Moves v (d.unit i)) ∨ ∃ k, d.shape = some k ∧ 0 < v k ∧ ∃ i, (d.unit i).known = 1)

/-- The atoms span the space of the parameters. -/
def Spans (d : Inspected κ ι γ) : Prop := ∀ v : κ → ℝ, (∀ i, Still v (d.unit i)) → v = 0

/-- The two looks at a unit are at ages `L < R`, with the same covariates: for a Weibull the later atom has
the shape's coordinate more by `log R - log L`; for an Exponential the number `o` is more by it. -/
def TwoAges (shape : Option κ) : Unit κ → Prop
  | .between yL oL yR oR => match shape with
      | some k => oR = oL ∧ ∃ c, 0 < c ∧ ∀ φ : κ → ℝ, yR ⬝ᵥ φ = yL ⬝ᵥ φ + c * φ k
      | none => yR = yL ∧ oL < oR
  | _ => True

/-- The looks at every inspected unit are at two ages. -/
def Aged (d : Inspected κ ι γ) : Prop := ∀ i, TwoAges d.shape (d.unit i)

lemma Aged.legal {d : Inspected κ ι γ} (h : Aged d) : d.Legal := by
  intro i
  have hi := h i
  cases hu : d.unit i with
  | failed y o => trivial
  | running y o => trivial
  | foundFailed yR oR => trivial
  | between yL oL yR oR =>
    intro φ hφ
    rw [hu] at hi
    unfold level
    cases hs : d.shape with
    | none => rw [hs] at hi; obtain ⟨rfl, h2⟩ := hi; linarith
    | some k =>
      rw [hs] at hi
      obtain ⟨rfl, c, hc, h2⟩ := hi
      have := hφ k hs
      rw [h2]
      have : 0 < c * φ k := by positivity
      linarith

/-! ## (a) Where a direction separates -/

lemma lik_step {φ v : κ → ℝ} {x : Unit κ} (h : Keeps v x) {u : ℝ} (hu : 0 < u) :
    x.lik φ u ≤ x.lik (φ + v) u ∧ (Moves v x → x.lik φ u < x.lik (φ + v) u) := by
  have e (y : κ → ℝ) (o : ℝ) : level (φ + v) y o = level φ y o + y ⬝ᵥ v := by
    unfold level; rw [dotProduct_add]; ring
  have down {a b : ℝ} (hab : a ≤ b) : exp (-(u * exp b)) ≤ exp (-(u * exp a)) :=
    exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_left (exp_le_exp.mpr hab) hu.le))
  have down' {a b : ℝ} (hab : a < b) : exp (-(u * exp b)) < exp (-(u * exp a)) :=
    exp_lt_exp.mpr (neg_lt_neg (mul_lt_mul_of_pos_left (exp_lt_exp.mpr hab) hu))
  cases x with
  | failed y o =>
    have h : y ⬝ᵥ v = 0 := h
    simp only [Unit.lik, e, h, add_zero]; exact ⟨le_rfl, fun h => h.elim⟩
  | running y o =>
    have h : y ⬝ᵥ v ≤ 0 := h
    simp only [Unit.lik, e]
    exact ⟨down (by linarith), fun h => down' (by have h : y ⬝ᵥ v < 0 := h; linarith)⟩
  | between yL oL yR oR =>
    obtain ⟨h1, h2⟩ : yL ⬝ᵥ v ≤ 0 ∧ 0 ≤ yR ⬝ᵥ v := h
    simp only [Unit.lik, e]
    have a := down (show level φ yL oL + yL ⬝ᵥ v ≤ level φ yL oL by linarith)
    have b := down (show level φ yR oR ≤ level φ yR oR + yR ⬝ᵥ v by linarith)
    refine ⟨by linarith, fun h => ?_⟩
    rcases (show yL ⬝ᵥ v < 0 ∨ 0 < yR ⬝ᵥ v from h) with h | h
    · linarith [down' (show level φ yL oL + yL ⬝ᵥ v < level φ yL oL by linarith)]
    · linarith [down' (show level φ yR oR < level φ yR oR + yR ⬝ᵥ v by linarith)]
  | foundFailed yR oR =>
    have h : 0 ≤ yR ⬝ᵥ v := h
    simp only [Unit.lik, e]
    refine ⟨by linarith [down (show level φ yR oR ≤ level φ yR oR + yR ⬝ᵥ v by linarith)], fun h => ?_⟩
    have h : 0 < yR ⬝ᵥ v := h
    linarith [down' (show level φ yR oR < level φ yR oR + yR ⬝ᵥ v by linarith)]

/-- **Theorem 16 (a)** of `frailty.rst`. With units inspected, if some direction separates, one step
along it is better from any parameters, at every law of the frailty alike: there is no highest point,
over all parameters or at any one `θ`. -/
theorem inspected_none_if_separated {d : Inspected κ ι γ} (hd : d.Legal) {v : κ → ℝ} (hv : Separates d v)
    {φ : κ → ℝ} (hφ : φ ∈ d.range) :
    φ + v ∈ d.range ∧ ∀ μ, IsFrailty μ → d.logLik φ μ < d.logLik (φ + v) μ := by
  obtain ⟨h1, h2, h3⟩ := hv
  have hφv : φ + v ∈ d.range := fun k hk => add_pos_of_pos_of_nonneg (hφ k hk) (h2 k hk)
  refine ⟨hφv, fun μ hμ => ?_⟩
  have L (g) := d.likely hd hφ g
  have L' (g) := d.likely hd hφv g
  have pos (g) : 0 < ∫ u, d.lik φ g u ∂μ := hμ.integral_pos ((L g).integrable hμ) (L g).pos
  have pw (g) (u : ℝ) (hu : 0 < u) : d.lik φ g u ≤ d.lik (φ + v) g u :=
    Finset.prod_le_prod₀ (fun i _ => (Unit.lik_pos (hd i) hφ hu).le) fun i _ => (lik_step (h1 i) hu).1
  have G1 (g) : log (∫ u, d.lik φ g u ∂μ) ≤ log (∫ u, d.lik (φ + v) g u ∂μ) := by
    refine log_le_log (pos g) (integral_mono_ae ((L g).integrable hμ) ((L' g).integrable hμ) ?_)
    filter_upwards [hμ.pos] with u hu using pw g u hu
  have S1 : d.shapes φ ≤ d.shapes (φ + v) := by
    unfold Inspected.shapes
    refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
    cases h : d.shape with
    | none => simp
    | some k => exact log_le_log (hφ k h) (by simpa using h2 k h)
  unfold Inspected.logLik
  rcases h3 with ⟨i, hi⟩ | ⟨k, hk, hkv, i, hi⟩
  · refine add_lt_add_of_le_of_lt S1 (Finset.sum_lt_sum (fun g _ => G1 g) ⟨d.group i, Finset.mem_univ _, ?_⟩)
    refine log_lt_log (pos _) ?_
    rw [← sub_pos, ← integral_sub ((L' _).integrable hμ) ((L _).integrable hμ)]
    refine hμ.integral_pos (((L' _).integrable hμ).sub ((L _).integrable hμ)) fun u hu => ?_
    rw [sub_pos]
    exact Finset.prod_lt_prod₀ (fun i _ => Unit.lik_pos (hd i) hφ hu) (fun i _ => (lik_step (h1 i) hu).1)
      ⟨i, by simp, (lik_step (h1 i) hu).2 hi⟩
  · refine add_lt_add_of_lt_of_le ?_ (Finset.sum_le_sum fun g _ => G1 g)
    have hn : 0 < ∑ i, (d.unit i).known := (show 0 < (d.unit i).known by omega).trans_le
      (Finset.single_le_sum (f := fun i => (d.unit i).known) (fun _ _ => Nat.zero_le _) (Finset.mem_univ i))
    unfold Inspected.shapes
    rw [hk]
    refine mul_lt_mul_of_pos_left (log_lt_log (hφ k hk) (by simpa using hkv)) (by exact_mod_cast hn)

/-! ## (b) Bounds -/

/-- What one unit says of its atoms, by the moments of the law: a number that is large where a failure is
far off, a floor high or a roof low. -/
noncomputable def far (φ : κ → ℝ) : Unit κ → ℝ
  | .failed y o => |level φ y o|
  | .running y o => level φ y o
  | .between yL oL yR oR => max (level φ yL oL) (-level φ yR oR)
  | .foundFailed yR oR => -level φ yR oR

lemma floor_le {c l u : ℝ} (hc : 0 < c) (hc1 : c ≤ 1) (hu : 0 < u) :
    exp (-(u * exp l)) ≤ exp (-(c * l)) * u ^ (-c) := by
  have h := pow_exp_le_down hc hc1 (show 0 < u * exp l by positivity) 0
  rw [pow_zero, one_mul, mul_rpow hu.le (exp_pos l).le, ← exp_mul] at h
  refine h.trans (le_of_eq ?_)
  rw [show l * -c = -(c * l) by ring]; simp; ring

lemma roof_le {c l u : ℝ} (hc : 0 < c) (hc1 : c ≤ 1) (hu : 0 < u) :
    1 - exp (-(u * exp l)) ≤ exp (c * l) * u ^ c := by
  have hz : 0 < u * exp l := by positivity
  have h1 : 1 - exp (-(u * exp l)) ≤ (u * exp l) ^ c := by
    rcases le_total (u * exp l) 1 with h | h
    · have h2 := add_one_le_exp (-(u * exp l))
      have h3 := rpow_le_rpow_of_exponent_ge hz h hc1
      rw [rpow_one] at h3; linarith
    · have := one_le_rpow h hc.le
      linarith [exp_pos (-(u * exp l))]
  refine h1.trans (le_of_eq ?_)
  rw [mul_rpow hu.le (exp_pos l).le, ← exp_mul, mul_comm l]; ring

lemma unit_integral_le {S : Set (κ → ℝ)} {x : Unit κ} (hx : x.Legal S) {φ : κ → ℝ} (hφ : φ ∈ S)
    {μ : Measure ℝ} (hμ : IsFrailty μ) {c B : ℝ} (hc : 0 < c) (hc1 : c ≤ 1) (hB : 1 ≤ B)
    (hm : Moments μ c B) : ∫ u, x.lik φ u ∂μ ≤ 2 * B * exp (-(c * far φ x)) := by
  have hprob := hμ.prob
  have ix : Integrable (x.lik φ) μ :=
    Likely.integrable ⟨(x.lik_continuous φ).measurable, fun u hu => Unit.lik_pos hx hφ hu, 1,
      fun u hu => x.lik_le_one hu⟩ hμ
  have dn {a K : ℝ} (hK : 0 ≤ K) (hK2 : K ≤ 2)
      (h : ∀ u, 0 < u → x.lik φ u ≤ K * (exp (-(c * a)) * u ^ (-c))) :
      ∫ u, x.lik φ u ∂μ ≤ 2 * B * exp (-(c * a)) := by
    calc _ ≤ ∫ u, K * (exp (-(c * a)) * u ^ (-c)) ∂μ := by
          refine integral_mono_ae ix ((hm.down.const_mul _).const_mul _) ?_
          filter_upwards [hμ.pos] with u hu using h u hu
      _ = K * exp (-(c * a)) * ∫ u, u ^ (-c) ∂μ := by rw [integral_const_mul, integral_const_mul]; ring
      _ ≤ K * exp (-(c * a)) * B := mul_le_mul_of_nonneg_left hm.down_le (by positivity)
      _ ≤ 2 * exp (-(c * a)) * B := by gcongr
      _ = _ := by ring
  have up {a K : ℝ} (hK : 0 ≤ K) (hK2 : K ≤ 2) (h : ∀ u, 0 < u → x.lik φ u ≤ K * (exp (c * a) * u ^ c)) :
      ∫ u, x.lik φ u ∂μ ≤ 2 * B * exp (-(c * -a)) := by
    calc _ ≤ ∫ u, K * (exp (c * a) * u ^ c) ∂μ := by
          refine integral_mono_ae ix ((hm.up.const_mul _).const_mul _) ?_
          filter_upwards [hμ.pos] with u hu using h u hu
      _ = K * exp (c * a) * ∫ u, u ^ c ∂μ := by rw [integral_const_mul, integral_const_mul]; ring
      _ ≤ K * exp (c * a) * B := mul_le_mul_of_nonneg_left hm.up_le (by positivity)
      _ ≤ 2 * exp (c * a) * B := by gcongr
      _ = _ := by ring_nf
  cases x with
  | failed y o =>
    have b1 (u : ℝ) (hu : 0 < u) : Unit.lik φ u (.failed y o) ≤ 2 * (exp (-(c * level φ y o)) * u ^ (-c)) := by
      have h := pow_exp_le_down hc hc1 (show 0 < u * exp (level φ y o) by positivity) 1
      rw [pow_one, mul_rpow hu.le (exp_pos _).le, ← exp_mul, show level φ y o * -c = -(c * level φ y o) by ring] at h
      simp only [Unit.lik]
      refine h.trans (le_of_eq ?_); norm_num [Nat.factorial]; ring
    have b2 (u : ℝ) (hu : 0 < u) : Unit.lik φ u (.failed y o) ≤ 2 * (exp (c * level φ y o) * u ^ c) := by
      have h := pow_exp_le_up hc hc1 (show 0 < u * exp (level φ y o) by positivity) le_rfl
      rw [pow_one, mul_rpow hu.le (exp_pos _).le, ← exp_mul, mul_comm (level φ y o)] at h
      simp only [Unit.lik]
      refine h.trans (le_of_eq ?_); norm_num [Nat.factorial]; ring
    show _ ≤ 2 * B * exp (-(c * |level φ y o|))
    rcases abs_cases (level φ y o) with ⟨h, -⟩ | ⟨h, -⟩ <;> rw [h]
    · exact dn (by norm_num) le_rfl b1
    · exact up (by norm_num) le_rfl b2
  | running y o =>
    exact dn (K := 1) (by norm_num) (by norm_num) fun u hu => by
      simp only [Unit.lik, one_mul]; exact floor_le hc hc1 hu
  | between yL oL yR oR =>
    show _ ≤ 2 * B * exp (-(c * max (level φ yL oL) (-level φ yR oR)))
    rcases max_cases (level φ yL oL) (-level φ yR oR) with ⟨h, -⟩ | ⟨h, -⟩ <;> rw [h]
    · exact dn (K := 1) (by norm_num) (by norm_num) fun u hu => by
        simp only [Unit.lik, one_mul]
        linarith [floor_le (l := level φ yL oL) hc hc1 hu, exp_pos (-(u * exp (level φ yR oR)))]
    · exact up (K := 1) (by norm_num) (by norm_num) fun u hu => by
        simp only [Unit.lik, one_mul]
        have : exp (-(u * exp (level φ yL oL))) ≤ 1 := exp_le_one_iff.mpr (by
          have := exp_pos (level φ yL oL); nlinarith)
        linarith [roof_le (l := level φ yR oR) hc hc1 hu]
  | foundFailed yR oR =>
    exact up (K := 1) (by norm_num) (by norm_num) fun u hu => by
      simp only [Unit.lik, one_mul]; exact roof_le hc hc1 hu

/-- A group's likelihood is at most that of any of its units. -/
lemma group_integral_le {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) {μ : Measure ℝ}
    (hμ : IsFrailty μ) (i : ι) : ∫ u, d.lik φ (d.group i) u ∂μ ≤ ∫ u, (d.unit i).lik φ u ∂μ := by
  classical
  have ix : Integrable ((d.unit i).lik φ) μ :=
    Likely.integrable ⟨((d.unit i).lik_continuous φ).measurable, fun u hu => Unit.lik_pos (hd i) hφ hu, 1,
      fun u hu => (d.unit i).lik_le_one hu⟩ hμ
  refine integral_mono_ae ((d.likely hd hφ _).integrable hμ) ix ?_
  filter_upwards [hμ.pos] with u hu
  have hi : i ∈ Finset.univ.filter fun j => d.group j = d.group i := by simp
  unfold Inspected.lik
  rw [← Finset.mul_prod_erase _ _ hi]
  refine mul_le_of_le_one_right (Unit.lik_pos (hd i) hφ hu).le ?_
  exact Finset.prod_le_one₀ (fun j _ => (Unit.lik_pos (hd j) hφ hu).le) fun j _ => (d.unit j).lik_le_one hu

lemma group_log_nonpos {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) {μ : Measure ℝ}
    (hμ : IsFrailty μ) (g : γ) : log (∫ u, d.lik φ g u ∂μ) ≤ 0 := by
  have hprob := hμ.prob
  have L := d.likely hd hφ g
  refine log_nonpos (hμ.integral_pos (L.integrable hμ) L.pos).le ?_
  calc _ ≤ ∫ _, (1 : ℝ) ∂μ := by
        refine integral_mono_ae (L.integrable hμ) (integrable_const _) ?_
        filter_upwards [hμ.pos] with u hu
        exact Finset.prod_le_one₀ (fun j _ => (Unit.lik_pos (hd j) hφ hu).le) fun j _ => (d.unit j).lik_le_one hu
    _ = 1 := by simp

lemma shapes_le {d : Inspected κ ι γ} {φ : κ → ℝ} (hφ : φ ∈ d.range) :
    d.shapes φ ≤ (∑ i, (d.unit i).known : ℕ) * log (1 + ‖φ‖) := by
  unfold Inspected.shapes
  refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
  have hl : 0 ≤ log (1 + ‖φ‖) := log_nonneg (by linarith [norm_nonneg φ])
  cases h : d.shape with
  | none => simpa using hl
  | some k =>
    refine log_le_log (hφ k h) ?_
    have := (le_abs_self _).trans (norm_le_pi_norm φ k); linarith

/-- From a log-likelihood of at least `-M`: no unit is far off by more than the order of the log of the
size of the parameters. -/
lemma far_le {d : Inspected κ ι γ} (hd : d.Legal) {c B : ℝ} (hc : 0 < c) (hc1 : c ≤ 1) (hB : 1 ≤ B) (M : ℝ) :
    ∃ C, 0 ≤ C ∧ ∀ φ ∈ d.range, ∀ μ, IsFrailty μ → Moments μ c B → -M ≤ d.logLik φ μ →
      ∀ i, far φ (d.unit i) ≤ C * (1 + log (1 + ‖φ‖)) := by
  obtain ⟨N, hN⟩ : ∃ N : ℝ, N = (∑ i, (d.unit i).known : ℕ) := ⟨_, rfl⟩
  have hN0 : 0 ≤ N := hN ▸ Nat.cast_nonneg _
  have hlB : 0 ≤ log (2 * B) := log_nonneg (by linarith)
  refine ⟨(log (2 * B) + |M| + N) / c, by positivity, fun φ hφ μ hμ hm h i => ?_⟩
  have hl : 0 ≤ log (1 + ‖φ‖) := log_nonneg (by linarith [norm_nonneg φ])
  have a1 := shapes_le hφ
  rw [← hN] at a1
  have L := d.likely hd hφ (d.group i)
  have a2 : -|M| - N * log (1 + ‖φ‖) ≤ log (∫ u, d.lik φ (d.group i) u ∂μ) := by
    unfold Inspected.logLik at h
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (d.group i))] at h
    have := Finset.sum_nonpos fun g (_ : g ∈ Finset.univ.erase (d.group i)) => group_log_nonpos hd hφ hμ g
    linarith [le_abs_self M]
  have a3 := log_le_log (hμ.integral_pos (L.integrable hμ) L.pos)
    ((group_integral_le hd hφ hμ i).trans (unit_integral_le (hd i) hφ hμ hc hc1 hB hm))
  rw [log_mul (by positivity) (exp_pos _).ne', log_exp] at a3
  rw [div_mul_eq_mul_div, le_div_iff₀ hc]
  have : 0 ≤ (log (2 * B) + |M|) * log (1 + ‖φ‖) := by positivity
  nlinarith

/-- With no direction that separates, parameters with a log-likelihood of at least `-M` are bounded. -/
lemma size_bounded {d : Inspected κ ι γ} (hd : d.Legal) (hs : Spans d) (hn : ∀ v, ¬ Separates d v) {c B : ℝ}
    (hc : 0 < c) (hc1 : c ≤ 1) (hB : 1 ≤ B) (M : ℝ) :
    ∃ R, ∀ φ ∈ d.range, ∀ μ, IsFrailty μ → Moments μ c B → -M ≤ d.logLik φ μ → ‖φ‖ ≤ R := by
  obtain ⟨C, hC0, hC⟩ := far_le hd hc hc1 hB M
  by_contra hcon
  push Not at hcon
  choose φ hφ μ hμ hm hM hR using fun n : ℕ => hcon n
  have hr : Tendsto (fun n => ‖φ n‖) atTop atTop :=
    tendsto_atTop_mono (fun n => (hR n).le) tendsto_natCast_atTop_atTop
  have hpos (n) : 0 < ‖φ n‖ := (Nat.cast_nonneg n).trans_lt (hR n)
  obtain ⟨v, hv, s, hs1, hlim⟩ := (isCompact_sphere (0 : κ → ℝ) 1).tendsto_subseq
    (x := fun n => ‖φ n‖⁻¹ • φ n) (fun n => by simp [norm_smul, (hpos n).ne'])
  have hv0 : v ≠ 0 := by rintro rfl; simp at hv
  have hlog : Tendsto (fun n => C * (1 + log (1 + ‖φ (s n)‖)) / ‖φ (s n)‖) atTop (𝓝 0) :=
    (tendsto_log_ratio C).comp (hr.comp hs1.tendsto_atTop)
  have hlev (y : κ → ℝ) (o : ℝ) : Tendsto (fun n => level (φ (s n)) y o / ‖φ (s n)‖) atTop (𝓝 (y ⬝ᵥ v)) := by
    have h1 : Tendsto (fun n => (y ⬝ᵥ φ (s n)) / ‖φ (s n)‖) atTop (𝓝 (y ⬝ᵥ v)) := by
      refine (((continuous_dot y).tendsto v).comp hlim).congr fun n => ?_
      simp [dotProduct_smul, div_eq_inv_mul]
    have h2 : Tendsto (fun n => o / ‖φ (s n)‖) atTop (𝓝 0) := (hr.comp hs1.tendsto_atTop).const_div_atTop o
    have := h1.add h2
    rw [add_zero] at this
    exact this.congr fun n => by unfold level; rw [add_div]
  have F (i) (n) : far (φ (s n)) (d.unit i) ≤ C * (1 + log (1 + ‖φ (s n)‖)) := hC _ (hφ _) _ (hμ _) (hm _) (hM _) i
  have floor (y : κ → ℝ) (o : ℝ) (h : ∀ n, level (φ (s n)) y o ≤ C * (1 + log (1 + ‖φ (s n)‖))) : y ⬝ᵥ v ≤ 0 :=
    le_of_tendsto_of_tendsto' (hlev y o) hlog fun n => div_le_div_of_nonneg_right (h n) (hpos _).le
  have roof (y : κ → ℝ) (o : ℝ) (h : ∀ n, -level (φ (s n)) y o ≤ C * (1 + log (1 + ‖φ (s n)‖))) : 0 ≤ y ⬝ᵥ v := by
    have h1 := (hlev y o).neg
    have := le_of_tendsto_of_tendsto' h1 hlog fun n => by
      rw [← neg_div]; exact div_le_div_of_nonneg_right (h n) (hpos _).le
    linarith
  have K (i) : Keeps v (d.unit i) := by
    have hi := F i
    cases hu : d.unit i with
    | failed y o =>
      rw [hu] at hi
      exact le_antisymm (floor y o fun n => (le_abs_self _).trans (hi n)) (roof y o fun n => (neg_le_abs _).trans (hi n))
    | running y o => rw [hu] at hi; exact floor y o hi
    | between yL oL yR oR =>
      rw [hu] at hi
      exact ⟨floor yL oL fun n => (le_max_left _ _).trans (hi n), roof yR oR fun n => (le_max_right _ _).trans (hi n)⟩
    | foundFailed yR oR => rw [hu] at hi; exact roof yR oR hi
  have P (k) (hk : d.shape = some k) : 0 ≤ v k := by
    refine ge_of_tendsto' ((tendsto_pi_nhds.mp hlim) k) fun n => ?_
    have := hφ (s n) k hk
    simp only [Function.comp, Pi.smul_apply, smul_eq_mul]; positivity
  refine hn v ⟨K, P, Or.inl ?_⟩
  by_contra h
  push Not at h
  exact hv0 (hs v fun i => still_of_keeps (K i) (h i))

/-- For a Weibull some unit must be a failure or have been inspected with `L > 0`; an Exponential needs
nothing. -/
def SaysShape (d : Inspected κ ι γ) : Prop :=
  d.shape = none ∨ ∃ i, (d.unit i).known = 1 ∨ ∃ yL oL yR oR, d.unit i = .between yL oL yR oR

/-- And their shape is away from 0. -/
lemma shape_bounded {d : Inspected κ ι γ} (ha : Aged d) (hb : SaysShape d) {c B : ℝ} (hc : 0 < c)
    (hc1 : c ≤ 1) (hB : 1 ≤ B) (M R : ℝ) :
    ∃ δ, 0 < δ ∧ ∀ φ ∈ d.range, ‖φ‖ ≤ R → ∀ μ, IsFrailty μ → Moments μ c B → -M ≤ d.logLik φ μ →
      ∀ k, d.shape = some k → δ ≤ φ k := by
  have hd := ha.legal
  rcases hb with h | ⟨i, h⟩
  · exact ⟨1, one_pos, fun φ _ _ μ _ _ _ k hk => by rw [h] at hk; exact absurd hk (by simp)⟩
  by_cases hK : 0 < ∑ i, (d.unit i).known
  · -- a failure
    set N : ℝ := ((∑ i, (d.unit i).known : ℕ) : ℝ)
    have hN : 1 ≤ N := by
      show (1 : ℝ) ≤ ((∑ i, (d.unit i).known : ℕ) : ℝ)
      exact_mod_cast hK
    refine ⟨exp (-|M|), exp_pos _, fun φ hφ _ μ hμ _ hM k hk => ?_⟩
    have a := Finset.sum_nonpos fun g (_ : g ∈ Finset.univ) => group_log_nonpos hd hφ hμ g
    have e : d.shapes φ = N * log (φ k) := by unfold Inspected.shapes; rw [hk]; rfl
    unfold Inspected.logLik at hM
    rw [e] at hM
    refine (le_log_iff_exp_le (hφ k hk)).mp ?_
    have h1 : -|M| ≤ N * log (φ k) := by linarith [le_abs_self M]
    by_contra hlt
    push Not at hlt
    have := abs_nonneg M
    nlinarith
  · -- a unit inspected, and no failure
    have hz : ∑ i, (d.unit i).known = 0 := by omega
    have hz' (i) : (d.unit i).known = 0 := by
      have := Finset.single_le_sum (f := fun i => (d.unit i).known) (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)
      omega
    obtain ⟨yL, oL, yR, oR, hu⟩ : ∃ yL oL yR oR, d.unit i = .between yL oL yR oR := by
      rcases h with h | h
      · rw [hz' i] at h; exact absurd h (by norm_num)
      · exact h
    have hai := ha i
    rw [hu] at hai
    cases hsh : d.shape with
    | none => exact ⟨1, one_pos, fun φ _ _ μ _ _ _ k hk => absurd hk (by simp)⟩
    | some k₀ =>
      rw [hsh] at hai
      obtain ⟨rfl, a, ha0, hdiff⟩ := hai
      have hu' := hu
      -- the hazard between the looks, at most `X (exp (a b) - 1)`
      set X := exp ((∑ k, |yL k|) * |R| + |oR|) with hX
      have hX0 : 0 < X := exp_pos _
      set ε := (exp (-|M|) / B) ^ (1 / c) with hε
      have hε0 : 0 < ε := by positivity
      refine ⟨log (1 + ε / X) / a, by
        have : 0 < log (1 + ε / X) := log_pos (by have : 0 < ε / X := by positivity
                                                  linarith)
        positivity, fun φ hφ hR μ hμ hm hM k hk => ?_⟩
      obtain rfl : k₀ = k := Option.some.inj hk
      have hb := hφ k₀ hsh
      have lL : level φ yL oR ≤ (∑ k, |yL k|) * |R| + |oR| := by
        have h1 := (le_abs_self _).trans (dot_le yL φ)
        have h2 : (∑ k, |yL k|) * ‖φ‖ ≤ (∑ k, |yL k|) * |R| :=
          mul_le_mul_of_nonneg_left (hR.trans (le_abs_self R)) (Finset.sum_nonneg fun _ _ => abs_nonneg _)
        unfold level; linarith [le_abs_self oR]
      set Δ := exp (level φ yR oR) - exp (level φ yL oR) with hΔ
      have lev : level φ yR oR = level φ yL oR + a * φ k₀ := by unfold level; rw [hdiff]; ring
      have hab : 0 < a * φ k₀ := by positivity
      have hΔ0 : 0 < Δ := by rw [hΔ, sub_pos, lev]; exact exp_lt_exp.mpr (by linarith)
      have hΔX : Δ ≤ X * (exp (a * φ k₀) - 1) := by
        have : Δ = exp (level φ yL oR) * (exp (a * φ k₀) - 1) := by rw [hΔ, lev, exp_add]; ring
        rw [this]
        refine mul_le_mul_of_nonneg_right (exp_le_exp.mpr lL) ?_
        linarith [add_one_le_exp (a * φ k₀)]
      have int : ∫ u, (d.unit i).lik φ u ∂μ ≤ B * Δ ^ c := by
        have hx := hd i
        have ix : Integrable ((d.unit i).lik φ) μ :=
          Likely.integrable ⟨((d.unit i).lik_continuous φ).measurable, fun u hu => Unit.lik_pos hx hφ hu, 1,
            fun u hu => (d.unit i).lik_le_one hu⟩ hμ
        calc _ ≤ ∫ u, Δ ^ c * u ^ c ∂μ := by
              refine integral_mono_ae ix (hm.up.const_mul _) ?_
              filter_upwards [hμ.pos] with u hu
              rw [hu']
              simp only [Unit.lik]
              have e1 : exp (-(u * exp (level φ yR oR))) = exp (-(u * exp (level φ yL oR))) * exp (-(u * Δ)) := by
                rw [← exp_add, hΔ]; ring_nf
              have e2 : exp (-(u * exp (level φ yL oR))) ≤ 1 := exp_le_one_iff.mpr (by
                have := exp_pos (level φ yL oR); nlinarith)
              have e3 : 1 - exp (-(u * Δ)) ≤ (u * Δ) ^ c := by
                have := roof_le (l := log Δ) hc hc1 hu
                rw [exp_log hΔ0, mul_comm c, ← rpow_def_of_pos hΔ0] at this
                rw [mul_rpow hu.le hΔ0.le]; linarith
              have e4 : 0 ≤ 1 - exp (-(u * Δ)) := by
                rw [sub_nonneg]; exact exp_le_one_iff.mpr (by nlinarith)
              calc _ = exp (-(u * exp (level φ yL oR))) * (1 - exp (-(u * Δ))) := by rw [e1]; ring
                _ ≤ 1 * (1 - exp (-(u * Δ))) := by gcongr
                _ ≤ (u * Δ) ^ c := by linarith
                _ = _ := by rw [mul_rpow hu.le hΔ0.le]; ring
          _ = Δ ^ c * ∫ u, u ^ c ∂μ := integral_const_mul _ _
          _ ≤ Δ ^ c * B := mul_le_mul_of_nonneg_left hm.up_le (by positivity)
          _ = _ := by ring
      have low : exp (-|M|) ≤ B * Δ ^ c := by
        have L := d.likely hd hφ (d.group i)
        have pos := hμ.integral_pos (L.integrable hμ) L.pos
        refine le_trans ?_ ((group_integral_le hd hφ hμ i).trans int)
        rw [← le_log_iff_exp_le pos]
        have s0 : d.shapes φ = 0 := by unfold Inspected.shapes; rw [hz]; simp
        unfold Inspected.logLik at hM
        rw [s0, zero_add, ← Finset.add_sum_erase _ _ (Finset.mem_univ (d.group i))] at hM
        have := Finset.sum_nonpos fun g (_ : g ∈ Finset.univ.erase (d.group i)) => group_log_nonpos hd hφ hμ g
        linarith [le_abs_self M]
      have hεΔ : ε ≤ Δ := by
        have h1 : exp (-|M|) / B ≤ Δ ^ c := by rw [div_le_iff₀ (by linarith)]; linarith
        have h2 := rpow_le_rpow (by positivity) h1 (show 0 ≤ 1 / c by positivity)
        rwa [← rpow_mul hΔ0.le, mul_one_div_cancel hc.ne', rpow_one] at h2
      rw [div_le_iff₀ ha0, ← log_exp (φ k₀ * a)]
      refine log_le_log (by positivity) ?_
      have h3 : ε / X ≤ exp (a * φ k₀) - 1 := by rw [div_le_iff₀ hX0]; linarith
      rw [mul_comm (φ k₀)]; linarith

/-! ## Continuity: a group's likelihood is a finite sum of exact terms -/

variable {T : Type*} [TopologicalSpace T] {law : T → Measure ℝ} {K : Set T}

lemma level_continuous (y : κ → ℝ) (o : ℝ) : Continuous fun φ : κ → ℝ => level φ y o := by
  unfold level; exact (continuous_dot y).add continuous_const

/-- The product of the likelihoods of some units with an exact term `u ^ D exp (-u H)` is continuous in
the parameters and the law. -/
lemma prod_continuousOn (hF : ∀ t ∈ K, IsFrailty (law t))
    (hc : ∀ D H, 0 < H → ContinuousOn (fun t => mass (law t) D H) K) (l : List (Unit κ)) :
    ∀ (D : ℕ) (H : (κ → ℝ) → ℝ), Continuous H → ((D = 0 ∧ ∀ φ, H φ = 0) ∨ ∀ φ, 0 < H φ) →
      (∀ t ∈ K, ∀ φ, Integrable (fun u => u ^ D * exp (-(u * H φ)) * (l.map fun x => x.lik φ u).prod) (law t)) ∧
      ContinuousOn (fun q : (κ → ℝ) × T => ∫ u, u ^ D * exp (-(u * H q.1)) *
        (l.map fun x => x.lik q.1 u).prod ∂(law q.2)) (univ ×ˢ K) := by
  induction l with
  | nil =>
    intro D H hH h
    simp only [List.map_nil, List.prod_nil, mul_one]
    rcases h with ⟨rfl, h⟩ | h
    · refine ⟨fun t ht φ => (hF t ht).integrable_zero (h φ).ge, ?_⟩
      refine (continuousOn_const (c := (1 : ℝ))).congr fun q hq => ?_
      have := (hF q.2 hq.2).prob
      simp [h]
    · refine ⟨fun t ht φ => (hF t ht).integrable D (h φ), ?_⟩
      exact (mass_continuousOn hF D (hc D)).comp (f := fun q : (κ → ℝ) × T => (q.2, H q.1))
        (continuous_snd.prodMk (hH.comp continuous_fst)).continuousOn fun q hq => ⟨hq.2, h q.1⟩
  | cons x l ih =>
    intro D H hH h
    have nn (φ) : 0 ≤ H φ := by rcases h with ⟨-, h⟩ | h; exacts [(h φ).ge, (h φ).le]
    -- with one more exponential
    have more (D' : ℕ) (y : κ → ℝ) (o : ℝ) := ih D' (fun φ => H φ + exp (level φ y o))
      (hH.add (level_continuous y o).rexp) (Or.inr fun φ => add_pos_of_nonneg_of_pos (nn φ) (exp_pos _))
    simp only [List.map_cons, List.prod_cons]
    cases x with
    | failed y o =>
      obtain ⟨i1, c1⟩ := more (D + 1) y o
      have e (φ : κ → ℝ) (u : ℝ) : u ^ D * exp (-(u * H φ)) *
          (Unit.lik φ u (.failed y o) * (l.map fun x => x.lik φ u).prod) =
          exp (level φ y o) * (u ^ (D + 1) * exp (-(u * (H φ + exp (level φ y o)))) *
            (l.map fun x => x.lik φ u).prod) := by
        rw [mul_add, neg_add, exp_add]; simp only [Unit.lik]; ring
      simp only [e, integral_const_mul]
      exact ⟨fun t ht φ => (i1 t ht φ).const_mul _,
        ((level_continuous y o).comp continuous_fst).rexp.continuousOn.mul c1⟩
    | running y o =>
      obtain ⟨i1, c1⟩ := more D y o
      have e (φ : κ → ℝ) (u : ℝ) : u ^ D * exp (-(u * H φ)) *
          (Unit.lik φ u (.running y o) * (l.map fun x => x.lik φ u).prod) =
          u ^ D * exp (-(u * (H φ + exp (level φ y o)))) * (l.map fun x => x.lik φ u).prod := by
        rw [mul_add, neg_add, exp_add]; simp only [Unit.lik]; ring
      simp only [e]; exact ⟨i1, c1⟩
    | between yL oL yR oR =>
      obtain ⟨i1, c1⟩ := more D yL oL
      obtain ⟨i2, c2⟩ := more D yR oR
      have e (φ : κ → ℝ) (u : ℝ) : u ^ D * exp (-(u * H φ)) *
          (Unit.lik φ u (.between yL oL yR oR) * (l.map fun x => x.lik φ u).prod) =
          u ^ D * exp (-(u * (H φ + exp (level φ yL oL)))) * (l.map fun x => x.lik φ u).prod -
            u ^ D * exp (-(u * (H φ + exp (level φ yR oR)))) * (l.map fun x => x.lik φ u).prod := by
        rw [mul_add, neg_add, exp_add, mul_add, neg_add, exp_add]; simp only [Unit.lik]; ring
      simp only [e]
      exact ⟨fun t ht φ => (i1 t ht φ).sub (i2 t ht φ),
        (c1.sub c2).congr fun q hq => integral_sub (i1 _ hq.2 _) (i2 _ hq.2 _)⟩
    | foundFailed yR oR =>
      obtain ⟨i1, c1⟩ := ih D H hH h
      obtain ⟨i2, c2⟩ := more D yR oR
      have e (φ : κ → ℝ) (u : ℝ) : u ^ D * exp (-(u * H φ)) *
          (Unit.lik φ u (.foundFailed yR oR) * (l.map fun x => x.lik φ u).prod) =
          u ^ D * exp (-(u * H φ)) * (l.map fun x => x.lik φ u).prod -
            u ^ D * exp (-(u * (H φ + exp (level φ yR oR)))) * (l.map fun x => x.lik φ u).prod := by
        rw [mul_add, neg_add, exp_add]; simp only [Unit.lik]; ring
      simp only [e]
      exact ⟨fun t ht φ => (i1 t ht φ).sub (i2 t ht φ),
        (c1.sub c2).congr fun q hq => integral_sub (i1 _ hq.2 _) (i2 _ hq.2 _)⟩

lemma shapes_continuousOn (d : Inspected κ ι γ) : ContinuousOn d.shapes d.range := by
  cases h : d.shape with
  | none =>
    have e : d.shapes = fun _ => 0 := by ext φ; simp [Inspected.shapes, h]
    rw [e]; exact continuousOn_const
  | some k =>
    have e : d.shapes = fun φ => ((∑ i, (d.unit i).known : ℕ) : ℝ) * log (φ k) := by
      ext φ; simp [Inspected.shapes, h]
    rw [e]
    exact continuousOn_const.mul ((continuous_apply k).continuousOn.log fun φ hφ => (hφ k h).ne')

lemma inspected_continuousOn {d : Inspected κ ι γ} (hd : d.Legal) (hF : ∀ t ∈ K, IsFrailty (law t))
    (hc : ∀ D H, 0 < H → ContinuousOn (fun t => mass (law t) D H) K) :
    ContinuousOn (fun q : (κ → ℝ) × T => d.logLik q.1 (law q.2)) (d.range ×ˢ K) := by
  unfold Inspected.logLik
  refine ContinuousOn.add ?_ (continuousOn_finsetSum _ fun g _ => ?_)
  · exact (shapes_continuousOn d).comp continuous_fst.continuousOn fun q hq => hq.1
  · have h := (prod_continuousOn hF hc ((Finset.univ.filter fun i => d.group i = g).toList.map d.unit) 0
      (fun _ => 0) continuous_const (Or.inl ⟨rfl, fun _ => rfl⟩)).2
    have e (φ : κ → ℝ) (u : ℝ) : u ^ 0 * exp (-(u * 0)) *
        (((Finset.univ.filter fun i => d.group i = g).toList.map d.unit).map fun x => x.lik φ u).prod = d.lik φ g u := by
      rw [List.map_map, pow_zero, mul_zero, neg_zero, exp_zero, one_mul, one_mul]
      exact Finset.prod_map_toList _ _
    simp only [e] at h
    refine (h.mono (prod_mono (subset_univ _) le_rfl)).log fun q hq => ?_
    have L := d.likely hd hq.1 g
    exact ((hF q.2 hq.2).integral_pos (L.integrable (hF q.2 hq.2)) L.pos).ne'

/-- **Theorem 16 (b)** of `frailty.rst`, for any compact set `K` of laws with bounded small moments whose
exact terms are continuous in the law. With units inspected, if no direction separates, and for a
Weibull some unit is a failure or was inspected with `L > 0`, there is a best answer over all parameters
and the laws of `K`. -/
theorem inspected_exists_best {d : Inspected κ ι γ} (ha : Aged d) (hb : SaysShape d) (hs : Spans d)
    (hn : ∀ v, ¬ Separates d v) (hK : IsCompact K) (hK0 : K.Nonempty) (hF : ∀ t ∈ K, IsFrailty (law t))
    {c B : ℝ} (hc0 : 0 < c) (hc1 : c ≤ 1) (hB : 1 ≤ B) (hm : ∀ t ∈ K, Moments (law t) c B)
    (hc : ∀ D H, 0 < H → ContinuousOn (fun t => mass (law t) D H) K) :
    ∃ φ ∈ d.range, ∃ t ∈ K, ∀ φ' ∈ d.range, ∀ t' ∈ K, d.logLik φ' (law t') ≤ d.logLik φ (law t) := by
  have hd := ha.legal
  obtain ⟨t₀, ht₀⟩ := hK0
  obtain ⟨φ₀, hφ₀⟩ : ∃ φ₀ : κ → ℝ, ∀ k, φ₀ k = 1 := ⟨fun _ => 1, fun _ => rfl⟩
  have h1 : φ₀ ∈ d.range := fun k _ => by rw [hφ₀]; exact one_pos
  obtain ⟨m, hme⟩ : ∃ m, m = d.logLik φ₀ (law t₀) := ⟨_, rfl⟩
  obtain ⟨R, hR⟩ := size_bounded hd hs hn hc0 hc1 hB (-m)
  obtain ⟨δ, hδ, hD⟩ := shape_bounded ha hb hc0 hc1 hB (-m) R
  obtain ⟨Q, hQe⟩ : ∃ Q : Set (κ → ℝ), ∀ φ, φ ∈ Q ↔ ‖φ‖ ≤ max R 1 ∧
      ∀ k, d.shape = some k → min δ 1 ≤ φ k := ⟨{φ | _}, fun _ => Iff.rfl⟩
  have hQ : IsCompact Q := by
    have : Q = Metric.closedBall 0 (max R 1) ∩ ⋂ k ∈ {k | d.shape = some k}, {φ | min δ 1 ≤ φ k} := by
      ext φ; rw [hQe]; simp
    rw [this]
    exact (isCompact_closedBall _ _).inter_right
      (isClosed_biInter fun k _ => isClosed_le continuous_const (continuous_apply k))
  have hQr : Q ⊆ d.range := fun φ hφ k hk => (lt_min hδ one_pos).trans_le (((hQe φ).mp hφ).2 k hk)
  have h1Q : φ₀ ∈ Q := by
    refine (hQe _).mpr ⟨?_, fun k _ => (hφ₀ k).symm ▸ min_le_right _ _⟩
    refine ((pi_norm_le_iff_of_nonneg zero_le_one).mpr fun k => ?_).trans (le_max_right _ _)
    rw [hφ₀]; simp
  have hcont := (inspected_continuousOn hd hF hc).mono (prod_mono hQr (le_refl K))
  obtain ⟨q, hq, hbest⟩ := (hQ.prod hK).exists_isMaxOn ⟨(φ₀, t₀), h1Q, ht₀⟩ hcont
  have hbb : ∀ φ' ∈ Q, ∀ t' ∈ K, d.logLik φ' (law t') ≤ d.logLik q.1 (law q.2) :=
    fun φ' h t' h' => isMaxOn_iff.mp hbest (φ', t') ⟨h, h'⟩
  refine ⟨q.1, hQr hq.1, q.2, hq.2, fun φ' hφ' t' ht' => ?_⟩
  rcases le_total (d.logLik φ' (law t')) m with h | h
  · rw [hme] at h; exact h.trans (hbb φ₀ h1Q t₀ ht₀)
  · have g1 := hR φ' hφ' _ (hF t' ht') (hm t' ht') (by rw [neg_neg]; exact h)
    have g2 := hD φ' hφ' g1 _ (hF t' ht') (hm t' ht') (by rw [neg_neg]; exact h)
    exact hbb _ ((hQe _).mpr ⟨g1.trans (le_max_left _ _), fun k hk => (min_le_left _ _).trans (g2 k hk)⟩) _ ht'

/-- **Theorem 16 (b)**, the gamma: over each compact set of variances, each range and each one. -/
theorem gamma_inspected_best {d : Inspected κ ι γ} (ha : Aged d) (hb : SaysShape d) (hs : Spans d)
    (hn : ∀ v, ¬ Separates d v) {K : Set ℝ} (hK : IsCompact K) (hK0 : K.Nonempty) (hKp : ∀ θ ∈ K, 0 ≤ θ) :
    ∃ φ ∈ d.range, ∃ θ ∈ K, ∀ φ' ∈ d.range, ∀ θ' ∈ K,
      d.logLik φ' (gammaLaw θ') ≤ d.logLik φ (gammaLaw θ) := by
  obtain ⟨Θ, hΘ⟩ := hK.bddAbove
  obtain ⟨c, B, h1, h2, h3, h⟩ := FrailtyGamma.gamma_moments Θ
  exact inspected_exists_best ha hb hs hn hK hK0 (fun θ hθ => gammaLaw_isFrailty (hKp θ hθ)) h1 h2 h3
    (fun θ hθ => h θ ⟨hKp θ hθ, hΘ hθ⟩) fun D H hH => (FrailtyGamma.gamma_continuousOn D hH).mono hKp

/-- **Theorem 16 (b)**, the lognormal. -/
theorem lognormal_inspected_best {d : Inspected κ ι γ} (ha : Aged d) (hb : SaysShape d) (hs : Spans d)
    (hn : ∀ v, ¬ Separates d v) {K : Set ℝ} (hK : IsCompact K) (hK0 : K.Nonempty) (hKp : ∀ θ ∈ K, 0 ≤ θ) :
    ∃ φ ∈ d.range, ∃ θ ∈ K, ∀ φ' ∈ d.range, ∀ θ' ∈ K,
      d.logLik φ' (lognormalLaw θ') ≤ d.logLik φ (lognormalLaw θ) := by
  obtain ⟨Θ, hΘ⟩ := hK.bddAbove
  obtain ⟨h3, h⟩ := FrailtyLognormal.lognormal_moments Θ
  exact inspected_exists_best ha hb hs hn hK hK0 (fun θ _ => lognormalLaw_isFrailty θ) one_pos le_rfl h3
    (fun θ hθ => h θ ⟨hKp θ hθ, hΘ hθ⟩) fun D H hH => (FrailtyLognormal.lognormal_continuousOn D hH).mono hKp

/-- **Theorem 16 (b)**, the inverse Gaussian. -/
theorem invGauss_inspected_best {d : Inspected κ ι γ} (ha : Aged d) (hb : SaysShape d) (hs : Spans d)
    (hn : ∀ v, ¬ Separates d v) {K : Set ℝ} (hK : IsCompact K) (hK0 : K.Nonempty) (hKp : ∀ θ ∈ K, 0 ≤ θ) :
    ∃ φ ∈ d.range, ∃ θ ∈ K, ∀ φ' ∈ d.range, ∀ θ' ∈ K,
      d.logLik φ' (invGaussLaw θ') ≤ d.logLik φ (invGaussLaw θ) := by
  obtain ⟨Θ, hΘ⟩ := hK.bddAbove
  obtain ⟨h3, h⟩ := FrailtyInvGaussBest.invGauss_moments Θ
  exact inspected_exists_best ha hb hs hn hK hK0
    (fun θ hθ => FrailtyInvGauss.invGaussLaw_isFrailty (hKp θ hθ)) one_pos le_rfl h3
    (fun θ hθ => h θ ⟨hKp θ hθ, hΘ hθ⟩) fun D H hH => (FrailtyInvGaussBest.invGauss_continuousOn D hH).mono hKp

#print axioms inspected_none_if_separated
#print axioms gamma_inspected_best
#print axioms lognormal_inspected_best
#print axioms invGauss_inspected_best

end Surpyval.FrailtyInspectedBest
