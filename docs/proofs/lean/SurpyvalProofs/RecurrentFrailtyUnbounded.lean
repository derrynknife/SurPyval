import SurpyvalProofs.RecurrentFrailtyData
import SurpyvalProofs.FrailtyEnd
import SurpyvalProofs.FrailtyDerivative

/-!
# Recurrent events with a frailty: data on which the likelihood has no upper bound

Theorem 3 of `recurrent_frailty.rst`, for the gamma and the log-normal frailty, and the first
formula of its Lemma 6: what a cluster adds with a gamma frailty.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions 
open Surpyval.RecurrentFrailtyData

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyUnbounded

/-! ## What a cluster adds with a gamma frailty -/

/-- **Lemma 6, first formula** of recurrent_frailty.rst. What a cluster of `n` events and integrated
intensity `A` adds with a gamma frailty of variance `θ`. -/
theorem recurrent_gamma_adds {θ : ℝ} (hθ : 0 < θ) (n : ℕ) {A : ℝ} (hA : 0 ≤ A) :
    psi (gammaLaw θ) n A =
      ∑ k ∈ Finset.range n, log (1 + k * θ) - (n + 1 / θ) * log (1 + θ * A) := by
  have h1 : 0 < 1 + θ * A := by positivity
  have hr : A * FrailtyGamma.logRatio (θ * A) = log (1 + θ * A) / θ := by
    rw [eq_div_iff hθ.ne', ← FrailtyGamma.logRatio_mul]; ring
  have hp : ∀ k ∈ Finset.range n, (1 + (k : ℝ) * θ) ≠ 0 := fun k _ => by positivity
  rw [psi, FrailtyGamma.mass_gamma_form hθ.le n hA, hr, log_mul, log_mul, log_exp, log_inv, log_pow,
    log_prod hp]
  · ring
  · exact Finset.prod_ne_zero_iff.2 hp
  · positivity
  · exact mul_ne_zero (Finset.prod_ne_zero_iff.2 hp) (by positivity)
  · positivity

/-! ## Laws whose spread pays for a steep intensity -/

/-- The variance `T b` pays for the slope `b`: a cluster of `n` events at `x`, watched up to `x` over
at most `N` windows, adds at least `(n - 1) log b - C`, and at least `-C` for `n = 0`. -/
def Pays (law : ℝ → Measure ℝ) (T : ℝ → ℝ) : Prop :=
  ∀ (n : ℕ) (x N : ℝ), 0 ≤ x → 1 ≤ N → ∃ C, ∀ b, 1 ≤ b →
    ((n - 1 : ℕ) : ℝ) * log b - C ≤ n * (b * x) + psi (law (T b)) n (N * exp (b * x) / b)

lemma gamma_pays : Pays gammaLaw fun b => b := by
  intro n x N hx hN
  refine ⟨x + (n + 1) * log (1 + N), fun b hb => ?_⟩
  have hb0 : 0 < b := by linarith
  have hlogb := log_nonneg hb
  have hlN : 0 ≤ log (1 + N) := log_nonneg (by linarith)
  rw [recurrent_gamma_adds hb0 n (by positivity)]
  have he : b * (N * exp (b * x) / b) = N * exp (b * x) := by field_simp
  rw [he]
  have hbx : 0 ≤ b * x := by positivity
  have h1 : log (1 + N * exp (b * x)) ≤ log (1 + N) + b * x := by
    rw [← log_exp (b * x), ← log_mul (by positivity) (by positivity), log_exp]
    refine log_le_log (by positivity) ?_
    nlinarith [one_le_exp hbx]
  have hinv : 1 / b ≤ 1 := by rw [div_le_one hb0]; exact hb
  have h2 : (n + 1 / b) * log (1 + N * exp (b * x)) ≤ n * (b * x) + x + (n + 1) * log (1 + N) := by
    calc _ ≤ (n + 1 / b) * (log (1 + N) + b * x) := by gcongr
      _ = n * (b * x) + x + (n + 1 / b) * log (1 + N) := by field_simp; ring
      _ ≤ _ := by gcongr
  have h3 : ((n - 1 : ℕ) : ℝ) * log b ≤ ∑ k ∈ Finset.range n, log (1 + k * b) := by
    rcases n with _ | m
    · simp
    · rw [Finset.sum_range_succ', Nat.add_sub_cancel]
      simp only [Nat.cast_zero, zero_mul, add_zero, log_one]
      calc (m : ℝ) * log b = ∑ _k ∈ Finset.range m, log b := by simp
        _ ≤ _ := Finset.sum_le_sum fun k _ => log_le_log hb0 (by
            push_cast; nlinarith [(Nat.cast_nonneg k : (0 : ℝ) ≤ k)])
  linarith

lemma gauss_ge {R p q : ℝ} (hpq : p ≤ q) (hp : -R ≤ p) (hq : q ≤ R) :
    exp (-R ^ 2 / 2) / √(2 * π) * (q - p) ≤ (gaussianReal 0 1).real (Icc p q) := by
  rw [measureReal_def, gaussianReal_apply_eq_integral _ one_ne_zero, ENNReal.toReal_ofReal
    (setIntegral_nonneg measurableSet_Icc fun x _ => gaussianPDFReal_nonneg _ _ _)]
  have hc : ∫ _x in Icc p q, exp (-R ^ 2 / 2) / √(2 * π) = exp (-R ^ 2 / 2) / √(2 * π) * (q - p) := by
    simp [hpq, mul_comm]
  rw [← hc]
  refine setIntegral_mono_on (by simp) (integrable_gaussianPDFReal 0 1).integrableOn
    measurableSet_Icc fun x hx => ?_
  have hx2 : x ^ 2 ≤ R ^ 2 := sq_le_sq' (by linarith [hx.1]) (by linarith [hx.2])
  simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero]
  rw [div_eq_inv_mul]
  gcongr

lemma lognormal_pays : Pays lognormalLaw fun b => b ^ 2 := by
  intro n x N hx hN
  set R := log N + x + 2 with hR
  have hlN := log_nonneg hN
  have hRpos : 0 < R := by positivity
  set c := exp (-R ^ 2 / 2) / √(2 * π) with hc
  have hcpos : 0 < c := by positivity
  set P := (gaussianReal 0 1).real (Icc (-(R + 1)) (-R)) with hP
  have hPpos : 0 < P := by
    refine lt_of_lt_of_le ?_ (gauss_ge (R := R + 1) (by linarith) le_rfl (by linarith))
    have : (0 : ℝ) < -R - -(R + 1) := by linarith
    positivity
  refine ⟨if n = 0 then 1 - log P else n * log N + n + 1 - log c, fun b hb => ?_⟩
  have hb0 : 0 < b := by linarith
  have hlb := log_nonneg hb
  have hlb' : log b ≤ b := (log_le_sub_one_of_pos hb0).trans (by linarith)
  set l := log N + b * x - log b with hl
  have hH : N * exp (b * x) / b = exp l := by
    rw [hl, exp_sub, exp_add, exp_log hb0, exp_log (by linarith)]
  have hsq : √(b ^ 2) = b := sqrt_sq hb0.le
  have hint : Integrable (fun t => exp (b * t) ^ n * exp (-(exp (b * t) * exp l)))
      (gaussianReal 0 1) := by
    refine Integrable.mono' (integrable_const ((n.factorial : ℝ) / exp l ^ n)) (by fun_prop)
      (ae_of_all _ fun t => ?_)
    rw [norm_of_nonneg (by positivity)]
    exact pow_mul_exp_le n (exp_pos _).le (exp_pos _)
  have hmass : mass (lognormalLaw (b ^ 2)) n (N * exp (b * x) / b) =
      ∫ t, exp (b * t) ^ n * exp (-(exp (b * t) * exp l)) ∂(gaussianReal 0 1) := by
    rw [FrailtyLognormal.mass_lognormal_std (by positivity), hsq, hH]
  -- a lower bound from one interval
  have hbound : ∀ p q k : ℝ, (∀ t ∈ Icc p q, k ≤ exp (b * t) ^ n * exp (-(exp (b * t) * exp l))) →
      k * (gaussianReal 0 1).real (Icc p q) ≤ mass (lognormalLaw (b ^ 2)) n (N * exp (b * x) / b) := by
    intro p q k hk
    rw [hmass]
    calc k * (gaussianReal 0 1).real (Icc p q) = ∫ _t in Icc p q, k ∂(gaussianReal 0 1) := by
          rw [setIntegral_const, smul_eq_mul, mul_comm]
      _ ≤ ∫ t in Icc p q, exp (b * t) ^ n * exp (-(exp (b * t) * exp l)) ∂(gaussianReal 0 1) :=
          setIntegral_mono_on (by simp) hint.integrableOn measurableSet_Icc hk
      _ ≤ _ := setIntegral_le_integral hint (ae_of_all _ fun t => by positivity)
  have hlR : l ≤ b * (R - 1) := by
    rw [hl, hR]; nlinarith [mul_nonneg (sub_nonneg.2 hb) hlN]
  have hlR' : -(b * (R - 1)) ≤ l := by
    rw [hl, hR]; nlinarith [mul_nonneg hb0.le hlN, mul_nonneg hb0.le hx]
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · have h := hbound (-(R + 1)) (-R) (exp (-1)) fun t ht => by
      rw [pow_zero, one_mul, ← exp_add, exp_le_exp, neg_le_neg_iff, exp_le_one_iff]
      nlinarith [mul_le_mul_of_nonneg_left ht.2 hb0.le]
    have h' := log_le_log (by positivity) h
    rw [log_mul (by positivity) hPpos.ne', log_exp] at h'
    simp only [psi, ite_true, Nat.cast_zero, zero_mul, zero_add, Nat.zero_sub]
    linarith
  · have h := hbound (-(l + 1) / b) (-l / b) (exp (-(n * (l + 1)) - 1)) fun t ht => by
      have h1 : -(l + 1) ≤ b * t := by have := (div_le_iff₀ hb0).1 ht.1; linarith
      have h2 : b * t ≤ -l := by have := (le_div_iff₀ hb0).1 ht.2; linarith
      rw [← exp_natCast_mul, ← exp_add, ← exp_add, exp_le_exp]
      have h3 : exp (b * t + l) ≤ 1 := exp_le_one_iff.2 (by linarith)
      have h4 : (n : ℝ) * -(l + 1) ≤ n * (b * t) := by gcongr
      linarith
    have hg := gauss_ge (R := R) (p := -(l + 1) / b) (q := -l / b) (by gcongr; linarith)
      (by rw [le_div_iff₀ hb0]; nlinarith) (by rw [div_le_iff₀ hb0]; nlinarith)
    have hlen : -l / b - -(l + 1) / b = 1 / b := by field_simp; ring
    rw [hlen] at hg
    have h2 : exp (-(n * (l + 1)) - 1) * (c * (1 / b)) ≤
        mass (lognormalLaw (b ^ 2)) n (N * exp (b * x) / b) := le_trans (by gcongr) h
    have h' := log_le_log (by positivity) h2
    rw [log_mul (by positivity) (by positivity), log_exp, log_mul hcpos.ne' (by positivity), one_div,
      log_inv] at h'
    rw [ite_eq_right hn.ne', Nat.cast_sub hn, Nat.cast_one]
    simp only [psi]
    have : (n : ℝ) * l = n * log N + n * (b * x) - n * log b := by rw [hl]; ring
    linarith

/-! ## Theorem 3 -/

variable {E ι γ F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ] (d : Watch E ι γ F)

/-- Every event is at the last `v` that was watched in its own cluster. -/
def AtEnd (d : Watch E ι γ F) : Prop := ∀ f i, d.group i = d.group (d.at f) → d.hi i ≤ d.v f

lemma psi_zero_le {μ : Measure ℝ} (hμ : IsFrailty μ) {H : ℝ} (hH : 0 ≤ H) : psi μ 0 H ≤ 0 := by
  simpa [chi] using FrailtyEnd.chi_zero_le hμ hH

lemma psi_zero_zero {μ : Measure ℝ} (hμ : IsFrailty μ) : psi μ 0 0 = 0 := by
  rw [psi, FrailtyDerivative.mass_one_at_zero hμ, log_one]

lemma sum_count (y : γ → ℝ) : ∑ f, y (d.group (d.at f)) = ∑ g, d.count g * y g := by
  rw [← Finset.sum_fiberwise (s := Finset.univ) (g := fun f => d.group (d.at f))]
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [Finset.sum_congr rfl (g := fun _ => y g) fun f hf => by rw [(Finset.mem_filter.1 hf).2]]
  simp [Watch.count]

/-- There is a point with the slope `b` in every window, which is level at `v₀`: so it is where all
windows are of one process with a level and a slope, or of several such types. -/
def Steep (d : Watch E ι γ F) : Prop :=
  ∀ v₀ b : ℝ, ∃ φ : E, ∀ i, d.slope i φ = b ∧ d.level i φ = -(b * v₀)

lemma lin_steep {v₀ b : ℝ} {φ : E} (h : ∀ i, d.slope i φ = b ∧ d.level i φ = -(b * v₀)) (i : ι) (v : ℝ) :
    d.lin φ i v = b * (v - v₀) := by
  rw [Watch.lin, (h i).1, (h i).2]; ring

lemma piece_steep {v₀ b x : ℝ} {φ : E} (h : ∀ i, d.slope i φ = b ∧ d.level i φ = -(b * v₀)) (hb : 0 < b) (i : ι) (hx : d.hi i ≤ v₀ + x) :
    d.piece φ i ≤ exp (b * x) / b := by
  have hsub : d.stretch i ⊆ Iic (d.hi i) := by
    rcases hl : d.lo i with _ | p
    · rw [stretch_none d hl]
    · rw [stretch_some d hl]; exact Ioc_subset_Iic_self
  have he : (fun v => exp (d.lin φ i v)) = fun v => exp (-(b * v₀)) * exp (b * v) := by
    ext v; rw [lin_steep d h, ← exp_add]; ring_nf
  unfold Watch.piece
  rw [he]
  refine (setIntegral_mono_set ((integrableOn_exp_mul_Iic hb _).const_mul _)
    (ae_of_all _ fun v => by positivity) (ae_of_all _ hsub)).trans ?_
  rw [integral_const_mul, integral_exp_mul_Iic hb, ← mul_div_assoc, ← exp_add]
  gcongr
  nlinarith

theorem unbounded_of_pays (hst : Steep d) (he : AtEnd d) (h2 : ∃ g, 2 ≤ d.count g) {law : ℝ → Measure ℝ} {T : ℝ → ℝ}
    (hF : ∀ θ, 0 ≤ θ → IsFrailty (law θ)) (hT : ∀ b, 1 ≤ b → 0 ≤ T b) (hp : Pays law T) (M : ℝ) :
    ∃ φ ∈ d.range, ∃ θ, 0 ≤ θ ∧ M < d.logLik φ (law θ) := by
  set B := ∑ i, |d.hi i| with hB
  have hhi : ∀ i, |d.hi i| ≤ B := fun i =>
    Finset.single_le_sum (f := fun i => |d.hi i|) (fun i _ => abs_nonneg _) (Finset.mem_univ i)
  set v₀ := -B with hv₀
  -- where each cluster ends
  have hx : ∀ g, ∃ x, 0 ≤ x ∧ (∀ i, d.group i = g → d.hi i ≤ v₀ + x) ∧
      ∀ f, d.group (d.at f) = g → d.v f = v₀ + x := by
    intro g
    by_cases hg : ∃ f, d.group (d.at f) = g
    · obtain ⟨f, rfl⟩ := hg
      have hv : d.v f = d.hi (d.at f) := le_antisymm (d.inside f).1 (he f _ rfl)
      refine ⟨d.v f - v₀, ?_, fun i hi => ?_, fun f' hf' => ?_⟩
      · have := (abs_le.1 (hhi (d.at f))).1; rw [hv, hv₀]; linarith
      · linarith [he f i hi]
      · have h1 := he f (d.at f') hf'
        have h2 := he f' (d.at f) hf'.symm
        have h3 := (d.inside f').1
        linarith
    · push Not at hg
      have hB0 : 0 ≤ B := Finset.sum_nonneg fun i _ => abs_nonneg _
      refine ⟨2 * B, by linarith, fun i _ => ?_, fun f hf => absurd hf (hg f)⟩
      have := (abs_le.1 (hhi i)).2; rw [hv₀]; linarith
  choose x hx0 hxi hxf using hx
  set N : ℝ := Fintype.card ι + 1 with hN
  have hN1 : 1 ≤ N := by rw [hN]; linarith [(Nat.cast_nonneg (Fintype.card ι) : (0:ℝ) ≤ _)]
  choose C hC using fun g => hp (d.count g) (x g) N (hx0 g) hN1
  obtain ⟨g₂, hg₂⟩ := h2
  obtain ⟨b, hb1, hbM⟩ : ∃ b : ℝ, 1 ≤ b ∧ M + ∑ g, C g < log b :=
    ⟨exp (max 0 (M + ∑ g, C g) + 1), one_le_exp (by positivity), by
      rw [log_exp]; linarith [le_max_right 0 (M + ∑ g, C g)]⟩
  have hb0 : 0 < b := by linarith
  have hlb := log_nonneg hb1
  obtain ⟨φ, hφ⟩ := hst v₀ b
  have hr : φ ∈ d.range := fun i _ => by rw [(hφ i).1]; exact hb0
  refine ⟨φ, hr, T b, hT b hb1, ?_⟩
  have hμ := hF (T b) (hT b hb1)
  have hev : d.events φ = ∑ g, d.count g * (b * x g) := by
    rw [← sum_count d fun g => b * x g]
    refine Finset.sum_congr rfl fun f _ => ?_
    rw [lin_steep d hφ, hxf _ f rfl]; ring
  have harea : ∀ g, d.area φ g ≤ N * exp (b * x g) / b := by
    intro g
    calc d.area φ g ≤ ∑ i with d.group i = g, exp (b * x g) / b :=
          Finset.sum_le_sum fun i hi => piece_steep d hφ hb0 i (hxi g i (by simpa using hi))
      _ = (Finset.univ.filter fun i => d.group i = g).card * (exp (b * x g) / b) := by simp
      _ ≤ N * (exp (b * x g) / b) := by
          gcongr
          have : ((Finset.univ.filter fun i => d.group i = g).card : ℝ) ≤ Fintype.card ι := by
            exact_mod_cast Finset.card_le_univ _
          rw [hN]; linarith
      _ = _ := by ring
  have hpsi : ∀ g, psi (law (T b)) (d.count g) (N * exp (b * x g) / b) ≤
      psi (law (T b)) (d.count g) (d.area φ g) := by
    intro g
    rcases area_pos_or d g with h | ⟨h0, h⟩
    · exact FrailtyNone.psi_mono hμ _ (h _ hr) (harea g)
    · rw [h, h0, psi_zero_zero hμ]; exact psi_zero_le hμ (by positivity)
  have hsum : ∑ g, (((d.count g - 1 : ℕ) : ℝ) * log b - C g) ≤ d.logLik φ (law (T b)) := by
    unfold Watch.logLik
    rw [hev, ← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun g _ => (hC g b hb1).trans (by linarith [hpsi g])
  refine lt_of_lt_of_le ?_ hsum
  rw [Finset.sum_sub_distrib]
  have h1 : log b ≤ ∑ g, ((d.count g - 1 : ℕ) : ℝ) * log b := by
    refine le_trans ?_ (Finset.single_le_sum (f := fun g => ((d.count g - 1 : ℕ) : ℝ) * log b)
      (fun g _ => by positivity) (Finset.mem_univ g₂))
    have : (1 : ℝ) ≤ ((d.count g₂ - 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 1 ≤ d.count g₂ - 1)
    nlinarith
  linarith

section shared

variable {κ : Type*} [Fintype κ] {power : Prop} {z : ι → κ → ℝ} {lo : ι → Option ℝ} {hi : ι → ℝ}
  {group : ι → γ} {«at» : F → ι} {v : F → ℝ} {h₁ : ¬ power → ∀ i, lo i ≠ none}
  {h₂ : ∀ i, ∀ p, lo i = some p → p < hi i}
  {h₃ : ∀ f, v f ≤ hi («at» f) ∧ ∀ p, lo («at» f) = some p → p < v f}

lemma shared_steep : Steep (shared power z lo hi group «at» v h₁ h₂ h₃) :=
  fun v₀ b => ⟨(-(b * v₀), b, 0), fun i => by simp [shared]⟩

/-- **Theorem 3, gamma**, of recurrent_frailty.rst. If every event is at the last `v` watched in its
own cluster and some cluster has two events or more, the likelihood has no upper bound. -/
theorem recurrent_gamma_unbounded (he : AtEnd (shared power z lo hi group «at» v h₁ h₂ h₃))
    (h2 : ∃ g, 2 ≤ (shared power z lo hi group «at» v h₁ h₂ h₃).count g) (M : ℝ) :
    ∃ φ ∈ (shared power z lo hi group «at» v h₁ h₂ h₃).range, ∃ θ, 0 ≤ θ ∧
      M < (shared power z lo hi group «at» v h₁ h₂ h₃).logLik φ (gammaLaw θ) :=
  unbounded_of_pays _ shared_steep he h2 (fun _ h => gammaLaw_isFrailty h) (fun b hb => by linarith)
    gamma_pays M

/-- **Theorem 3, log-normal**, of recurrent_frailty.rst. The same for a log-normal frailty. -/
theorem recurrent_lognormal_unbounded (he : AtEnd (shared power z lo hi group «at» v h₁ h₂ h₃))
    (h2 : ∃ g, 2 ≤ (shared power z lo hi group «at» v h₁ h₂ h₃).count g) (M : ℝ) :
    ∃ φ ∈ (shared power z lo hi group «at» v h₁ h₂ h₃).range, ∃ θ, 0 ≤ θ ∧
      M < (shared power z lo hi group «at» v h₁ h₂ h₃).logLik φ (lognormalLaw θ) :=
  unbounded_of_pays _ shared_steep he h2 (fun θ _ => lognormalLaw_isFrailty θ) (fun b _ => by positivity)
    lognormal_pays M

end shared

end Surpyval.RecurrentFrailtyUnbounded

#print axioms Surpyval.RecurrentFrailtyUnbounded.recurrent_gamma_adds
#print axioms Surpyval.RecurrentFrailtyUnbounded.recurrent_gamma_unbounded
#print axioms Surpyval.RecurrentFrailtyUnbounded.recurrent_lognormal_unbounded
