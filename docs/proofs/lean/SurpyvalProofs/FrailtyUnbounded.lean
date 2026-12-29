import SurpyvalProofs.FrailtyLevels
import SurpyvalProofs.FrailtyStable
import SurpyvalProofs.FrailtyLognormal
import SurpyvalProofs.RecurrentFrailtyUnbounded

/-!
# Shared frailty: data without a highest point

Theorem 4 of `docs/proofs/frailty.rst`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNone Surpyval.FrailtyExists Surpyval.FrailtyLevels
  Surpyval.FrailtyStable

namespace Surpyval.FrailtyUnbounded

set_option linter.unusedSectionVars false

/-- With the variance `T t` at the slope `t`, a group with `n` failures at `x` and a hazard of at most `N exp (t x)`
costs at most `log t` and a number that does not depend on `t`, and that number alone for `n = 0`. -/
def Costs (law : ℝ → Measure ℝ) (T : ℝ → ℝ) : Prop :=
  ∀ (n : ℕ) (x N : ℝ), 0 ≤ x → 1 ≤ N → ∃ C, ∀ t, 2 ≤ t →
    -(if n = 0 then 0 else log t) - C ≤ n * (t * x) + psi (law (T t)) n (N * exp (t * x))

/-- The gamma, `ν = 1 / t`. -/
lemma gamma_costs : Costs gammaLaw fun t => t := by
  intro n x N hx hN
  refine ⟨x + 1 + (n + 1) * log (1 + N), fun t ht => ?_⟩
  have t0 : 0 < t := by linarith
  have lt0 : 0 ≤ log t := log_nonneg (by linarith)
  have lN : 0 ≤ log (1 + N) := log_nonneg (by linarith)
  have htx : 0 ≤ t * x := by positivity
  rw [RecurrentFrailtyUnbounded.recurrent_gamma_adds t0 n (by positivity)]
  have h1 : log (1 + t * (N * exp (t * x))) ≤ log (1 + N) + log t + t * x := by
    rw [← log_exp (t * x), ← log_mul (by positivity) t0.ne', ← log_mul (by positivity) (by positivity), log_exp]
    refine log_le_log (by positivity) ?_
    nlinarith [one_le_exp htx, mul_le_mul (show 1 ≤ t by linarith) (one_le_exp htx) zero_le_one t0.le]
  have h2 : (n + 1 / t) * log (1 + t * (N * exp (t * x))) ≤
      n * (t * x) + n * log t + x + 1 + (n + 1) * log (1 + N) := by
    have i1 : 1 / t ≤ 1 := by rw [div_le_one t0]; linarith
    have i2 : 1 / t * log t ≤ 1 := by
      rw [one_div, inv_mul_le_iff₀ t0]; linarith [log_le_sub_one_of_pos t0]
    calc _ ≤ (n + 1 / t) * (log (1 + N) + log t + t * x) := by gcongr
      _ = n * (t * x) + n * log t + x + 1 / t * log t + (n + 1 / t) * log (1 + N) := by field_simp; ring
      _ ≤ _ := by gcongr
  have h3 : n * log t - (if n = 0 then 0 else log t) ≤ ∑ k ∈ Finset.range n, log (1 + k * t) := by
    rcases n with _ | m
    · simp
    · rw [Finset.sum_range_succ', ite_eq_right (Nat.succ_ne_zero m)]
      simp only [Nat.cast_zero, zero_mul, add_zero, log_one]
      calc ((m + 1 : ℕ) : ℝ) * log t - log t = ∑ _k ∈ Finset.range m, log t := by simp; ring
        _ ≤ _ := Finset.sum_le_sum fun k _ => log_le_log t0 (by
            push_cast; nlinarith [(Nat.cast_nonneg k : (0 : ℝ) ≤ k)])
  linarith

/-- The lognormal, `θ = t ^ 2`. -/
lemma lognormal_costs : Costs lognormalLaw fun t => t ^ 2 := by
  intro n x N hx hN
  have hlN := log_nonneg hN
  obtain ⟨R, hR⟩ : ∃ R, R = log N + x + 2 := ⟨_, rfl⟩
  have hR0 : 0 < R := by linarith
  obtain ⟨c, hc, hc0⟩ : ∃ c, c = exp (-(R + 1) ^ 2 / 2) / √(2 * π) ∧ 0 < c := ⟨_, rfl, by positivity⟩
  refine ⟨if n = 0 then 1 - log c else n * log N + n + 1 - log c, fun t ht => ?_⟩
  have t0 : 0 < t := by linarith
  obtain ⟨l, hl⟩ : ∃ l, l = log N + t * x := ⟨_, rfl⟩
  have hH : N * exp (t * x) = exp l := by rw [hl, exp_add, exp_log (by linarith)]
  have hint : Integrable (fun s => exp (t * s) ^ n * exp (-(exp (t * s) * exp l))) (gaussianReal 0 1) := by
    refine Integrable.mono' (integrable_const ((n.factorial : ℝ) / exp l ^ n)) (by fun_prop) (ae_of_all _ fun s => ?_)
    rw [norm_of_nonneg (by positivity)]
    exact pow_mul_exp_le n (exp_pos _).le (exp_pos _)
  have hmass : mass (lognormalLaw (t ^ 2)) n (N * exp (t * x)) =
      ∫ s, exp (t * s) ^ n * exp (-(exp (t * s) * exp l)) ∂(gaussianReal 0 1) := by
    rw [FrailtyLognormal.mass_lognormal_std (by positivity), sqrt_sq t0.le, hH]
  have hbound : ∀ p q k : ℝ, 0 ≤ k → p ≤ q → -(R + 1) ≤ p → q ≤ R + 1 →
      (∀ s ∈ Icc p q, k ≤ exp (t * s) ^ n * exp (-(exp (t * s) * exp l))) →
      k * (c * (q - p)) ≤ mass (lognormalLaw (t ^ 2)) n (N * exp (t * x)) := by
    intro p q k hk0 hpq hp hq hk
    rw [hmass]
    calc k * (c * (q - p)) ≤ k * (gaussianReal 0 1).real (Icc p q) := by
          rw [hc]; exact mul_le_mul_of_nonneg_left (RecurrentFrailtyUnbounded.gauss_ge hpq hp hq) hk0
      _ = ∫ _s in Icc p q, k ∂(gaussianReal 0 1) := by rw [setIntegral_const, smul_eq_mul, mul_comm]
      _ ≤ ∫ s in Icc p q, exp (t * s) ^ n * exp (-(exp (t * s) * exp l)) ∂(gaussianReal 0 1) :=
          setIntegral_mono_on (by simp) hint.integrableOn measurableSet_Icc hk
      _ ≤ _ := setIntegral_le_integral hint (ae_of_all _ fun s => by positivity)
  have hlR : l ≤ t * (R - 1) := by rw [hl, hR]; nlinarith
  have hl0 : 0 ≤ l := by rw [hl]; positivity
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · have h := hbound (-(R + 1)) (-R) (exp (-1)) (exp_pos _).le (by linarith) le_rfl (by linarith) fun s hs => by
      rw [pow_zero, one_mul, ← exp_add, exp_le_exp, neg_le_neg_iff, exp_le_one_iff]
      nlinarith [mul_le_mul_of_nonneg_left hs.2 t0.le]
    have e : -R - -(R + 1) = 1 := by ring
    rw [e, mul_one] at h
    have h' := log_le_log (by positivity) h
    rw [log_mul (by positivity) hc0.ne', log_exp] at h'
    simp only [psi, ite_true, Nat.cast_zero, zero_mul, zero_add]
    linarith
  · have h := hbound (-(l + 1) / t) (-l / t) (exp (-(n * (l + 1)) - 1)) (exp_pos _).le (by gcongr; linarith)
      (by rw [le_div_iff₀ t0]; nlinarith) (by rw [div_le_iff₀ t0]; nlinarith) fun s hs => by
      have h1 : -(l + 1) ≤ t * s := by have := (div_le_iff₀ t0).1 hs.1; linarith
      have h2 : t * s ≤ -l := by have := (le_div_iff₀ t0).1 hs.2; linarith
      rw [← exp_natCast_mul, ← exp_add, ← exp_add, exp_le_exp]
      have h3 : exp (t * s + l) ≤ 1 := exp_le_one_iff.2 (by linarith)
      have h4 : (n : ℝ) * -(l + 1) ≤ n * (t * s) := by gcongr
      linarith
    have hlen : -l / t - -(l + 1) / t = 1 / t := by field_simp; ring
    rw [hlen] at h
    have h' := log_le_log (by positivity) h
    rw [log_mul (by positivity) (by positivity), log_exp, log_mul hc0.ne' (by positivity), one_div, log_inv] at h'
    rw [ite_eq_right hn.ne', ite_eq_right hn.ne']
    simp only [psi]
    have : (n : ℝ) * l = n * log N + n * (t * x) := by rw [hl]; ring
    linarith

/-- `c_{D, 1}` is at least `α` times a number, for `α ≤ 1 / 2`. -/
lemma coeff_one_ge {α : ℝ} (h0 : 0 ≤ α) (h1 : α ≤ 1 / 2) (D : ℕ) : α * (1 / 2) ^ D ≤ (P α (D + 1)).coeff 1 := by
  induction D with
  | zero => have := coeff_succ α 0 0; norm_num at this ⊢; rw [this]; simp [P, Polynomial.coeff_one]
  | succ D ih =>
    have r := coeff_succ α (D + 1) 0
    rw [coeff_zero, mul_zero, zero_add, zero_add] at r
    rw [r]
    have : (1 : ℝ) / 2 ≤ ((D + 1 : ℕ) : ℝ) - (((0 : ℕ) : ℝ) + 1) * α := by
      push_cast; nlinarith [(Nat.cast_nonneg D : (0 : ℝ) ≤ D)]
    have p : 0 ≤ α * (1 / 2) ^ D := by positivity
    calc α * (1 / 2) ^ (D + 1) = 1 / 2 * (α * (1 / 2) ^ D) := by ring
      _ ≤ (((D + 1 : ℕ) : ℝ) - (((0 : ℕ) : ℝ) + 1) * α) * (P α (D + 1)).coeff 1 :=
          mul_le_mul this ih p (one_half_pos.le.trans this)

/-- The positive stable, `α = 1 / t`. -/
lemma stable_costs {law : ℝ → Measure ℝ} (hl : ∀ θ ∈ Ico (0 : ℝ) 1, IsPositiveStable (1 - θ) (law θ)) :
    Costs law fun t => 1 - 1 / t := by
  intro n x N hx hN
  refine ⟨N * exp x + n * log N + n * log 2, fun t ht => ?_⟩
  have t0 : 0 < t := by linarith
  have a1 : 1 / t ≤ 1 / 2 := one_div_le_one_div_of_le two_pos ht
  have a0 : 0 < 1 / t := by positivity
  have hs := hl (1 - 1 / t) ⟨by linarith, by linarith⟩
  rw [sub_sub_cancel] at hs
  obtain ⟨H, hH⟩ : ∃ H, H = N * exp (t * x) := ⟨_, rfl⟩
  have H0 : 0 < H := by rw [hH]; positivity
  have H1 : 1 ≤ H := by rw [hH]; nlinarith [one_le_exp (show 0 ≤ t * x by positivity)]
  obtain ⟨s, hsd⟩ : ∃ s, s = H ^ (1 / t) := ⟨_, rfl⟩
  have s1 : 1 ≤ s := by rw [hsd]; exact one_le_rpow H1 a0.le
  have s2 : s ≤ N * exp x := by
    rw [hsd, hH, mul_rpow (by linarith) (exp_pos _).le, ← exp_mul]
    have e : t * x * (1 / t) = x := by field_simp
    rw [e]
    have : N ^ (1 / t) ≤ N ^ (1 : ℝ) := rpow_le_rpow_of_exponent_le hN (by linarith)
    rw [rpow_one] at this
    gcongr
  have lH : log H = log N + t * x := by rw [hH, log_mul (by linarith) (exp_pos _).ne', log_exp]
  have lN := log_nonneg hN
  rw [← hH, psi, mass_stable hs n H0, ← hsd]
  rcases n with _ | D
  · simp only [P, pow_zero, inv_one, mul_one, Polynomial.eval_one, log_exp, ite_true, Nat.cast_zero, zero_mul]
    linarith
  · have pge : 1 / t * (1 / 2) ^ (D + 1) ≤ (P (1 / t) (D + 1)).eval s := by
      rw [eval_P]
      have h1 : (P (1 / t) (D + 1)).coeff 1 * s ^ 1 ≤ ∑ j ∈ Finset.range (D + 1 + 1), (P (1 / t) (D + 1)).coeff j * s ^ j :=
        Finset.single_le_sum (f := fun j => (P (1 / t) (D + 1)).coeff j * s ^ j)
          (fun j _ => mul_nonneg (coeff_nonneg a0.le (by linarith) _ _) (by positivity)) (by simp)
      have h2 := coeff_one_ge a0.le a1 D
      have h3 : 1 / t * (1 / 2) ^ (D + 1) ≤ 1 / t * (1 / 2) ^ D := by
        have : (0 : ℝ) < (1 / 2) ^ D := by positivity
        rw [pow_succ]; nlinarith [mul_pos a0 this]
      have h4 : (P (1 / t) (D + 1)).coeff 1 ≤ (P (1 / t) (D + 1)).coeff 1 * s ^ 1 := by
        rw [pow_one]; exact le_mul_of_one_le_right (coeff_nonneg a0.le (by linarith) _ _) s1
      linarith
    have p0 : 0 < 1 / t * (1 / 2 : ℝ) ^ (D + 1) := by positivity
    have lp := log_le_log p0 pge
    rw [log_mul a0.ne' (by positivity), log_pow, one_div, one_div, log_inv, log_inv] at lp
    rw [log_mul (by positivity) (p0.trans_le pge).ne', log_mul (exp_pos _).ne' (by positivity), log_exp, log_inv, log_pow, lH,
      ite_eq_right (Nat.succ_ne_zero D)]
    rw [one_div]
    linarith

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ] {d : Data κ ι γ F}

lemma per_group (y : γ → ℝ) : ∑ f, y (d.group (d.at f)) = ∑ g, d.count g * y g := by
  rw [← Finset.sum_fiberwise (s := Finset.univ) (g := fun f => d.group (d.at f))]
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [Finset.sum_congr rfl (g := fun _ => y g) fun f hf => by rw [(Finset.mem_filter.1 hf).2]]
  simp [Data.count]

/-- Theorem 4 for any law whose spread costs a group no more than that. -/
theorem unbounded_of_costs {e v : κ → ℝ} (he : IsLevel d e) (hv : d.Gathers v)
    (hs : ∀ f, ∃ k, d.shape f = some k ∧ 0 < v k)
    (hm : (Finset.univ.image fun f => d.group (d.at f)).card < Fintype.card F) {law : ℝ → Measure ℝ} {T : ℝ → ℝ}
    (hF : ∀ t, 2 ≤ t → IsFrailty (law (T t))) (hc : Costs law T) (M : ℝ) :
    ∃ φ ∈ d.range, ∃ t, 2 ≤ t ∧ M < d.logLik φ (law (T t)) := by
  -- the levels raised, so that each group is at a place from 0
  obtain ⟨B, hB⟩ : ∃ B, B = ∑ m, |d.y m ⬝ᵥ v| := ⟨_, rfl⟩
  have hBm (m) : |d.y m ⬝ᵥ v| ≤ B := by
    rw [hB]; exact Finset.single_le_sum (f := fun m => |d.y m ⬝ᵥ v|) (fun _ _ => abs_nonneg _) (Finset.mem_univ m)
  have B0 : 0 ≤ B := by rw [hB]; exact Finset.sum_nonneg fun _ _ => abs_nonneg _
  have ya (m) : d.y m ⬝ᵥ (v + B • e) = d.y m ⬝ᵥ v + B := by
    rw [dotProduct_add, dotProduct_smul, he.atom, smul_eq_mul, mul_one]
  have hx : ∀ g, ∃ x, 0 ≤ x ∧ (∀ m, d.group m = g → d.y m ⬝ᵥ (v + B • e) ≤ x) ∧
      ∀ f, d.group (d.at f) = g → d.y (d.at f) ⬝ᵥ (v + B • e) = x := by
    intro g
    by_cases hg : ∃ f, d.group (d.at f) = g
    · obtain ⟨f, rfl⟩ := hg
      refine ⟨d.y (d.at f) ⬝ᵥ (v + B • e), ?_, fun m h => ?_, fun f' h => le_antisymm ?_ ?_⟩
      · rw [ya]; linarith [(abs_le.mp (hBm (d.at f))).1]
      · rw [ya, ya]; linarith [hv.2.2 f m h]
      · rw [ya, ya]; linarith [hv.2.2 f _ h]
      · rw [ya, ya]; linarith [hv.2.2 f' (d.at f) h.symm]
    · push Not at hg
      refine ⟨2 * B, by linarith, fun m _ => ?_, fun f h => absurd h (hg f)⟩
      rw [ya]; linarith [(abs_le.mp (hBm m)).2]
  choose x x0 xm xf using hx
  obtain ⟨N, hN⟩ : ∃ N, N = 1 + ∑ m, exp (d.o m) := ⟨_, rfl⟩
  have N1 : 1 ≤ N := by
    rw [hN]; linarith [Finset.sum_nonneg fun m (_ : m ∈ Finset.univ) => (exp_pos (d.o m)).le]
  choose C hC using fun g => hc (d.count g) (x g) N (x0 g) N1
  choose k hk hk0 using hs
  obtain ⟨L, hL⟩ : ∃ L, L = M + ∑ g, C g - ∑ f, log (v (k f)) := ⟨_, rfl⟩
  obtain ⟨t, ht, htL⟩ : ∃ t : ℝ, 2 ≤ t ∧ L < log t := by
    refine ⟨max 2 (exp (L + 1)), le_max_left _ _, ?_⟩
    calc L < log (exp (L + 1)) := by rw [log_exp]; linarith
      _ ≤ _ := log_le_log (exp_pos _) (le_max_right _ _)
  have t0 : 0 < t := by linarith
  have lt0 : 0 ≤ log t := log_nonneg (by linarith)
  have sh (f) : (t • (v + B • e)) (k f) = t * v (k f) := by
    simp [he.shape (k f) ⟨f, hk f⟩]
  refine ⟨t • (v + B • e), fun j hj => ?_, t, ht, ?_⟩
  · obtain ⟨f, hf⟩ := hj
    have : j = k f := Option.some.inj (hf.symm.trans (hk f))
    rw [this, sh]; exact mul_pos t0 (hk0 f)
  have hμ := hF t ht
  have fail : d.failures (t • (v + B • e)) =
      Fintype.card F * log t + ∑ f, log (v (k f)) + ∑ g, d.count g * (t * x g) := by
    rw [← per_group (d := d) fun g => t * x g, Data.failures]
    have : ∀ f, d.y (d.at f) ⬝ᵥ (t • (v + B • e)) + d.logShape (t • (v + B • e)) f =
        log t + log (v (k f)) + t * x (d.group (d.at f)) := by
      intro f
      rw [dotProduct_smul, xf _ f rfl, smul_eq_mul, Data.logShape, hk f, Option.elim_some, sh, log_mul t0.ne' (hk0 f).ne']
      ring
    simp only [this, Finset.sum_add_distrib]
    simp
  have haz (g) : d.hazard (t • (v + B • e)) g ≤ N * exp (t * x g) := by
    unfold Data.hazard Data.atom
    calc ∑ m with d.group m = g, exp (d.y m ⬝ᵥ (t • (v + B • e)) + d.o m)
        ≤ ∑ m with d.group m = g, exp (d.o m) * exp (t * x g) := by
          refine Finset.sum_le_sum fun m hm => ?_
          rw [← exp_add, dotProduct_smul, smul_eq_mul, add_comm]
          have := mul_le_mul_of_nonneg_left (xm g m (by simpa using hm)) t0.le
          exact exp_le_exp.mpr (by linarith)
      _ = (∑ m with d.group m = g, exp (d.o m)) * exp (t * x g) := by rw [Finset.sum_mul]
      _ ≤ _ := by
          gcongr
          rw [hN]
          have := Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset (fun m => d.group m = g) Finset.univ)
            fun m _ _ => (exp_pos (d.o m)).le
          linarith
  have hpsi (g) : psi (law (T t)) (d.count g) (N * exp (t * x g)) ≤
      psi (law (T t)) (d.count g) (d.hazard (t • (v + B • e)) g) := by
    by_cases hg : ∃ m, d.group m = g
    · obtain ⟨m, rfl⟩ := hg
      exact psi_mono hμ _ (hazard_pos_of_atom d _ m) (haz _)
    · push Not at hg
      have h0 : d.hazard (t • (v + B • e)) g = 0 := by
        unfold Data.hazard; rw [Finset.filter_eq_empty_iff.mpr fun m _ => hg m, Finset.sum_empty]
      have h1 : d.count g = 0 := by
        unfold Data.count; rw [Finset.filter_eq_empty_iff.mpr fun f _ => hg _, Finset.card_empty]
      rw [h0, h1, RecurrentFrailtyUnbounded.psi_zero_zero hμ]
      exact RecurrentFrailtyUnbounded.psi_zero_le hμ (by positivity)
  have groups : ∑ g, (if d.count g = 0 then 0 else log t) =
      ((Finset.univ.image fun f => d.group (d.at f)).card : ℝ) * log t := by
    have : (Finset.univ.image fun f => d.group (d.at f)) = Finset.univ.filter fun g => ¬ d.count g = 0 := by
      ext g; simp [Data.count, Finset.filter_eq_empty_iff]
    rw [this, Finset.sum_ite]; simp
  have card : ((Finset.univ.image fun f => d.group (d.at f)).card : ℝ) + 1 ≤ Fintype.card F := by exact_mod_cast hm
  have total := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => (hC g t ht).trans (add_le_add_right (hpsi g) _)
  rw [Finset.sum_sub_distrib, Finset.sum_neg_distrib, groups, Finset.sum_add_distrib] at total
  rw [Data.logLik, fail]
  have := mul_le_mul_of_nonneg_right card lt0
  linarith

/-- **Theorem 4** of `frailty.rst`. *(No highest point.)* Let the direction `v` be gathering, with a rising shape for
every cause with a failure, and let there be more failures than groups with a failure. Then the likelihood has no
upper limit: for the gamma, the lognormal and the positive stable. -/
theorem frailty_unbounded {e v : κ → ℝ} (he : IsLevel d e) (hv : d.Gathers v)
    (hs : ∀ f, ∃ k, d.shape f = some k ∧ 0 < v k)
    (hm : (Finset.univ.image fun f => d.group (d.at f)).card < Fintype.card F) (M : ℝ) :
    (∃ φ ∈ d.range, ∃ θ, 0 < θ ∧ M < d.logLik φ (gammaLaw θ)) ∧
    (∃ φ ∈ d.range, ∃ θ, 0 < θ ∧ M < d.logLik φ (lognormalLaw θ)) ∧
    ∀ law : ℝ → Measure ℝ, (∀ θ ∈ Ico (0 : ℝ) 1, IsPositiveStable (1 - θ) (law θ)) →
      ∃ φ ∈ d.range, ∃ θ ∈ Ico (0 : ℝ) 1, M < d.logLik φ (law θ) := by
  refine ⟨?_, ?_, fun law hl => ?_⟩
  · obtain ⟨φ, h, t, ht, hM⟩ := unbounded_of_costs he hv hs hm
      (fun t ht => gammaLaw_isFrailty (by linarith)) gamma_costs M
    exact ⟨φ, h, t, by linarith, hM⟩
  · obtain ⟨φ, h, t, ht, hM⟩ := unbounded_of_costs he hv hs hm (fun t _ => lognormalLaw_isFrailty _) lognormal_costs M
    exact ⟨φ, h, t ^ 2, by positivity, hM⟩
  · have mem (t : ℝ) (ht : 2 ≤ t) : 1 - 1 / t ∈ Ico (0 : ℝ) 1 := by
      have : 0 < 1 / t := by positivity
      have : 1 / t ≤ 1 := by rw [div_le_one (by linarith)]; linarith
      constructor <;> linarith
    obtain ⟨φ, h, t, ht, hM⟩ := unbounded_of_costs he hv hs hm (fun t ht => (hl _ (mem t ht)).toIsFrailty)
      (stable_costs hl) M
    exact ⟨φ, h, _, mem t ht, hM⟩

#print axioms frailty_unbounded

end Surpyval.FrailtyUnbounded
