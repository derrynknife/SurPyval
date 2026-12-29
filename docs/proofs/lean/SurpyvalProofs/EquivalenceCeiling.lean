import Mathlib
import SurpyvalProofs.DirectSpacingsRows

/-!
# One ceiling at every value of the free number

`docs/proofs/equivalence_ageing.rst`, Theorem 11 and its variant for a pair of lines. The free number `q` (`k` of two clocks, or the number of a rate of ageing) turns each reading into an age;
`y q` is the log of that age. The life is any law of `DirectSpacingsLaw.lean`: that of the log age of a Weibull, a LogNormal or a LogLogistic is one.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceCeiling

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsRows

/-- What is known of a unit, by the logs of its ages, which depend on the free number. -/
inductive Row where
  /-- it failed at this age -/
  | failedAt (y : ℝ → ℝ)
  /-- it was found failed at this age -/
  | failedBy (y : ℝ → ℝ)
  /-- it was still running at this age -/
  | running (y : ℝ → ℝ)
  /-- it failed between these two -/
  | failedBetween (y₁ y₂ : ℝ → ℝ)

variable (K : Law)

/-- What a row adds, by the places `z = a + γ x + β y` of its ages (for one age the second is not looked at). -/
noncomputable def Row.term (z : ℝ × ℝ) : Row → ℝ
  | .failedAt _ => K.h z.1
  | .failedBy _ => log (K.F z.1)
  | .running _ => log (K.S z.1)
  | .failedBetween _ _ => log (K.F z.2 - K.F z.1)

/-- Its slopes by the two places. -/
noncomputable def Row.slope (z : ℝ × ℝ) : Row → ℝ × ℝ
  | .failedAt _ => (K.h1 z.1, 0)
  | .failedBy _ => (K.phi z.1 / K.F z.1, 0)
  | .running _ => (-K.phi z.1 / K.S z.1, 0)
  | .failedBetween _ _ => (-K.phi z.1 / (K.F z.2 - K.F z.1), K.phi z.2 / (K.F z.2 - K.F z.1))

/-- The logs of its two ages (for one age, that age twice). -/
def Row.logs (q : ℝ) : Row → ℝ × ℝ
  | .failedAt y => (y q, y q)
  | .failedBy y => (y q, y q)
  | .running y => (y q, y q)
  | .failedBetween y₁ y₂ => (y₁ q, y₂ q)

/-- A failure at a known age. -/
def Row.exact : Row → ℝ
  | .failedAt _ => 1
  | _ => 0

/-- Between two ages the first is before the second. -/
def Row.Legal (q : ℝ) : Row → Prop
  | .failedBetween y₁ y₂ => y₁ q < y₂ q
  | _ => True

variable {K}

/-- A function that bends down at every place is not above its tangent. -/
lemma below_tangent {f f' : ℝ → ℝ} (h1 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt f (f' t) t)
    (h2 : ∀ t ∈ Icc (0 : ℝ) 1, ∃ c ≤ 0, Bent (fun s => f (t + s)) c)
    (h3 : ∀ t ∈ Icc (0 : ℝ) 1, ∀ᶠ s in 𝓝 0, HasDerivAt f (f' (t + s)) (t + s)) : f 1 ≤ f 0 + f' 0 := by
  have d2 : ∀ t ∈ Icc (0 : ℝ) 1, ∃ c ≤ 0, HasDerivAt f' c t := fun t ht => by
    obtain ⟨c, hc, g', g1, g2⟩ := h2 t ht
    refine ⟨c, hc, ?_⟩
    have hs : ∀ s : ℝ, HasDerivAt (fun s => t + s) 1 s := fun s => (hasDerivAt_id s).const_add t
    have e : g' =ᶠ[𝓝 0] fun s => f' (t + s) := by
      filter_upwards [g1, h3 t ht] with s a1 a2
      exact a1.unique (by simpa [Function.comp_def] using a2.comp s (hs s))
    have h4 : HasDerivAt (fun s => f' (t + s)) c 0 := g2.congr_of_eventuallyEq e.symm
    have hb : HasDerivAt (fun x => x - t) 1 t := (hasDerivAt_id t).sub_const t
    have h5 := HasDerivAt.comp (h₂ := fun s => f' (t + s)) t (by simpa using h4) hb
    simpa [Function.comp_def] using h5
  have anti : AntitoneOn f' (Icc 0 1) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc 0 1) (fun t ht => ?_) (fun t ht => ?_) fun t ht => ?_
    · obtain ⟨c, _, h⟩ := d2 t ht; exact h.continuousAt.continuousWithinAt
    · obtain ⟨c, _, h⟩ := d2 t (interior_subset ht); exact h.differentiableAt.differentiableWithinAt
    · obtain ⟨c, hc, h⟩ := d2 t (interior_subset ht); rw [h.deriv]; exact hc
  have hg : AntitoneOn (fun t => f t - f' 0 * t) (Icc 0 1) := by
    have hd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t => f t - f' 0 * t) (f' t - f' 0) t := fun t ht =>
      ((h1 t ht).sub ((hasDerivAt_id t).const_mul (f' 0))).congr_deriv (by simp)
    refine antitoneOn_of_deriv_nonpos (convex_Icc 0 1) (fun t ht => (hd t ht).continuousAt.continuousWithinAt)
      (fun t ht => (hd t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
    rw [(hd t (interior_subset ht)).deriv]
    exact sub_nonpos.2 (anti ⟨le_rfl, zero_le_one⟩ (interior_subset ht) (interior_subset ht).1)
  have := hg ⟨le_rfl, zero_le_one⟩ ⟨zero_le_one, le_rfl⟩ zero_le_one
  simp only [mul_one, mul_zero, sub_zero] at this
  linarith

lemma line_at (c c' t : ℝ) : HasDerivAt (fun t => c + t * c') c' t := by
  simpa using ((hasDerivAt_id t).mul_const c').const_add c

/-- **Lemma 1** of the first page, as it is used here: what a row adds is not above its tangent, in its one place or its two. -/
lemma term_le (r : Row) {z z0 : ℝ × ℝ} (h0 : ∀ y₁ y₂, r = .failedBetween y₁ y₂ → z0.1 < z0.2) (h : ∀ y₁ y₂, r = .failedBetween y₁ y₂ → z.1 < z.2) :
    r.term K z ≤ r.term K z0 + (r.slope K z0).1 * (z.1 - z0.1) + (r.slope K z0).2 * (z.2 - z0.2) := by
  cases r with
  | failedAt y => simpa [Row.term, Row.slope] using K.tangent z0.1 z.1
  | failedBy y =>
    set p := z.1 - z0.1 with hp
    have hF : ∀ t, HasDerivAt (fun t => log (K.F (z0.1 + t * p))) (K.phi (z0.1 + t * p) * p / K.F (z0.1 + t * p)) t := fun t =>
      ((K.hasDerivAt_F _).comp t (line_at z0.1 p t)).log (K.F_pos _).ne'
    have := below_tangent (f := fun t => log (K.F (z0.1 + t * p))) (f' := fun t => K.phi (z0.1 + t * p) * p / K.F (z0.1 + t * p))
      (fun t _ => hF t) (fun t _ => by
        by_cases h : p = 0
        · exact ⟨0, le_rfl, by simpa [h] using bent_const _⟩
        · obtain ⟨h1, h2⟩ := K.left_second_slope (q := z0.1 + t * p) (q' := p)
          refine ⟨_, (h2 h).le, ?_⟩
          have e : (fun s => log (K.F (z0.1 + (t + s) * p))) = fun s => log (K.F (z0.1 + t * p + s * p)) := by funext s; congr 2; ring
          rw [e]; exact h1)
      (fun t _ => Eventually.of_forall fun s => hF (t + s))
    simp only [one_mul, zero_mul, add_zero, hp, add_sub_cancel] at this
    simp only [Row.term, Row.slope, zero_mul, add_zero]
    refine this.trans (le_of_eq ?_); ring
  | running y =>
    set p := z.1 - z0.1 with hp
    have hF : ∀ t, HasDerivAt (fun t => log (K.S (z0.1 + t * p))) (-K.phi (z0.1 + t * p) * p / K.S (z0.1 + t * p)) t := fun t =>
      ((K.hasDerivAt_S _).comp t (line_at z0.1 p t)).log (K.S_pos _).ne'
    have := below_tangent (f := fun t => log (K.S (z0.1 + t * p))) (f' := fun t => -K.phi (z0.1 + t * p) * p / K.S (z0.1 + t * p))
      (fun t _ => hF t) (fun t _ => by
        by_cases h : p = 0
        · exact ⟨0, le_rfl, by simpa [h] using bent_const _⟩
        · obtain ⟨h1, h2⟩ := K.right_second_slope (p := z0.1 + t * p) (p' := p)
          refine ⟨_, (h2 h).le, ?_⟩
          have e : (fun s => log (K.S (z0.1 + (t + s) * p))) = fun s => log (K.S (z0.1 + t * p + s * p)) := by funext s; congr 2; ring
          rw [e]; exact h1)
      (fun t _ => Eventually.of_forall fun s => hF (t + s))
    simp only [one_mul, zero_mul, add_zero, hp, add_sub_cancel] at this
    simp only [Row.term, Row.slope, zero_mul, add_zero]
    refine this.trans (le_of_eq ?_); ring
  | failedBetween y₁ y₂ =>
    have l0 := h0 _ _ rfl
    have l1 := h _ _ rfl
    set p := z.1 - z0.1 with hp
    set q := z.2 - z0.2 with hq
    have lt : ∀ t ∈ Icc (0 : ℝ) 1, z0.1 + t * p < z0.2 + t * q := fun t ht => by
      have e1 : z0.1 + t * p = (1 - t) * z0.1 + t * z.1 := by rw [hp]; ring
      have e2 : z0.2 + t * q = (1 - t) * z0.2 + t * z.2 := by rw [hq]; ring
      rw [e1, e2]
      rcases ht.1.eq_or_lt with h | h
      · rw [← h]; linarith
      · have := mul_lt_mul_of_pos_left l1 h
        have := mul_le_mul_of_nonneg_left l0.le (sub_nonneg.2 ht.2)
        linarith
    have near : ∀ t ∈ Icc (0 : ℝ) 1, ∀ᶠ s in 𝓝 0, z0.1 + (t + s) * p < z0.2 + (t + s) * q := fun t ht => by
      have c1 : ContinuousAt (fun s : ℝ => z0.1 + (t + s) * p) 0 := by fun_prop
      have c2 : ContinuousAt (fun s : ℝ => z0.2 + (t + s) * q) 0 := by fun_prop
      exact c1.eventually_lt c2 (by simpa using lt t ht)
    have hF : ∀ t, z0.1 + t * p < z0.2 + t * q → HasDerivAt (fun t => log (K.F (z0.2 + t * q) - K.F (z0.1 + t * p)))
        ((K.phi (z0.2 + t * q) * q - K.phi (z0.1 + t * p) * p) / (K.F (z0.2 + t * q) - K.F (z0.1 + t * p))) t := fun t ht =>
      (((K.hasDerivAt_F _).comp t (line_at z0.2 q t)).sub ((K.hasDerivAt_F _).comp t (line_at z0.1 p t))).log (K.range_pos ht).ne'
    have := below_tangent (f := fun t => log (K.F (z0.2 + t * q) - K.F (z0.1 + t * p)))
      (f' := fun t => (K.phi (z0.2 + t * q) * q - K.phi (z0.1 + t * p) * p) / (K.F (z0.2 + t * q) - K.F (z0.1 + t * p)))
      (fun t ht => hF t (lt t ht)) (fun t ht => by
        by_cases h : p = 0 ∧ q = 0
        · exact ⟨0, le_rfl, by simpa [h.1, h.2] using bent_const _⟩
        · obtain ⟨h1, h2⟩ := K.range_second_slope (p' := p) (q' := q) (lt t ht)
          refine ⟨_, (h2 h).le, ?_⟩
          have e : (fun s => log (K.F (z0.2 + (t + s) * q) - K.F (z0.1 + (t + s) * p))) =
              fun s => log (∫ w in (z0.1 + t * p + s * p)..(z0.2 + t * q + s * q), K.phi w) := by
            funext s
            rw [← intervalIntegral.integral_Iic_sub_Iic K.integrable_phi.integrableOn K.integrable_phi.integrableOn]
            simp only [Law.F]; ring_nf
          rw [e]; exact h1)
      (fun t ht => (near t ht).mono fun s hs => hF (t + s) hs)
    simp only [one_mul, zero_mul, add_zero, hp, hq, add_sub_cancel] at this
    simp only [Row.term, Row.slope]
    refine this.trans (le_of_eq ?_); ring

/-! ## The model -/

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- The places of a row's ages at the parameters `(a, γ, β)` and the number `q`: `a + γ x + β y`. -/
def Row.places (r : Row) (x : Fin p → ℝ) (a : ℝ) (g : Fin p → ℝ) (b q : ℝ) : ℝ × ℝ :=
  (a + ∑ j, g j * x j + b * (r.logs q).1, a + ∑ j, g j * x j + b * (r.logs q).2)

/-- The log-likelihood: rows `r i` with the weights `n i` and the covariates `x i`, and a known term `C` of the free number. (By Lemma 1 of the page a
failure adds `log β` and the log density at its place.) -/
noncomputable def ell (K : Law) (n : ι → ℝ) (r : ι → Row) (x : ι → Fin p → ℝ) (C : ℝ → ℝ) (a : ℝ) (g : Fin p → ℝ) (b q : ℝ) : ℝ :=
  ∑ i, n i * ((r i).exact * log b + (r i).term K ((r i).places (x i) a g b q)) + C q

/-- The weight of the failures at known ages. -/
def failures (n : ι → ℝ) (r : ι → Row) : ℝ := ∑ i, n i * (r i).exact

/-- `S q`, minus the slopes times the log ages. -/
def slopeSum (n : ι → ℝ) (r : ι → Row) (rho : ι → ℝ × ℝ) (q : ℝ) : ℝ :=
  -∑ i, n i * ((rho i).1 * ((r i).logs q).1 + (rho i).2 * ((r i).logs q).2)

variable {n : ι → ℝ} {r : ι → Row} {x : ι → Fin p → ℝ} {C : ℝ → ℝ}

/-- The most over the shape of one line and the log. -/
lemma best_shape {N S b : ℝ} (hN : 0 ≤ N) (hS : 0 < S) (hb : 0 < b) : N * log b - b * S ≤ N * log (N / S) - N := by
  rcases hN.eq_or_lt with rfl | h
  · simp only [zero_mul, zero_sub, sub_zero]
    exact neg_nonpos.2 (by positivity)
  · have h1 : log (b * S / N) ≤ b * S / N - 1 := log_le_sub_one_of_pos (by positivity)
    have h2 : log b = log (b * S / N) + log (N / S) := by
      rw [← log_mul (by positivity) (by positivity)]; congr 1; field_simp
    rw [h2, mul_add]
    have h3 := mul_le_mul_of_nonneg_left h1 h.le
    have h4 : N * (b * S / N - 1) = b * S - N := by field_simp
    linarith

/-- **Theorem 11** of equivalence_ageing.rst (one ceiling at every `q`). Take any parameters `(a₀, γ₀, β₀, q₀)` and the slopes of the terms there, and suppose that by their weights the slopes, and the slopes
times each covariate, have the sum 0. Then for all parameters the log-likelihood is at most `B + N log β - β S(q) + C(q)`, and so where `S(q) > 0` at most
`B + N log (N / S(q)) - N + C(q)`. The ages have to be in order at `q₀` and at `q`. -/
theorem equivalence_one_ceiling (hn : ∀ i, 0 ≤ n i) {a0 b0 q0 : ℝ} {g0 : Fin p → ℝ} (hb0 : 0 < b0) (hl0 : ∀ i, (r i).Legal q0)
    (rho : ι → ℝ × ℝ) (hrho : ∀ i, rho i = (r i).slope K ((r i).places (x i) a0 g0 b0 q0))
    (s0 : ∑ i, n i * ((rho i).1 + (rho i).2) = 0) (sx : ∀ j, ∑ i, n i * ((rho i).1 + (rho i).2) * x i j = 0)
    (B : ℝ) (hB : B = ∑ i, n i * ((r i).term K ((r i).places (x i) a0 g0 b0 q0) -
      ((rho i).1 * ((r i).places (x i) a0 g0 b0 q0).1 + (rho i).2 * ((r i).places (x i) a0 g0 b0 q0).2)))
    {a b q : ℝ} {g : Fin p → ℝ} (hb : 0 < b) (hl : ∀ i, (r i).Legal q) :
    ell K n r x C a g b q ≤ B + failures n r * log b - b * slopeSum n r rho q + C q ∧
      (0 < slopeSum n r rho q →
        ell K n r x C a g b q ≤ B + failures n r * log (failures n r / slopeSum n r rho q) - failures n r + C q) := by
  have main : ell K n r x C a g b q ≤ B + failures n r * log b - b * slopeSum n r rho q + C q := by
    have ord : ∀ (i : ι) (b q a : ℝ) (g : Fin p → ℝ), 0 < b → (r i).Legal q →
        ∀ y₁ y₂, r i = .failedBetween y₁ y₂ → ((r i).places (x i) a g b q).1 < ((r i).places (x i) a g b q).2 := by
      intro i b q a g hb hl y₁ y₂ e
      rw [e] at hl ⊢
      have : y₁ q < y₂ q := hl
      simp only [Row.places, Row.logs]
      gcongr
    have each : ∀ i, n i * ((r i).exact * log b + (r i).term K ((r i).places (x i) a g b q)) ≤
        n i * (r i).exact * log b + n i * ((r i).term K ((r i).places (x i) a0 g0 b0 q0) -
          ((rho i).1 * ((r i).places (x i) a0 g0 b0 q0).1 + (rho i).2 * ((r i).places (x i) a0 g0 b0 q0).2)) +
        n i * ((rho i).1 * ((r i).places (x i) a g b q).1 + (rho i).2 * ((r i).places (x i) a g b q).2) := fun i => by
      have h := term_le (K := K) (r i) (ord i b0 q0 a0 g0 hb0 (hl0 i)) (ord i b q a g hb (hl i))
      rw [← hrho i] at h
      have := mul_le_mul_of_nonneg_left h (hn i)
      linarith
    -- the terms in `a` and `γ` cancel
    have cancel : ∑ i, n i * ((rho i).1 * ((r i).places (x i) a g b q).1 + (rho i).2 * ((r i).places (x i) a g b q).2) = -b * slopeSum n r rho q := by
      have e1 : ∀ i, n i * ((rho i).1 * ((r i).places (x i) a g b q).1 + (rho i).2 * ((r i).places (x i) a g b q).2) =
          a * (n i * ((rho i).1 + (rho i).2)) + ∑ j, g j * (n i * ((rho i).1 + (rho i).2) * x i j) +
          b * (n i * ((rho i).1 * ((r i).logs q).1 + (rho i).2 * ((r i).logs q).2)) := fun i => by
        have : ∑ j, g j * (n i * ((rho i).1 + (rho i).2) * x i j) = (n i * ((rho i).1 + (rho i).2)) * ∑ j, g j * x i j := by
          rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
        rw [this]; simp only [Row.places]; ring
      rw [Finset.sum_congr rfl fun i _ => e1 i, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, s0, Finset.sum_comm,
        Finset.sum_congr rfl fun j _ => by rw [← Finset.mul_sum, sx j, mul_zero], ← Finset.mul_sum, slopeSum]
      simp
    have total := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => each i
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, cancel, ← hB] at total
    rw [ell, failures]
    linarith
  refine ⟨main, fun hS => main.trans ?_⟩
  have hN : 0 ≤ failures n r := Finset.sum_nonneg fun i _ => mul_nonneg (hn i) (by cases r i <;> simp [Row.exact])
  have := best_shape hN hS hb
  linarith

/-- The variant of equivalence_ageing.rst for no failure at a known age: two such points give two lines in the shape, and with `S₂ > 0` the lower of the two is nowhere above
`B₁ + τ (B₂ - B₁)`, with `τ = S₁⁻ / (S₁⁻ + S₂)`, where `B₂ > B₁`, and nowhere above `B₂` where not. -/
theorem equivalence_pair_of_lines {B1 B2 S1 S2 b : ℝ} (hS : 0 < S2) (hb : 0 < b) :
    (B1 < B2 → min (B1 - b * S1) (B2 - b * S2) ≤ B1 + max (-S1) 0 / (max (-S1) 0 + S2) * (B2 - B1)) ∧
      (B2 ≤ B1 → min (B1 - b * S1) (B2 - b * S2) ≤ B2) := by
  constructor
  · intro h
    set m := max (-S1) 0 with hm
    have m0 : 0 ≤ m := le_max_right _ _
    have hd : 0 < m + S2 := by linarith
    have h1 : B1 - b * S1 ≤ B1 + b * m := by have := mul_le_mul_of_nonneg_left (le_max_left (-S1) 0) hb.le; linarith
    -- where the two lines meet
    set u := min (B1 - b * S1) (B2 - b * S2) with hu
    have u1 : u ≤ B1 + b * m := (min_le_left _ _).trans h1
    have u2 : u ≤ B2 - b * S2 := min_le_right _ _
    have h3 : u * (m + S2) ≤ B1 * S2 + B2 * m := by
      have a1 := mul_le_mul_of_nonneg_right u1 hS.le
      have a2 := mul_le_mul_of_nonneg_right u2 m0
      nlinarith
    have h4 : B1 + m / (m + S2) * (B2 - B1) = (B1 * S2 + B2 * m) / (m + S2) := by field_simp; ring
    rw [h4, le_div_iff₀ hd]; exact h3
  · intro _
    exact (min_le_right _ _).trans (by have := mul_pos hb hS; linarith)

end Surpyval.EquivalenceCeiling

#print axioms Surpyval.EquivalenceCeiling.equivalence_one_ceiling
#print axioms Surpyval.EquivalenceCeiling.equivalence_pair_of_lines
