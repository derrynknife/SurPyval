import SurpyvalProofs.OffsetsMixturesParts

/-!
# Theorem 12 for the four families of one rate

Exponential, Rayleigh, Geometric and Poisson, as `docs/proofs/offsets_mixtures.rst` has them: a member is its rate `ρ > 0`
(for a Rayleigh `1 / (2 σ²)`, for a Geometric `-log (1 - p)`, for a Poisson the mean). The closed range `[0, ∞]` of the
page is here `u = exp (-ρ)` in `[0, 1]`: `u = 1` is the end `ρ = 0`, `u = 0` the end `ρ = ∞`.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesRates

open Surpyval.LS (seenChance)
open Surpyval.OffsetsMixturesParts

/-- The four families of one rate. -/
inductive RateFamily | exponential | rayleigh | geometric | poisson

/-- The share failed by the age (or count) `x` at the rate `ρ`. (A Poisson has exact counts only.) -/
noncomputable def RateFamily.F : RateFamily → ℝ → ℝ → ℝ
  | .exponential, ρ, x => 1 - exp (-(ρ * x))
  | .rayleigh, ρ, x => 1 - exp (-(ρ * x ^ 2))
  | .geometric, ρ, x => 1 - exp (-(ρ * x))
  | .poisson, _, _ => 0

/-- The density at `x`, or the chance of the count `x`. A Rayleigh with the scale `σ` has `ρ = 1 / (2 σ²)`, a Geometric
with the chance `p` has `ρ = -log (1 - p)`. -/
noncomputable def RateFamily.f : RateFamily → ℝ → ℝ → ℝ
  | .exponential, ρ, x => ρ * exp (-(ρ * x))
  | .rayleigh, ρ, x => 2 * ρ * x * exp (-(ρ * x ^ 2))
  | .geometric, ρ, x => exp (-(ρ * (x - 1))) * (1 - exp (-ρ))
  | .poisson, ρ, x => ρ ^ x * exp (-ρ) / Real.Gamma (x + 1)

/-- What the page allows of a row: ages above 0; counts of 1 or more for a Geometric; exact counts for a Poisson. -/
def RateFamily.Allows : RateFamily → Seen → Prop
  | .poisson, .failedAt x => ∃ k : ℕ, x = k
  | .poisson, _ => False
  | .geometric, .failedAt x => 1 ≤ x
  | _, .failedAt x => 0 < x
  | _, .running x => 0 < x
  | _, .failedBy x => 0 < x
  | _, .failedBetween a b => 0 < a ∧ a < b

/-- The likelihood of what is known of a unit, on the closed range: `u = exp (-ρ)`. -/
noncomputable def RateFamily.on (fam : RateFamily) (seen : Seen) (u : Icc (0 : ℝ) 1) : ℝ :=
  match fam, seen with
  | .exponential, .failedAt x => -log u * (u : ℝ) ^ x
  | .rayleigh, .failedAt x => 2 * -log u * x * (u : ℝ) ^ (x ^ 2)
  | .geometric, .failedAt x => (u : ℝ) ^ (x - 1) * (1 - u)
  | .poisson, .failedAt x => (-log u) ^ x * u / Real.Gamma (x + 1)
  | .rayleigh, .running x => (u : ℝ) ^ (x ^ 2)
  | .rayleigh, .failedBy x => 1 - (u : ℝ) ^ (x ^ 2)
  | .rayleigh, .failedBetween a b => (u : ℝ) ^ (a ^ 2) - (u : ℝ) ^ (b ^ 2)
  | _, .running x => (u : ℝ) ^ x
  | _, .failedBy x => 1 - (u : ℝ) ^ x
  | _, .failedBetween a b => (u : ℝ) ^ a - (u : ℝ) ^ b

/-- A rate as a place of the closed range. -/
noncomputable def ofRate (ρ : ℝ) (h : 0 ≤ ρ) : Icc (0 : ℝ) 1 := ⟨exp (-ρ), (exp_pos _).le, exp_le_one_iff.mpr (by linarith)⟩

/-- At a rate it is the likelihood of the member. -/
lemma on_ofRate (fam : RateFamily) {seen : Seen} (h : fam.Allows seen) {ρ : ℝ} (hρ : 0 < ρ) :
    fam.on seen (ofRate ρ hρ.le) = seenChance (fam.F ρ) (fam.f ρ) seen := by
  have e (x : ℝ) : (exp (-ρ)) ^ x = exp (-(ρ * x)) := by rw [← exp_mul]; ring_nf
  have l : -log (exp (-ρ)) = ρ := by rw [log_exp, neg_neg]
  cases fam <;> cases seen <;>
    simp only [RateFamily.Allows] at h <;>
    simp only [RateFamily.on, ofRate, seenChance, RateFamily.F, RateFamily.f, e, l] <;> ring

/-- `(-log u) ^ x * u ^ y` is continuous on `[0, 1]`, also at 0. -/
lemma continuous_log_pow {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    Continuous fun u : Icc (0 : ℝ) 1 => (-log u) ^ x * (u : ℝ) ^ y := by
  have hc : Continuous fun u : Icc (0 : ℝ) 1 => (x / y * negMulLog ((u : ℝ) ^ (y / x))) ^ x := by
    refine Continuous.rpow_const ?_ fun _ => Or.inr hx.le
    exact continuous_const.mul (continuous_negMulLog.comp
      (continuous_subtypeVal.rpow_const fun _ => Or.inr (div_pos hy hx).le))
  refine hc.congr fun u => ?_
  have hu : (0 : ℝ) ≤ u := u.2.1
  have hl : 0 ≤ -log (u : ℝ) := neg_nonneg.mpr (log_nonpos hu u.2.2)
  rcases eq_or_lt_of_le hu with h0 | h0
  · rw [← h0, zero_rpow (div_pos hy hx).ne', zero_rpow hy.ne']
    simp [zero_rpow hx.ne']
  · have : x / y * negMulLog ((u : ℝ) ^ (y / x)) = -log u * (u : ℝ) ^ (y / x) := by
      rw [negMulLog, log_rpow h0]; field_simp
    rw [this, mul_rpow hl (rpow_nonneg hu _), ← rpow_mul hu]
    congr 2
    field_simp

lemma on_continuous (fam : RateFamily) {seen : Seen} (h : fam.Allows seen) : Continuous (fam.on seen) := by
  have p {x : ℝ} (hx : 0 ≤ x) : Continuous fun u : Icc (0 : ℝ) 1 => (u : ℝ) ^ x :=
    continuous_subtypeVal.rpow_const fun _ => Or.inr hx
  have l {x : ℝ} (hx : 0 < x) : Continuous fun u : Icc (0 : ℝ) 1 => -log u * (u : ℝ) ^ x := by
    simpa using continuous_log_pow one_pos hx
  cases fam <;> cases seen <;> simp only [RateFamily.Allows] at h <;> unfold RateFamily.on <;> dsimp only
  case exponential.failedAt x => exact l h
  case exponential.running x => exact p h.le
  case exponential.failedBy x => exact continuous_const.sub (p h.le)
  case exponential.failedBetween a b => exact (p h.1.le).sub (p (h.1.trans h.2).le)
  case rayleigh.failedAt x =>
    have := (l (show 0 < x ^ 2 by positivity)).const_mul (2 * x)
    refine this.congr fun u => by ring
  case rayleigh.running x => exact p (by positivity)
  case rayleigh.failedBy x => exact continuous_const.sub (p (by positivity))
  case rayleigh.failedBetween a b => exact (p (by positivity)).sub (p (by positivity))
  case geometric.failedAt x => exact (p (by linarith)).mul (continuous_const.sub continuous_subtypeVal)
  case geometric.running x => exact p h.le
  case geometric.failedBy x => exact continuous_const.sub (p h.le)
  case geometric.failedBetween a b => exact (p h.1.le).sub (p (h.1.trans h.2).le)
  case poisson.failedAt x =>
    obtain ⟨k, rfl⟩ := h
    refine Continuous.div_const ?_ _
    rcases Nat.eq_zero_or_pos k with rfl | hk
    · simpa using continuous_subtypeVal
    · simpa using continuous_log_pow (show (0 : ℝ) < k by exact_mod_cast hk) one_pos

lemma on_nonneg (fam : RateFamily) {seen : Seen} (h : fam.Allows seen) (u : Icc (0 : ℝ) 1) : 0 ≤ fam.on seen u := by
  have hu : (0 : ℝ) ≤ u := u.2.1
  have hu1 : (u : ℝ) ≤ 1 := u.2.2
  have hl : 0 ≤ -log (u : ℝ) := neg_nonneg.mpr (log_nonpos hu hu1)
  have p (x : ℝ) : 0 ≤ (u : ℝ) ^ x := rpow_nonneg hu x
  have q {x : ℝ} (hx : 0 ≤ x) : 0 ≤ 1 - (u : ℝ) ^ x := sub_nonneg.mpr (rpow_le_one hu hu1 hx)
  have d {a b : ℝ} (ha : 0 < a) (hab : a ≤ b) : 0 ≤ (u : ℝ) ^ a - (u : ℝ) ^ b :=
    sub_nonneg.mpr (rpow_le_rpow_of_exponent_ge' hu hu1 ha.le hab)
  cases fam <;> cases seen <;> simp only [RateFamily.Allows] at h <;> unfold RateFamily.on <;> dsimp only
  case exponential.failedAt x => exact mul_nonneg hl (p _)
  case exponential.running x => exact p _
  case exponential.failedBy x => exact q h.le
  case exponential.failedBetween a b => exact d h.1 h.2.le
  case rayleigh.failedAt x => exact mul_nonneg (by positivity) (p _)
  case rayleigh.running x => exact p _
  case rayleigh.failedBy x => exact q (by positivity)
  case rayleigh.failedBetween a b =>
    have := h.1; have := h.2; exact d (by positivity) (by gcongr)
  case geometric.failedAt x => exact mul_nonneg (p _) (by linarith)
  case geometric.running x => exact p _
  case geometric.failedBy x => exact q h.le
  case geometric.failedBetween a b => exact d h.1 h.2.le
  case poisson.failedAt x =>
    obtain ⟨k, rfl⟩ := h
    have := Real.Gamma_pos_of_pos (show (0 : ℝ) < k + 1 by positivity)
    exact div_nonneg (mul_nonneg (rpow_nonneg hl _) hu) this.le

/-- The likelihood of a row as the rate goes to 0: 1 for a running unit and a Poisson count of 0, else 0. -/
noncomputable def RateFamily.atZero : RateFamily → Seen → ℝ
  | .poisson, .failedAt x => if x = 0 then 1 else 0
  | _, .running _ => 1
  | _, _ => 0

/-- The likelihood of a row as the rate grows without an end: 1 for a unit found failed and a Geometric failure at the
count 1, else 0. -/
noncomputable def RateFamily.atInfinity : RateFamily → Seen → ℝ
  | .geometric, .failedAt x => if x = 1 then 1 else 0
  | _, .failedBy _ => 1
  | _, _ => 0

lemma on_one (fam : RateFamily) {seen : Seen} (h : fam.Allows seen) :
    fam.on seen ⟨1, zero_le_one, le_rfl⟩ = fam.atZero seen := by
  cases fam <;> cases seen <;> simp only [RateFamily.Allows] at h <;>
    simp [RateFamily.on, RateFamily.atZero]
  obtain ⟨k, rfl⟩ := h
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp
  · have : (k : ℝ) ≠ 0 := by exact_mod_cast hk.ne'
    simp [this, zero_rpow this]

lemma on_zero (fam : RateFamily) {seen : Seen} (h : fam.Allows seen) :
    fam.on seen ⟨0, le_rfl, zero_le_one⟩ = fam.atInfinity seen := by
  have z {x : ℝ} (hx : 0 < x) : (0 : ℝ) ^ x = 0 := zero_rpow hx.ne'
  have zs {x : ℝ} (hx : 0 < x) : (0 : ℝ) ^ (x ^ 2) = 0 := zero_rpow (by positivity)
  cases fam <;> cases seen <;> simp only [RateFamily.Allows] at h <;>
    simp only [RateFamily.on, RateFamily.atInfinity]
  case exponential.failedAt x => simp
  case exponential.running x => exact z h
  case exponential.failedBy x => rw [z h, sub_zero]
  case exponential.failedBetween a b => rw [z h.1, z (h.1.trans h.2), sub_zero]
  case rayleigh.failedAt x => simp
  case rayleigh.running x => exact zs h
  case rayleigh.failedBy x => rw [zs h, sub_zero]
  case rayleigh.failedBetween a b => rw [zs h.1, zs (h.1.trans h.2), sub_zero]
  case geometric.failedAt x =>
    split_ifs with hx
    · simp [hx]
    · rw [zero_rpow (sub_ne_zero.mpr hx), zero_mul]
  case geometric.running x => exact z h
  case geometric.failedBy x => rw [z h, sub_zero]
  case geometric.failedBetween a b => rw [z h.1, z (h.1.trans h.2), sub_zero]
  case poisson.failedAt x => simp

/-! ## Theorem 12 for these families -/

variable {ι : Type*} [Fintype ι]

/-- The likelihood of row `i` under the mixture with the weights `w` and the rates `ρ`. -/
noncomputable def rateMix (fam : RateFamily) (seen : ι → Seen) {m : ℕ} (w ρ : Fin m → ℝ) (i : ι) : ℝ :=
  ∑ j, w j * seenChance (fam.F (ρ j)) (fam.f (ρ j)) (seen i)

/-- `D_M(ρ)` of the page at a rate. -/
noncomputable def rateGain (fam : RateFamily) (seen : ι → Seen) (n M : ι → ℝ) (ρ : ℝ) : ℝ :=
  ∑ i, n i * (seenChance (fam.F ρ) (fam.f ρ) (seen i) / M i) - ∑ i, n i

/-- `D_M` at one of the two ends, from the likelihoods `L` of the rows there. -/
noncomputable def endGain (n M L : ι → ℝ) : ℝ := ∑ i, n i * (L i / M i) - ∑ i, n i

/-- **Theorem 12 (a)** of offsets_mixtures.rst for the four families: if no further member gains more than `s`, no
mixture of any number of members is more than `s` better. -/
theorem rate_mixture_ceiling (fam : RateFamily) {seen : ι → Seen} {n : ι → ℝ} (hn : ∀ i, 0 < n i)
    {M : ι → ℝ} (hM : ∀ i, 0 < M i) {s : ℝ} (hs : ∀ ρ, 0 < ρ → rateGain fam seen n M ρ ≤ s) {m : ℕ} {w ρ : Fin m → ℝ}
    (hw : IsWeights w) (hρ : ∀ j, 0 < ρ j) (hG : ∀ i, 0 < rateMix fam seen w ρ i) :
    rowsLik n (rateMix fam seen w ρ) ≤ rowsLik n M + s :=
  mixture_ceiling (R := {ρ : ℝ // 0 < ρ}) (f := fun i ρ => seenChance (fam.F ρ) (fam.f ρ) (seen i)) hn hM
    (fun ρ => hs ρ ρ.2) hw (fun j => ⟨ρ j, hρ j⟩) hG

/-- **Theorem 12 (b)** of offsets_mixtures.rst for the Exponential, the Rayleigh, the Geometric and the Poisson. The fit
`M` is a mixture of at most `m` members; no member gains more than `s` over it; and at both ends of the range the gain
is as far below 0 as the page asks. Then a mixture of exactly `m` members is at least as likely as every mixture of at
most `m` members. -/
theorem rate_best_mixture_exists (fam : RateFamily) {seen : ι → Seen} (h : ∀ i, fam.Allows (seen i)) {n : ι → ℝ}
    (hn : ∀ i, 0 < n i) {m : ℕ} {wM ρM : Fin m → ℝ} (hwM : IsWeights wM) (hρM : ∀ j, 0 < ρM j)
    (hM : ∀ i, 0 < rateMix fam seen wM ρM i) {s ε : ℝ} (hs : ∀ ρ, 0 < ρ → rateGain fam seen n (rateMix fam seen wM ρM) ρ ≤ s)
    (hε0 : 0 ≤ ε) (hε : ε < 1) (hεs : ∀ i, 2 * s ≤ ε ^ 2 * n i)
    (hzero : endGain n (rateMix fam seen wM ρM) (fun i => fam.atZero (seen i)) +
      1 / (1 - ε) * √(2 * s * ∑ i, n i * (fam.atZero (seen i) / rateMix fam seen wM ρM i) ^ 2) < 0)
    (hinf : endGain n (rateMix fam seen wM ρM) (fun i => fam.atInfinity (seen i)) +
      1 / (1 - ε) * √(2 * s * ∑ i, n i * (fam.atInfinity (seen i) / rateMix fam seen wM ρM i) ^ 2) < 0) :
    ∃ w ρ : Fin m → ℝ, (∀ j, 0 < w j) ∧ ∑ j, w j = 1 ∧ (∀ j, 0 < ρ j) ∧ (∀ i, 0 < rateMix fam seen w ρ i) ∧
      ∀ m' ≤ m, ∀ w' ρ' : Fin m' → ℝ, IsWeights w' → (∀ j, 0 < ρ' j) → (∀ i, 0 < rateMix fam seen w' ρ' i) →
        rowsLik n (rateMix fam seen w' ρ') ≤ rowsLik n (rateMix fam seen w ρ) := by
  let f : ι → Icc (0 : ℝ) 1 → ℝ := fun i => fam.on (seen i)
  have hfc (i : ι) : Continuous (f i) := on_continuous fam (h i)
  have same {m' : ℕ} (w ρ : Fin m' → ℝ) (hρ : ∀ j, 0 < ρ j) :
      mix f w (fun j => ofRate (ρ j) (hρ j).le) = rateMix fam seen w ρ := by
    funext i
    exact Finset.sum_congr rfl fun j _ => by rw [← on_ofRate fam (h i) (hρ j)]
  let zero : Icc (0 : ℝ) 1 := ⟨0, le_rfl, zero_le_one⟩
  let one : Icc (0 : ℝ) 1 := ⟨1, zero_le_one, le_rfl⟩
  have e0 (i : ι) : f i zero = fam.atInfinity (seen i) := on_zero fam (h i)
  have e1 (i : ι) : f i one = fam.atZero (seen i) := on_one fam (h i)
  have hsame := same wM ρM hρM
  -- a place between the ends is a rate
  have inner (u : Icc (0 : ℝ) 1) (hu : u ∉ ({zero, one} : Set (Icc (0 : ℝ) 1))) :
      ∃ ρ : ℝ, ∃ hρ : 0 < ρ, u = ofRate ρ hρ.le := by
    have h0 : 0 < (u : ℝ) := lt_of_le_of_ne u.2.1 fun hc => hu (Or.inl (Subtype.ext hc.symm))
    have h1 : (u : ℝ) < 1 := lt_of_le_of_ne u.2.2 fun hc => hu (Or.inr (Subtype.ext hc))
    refine ⟨-log u, neg_pos.mpr (log_neg h0 h1), Subtype.ext ?_⟩
    simp only [ofRate, neg_neg]
    exact (exp_log h0).symm
  have hs' (u : Icc (0 : ℝ) 1) : gain n f (mix f wM fun j => ofRate (ρM j) (hρM j).le) u ≤ s := by
    rw [hsame]
    have hs0 : 0 ≤ s := by
      -- the mean of the gains over the parts of `M` itself is 0
      have h1 := mean_gain n f (mix f wM fun j => ofRate (ρM j) (hρM j).le) hwM fun j => ofRate (ρM j) (hρM j).le
      rw [hsame] at h1
      have h2 : ∑ i, n i * (rateMix fam seen wM ρM i / rateMix fam seen wM ρM i - 1) = 0 :=
        Finset.sum_eq_zero fun i _ => by rw [div_self (hM i).ne', sub_self, mul_zero]
      rw [h2] at h1
      have h3 : ∑ j, wM j * gain n f (rateMix fam seen wM ρM) (ofRate (ρM j) (hρM j).le) ≤ ∑ j, wM j * s := by
        refine Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left ?_ (hwM.1 j)
        have := hs (ρM j) (hρM j)
        unfold rateGain at this
        unfold gain
        simp only [f, on_ofRate fam (h _) (hρM j)]
        exact this
      rw [← Finset.sum_mul, hwM.2, one_mul] at h3
      linarith
    by_cases hu : u ∈ ({zero, one} : Set (Icc (0 : ℝ) 1))
    · have hsq (L : ι → ℝ) : 0 ≤ 1 / (1 - ε) * √(2 * s * ∑ i, n i * (L i / rateMix fam seen wM ρM i) ^ 2) :=
        mul_nonneg (one_div_nonneg.mpr (by linarith)) (sqrt_nonneg _)
      rcases hu with rfl | rfl
      · have := hsq fun i => fam.atInfinity (seen i)
        unfold endGain at hinf; unfold gain; simp only [e0]; linarith
      · have := hsq fun i => fam.atZero (seen i)
        unfold endGain at hzero; unfold gain; simp only [e1]; linarith
    · obtain ⟨ρ, hρ, rfl⟩ := inner u hu
      have := hs ρ hρ
      unfold rateGain at this
      unfold gain
      simp only [f, on_ofRate fam (h _) hρ]
      exact this
  obtain ⟨w, r, hw, hw1, hr, hG, hbest⟩ := best_mixture_exists hn (fun i u => on_nonneg fam (h i) u) hfc {zero, one} hwM
    (rM := fun j => ofRate (ρM j) (hρM j).le) (by rw [hsame]; exact hM) hs' hε0 hε hεs (by
      have key (e : Icc (0 : ℝ) 1) (L : ι → ℝ) (he : ∀ i, f i e = L i)
          (hL : endGain n (rateMix fam seen wM ρM) L +
            1 / (1 - ε) * √(2 * s * ∑ i, n i * (L i / rateMix fam seen wM ρM i) ^ 2) < 0) :
          gain n f (rateMix fam seen wM ρM) e +
            1 / (1 - ε) * √(2 * s * ∑ i, n i * (f i e / rateMix fam seen wM ρM i) ^ 2) < 0 := by
        obtain rfl : (fun i => f i e) = L := funext he
        exact hL
      intro e he
      rw [hsame]
      rcases he with he | he
      · rw [he]; exact key zero _ e0 hinf
      · rw [Set.mem_singleton_iff.mp he]; exact key one _ e1 hzero)
  choose ρ hρ hrρ using fun j => inner (r j) (hr j)
  have hrρ' : r = fun j => ofRate (ρ j) (hρ j).le := funext hrρ
  rw [hrρ', same w ρ hρ] at hG hbest
  refine ⟨w, ρ, hw, hw1, hρ, hG, fun m' hm' w' ρ' hw' hρ' hG' => ?_⟩
  have := hbest m' hm' w' (fun j => ofRate (ρ' j) (hρ' j).le) hw'
  rw [same w' ρ' hρ'] at this
  exact this hG'

end Surpyval.OffsetsMixturesRates

#print axioms Surpyval.OffsetsMixturesRates.rate_mixture_ceiling
#print axioms Surpyval.OffsetsMixturesRates.rate_best_mixture_exists
