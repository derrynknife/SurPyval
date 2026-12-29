import SurpyvalProofs.FrailtyPeaksLimit
import SurpyvalProofs.FrailtyInvGaussBest
import SurpyvalProofs.FrailtyLognormal

/-!
# Shared frailty: any number of peaks

Theorem 14 of `docs/proofs/frailty.rst`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyExists Surpyval.FrailtyCeiling Surpyval.FrailtyConcave
  Surpyval.FrailtyPeaksLimit

namespace Surpyval.FrailtyPeaks

set_option linter.unusedSectionVars false

/-! ## The data -/

variable {γ : Type*} [Fintype γ] [DecidableEq γ]

/-- An Exponential baseline without covariates, and groups of failures alone: the group `g` has `D g` of them, each at
the age `T g / D g`, so the total time watched is `T g`. The parameter is the log of the rate. -/
noncomputable def expData (D : γ → ℕ) (T : γ → ℝ) : Data Unit (Σ g, Fin (D g)) γ (Σ g, Fin (D g)) where
  y _ _ := 1
  o m := log (T m.1 / D m.1)
  group m := m.1
  «at» m := m
  shape _ := none

lemma dot_unit (v : Unit → ℝ) : (fun _ : Unit => (1 : ℝ)) ⬝ᵥ v = v () := by simp [dotProduct]

lemma exp_logLik {D : γ → ℕ} {T : γ → ℝ} (hD : ∀ g, 0 < D g) (hT : ∀ g, 0 < T g) (φ : Unit → ℝ) (μ : Measure ℝ) :
    (expData D T).logLik φ μ = ∑ g, (D g * φ () + psi μ (D g) (T g * exp (φ ()))) := by
  have hc (g) : (expData D T).count g = D g := by
    unfold Data.count
    have h1 := Finset.card_filter (fun f : Σ g, Fin (D g) => f.1 = g) Finset.univ
    have h2 : ((Finset.univ.filter fun f : Σ g, Fin (D g) => f.1 = g)).card = D g := by
      rw [h1, Fintype.sum_sigma, Finset.sum_eq_single g]
      · simp
      · intro g' _ hne; simp [hne]
      · simp
    exact h2
  have hh (g) : (expData D T).hazard φ g = T g * exp (φ ()) := by
    unfold Data.hazard Data.atom
    have hDg : (0 : ℝ) < D g := by exact_mod_cast hD g
    rw [Finset.sum_filter, Fintype.sum_sigma, Finset.sum_eq_single g]
    · have (i : Fin (D g)) : exp ((expData D T).y ⟨g, i⟩ ⬝ᵥ φ + (expData D T).o ⟨g, i⟩) = exp (φ ()) * (T g / D g) := by
        rw [exp_add, show (expData D T).y ⟨g, i⟩ ⬝ᵥ φ = φ () from dot_unit φ]
        congr 1; exact exp_log (div_pos (hT g) hDg)
      simp only [show ∀ i : Fin (D g), ((expData D T).group ⟨g, i⟩ = g) = True from fun _ => eq_true rfl, ite_true, this]
      simp; field_simp
    · intro g' _ hne
      refine Finset.sum_eq_zero fun i _ => ?_
      exact ite_eq_right hne
    · simp
  have hf : (expData D T).failures φ = ∑ g, D g * φ () := by
    unfold Data.failures
    rw [Fintype.sum_sigma]
    refine Finset.sum_congr rfl fun g _ => ?_
    have (i : Fin (D g)) : (expData D T).y ((expData D T).at ⟨g, i⟩) ⬝ᵥ φ + (expData D T).logShape φ ⟨g, i⟩ = φ () := by
      rw [show (expData D T).logShape φ ⟨g, i⟩ = 0 from rfl, add_zero]; exact dot_unit φ
    simp only [this]; simp
  unfold Data.logLik
  rw [hf, ← Finset.sum_add_distrib]
  simp only [hc, hh]

lemma exp_range (D : γ → ℕ) (T : γ → ℝ) (φ : Unit → ℝ) : φ ∈ (expData D T).range := fun k ⟨f, hf⟩ => by
  simp [expData] at hf

lemma exp_spans {D : γ → ℕ} {T : γ → ℝ} (g : γ) (hD : 0 < D g) : (expData D T).Spans := fun v hv => by
  have := hv ⟨g, ⟨0, hD⟩⟩
  rw [show (expData D T).y ⟨g, ⟨0, hD⟩⟩ ⬝ᵥ v = v () from dot_unit v] at this
  ext; exact this

lemma exp_not_separates (D : γ → ℕ) (T : γ → ℝ) (v : Unit → ℝ) : ¬ (expData D T).Separates v := by
  rintro ⟨h1, -, -, ⟨k, ⟨f, hf⟩, -⟩ | ⟨m, hm⟩⟩
  · simp [expData] at hf
  · have := h1 m
    rw [show (expData D T).at m = m from rfl] at this
    linarith

/-! ## Concave functions with a limit -/

lemma concave_le {f : ℝ → ℝ} (hf : ConcaveOn ℝ univ f) {h : ℝ} (hh : 0 < h) (h1 : f h ≤ f 0) (h2 : f (-h) ≤ f 0) (m : ℝ) :
    f m ≤ 2 * f 0 - min (f h) (f (-h)) := by
  have key : ∀ {g : ℝ → ℝ}, ConcaveOn ℝ univ g → g h ≤ g 0 → g (-h) ≤ g 0 → ∀ m, 0 ≤ m → g m ≤ 2 * g 0 - min (g h) (g (-h)) := by
    intro g hg g1 g2 m hm
    have mn := min_le_right (g h) (g (-h))
    rcases le_or_gt m h with hl | hl
    · have p : 0 < m + h := by linarith
      have := hg.2 (mem_univ (-h)) (mem_univ m) (show 0 ≤ m / (m + h) by positivity) (show 0 ≤ h / (m + h) by positivity)
        (by field_simp)
      simp only [smul_eq_mul] at this
      have e : m / (m + h) * -h + h / (m + h) * m = 0 := by field_simp; ring
      rw [e] at this
      have : m * g (-h) + h * g m ≤ (m + h) * g 0 := by
        have k := mul_le_mul_of_nonneg_left this p.le
        have e2 : (m + h) * (m / (m + h) * g (-h) + h / (m + h) * g m) = m * g (-h) + h * g m := by field_simp
        linarith
      have q : h * g m ≤ h * (2 * g 0 - g (-h)) := by nlinarith [mul_nonneg (sub_nonneg.mpr hl) (sub_nonneg.mpr g2)]
      linarith [le_of_mul_le_mul_left q hh]
    · have p : 0 < m := by linarith
      have := hg.2 (mem_univ 0) (mem_univ m) (show 0 ≤ (m - h) / m by have := sub_pos.mpr hl; positivity)
        (show 0 ≤ h / m by positivity) (by field_simp; ring)
      simp only [smul_eq_mul] at this
      have e : (m - h) / m * 0 + h / m * m = h := by field_simp; ring
      rw [e] at this
      have : (m - h) * g 0 + h * g m ≤ m * g h := by
        have k := mul_le_mul_of_nonneg_left this p.le
        have e2 : m * ((m - h) / m * g 0 + h / m * g m) = (m - h) * g 0 + h * g m := by field_simp
        linarith
      have q : h * g m ≤ h * g 0 := by nlinarith
      linarith [le_of_mul_le_mul_left q hh, min_le_left (g h) (g (-h))]
  rcases le_total 0 m with hm | hm
  · exact key hf h1 h2 m hm
  · have hg : ConcaveOn ℝ univ fun x => f (-x) := by
      refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
      have := hf.2 (mem_univ (-x)) (mem_univ (-y)) ha hb hab
      convert this using 2
      simp only [smul_eq_mul]; ring
    have := key hg h2 (by simpa using h1) (-m) (by linarith)
    simp only [neg_neg, neg_zero] at this
    rwa [min_comm]

/-- Concave functions whose limit is `v - m² Q`, `Q > 0`, are in the end nowhere much above `v`. -/
lemma concave_limit {l : Filter ℝ} {f : ℝ → ℝ → ℝ} (hf : ∀ᶠ e in l, ConcaveOn ℝ univ (f e)) {v Q : ℝ} (hQ : 0 < Q)
    (hl : ∀ m, Tendsto (fun e => f e m) l (𝓝 (v - m ^ 2 * Q))) {δ : ℝ} (hδ : 0 < δ) :
    ∀ᶠ e in l, ∀ m, f e m < v + δ := by
  obtain ⟨h, hh, hhQ⟩ : ∃ h, 0 < h ∧ h ^ 2 * Q = δ / 2 := by
    refine ⟨√(δ / 2 / Q), sqrt_pos.mpr (by positivity), ?_⟩
    rw [sq_sqrt (by positivity)]; field_simp
  have l0 := hl 0
  have l1 := hl h
  have l2 := hl (-h)
  rw [neg_sq, hhQ] at l2
  rw [hhQ] at l1
  norm_num at l0
  have lim : Tendsto (fun e => 2 * f e 0 - min (f e h) (f e (-h))) l (𝓝 (2 * v - min (v - δ / 2) (v - δ / 2))) :=
    (l0.const_mul 2).sub (l1.min l2)
  rw [min_self] at lim
  filter_upwards [hf, lim.eventually (gt_mem_nhds (show 2 * v - (v - δ / 2) < v + δ by linarith)),
    (l1.sub l0).eventually (gt_mem_nhds (show v - δ / 2 - v < 0 by linarith)),
    (l2.sub l0).eventually (gt_mem_nhds (show v - δ / 2 - v < 0 by linarith))] with e c a1 a2 a3 m
  exact (concave_le c hh (by linarith) (by linarith) m).trans_lt a1

/-! ## The failures of a group -/

/-- The failures: the whole numbers next to `T exp (τ √e)`, `T = 1 / (e a)`. -/
noncomputable def fails (a τ e : ℝ) : ℕ := ⌊1 / (e * a) * exp (√e * τ)⌋₊

lemma root_limit : Tendsto (fun e : ℝ => √e) (𝓝[>] 0) (𝓝 0) := by
  have := (continuous_sqrt.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi (0 : ℝ)))
  rwa [sqrt_zero] at this

lemma fails_limits {a : ℝ} (ha : 0 < a) (τ : ℝ) :
    (∀ᶠ e in 𝓝[>] (0 : ℝ), 0 < fails a τ e) ∧ Tendsto (fun e => e * fails a τ e) (𝓝[>] 0) (𝓝 (1 / a)) ∧
      Tendsto (fun e => log (fails a τ e / (1 / (e * a))) / √e) (𝓝[>] 0) (𝓝 τ) := by
  have id0 : Tendsto (fun e : ℝ => e) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  have ex : Tendsto (fun e => exp (√e * τ)) (𝓝[>] 0) (𝓝 1) := by
    have := (root_limit.mul_const τ).rexp; rwa [zero_mul, exp_zero] at this
  -- `u = D / T`
  obtain ⟨u, hu⟩ : ∃ u : ℝ → ℝ, u = fun e => fails a τ e / (1 / (e * a)) := ⟨_, rfl⟩
  have bd : ∀ᶠ e in 𝓝[>] (0 : ℝ), exp (√e * τ) - e * a ≤ u e ∧ u e ≤ exp (√e * τ) := by
    filter_upwards [self_mem_nhdsWithin] with e e0
    have e0 : (0 : ℝ) < e := e0
    have ea : 0 < e * a := by positivity
    have h1 := Nat.floor_le (show 0 ≤ 1 / (e * a) * exp (√e * τ) by positivity)
    have h2 := Nat.lt_floor_add_one (1 / (e * a) * exp (√e * τ))
    have eq : 1 / (e * a) * exp (√e * τ) * (e * a) = exp (√e * τ) := by field_simp
    rw [hu]; simp only [fails]
    rw [div_div_eq_mul_div, div_one]
    constructor <;> nlinarith
  have l1 : Tendsto (fun e => (exp (√e * τ) - 1) / √e) (𝓝[>] 0) (𝓝 τ) := by
    have h := (root_limit.mul (flat_gamma.limit (tendsto_const_nhds (x := τ)))).const_add τ
    rw [zero_mul, add_zero] at h
    refine h.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with e e0
    have e0 : (0 : ℝ) < e := e0
    have s0 := sqrt_pos.mpr e0
    have sq : √e ^ 2 = e := sq_sqrt e0.le
    have : (exp (√e * τ) - √e * τ - 1) / e = (exp (√e * τ) - √e * τ - 1) / √e ^ 2 := by rw [sq]
    rw [this]; field_simp; ring
  have l2 : Tendsto (fun e => (u e - 1) / √e) (𝓝[>] 0) (𝓝 τ) := by
    have low : Tendsto (fun e => (exp (√e * τ) - 1) / √e - √e * a) (𝓝[>] 0) (𝓝 τ) := by
      have := l1.sub (root_limit.mul_const a); simpa using this
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' low l1 ?_ ?_
    · filter_upwards [bd, self_mem_nhdsWithin] with e he e0
      have s0 := sqrt_pos.mpr (show (0 : ℝ) < e from e0)
      have sq : √e ^ 2 = e := sq_sqrt (show (0 : ℝ) < e from e0).le
      rw [le_div_iff₀ s0]
      have : ((exp (√e * τ) - 1) / √e - √e * a) * √e = exp (√e * τ) - 1 - √e ^ 2 * a := by field_simp
      rw [this, sq]; linarith [he.1]
    · filter_upwards [bd] with e he
      exact div_le_div_of_nonneg_right (by linarith [he.2]) (sqrt_nonneg e)
  have l3 : Tendsto u (𝓝[>] 0) (𝓝 1) := by
    have low : Tendsto (fun e => exp (√e * τ) - e * a) (𝓝[>] 0) (𝓝 1) := by
      have := ex.sub (id0.mul_const a); simpa using this
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le' low ex (bd.mono fun e h => h.1) (bd.mono fun e h => h.2)
  have upos : ∀ᶠ e in 𝓝[>] (0 : ℝ), 0 < u e := l3.eventually (lt_mem_nhds one_pos)
  refine ⟨?_, ?_, ?_⟩
  · filter_upwards [upos] with e he
    refine Nat.pos_of_ne_zero fun h => ?_
    rw [hu] at he; simp [h] at he
  · have := l3.div_const a
    refine this.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with e e0
    have e0 : (0 : ℝ) < e := e0
    rw [hu]; field_simp
  · have low : Tendsto (fun e => (u e - 1) / √e / u e) (𝓝[>] 0) (𝓝 τ) := by
      have := l2.div l3 one_ne_zero; rwa [div_one] at this
    have goal : Tendsto (fun e => log (u e) / √e) (𝓝[>] 0) (𝓝 τ) := by
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' low l2 ?_ ?_
      · filter_upwards [upos] with e he
        have h := one_sub_inv_le_log_of_pos he
        have e1 : (u e - 1) / √e / u e = (1 - (u e)⁻¹) / √e := by field_simp
        rw [e1]; exact div_le_div_of_nonneg_right h (sqrt_nonneg e)
      · filter_upwards [upos] with e he
        exact div_le_div_of_nonneg_right (log_le_sub_one_of_pos he) (sqrt_nonneg e)
    rw [hu] at goal; exact goal

/-! ## The function `F` -/

/-- The limit of the best log-likelihoods, `F(s)`, for `a_j = r^(2 j)` and `t_j² = B a_j`, plus a number. -/
noncomputable def F (K : ℕ) (r B s : ℝ) : ℝ :=
  ∑ j : Fin K, (log (r ^ (2 * (j : ℕ)) / (r ^ (2 * (j : ℕ)) + s)) - B * r ^ (2 * (j : ℕ)) / (r ^ (2 * (j : ℕ)) + s))

lemma F_deriv (K : ℕ) {r : ℝ} (hr : 0 < r) (B : ℝ) {s : ℝ} (hs : 0 < s) :
    HasDerivAt (F K r B) (∑ j : Fin K, (B * r ^ (2 * (j : ℕ)) / (r ^ (2 * (j : ℕ)) + s) ^ 2 -
      1 / (r ^ (2 * (j : ℕ)) + s))) s := by
  unfold F
  refine HasDerivAt.fun_sum fun j _ => ?_
  obtain ⟨a, ha⟩ : ∃ a, a = r ^ (2 * (j : ℕ)) := ⟨_, rfl⟩
  have a0 : 0 < a := by rw [ha]; positivity
  rw [← ha]
  have h1 : HasDerivAt (fun s => a + s) 1 s := (hasDerivAt_id' s).const_add a
  have p : a + s ≠ 0 := by positivity
  have h2 := ((hasDerivAt_const s a).fun_div h1 p).log (by positivity)
  have h3 := (hasDerivAt_const s (B * a)).fun_div h1 p
  refine (h2.fun_sub h3).congr_deriv ?_
  field_simp; ring

/-- `F` rises at `a_i` and falls at `a_i r`. -/
lemma F_slopes (K : ℕ) {r B : ℝ} (hB : 4 * K < B) (hr : 1 ≤ r) (hrB : 2 * (K * B) < r) (i : Fin K) :
    0 < ∑ j : Fin K, (B * r ^ (2 * (j : ℕ)) / (r ^ (2 * (j : ℕ)) + r ^ (2 * (i : ℕ))) ^ 2 -
        1 / (r ^ (2 * (j : ℕ)) + r ^ (2 * (i : ℕ)))) ∧
      ∑ j : Fin K, (B * r ^ (2 * (j : ℕ)) / (r ^ (2 * (j : ℕ)) + r ^ (2 * (i : ℕ)) * r) ^ 2 -
        1 / (r ^ (2 * (j : ℕ)) + r ^ (2 * (i : ℕ)) * r)) < 0 := by
  have r0 : 0 < r := by linarith
  have B0 : 0 < B := lt_of_le_of_lt (by positivity) hB
  have K0 : (0 : ℝ) < K := by exact_mod_cast i.pos
  obtain ⟨a, ha⟩ : ∃ a : Fin K → ℝ, a = fun j : Fin K => r ^ (2 * (j : ℕ)) := ⟨_, rfl⟩
  have aj (j : Fin K) : r ^ (2 * (j : ℕ)) = a j := by rw [ha]
  have a0 (j) : 0 < a j := by rw [ha]; positivity
  simp only [aj]
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib]
  constructor
  · have h1 : B * a i / (a i + a i) ^ 2 ≤ ∑ j, B * a j / (a j + a i) ^ 2 :=
      Finset.single_le_sum (f := fun j => B * a j / (a j + a i) ^ 2)
        (fun j _ => by have := a0 j; have := a0 i; positivity) (Finset.mem_univ i)
    have h2 : ∑ j, 1 / (a j + a i) ≤ K * (1 / a i) := by
      have := Finset.sum_le_card_nsmul Finset.univ (fun j => 1 / (a j + a i)) (1 / a i) fun j _ =>
        one_div_le_one_div_of_le (a0 i) (by linarith [a0 j])
      simpa using this
    have h3 : B * a i / (a i + a i) ^ 2 = B / 4 * (1 / a i) := by have := a0 i; field_simp; ring
    have h4 : (K : ℝ) * (1 / a i) < B / 4 * (1 / a i) :=
      mul_lt_mul_of_pos_right (by linarith) (one_div_pos.mpr (a0 i))
    linarith
  · obtain ⟨s, hs⟩ : ∃ s, s = a i * r := ⟨_, rfl⟩
    have s0 : 0 < s := by rw [hs]; exact mul_pos (a0 i) r0
    rw [← hs]
    have h1 : 1 / (2 * s) ≤ ∑ j, 1 / (a j + s) := by
      refine le_trans ?_ (Finset.single_le_sum (f := fun j => 1 / (a j + s))
        (fun j _ => by have := a0 j; positivity) (Finset.mem_univ i))
      refine one_div_le_one_div_of_le (by linarith [a0 i]) ?_
      have : a i ≤ s := by rw [hs]; exact le_mul_of_one_le_right (a0 i).le hr
      linarith
    have far (j : Fin K) : B * a j / (a j + s) ^ 2 ≤ B / (r * s) := by
      have key : r * (a j * s) ≤ (a j + s) ^ 2 := by
        rcases le_or_gt j i with h | h
        · have : a j ≤ a i := by
            rw [ha]; exact pow_le_pow_right₀ hr (by have : (j : ℕ) ≤ i := h; omega)
          have h2 : r * a j ≤ s := by rw [hs]; nlinarith
          nlinarith [a0 j]
        · have : a i * r ^ 2 ≤ a j := by
            rw [ha]; simp only; rw [← pow_add]
            exact pow_le_pow_right₀ hr (by have : (i : ℕ) < j := h; omega)
          have h2 : r * s ≤ a j := by rw [hs]; linarith [this, show r * (a i * r) = a i * r ^ 2 by ring]
          nlinarith [a0 j]
      rw [div_le_div_iff₀ (by have := a0 j; positivity) (by positivity)]
      nlinarith [mul_le_mul_of_nonneg_left key B0.le]
    have h2 : ∑ j, B * a j / (a j + s) ^ 2 ≤ K * (B / (r * s)) := by
      have := Finset.sum_le_card_nsmul Finset.univ _ _ fun j _ => far j
      simpa using this
    have h3 : K * (B / (r * s)) < 1 / (2 * s) := by
      rw [← mul_div_assoc, div_lt_div_iff₀ (by positivity) (by positivity)]
      nlinarith
    linarith

/-- A function that rises at the start of an interval and falls at its end is higher inside than at both. -/
lemma top_inside {f : ℝ → ℝ} {p q u v : ℝ} (hpq : p < q) (hc : ContinuousOn f (Icc p q)) (hp : HasDerivAt f u p)
    (hu : 0 < u) (hq : HasDerivAt f v q) (hv : v < 0) : ∃ m ∈ Ioo p q, f p < f m ∧ f q < f m := by
  obtain ⟨m, hm, top⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hpq.le) hc
  have h1 : f p < f m := by
    have e := ((hasDerivAt_iff_tendsto_slope.mp hp).mono_left (nhdsWithin_mono p fun x (hx : x ∈ Ioi p) => ne_of_gt hx)).eventually
      (lt_mem_nhds hu)
    obtain ⟨x, hx1, hx2⟩ := (e.and (Ioo_mem_nhdsGT hpq)).exists
    rw [slope_def_field, div_pos_iff_of_pos_right (sub_pos.mpr hx2.1)] at hx1
    linarith [show f x ≤ f m from top ⟨hx2.1.le, hx2.2.le⟩]
  have h2 : f q < f m := by
    have e := ((hasDerivAt_iff_tendsto_slope.mp hq).mono_left (nhdsWithin_mono q fun x (hx : x ∈ Iio q) => ne_of_lt hx)).eventually
      (gt_mem_nhds hv)
    obtain ⟨x, hx1, hx2⟩ := (e.and (Ioo_mem_nhdsLT hpq)).exists
    rw [slope_def_field] at hx1
    have : 0 < f x - f q := by
      by_contra h
      have := div_nonneg_of_nonpos (not_lt.mp h) (sub_neg.mpr hx2.2).le
      linarith
    linarith [show f x ≤ f m from top ⟨hx2.1.le, hx2.2.le⟩]
  refine ⟨m, ⟨lt_of_le_of_ne hm.1 fun h => ?_, lt_of_le_of_ne hm.2 fun h => ?_⟩, h1, h2⟩
  · rw [← h] at h1; exact lt_irrefl _ h1
  · rw [h] at h2; exact lt_irrefl _ h2

/-! ## Theorem 14 -/

section
variable {κ ι F : Type*} [Fintype κ] [Fintype ι] [Fintype F]

/-- The best log-likelihood at the variance `θ`. -/
noncomputable def bestAt (d : Data κ ι γ F) (law : ℝ → Measure ℝ) (θ : ℝ) : ℝ := ⨆ φ : d.range, d.logLik φ (law θ)

/-- *Peaks*: `K` variances above 0, each in an interval of its own at whose ends the best log-likelihood is lower than
at it, and in which it is nowhere higher; and with the best parameters there each is a peak of the log-likelihood over
all parameters. -/
def HasPeaks (d : Data κ ι γ F) (law : ℝ → Measure ℝ) (K : ℕ) : Prop :=
  ∃ p θ q : Fin K → ℝ, (∀ i, 0 < p i ∧ p i < θ i ∧ θ i < q i) ∧ (∀ i j, i < j → q i < p j) ∧ ∀ i,
    (∀ t ∈ Icc (p i) (q i), bestAt d law t ≤ bestAt d law (θ i)) ∧
    bestAt d law (p i) < bestAt d law (θ i) ∧ bestAt d law (q i) < bestAt d law (θ i) ∧
    ∃ φ ∈ d.range, d.logLik φ (law (θ i)) = bestAt d law (θ i) ∧
      IsLocalMaxOn (fun x : (κ → ℝ) × ℝ => d.logLik x.1 (law x.2)) (d.range ×ˢ Ioi 0) (φ, θ i)

end

/-- The two groups of each `j`: `τ = ± t_j`. -/
noncomputable def side (r B : ℝ) {K : ℕ} (g : Fin K × Bool) : ℝ :=
  if g.2 then √(B * r ^ (2 * (g.1 : ℕ))) else -√(B * r ^ (2 * (g.1 : ℕ)))

/-- Theorem 14 for a law of the three. -/
theorem peaks_of_law {K : ℕ} {law : ℝ → Measure ℝ} {A : ℝ → ℝ} {r₀ q₀ : ℝ → ℝ} {c₀ : ℝ} (hM : Mixes law A r₀ q₀)
    (hf : Flat r₀ q₀ c₀)
    (strict : ∀ (D : Fin K × Bool → ℕ) T, (expData D T).Spans → ∀ θ, 0 ≤ θ →
      StrictConcaveOn ℝ (expData D T).range fun φ => (expData D T).logLik φ (law θ))
    (best : ∀ (D : Fin K × Bool → ℕ) T, (expData D T).Spans → (∀ v, ¬ (expData D T).Separates v) → ∀ S : Set ℝ,
      IsCompact S → S.Nonempty → (∀ θ ∈ S, 0 ≤ θ) → ∃ φ ∈ (expData D T).range, ∃ θ ∈ S, ∀ φ' ∈ (expData D T).range,
        ∀ θ' ∈ S, (expData D T).logLik φ' (law θ') ≤ (expData D T).logLik φ (law θ)) :
    ∃ (D : Fin K × Bool → ℕ) (T : Fin K × Bool → ℝ), (∀ g, 0 < D g ∧ 0 < T g) ∧ HasPeaks (expData D T) law K := by
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · exact ⟨fun _ => 1, fun _ => 1, fun g => g.1.elim0, fun i => i.elim0, fun i => i.elim0, fun i => i.elim0,
      fun i => i.elim0, fun i => i.elim0, fun i => i.elim0⟩
  have K1 : (1 : ℝ) ≤ K := by exact_mod_cast hK
  obtain ⟨B, hB⟩ : ∃ B : ℝ, B = 4 * K + 1 := ⟨_, rfl⟩
  have B0 : 0 < B := by rw [hB]; positivity
  obtain ⟨r, hr⟩ : ∃ r : ℝ, r = 2 * (K * B) + 1 := ⟨_, rfl⟩
  have r1 : 1 < r := by rw [hr]; have : 0 < 2 * (K * B) := by positivity
                        linarith
  have r0 : 0 < r := by linarith
  obtain ⟨a, ha⟩ : ∃ a : Fin K → ℝ, a = fun j : Fin K => r ^ (2 * (j : ℕ)) := ⟨_, rfl⟩
  have aj (j : Fin K) : r ^ (2 * (j : ℕ)) = a j := by rw [ha]
  have a0 (j) : 0 < a j := by rw [ha]; positivity
  -- the peaks of `F`
  have inside (i : Fin K) : ∃ m ∈ Ioo (a i) (a i * r), F K r B (a i) < F K r B m ∧ F K r B (a i * r) < F K r B m := by
    obtain ⟨s1, s2⟩ := F_slopes K (B := B) (r := r) (by linarith) r1.le (by linarith) i
    rw [aj i] at s1 s2
    refine top_inside (by have := a0 i; nlinarith) (fun x hx => ?_) (F_deriv K r0 B (a0 i)) s1
      (F_deriv K r0 B (mul_pos (a0 i) r0)) s2
    exact (F_deriv K r0 B ((a0 i).trans_le hx.1)).continuousAt.continuousWithinAt
  choose m hm m1 m2 using inside
  have m0 (i) : 0 < m i := (a0 i).trans (hm i).1
  -- the data at `e`
  obtain ⟨D, hD⟩ : ∃ D : ℝ → Fin K × Bool → ℕ, D = fun e g => fails (a g.1) (side r B g) e := ⟨_, rfl⟩
  obtain ⟨T, hT⟩ : ∃ T : ℝ → Fin K × Bool → ℝ, T = fun e g => 1 / (e * a g.1) := ⟨_, rfl⟩
  have hDpos : ∀ᶠ e in 𝓝[>] (0 : ℝ), ∀ g, 0 < D e g := by
    rw [hD]; exact eventually_all.mpr fun g => (fails_limits (a0 g.1) _).1
  have hTpos : ∀ᶠ e in 𝓝[>] (0 : ℝ), ∀ g, 0 < T e g := by
    filter_upwards [self_mem_nhdsWithin] with e e0 g
    have := a0 g.1
    have e0 : (0 : ℝ) < e := e0
    rw [hT]; positivity
  -- the log-likelihood less a number, at the log rate `√e x` and the variance `e s`
  obtain ⟨f, hfe⟩ : ∃ f : ℝ → ℝ → ℝ → ℝ, ∀ s e x, f s e x = (expData (D e) (T e)).logLik (fun _ => √e * x) (law (e * s)) -
    ∑ g, (D e g * log (D e g / T e g) - D e g) := ⟨_, fun _ _ _ => rfl⟩
  have conc (s : ℝ) (hs : 0 < s) : ∀ᶠ e in 𝓝[>] (0 : ℝ), ConcaveOn ℝ univ (f s e) := by
    filter_upwards [hDpos, self_mem_nhdsWithin] with e h1 e0
    have e0 : (0 : ℝ) < e := e0
    have c := (strict (D e) (T e) (exp_spans (⟨0, hK⟩, true) (h1 _)) (e * s) (by positivity)).concaveOn
    refine ⟨convex_univ, fun x _ y _ u v hu hv huv => ?_⟩
    have k := c.2 (exp_range (D e) (T e) fun _ => √e * x) (exp_range (D e) (T e) fun _ => √e * y) hu hv huv
    have eq : (u • (fun _ : Unit => √e * x) + v • fun _ : Unit => √e * y) = fun _ => √e * (u • x + v • y) := by
      ext; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
    rw [eq] at k
    simp only [hfe, smul_eq_mul] at k ⊢
    obtain ⟨S, hS⟩ : ∃ S, S = ∑ g, (D e g * log (D e g / T e g) - D e g) := ⟨_, rfl⟩
    rw [← hS]
    have : u * S + v * S = S := by rw [← add_mul, huv, one_mul]
    nlinarith
  have lim (s : ℝ) (hs : 0 < s) (x : ℝ) :
      Tendsto (fun e => f s e x) (𝓝[>] 0) (𝓝 (F K r B s - x ^ 2 * ∑ j, 1 / (a j + s))) := by
    have h1 : Tendsto (fun e => ∑ g : Fin K × Bool, (D e g * (√e * x) + psi (law (e * s)) (D e g) (T e g * exp (√e * x)) -
        (D e g * log (D e g / T e g) - D e g))) (𝓝[>] 0)
        (𝓝 (∑ g : Fin K × Bool, (1 / 2 * log (a g.1 / (a g.1 + s)) - (x - side r B g) ^ 2 / (2 * (a g.1 + s))))) := by
      refine tendsto_finsetSum _ fun g _ => ?_
      obtain ⟨l1, l2, l3⟩ := fails_limits (a0 g.1) (side r B g)
      refine group_limit hM hf (a0 g.1) hs (D := fun e => D e g) (T := fun e => T e g) (hDpos.mono fun e h => h g)
        (hTpos.mono fun e h => h g) ?_ ?_ x
      · rw [hD]; exact l2
      · rw [hD, hT]; exact l3
    have e1 : ∑ g : Fin K × Bool, (1 / 2 * log (a g.1 / (a g.1 + s)) - (x - side r B g) ^ 2 / (2 * (a g.1 + s))) =
        F K r B s - x ^ 2 * ∑ j, 1 / (a j + s) := by
      unfold F
      rw [Fintype.sum_prod_type, Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Fintype.sum_bool]
      unfold side
      simp only [aj, ite_true, Bool.false_eq_true, ite_false]
      have sq : √(B * a j) ^ 2 = B * a j := sq_sqrt (by have := a0 j; positivity)
      have := a0 j
      have e2 : (x - √(B * a j)) ^ 2 / (2 * (a j + s)) + (x - -√(B * a j)) ^ 2 / (2 * (a j + s)) =
          B * a j / (a j + s) + x ^ 2 * (1 / (a j + s)) := by
        rw [← add_div, show (x - √(B * a j)) ^ 2 + (x - -√(B * a j)) ^ 2 = 2 * x ^ 2 + 2 * √(B * a j) ^ 2 by ring, sq]
        field_simp; ring
      linarith
    rw [e1] at h1
    refine h1.congr' ?_
    filter_upwards [hDpos, hTpos] with e h2 h3
    rw [hfe, exp_logLik h2 h3, Finset.sum_sub_distrib]
  have Q0 (s : ℝ) (hs : 0 < s) : 0 < ∑ j, 1 / (a j + s) :=
    Finset.sum_pos (fun j _ => by have := a0 j; positivity) ⟨⟨0, hK⟩, Finset.mem_univ _⟩
  -- for small `e`: lower at the ends for all rates, than inside at one
  have ends : ∀ᶠ e in 𝓝[>] (0 : ℝ), ∀ i, (∀ x, f (a i) e x < f (m i) e 0) ∧ ∀ x, f (a i * r) e x < f (m i) e 0 := by
    refine eventually_all.mpr fun i => ?_
    obtain ⟨δ, hδ⟩ : ∃ δ, δ = (F K r B (m i) - max (F K r B (a i)) (F K r B (a i * r))) / 2 := ⟨_, rfl⟩
    have δ0 : 0 < δ := by rw [hδ]; have := max_lt (m1 i) (m2 i); linarith
    have b1 := le_max_left (F K r B (a i)) (F K r B (a i * r))
    have b2 := le_max_right (F K r B (a i)) (F K r B (a i * r))
    have p2 : 0 < a i * r := mul_pos (a0 i) r0
    have l0 := lim (m i) (m0 i) 0
    norm_num at l0
    filter_upwards [concave_limit (conc _ (a0 i)) (Q0 _ (a0 i)) (lim _ (a0 i)) δ0,
      concave_limit (conc _ p2) (Q0 _ p2) (lim _ p2) δ0,
      l0.eventually (lt_mem_nhds (show F K r B (m i) - δ < F K r B (m i) by linarith))] with e c1 c2 c3
    exact ⟨fun x => by linarith [c1 x], fun x => by linarith [c2 x]⟩
  obtain ⟨e, ⟨he1, he2, he3⟩, e0⟩ := ((hDpos.and (hTpos.and ends)).and self_mem_nhdsWithin).exists
  have e0 : (0 : ℝ) < e := e0
  have s0 := sqrt_pos.mpr e0
  refine ⟨D e, T e, fun g => ⟨he1 g, he2 g⟩, ?_⟩
  obtain ⟨d, hd⟩ : ∃ d, d = expData (D e) (T e) := ⟨_, rfl⟩
  have sp : d.Spans := by rw [hd]; exact exp_spans (⟨0, hK⟩, true) (he1 _)
  have ns : ∀ v, ¬ d.Separates v := by rw [hd]; exact exp_not_separates _ _
  have top := best (D e) (T e) (hd ▸ sp) (hd ▸ ns)
  have rng (φ) : φ ∈ d.range := by rw [hd]; exact exp_range _ _ φ
  rw [← hd] at top ⊢
  have back (s x : ℝ) : f s e x = d.logLik (fun _ => √e * x) (law (e * s)) - ∑ g, (D e g * log (D e g / T e g) - D e g) := by
    rw [hfe, hd]
  have any (φ : Unit → ℝ) : ∃ x, φ = fun _ => √e * x := ⟨φ () / √e, by ext; field_simp⟩
  have bdd (θ : ℝ) (hθ : 0 ≤ θ) : BddAbove (range fun φ : d.range => d.logLik φ (law θ)) := by
    obtain ⟨φ, -, t, ht, h⟩ := top {θ} isCompact_singleton (singleton_nonempty _) (by simpa using hθ)
    exact ⟨_, by rintro _ ⟨φ', rfl⟩; exact h φ' φ'.2 θ rfl⟩
  have le_best (θ : ℝ) (hθ : 0 ≤ θ) (φ) (hφ : φ ∈ d.range) : d.logLik φ (law θ) ≤ bestAt d law θ :=
    le_ciSup (bdd θ hθ) ⟨φ, hφ⟩
  have peak (i : Fin K) : ∃ θ ∈ Ioo (e * a i) (e * (a i * r)), ∃ φ ∈ d.range, ∀ φ' ∈ d.range,
      ∀ θ' ∈ Icc (e * a i) (e * (a i * r)), d.logLik φ' (law θ') ≤ d.logLik φ (law θ) := by
    have ai := a0 i
    have o1 : e * a i < e * m i := mul_lt_mul_of_pos_left (hm i).1 e0
    have o2 : e * m i < e * (a i * r) := mul_lt_mul_of_pos_left (hm i).2 e0
    obtain ⟨φ, hφ, θ, hθ, h⟩ := top (Icc (e * a i) (e * (a i * r))) isCompact_Icc (nonempty_Icc.mpr (o1.trans o2).le)
      fun θ hθ => (by positivity : 0 ≤ e * a i).trans hθ.1
    have hmid := h (fun _ => √e * 0) (rng _) (e * m i) ⟨o1.le, o2.le⟩
    obtain ⟨x, hx⟩ := any φ
    refine ⟨θ, ⟨lt_of_le_of_ne hθ.1 fun hh => ?_, lt_of_le_of_ne hθ.2 fun hh => ?_⟩, φ, hφ, h⟩
    · have k := (he3 i).1 x
      rw [back, back, ← hx, hh] at k
      linarith
    · have k := (he3 i).2 x
      rw [back, back, ← hx, ← hh] at k
      linarith
  choose θ hθ φ hφ hbest using peak
  have pos (i) : 0 < e * a i := mul_pos e0 (a0 i)
  have eqb (i) : d.logLik (φ i) (law (θ i)) = bestAt d law (θ i) := by
    refine le_antisymm (le_best _ ((pos i).trans (hθ i).1).le _ (hφ i)) ?_
    have : Nonempty d.range := ⟨⟨φ i, hφ i⟩⟩
    exact ciSup_le fun φ' => hbest i φ' φ'.2 _ ⟨(hθ i).1.le, (hθ i).2.le⟩
  have ne : Nonempty d.range := ⟨⟨fun _ => 0, rng _⟩⟩
  -- at the ends the best is attained, and lower
  have low (i : Fin K) (t : ℝ) (ht : t = e * a i ∨ t = e * (a i * r)) : bestAt d law t < bestAt d law (θ i) := by
    have ai := a0 i
    have t0 : 0 ≤ t := by rcases ht with h | h <;> rw [h] <;> positivity
    obtain ⟨φ', hφ', t', ht', h⟩ := top {t} isCompact_singleton (singleton_nonempty _) (by simpa using t0)
    rw [mem_singleton_iff.mp ht'] at h
    have b1 : bestAt d law t ≤ d.logLik φ' (law t) := ciSup_le fun φ'' => h φ'' φ''.2 t rfl
    have o1 : e * a i < e * m i := mul_lt_mul_of_pos_left (hm i).1 e0
    have o2 : e * m i < e * (a i * r) := mul_lt_mul_of_pos_left (hm i).2 e0
    have hmid := hbest i (fun _ => √e * 0) (rng _) (e * m i) ⟨o1.le, o2.le⟩
    obtain ⟨x, hx⟩ := any φ'
    rw [← eqb i]
    refine b1.trans_lt (lt_of_lt_of_le ?_ hmid)
    rcases ht with h | h
    · have k := (he3 i).1 x
      rw [back, back, ← hx, ← h] at k; linarith
    · have k := (he3 i).2 x
      rw [back, back, ← hx, ← h] at k; linarith
  refine ⟨fun i => e * a i, θ, fun i => e * (a i * r), fun i => ⟨pos i, (hθ i).1, (hθ i).2⟩, fun i j hij => ?_, fun i =>
    ⟨fun t ht => ?_, low i _ (.inl rfl), low i _ (.inr rfl), φ i, hφ i, eqb i, ?_⟩⟩
  · refine mul_lt_mul_of_pos_left ?_ e0
    have h1 : a i * r ^ 2 ≤ a j := by
      rw [ha]; simp only; rw [← pow_add]
      exact pow_le_pow_right₀ r1.le (by have : (i : ℕ) < j := hij; omega)
    have h2 : a i * r < a i * r ^ 2 := mul_lt_mul_of_pos_left (by nlinarith) (a0 i)
    linarith
  · rw [← eqb i]
    exact ciSup_le fun φ' => hbest i φ' φ'.2 t ht
  · have nb : ∀ᶠ x in 𝓝 (φ i, θ i), x.2 ∈ Icc (e * a i) (e * (a i * r)) :=
      (continuous_snd.tendsto (φ i, θ i)).eventually (Icc_mem_nhds (hθ i).1 (hθ i).2)
    refine mem_nhdsWithin_of_mem_nhds ?_
    filter_upwards [nb] with x hx
    exact hbest i x.1 (rng _) x.2 hx

/-- **Theorem 14** of `frailty.rst`. Take an Exponential baseline without covariates and a gamma, lognormal or inverse
Gaussian frailty. For every `K` there are `2 K` groups for which the best log-likelihood at `θ` has at least `K` peaks
in `θ > 0`, and each is a peak of the log-likelihood over all parameters too. -/
theorem any_number_of_peaks (K : ℕ) :
    (∃ (D : Fin K × Bool → ℕ) (T : Fin K × Bool → ℝ), (∀ g, 0 < D g ∧ 0 < T g) ∧ HasPeaks (expData D T) gammaLaw K) ∧
    (∃ (D : Fin K × Bool → ℕ) (T : Fin K × Bool → ℝ), (∀ g, 0 < D g ∧ 0 < T g) ∧ HasPeaks (expData D T) lognormalLaw K) ∧
    ∃ (D : Fin K × Bool → ℕ) (T : Fin K × Bool → ℝ), (∀ g, 0 < D g ∧ 0 < T g) ∧ HasPeaks (expData D T) invGaussLaw K :=
  ⟨peaks_of_law gamma_mixes flat_gamma (fun _ _ hs _ hθ => gamma_strict _ hs hθ)
      fun _ _ hs hn _ hS h0 hp => FrailtyGamma.gamma_best_bounded _ hs hn hS h0 hp,
    peaks_of_law lognormal_mixes flat_lognormal (fun _ _ hs _ hθ => lognormal_strict _ hs hθ)
      fun _ _ hs hn _ hS h0 hp => FrailtyLognormal.lognormal_best_bounded _ hs hn hS h0 hp,
    peaks_of_law invGauss_mixes flat_invGauss (fun _ _ hs _ hθ => invGauss_strict _ hs hθ)
      fun _ _ hs hn _ hS h0 hp => FrailtyInvGaussBest.invGauss_best_bounded _ hs hn hS h0 hp⟩

#print axioms any_number_of_peaks

end Surpyval.FrailtyPeaks
