import SurpyvalProofs.TruncatedRegressionsOnePeak
import SurpyvalProofs.TruncatedRegressionsWindow
import SurpyvalProofs.TruncatedRegressionsNormalHazard

/-!
# The shape held, and units watched from the start

What the first files on `docs/proofs/truncated_regressions.rst` leave open:

* the Exponential, whose hazard is constant in the age `v`, with `b` held at 0: its row, the tangents of Lemmas 6, 8 and 9 there, and Theorems 4 and 5 over any set of parameters, all of `k`
  for it;
* Lemma 8 (b) and Lemma 12 for a unit that was watched from the start;
* Theorem 1 in each law's own coordinates, and that the log-likelihood is continuous in them.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave WeibullRegressions

/-! ## Theorems 4 and 5 over any set of parameters -/

section any
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {M : Set E} {ℓ : E → ℝ} {I : Type*} {cells : I → Cell E}

/-- **Theorem 4 (1)** over any set `M` of parameters that the cells cover: `b > 0`, or all of `k` where `b` is held. -/
theorem verified_gap_any (cover : ∀ θ ∈ M, ∃ i, θ ∈ (cells i).set) {S : Set E} {T : ℝ} (hS : ∀ θ ∈ S, ℓ θ ≤ T)
    (hc : ∀ i, (cells i).set ⊆ S ∨ ∃ pl pl', IsCeiling (cells i) M ℓ pl pl' ∧ (∀ k, pl' k ≤ 0) ∧ ∀ j, pl j ≤ T) :
    (∀ θ ∈ M, ℓ θ ≤ T) ∧ ∀ fit, ∀ θ ∈ M, ℓ θ - ℓ fit ≤ T - ℓ fit := by
  have main : ∀ θ ∈ M, ℓ θ ≤ T := fun θ hθ => by
    obtain ⟨i, hi⟩ := cover θ hθ
    rcases hc i with h | ⟨pl, pl', h1, h2, h3⟩
    · exact hS θ (h hi)
    · exact le_of_ceiling h1 h2 h3 hi hθ
  exact ⟨main, fun fit θ hθ => by linarith [main θ hθ]⟩

/-- **Theorem 4 (2)** over any set `M` of parameters: each cell is a bounded one in `M` (no direction), or has a ceiling below the value of the fit. -/
theorem verified_exists_any (hℓ : ContinuousOn ℓ M) [Finite I] (cover : ∀ θ ∈ M, ∃ i, θ ∈ (cells i).set) {fit : E} (hf : fit ∈ M)
    (hc : ∀ i, ((cells i).K = 0 ∧ (cells i).set ⊆ M) ∨ ∃ pl pl', IsCeiling (cells i) M ℓ pl pl' ∧ (∀ k, pl' k ≤ 0) ∧ ∀ j, pl j < ℓ fit) :
    ∃ best ∈ M, ∀ θ ∈ M, ℓ θ ≤ ℓ best := by
  let near : Set I := {i | (cells i).K = 0 ∧ (cells i).set ⊆ M}
  let U : Set E := ⋃ i ∈ near, (cells i).set
  have hU : IsCompact U := (Set.toFinite near).isCompact_biUnion fun i hi => (cells i).compact_of_no_direction hi.1
  have hUb : U ⊆ M := iUnion₂_subset fun i hi => hi.2
  have out : ∀ θ ∈ M, θ ∉ U → ℓ θ < ℓ fit := fun θ hθ hn => by
    obtain ⟨i, hi⟩ := cover θ hθ
    rcases hc i with h | ⟨pl, pl', h1, h2, h3⟩
    · exact absurd (mem_iUnion₂.2 ⟨i, h, hi⟩) hn
    · obtain ⟨w, w', hw, rfl⟩ := hi
      refine (h1 w w' hw hθ).trans_lt ?_
      have a : ∑ j, w j * pl j < ∑ j, w j * ℓ fit := by
        obtain ⟨j, hj⟩ : ∃ j, 0 < w j := by
          by_contra hz; push Not at hz
          have : ∑ j, w j ≤ 0 := Finset.sum_nonpos fun j _ => hz j
          rw [hw.one] at this; linarith
        exact Finset.sum_lt_sum (fun j _ => mul_le_mul_of_nonneg_left (h3 j).le (hw.pos j)) ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left (h3 j) hj⟩
      have c0 : ∑ k, w' k * pl' k ≤ 0 := Finset.sum_nonpos fun k _ => mul_nonpos_of_nonneg_of_nonpos (hw.pos' k) (h2 k)
      rw [← Finset.sum_mul, hw.one, one_mul] at a; linarith
  have hfU : fit ∈ U := by by_contra h; exact lt_irrefl _ (out fit hf h)
  obtain ⟨best, hb, hmax⟩ := hU.exists_isMaxOn ⟨fit, hfU⟩ (hℓ.mono hUb)
  refine ⟨best, hUb hb, fun θ hθ => ?_⟩
  by_cases h : θ ∈ U
  · exact hmax h
  · exact (out θ hθ h).le.trans (hmax hfU)

/-- **Theorem 5** over any set `M` of parameters: along the direction of a cell a member stays in `M` for a while on both sides. -/
theorem no_highest_of_cells_any (cover : ∀ θ ∈ M, ∃ i, θ ∈ (cells i).set) {θ1 : E} (h1 : θ1 ∈ M)
    (hc : ∀ i, (∃ T < ℓ θ1, ∀ θ ∈ (cells i).set, θ ∈ M → ℓ θ ≤ T) ∨
      ∃ d, ∀ θ ∈ (cells i).set, θ ∈ M → (∀ᶠ t : ℝ in 𝓝 0, θ + t • d ∈ M) ∧ ∃ s ≠ 0, HasDerivAt (fun t : ℝ => ℓ (θ + t • d)) s 0) :
    ¬∃ best ∈ M, ∀ θ ∈ M, ℓ θ ≤ ℓ best := by
  rintro ⟨best, hb, hmax⟩
  obtain ⟨i, hi⟩ := cover best hb
  rcases hc i with ⟨T, hT, h⟩ | ⟨d, h⟩
  · exact absurd (hmax θ1 h1) (not_le.2 ((h best hi hb).trans_lt hT))
  · obtain ⟨stay, s, hs, hd⟩ := h best hi hb
    refine hs (IsLocalMax.hasDerivAt_eq_zero ?_ hd)
    filter_upwards [stay] with t ht
    simpa using hmax _ ht

end any

/-! ## The hazard from a finite age, at any shape -/

/-- The hazard run through from `x` to `y`: 0 for no way. -/
noncomputable def hazOver (μ b x y : ℝ) : ℝ := ∫ v in x..y, exp (μ + b * v)

lemma hazOver_eq {x y : ℝ} (h : x < y) (μ b : ℝ) : hazOver μ b x y = hazIn μ b x y := by
  rw [hazIn, JE_coe, exp_add, J, exp_log (whole_pos h b), tiltInt_stretch h, ← intervalIntegral.integral_const_mul]
  exact intervalIntegral.integral_congr fun v _ => exp_add _ _

lemma hazOver_self (μ b x : ℝ) : hazOver μ b x x = 0 := intervalIntegral.integral_same

lemma hazOver_add (μ b x y z : ℝ) : hazOver μ b x y + hazOver μ b y z = hazOver μ b x z :=
  intervalIntegral.integral_add_adjacent_intervals ((by fun_prop : Continuous fun v => exp (μ + b * v)).intervalIntegrable _ _)
    ((by fun_prop : Continuous fun v => exp (μ + b * v)).intervalIntegrable _ _)

/-- For an Exponential, with `b = 0`. -/
lemma hazOver_constant (μ x y : ℝ) : hazOver μ 0 x y = exp μ * (y - x) := by simp [hazOver, mul_comm]

/-- `J` is above its tangents at every `b`, for a finite start. -/
lemma J_tangent {x y : ℝ} (h : x < y) (b b0 : ℝ) : J x y b0 + meanIn x y b0 * (b - b0) ≤ J x y b := by
  have := concave_le_tangent (J_convex h).convexOn.neg (mem_univ b0) (mem_univ b) (J_slopes h b0).1.neg.hasFDerivAt
  simp only [Pi.neg_apply, ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul] at this
  linarith

/-- **Lemma 6** at every shape, 0 included, for a unit that came at a finite age. -/
theorem hazard_tangent_any {x y : ℝ} (h : x < y) (μ μ0 b b0 : ℝ) :
    -hazOver μ b x y ≤ -hazOver μ0 b0 x y * (1 + (μ - μ0) + meanIn x y b0 * (b - b0)) ∧ -hazOver μ b x y ≤ 0 := by
  rw [hazOver_eq h, hazOver_eq h]
  refine ⟨?_, neg_nonpos.2 (exp_pos _).le⟩
  have t := J_tangent h b b0
  have e := add_one_le_exp (μ + J x y b - (μ0 + J x y b0))
  have p := exp_pos (μ0 + J x y b0)
  have k : hazIn μ b x y = hazIn μ0 b0 x y * exp (μ + J x y b - (μ0 + J x y b0)) := by rw [hazIn, hazIn, ← exp_add]; simp only [JE_coe]; ring_nf
  rw [k, neg_mul, neg_le_neg_iff]
  exact mul_le_mul_of_nonneg_left (by linarith) p.le

/-- The tangent `τ` of the log hazard of a window with a finite start. -/
noncomputable def windowTangentAny (l r μ0 b0 μ b : ℝ) : ℝ := μ0 + J l r b0 + (μ - μ0) + meanIn l r b0 * (b - b0)

/-- **Lemma 8 (a)** at every shape, 0 included, for a window with two finite ends. -/
theorem window_tangent_any {l r : ℝ} (hlr : l < r) (μ μ0 b b0 : ℝ) : q (μ + J l r b) ≤ q (windowTangentAny l r μ0 b0 μ b) :=
  q_anti.antitone (by have := J_tangent hlr b b0; unfold windowTangentAny; linarith)

/-- **Lemma 8 (b)** at every shape, 0 included, for a window with two finite ends. -/
theorem window_split_any {l s r : ℝ} (hlr : l < r) (μ μ0 b b0 : ℝ) :
    let H0 := hazIn μ0 b0 l r
    q (μ + J l r b) - hazOver μ b l s ≤ -windowTangentAny l r μ0 b0 μ b + chi H0 - chiSlope H0 * H0 + chiSlope H0 * hazOver μ b s r - (1 - chiSlope H0) * hazOver μ b l s ∧
      0 < chiSlope H0 ∧ chiSlope H0 < 1 / 2 := by
  intro H0
  have p0 : 0 < H0 := exp_pos _
  obtain ⟨-, -, cc, sl⟩ := smallest_lemma5
  obtain ⟨d, c0, c1, -⟩ := sl H0 p0
  refine ⟨?_, c0, c1⟩
  have p : 0 < hazIn μ b l r := exp_pos _
  have a := concave_le_tangent cc.concaveOn (mem_Ioi.2 p0) (mem_Ioi.2 p) d.hasFDerivAt
  simp only [ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul] at a
  have e : chi (hazIn μ b l r) = μ + J l r b + q (μ + J l r b) := chi_exp _
  have t := J_tangent hlr b b0
  have h : hazIn μ b l r = hazOver μ b l s + hazOver μ b s r := by rw [hazOver_add, hazOver_eq hlr]
  rw [e, h] at a
  unfold windowTangentAny
  nlinarith

/-- **Lemma 9** at every shape up to `b1`, 0 included, for a unit that came at a finite age. -/
theorem exact_failure_held_any {l s r b b1 : ℝ} (hls : l < s) (hsr : s ≤ r) (hbb : b ≤ b1) (μ n : ℝ) :
    smallRow ⟨.at s, l, r, n⟩ μ b ≤ b * s - J l r b + topAt (ratioTo l s r b1) ∧
      (ratioTo l s r b1 ≤ 2 → smallRow ⟨.at s, l, r, n⟩ μ b ≤ b * s - J l r b) ∧
      smallRow ⟨.at s, l, ⊤, n⟩ μ b ≤ b * s - J l s b - 1 := by
  -- moving every age by `c` and `μ` by `-b c` is a change of the shape's sign for no-one: the ratio rises with the shape at every shape
  have rat : 1 ≤ ratioTo l s r b ∧ ratioTo l s r b ≤ ratioTo l s r b1 := by
    rcases hsr.eq_or_lt with rfl | hsr
    · simp [ratioTo]
    -- its log has the slope `mean_lr - mean_ls ≥ 0`
    have hlr := hls.trans hsr
    have int : ∀ b x y, IntervalIntegrable (fun v => exp (b * v)) volume x y := fun b x y => (by fun_prop : Continuous fun v => exp (b * v)).intervalIntegrable _ _
    let I : ℝ → ℝ → ℝ → ℝ := fun b x y => ∫ v in x..y, exp (b * v)
    have pos : ∀ b x y, x < y → 0 < I b x y := fun b x y h => by have := whole_pos h b; rwa [tiltInt_stretch h] at this
    have e : ∀ b, ratioTo l s r b = 1 + I b s r / I b l s := fun b => by
      have h1 := pos b l s hls; have h2 := pos b l r hlr
      have h3 : I b l r = I b l s + I b s r := (intervalIntegral.integral_add_adjacent_intervals (int b l s) (int b s r)).symm
      rw [ratioTo, JE_coe, JE_coe, J_eq hls, J_eq hlr, exp_sub, exp_log h1, exp_log h2]
      show I b l r / I b l s = _
      rw [h3, add_div, div_self h1.ne']
    rw [e, e]
    refine ⟨by have := div_pos (pos b s r hsr) (pos b l s hls); linarith, ?_⟩
    rw [add_le_add_iff_left, div_le_div_iff₀ (pos b l s hls) (pos b1 l s hls)]
    have k := sub_nonneg.2 hbb
    have up : exp ((b1 - b) * s) * I b s r ≤ I b1 s r := by
      show _ * ∫ v in s..r, _ ≤ _
      rw [← intervalIntegral.integral_const_mul]
      refine intervalIntegral.integral_mono_on hsr.le ((int b s r).const_mul _) (int b1 s r) fun v hv => ?_
      rw [← exp_add]; exact exp_le_exp.2 (by nlinarith [hv.1, mul_le_mul_of_nonneg_left hv.1 k])
    have dn : I b1 l s ≤ exp ((b1 - b) * s) * I b l s := by
      show _ ≤ _ * ∫ v in l..s, _
      rw [← intervalIntegral.integral_const_mul]
      refine intervalIntegral.integral_mono_on hls.le (int b1 l s) ((int b l s).const_mul _) fun v hv => ?_
      rw [← exp_add]; exact exp_le_exp.2 (by nlinarith [hv.2, mul_le_mul_of_nonneg_left hv.2 k])
    have p1 := pos b s r hsr; have p2 := pos b l s hls
    calc I b s r * I b1 l s ≤ I b s r * (exp ((b1 - b) * s) * I b l s) := mul_le_mul_of_nonneg_left dn p1.le
      _ = exp ((b1 - b) * s) * I b s r * I b l s := by ring
      _ ≤ I b1 s r * I b l s := mul_le_mul_of_nonneg_right up p2.le
  obtain ⟨r1, rm⟩ := rat
  set ρ := ratioTo l s r b with hρ
  have ρ0 : 0 < ρ := one_pos.trans_le r1
  set u := hazIn μ b l r with hu
  have u0 : 0 < u := exp_pos _
  have low : hazIn μ b l s = u / ρ := by
    rw [hu, hρ, hazIn, hazIn, ratioTo, ← exp_sub]; congr 1; ring
  have row : smallRow ⟨.at s, l, r, n⟩ μ b = b * s - J l r b + (chi u - u / ρ) := by
    have e : chi u = μ + J l r b + q (μ + J l r b) := chi_exp _
    simp only [smallRow, atEnd_coe, JE_coe]
    rw [low, e]; ring
  obtain ⟨-, -, cc, sl⟩ := smallest_lemma5
  refine ⟨?_, fun h2 => ?_, ?_⟩
  · have a := concave_le_tangent cc.concaveOn (mem_Ioi.2 ρ0) (mem_Ioi.2 u0) (sl ρ ρ0).1.hasFDerivAt
    simp only [ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul] at a
    have k : (chiSlope ρ - 1 / ρ) * u ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by linarith [(sl ρ ρ0).2.2.2]) u0.le
    have t := topAt_mono ρ0 rm
    have e : u / ρ = 1 / ρ * u := by ring
    rw [row, e]
    have : chi u - 1 / ρ * u ≤ topAt ρ := by unfold topAt; nlinarith
    linarith
  · have a := chi_half u0
    have : u / 2 ≤ u / ρ := div_le_div_of_nonneg_left u0.le ρ0 (rm.trans h2)
    rw [row]; linarith
  · have e : hazIn μ b l s = exp (μ + J l s b) := rfl
    have := add_one_le_exp (μ + J l s b)
    simp only [smallRow, atEnd_top]
    rw [e]; linarith

/-! ## The Exponential -/

/-- The chance that an Exponential with the rate `e^μ` lives to the age `v`. -/
noncomputable def expAlive (μ : ℝ) : EReal → ℝ
  | ⊥ => 1
  | ⊤ => 0
  | (v : ℝ) => exp (-(exp μ * v))

@[simp] lemma expAlive_top (μ : ℝ) : expAlive μ ⊤ = 0 := rfl
@[simp] lemma expAlive_coe (μ v : ℝ) : expAlive μ (v : EReal) = exp (-(exp μ * v)) := rfl

/-- What a row adds under an Exponential, `v` the age itself: the log of the chance of its range, or of the density, given its window. -/
noncomputable def expTerm (row : LineRow) (μ : ℝ) : ℝ :=
  (match row.seen with
    | .at y => log (exp μ * expAlive μ y)
    | .within A B => log (expAlive μ A - expAlive μ B)) - log (expAlive μ row.l - expAlive μ row.r)

lemma log_exp_chance {A : ℝ} {B : EReal} (hAB : A < B) (μ : ℝ) :
    log (expAlive μ A - expAlive μ B) = -(exp μ * A) + atEnd (fun e => -q (μ + J A e 0)) B := by
  induction B with
  | bot => exact absurd hAB (not_lt.2 bot_le)
  | top => simp
  | coe e =>
    have h := EReal.coe_lt_coe_iff.1 hAB
    have e1 : exp (μ + J A e 0) = exp μ * (e - A) := by rw [exp_add, J_zero h, exp_log (sub_pos.2 h)]
    have e2 : expAlive μ A - expAlive μ e = exp (-(exp μ * A)) * (1 - exp (-exp (μ + J A e 0))) := by
      simp only [expAlive_coe]
      rw [e1, mul_sub, mul_one, ← exp_add]; congr 2; ring_nf
    rw [e2, log_mul (exp_pos _).ne' (seen_pos _).ne', log_exp]; simp only [atEnd_coe, q]; ring

/-- **The row of an Exponential** in the page's coordinates, with `b = 0`: `[μ] - H_ls + [g(t_se)] - [g(t_lr)]`. Every unit comes at a finite age, 0 for one watched from the start. -/
theorem exponential_row {l : ℝ} {r : EReal} {n μ : ℝ} (hlr : (l : EReal) < r) :
    (∀ s : ℝ, expTerm ⟨.at s, l, r, n⟩ μ = μ - hazOver μ 0 l s - atEnd (fun r => -q (μ + J l r 0)) r) ∧
      ∀ (s : ℝ) (e : EReal), s < e → expTerm ⟨.within s e, l, r, n⟩ μ = -hazOver μ 0 l s + atEnd (fun e => -q (μ + J s e 0)) e - atEnd (fun r => -q (μ + J l r 0)) r := by
  refine ⟨fun s => ?_, fun s e hse => ?_⟩
  · show log (exp μ * expAlive μ s) - log (expAlive μ l - expAlive μ r) = _
    rw [log_exp_chance hlr, hazOver_constant]
    simp only [expAlive_coe]
    rw [log_mul (exp_pos _).ne' (exp_pos _).ne', log_exp, log_exp]; ring
  · show log (expAlive μ s - expAlive μ e) - log (expAlive μ l - expAlive μ r) = _
    rw [log_exp_chance hlr, log_exp_chance hse, hazOver_constant]; ring

/-! ## Lemma 8 (b) for a unit watched from the start and not known alive at any age -/

section start
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {c : Cell E} {M : Set E}

/-- **Lemma 8 (b)**, the convex part with `s = -∞`: on a cell with `b > 0` at every point the hazard from the start to `r` has its values at the points, and the slope 0 along each direction
`(μ, β)`, `β ≥ 0`, with `μ + β r ≤ 0`, for a ceiling. -/
theorem hazard_corner_ceiling_start {r : ℝ} (m b : E →L[ℝ] ℝ) (hp : ∀ j, 0 < b (c.P j)) (hd : ∀ k, 0 ≤ b (c.D k) ∧ m (c.D k) + b (c.D k) * r ≤ 0) :
    IsCeiling c M (fun θ => hazIn (m θ) (b θ) ⊥ r) (fun j => hazIn (m (c.P j)) (b (c.P j)) ⊥ r) fun _ => 0 := by
  have pos : c.set ⊆ {θ | 0 < b θ} := cell_induction ((convex_Ioi (0 : ℝ)).linear_preimage b.toLinearMap) hp fun k θ hθ t ht => by
    show 0 < b (θ + t • c.D k)
    rw [map_add, map_smul, smul_eq_mul]; exact add_pos_of_pos_of_nonneg hθ (mul_nonneg ht (hd k).1)
  have cv : ConvexOn ℝ c.set fun θ => hazIn (m θ) (b θ) ⊥ r := by
    refine ⟨c.convex, fun x hx y hy p q' h1 h2 h3 => ?_⟩
    have a : JE ⊥ r (p * b x + q' * b y) ≤ p * JE ⊥ r (b x) + q' * JE ⊥ r (b y) := (JE_convex (B := r) (EReal.bot_lt_coe r)).2 (mem_Ioi.2 (pos hx)) (mem_Ioi.2 (pos hy)) h1 h2 h3
    have d := convexOn_exp.2 (mem_univ (m x + JE ⊥ r (b x))) (mem_univ (m y + JE ⊥ r (b y))) h1 h2 h3
    refine (exp_le_exp.2 ?_).trans d
    simp only [map_add, map_smul, smul_eq_mul]; linarith
  refine sublinear_ceiling cv fun k θ hθ t ht => ?_
  rw [mul_zero, add_zero]
  have b0 : 0 < b θ := pos hθ
  have b1 : b θ ≤ b (θ + t • c.D k) := by rw [map_add, map_smul, smul_eq_mul]; linarith [mul_nonneg ht (hd k).1]
  refine exp_le_exp.2 ?_
  have l := log_le_log b0 b1
  simp only [JE_bot]
  have : m (θ + t • c.D k) + b (θ + t • c.D k) * r ≤ m θ + b θ * r := by
    simp only [map_add, map_smul, smul_eq_mul]; nlinarith [mul_nonneg ht (neg_nonneg.2 (hd k).2)]
  linarith

end start

/-! ## Lemma 12 for a unit watched from the start -/

/-- **Lemma 12** of truncated_regressions.rst for a unit without late entry, `l = -∞`, that ran to `s` in a window without an upper end; for any numbers `z0(v)` with which the three
integrals are finite. -/
theorem ran_on_start {θ : ℝ × ℝ} (h : 0 < θ.2) {y s : ℝ} (hys : y ≤ s) {z0 : ℝ → ℝ} (hz : Measurable z0) (i0 : IntegrableOn (fun v => hazN (z0 v) - z0 v * hazSlope (z0 v)) (Iic y))
    (i1 : IntegrableOn (fun v => hazSlope (z0 v)) (Iic y)) (i2 : IntegrableOn (fun v => v * hazSlope (z0 v)) (Iic y)) :
    logWhole s ⊤ θ - logWhole ⊥ ⊤ θ ≤
        -((∫ v in Iic y, (hazN (z0 v) - z0 v * hazSlope (z0 v))) * √θ.2 + (∫ v in Iic y, hazSlope (z0 v)) * θ.1 + (∫ v in Iic y, v * hazSlope (z0 v)) * θ.2) ∧
      0 < ∫ v in Iic y, (hazN (z0 v) - z0 v * hazSlope (z0 v)) := by
  have t0 := intervalIntegral_tendsto_integral_Iic y i0 tendsto_id
  have t1 := intervalIntegral_tendsto_integral_Iic y i1 tendsto_id
  have t2 := intervalIntegral_tendsto_integral_Iic y i2 tendsto_id
  refine ⟨ge_of_tendsto (((t0.mul_const _).add (t1.mul_const _)).add (t2.mul_const _)).neg ?_, ?_⟩
  · filter_upwards [eventually_lt_atBot y] with x hx
    exact (ran_on h (l := ⊥) bot_le hx hys hz).1
  · have hpos : ∀ v, 0 < hazN (z0 v) - z0 v * hazSlope (z0 v) := fun v => (normal_hazard (z0 v)).2.2.2.1
    refine (setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun v => (hpos v).le) i0).2 ?_
    have : Function.support (fun v => hazN (z0 v) - z0 v * hazSlope (z0 v)) = univ := eq_univ_of_forall fun v => (hpos v).ne'
    rw [this, univ_inter, Real.volume_Iic]; exact ENNReal.zero_lt_top

/-- **Lemma 12**: with the numbers `z0(v) = (μ0 + q0 v) / √q0` of a normal law with `q0 > 0` the three integrals are finite from the start. -/
theorem ran_on_start_numbers {θ0 : ℝ × ℝ} (h0 : 0 < θ0.2) (y : ℝ) :
    let z0 := fun v : ℝ => (θ0.1 + θ0.2 * v) / √θ0.2
    Measurable z0 ∧ IntegrableOn (fun v => hazN (z0 v) - z0 v * hazSlope (z0 v)) (Iic y) ∧ IntegrableOn (fun v => hazSlope (z0 v)) (Iic y) ∧
      IntegrableOn (fun v => v * hazSlope (z0 v)) (Iic y) := by
  intro z0
  have b0 := sqrt_pos.2 h0
  have mz : Measurable z0 := by fun_prop
  -- `z0 = α + β v`, `β > 0`
  set α := θ0.1 / √θ0.2 with hα
  set β := √θ0.2 with hβ
  have ez : ∀ v, z0 v = α + β * v := fun v => (std_eq h0 v).2
  set Z := z0 y with hZ
  have T := tailN_pos Z
  set C := exp (2 * (|θ0.1| + 1) ^ 2 / θ0.2) / tailN Z with hC
  have C0 : 0 < C := by positivity
  -- the density falls as a Gaussian, and so does the hazard before `y`
  have hz : ∀ v ≤ y, hazN (z0 v) ≤ C * exp (-(θ0.2 / 8) * v ^ 2) ∧ z0 v ≤ Z := by
    intro v hv
    have le : z0 v ≤ Z := by rw [hZ, ez, ez]; linarith [mul_le_mul_of_nonneg_left hv b0.le]
    refine ⟨?_, le⟩
    have t : tailN Z ≤ tailN (z0 v) := by simp only [tailN]; linarith [area_strictMono.monotone le]
    have b1 : bell (z0 v) ≤ exp (expo θ0 v) := by
      have e : z0 v ^ 2 / 2 = θ0.1 ^ 2 / (2 * θ0.2) - expo θ0 v := by
        simp only [z0, expo]; rw [div_pow, sq_sqrt h0.le]; field_simp; ring
      have : 0 ≤ θ0.1 ^ 2 / (2 * θ0.2) := by positivity
      simp only [bell]; exact exp_le_exp.2 (by rw [show -z0 v ^ 2 / 2 = -(z0 v ^ 2 / 2) by ring, e]; linarith)
    have b2 := expo_bound h0 (Metric.mem_ball_self (lt_min one_pos (by positivity))) v
    calc hazN (z0 v) = bell (z0 v) / tailN (z0 v) := rfl
      _ ≤ exp (2 * (|θ0.1| + 1) ^ 2 / θ0.2) * exp (-(θ0.2 / 8) * v ^ 2) / tailN Z := div_le_div₀ (by positivity) (b1.trans b2) T t
      _ = _ := by rw [hC]; ring
  set A := hazN Z + |α| + β with hA
  have hzp : ∀ z, 0 < hazN z := fun z => div_pos (exp_pos _) (tailN_pos _)
  have A0 : 0 < A := by have := hzp Z; positivity
  have sl : ∀ v ≤ y, |hazSlope (z0 v)| ≤ C * exp (-(θ0.2 / 8) * v ^ 2) * (A * (1 + |v|)) := by
    intro v hv
    obtain ⟨h1, h2⟩ := hz v hv
    have h3 := hazN_mono.monotone h2
    rw [hazSlope, abs_mul, abs_of_pos (hzp _)]
    refine mul_le_mul h1 ?_ (abs_nonneg _) (by positivity)
    have h4 : |z0 v| ≤ |α| + β * |v| := by rw [ez]; refine (abs_add_le _ _).trans ?_; rw [abs_mul, abs_of_pos b0]
    have h5 : |hazN (z0 v) - z0 v| ≤ hazN Z + (|α| + β * |v|) := (abs_sub _ _).trans (add_le_add (by rwa [abs_of_pos (hzp _)]) h4)
    refine h5.trans ?_
    have := abs_nonneg v; have := abs_nonneg α; have := hzp Z
    rw [hA]; nlinarith [mul_nonneg (abs_nonneg α) (abs_nonneg v), mul_nonneg (hzp Z).le (abs_nonneg v)]
  have g := sq_gauss_integrable (show 0 < θ0.2 / 8 by positivity)
  have dom : ∀ {f : ℝ → ℝ}, Measurable f → ∀ K, (∀ v ≤ y, |f v| ≤ K * ((1 + v ^ 2) * exp (-(θ0.2 / 8) * v ^ 2))) → IntegrableOn f (Iic y) := fun {f} hf K hK =>
    Integrable.mono' (g.const_mul K).integrableOn hf.aestronglyMeasurable ((ae_restrict_mem measurableSet_Iic).mono fun v hv => by rw [Real.norm_eq_abs]; exact hK v hv)
  have m1 : Measurable fun v => hazSlope (z0 v) := measurable_hazSlope.comp mz
  have p1 : ∀ v : ℝ, 1 + |v| ≤ 2 * (1 + v ^ 2) := fun v => by rw [← sq_abs v]; nlinarith [sq_nonneg (|v| - 1), abs_nonneg v]
  have p2 : ∀ v : ℝ, |v| * (1 + |v|) ≤ 2 * (1 + v ^ 2) := fun v => by rw [← sq_abs v]; nlinarith [sq_nonneg (|v| - 1), abs_nonneg v]
  have ex : ∀ v : ℝ, 0 < exp (-(θ0.2 / 8) * v ^ 2) := fun v => exp_pos _
  have s1 : ∀ v ≤ y, |hazSlope (z0 v)| ≤ 2 * C * A * ((1 + v ^ 2) * exp (-(θ0.2 / 8) * v ^ 2)) := fun v hv => (sl v hv).trans (by
    have := mul_le_mul_of_nonneg_left (p1 v) (mul_pos (mul_pos C0 A0) (ex v)).le; linarith)
  have s2 : ∀ v ≤ y, |v * hazSlope (z0 v)| ≤ 2 * C * A * ((1 + v ^ 2) * exp (-(θ0.2 / 8) * v ^ 2)) := fun v hv => by
    rw [abs_mul]
    have a := mul_le_mul_of_nonneg_left (sl v hv) (abs_nonneg v)
    have := mul_le_mul_of_nonneg_left (p2 v) (mul_pos (mul_pos C0 A0) (ex v)).le; linarith
  have i1 := dom m1 _ s1
  have i2 : IntegrableOn (fun v => v * hazSlope (z0 v)) (Iic y) := dom (measurable_id.mul m1) _ s2
  have ih : IntegrableOn (fun v => hazN (z0 v)) (Iic y) := dom (measurable_hazN.comp mz) C fun v hv => by
    rw [abs_of_pos (hzp _)]
    refine (hz v hv).1.trans ?_
    have := mul_le_mul_of_nonneg_left (show (1 : ℝ) ≤ 1 + v ^ 2 by nlinarith [sq_nonneg v]) (mul_pos C0 (ex v)).le; linarith
  refine ⟨mz, ?_, i1, i2⟩
  have := ih.sub ((i1.const_mul α).add (i2.const_mul β))
  refine this.congr (Eventually.of_forall fun v => ?_)
  simp only [Pi.sub_apply, Pi.add_apply]; rw [ez]; ring

/-- **Lemma 12**: so they are with the numbers of any line that rises, `z0(v) = α + β v`, `β > 0`; the package takes such a line. -/
theorem ran_on_start_line (α : ℝ) {β : ℝ} (hβ : 0 < β) (y : ℝ) :
    Measurable (fun v : ℝ => α + β * v) ∧ IntegrableOn (fun v => hazN (α + β * v) - (α + β * v) * hazSlope (α + β * v)) (Iic y) ∧
      IntegrableOn (fun v => hazSlope (α + β * v)) (Iic y) ∧ IntegrableOn (fun v => v * hazSlope (α + β * v)) (Iic y) := by
  have e : ∀ v : ℝ, (α * β + β ^ 2 * v) / √(β ^ 2) = α + β * v := fun v => by rw [sqrt_sq hβ.le]; field_simp
  have := ran_on_start_numbers (θ0 := (α * β, β ^ 2)) (pow_pos hβ 2) y
  simpa only [e] using this

/-! ## Lemma 15 for an Exponential -/

/-- **Lemma 15** of truncated_regressions.rst with the shape held at 0, for an Exponential and a stretch from a finite age: the hazard is `e^μ (B - A)`. Along a direction that moves `μ` at the
speed `a` it has the second slope `a²` times itself; `g(t)`, `t` its log, has `-f y a²`; and where `μ` is within `m` of that of the fit the hazard is between `e^(-m)` and `e^m` times the
fit's. So minus the hazard bends up by at most `-e^(-m)` times what it does at the fit. -/
theorem exponential_bend {A B : ℝ} (hAB : A < B) (μ a t : ℝ) :
    (HasDerivAt (fun t : ℝ => hazOver (μ + t * a) 0 A B) (a * hazOver (μ + t * a) 0 A B) t ∧
      HasDerivAt (fun t : ℝ => a * hazOver (μ + t * a) 0 A B) (a ^ 2 * hazOver (μ + t * a) 0 A B) t) ∧
    (HasDerivAt (fun t : ℝ => -q (μ + t * a + J A B 0)) (a * eps (μ + t * a + J A B 0)) t ∧
      HasDerivAt (fun t : ℝ => a * eps (μ + t * a + J A B 0)) (-(a ^ 2 * qBend (μ + t * a + J A B 0))) t) ∧
    ∀ μh m : ℝ, |μ - μh| ≤ m → exp (-m) * hazOver μh 0 A B ≤ hazOver μ 0 A B ∧ hazOver μ 0 A B ≤ exp m * hazOver μh 0 A B ∧
      -(a ^ 2 * hazOver μ 0 A B) ≤ -(exp (-m) * (a ^ 2 * hazOver μh 0 A B)) := by
  have dl : ∀ c : ℝ, HasDerivAt (fun t : ℝ => μ + t * a + c) a t := fun c => by simpa using (((hasDerivAt_id t).mul_const a).const_add μ).add_const c
  have w := sub_pos.2 hAB
  have dh : HasDerivAt (fun t : ℝ => hazOver (μ + t * a) 0 A B) (a * hazOver (μ + t * a) 0 A B) t := by
    simp only [hazOver_constant]
    have := ((dl 0).exp).mul_const (B - A)
    simp only [add_zero] at this
    exact this.congr_deriv (by ring)
  refine ⟨⟨dh, (dh.const_mul a).congr_deriv (by ring)⟩, ⟨?_, ?_⟩, fun μh m hm => ?_⟩
  · exact (((hasDeriv_q _).comp t (dl _)).neg).congr_deriv (by ring)
  · exact (((hasDeriv_eps _).comp t (dl _)).const_mul a).congr_deriv (by ring)
  · obtain ⟨m1, m2⟩ := abs_le.1 hm
    simp only [hazOver_constant]
    have k1 : exp (-m) * (exp μh * (B - A)) ≤ exp μ * (B - A) := by
      rw [← mul_assoc, ← exp_add]; exact mul_le_mul_of_nonneg_right (exp_le_exp.2 (by linarith)) w.le
    refine ⟨k1, ?_, ?_⟩
    · rw [← mul_assoc, ← exp_add]; exact mul_le_mul_of_nonneg_right (exp_le_exp.2 (by linarith)) w.le
    · have := mul_le_mul_of_nonneg_left k1 (sq_nonneg a); linarith

/-! ## Theorem 1 in each law's own coordinates -/

section rows
variable {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ}

/-- **Theorem 1** of truncated_regressions.rst for the smallest value's law. The cell is one in `(k, b)` with `log b` taken into the constant, `o` the mix of the covariates that is 1 for
every row; a plane for each row is a ceiling of `smallRow` there. -/
theorem small_likelihood_ceiling (hr : ∀ i, (rows i).Legal) {o : Fin p → ℝ} (ho : ∀ i, x i ⬝ᵥ o = 1) {c : Cell ((Fin p → ℝ) × ℝ)} {pl : ι → Fin c.J → ℝ} {pl' : ι → Fin c.K → ℝ}
    (h : ∀ i, IsCeiling c (Members (shapeOf p)) (fun θ => smallRow (rows i) (x i ⬝ᵥ θ.1) θ.2) (pl i) (pl' i)) :
    IsCeiling c (Members (shapeOf p)) (fun θ => lawLik smallF smallDens rows x (outOfConstant o θ)) (fun j => ∑ i, (rows i).n * pl i j) (fun k => ∑ i, (rows i).n * pl' i k) := by
  have a := sum_is_ceiling Finset.univ (fun i _ => (hr i).1.le) fun i _ => h i
  intro w w' hw hM
  show lawLik smallF smallDens rows x (outOfConstant o (c.at w w')) ≤ _
  rw [← smallSum_eq hr ho (show 0 < (c.at w w').2 from hM)]
  exact a w w' hw hM

/-- **Theorem 1** for the normal law: the cell is one in `(b k, b²)`. -/
theorem normal_likelihood_ceiling (hr : ∀ i, (rows i).Legal) {c : Cell ((Fin p → ℝ) × ℝ)} {pl : ι → Fin c.J → ℝ} {pl' : ι → Fin c.K → ℝ}
    (h : ∀ i, IsCeiling c (Members (shapeOf p)) (fun θ => normalRow (rows i) (x i ⬝ᵥ θ.1, θ.2)) (pl i) (pl' i)) :
    IsCeiling c (Members (shapeOf p)) (fun θ => lawLik normF normDens rows x (ofNatural θ)) (fun j => ∑ i, (rows i).n * pl i j) (fun k => ∑ i, (rows i).n * pl' i k) := by
  have a := sum_is_ceiling Finset.univ (fun i _ => (hr i).1.le) fun i _ => h i
  intro w w' hw hM
  show lawLik normF normDens rows x (ofNatural (c.at w w')) ≤ _
  rw [← normalSum_eq hr (show 0 < (c.at w w').2 from hM)]
  exact a w w' hw hM

/-- Every regression has such coordinates, so what is shown for all of them is shown for every parameter value. -/
theorem coordinates_reach_all (o : Fin p → ℝ) {θ : (Fin p → ℝ) × ℝ} (hθ : 0 < θ.2) :
    (∃ y : (Fin p → ℝ) × ℝ, 0 < y.2 ∧ outOfConstant o y = θ) ∧ ∃ y : (Fin p → ℝ) × ℝ, 0 < y.2 ∧ ofNatural y = θ := by
  refine ⟨⟨intoConstant o θ, hθ, by simp [intoConstant, outOfConstant]⟩, toNatural θ, pow_pos hθ 2, ?_⟩
  simp only [ofNatural, toNatural]
  rw [sqrt_sq hθ.le, inv_smul_smul₀ hθ.ne']

/-- **What Theorem 4 (2) asks**: the log-likelihood is continuous where `b > 0`, for the three laws in their own coordinates. -/
theorem likelihood_continuous (hr : ∀ i, (rows i).Legal) (o : Fin p → ℝ) :
    ContinuousOn (lawLik logisF (fun z => logisF z * (1 - logisF z)) rows x) (Members (shapeOf p)) ∧
      ContinuousOn (fun θ => lawLik smallF smallDens rows x (outOfConstant o θ)) (Members (shapeOf p)) ∧
      ContinuousOn (fun θ => lawLik normF normDens rows x (ofNatural θ)) (Members (shapeOf p)) := by
  refine ⟨fun θ hθ => (lawLik_continuousAt logis_tame.toLogConcaveLaw hr hθ).continuousWithinAt, fun θ hθ => ?_, fun θ hθ => ?_⟩
  · have h0 : 0 < θ.2 := hθ
    have c : ContinuousAt (outOfConstant o) θ := by
      unfold outOfConstant
      exact (continuousAt_fst.sub ((continuousAt_snd.log h0.ne').smul continuousAt_const)).prodMk continuousAt_snd
    exact (ContinuousAt.comp (g := lawLik smallF smallDens rows x) (lawLik_continuousAt small_tame.toLogConcaveLaw hr (θ := outOfConstant o θ) h0) c).continuousWithinAt
  · have h0 : 0 < θ.2 := hθ
    have d : ContinuousAt (fun θ : (Fin p → ℝ) × ℝ => √θ.2) θ := continuousAt_snd.sqrt
    have c : ContinuousAt ofNatural θ := by unfold ofNatural; exact ((d.inv₀ (sqrt_pos.2 h0).ne').smul continuousAt_fst).prodMk d
    exact (ContinuousAt.comp (g := lawLik normF normDens rows x) (lawLik_continuousAt norm_tame.toLogConcaveLaw hr (θ := ofNatural θ) (sqrt_pos.2 h0)) c).continuousWithinAt

lemma expAlive_anti (μ : ℝ) {A B : EReal} (h : A < B) (hA : A ≠ ⊥) : 0 < expAlive μ A - expAlive μ B := by
  induction A with
  | bot => exact absurd rfl hA
  | top => exact absurd h (not_lt.2 le_top)
  | coe A =>
    induction B with
    | bot => exact absurd h (not_lt.2 bot_le)
    | top => rw [expAlive_top, sub_zero, expAlive_coe]; exact exp_pos _
    | coe B =>
      rw [expAlive_coe, expAlive_coe]
      exact sub_pos.2 (exp_lt_exp.2 (neg_lt_neg (mul_lt_mul_of_pos_left (EReal.coe_lt_coe_iff.1 h) (exp_pos μ))))

lemma expAlive_continuous (v : EReal) : Continuous fun μ => expAlive μ v := by
  induction v with
  | bot => exact continuous_const
  | top => exact continuous_const
  | coe v => simp only [expAlive_coe]; fun_prop

/-- **Theorem 1** for an Exponential: the cells are in `k` alone, and any planes above the rows add up; and what Theorem 4 (2) asks: the log-likelihood is continuous all over. Every unit
came at a finite age, 0 for one watched from the start. -/
theorem exponential_likelihood (hr : ∀ i, (rows i).Legal) (hl : ∀ i, (rows i).l ≠ ⊥) :
    (∀ {c : Cell (Fin p → ℝ)} {pl : ι → Fin c.J → ℝ} {pl' : ι → Fin c.K → ℝ}, (∀ i, IsCeiling c univ (fun k => expTerm (rows i) (x i ⬝ᵥ k)) (pl i) (pl' i)) →
      IsCeiling c univ (fun k => ∑ i, (rows i).n * expTerm (rows i) (x i ⬝ᵥ k)) (fun j => ∑ i, (rows i).n * pl i j) (fun k => ∑ i, (rows i).n * pl' i k)) ∧
    Continuous fun k : Fin p → ℝ => ∑ i, (rows i).n * expTerm (rows i) (x i ⬝ᵥ k) := by
  refine ⟨fun h => sum_is_ceiling Finset.univ (fun i _ => (hr i).1.le) fun i _ => h i, continuous_finsetSum _ fun i _ => continuous_const.mul ?_⟩
  have t : Continuous fun μ => expTerm (rows i) μ := by
    have w := legal_window (hr i)
    have a := hr i
    have b := hl i
    have c1 : Continuous fun μ => log (expAlive μ (rows i).l - expAlive μ (rows i).r) :=
      ((expAlive_continuous _).sub (expAlive_continuous _)).log fun μ => (expAlive_anti μ w b).ne'
    unfold expTerm
    unfold LineRow.Legal at a
    cases e : (rows i).seen with
    | «at» y => exact ((continuous_exp.mul (expAlive_continuous _)).log fun μ => (mul_pos (exp_pos _) (show 0 < exp (-(exp μ * y)) from exp_pos _)).ne').sub c1
    | within A B =>
      rw [e] at a
      have hA : A ≠ ⊥ := fun h => b (le_bot_iff.1 (h ▸ a.2.1))
      exact (((expAlive_continuous _).sub (expAlive_continuous _)).log fun μ => (expAlive_anti μ a.2.2.1 hA).ne').sub c1
  have d : Continuous fun k : Fin p → ℝ => x i ⬝ᵥ k := (LinearMap.toContinuousLinearMap (dotProductBilin ℝ ℝ (x i))).continuous
  exact t.comp d

end rows

#print axioms verified_exists_any
#print axioms no_highest_of_cells_any
#print axioms window_split_any
#print axioms exact_failure_held_any
#print axioms exponential_row
#print axioms hazard_corner_ceiling_start
#print axioms ran_on_start
#print axioms ran_on_start_numbers
#print axioms ran_on_start_line
#print axioms exponential_bend
#print axioms small_likelihood_ceiling
#print axioms likelihood_continuous
#print axioms exponential_likelihood

end Surpyval.TruncatedRegressions
