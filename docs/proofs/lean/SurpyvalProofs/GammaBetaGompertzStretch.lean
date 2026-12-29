import SurpyvalProofs.GompertzStrip
import SurpyvalProofs.GeneralLogConcave
import SurpyvalProofs.GammaBetaGompertzCeiling

/-!
# The ceiling of a Gompertz

`docs/proofs/gamma_beta_gompertz.rst`, Theorem 12: the log-likelihood of a Gompertz on any rows, with late entry, is a concave function of the shape `s` and `θ = log(rate)` plus a convex function of the shape alone, and what bounds it before the first shape and beyond the last.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzStretch

open GeneralBest GeneralLogConcave GammaBetaGompertzCeiling

/-- The page's `γ(w) = log((e^w - 1) / w)`, which is 0 at 0. -/
noncomputable def climb (w : ℝ) : ℝ := if w = 0 then 0 else log ((exp w - 1) / w)

/-- The integral of `e^{b t}` over a stretch of ages. -/
lemma ageSize_form {p q : ℝ} (hpq : p ≤ q) {b : ℝ} (hb : b ≠ 0) : ageSize p q b = (exp (b * q) - exp (b * p)) / b := by
  have h := gompHaz_integral b 1 hpq
  rw [one_mul, ← ageSize_is] at h
  rw [← h]; unfold gompHaz; rw [ite_eq_right hb, ite_eq_right hb]; ring

lemma ageSize_flat {p q : ℝ} (hpq : p ≤ q) : ageSize p q 0 = q - p := by
  have h := gompHaz_integral 0 1 hpq
  rw [one_mul, ← ageSize_is] at h
  rw [← h]; unfold gompHaz; simp

lemma climb_eq (w : ℝ) : climb w = log (ageSize 0 1 w) := by
  unfold climb
  split_ifs with h
  · rw [h, ageSize_flat zero_le_one]; simp
  · rw [ageSize_form zero_le_one h]; simp

/-- The log of the weighted length of a stretch, as the page writes it. -/
lemma log_ageSize {p q : ℝ} (hpq : p < q) (b : ℝ) : log (ageSize p q b) = b * p + log (q - p) + climb (b * (q - p)) := by
  have w : 0 < q - p := sub_pos.2 hpq
  by_cases hb : b = 0
  · rw [hb, ageSize_flat hpq.le]; simp [climb]
  · have hne : b * (q - p) ≠ 0 := mul_ne_zero hb w.ne'
    have h1 : 0 < ageSize 0 1 (b * (q - p)) := ageSize_pos one_pos _
    rw [climb_eq]
    have e : ageSize p q b = exp (b * p) * ((q - p) * ageSize 0 1 (b * (q - p))) := by
      rw [ageSize_form hpq.le hb, ageSize_form zero_le_one hne]
      have : exp (b * q) = exp (b * p) * exp (b * (q - p) * 1) := by rw [← exp_add]; congr 1; ring
      rw [this]; field_simp; simp
    rw [e, log_mul (exp_pos _).ne' (by positivity), log_exp, log_mul w.ne' h1.ne']; ring

lemma hasDerivAt_climb (w : ℝ) : HasDerivAt climb (ageTilt 0 1 w) w ∧ HasDerivAt (ageTilt 0 1) (ageSpread 0 1 w) w := by
  refine ⟨?_, hasDeriv_ageTilt one_pos w⟩
  have h1 := ageSize_pos one_pos w
  have h := (hasDeriv_ageSize one_pos w).log h1.ne'
  rw [mul_div_cancel_left₀ _ h1.ne'] at h
  exact h.congr_of_eventuallyEq (Eventually.of_forall climb_eq)

/-- Its slope is between 0 and 1. -/
lemma climb_slope (w : ℝ) : 0 ≤ ageTilt 0 1 w ∧ ageTilt 0 1 w ≤ 1 := by
  have h1 := ageSize_pos (one_pos (α := ℝ)) w
  have i1 : IntegrableOn (fun t : ℝ => exp (w * t)) (Ioo 0 1) := ((by fun_prop : Continuous _).continuousOn.integrableOn_Icc (a := (0:ℝ)) (b := 1)).mono_set Ioo_subset_Icc_self
  have i2 : IntegrableOn (fun t : ℝ => t * exp (w * t)) (Ioo 0 1) := ((by fun_prop : Continuous _).continuousOn.integrableOn_Icc (a := (0:ℝ)) (b := 1)).mono_set Ioo_subset_Icc_self
  have e : ageTilt 0 1 w = (∫ t in Ioo 0 1, t * exp (w * t)) / ageSize 0 1 w := by
    unfold ageTilt tiltMean ageSize tiltInt; simp
  rw [e]
  refine ⟨div_nonneg (setIntegral_nonneg measurableSet_Ioo fun t ht => mul_nonneg ht.1.le (exp_pos _).le) h1.le, ?_⟩
  rw [div_le_one h1, ageSize_is]
  refine setIntegral_mono_on i2 i1 measurableSet_Ioo fun t ht => ?_
  have := mul_le_mul_of_nonneg_right ht.2.le (exp_pos (w * t)).le
  linarith

lemma climb_bends (w : ℝ) : 0 ≤ ageSpread 0 1 w := by
  unfold ageSpread tiltVar
  exact div_nonneg (integral_nonneg fun t => by positivity) (ageSize_pos one_pos w).le

/-- `γ` is convex. -/
lemma climb_convex : ConvexOn ℝ univ climb := by
  rw [← neg_concaveOn_iff]
  exact concaveOn_of_derivs (f' := -ageTilt 0 1) (f'' := -ageSpread 0 1) convex_univ fun w _ => ⟨(hasDerivAt_climb w).1.neg, (hasDerivAt_climb w).2.neg, neg_nonpos.2 (climb_bends w)⟩

lemma climb_mono : Monotone climb := monotone_of_deriv_nonneg (fun w => (hasDerivAt_climb w).1.differentiableAt) fun w => by
  rw [(hasDerivAt_climb w).1.deriv]; exact (climb_slope w).1

/-- It rises no faster than its argument. -/
lemma climb_step {v w : ℝ} (h : v ≤ w) : climb w - climb v ≤ w - v := by
  have m : Monotone fun w => w - climb w := monotone_of_deriv_nonneg (fun w => (hasDerivAt_id w).differentiableAt.sub (hasDerivAt_climb w).1.differentiableAt) fun w => by
    have d : HasDerivAt (fun w => w - climb w) (1 - ageTilt 0 1 w) w := (hasDerivAt_id w).sub (hasDerivAt_climb w).1
    rw [d.deriv]; linarith [(climb_slope w).2]
  have := m h
  simp only at this; linarith

/-! ## A row -/

/-- The page's `M(z) = log(1 - e^{-e^z})`. -/
noncomputable def chance (z : ℝ) : ℝ := log (1 - exp (-exp z))

lemma chance_concave : ConcaveOn ℝ univ chance := sev_law.log_below_concave

/-- `M` rises no faster than its argument. -/
lemma chance_falls : Antitone fun z => chance z - z := by
  have d : ∀ z, HasDerivAt (fun z => chance z - z) (exp (z - exp z) / (1 - exp (-exp z)) - 1) z := fun z => (sev_law.hasDeriv_log_below z).1.sub (hasDerivAt_id z)
  refine antitone_of_deriv_nonpos (fun z => (d z).differentiableAt) fun z => ?_
  rw [(d z).deriv]
  have h0 : 0 < 1 - exp (-exp z) := by have := exp_pos z; simpa using this
  rw [sub_nonpos, div_le_one h0, sub_eq_add_neg, exp_add]
  have h1 := add_one_le_exp (exp z)
  have h2 : exp (exp z) * exp (-exp z) = 1 := by rw [← exp_add]; simp
  nlinarith [exp_pos (-exp z)]

/-- A chance whose `z` is a line and `γ` of a line is, less that `γ`, concave. -/
lemma chance_split {P : Type*} [AddCommGroup P] [Module ℝ P] {l g : P → ℝ} (hl : ConvexOn ℝ univ l) (hl' : ConcaveOn ℝ univ l) (hg : ConvexOn ℝ univ g) : ConcaveOn ℝ univ fun x => chance (l x + g x) - g x := by
  have h1 : ConcaveOn ℝ univ fun z => chance z - z := chance_concave.sub (convexOn_id convex_univ)
  have h2 : ConcaveOn ℝ univ fun x => (fun z => chance z - z) (l x + g x) := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    have c := (hl.add hg).2 (mem_univ x) (mem_univ y) ha hb hab
    exact (h1.2 (mem_univ _) (mem_univ _) ha hb hab).trans (chance_falls c)
  refine (h2.add hl').congr fun x _ => ?_
  simp only [Pi.add_apply]; ring

/-- The length of the stretch in which a row failed, for a range that ends; 0 for any other row. It begins where the unit was first seen, if nothing more is known. -/
noncomputable def span (row : Row) : ℝ :=
  match row.seen with
  | .failedBy x => x - row.l
  | .failedBetween a b => b - a
  | _ => 0

/-- The page's `G`: over the ranges that end, `γ` of the shape times the length. -/
noncomputable def stretchPart (rows : List Row) (s : ℝ) : ℝ := (rows.map fun row => row.n * climb (s * span row)).sum

lemma span_nonneg {row : Row} (h : row.Legal) : 0 ≤ span row := by
  obtain ⟨-, -, h⟩ := h
  unfold span; split
  · next x hx => rw [hx] at h; linarith [h.1]
  · next a b hx => rw [hx] at h; linarith [h.2.1]
  · exact le_rfl

/-- What a row adds, for `rate = e^θ`. -/
noncomputable def rowPart (row : Row) (s θ : ℝ) : ℝ :=
  match row.seen with
  | .failedAt x => θ + s * x - exp θ * ageSize row.l x s
  | .running x => -(exp θ * ageSize row.l x s)
  | .failedBy x => chance (θ + log (ageSize row.l x s))
  | .failedBetween a b => -(exp θ * ageSize row.l a s) + chance (θ + log (ageSize a b s))

/-- The log-likelihood of a Gompertz, written so. -/
lemma lik_rows {rows : List Row} (h : ∀ row ∈ rows, row.Legal ∧ row.r = ⊤) (s θ : ℝ) : gompLogLik rows s (exp θ) = (rows.map fun row => row.n * rowPart row s θ).sum := by
  rw [gompLogLik_eq (fun row hr => (h row hr).1) s (exp_pos θ)]
  refine congrArg List.sum (List.map_congr_left fun row hr => ?_)
  obtain ⟨⟨hn, hl, h1⟩, h2⟩ := h row hr
  obtain ⟨seen, l, r, n⟩ := row
  simp only at h2 hl; subst h2
  have e : ∀ {p q : ℝ}, p < q → exp (θ + log (ageSize p q s)) = exp θ * ageSize p q s := fun hpq => by rw [exp_add, exp_log (ageSize_pos hpq s)]
  cases seen with
  | failedAt x => simp [Row.gValue, Row.exact, Row.aliveAt, Row.goneBy, onEnd, rowPart]
  | running x => simp [Row.gValue, Row.exact, Row.aliveAt, Row.goneBy, onEnd, rowPart]
  | failedBy x =>
    simp only [Row.gValue, Row.exact, Row.aliveAt, Row.goneBy, onEnd, rowPart, chance, e h1.1, ageSize_self]; ring_nf
  | failedBetween a b =>
    simp only [Row.gValue, Row.exact, Row.aliveAt, Row.goneBy, onEnd, rowPart, chance, e h1.2.1]; ring_nf

/-- The summed hazard of a stretch is convex in `(s, θ)`. -/
lemma hazard_convex (p q : ℝ) : ConvexOn ℝ univ fun v : ℝ × ℝ => exp v.2 * ageSize p q v.1 := by
  have i : ∀ v : ℝ × ℝ, IntegrableOn (fun t : ℝ => exp (v.2 + v.1 * t)) (Ioo p q) := fun v => ((by fun_prop : Continuous fun t : ℝ => exp (v.2 + v.1 * t)).continuousOn.integrableOn_Icc (a := p) (b := q)).mono_set Ioo_subset_Icc_self
  have e : ∀ v : ℝ × ℝ, exp v.2 * ageSize p q v.1 = ∫ t in Ioo p q, exp (v.2 + v.1 * t) := fun v => by
    rw [ageSize_is, ← integral_const_mul]; simp only [exp_add]
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  simp only [e, smul_eq_mul]
  rw [← integral_const_mul, ← integral_const_mul, ← integral_add ((i x).const_mul a) ((i y).const_mul b)]
  refine setIntegral_mono (i _) (((i x).const_mul a).add ((i y).const_mul b)) fun t => ?_
  have := convexOn_exp.2 (mem_univ (x.2 + x.1 * t)) (mem_univ (y.2 + y.1 * t)) ha hb hab
  simp only [smul_eq_mul] at this
  refine le_trans (le_of_eq ?_) this
  congr 1; simp only [Prod.snd_add, Prod.fst_add, Prod.smul_snd, Prod.smul_fst, smul_eq_mul]; ring

/-- A row less its part of `G` is concave in `(s, θ)`. -/
lemma rowPart_concave {row : Row} (h : row.Legal) : ConcaveOn ℝ univ fun v : ℝ × ℝ => rowPart row v.1 v.2 - climb (v.1 * span row) := by
  obtain ⟨-, -, h⟩ := h
  have line_convex : ∀ c0 c1 c2 : ℝ, ConvexOn ℝ univ (fun v : ℝ × ℝ => c0 + c1 * v.1 + c2 * v.2) ∧ ConcaveOn ℝ univ (fun v : ℝ × ℝ => c0 + c1 * v.1 + c2 * v.2) := fun c0 c1 c2 => by
    have e : ∀ x y : ℝ × ℝ, ∀ a b : ℝ, a + b = 1 → c0 + c1 * (a • x + b • y).1 + c2 * (a • x + b • y).2 = a • (c0 + c1 * x.1 + c2 * x.2) + b • (c0 + c1 * y.1 + c2 * y.2) := fun x y a b hab => by
      simp only [Prod.snd_add, Prod.fst_add, Prod.smul_snd, Prod.smul_fst, smul_eq_mul]; linear_combination (-c0) * hab
    exact ⟨⟨convex_univ, fun x _ y _ a b _ _ hab => (e x y a b hab).le⟩, ⟨convex_univ, fun x _ y _ a b _ _ hab => (e x y a b hab).ge⟩⟩
  have hz : ∀ p q : ℝ, ConcaveOn ℝ univ fun v : ℝ × ℝ => -(exp v.2 * ageSize p q v.1) := fun p q => (hazard_convex p q).neg
  have hc : ∀ {p q : ℝ}, p < q → ConcaveOn ℝ univ fun v : ℝ × ℝ => chance (v.2 + log (ageSize p q v.1)) - climb (v.1 * (q - p)) := fun {p q} hpq => by
    have g : ConvexOn ℝ univ fun v : ℝ × ℝ => climb (v.1 * (q - p)) := by
      have := climb_convex.comp_linearMap ((LinearMap.fst ℝ ℝ ℝ).smulRight (q - p))
      exact this.congr fun v _ => by simp
    refine (chance_split (line_convex (log (q - p)) p 1).1 (line_convex (log (q - p)) p 1).2 g).congr fun v _ => ?_
    simp only [log_ageSize hpq]; congr 2; ring
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x =>
    refine ((line_convex 0 x 1).2.add (hz l x)).congr fun v _ => ?_
    simp only [rowPart, span, mul_zero, climb, ite_true, Pi.add_apply]; ring
  | running x =>
    refine (hz l x).congr fun v _ => ?_
    simp only [rowPart, span, mul_zero, climb, ite_true]; ring
  | failedBy x => exact hc h.1
  | failedBetween a b =>
    refine ((hz l a).add (hc h.2.1)).congr fun v _ => ?_
    simp only [rowPart, span, Pi.add_apply]; ring

variable {rows : List Row}

/-- `G` is convex, rises, and rises no faster than the lengths together. -/
lemma stretchPart_shape (h : ∀ row ∈ rows, row.Legal) : ConvexOn ℝ univ (stretchPart rows) ∧ Monotone (stretchPart rows) ∧
    ∀ {s t : ℝ}, s ≤ t → stretchPart rows t - stretchPart rows s ≤ (rows.map fun row => row.n * span row).sum * (t - s) := by
  induction rows with
  | nil => exact ⟨(convexOn_const (0 : ℝ) convex_univ).congr fun _ _ => by simp [stretchPart], fun _ _ _ => by simp [stretchPart], fun _ => by simp [stretchPart]⟩
  | cons row rows ih =>
    obtain ⟨h1, h2, h3⟩ := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    have hl := h row List.mem_cons_self
    have hn := hl.1.le
    have hs := span_nonneg hl
    refine ⟨?_, fun s t hst => ?_, fun {s t} hst => ?_⟩
    · have g : ConvexOn ℝ univ fun s : ℝ => climb (s * span row) := by
        have := climb_convex.comp_linearMap (LinearMap.id (R := ℝ) (M := ℝ) |>.smulRight (span row))
        exact this.congr fun v _ => by simp
      exact ((g.smul hn).add h1).congr fun s _ => by simp [stretchPart]
    · have a1 := mul_le_mul_of_nonneg_left (climb_mono (mul_le_mul_of_nonneg_right hst hs)) hn
      have a2 := h2 hst
      simp only [stretchPart, List.map_cons, List.sum_cons] at a2 ⊢; linarith
    · have a1 := mul_le_mul_of_nonneg_left (climb_step (mul_le_mul_of_nonneg_right hst hs)) hn
      have a2 := h3 hst
      simp only [stretchPart, List.map_cons, List.sum_cons] at a2 ⊢; linarith

/-- The page's `Q`, what is left of the log-likelihood when `G` is taken off. -/
noncomputable def hazardPart (rows : List Row) (v : ℝ × ℝ) : ℝ := gompLogLik rows v.1 (exp v.2) - stretchPart rows v.1

/-- **Theorem 12** of gamma_beta_gompertz.rst, its split: for rows of any kind, with late entry, the log-likelihood of a Gompertz of the shape `s` and the rate `e^θ` is `Q(s, θ) + G(s)`, with `Q` concave on all `(s, θ)` and `G(s) = ∑ nᵢ γ(s (rᵢ - lᵢ))` over the ranges that end, which is convex. So Theorem 10
holds, over all `θ`, and on the line on which `θ` is held. -/
theorem gompertz_split (h : ∀ row ∈ rows, row.Legal ∧ row.r = ⊤) :
    (∀ s θ, gompLogLik rows s (exp θ) = hazardPart rows (s, θ) + stretchPart rows s) ∧ ConcaveOn ℝ univ (hazardPart rows) ∧ ConvexOn ℝ univ (stretchPart rows) := by
  refine ⟨fun s θ => by unfold hazardPart; ring, ?_, (stretchPart_shape fun row hr => (h row hr).1).1⟩
  have e : hazardPart rows = fun v => (rows.map fun row => row.n * (rowPart row v.1 v.2 - climb (v.1 * span row))).sum := by
    funext v; unfold hazardPart stretchPart; rw [lik_rows h]
    clear h
    induction rows with
    | nil => simp
    | cons row rows ih => simp only [List.map_cons, List.sum_cons]; linarith
  rw [e]; clear e
  induction rows with
  | nil => simpa [Function.const_def] using concaveOn_const (0 : ℝ) (convex_univ (𝕜 := ℝ) (E := ℝ × ℝ))
  | cons row rows ih =>
    have h1 := (h row List.mem_cons_self).1
    exact (((rowPart_concave h1).smul h1.1.le).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))).congr fun v _ => by simp

/-- **Theorem 12** of gamma_beta_gompertz.rst, its ends, for `θ` in `T`: all numbers, or one at which it is held. Beyond the last shape nothing is above `hi_J` if the slope of the line through the last two values of `q` and `∑ nᵢ (rᵢ - lᵢ)` over the ranges that end are together not above 0. Before the
first nothing is above `hi₁` if the line through the first two values of `q` does not fall. -/
theorem gompertz_ends (h : ∀ row ∈ rows, row.Legal ∧ row.r = ⊤) {T : Set ℝ} (hT : Convex ℝ T) {s1 s2 : ℝ} (h12 : s1 < s2) :
    (∀ {lo1 hi2 : ℝ}, (∀ η > 0, ∃ θ ∈ T, lo1 - η < gompLogLik rows s1 (exp θ)) → (∀ θ ∈ T, gompLogLik rows s2 (exp θ) ≤ hi2) →
        ((hi2 - stretchPart rows s2) - (lo1 - stretchPart rows s1)) / (s2 - s1) + (rows.map fun row => row.n * span row).sum ≤ 0 → ∀ s, s2 ≤ s → ∀ θ ∈ T, gompLogLik rows s (exp θ) ≤ hi2) ∧
      ∀ {hi1 lo2 : ℝ}, (∀ θ ∈ T, gompLogLik rows s1 (exp θ) ≤ hi1) → (∀ η > 0, ∃ θ ∈ T, lo2 - η < gompLogLik rows s2 (exp θ)) →
        hi1 - stretchPart rows s1 ≤ lo2 - stretchPart rows s2 → ∀ s, s ≤ s1 → ∀ θ ∈ T, gompLogLik rows s (exp θ) ≤ hi1 := by
  obtain ⟨split, conc, -⟩ := gompertz_split h
  obtain ⟨-, mono, step⟩ := stretchPart_shape fun row hr => (h row hr).1
  have hD : ConcaveOn ℝ {v : ℝ × ℝ | v.2 ∈ T} (hazardPart rows) := conc.subset (subset_univ _) (hT.linear_preimage (LinearMap.snd ℝ ℝ ℝ))
  have w : 0 < s2 - s1 := by linarith
  constructor
  · intro lo1 hi2 hlo hhi hs s hs2 θ hθ
    have b := below_line hD (fun η hη => by obtain ⟨θ, hθ, hl⟩ := hlo η hη; exact ⟨θ, hθ, by rw [← split]; exact hl⟩) (fun θ hθ => by rw [← split]; exact hhi θ hθ) (s := s) (u := θ) hθ (.inl ⟨h12, hs2⟩)
    have b2 := step hs2
    rw [split]
    set A := lo1 - stretchPart rows s1
    set B := hi2 - stretchPart rows s2 with hB
    have e : line s1 A s2 B s = B + (B - A) / (s2 - s1) * (s - s2) := by unfold line; field_simp; ring
    rw [e] at b
    have := mul_nonpos_of_nonpos_of_nonneg hs (sub_nonneg.2 hs2)
    linarith
  · intro hi1 lo2 hhi hlo hle s hs1 θ hθ
    have b := below_line hD (fun η hη => by obtain ⟨θ, hθ, hl⟩ := hlo η hη; exact ⟨θ, hθ, by rw [← split]; exact hl⟩) (fun θ hθ => by rw [← split]; exact hhi θ hθ) (s := s) (u := θ) hθ (.inr ⟨hs1, h12⟩)
    have b2 := mono hs1
    rw [split]
    set A := lo2 - stretchPart rows s2
    set B := hi1 - stretchPart rows s1 with hB
    have e : line s2 A s1 B s = B + (A - B) / (s2 - s1) * (s - s1) := by
      have : s1 - s2 ≠ 0 := by linarith
      unfold line; field_simp; ring
    rw [e] at b
    have := mul_nonpos_of_nonneg_of_nonpos (div_nonneg (sub_nonneg.2 hle) w.le) (sub_nonpos.2 hs1)
    linarith

/-! ## Falling hazards -/

lemma exp_below_one {x : ℝ} (h : x < 0) : exp x < 1 := exp_lt_one_iff.2 h

/-- The weight of a unit found failed, 0 for others. -/
noncomputable def foundFailed (row : Row) : ℝ := match row.seen with
  | .failedBy _ => row.n
  | .failedBetween _ _ => row.n
  | _ => 0

/-- The weight of a unit still running, 0 for others. -/
noncomputable def stillRunning (row : Row) : ℝ := match row.seen with
  | .running _ => row.n
  | _ => 0

/-- A one-sided row at the age `x`: still running at `x`, or found failed at `x`. -/
def OneSidedAge (row : Row) (x : ℝ) : Prop := row.seen = .running x ∨ row.seen = .failedBy x ∨ row.seen = .failedBetween 0 x

/-- `f log y + R log(1 - y)` is highest at `f / (f + R)`. -/
lemma two_weights {f R y : ℝ} (hf : 0 ≤ f) (hR : 0 ≤ R) (hy : 0 < y) (hy1 : y < 1) : f * log y + R * log (1 - y) ≤ f * log (f / (f + R)) + R * log (1 - f / (f + R)) := by
  have l1 : log y < 0 := log_neg hy hy1
  have l2 : log (1 - y) < 0 := log_neg (by linarith) (by linarith)
  rcases eq_or_lt_of_le hf with rfl | hf'
  · simp; nlinarith
  rcases eq_or_lt_of_le hR with rfl | hR'
  · rw [add_zero, div_self hf'.ne']; simp; nlinarith
  have hs : 0 < f + R := by linarith
  have e1 : 1 - f / (f + R) = R / (f + R) := by field_simp; ring
  rw [e1]
  have a1 := log_le_sub_one_of_pos (show 0 < y / (f / (f + R)) by positivity)
  have hy2 : 0 < 1 - y := by linarith
  have a2 := log_le_sub_one_of_pos (show 0 < (1 - y) / (R / (f + R)) by positivity)
  rw [log_div hy.ne' (by positivity)] at a1
  rw [log_div (by linarith) (by positivity)] at a2
  have b1 := mul_le_mul_of_nonneg_left a1 hf
  have b2 := mul_le_mul_of_nonneg_left a2 hR
  have e : f * (y / (f / (f + R)) - 1) + R * ((1 - y) / (R / (f + R)) - 1) = 0 := by field_simp; ring
  linarith

/-- **Theorem 12** of gamma_beta_gompertz.rst, for rows that are all one-sided, none of them seen late: before a shape `s₁ < 0`, for every `θ`, `L ≤ f log p + R log(1 - p)` with `R = (1 - e^{s₁ x₁}) n_R` and `p = f / (f + R)`, where `f` and `n_R` are the weights found failed and still running and `x₁` is not above
any age of a row. -/
theorem gompertz_before_one_sided {s1 x1 : ℝ} (h : ∀ row ∈ rows, row.Legal ∧ row.l = 0 ∧ row.r = ⊤ ∧ ∃ x, x1 ≤ x ∧ OneSidedAge row x) (hs1 : s1 < 0) (hx1 : 0 ≤ x1) {f R : ℝ} (hf : f = (rows.map foundFailed).sum) (hR : R = (1 - exp (s1 * x1)) * (rows.map stillRunning).sum) {s : ℝ} (hs : s ≤ s1) (θ : ℝ) :
    gompLogLik rows s (exp θ) ≤ f * log (f / (f + R)) + R * log (1 - f / (f + R)) := by
  have s0 : s < 0 := by linarith
  set Lam := exp θ / (-s) with hLam
  have Lp : 0 < Lam := div_pos (exp_pos θ) (by linarith)
  have haz : ∀ {x : ℝ}, 0 ≤ x → exp θ * ageSize 0 x s = Lam * (1 - exp (s * x)) := fun {x} hx => by
    rw [ageSize_form hx s0.ne, hLam]; have : -s ≠ 0 := by linarith
    have := s0.ne
    field_simp; simp
  have c0 : 0 ≤ 1 - exp (s1 * x1) := by
    have : exp (s1 * x1) ≤ 1 := exp_le_one_iff.2 (mul_nonpos_of_nonpos_of_nonneg hs1.le hx1)
    linarith
  have key : gompLogLik rows s (exp θ) ≤ f * log (1 - exp (-Lam)) - R * Lam := by
    rw [lik_rows (fun row hr => ⟨(h row hr).1, (h row hr).2.2.1⟩), hf, hR]
    clear hf hR
    induction rows with
    | nil => simp
    | cons row rows ih =>
      have ih := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
      obtain ⟨⟨hn, hl, hleg⟩, hl0, -, x, hy, ho⟩ := h row List.mem_cons_self
      have ran : ∀ x, 0 ≤ x → x1 ≤ x → -(exp θ * ageSize 0 x s) ≤ -((1 - exp (s1 * x1)) * Lam) := fun x hx hxx => by
        rw [haz hx]
        have : exp (s * x) ≤ exp (s1 * x1) := exp_le_exp.2 (by nlinarith)
        nlinarith
      have found : ∀ x, 0 < x → chance (θ + log (ageSize 0 x s)) ≤ log (1 - exp (-Lam)) := fun x hx => by
        unfold chance
        rw [exp_add, exp_log (ageSize_pos hx s), haz hx.le]
        have h1 : exp (s * x) < 1 := exp_below_one (mul_neg_of_neg_of_pos s0 hx)
        have h2 : 0 < Lam * (1 - exp (s * x)) := mul_pos Lp (by linarith)
        have h3 : exp (-(Lam * (1 - exp (s * x)))) < 1 := exp_below_one (by linarith)
        have h4 : exp (-Lam) ≤ exp (-(Lam * (1 - exp (s * x)))) := exp_le_exp.2 (by nlinarith [exp_pos (s * x)])
        exact log_le_log (by linarith) (by linarith)
      obtain ⟨seen, l, r, n⟩ := row
      simp only at hl0 hn; subst hl0
      simp only [List.map_cons, List.sum_cons]
      rcases ho with hx | hx | hx <;> (simp only at hx; subst hx)
      · have := mul_le_mul_of_nonneg_left (ran x hleg.1 hy) hn.le
        change n * -(exp θ * ageSize 0 x s) + _ ≤ (0 + _) * _ - _ * (n + _) * _
        linarith
      · have := mul_le_mul_of_nonneg_left (found x hleg.1) hn.le
        change n * chance (θ + log (ageSize 0 x s)) + _ ≤ (n + _) * _ - _ * (0 + _) * _
        linarith
      · have := mul_le_mul_of_nonneg_left (found x hleg.2.1) hn.le
        change n * (-(exp θ * ageSize 0 0 s) + chance (θ + log (ageSize 0 x s))) + _ ≤ (n + _) * _ - _ * (0 + _) * _
        rw [ageSize_self]; linarith
  have nonneg : 0 ≤ (rows.map foundFailed).sum ∧ 0 ≤ (rows.map stillRunning).sum := by
    constructor <;>
    · refine List.sum_nonneg fun w hw => ?_
      obtain ⟨row, hr, rfl⟩ := List.mem_map.1 hw
      have := (h row hr).1.1.le
      first | unfold foundFailed | unfold stillRunning
      split <;> first | exact this | exact le_rfl
  have a1 := two_weights (f := f) (R := R) (y := 1 - exp (-Lam)) (hf ▸ nonneg.1) (hR ▸ mul_nonneg c0 nonneg.2) (by have := exp_below_one (show -Lam < 0 by linarith); linarith) (by have := exp_pos (-Lam); linarith)
  have e : 1 - (1 - exp (-Lam)) = exp (-Lam) := by ring
  rw [e, log_exp] at a1
  linarith

/-- The bound of a row before `s₁` with `θ` held. -/
noncomputable def heldBound (θ s1 : ℝ) (row : Row) : ℝ := match row.seen with
  | .failedAt x => θ + s1 * x
  | .running _ => 0
  | .failedBy x => log (1 - exp (-(exp θ * ageSize 0 x s1)))
  | .failedBetween _ b => log (1 - exp (-(exp θ * ageSize 0 b s1)))

/-- **Theorem 12** of gamma_beta_gompertz.rst with `θ` held: before `s₁` the log-likelihood is at most the sum of `nᵢ (θ + s₁ xᵢ)` over the exact failures and of `nᵢ log(1 - e^{-e^θ W(0, rᵢ)})`, at `s₁`, over the ranges that end. Rows of any kind, with late entry. -/
theorem gompertz_before_held (h : ∀ row ∈ rows, row.Legal ∧ row.r = ⊤) (θ : ℝ) {s s1 : ℝ} (hs : s ≤ s1) : gompLogLik rows s (exp θ) ≤ (rows.map fun row => row.n * heldBound θ s1 row).sum := by
  rw [lik_rows h]
  refine List.sum_le_sum fun row hr => ?_
  obtain ⟨⟨hn, hl, hleg⟩, -⟩ := h row hr
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  have nn : ∀ p q b : ℝ, 0 ≤ exp θ * ageSize p q b := fun p q b => mul_nonneg (exp_pos _).le (by rw [ageSize_is]; exact integral_nonneg fun t => (exp_pos _).le)
  have up : ∀ {p q : ℝ}, 0 ≤ p → p < q → chance (θ + log (ageSize p q s)) ≤ log (1 - exp (-(exp θ * ageSize 0 q s1))) := fun {p q} hp hpq => by
    unfold chance
    have h0 := ageSize_pos hpq s
    rw [exp_add, exp_log h0]
    have h1 : ageSize p q s ≤ ageSize 0 q s1 := by
      refine (ageSize_mono hp le_rfl s).trans ?_
      rw [ageSize_is, ageSize_is]
      refine setIntegral_mono_on (((by fun_prop : Continuous _).continuousOn.integrableOn_Icc (a := 0) (b := q)).mono_set Ioo_subset_Icc_self) (((by fun_prop : Continuous _).continuousOn.integrableOn_Icc (a := 0) (b := q)).mono_set Ioo_subset_Icc_self) measurableSet_Ioo fun t ht => ?_
      exact exp_le_exp.2 (mul_le_mul_of_nonneg_right hs ht.1.le)
    have h2 := mul_le_mul_of_nonneg_left h1 (exp_pos θ).le
    have h3 : exp (-(exp θ * ageSize p q s)) < 1 := exp_below_one (by have := mul_pos (exp_pos θ) h0; linarith)
    exact log_le_log (by linarith) (by have := exp_le_exp.2 (neg_le_neg h2); linarith)
  obtain ⟨seen, l, r, n⟩ := row
  simp only at hl
  cases seen with
  | failedAt x =>
    have hx : 0 ≤ x := hl.trans hleg.1.le
    have := nn l x s
    simp only [rowPart, heldBound]; nlinarith [mul_le_mul_of_nonneg_right hs hx]
  | running x => simp only [rowPart, heldBound]; linarith [nn l x s]
  | failedBy x => exact up hl hleg.1
  | failedBetween a b =>
    have := up (hl.trans hleg.1) hleg.2.1
    simp only [rowPart, heldBound]; linarith [nn l a s]

end Surpyval.GammaBetaGompertzStretch

#print axioms Surpyval.GammaBetaGompertzStretch.gompertz_split
#print axioms Surpyval.GammaBetaGompertzStretch.gompertz_ends
#print axioms Surpyval.GammaBetaGompertzStretch.gompertz_before_one_sided
#print axioms Surpyval.GammaBetaGompertzStretch.gompertz_before_held
