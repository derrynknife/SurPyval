import SurpyvalProofs.MultistateRatio

/-!
# Causes with a law each, and windows: Theorems 21 and 22

Of `docs/proofs/multistate.rst`: the log-likelihood is concave with the ratio of the slopes held, and over a range of ratios it lies below a concave function.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateRatio

open FirstPageLaw FirstPageFamilies FirstPageLooked MultistateLaws

variable {E : Type*} [AddCommGroup E] [Module ℝ E] {K : Type*} [Fintype K] [DecidableEq K] {m : ℕ}

/-- The data and the model: the rows, the axis `y` that all causes are on, their laws, and their places and slopes, which are linear in the parameters. -/
structure Setting (E K : Type*) [AddCommGroup E] [Module ℝ E] (m : ℕ) where
  rows : Fin m → MultistateLaws.Row K
  c : Clock
  L : K → Law
  a : Fin m → K → E →ᵃ[ℝ] ℝ
  b : K → E →ᵃ[ℝ] ℝ

namespace Setting
variable (D : Setting E K m)

/-- The laws of the causes for the row `i`. -/
noncomputable def laws (i : Fin m) (θ : E) : K → ℝ → ℝ := scales D.c D.L (fun k => D.a i k θ) (fun k => D.b k θ)

/-- The log-likelihood. -/
noncomputable def ell (θ : E) : ℝ := ∑ i, (D.rows i).n * log (value (D.laws i θ) (D.rows i))

/-- Where every slope is above 0. -/
def Slopes : Set E := {θ | ∀ k, 0 < D.b k θ}

/-- Weights are above 0, no unit entered late, a failure at a known age is in the support, and a window opens before it ends, which is in the support. There
is no window of a cause not known. -/
def Legal : Prop := ∀ i, 0 < (D.rows i).n ∧ (D.rows i).entry = ⊥ ∧ match (D.rows i).seen with
  | .at y _ => start D.c < y
  | .running _ => True
  | .within l r _ => l < r ∧ start D.c < r
  | .unknown _ _ => False

end Setting

/-! ## The rows that are not windows -/

/-- `z` at the place `u` of the axis. -/
noncomputable def zAt (A B : E →ᵃ[ℝ] ℝ) (u : ℝ) : E →ᵃ[ℝ] ℝ := u • B + A

@[simp] lemma zAt_apply (A B : E →ᵃ[ℝ] ℝ) (u : ℝ) (θ : E) : zAt A B u θ = B θ * u + A θ := by simp [zAt, mul_comm]

lemma logS_line (L : Law) (f : E →ᵃ[ℝ] ℝ) : ConcaveOn ℝ univ fun θ => log (1 - L.F (f θ)) := (logS_concave L).comp_affineMap f

lemma sum_concave {ι : Type*} (s : Finset ι) {S : Set E} (hS : Convex ℝ S) {f : ι → E → ℝ} (h : ∀ i ∈ s, ConcaveOn ℝ S (f i)) :
    ConcaveOn ℝ S fun θ => ∑ i ∈ s, f i θ := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using concaveOn_const (0 : ℝ) hS
  | insert i s hi ih =>
    simp only [Finset.sum_insert hi]
    exact (h i (Finset.mem_insert_self i s)).add (ih fun j hj => h j (Finset.mem_insert_of_mem hj))

section
variable (D : Setting E K m)

lemma slopes_convex : Convex ℝ D.Slopes := by
  have : D.Slopes = ⋂ k, (D.b k) ⁻¹' Ioi 0 := by ext θ; simp [Setting.Slopes]
  rw [this]; exact convex_iInter fun k => (convex_Ioi (0 : ℝ)).affine_preimage (D.b k)

lemma laws_life {θ : E} (h : θ ∈ D.Slopes) (i : Fin m) (k : K) : Life (start D.c) (D.laws i θ k) := scale_life (h k)

lemma value_chance (hD : D.Legal) {θ : E} (h : θ ∈ D.Slopes) (i : Fin m) : value (D.laws i θ) (D.rows i) = chance (D.laws i θ) (D.rows i).seen := by
  rw [value, (hD i).2.1, free_bot (laws_life D h i), div_one]

/-- The log of the chance to be free of some causes at an age is concave. -/
lemma free_concave (i : Fin m) (s : Finset K) (y : ℝ) : ConcaveOn ℝ D.Slopes fun θ => log (∏ j ∈ s, MultistateLaws.surv (D.laws i θ j) y) := by
  rcases le_or_gt (y : EReal) (start D.c) with h | h
  · refine (concaveOn_const (0 : ℝ) (slopes_convex D)).congr fun θ hθ => ?_
    simp only
    rw [Finset.prod_eq_one fun j _ => (laws_life D hθ i j).surv_start h, log_one]
  · refine (sum_concave s (slopes_convex D) fun j _ => (logS_line (D.L j) (zAt (D.a i j) (D.b j) (D.c.at y))).subset (subset_univ _) (slopes_convex D)).congr
      fun θ hθ => ?_
    simp only
    rw [log_prod fun j _ => ((laws_life D hθ i j).surv_pos (EReal.coe_lt_top y)).ne']
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [show MultistateLaws.surv (D.laws i θ j) y = _ from scale_surv (hθ j) h, zAt_apply]

/-- A failure at a known age. -/
lemma exact_concave (i : Fin m) {y : ℝ} (hy : start D.c < (y : EReal)) (k : K) :
    ConcaveOn ℝ D.Slopes fun θ => log (chance (D.laws i θ) (.at y k)) := by
  have h1 : ConcaveOn ℝ D.Slopes fun θ => log (D.b k θ) :=
    (strictConcaveOn_log_Ioi.concaveOn.comp_affineMap (D.b k)).subset (fun θ (hθ : θ ∈ D.Slopes) => hθ k) (slopes_convex D)
  have h2 : ConcaveOn ℝ D.Slopes fun θ => (D.L k).h (zAt (D.a i k) (D.b k) (D.c.at y) θ) :=
    ((D.L k).strictConcave_h.concaveOn.comp_affineMap (zAt (D.a i k) (D.b k) (D.c.at y))).subset (subset_univ _) (slopes_convex D)
  refine (((h1.add h2).add (free_concave D i (Finset.univ.erase k) y)).add_const (log (pace D.c y))).congr fun θ hθ => ?_
  have hp := pace_pos hy
  have hφ := (D.L k).φ_pos (D.b k θ * D.c.at y + D.a i k θ)
  have ho := others_pos (laws_life D hθ i) k (EReal.coe_lt_top y)
  simp only [Pi.add_apply, chance]
  rw [show D.laws i θ k y = _ from scaleDens_eq hy, log_mul (mul_pos (mul_pos (hθ k) hφ) hp).ne' ho.ne', log_mul (mul_pos (hθ k) hφ).ne' hp.ne',
    log_mul (hθ k).ne' hφ.ne', Law.φ, log_exp, zAt_apply]
  simp only [others]; ring

end

/-! ## The windows -/

/-- The chance of a window on the line of the law of its cause. -/
lemma window_chance (D : Setting E K m) {θ : E} (hθ : θ ∈ D.Slopes) (i : Fin m) (l r : EReal) (k : K) :
    chance (D.laws i θ) (.within l r k) = ∫ z in Between (winY D.c l r) (D.a i k) (D.b k) θ,
      (D.L k).φ z * ∏ j ∈ Finset.univ.erase k, (1 - (D.L j).F (D.a i j θ + D.b j θ * ((z - D.a i k θ) / D.b k θ))) := by
  have hb := hθ k
  have h := window_line (c := D.c) (D.L k) (a := D.a i k θ) hb l r
    fun z => ∏ j ∈ Finset.univ.erase k, (1 - (D.L j).F (D.a i j θ + D.b j θ * ((z - D.a i k θ) / D.b k θ)))
  rw [Between, ← h]
  refine setIntegral_congr_fun (measurable_win l r) fun x _ => ?_
  by_cases hs : start D.c < (x : EReal)
  · simp only [others]
    congr 1
    refine Finset.prod_congr rfl fun j _ => ?_
    rw [show MultistateLaws.surv (D.laws i θ j) x = _ from scale_surv (hθ j) hs, add_sub_cancel_right, mul_div_cancel_left₀ _ hb.ne']
    congr 2; ring
  · have e : D.laws i θ k x = 0 := (laws_life D hθ i k).zero x (not_lt.mp hs)
    have e' : scaleDens D.c (D.L k) (D.a i k θ) (D.b k θ) x = 0 := e
    simp only [e, e', zero_mul]

/-- **Theorem 21** of multistate.rst. The slopes keep their ratios: every `b k` is a number `s k > 0` times one slope `β` (as with `b₂ = ρ b₁`; and if all slopes are
given, `β = 1`). Failures are at known ages or in windows of known causes, or units are still running; no unit entered late. Then `ℓ` is concave in the parameters
that are left. The causes can be any number, and the places linear functions of covariates. -/
theorem ratio_held_concave (D : Setting E K m) (hD : D.Legal) {s : K → ℝ} (hs : ∀ k, 0 < s k) {β : E →ᵃ[ℝ] ℝ} (hβ : ∀ k θ, D.b k θ = s k * β θ) :
    ConcaveOn ℝ D.Slopes D.ell := by
  refine sum_concave Finset.univ (slopes_convex D) fun i _ => ?_
  obtain ⟨hn, -, hR⟩ := hD i
  suffices H : ConcaveOn ℝ D.Slopes fun θ => log (chance (D.laws i θ) (D.rows i).seen) by
    have := H.smul hn.le
    exact this.congr fun θ hθ => by simp only [smul_eq_mul, value_chance D hD hθ i]
  cases e : (D.rows i).seen with
  | «at» y k => rw [e] at hR; exact exact_concave D i hR k
  | running y => exact free_concave D i Finset.univ y
  | unknown l r => rw [e] at hR; exact hR.elim
  | within l r k =>
    rw [e] at hR
    have key := (window_concave (Finset.univ.erase k) (D.L k) D.L (D.a i k) (D.b k) (fun j => D.a i j - (s j / s k) • D.a i k) (fun j => s j / s k)
      (winY_ord D.c l r) (winY_pos hR.1 hR.2)).subset (fun θ (hθ : θ ∈ D.Slopes) => hθ k) (slopes_convex D)
    refine key.congr fun θ hθ => ?_
    simp only
    rw [window_chance D hθ i l r k]
    congr 2; funext z; congr 1
    refine Finset.prod_congr rfl fun j _ => ?_
    have h1 : D.b k θ = s k * β θ := hβ k θ
    have h2 := (hs k).ne'
    have h3 : β θ ≠ 0 := fun h => (hθ k).ne' (by rw [h1, h, mul_zero])
    congr 2
    simp only [FunLike.coe_sub, FunLike.coe_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, hβ]
    field_simp; ring

/-- After Theorem 21: with the ratios held there is one peak, or a set of equally good points that is convex: every top is a best answer. -/
theorem ratio_held_one_peak [TopologicalSpace E] [IsTopologicalAddGroup E] [ContinuousSMul ℝ E] (D : Setting E K m) (hD : D.Legal) {s : K → ℝ}
    (hs : ∀ k, 0 < s k) {β : E →ᵃ[ℝ] ℝ} (hβ : ∀ k θ, D.b k θ = s k * β θ) {θ : E} (h : IsTopOf D.ell D.Slopes θ) : Highest D.ell D.Slopes θ :=
  GeneralBest.highest_of_top (ratio_held_concave D hD hs hβ) h

/-! ## Theorem 22 -/

/-- What is put in the place of `z` of another cause in a window: its bound from the start of the window (at the place `y₁` of the axis, for the least ratio `ρ₀`), its
bound from the end of the window (at `y₂`, for the largest ratio `ρ₁`), or nothing: 1 for the survival. -/
inductive Pick
  | low (y₁ : ℝ)
  | high (y₂ : ℝ)
  | one

/-- The place at which the bound is read, linear in the parameters: at `α θ + ρ z`. -/
noncomputable def Pick.place (p : Pick) (ρ₀ ρ₁ : ℝ) (Aj Ak Bj Bk : E →ᵃ[ℝ] ℝ) : E →ᵃ[ℝ] ℝ := match p with
  | .low y₁ => Aj + y₁ • Bj - (ρ₀ * y₁) • Bk - ρ₀ • Ak
  | .high y₂ => Aj + y₂ • Bj - (ρ₁ * y₂) • Bk - ρ₁ • Ak
  | .one => Aj

def Pick.rate (p : Pick) (ρ₀ ρ₁ : ℝ) : ℝ := match p with
  | .low _ => ρ₀
  | .high _ => ρ₁
  | .one => 0

/-- The start of the window can be used if it is an age of the support, and its end if it is one. -/
def Pick.Ok (p : Pick) (c : Clock) (l r : EReal) : Prop := match p with
  | .low y₁ => ∀ u ∈ winY c l r, y₁ ≤ u
  | .high y₂ => ∀ u ∈ winY c l r, u ≤ y₂
  | .one => True

/-- **Theorem 22** of multistate.rst, the two bounds of `z` in a window: for `y₁ ≤ y ≤ y₂` and `ρ₀ ≤ b_j / b_k ≤ ρ₁`. -/
theorem ratio_range_places {aj bj bk ρ₀ ρ₁ y₁ y₂ y : ℝ} (hk : 0 < bk) (h0 : ρ₀ ≤ bj / bk) (h1 : bj / bk ≤ ρ₁) (hy₁ : y₁ ≤ y) (hy₂ : y ≤ y₂) :
    aj + (bj - ρ₀ * bk) * y₁ + ρ₀ * bk * y ≤ aj + bj * y ∧ aj + (bj - ρ₁ * bk) * y₂ + ρ₁ * bk * y ≤ aj + bj * y := by
  rw [le_div_iff₀ hk] at h0
  rw [div_le_iff₀ hk] at h1
  constructor
  · nlinarith [mul_nonneg (sub_nonneg.mpr h0) (sub_nonneg.mpr hy₁)]
  · nlinarith [mul_nonneg (sub_nonneg.mpr h1) (sub_nonneg.mpr hy₂)]

open Classical in
/-- The page's `U`: the log-likelihood with the bound chosen for each window and each other cause in the place of `z`. -/
noncomputable def upper (D : Setting E K m) (ρ₀ ρ₁ : K → K → ℝ) (P : Fin m → K → Pick) (θ : E) : ℝ :=
  ∑ i, (D.rows i).n * match (D.rows i).seen with
    | .within l r k => log (∫ z in Between (winY D.c l r) (D.a i k) (D.b k) θ, (D.L k).φ z *
        ∏ j ∈ (Finset.univ.erase k).filter fun j => P i j ≠ .one,
          (1 - (D.L j).F ((P i j).place (ρ₀ k j) (ρ₁ k j) (D.a i j) (D.a i k) (D.b j) (D.b k) θ + (P i j).rate (ρ₀ k j) (ρ₁ k j) * z)))
    | x => log (chance (D.laws i θ) x)

/-- The bounds chosen can be used. -/
def PicksOk (D : Setting E K m) (P : Fin m → K → Pick) : Prop := ∀ i l r k, (D.rows i).seen = .within l r k → ∀ j, (P i j).Ok D.c l r

/-- The parameters whose ratios of slopes `b j / b k` are in the range. -/
def Range (D : Setting E K m) (ρ₀ ρ₁ : K → K → ℝ) : Set E := {θ | θ ∈ D.Slopes ∧ ∀ k j, j ≠ k → ρ₀ k j ≤ D.b j θ / D.b k θ ∧ D.b j θ / D.b k θ ≤ ρ₁ k j}

/-- **Theorem 22** of multistate.rst: `U` is concave in the parameters, wherever the slopes are above 0. -/
theorem ratio_range_concave (D : Setting E K m) (hD : D.Legal) (ρ₀ ρ₁ : K → K → ℝ) (P : Fin m → K → Pick) :
    ConcaveOn ℝ D.Slopes (upper D ρ₀ ρ₁ P) := by
  classical
  refine sum_concave Finset.univ (slopes_convex D) fun i _ => ?_
  obtain ⟨hn, -, hR⟩ := hD i
  refine ConcaveOn.congr (f := fun θ => (D.rows i).n • _) (ConcaveOn.smul hn.le ?_) fun θ _ => rfl
  cases e : (D.rows i).seen with
  | «at» y k => rw [e] at hR; exact exact_concave D i hR k
  | running y => exact free_concave D i Finset.univ y
  | unknown l r => rw [e] at hR; exact hR.elim
  | within l r k =>
    rw [e] at hR
    exact (window_concave _ (D.L k) D.L (D.a i k) (D.b k) _ _ (winY_ord D.c l r) (winY_pos hR.1 hR.2)).subset (fun θ (hθ : θ ∈ D.Slopes) => hθ k) (slopes_convex D)

/-- **Theorem 22** of multistate.rst: over the range of ratios `U` is nowhere below `ℓ`. -/
theorem ratio_range_above (D : Setting E K m) (hD : D.Legal) {ρ₀ ρ₁ : K → K → ℝ} {P : Fin m → K → Pick} (hP : PicksOk D P) {θ : E}
    (hθ : θ ∈ Range D ρ₀ ρ₁) : D.ell θ ≤ upper D ρ₀ ρ₁ P θ := by
  classical
  obtain ⟨hs, hr⟩ := hθ
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hD i).1.le
  rw [value_chance D hD hs i]
  have hR := (hD i).2.2
  cases e : (D.rows i).seen with
  | «at» y k => exact le_rfl
  | running y => exact le_rfl
  | unknown l r => exact absurd hR (by rw [e]; exact id)
  | within l r k =>
    rw [e] at hR
    have hpos : 0 < chance (D.laws i θ) (.within l r k) := by
      obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (max_lt hR.1 hR.2)
      have h := laws_life D hs i
      have h3 := within_ge h k (le_of_lt (lt_of_le_of_lt (le_max_left _ _) h1))
      have h4 := (h k).surv_lt (lt_of_le_of_lt (le_max_left _ _) h1) (lt_of_le_of_lt (le_max_right _ _) h1)
      exact (mul_pos (sub_pos.mpr h4) (others_pos h k (EReal.coe_lt_top x))).trans_le (h3.trans (within_mono h k le_rfl h2.le))
    refine log_le_log hpos ?_
    rw [window_chance D hs i l r k]
    have hk := hs k
    have hm : MeasurableSet (Between (winY D.c l r) (D.a i k) (D.b k) θ) :=
      (by fun_prop : Measurable fun z : ℝ => (z - D.a i k θ) / D.b k θ) (winY_ord D.c l r).measurableSet
    have hS : ∀ j t, 0 ≤ 1 - (D.L j).F t ∧ 1 - (D.L j).F t ≤ 1 := fun j t =>
      ⟨(sub_pos.mpr ((D.L j).F_lt_one t)).le, by linarith [(D.L j).F_pos t]⟩
    have int : ∀ (s : Finset K) (f : K → ℝ → ℝ), (∀ j, Continuous (f j)) →
        Integrable fun z => (D.L k).φ z * ∏ j ∈ s, (1 - (D.L j).F (f j z)) := fun s f hf => by
      refine (φ_integrable (D.L k)).mono' ((D.L k).continuous_φ.mul (continuous_finsetProd _ fun j _ =>
        continuous_const.sub ((D.L j).continuous_F.comp (hf j)))).aestronglyMeasurable (ae_of_all _ fun z => ?_)
      rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg ((D.L k).φ_pos z).le (Finset.prod_nonneg fun j _ => (hS j _).1))]
      exact mul_le_of_le_one_right ((D.L k).φ_pos z).le (Finset.prod_le_one₀ (fun j _ => (hS j _).1) fun j _ => (hS j _).2)
    refine setIntegral_mono_on (int _ (fun j z => D.a i j θ + D.b j θ * ((z - D.a i k θ) / D.b k θ)) fun j => by fun_prop).integrableOn
      (int _ (fun j z => (P i j).place (ρ₀ k j) (ρ₁ k j) (D.a i j) (D.a i k) (D.b j) (D.b k) θ + (P i j).rate (ρ₀ k j) (ρ₁ k j) * z)
        fun j => by fun_prop).integrableOn hm fun z hz => mul_le_mul_of_nonneg_left ?_ ((D.L k).φ_pos z).le
    -- fewer factors, and each no smaller
    refine (Finset.prod_le_prod_of_subset_of_le_one₀ (Finset.filter_subset _ _) (fun j _ => (hS j _).1) fun j _ _ => (hS j _).2).trans
      (Finset.prod_le_prod₀ (fun j _ => (hS j _).1) fun j hj => ?_)
    obtain ⟨hj1, hj2⟩ := Finset.mem_filter.mp hj
    refine sub_le_sub_left ((D.L j).F_mono.monotone ?_) 1
    obtain ⟨g0, g1⟩ := hr k j (Finset.ne_of_mem_erase hj1)
    set u := (z - D.a i k θ) / D.b k θ
    have hu : u ∈ winY D.c l r := hz
    have hzu : z = D.b k θ * u + D.a i k θ := by simp only [u]; field_simp; ring
    have hok := hP i l r k e j
    cases hp : P i j with
    | one => exact absurd hp hj2
    | low y₁ =>
      rw [hp] at hok
      have := (ratio_range_places (aj := D.a i j θ) hk g0 g1 (hok u hu) le_rfl).1
      simp only [Pick.place, Pick.rate, FunLike.coe_sub, FunLike.coe_add, FunLike.coe_smul, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      refine le_trans (le_of_eq ?_) this
      conv_lhs => rw [hzu]
      ring
    | high y₂ =>
      rw [hp] at hok
      have := (ratio_range_places (aj := D.a i j θ) hk g0 g1 le_rfl (hok u hu)).2
      simp only [Pick.place, Pick.rate, FunLike.coe_sub, FunLike.coe_add, FunLike.coe_smul, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      refine le_trans (le_of_eq ?_) this
      conv_lhs => rw [hzu]
      ring

/-- **Theorem 22** of multistate.rst, the multipliers: for any `ν ≥ 0`, `U + ν (b_j - ρ₀ b_k)` and `U + ν (ρ₁ b_k - b_j)` are concave, and at least `ℓ` where the ratio is
in the range. -/
theorem ratio_range_multiplier (D : Setting E K m) (hD : D.Legal) {ρ₀ ρ₁ : K → K → ℝ} {P : Fin m → K → Pick} (hP : PicksOk D P) {ν : ℝ} (hν : 0 ≤ ν)
    {k j : K} (hjk : j ≠ k) :
    ConcaveOn ℝ D.Slopes (fun θ => upper D ρ₀ ρ₁ P θ + ν * (D.b j θ - ρ₀ k j * D.b k θ)) ∧
      ConcaveOn ℝ D.Slopes (fun θ => upper D ρ₀ ρ₁ P θ + ν * (ρ₁ k j * D.b k θ - D.b j θ)) ∧
      ∀ θ ∈ Range D ρ₀ ρ₁, D.ell θ ≤ upper D ρ₀ ρ₁ P θ + ν * (D.b j θ - ρ₀ k j * D.b k θ) ∧
        D.ell θ ≤ upper D ρ₀ ρ₁ P θ + ν * (ρ₁ k j * D.b k θ - D.b j θ) := by
  have line : ∀ f : E →ᵃ[ℝ] ℝ, ConcaveOn ℝ D.Slopes fun θ => f θ := fun f =>
    ((concaveOn_id convex_univ).comp_affineMap f).subset (subset_univ _) (slopes_convex D)
  refine ⟨?_, ?_, fun θ hθ => ?_⟩
  · refine ((ratio_range_concave D hD ρ₀ ρ₁ P).add (line (ν • (D.b j - ρ₀ k j • D.b k)))).congr fun θ _ => ?_
    simp
  · refine ((ratio_range_concave D hD ρ₀ ρ₁ P).add (line (ν • (ρ₁ k j • D.b k - D.b j)))).congr fun θ _ => ?_
    simp
  · have h := ratio_range_above D hD hP hθ
    obtain ⟨g0, g1⟩ := hθ.2 k j hjk
    have hk := hθ.1 k
    rw [le_div_iff₀ hk] at g0
    rw [div_le_iff₀ hk] at g1
    exact ⟨by nlinarith [mul_nonneg hν (sub_nonneg.mpr g0)], by nlinarith [mul_nonneg hν (sub_nonneg.mpr g1)]⟩

end Surpyval.MultistateRatio

#print axioms Surpyval.MultistateRatio.ratio_held_concave
#print axioms Surpyval.MultistateRatio.ratio_held_one_peak
#print axioms Surpyval.MultistateRatio.ratio_range_places
#print axioms Surpyval.MultistateRatio.ratio_range_concave
#print axioms Surpyval.MultistateRatio.ratio_range_above
#print axioms Surpyval.MultistateRatio.ratio_range_multiplier
