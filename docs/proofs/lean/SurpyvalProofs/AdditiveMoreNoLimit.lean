import SurpyvalProofs.AdditiveMoreBaselines

/-!
# Additive hazards: no upper limit, for the other baselines

"More baselines" of `docs/proofs/additive_distributional.rst`, whole: Theorems A1 and A11 for the nine further baselines of the package (`additive_no_limit_more`, `additive_no_limit_looked_more`), and Theorem A2 for a Gompertz (`additive_no_limit_paired_gompertz`).
`Further.member` says which baselines are of which family, by the formulas of the package; `further_path` that each has a path that gathers at any `A > 0`.
-/

open Real Set Filter Topology Matrix MeasureTheory

namespace Surpyval.AdditiveMoreNoLimit

open Surpyval.AdditiveDefinitions Surpyval.AdditiveNoLimit Surpyval.AdditiveIntervals Surpyval.AdditiveIntervalsLaws Surpyval.AdditiveMoreLaws Surpyval.AdditivePeaked Surpyval.AdditiveGamma Surpyval.AdditiveMoreBaselines

/-! ## The families -/

/-- The further baselines. -/
inductive Further where
  | gamma | beta | birnbaumSaunders | inverseGaussian | gompertz | gumbelLEV | expoWeibull | generalizedGamma | generalizedF

/-- The baseline has the chance `S x` to live past `x`, and its hazard is the slope of its cumulative hazard, at every age above 0. -/
def HasSurvival (B : Base) (S : ℝ → ℝ) : Prop := ∀ x > 0, B.cum x = -log (S x) ∧ HasDerivAt B.cum (B.haz x) x

/-- `√(x / β) - √(β / x)`, over which a BirnbaumSaunders is a Normal. -/
noncomputable def xi (β x : ℝ) : ℝ := √(x / β) - √(β / x)

/-- The members of each family, by the formulas of the package. A Beta is for ages below 1. -/
def Further.member : Further → Base → Prop
  | gamma, B => ∃ a > (0 : ℝ), ∃ b > (0 : ℝ), B = gammaBase a b
  | beta, B => ∃ a > (0 : ℝ), ∃ b > (0 : ℝ), B = densBase (betaDens a b)
  | birnbaumSaunders, B => ∃ a > (0 : ℝ), ∃ b > (0 : ℝ), HasSurvival B fun x => exp (-Law.normal.G (xi b x / a))
  | inverseGaussian, B => ∃ μ > (0 : ℝ), ∃ lam > (0 : ℝ), B = densBase (inverseDens μ lam)
  | gompertz, B => ∃ a > (0 : ℝ), ∃ b > (0 : ℝ), HasSurvival B fun x => exp (-(b / a * (exp (a * x) - 1)))
  | gumbelLEV, B => ∃ m : ℝ, ∃ σ > (0 : ℝ), HasSurvival B fun x => 1 - exp (-exp (-((x - m) / σ)))
  | expoWeibull, B => ∃ a > (0 : ℝ), ∃ b > (0 : ℝ), ∃ μ > (0 : ℝ), HasSurvival B fun x => 1 - (1 - exp (-(x / a) ^ b)) ^ μ
  | generalizedGamma, B => ∃ m : ℝ, ∃ σ > (0 : ℝ), ∃ Q > (0 : ℝ), HasSurvival B fun x => gammaAbove (Q ^ (-2 : ℝ)) (Q ^ (-2 : ℝ) * exp (Q * ((log x - m) / σ))) / Gamma (Q ^ (-2 : ℝ))
  | generalizedF, B => ∃ m : ℝ, ∃ σ > (0 : ℝ), ∃ Q : ℝ, ∃ P > (0 : ℝ), HasSurvival B fun x =>
      let δ := √(Q ^ 2 + 2 * P)
      let s1 := 2 / (Q ^ 2 + 2 * P + Q * δ)
      let s2 := 2 / (Q ^ 2 + 2 * P - Q * δ)
      let e := s1 * exp (δ * (log x - m) / σ)
      1 - (∫ u in (0 : ℝ)..e / (e + s2), u ^ (s1 - 1) * (1 - u) ^ (s2 - 1)) / ∫ u in (0 : ℝ)..1, u ^ (s1 - 1) * (1 - u) ^ (s2 - 1)

/-- The ages that the data can have: a Beta's are below 1. -/
def Further.Allows : Further → ℝ → Prop
  | beta, x => x < 1
  | _, _ => True

/-- How far after `A` the late ages can be: below `e A` for a GeneralizedF, as for the LogLogistic that it holds. -/
def Further.Reaches : Further → ℝ → ℝ → Prop
  | generalizedF, A, x => x < exp 1 * A
  | _, _, _ => True

/-! ## A path for each -/

/-- The same on the ages up to `m`. -/
def Agree (m : ℝ) (B B' : Base) : Prop := ∀ x, 0 < x → x ≤ m → B'.haz x = B.haz x ∧ B'.cum x = B.cum x

lemma Agree.rfl' (m : ℝ) (B : Base) : Agree m B B := fun _ _ _ => ⟨rfl, rfl⟩

/-- The family has a path that gathers at `A`, as far as the age `m`. -/
def HasPath (M : Further) (A m : ℝ) : Prop :=
  ∃ (l : Filter ℝ) (_ : l.NeBot) (B : ℝ → Base) (ok : ℝ → Prop), GathersEvenly l B A ok ∧ (∀ x, M.Reaches A x → ok x) ∧ ∀ᶠ s in l, ∃ B', M.member B' ∧ Agree m (B s) B'

lemma path_of_peaked {M : Further} {f ψ : ℝ → ℝ → ℝ} {p q σ : ℝ → ℝ} {A m k K : ℝ} (hk : 0 < k) (hσ : Tendsto σ atTop atTop) (h : ∀ᶠ s in atTop, ∃ m' > m, Peaked (f s) (ψ s) A m' (p s) (q s) (σ s) k K) (hAm : A < m)
    (hM : ∀ᶠ s in atTop, ∃ B', M.member B' ∧ Agree m (densBase (f s)) B') : HasPath M A m := by
  obtain ⟨U, hU, hg⟩ := peaked_gathers hk hσ h hAm
  refine ⟨U, inferInstance, _, _, hg, fun _ _ => trivial, Filter.Eventually.mono (hU hM) fun s ⟨B', h1, h2⟩ => ⟨B', h1, fun x hx hxm => ?_⟩⟩
  rw [(onward_le _ hxm).1, (onward_le _ hxm).2]; exact h2 x hx hxm

/-- The BirnbaumSaunders with `β = A` and `α = 1 / s`. -/
noncomputable def bsBase (A s : ℝ) : Base where
  haz x := s * Law.normal.g (s * xi A x) * ((√(x / A) + √(A / x)) / (2 * x))
  cum x := Law.normal.G (s * xi A x)

section BS

variable {A : ℝ} (hA : 0 < A)
include hA

lemma xi_facts {x : ℝ} (hx : 0 < x) : HasDerivAt (xi A) ((√(x / A) + √(A / x)) / (2 * x)) x ∧ 0 < (√(x / A) + √(A / x)) / (2 * x) ∧
    (x - A) * ((√(x / A) + √(A / x)) / 2) = (x + A) / 2 * xi A x := by
  have h1 : 0 < √(x / A) := sqrt_pos.2 (div_pos hx hA)
  have h2 : 0 < √(A / x) := sqrt_pos.2 (div_pos hA hx)
  have e1 := sq_sqrt (div_pos hx hA).le
  have e2 := sq_sqrt (div_pos hA hx).le
  have e3 : √(x / A) * √(A / x) = 1 := by rw [← sqrt_mul (div_pos hx hA).le]; rw [show x / A * (A / x) = 1 by field_simp, sqrt_one]
  refine ⟨?_, by positivity, ?_⟩
  · have d1 : HasDerivAt (fun x => √(x / A)) (1 / A / (2 * √(x / A))) x := ((hasDerivAt_id x).div_const A).sqrt (div_pos hx hA).ne'
    have d2 : HasDerivAt (fun x => √(A / x)) (-(A / x ^ 2) / (2 * √(A / x))) x := by
      have := ((hasDerivAt_inv hx.ne').const_mul A).congr_deriv (show A * -(x ^ 2)⁻¹ = -(A / x ^ 2) by rw [div_eq_mul_inv]; ring)
      exact this.sqrt (by rw [← div_eq_mul_inv]; exact (div_pos hA hx).ne')
    refine (d1.sub d2).congr_deriv ?_
    have k1 : 1 / A / (2 * √(x / A)) = √(x / A) / (2 * x) := by
      rw [div_eq_div_iff (by positivity) (by positivity)]
      have : √(x / A) * (2 * √(x / A)) = 2 * (x / A) := by linear_combination 2 * e1
      rw [this]; ring
    have k2 : A / x ^ 2 / (2 * √(A / x)) = √(A / x) / (2 * x) := by
      rw [div_eq_div_iff (by positivity) (by positivity)]
      have : √(A / x) * (2 * √(A / x)) = 2 * (A / x) := by linear_combination 2 * e2
      rw [this]; field_simp
    rw [neg_div, k1, k2]; ring
  · -- with `w = √(x / A)`
    set w := √(x / A)
    set v := √(A / x)
    have hxw : x = A * w ^ 2 := by rw [e1]; field_simp
    have hv : v = 1 / w := by rw [eq_div_iff h1.ne']; linarith
    unfold xi
    change (x - A) * ((w + v) / 2) = (x + A) / 2 * (w - v)
    rw [hv, hxw]; field_simp

lemma xi_pos {x : ℝ} (hx : A < x) : 0 < xi A x := by
  have hx0 := hA.trans hx
  refine sub_pos.2 (sqrt_lt_sqrt (div_pos hA hx0).le ?_)
  rw [div_lt_div_iff₀ hx0 hA]; nlinarith

lemma xi_neg {x : ℝ} (hx0 : 0 < x) (hx : x < A) : xi A x < 0 := by
  refine sub_neg.2 (sqrt_lt_sqrt (div_pos hx0 hA).le ?_)
  rw [div_lt_div_iff₀ hA hx0]; nlinarith

omit hA in
lemma xi_at : xi A A = 0 := by simp [xi]

lemma xi_mono {x y : ℝ} (hx : 0 < x) (h : x ≤ y) : xi A x ≤ xi A y :=
  sub_le_sub (sqrt_le_sqrt (div_le_div_of_nonneg_right h hA.le)) (sqrt_le_sqrt (div_le_div_of_nonneg_left hA.le hx h))

lemma bs_gathers : GathersEvenly atTop (bsBase A) A fun _ => True where
  haz_nonneg := by
    filter_upwards [eventually_ge_atTop 0] with s hs x hx
    exact mul_nonneg (mul_nonneg hs (Law.normal.g_pos _).le) (xi_facts hA hx).2.1.le
  cum_nonneg := Eventually.of_forall fun s x _ => (Law.normal.G_pos _).le
  slope := Eventually.of_forall fun s x hx => by
    refine ((Law.normal.hasDeriv_G (s * xi A x)).comp x ((xi_facts hA hx).1.const_mul s)).congr_deriv ?_
    simp only [bsBase]; ring
  before x hx0 hx := Law.normal.G_atBot.comp (tendsto_id.atTop_mul_const_of_neg (xi_neg hA hx0 hx))
  cum_at := ⟨Law.normal.G 0, Law.normal.G_pos 0, by simp only [bsBase, xi_at, mul_zero]; exact tendsto_const_nhds⟩
  haz_at := by
    simp only [bsBase, xi_at, mul_zero, mul_assoc]
    exact tendsto_id.atTop_mul_const (mul_pos (Law.normal.g_pos 0) (xi_facts hA hA).2.1)
  later x hx := by
    have hx0 := hA.trans hx
    have h1 := xi_pos hA hx
    refine ⟨Law.normal.G_atTop.comp (tendsto_id.atTop_mul_const h1), ?_⟩
    refine tendsto_atTop_mono' _ ?_ (tendsto_id.atTop_mul_const (mul_pos (Law.normal.g_pos 0) (xi_facts hA hx0).2.1))
    filter_upwards [eventually_ge_atTop 0] with s hs
    simp only [bsBase, id, mul_assoc]
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (Law.normal.g_mono.monotone (mul_nonneg hs h1.le)) (xi_facts hA hx0).2.1.le) hs
  even r b hr hrb _ := by
    have hb : A < b := hr.trans_le hrb
    set ρ := (b + A) / (b - A) / 2 with hρ
    have hb0 : 0 < b - A := sub_pos.2 hb
    have hρ1 : 1 / 2 < ρ := by rw [hρ, div_lt_div_iff_of_pos_right two_pos, lt_div_iff₀ hb0]; linarith
    have hρ0 : 0 < ρ := by linarith
    obtain ⟨κ, hκ1, hκ2⟩ := exists_between (show max 1 0 < 2 * ρ by rw [max_eq_left zero_le_one]; linarith)
    rw [max_eq_left zero_le_one] at hκ1
    have h1 : ∀ᶠ z in atTop, κ / ρ * Law.normal.G z ≤ z * Law.normal.g z := Law.late_normal (div_nonneg (by linarith) hρ0.le) (by rw [div_lt_iff₀ hρ0]; exact hκ2)
    obtain ⟨Z, hZ⟩ := eventually_atTop.1 h1
    refine ⟨κ, hκ1, ?_⟩
    filter_upwards [eventually_ge_atTop 0, (tendsto_id.atTop_mul_const (xi_pos hA hr)).eventually_ge_atTop Z] with s hs hs2 x hx
    have hxA : A < x := hr.trans_le hx.1
    have hx0 := hA.trans hxA
    have hz := hZ (s * xi A x) (hs2.trans (mul_le_mul_of_nonneg_left (xi_mono hA (hA.trans hr) hx.1) hs))
    have h2 : ρ * xi A x ≤ x * ((√(x / A) + √(A / x)) / (2 * x)) := by
      have e : x * ((√(x / A) + √(A / x)) / (2 * x)) = (√(x / A) + √(A / x)) / 2 := by field_simp
      rw [e]
      refine le_of_mul_le_mul_left ?_ (sub_pos.2 hxA)
      rw [(xi_facts hA hx0).2.2]
      have h3 : ρ * (x - A) ≤ (x + A) / 2 := by
        rw [hρ, div_div, div_mul_eq_mul_div, div_le_iff₀ (by linarith)]
        nlinarith [hx.2]
      have := mul_le_mul_of_nonneg_right h3 (xi_pos hA hxA).le
      linarith
    have h4 := mul_le_mul_of_nonneg_left h2 (mul_nonneg hs (Law.normal.g_pos (s * xi A x)).le)
    have h5 := mul_le_mul_of_nonneg_left hz hρ0.le
    have e : ρ * (κ / ρ * Law.normal.G (s * xi A x)) = κ * Law.normal.G (s * xi A x) := by field_simp
    rw [e] at h5
    simp only [bsBase]; linarith

end BS

/-- A Weibull and a LogLogistic by their survival. -/
lemma law_survival (L : Law) (m s : ℝ) : HasSurvival (L.base m s) fun x => exp (-L.G (s * (L.y x - m))) := fun x hx => ⟨by rw [log_exp, neg_neg]; rfl, L.base_haz _ _ hx⟩

lemma HasSurvival.congr {B : Base} {S S' : ℝ → ℝ} (h : HasSurvival B S) (e : ∀ x > 0, S x = S' x) : HasSurvival B S' := fun x hx => ⟨by rw [(h x hx).1, e x hx], (h x hx).2⟩

/-- Every one of the families has a path that gathers at `A`. -/
theorem further_path (M : Further) {A m : ℝ} (hA : 0 < A) (hAm : A < m) (hm : M.Allows m) : HasPath M A m := by
  have hsq : ∀ {c : ℝ}, 0 < c → ∀ {s : ℝ}, 0 < s → 0 < c * s ^ 2 := fun hc s hs => by positivity
  cases M with
  | gamma =>
    refine path_of_peaked one_pos (tendsto_id.atTop_div_const hA) (gamma_peaked hA hAm) hAm ?_
    filter_upwards [eventually_gt_atTop 0] with s hs
    have h1 : 0 < s ^ 2 := by positivity
    exact ⟨_, ⟨_, h1, _, div_pos h1 hA, rfl⟩, fun x hx _ => by have := gammaDens_base h1 (div_pos h1 hA) hx; exact ⟨this.1.symm, this.2.symm⟩⟩
  | beta =>
    have hm : m < 1 := hm
    have hc : 0 < A * (1 - A) := mul_pos hA (by linarith)
    refine path_of_peaked (by positivity) (tendsto_id.const_mul_atTop (by positivity)) (beta_peaked hA hAm hm) hAm ?_
    filter_upwards [eventually_gt_atTop 0] with s hs
    exact ⟨_, ⟨_, hsq hA hs, _, hsq (by linarith) hs, rfl⟩, Agree.rfl' _ _⟩
  | inverseGaussian =>
    refine path_of_peaked (by positivity) (tendsto_id.atTop_div_const (by positivity)) (inverse_peaked hA hAm) hAm ?_
    filter_upwards [eventually_gt_atTop 0] with s hs
    exact ⟨_, ⟨A, hA, s ^ 2, by positivity, rfl⟩, Agree.rfl' _ _⟩
  | birnbaumSaunders =>
    refine ⟨atTop, inferInstance, _, _, bs_gathers hA, fun _ _ => trivial, ?_⟩
    filter_upwards [eventually_gt_atTop 0, (bs_gathers hA).slope] with s hs h1
    refine ⟨_, ⟨1 / s, by positivity, A, hA, fun x hx => ⟨?_, h1 x hx⟩⟩, Agree.rfl' _ _⟩
    rw [log_exp, neg_neg]; simp only [bsBase]; congr 1; field_simp
  | gompertz =>
    refine ⟨atTop, inferInstance, _, _, gompertz_gathers hA, fun _ _ => trivial, ?_⟩
    filter_upwards [eventually_gt_atTop 0, (gompertz_gathers hA).slope] with s hs h1
    have hden : 0 < exp (s * A) - 1 := by have := add_one_lt_exp (mul_pos hs hA).ne'; nlinarith [mul_pos hs hA]
    refine ⟨_, ⟨s, hs, s / (exp (s * A) - 1), by positivity, fun x hx => ⟨?_, h1 x hx⟩⟩, Agree.rfl' _ _⟩
    rw [log_exp, neg_neg]; simp only [gompertzAt]; field_simp
  | gumbelLEV =>
    refine ⟨atTop, inferInstance, _, _, (gumbelLEV_gathers hA).1, fun _ _ => trivial, ?_⟩
    filter_upwards [eventually_gt_atTop 0, (gumbelLEV_gathers hA).1.slope] with s hs h1
    refine ⟨_, ⟨A, 1 / s, by positivity, fun x hx => ⟨?_, h1 x hx⟩⟩, Agree.rfl' _ _⟩
    simp only [placed, SpreadLaws.SpreadLaw.F]
    rw [sub_sub_cancel]; congr 6; field_simp
  | expoWeibull =>
    refine ⟨atTop, inferInstance, _, _, law_gathers_evenly .weibull hA, fun _ _ => trivial, ?_⟩
    filter_upwards [eventually_gt_atTop 0] with s hs
    refine ⟨_, ⟨A, hA, s, hs, 1, one_pos, (law_survival .weibull (log A) s).congr fun x hx => ?_⟩, Agree.rfl' _ _⟩
    rw [rpow_one, sub_sub_cancel, rpow_def_of_pos (div_pos hx hA), log_div hx.ne' hA.ne']
    simp only [Law.G, Law.y]; rw [mul_comm s]
  | generalizedGamma =>
    refine ⟨atTop, inferInstance, _, _, law_gathers_evenly .weibull hA, fun _ _ => trivial, ?_⟩
    filter_upwards [eventually_gt_atTop 0] with s hs
    refine ⟨_, ⟨log A, 1 / s, by positivity, 1, one_pos, (law_survival .weibull (log A) s).congr fun x hx => ?_⟩, Agree.rfl' _ _⟩
    have h1 : ∀ t, gammaAbove 1 t = exp (-t) := fun t => by unfold gammaAbove; simp only [sub_self, rpow_zero, mul_one]; exact integral_exp_neg_Ioi t
    rw [one_rpow, h1, Gamma_one, div_one, one_mul, one_mul]
    simp only [Law.G, Law.y]; congr 3; field_simp
  | generalizedF =>
    refine ⟨atTop, inferInstance, _, _, law_gathers_evenly .logLogistic hA, fun x hx => hx, ?_⟩
    filter_upwards [eventually_gt_atTop 0] with s hs
    have h2 : 0 < √(2 : ℝ) := by positivity
    refine ⟨_, ⟨log A, √2 / s, by positivity, 0, 1, one_pos, (law_survival .logLogistic (log A) s).congr fun x hx => ?_⟩, Agree.rfl' _ _⟩
    simp only [Law.G, Law.y]
    have e1 : ((0 : ℝ) ^ 2 + 2 * 1) = 2 := by norm_num
    rw [e1, zero_mul, add_zero, sub_zero, div_self two_ne_zero, sub_self]
    simp only [rpow_zero, mul_one, one_mul, intervalIntegral.integral_const, sub_zero, smul_eq_mul, div_one]
    have e2 : √2 * (log x - log A) / (√2 / s) = s * (log x - log A) := by field_simp
    rw [e2]
    set E := exp (s * (log x - log A)) with hE
    have hE0 : 0 < E := exp_pos _
    rw [exp_neg, exp_log (by positivity)]
    field_simp; ring

/-! ## The theorems -/

lemma gathers_at {l : Filter ℝ} {B : ℝ → Base} {A : ℝ} {ok : ℝ → Prop} (h : GathersEvenly l B A ok) : GathersAt l B A ok where
  haz_nonneg := h.haz_nonneg
  cum_nonneg := h.cum_nonneg.mono fun _ hk x hx => hk x (le_of_lt hx)
  before := h.before
  cum_at := h.cum_at
  haz_at := h.haz_at
  after r hr hok := ⟨(h.later r hr).1, by
    obtain ⟨κ, h1, h2⟩ := h.even r r hr le_rfl hok
    exact ⟨κ, h1, h2.mono fun k hk => hk r ⟨le_rfl, le_rfl⟩⟩⟩

variable {ι : Type*} [Fintype ι] {p : ℕ}

omit [Fintype ι] in
/-- A last age after all of finitely many, which the family allows. -/
lemma last_age [Finite ι] (M : Further) {A : ℝ} {x : ι → ℝ} (hA : M.Allows A) (hx : ∀ i, M.Allows (x i)) : ∃ m, A < m ∧ (∀ i, x i ≤ m) ∧ M.Allows m := by
  haveI := Fintype.ofFinite ι
  have hne : (insert A (Finset.univ.image x)).Nonempty := Finset.insert_nonempty _ _
  set T := (insert A (Finset.univ.image x)).max' hne with hT
  have h1 : A ≤ T := Finset.le_max' _ _ (Finset.mem_insert_self _ _)
  have h2 : ∀ i, x i ≤ T := fun i => Finset.le_max' _ _ (Finset.mem_insert_of_mem (Finset.mem_image_of_mem x (Finset.mem_univ i)))
  have h3 : M.Allows T := by
    rcases Finset.mem_insert.1 (Finset.max'_mem _ hne) with h | h
    · rw [hT, h]; exact hA
    · obtain ⟨i, -, hi⟩ := Finset.mem_image.1 h
      rw [hT, ← hi]; exact hx i
  cases M with
  | beta => exact ⟨(T + 1) / 2, by have : T < 1 := h3; linarith, fun i => by have : T < 1 := h3; linarith [h2 i], by have : T < 1 := h3; change (T + 1) / 2 < 1; linarith⟩
  | _ => exact ⟨T + 1, by linarith, fun i => by linarith [h2 i], trivial⟩

lemma agree_lik {D : AddData ι p} (hD : D.Legal) {m : ℝ} (hm : ∀ i, D.x i ≤ m) {B B' : Base} (h : Agree m B B') (β : Fin p → ℝ) : (D.Finite B β ↔ D.Finite B' β) ∧ D.logLik B β = D.logLik B' β := by
  have e1 : ∀ i, D.haz B' β i = D.haz B β i := fun i => by unfold AddData.haz; rw [(h _ (hD.x_pos i) (hm i)).1]
  have e2 : ∀ i, D.cum B' β i = D.cum B β i := fun i => by unfold AddData.cum; rw [(h _ (hD.x_pos i) (hm i)).2]
  constructor
  · simp only [AddData.Finite, AddData.InSupport, e1, e2]
  · simp only [AddData.logLik, e1, e2]

/-- **Theorem A1** of additive_distributional.rst with **More baselines**: for a Gamma, a Beta, a BirnbaumSaunders, an InverseGaussian, a Gompertz, a GumbelLEV, an ExpoWeibull, a GeneralizedGamma and a GeneralizedF (late ages below `e A`), under the conditions of Theorem A1, the
log-likelihood has no upper limit among the members of the family. -/
theorem additive_no_limit_more (M : Further) {D : AddData ι p} (hD : D.Legal) (hages : ∀ i, M.Allows (D.x i)) {A : ℝ} (hA : ∃ i, D.x i = A) {u : ℝ → Fin p → ℝ} {d : Fin p → ℝ} (hm : Moves D A u d) (hok : ∀ i, A < D.x i → M.Reaches A (D.x i))
    (hlate : ∃ i ∈ D.failed, A ≤ D.x i) (hearly : ∀ i ∈ D.failed, D.x i < A → 0 < d ⬝ᵥ D.z i) : ∀ V : ℝ, ∃ B, M.member B ∧ ∃ β, D.Finite B β ∧ V < D.logLik B β := by
  obtain ⟨i, rfl⟩ := hA
  obtain ⟨m, h1, h2, h3⟩ := last_age M (hages i) hages
  obtain ⟨l, hl, B, ok, hB, hr, hmem⟩ := further_path M (hD.x_pos i) h1 h3
  obtain ⟨β, k1, k2⟩ := additive_no_limit_path (gathers_at hB) hD hm (fun j hj => hr _ (hok j hj)) hlate hearly
  intro V
  obtain ⟨s, hf, hV, B', hB', hag⟩ := (k1.and ((k2.eventually_gt_atTop V).and hmem)).exists
  obtain ⟨e1, e2⟩ := agree_lik hD h2 hag (β s)
  exact ⟨B', hB', β s, e1.1 hf, by rwa [← e2]⟩

/-- **Theorem A2** of additive_distributional.rst for a Gompertz: as for a Gumbel, with the distances in the age itself. -/
theorem additive_no_limit_paired_gompertz {D : AddData ι p} (hD : D.Legal) {A : ℝ} (hA : ∃ i, D.x i = A) {u : ℝ → Fin p → ℝ} {d : Fin p → ℝ} (hm : Moves D A u d) {late lose : Finset ι} (hlate : ∀ i, i ∈ late ↔ i ∈ D.failed ∧ A < D.x i)
    (hlose : ∀ i, i ∈ lose ↔ i ∈ D.failed ∧ D.x i < A ∧ ¬ 0 < d ⬝ᵥ D.z i) (hne : late.Nonempty ∨ lose.Nonempty) (hsum : ∑ i ∈ lose, D.n i * (A - D.x i) ≤ ∑ i ∈ late, D.n i * (D.x i - A)) :
    ∀ V : ℝ, ∃ B, Further.gompertz.member B ∧ ∃ β, D.Finite B β ∧ V < D.logLik B β := by
  have hA0 : 0 < A := by obtain ⟨i, rfl⟩ := hA; exact hD.x_pos i
  have hden : ∀ {s : ℝ}, 0 < s → 0 < exp (s * A) - 1 := fun hs => by have := add_one_lt_exp (mul_pos hs hA0).ne'; nlinarith [mul_pos hs hA0]
  have hsplit : ∀ s x : ℝ, exp (s * x) = exp (s * (x - A)) * exp (s * A) := fun s x => by rw [← exp_add]; congr 1; ring
  have hlow : ∀ i, ∀ᶠ s in atTop, s * exp (s * (D.x i - A)) * 1 ≤ (gompertzAt A s).haz (D.x i) := fun i => by
    filter_upwards [eventually_gt_atTop 0] with s hs
    simp only [gompertzAt, mul_one]
    rw [le_div_iff₀ (hden hs), hsplit s (D.x i)]
    have := mul_pos hs (exp_pos (s * (D.x i - A)))
    linarith
  have hup : ∀ i, ∃ C ≥ 0, ∀ᶠ s in atTop, (gompertzAt A s).cum (D.x i) ≤ C * exp (s * (D.x i - A)) := fun i => by
    refine ⟨2, by norm_num, ?_⟩
    filter_upwards [eventually_gt_atTop 0, (tendsto_exp_atTop.comp (tendsto_id.atTop_mul_const hA0)).eventually_ge_atTop 2] with s hs h3
    have h3 : 2 ≤ exp (s * A) := h3
    simp only [gompertzAt]
    rw [div_le_iff₀ (hden hs), hsplit s (D.x i)]
    have := mul_le_mul_of_nonneg_left h3 (exp_pos (s * (D.x i - A))).le
    linarith
  obtain ⟨β, h1, h2⟩ := no_limit_paired_path (gathers_at (gompertz_gathers hA0)) hD (δ := fun i => D.x i - A) (J := fun _ => 1) (fun _ => one_pos) hlow hup hm (fun _ _ => trivial) hlate hlose hne (by simpa only [neg_sub] using hsum)
  intro V
  obtain ⟨s, hf, hV, hs, h3⟩ := (h1.and ((h2.eventually_gt_atTop V).and ((eventually_gt_atTop 0).and (gompertz_gathers hA0).slope))).exists
  refine ⟨_, ⟨s, hs, s / (exp (s * A) - 1), div_pos hs (hden hs), fun x hx => ⟨?_, h3 x hx⟩⟩, β s, hf, hV⟩
  have := hden hs
  rw [log_exp, neg_neg]; simp only [gompertzAt]; field_simp

/-! ### Rows of every kind -/

/-- The ages of a row: of its window, and those at which its unit was looked at. -/
def AgeOf (r : LookedRow p) (t : ℝ) : Prop := r.l' = t ∨ r.b' = t ∨ r.LookedAt t

lemma agree_row {r : LookedRow p} {m : ℝ} (hr : ∀ t, AgeOf r t → 0 < t ∧ t ≤ m) {B B' : Base} (h : Agree m B B') (β : Fin p → ℝ) :
    r.seen B' β = r.seen B β ∧ r.window B' β = r.window B β ∧ ∀ t, AgeOf r t → r.haz B' β t = r.haz B β t ∧ r.cum B' β t = r.cum B β t := by
  have e : ∀ t, AgeOf r t → r.haz B' β t = r.haz B β t ∧ r.cum B' β t = r.cum B β t := fun t ht => by
    obtain ⟨h1, h2⟩ := h t (hr t ht).1 (hr t ht).2
    unfold LookedRow.haz LookedRow.cum; rw [h1, h2]; exact ⟨rfl, rfl⟩
  have epast : ∀ l : WithBot ℝ, (∀ t : ℝ, l = t → AgeOf r t) → past (r.cum B' β) l = past (r.cum B β) l := fun l hl => by
    induction l using WithBot.recBotCoe with
    | bot => rfl
    | coe t => simp only [past]; rw [(e t (hl t rfl)).2]
  have ebeyond : ∀ b : WithTop ℝ, (∀ t : ℝ, b = t → AgeOf r t) → beyond (r.cum B' β) b = beyond (r.cum B β) b := fun b hb => by
    induction b using WithTop.recTopCoe with
    | top => rfl
    | coe t => simp only [beyond]; rw [(e t (hb t rfl)).2]
  refine ⟨?_, ?_, e⟩
  · unfold LookedRow.seen
    cases hk : r.look with
    | failed x =>
      have hx : AgeOf r x := Or.inr (Or.inr (by unfold LookedRow.LookedAt; rw [hk]))
      simp only; rw [(e x hx).1, (e x hx).2]
    | between l b =>
      simp only
      rw [epast l fun t ht => Or.inr (Or.inr (by unfold LookedRow.LookedAt; rw [hk]; exact Or.inl ht)), ebeyond b fun t ht => Or.inr (Or.inr (by unfold LookedRow.LookedAt; rw [hk]; exact Or.inr ht))]
  · unfold LookedRow.window
    rw [epast r.l' fun t ht => Or.inl ht, ebeyond r.b' fun t ht => Or.inr (Or.inl ht)]

lemma alive_age {r : LookedRow p} {t : ℝ} (h : r.Alive t ∨ r.Dead t) : AgeOf r t := by
  rcases h with ⟨-, h | h⟩ | h | h
  · exact Or.inl h
  · refine Or.inr (Or.inr ?_)
    unfold LookedRow.LookedAt
    cases hk : r.look with
    | failed x => rw [hk] at h; exact h
    | between l b => rw [hk] at h; exact Or.inl h
  · exact Or.inr (Or.inl h)
  · refine Or.inr (Or.inr ?_)
    unfold LookedRow.LookedAt
    cases hk : r.look with
    | failed x => rw [hk] at h; exact h.elim
    | between l b => rw [hk] at h; exact Or.inr h

/-- **Theorem A11** of additive_distributional.rst for the baselines of **More baselines**, with every kind of row and window. Every age of a row is above 0 (for a GumbelLEV, whose life can start below 0, `additive_no_limit_looked` and `gumbelLEV_gathers` have units seen at 0 too), and is
one that the family allows. -/
theorem additive_no_limit_looked_more (M : Further) {D : ι → LookedRow p} {A : ℝ} {R : Finset ℝ} {u : ℝ → Fin p → ℝ} {d : Fin p → ℝ} (hD : ∀ i, (D i).Legal) (hages : ∀ i t, AgeOf (D i) t → 0 < t ∧ M.Allows t) (hA : 0 < A)
    (hc : Cancels D A R u (M.Reaches A)) (hh : Helps D A R u d) (hlast : ∀ i x, (D i).look = .failed x → x ≤ A) (hat : ∃ i, (D i).look = .failed A) :
    ∀ V : ℝ, ∃ B, M.member B ∧ ∃ β, LookedFinite D B β ∧ V < lookedLik D B β := by
  classical
  -- the ages are finitely many
  have hfin : ∃ S : Finset ℝ, ∀ i t, AgeOf (D i) t → t ∈ S := by
    have h1 : ∀ i, {t | AgeOf (D i) t}.Finite := fun i => by
      have hb : ∀ l : WithBot ℝ, {t : ℝ | l = t}.Finite := fun l => Set.Subsingleton.finite fun a ha b hb => WithBot.coe_injective ((show l = a from ha).symm.trans hb)
      have ht : ∀ l : WithTop ℝ, {t : ℝ | l = t}.Finite := fun l => Set.Subsingleton.finite fun a ha b hb => WithTop.coe_injective ((show l = a from ha).symm.trans hb)
      have hk : {t | (D i).LookedAt t}.Finite := by
        unfold LookedRow.LookedAt
        cases (D i).look with
        | failed x => exact (Set.finite_singleton x).subset fun t ht => Eq.symm ht
        | between l b => exact (hb l).union (ht b)
      exact (hb (D i).l').union ((ht (D i).b').union hk)
    refine ⟨Finset.univ.biUnion fun i => (h1 i).toFinset, fun i t ht => Finset.mem_biUnion.2 ⟨i, Finset.mem_univ i, (h1 i).mem_toFinset.2 ht⟩⟩
  obtain ⟨S, hS⟩ := hfin
  obtain ⟨j, hj⟩ := hat
  have hjA : AgeOf (D j) A := Or.inr (Or.inr (by unfold LookedRow.LookedAt; rw [hj]))
  let S' := S.filter fun t => M.Allows t
  obtain ⟨m, h1, h2, h3⟩ := last_age (ι := S') M (hages j A hjA).2 (x := fun t => t.1) fun t => (Finset.mem_filter.1 t.2).2
  have hle : ∀ i t, AgeOf (D i) t → 0 < t ∧ t ≤ m := fun i t ht => ⟨(hages i t ht).1, h2 ⟨t, Finset.mem_filter.2 ⟨hS i t ht, (hages i t ht).2⟩⟩⟩
  obtain ⟨l, hl, B, ok, hB, hr, hmem⟩ := further_path M hA h1 h3
  have hc' : Cancels D A R u ok := ⟨hc.ages, fun r hr' => hr r (hc.ok_ages r hr'), hc.at_r, hc.off_r, hc.dead_before, hc.dead_after, hc.together, fun r hr' i b hb hub => hr b (hc.ok_dead r hr' i b hb hub), hc.zero⟩
  have hzero : ∀ i, ¬ ((D i).SeenAtZero ∨ (D i).l' = (0 : ℝ)) := fun i h => by
    have : AgeOf (D i) 0 := by
      rcases h with h | h
      · refine Or.inr (Or.inr ?_)
        unfold LookedRow.SeenAtZero at h
        unfold LookedRow.LookedAt
        cases hk : (D i).look with
        | failed x => rw [hk] at h; exact h
        | between l b => rw [hk] at h; exact Or.inl h
      · exact Or.inl h
    exact lt_irrefl _ (hages i 0 this).1
  obtain ⟨β, k1, k2⟩ := additive_no_limit_looked hB hD hc' hh hA (fun ⟨i, h⟩ => absurd h (hzero i)) hlast ⟨j, hj⟩
  intro V
  obtain ⟨s, hf, hV, B', hB', hag⟩ := (k1.and ((k2.eventually_gt_atTop V).and hmem)).exists
  have e := fun i => agree_row (hle i) hag (β s)
  refine ⟨B', hB', β s, fun i => ⟨fun t ht => ?_, fun t ht => ?_, by rw [(e i).1]; exact (hf i).2.2.1, by rw [(e i).2.1]; exact (hf i).2.2.2⟩, ?_⟩
  · have hage : AgeOf (D i) t := by
      rcases ht with ht | ht | ⟨-, ht⟩
      exacts [alive_age (Or.inl ht), alive_age (Or.inr ht), absurd ht (hzero i)]
    rw [((e i).2.2 t hage).2]; exact (hf i).1 t ht
  · rw [((e i).2.2 t (Or.inr (Or.inr ht))).1]; exact (hf i).2.1 t ht
  · have : lookedLik D B' (β s) = lookedLik D (B s) (β s) := by unfold lookedLik; exact Finset.sum_congr rfl fun i _ => by rw [(e i).1, (e i).2.1]
    rwa [this]

end Surpyval.AdditiveMoreNoLimit

#print axioms Surpyval.AdditiveMoreNoLimit.further_path
#print axioms Surpyval.AdditiveMoreNoLimit.additive_no_limit_more
#print axioms Surpyval.AdditiveMoreNoLimit.additive_no_limit_paired_gompertz
#print axioms Surpyval.AdditiveMoreNoLimit.additive_no_limit_looked_more
