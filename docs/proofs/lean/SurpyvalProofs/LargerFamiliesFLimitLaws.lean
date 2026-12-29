import SurpyvalProofs.LargerFamiliesFLimits

/-!
The limit laws of the GeneralizedF, of larger_families.rst: every GeneralizedGamma, the power laws that stop at an age, the Pareto laws that begin at one, and
the laws with two exponential tails; and no others.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesTypes Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesF
open Surpyval.LargerFamiliesFLaws Surpyval.LargerFamiliesDensity Surpyval.LargerFamiliesGammaLimits Surpyval.LargerFamiliesLimits
open Surpyval.LargerFamiliesFLimits Surpyval.LargerFamiliesGamma

namespace Surpyval.LargerFamiliesFLimitLaws

/-! ## The shapes that the bells tend to, as densities -/

/-- A density that is `c E` is `E` over its integral. -/
lemma shape_of {f E : ℝ → ℝ} (hf : ∫ y, f y = 1) {c : ℝ} (hc : 0 < c) (h : ∀ y, f y = c * E y) : 0 < ∫ w, E w ∧ (fun w => E w / ∫ w, E w) = f := by
  have h1 : c * ∫ w, E w = 1 := by rw [← integral_const_mul, ← hf]; exact integral_congr_ae (.of_forall fun y => (h y).symm)
  have h2 : 0 < ∫ w, E w := by by_contra! hn; have := mul_nonpos_of_nonneg_of_nonpos hc.le hn; linarith
  refine ⟨h2, ?_⟩
  ext w
  rw [h, div_eq_iff h2.ne']
  calc E w = E w * (c * ∫ w, E w) := by rw [h1, mul_one]
    _ = _ := by ring

variable {p a : ℝ}

/-- A member's bell is a member. -/
lemma bell_mem (hp : 0 < p) (hp1 : p < 1) (ha : 0 < a) {l : ℝ} (hl : 0 < l) : bell a p l ∈ GF := by
  have hs : 0 < a / p := div_pos ha hp
  have h := member_bell hp hp1 hs hl
  rw [mul_div_cancel₀ _ hp.ne'] at h
  rw [← h]; exact mem_gf hp hp1 hs (mul_pos hs hl) _

lemma gf_density {g : ℝ → ℝ} (hg : g ∈ GF) : IsDensity g := ⟨fun y => (gf_laws.pos g hg y).le, gf_laws.integrable g hg, gf_laws.one g hg⟩

lemma gg_density {g : ℝ → ℝ} (hg : g ∈ GG) : IsDensity g := ⟨fun y => (gg_laws.pos g hg y).le, gg_laws.integrable g hg, gg_laws.one g hg⟩

lemma shape_member (hp : 0 < p) (hp1 : p < 1) (ha : 0 < a) :
    0 < ∫ w, exp (a * (w - soft p (exp w - 1))) ∧ (fun w => exp (a * (w - soft p (exp w - 1))) / ∫ w, exp (a * (w - soft p (exp w - 1)))) ∈ GF := by
  have e : (fun w => exp (a * (w - soft p (exp w - 1)))) = fun w => exp (hb a p (1 * w)) := by
    ext w; rw [soft, ite_eq_right hp.ne', one_mul, hb]
  have h := gf_density (bell_mem hp hp1 ha one_pos)
  have i : Integrable fun w => exp (hb a p (1 * w)) := by simpa using hb_integrable ha hp hp1
  have := integral_exp_pos i
  rw [← e] at this
  refine ⟨this, ?_⟩
  have e2 := bell_mem hp hp1 ha one_pos
  have e3 : bell a p 1 = fun w => exp (a * (w - soft p (exp w - 1))) / ∫ w, exp (a * (w - soft p (exp w - 1))) := by
    ext w; rw [e]; have := congrFun e w; rw [this]; rfl
  rwa [← e3]

lemma shape_gamma (ha : 0 < a) :
    0 < ∫ w, exp (a * (w - soft 0 (exp w - 1))) ∧ (fun w => exp (a * (w - soft 0 (exp w - 1))) / ∫ w, exp (a * (w - soft 0 (exp w - 1)))) =
      placed (gfamily.dens a) a 0 ∧ placed (gfamily.dens a) a 0 = ggLaw 0 (√a / a) (1 / √a) := by
  have e : placed (gfamily.dens a) a 0 = ggLaw 0 (√a / a) (1 / √a) := by
    have h1 : 1 / √a ≠ 0 := by have := sqrt_pos.2 ha; positivity
    rw [← ggamma_eq_placed ha ha]; ext y; rw [ggLaw, ite_eq_right h1, zero_div]
  have hm : ggLaw 0 (√a / a) (1 / √a) ∈ GG := ⟨_, _, _, div_pos (sqrt_pos.2 ha) ha, rfl⟩
  have h := shape_of (f := placed (gfamily.dens a) a 0) (E := fun w => exp (a * (w - soft 0 (exp w - 1)))) (by rw [e]; exact (gg_density hm).one)
    (c := a * exp (gc a)) (by positivity) fun y => ?_
  · exact ⟨h.1, h.2, e⟩
  · simp only [placed]
    show a * exp (gc a + gpsi (a, a * y - 0)) = _
    rw [exp_add, soft, ite_eq_left rfl, gpsi]
    simp only [sub_zero]
    rw [mul_div_cancel_left₀ _ ha.ne', ← mul_assoc]; congr 2; ring

lemma shape_normal : 0 < ∫ w : ℝ, exp (-w ^ 2 / 2) ∧ (fun w : ℝ => exp (-w ^ 2 / 2) / ∫ w : ℝ, exp (-w ^ 2 / 2)) = ggLaw 0 1 0 :=
  shape_of (gg_density ⟨0, 1, 0, one_pos, rfl⟩).one (c := 1 / (1 * √(2 * π))) (by positivity) fun y => by
    rw [ggLaw, ite_eq_left rfl]; simp

lemma shape_power : 0 < ∫ w, powerD w ∧ (fun w => powerD w / ∫ w, powerD w) = powerD :=
  shape_of powerD_density.one one_pos fun y => (one_mul _).symm

lemma shape_tails (hp : 0 < p) (hp1 : p < 1) : 0 < ∫ w, exp (w - max w 0 / p) ∧ (fun w => exp (w - max w 0 / p) / ∫ w, exp (w - max w 0 / p)) =
    twoTails 1 (1 / p - 1) 0 := by
  have h2 : 0 < 1 / p - 1 := by rw [sub_pos, lt_div_iff₀ hp]; linarith
  refine shape_of (twoTails_density one_pos h2 0).one (c := 1 * (1 / p - 1) / (1 + (1 / p - 1))) (by positivity) fun y => ?_
  rw [twoTails]
  congr 2
  split_ifs with h
  · rw [max_eq_right h]; ring
  · rw [max_eq_left (not_le.1 h).le]; ring

lemma twoTails_moved {r₁ r₂ r : ℝ} (hr : 0 < r) (h1 : 0 < r₁) (h2 : 0 < r₂) (m a : ℝ) :
    placed (twoTails r₁ r₂ m) r a = twoTails (r * r₁) (r * r₂) ((m + a) / r) := by
  ext y
  have h : r * y - a ≤ m ↔ y ≤ (m + a) / r := by rw [le_div_iff₀ hr]; constructor <;> intro h <;> linarith
  have e : r * r₁ * (r * r₂) / (r * r₁ + r * r₂) = r * (r₁ * r₂ / (r₁ + r₂)) := by field_simp
  simp only [placed, twoTails, h]
  rw [e, mul_assoc r]
  congr 3
  split_ifs <;> field_simp <;> ring

lemma twoTails_reversed {r₁ r₂ : ℝ} (m y : ℝ) : twoTails r₁ r₂ m (-y) = twoTails r₂ r₁ (-m) y := by
  simp only [twoTails]
  rw [mul_comm r₁ r₂, add_comm r₁ r₂]
  congr 2
  rcases lt_trichotomy y (-m) with h | h | h
  · rw [ite_eq_right (by linarith), ite_eq_left h.le]; ring
  · rw [ite_eq_left (by linarith), ite_eq_left h.le, h]; ring
  · rw [ite_eq_left (by linarith), ite_eq_right (by linarith)]; ring

/-! ## The limit of a sequence whose bells converge -/

variable {μ : ProbabilityMeasure ℝ}

/-- A member at any scale. -/
lemma any_scale (hp : 0 < p) (hp1 : p < 1) {s r : ℝ} (hs : 0 < s) (hr : 0 < r) (b : ℝ) {l : ℝ} (hl : 0 < l) :
    ∃ R > 0, ∃ A, placed ((ffamily p hp hp1).dens s) r b = placed (bell (p * s) p l) R A := by
  refine ⟨r / (s * l), by positivity, (b + s * mode p) / (s * l), ?_⟩
  rw [← member_bell hp hp1 hs hl, placed_twice]
  congr 1 <;> field_simp; ring

theorem limit_of_bells {g : ℕ → ℝ → ℝ} (hd : ∀ n, IsDensity (g n)) (hP : Tendsto (fun n => lawD (hd n)) atTop (𝓝 μ))
    (hdir : ∀ y, (μ : Measure ℝ) ≠ Measure.dirac y) {as ps ls : ℕ → ℝ} (has : ∀ n, 0 < as n) (hps : ∀ n, 0 < ps n) (hps1 : ∀ n, ps n < 1)
    (hls : ∀ n, 0 < ls n) (hg : ∀ n, ∃ R > 0, ∃ A, g n = placed (bell (as n) (ps n) (ls n)) R A) {E : ℝ → ℝ} {Z : Set ℝ} (hZ : Z.Countable)
    (lim : ∀ w, w ∉ Z → ∀ ws : ℕ → ℝ, Tendsto ws atTop (𝓝 w) → Tendsto (fun n => exp (hb (as n) (ps n) (ls n * ws n))) atTop (𝓝 (E w)))
    {c : ℝ} (hc0 : 0 < c) (c1 : c ∉ Z) (c2 : -c ∉ Z) (e1 : E c < 1) (e2 : E (-c) < 1) (hpos : 0 < ∫ w, E w)
    (hE : IsDensity fun w => E w / ∫ w, E w) : ∃ r b, 0 < r ∧ (μ : Measure ℝ) = lawOf (placed (fun w => E w / ∫ w, E w) r b) := by
  choose R hR A hA using hg
  have peak : ∀ n, ∃ u, Peaked (bell (as n) (ps n) (ls n)) u := fun n => by
    have hm := bell_mem (hps n) (hps1 n) (has n) (hls n)
    obtain ⟨ψ, law, -⟩ := gf_logConcave _ hm
    exact Surpyval.LargerFamiliesBounded.exists_peak law (gf_laws.integrable _ hm) (gf_laws.one _ hm)
  choose u hu using peak
  have conc : ∀ n, ConcaveOn ℝ univ fun w => hb (as n) (ps n) (ls n * w) := fun n => by
    refine ⟨convex_univ, fun x _ y _ s t hs ht hst => ?_⟩
    have := (hb_concave (has n) (hps n) (hps1 n)).2 (mem_univ (ls n * x)) (mem_univ (ls n * y)) hs ht hst
    simp only [smul_eq_mul] at this ⊢
    rwa [show ls n * (s * x + t * y) = s * (ls n * x) + t * (ls n * y) by ring]
  have bells := bells_tendsto (h := fun n w => hb (as n) (ps n) (ls n * w)) conc (fun n => by simp only [mul_zero, hb_zero])
    (fun n w => hb_nonpos (has n).le (hps n) (hps1 n) _) (fun n => (hb_integrable (has n) (hps n) (hps1 n)).comp_mul_left' (hls n).ne') hZ lim hc0 c1 c2
    e1 e2 hpos
  have hP' : Tendsto (fun n => lawD (peaked_placed (hu n) (hR n) (A n)).isDensity) atTop (𝓝 μ) :=
    hP.congr fun n => Subtype.ext (congrArg lawOf (hA n))
  obtain ⟨r, b, hr, e⟩ := families_types hu hE hZ bells hR hP' hdir
  exact ⟨r, b, hr, e⟩

/-! ## The four kinds -/

/-- The laws at the edge of the GeneralizedF: the GeneralizedGammas, the power and the Pareto laws, the laws with two tails. -/
def Edge (μ : Measure ℝ) : Prop :=
  (∃ g ∈ GG, μ = lawOf g) ∨ (∃ m r, 0 < r ∧ (μ = lawOf (powerLaw m r) ∨ μ = lawOf (paretoLaw m r))) ∨
    ∃ r₁ r₂ m, 0 < r₁ ∧ 0 < r₂ ∧ μ = lawOf (twoTails r₁ r₂ m)

theorem limit_half {g : ℕ → ℝ → ℝ} (hd : ∀ n, IsDensity (g n)) (hP : Tendsto (fun n => lawD (hd n)) atTop (𝓝 μ))
    (hdir : ∀ y, (μ : Measure ℝ) ≠ Measure.dirac y) {as ps : ℕ → ℝ} (has : ∀ n, 0 < as n) (hps : ∀ n, 0 < ps n) (hps2 : ∀ n, ps n ≤ 1 / 2)
    (hg : ∀ n l, 0 < l → ∃ R > 0, ∃ A, g n = placed (bell (as n) (ps n) l) R A) : (∃ g ∈ GF, (μ : Measure ℝ) = lawOf g) ∨ Edge μ := by
  -- the shapes converge, some of them
  have inside : ∀ n, (as n / (1 + as n), ps n) ∈ Icc (0 : ℝ) 1 ×ˢ Icc (0 : ℝ) (1 / 2) := fun n => by
    have := has n
    exact ⟨⟨by positivity, by rw [div_le_one (by positivity)]; linarith⟩, (hps n).le, hps2 n⟩
  obtain ⟨⟨x, p⟩, ⟨hx, hp⟩, φ, hφ, hlim⟩ := (isCompact_Icc.prod isCompact_Icc).tendsto_subseq inside
  have hx1 : Tendsto (fun n => as (φ n) / (1 + as (φ n))) atTop (𝓝 x) := (continuous_fst.tendsto _).comp hlim
  have hp1 : Tendsto (fun n => ps (φ n)) atTop (𝓝 p) := (continuous_snd.tendsto _).comp hlim
  have p1 : ∀ n, ps (φ n) < 1 := fun n => by linarith [hps2 (φ n)]
  have hP' := hP.comp hφ.tendsto_atTop
  have pl : p < 1 := by linarith [show p ≤ 1 / 2 from hp.2]
  have p0 : 0 ≤ p := hp.1
  rcases eq_or_lt_of_le (show x ≤ 1 from hx.2) with rfl | hx2
  · -- the shape runs off: a Normal
    have at0 : Tendsto (fun n => as (φ n)) atTop atTop := by
      have h1 : Tendsto (fun n => 1 - as (φ n) / (1 + as (φ n))) atTop (𝓝[>] 0) := by
        refine tendsto_nhdsWithin_iff.2 ⟨by simpa using hx1.const_sub 1, .of_forall fun n => ?_⟩
        have := has (φ n)
        rw [mem_Ioi, sub_pos, div_lt_one (by positivity)]; linarith
      have h2 := tendsto_atTop_add_const_right _ (-1 : ℝ) h1.inv_tendsto_nhdsGT_zero
      refine h2.congr fun n => ?_
      have := has (φ n)
      have h3 : (1 : ℝ) + as (φ n) ≠ 0 := by positivity
      have h4 : 1 - as (φ n) / (1 + as (φ n)) = (1 + as (φ n))⁻¹ := by field_simp; ring
      simp only [Pi.inv_apply]; rw [h4, inv_inv]; ring
    have ls : ∀ n, 0 < 1 / √(as (φ n) * (1 - ps (φ n))) := fun n =>
      one_div_pos.2 (sqrt_pos.2 (mul_pos (has _) (by linarith [p1 n])))
    obtain ⟨hpos, e⟩ := shape_normal
    have hm : ggLaw 0 1 0 ∈ GG := ⟨0, 1, 0, one_pos, rfl⟩
    have small : ∀ c : ℝ, c ^ 2 = 1 → exp (-c ^ 2 / 2) < 1 := fun c hc => by rw [exp_lt_one_iff, hc]; norm_num
    obtain ⟨r, b, hr, h⟩ := limit_of_bells (fun n => hd (φ n)) hP' hdir (fun n => has (φ n)) (fun n => hps (φ n)) p1 ls (fun n => hg _ _ (ls n))
      (E := fun w => exp (-w ^ 2 / 2)) countable_empty (fun w _ ws hws => (continuous_exp.tendsto _).comp
        (hb_normal (fun n => has (φ n)) (fun n => hps (φ n)) (fun n => hps2 (φ n)) at0 hws)) one_pos (notMem_empty _) (notMem_empty _)
      (small 1 (by norm_num)) (small (-1) (by norm_num)) hpos (by rw [e]; exact gg_density hm)
    rw [e] at h
    exact Or.inr (Or.inl ⟨_, gg_laws.placed _ hm r b hr, h⟩)
  · have at1 : Tendsto (fun n => as (φ n)) atTop (𝓝 (x / (1 - x))) := by
      refine (hx1.div (hx1.const_sub 1) (by linarith)).congr fun n => ?_
      have := has (φ n)
      have h3 : (1 : ℝ) + as (φ n) ≠ 0 := by positivity
      have h4 : 1 - as (φ n) / (1 + as (φ n)) = (1 + as (φ n))⁻¹ := by field_simp; ring
      simp only [Pi.div_apply]; rw [h4]; field_simp
    rcases eq_or_lt_of_le (show 0 ≤ x from hx.1) with rfl | hx3
    · -- the shape falls to 0
      rw [zero_div] at at1
      have ls : ∀ n, 0 < 1 / as (φ n) := fun n => one_div_pos.2 (has _)
      rcases eq_or_lt_of_le p0 with rfl | hp3
      · obtain ⟨hpos, e⟩ := shape_power
        have n1 : (1 : ℝ) ∉ ({0} : Set ℝ) := by simp
        have n2 : (-1 : ℝ) ∉ ({0} : Set ℝ) := by simp
        obtain ⟨r, b, hr, h⟩ := limit_of_bells (fun n => hd (φ n)) hP' hdir (fun n => has (φ n)) (fun n => hps (φ n)) p1 ls (fun n => hg _ _ (ls n))
          (E := powerD) (countable_singleton 0) (fun w hw ws hws =>
            hb_power (fun n => has (φ n)) (fun n => hps (φ n)) (fun n => hps2 (φ n)) at1 hp1 hws hw) one_pos n1 n2
          (by rw [powerD, ite_eq_right (by norm_num)]; norm_num) (by rw [powerD, ite_eq_left (by norm_num), exp_lt_one_iff]; norm_num) hpos
          (by rw [e]; exact powerD_density)
        rw [e] at h
        refine Or.inr (Or.inr (Or.inl ⟨b / r, r, hr, Or.inl ?_⟩))
        rw [h, powerLaw_placed _ hr, mul_div_cancel₀ _ hr.ne']
      · obtain ⟨hpos, e⟩ := shape_tails hp3 pl
        have h2 : 0 < 1 / p - 1 := by rw [sub_pos, lt_div_iff₀ hp3]; linarith
        obtain ⟨r, b, hr, h⟩ := limit_of_bells (fun n => hd (φ n)) hP' hdir (fun n => has (φ n)) (fun n => hps (φ n)) p1 ls (fun n => hg _ _ (ls n))
          (E := fun w => exp (w - max w 0 / p)) countable_empty (fun w _ ws hws => (continuous_exp.tendsto _).comp
            (hb_twoTails (fun n => has (φ n)) (fun n => hps (φ n)) (fun n => hps2 (φ n)) at1 hp1 hp3 hws)) one_pos (notMem_empty _) (notMem_empty _)
          (by rw [exp_lt_one_iff, max_eq_left zero_le_one]; linarith) (by rw [exp_lt_one_iff, max_eq_right (by norm_num)]; norm_num) hpos
          (by rw [e]; exact twoTails_density one_pos h2 0)
        rw [e, twoTails_moved hr one_pos h2] at h
        exact Or.inr (Or.inr (Or.inr ⟨_, _, _, by positivity, by positivity, h⟩))
    · -- the shape keeps a size
      have a0 : 0 < x / (1 - x) := div_pos hx3 (by linarith)
      set a := x / (1 - x)
      have lim : ∀ w, w ∉ (∅ : Set ℝ) → ∀ ws : ℕ → ℝ, Tendsto ws atTop (𝓝 w) →
          Tendsto (fun n => exp (hb (as (φ n)) (ps (φ n)) (1 * ws n))) atTop (𝓝 (exp (a * (w - soft p (exp w - 1))))) := fun w _ ws hws =>
        (continuous_exp.tendsto _).comp (by simp only [one_mul]; exact hb_steady (fun n => hps (φ n)) at1 hp1 p0 pl hws)
      have small : ∀ w : ℝ, w ≠ 0 → exp (a * (w - soft p (exp w - 1))) < 1 := fun w hw => by
        rw [exp_lt_one_iff]
        refine mul_neg_of_pos_of_neg a0 (sub_neg.2 ?_)
        have h1 := add_one_lt_exp hw
        rcases eq_or_lt_of_le p0 with rfl | hp3
        · rw [soft, ite_eq_left rfl]; linarith
        · rw [soft, ite_eq_right hp3.ne', lt_div_iff₀ hp3, lt_log_iff_exp_lt (arg_pos hp3 pl w)]
          have := strictConvexOn_exp.2 (mem_univ w) (mem_univ 0) hw hp3 (show 0 < 1 - p by linarith) (by ring)
          simp only [smul_eq_mul, mul_zero, add_zero, exp_zero, mul_one] at this
          rw [mul_comm w]; linarith
      have go := fun hpos hE => limit_of_bells (fun n => hd (φ n)) hP' hdir (fun n => has (φ n)) (fun n => hps (φ n)) p1 (fun _ => one_pos)
        (fun n => hg _ _ one_pos) (E := fun w => exp (a * (w - soft p (exp w - 1)))) countable_empty lim one_pos (notMem_empty _) (notMem_empty _)
        (small 1 one_ne_zero) (small (-1) (by norm_num)) hpos hE
      rcases eq_or_lt_of_le p0 with rfl | hp3
      · obtain ⟨hpos, e, e'⟩ := shape_gamma a0
        have hm : placed (gfamily.dens a) a 0 ∈ GG := by rw [e']; exact ⟨_, _, _, div_pos (sqrt_pos.2 a0) a0, rfl⟩
        obtain ⟨r, b, hr, h⟩ := go hpos (by rw [e]; exact gg_density hm)
        rw [e] at h
        exact Or.inr (Or.inl ⟨_, gg_laws.placed _ hm r b hr, h⟩)
      · obtain ⟨hpos, hm⟩ := shape_member hp3 pl a0
        obtain ⟨r, b, hr, h⟩ := go hpos (gf_density hm)
        exact Or.inl ⟨_, gf_laws.placed _ hm r b hr, h⟩

/-! ## Read the other way -/

lemma map_back (ν : Measure ℝ) : (ν.map fun y => -y).map (fun y => -y) = ν := by
  rw [Measure.map_map measurable_neg measurable_neg]
  have : (fun y : ℝ => -y) ∘ (fun y => -y) = id := by ext y; simp
  rw [this, Measure.map_id]

lemma gg_reversed {g : ℝ → ℝ} (hg : g ∈ GG) : (fun y => g (-y)) ∈ GG := by
  obtain ⟨mu, sigma, Q, hs, rfl⟩ := hg
  refine ⟨-mu, sigma, -Q, hs, ?_⟩
  ext y
  rcases eq_or_ne Q 0 with rfl | hQ
  · simp only [ggLaw, neg_zero, ite_true]; congr 3; ring
  · rw [ggLaw, ggLaw, ite_eq_right (neg_ne_zero.2 hQ), ite_eq_right hQ, ggamma_reversed, neg_neg]

lemma edge_reversed {ν : Measure ℝ} (h : Edge (ν.map fun y => -y)) : Edge ν := by
  have back : ∀ g : ℝ → ℝ, (ν.map fun y => -y) = lawOf g → ν = lawOf fun y => g (-y) := fun g e => by rw [← map_back ν, e, lawOf_reversed]
  rcases h with ⟨g, hg, e⟩ | ⟨m, r, hr, e | e⟩ | ⟨r₁, r₂, m, h1, h2, e⟩
  · exact Or.inl ⟨_, gg_reversed hg, back g e⟩
  · refine Or.inr (Or.inl ⟨-m, r, hr, Or.inr ?_⟩)
    rw [back _ e]; congr 1; ext y; rw [paretoLaw_reversed, neg_neg]
  · refine Or.inr (Or.inl ⟨-m, r, hr, Or.inl ?_⟩)
    rw [back _ e]; congr 1; ext y; rw [paretoLaw_reversed, neg_neg]
  · refine Or.inr (Or.inr ⟨r₂, r₁, -m, h2, h1, ?_⟩)
    rw [back _ e]; congr 1; ext y; rw [twoTails_reversed]

/-- The limit laws of the GeneralizedF, of larger_families.rst: a GeneralizedGamma, a power law that stops at an age, a Pareto law that begins at one, or a law
with two exponential tails. -/
theorem gf_limit_laws (h : IsLimitLaw gf_laws μ) : Edge μ := by
  obtain ⟨⟨s, hs⟩, hmem, hdir⟩ := h
  choose ps hp hp1 ss hss rs hrs bs e using fun n => of_mem_gf (s n).2
  have hd : ∀ n, IsDensity (s n : ℝ → ℝ) := fun n => gf_density (s n).2
  have hP : Tendsto (fun n => lawD (hd n)) atTop (𝓝 μ) := hs.congr fun n => rfl
  by_cases hhalf : ∃ᶠ n in atTop, ps n ≤ 1 / 2
  · obtain ⟨φ, hφ, hφ2⟩ := extraction_of_frequently_atTop hhalf
    refine (limit_half (fun n => hd (φ n)) (hP.comp hφ.tendsto_atTop) hdir (as := fun n => ps (φ n) * ss (φ n)) (ps := fun n => ps (φ n))
      (fun n => mul_pos (hp _) (hss _)) (fun n => hp _) hφ2 fun n l hl => ?_).resolve_left fun ⟨g, hg, h⟩ => hmem g hg h
    rw [e]; exact any_scale (hp _) (hp1 _) (hss _) (hrs _) _ hl
  · have hhalf : ∀ᶠ n in atTop, 1 / 2 < ps n := by simpa [Filter.Frequently] using hhalf
    obtain ⟨φ, hφ, hφ2⟩ := extraction_of_eventually_atTop hhalf
    have hd' : ∀ n, IsDensity fun y => (s (φ n) : ℝ → ℝ) (-y) := fun n => density_reversed (hd (φ n))
    have hmap := ProbabilityMeasure.tendsto_map_of_tendsto_of_continuous _ _ (hP.comp hφ.tendsto_atTop) continuous_neg
    have hP2 : Tendsto (fun n => lawD (hd' n)) atTop (𝓝 (μ.map fun y => -y)) := by
      refine hmap.congr fun n => Subtype.ext ?_
      show (lawOf _).map (fun y => -y) = lawOf _
      rw [lawOf_reversed]
    have hdir' : ∀ y, ((μ.map fun y => -y : ProbabilityMeasure ℝ) : Measure ℝ) ≠ Measure.dirac y := by
      intro y e
      refine hdir (-y) ?_
      have e : (μ : Measure ℝ).map (fun y => -y) = Measure.dirac y := e
      rw [← map_back μ, e]
      exact Measure.map_dirac' measurable_neg y
    have hq : ∀ n, 0 < 1 - ps (φ n) := fun n => by linarith [hp1 (φ n)]
    have := (limit_half hd' hP2 hdir' (as := fun n => (1 - ps (φ n)) * ss (φ n)) (ps := fun n => 1 - ps (φ n))
      (fun n => mul_pos (hq n) (hss _)) hq (fun n => by linarith [hφ2 n]) fun n l hl => ?_).resolve_left fun ⟨g, hg, h⟩ => ?_
    · exact edge_reversed this
    · have h1 : 1 - ps (φ n) < 1 := by linarith [hp (φ n)]
      rw [e, dens_reversed (hp _) (hp1 _) (hss _) (hq n) h1]
      exact any_scale (hq n) h1 (hss _) (hrs _) _ hl
    · refine hmem _ (gf_reversed hg) ?_
      have h : (μ : Measure ℝ).map (fun y => -y) = lawOf g := h
      rw [← map_back μ, h, lawOf_reversed]

end Surpyval.LargerFamiliesFLimitLaws

#print axioms Surpyval.LargerFamiliesFLimitLaws.gf_limit_laws
