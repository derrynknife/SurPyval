import SurpyvalProofs.GrowthInflectionBeyond

/-!
# `InflectionS`: what the curves tend to, and when there is a best one

For Theorem 9 of `docs/proofs/growth.rst`, which is in `GrowthInflectionWays.lean`: the list `Way`. The proof has one chart in the place of the page's two. With `u = t - s`, `s` the first instant watched, and `E(u)` the integral of `e^(-b v)` from 0 to `u`, every curve of the model is a multiple of `e^(-b u) / (1 + h E(u)) ^ 2` (`unitR`), with `b > 0`, `h > -b` and `h (e^(b s) - 1) / b < 1`; and `h = σ - b / 2` for the page's `σ`. The first edge, `h = -b`, has the exponentially rising rates, the second `ψ = -1`, and `b = 0` the rates `1 / (1 + σ u) ^ 2`; `P` is continuous there too.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthInflectionLimits

open GrowthRates GrowthInflectionCurve GrowthInflectionModel GrowthInflectionBeyond

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {D : History ι κ σ}

/-! ## One chart -/

/-- `1 + h E(u)`. -/
noncomputable def aa (b h u : ℝ) : ℝ := 1 + h * ee (-b) u
/-- The rate, 1 at the first instant. -/
noncomputable def unitR (b h u : ℝ) : ℝ := exp (-(b * u)) / aa b h u ^ 2

lemma ee_cont : Continuous fun p : ℝ × ℝ => ee p.1 p.2 := by
  have : Continuous (Function.uncurry fun (p : ℝ × ℝ) (y : ℝ) => exp (p.1 * y)) := by unfold Function.uncurry; fun_prop
  exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous this continuous_snd

lemma ee_flat (w : ℝ) : ee 0 w = w := by simp [ee]

lemma ee_neg (b w : ℝ) : ee (-b) w = exp (-(b * w)) * ee b w := by
  rcases eq_or_ne b 0 with rfl | h
  · simp
  · have a := ee_mul (-b) w
    have c := ee_mul b w
    refine mul_left_cancel₀ h ?_
    rw [mul_left_comm, c, mul_sub, ← exp_add, neg_add_cancel, exp_zero, mul_one]
    rw [neg_mul] at a; rw [neg_mul] at a; linarith

lemma le_ee {b w : ℝ} (hb : 0 ≤ b) (hw : 0 ≤ w) : w ≤ ee b w := by
  have c : Continuous fun y => exp (b * y) := by fun_prop
  have := intervalIntegral.integral_mono_on hw (continuous_const.intervalIntegrable (μ := volume) (E := ℝ) (u := fun _ => 1) _ _) (c.intervalIntegrable _ _) fun y hy => one_le_exp (mul_nonneg hb hy.1)
  simpa [ee] using this

/-- `h` of a curve of the model. -/
noncomputable def hOf (s b ψ : ℝ) : ℝ := -(ψ * b * exp (-(b * s))) / (1 + ψ * exp (-(b * s)))

/-- `ψ` of a place of the chart. -/
noncomputable def psiOf (s b h : ℝ) : ℝ := -(h * exp (b * s)) / (h + b)

section
variable {s b ψ : ℝ} (hs : 0 ≤ s) (hb : 0 < b) (hψ : -1 < ψ)
include hs hb hψ

lemma infl_unit {t : ℝ} (ht : s ≤ t) : 0 < aa b (hOf s b ψ) (t - s) ∧ infl b ψ t = b * (1 + ψ) * exp (-(b * s)) / (1 + ψ * exp (-(b * s))) ^ 2 * unitR b (hOf s b ψ) (t - s) := by
  have ds := denom_pos hb hψ hs
  have dt := denom_pos hb hψ (hs.trans ht)
  have e : aa b (hOf s b ψ) (t - s) = (1 + ψ * exp (-(b * t))) / (1 + ψ * exp (-(b * s))) := by
    have m := ee_mul (-b) (t - s)
    have x : exp (-(b * s)) * exp (-b * (t - s)) = exp (-(b * t)) := by rw [← exp_add]; ring_nf
    unfold aa hOf
    rw [eq_div_iff ds.ne', add_mul, one_mul, div_mul_eq_mul_div, div_mul_cancel₀ _ ds.ne']
    linear_combination ψ * exp (-(b * s)) * m + ψ * x
  refine ⟨by rw [e]; exact div_pos dt ds, ?_⟩
  have x : exp (-(b * t)) = exp (-(b * s)) * exp (-(b * (t - s))) := by rw [← exp_add]; ring_nf
  unfold unitR; rw [e]; unfold infl; nth_rw 1 [x]
  field_simp

lemma hOf_range : -b < hOf s b ψ ∧ hOf s b ψ * ee b s < 1 := by
  have ds := denom_pos hb hψ hs
  have x := exp_pos (-(b * s))
  constructor
  · unfold hOf; rw [lt_div_iff₀ ds]; nlinarith
  · unfold hOf; rw [div_mul_eq_mul_div, div_lt_one ds]
    have m := ee_mul b s
    have y : exp (-(b * s)) * exp (b * s) = 1 := by rw [← exp_add]; simp
    have : -(ψ * b * exp (-(b * s))) * ee b s = -ψ + ψ * exp (-(b * s)) := by linear_combination -(ψ * exp (-(b * s))) * m - ψ * y
    rw [this]; linarith

lemma psi_h : psiOf s b (hOf s b ψ) = ψ := by
  have ds := (denom_pos hb hψ hs).ne'
  have y : exp (-(b * s)) * exp (b * s) = 1 := by rw [← exp_add]; simp
  have e : hOf s b ψ + b = b / (1 + ψ * exp (-(b * s))) := by unfold hOf; field_simp; ring
  unfold psiOf; rw [e]; unfold hOf
  field_simp
  linear_combination ψ * y
end

lemma psiOf_gt {s b h : ℝ} (hb : 0 < b) (h1 : -b < h) (h2 : h * ee b s < 1) : -1 < psiOf s b h := by
  have p : 0 < h + b := by linarith
  unfold psiOf; rw [lt_div_iff₀ p]
  have m := ee_mul b s
  have := mul_lt_mul_of_pos_left h2 hb
  have e : b * (h * ee b s) = h * exp (b * s) - h := by linear_combination h * m
  linarith

/-! ## The integral, and `P` near a place of the chart -/

attribute [local irreducible] ee

lemma ee_tend {α : Type*} {F : Filter α} {b v : α → ℝ} {b0 v0 : ℝ} (tb : Tendsto b F (𝓝 b0)) (tv : Tendsto v F (𝓝 v0)) : Tendsto (fun x => ee (b x) (v x)) F (𝓝 (ee b0 v0)) :=
  Tendsto.comp (g := fun p : ℝ × ℝ => ee p.1 p.2) (f := fun x => (b x, v x)) (ee_cont.tendsto (b0, v0)) (tb.prodMk_nhds tv)

lemma aa_tend {α : Type*} {F : Filter α} {b h v : α → ℝ} {b0 h0 v0 : ℝ} (tb : Tendsto b F (𝓝 b0)) (th : Tendsto h F (𝓝 h0)) (tv : Tendsto v F (𝓝 v0)) : Tendsto (fun x => aa (b x) (h x) (v x)) F (𝓝 (aa b0 h0 v0)) := by
  unfold aa; exact (th.mul (ee_tend tb.neg tv)).const_add 1

attribute [local irreducible] aa

lemma unit_tend {α : Type*} {F : Filter α} {b h v : α → ℝ} {b0 h0 v0 : ℝ} (tb : Tendsto b F (𝓝 b0)) (th : Tendsto h F (𝓝 h0)) (tv : Tendsto v F (𝓝 v0)) (ne : aa b0 h0 v0 ≠ 0) : Tendsto (fun x => unitR (b x) (h x) (v x)) F (𝓝 (unitR b0 h0 v0)) := by
  have a : Tendsto (fun x => aa (b x) (h x) (v x)) F (𝓝 (aa b0 h0 v0)) := aa_tend tb th tv
  have ne2 : aa b0 h0 v0 ^ 2 ≠ 0 := pow_ne_zero 2 ne
  have e : Tendsto (fun x => exp (-(b x * v x))) F (𝓝 (exp (-(b0 * v0)))) := (tb.mul tv).neg.rexp
  exact e.div (a.pow 2) ne2

lemma unit_cont {s b h l r : ℝ} (hlr : l ≤ r) (ha : ∀ t ∈ Icc l r, 0 < aa b h (t - s)) : ContinuousOn (fun t => unitR b h (t - s)) (uIcc l r) := by
  rw [uIcc_of_le hlr]
  intro t ht
  have ne : aa b h (t - s) ≠ 0 := (ha t ht).ne'
  exact (unit_tend tendsto_const_nhds tendsto_const_nhds ((continuous_id.sub continuous_const).tendsto t) ne).mono_left nhdsWithin_le_nhds

lemma unit_int {s b h l r : ℝ} (hlr : l ≤ r) (ha : ∀ t ∈ Icc l r, 0 < aa b h (t - s)) :
    ∫ t in l..r, unitR b h (t - s) = (ee (-b) (r - s) - ee (-b) (l - s)) / (aa b h (l - s) * aa b h (r - s)) := by
  have c := unit_cont hlr ha
  have al : aa b h (l - s) ≠ 0 := (ha l ⟨le_rfl, hlr⟩).ne'
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => (ee (-b) (t - s) - ee (-b) (l - s)) / aa b h (t - s) / aa b h (l - s)) (fun t ht => ?_) c.intervalIntegrable]
  · rw [sub_self, zero_div, zero_div, sub_zero, div_div, mul_comm]
  · rw [uIcc_of_le hlr] at ht
    have at' : aa b h (t - s) ≠ 0 := (ha t ht).ne'
    have d : HasDerivAt (fun t => ee (-b) (t - s)) (exp (-b * (t - s))) t := by simpa using (ee_slope (-b) (t - s)).comp_sub_const t s
    have d2 : HasDerivAt (fun t => aa b h (t - s)) (h * exp (-b * (t - s))) t := by unfold aa; exact (d.const_mul h).const_add 1
    refine (((d.sub_const _).div d2 at').div_const _).congr_deriv ?_
    have e : exp (-b * (t - s)) * aa b h (t - s) - (ee (-b) (t - s) - ee (-b) (l - s)) * (h * exp (-b * (t - s))) = exp (-b * (t - s)) * aa b h (l - s) := by unfold aa; ring
    rw [e]; unfold unitR; rw [← neg_mul]; field_simp

/-- Where the logs exist at the limit, `P` tends to that of the limit. -/
lemma profile_tends {α : Type*} {f : α → ℝ → ℝ} {g : ℝ → ℝ} {F : Filter α} (hg : D.Finite g) (hx : ∀ i, Tendsto (fun s => f s (D.x i)) F (𝓝 (g (D.x i))))
    (hk : ∀ k, Tendsto (fun s => ∫ t in (D.l k)..(D.r k), f s t) F (𝓝 (∫ t in (D.l k)..(D.r k), g t))) (hj : ∀ j, Tendsto (fun s => ∫ t in (D.a j)..(D.e j), f s t) F (𝓝 (∫ t in (D.a j)..(D.e j), g t))) :
    Tendsto (fun s => profile D (f s)) F (𝓝 (profile D g)) := by
  unfold profile
  exact ((tendsto_finsetSum _ fun i _ => ((hx i).log (hg.at_x i).ne').const_mul _).add (tendsto_finsetSum _ fun k _ => ((hk k).log (hg.over_k k).ne').const_mul _)).sub
    (((tendsto_finsetSum _ fun j _ => hj j).log hg.over_all.ne').const_mul _)

/-- `1 + h E(u)` is above 0 at all times watched. -/
def Up (s : ℝ) (p : ℝ × ℝ) : Prop := ∀ t, s ≤ t → 0 < aa p.1 p.2 (t - s)

lemma unit_finite (h : D.Legal) {s : ℝ} (hs : From D s) {p : ℝ × ℝ} (hp : Up s p) : D.Finite fun t => unitR p.1 p.2 (t - s) := by
  have := some_stretch h
  have q : ∀ t, s ≤ t → 0 < unitR p.1 p.2 (t - s) := fun t ht => by
    have a : 0 < aa p.1 p.2 (t - s) := hp t ht
    unfold unitR; positivity
  have w : ∀ l r, s ≤ l → l < r → 0 < ∫ t in l..r, unitR p.1 p.2 (t - s) := fun l r hl hr => by
    exact intervalIntegral.intervalIntegral_pos_of_pos_on (unit_cont hr.le fun t ht => hp t (hl.trans ht.1)).intervalIntegrable (fun t ht => q t (hl.trans ht.1.le)) hr
  exact ⟨fun i => q _ (from_x h hs i), fun k => w _ _ (from_l h hs k) (h.l_lt k), Finset.sum_pos (fun j _ => w _ _ (hs.2 j) (h.a_lt j)) Finset.univ_nonempty⟩

/-- `P` along a sequence that tends to a place of the closed chart. -/
lemma unit_tends (h : D.Legal) {s : ℝ} (hs : From D s) {u : ℕ → ℝ × ℝ} {p : ℝ × ℝ} (hu : ∀ n, Up s (u n)) (hp : Up s p) (t : Tendsto u atTop (𝓝 p)) :
    Tendsto (fun n => profile D fun t => unitR (u n).1 (u n).2 (t - s)) atTop (𝓝 (profile D fun t => unitR p.1 p.2 (t - s))) := by
  have at' : ∀ v, Tendsto (fun n => aa (u n).1 (u n).2 v) atTop (𝓝 (aa p.1 p.2 v)) := fun v => aa_tend t.fst_nhds t.snd_nhds tendsto_const_nhds
  have et : ∀ v, Tendsto (fun n => ee (-(u n).1) v) atTop (𝓝 (ee (-p.1) v)) := fun v => ee_tend t.fst_nhds.neg tendsto_const_nhds
  have cell : ∀ l r, s ≤ l → l < r → Tendsto (fun n => ∫ t in l..r, unitR (u n).1 (u n).2 (t - s)) atTop (𝓝 (∫ t in l..r, unitR p.1 p.2 (t - s))) := fun l r hl hr => by
    rw [unit_int hr.le fun t ht => hp t (hl.trans ht.1)]
    have ne : aa p.1 p.2 (l - s) * aa p.1 p.2 (r - s) ≠ 0 := (mul_pos (hp l hl) (hp r (hl.trans hr.le))).ne'
    refine (((et (r - s)).sub (et (l - s))).div ((at' (l - s)).mul (at' (r - s))) ne).congr fun n => ?_
    exact (unit_int hr.le fun t ht => hu n t (hl.trans ht.1)).symm
  refine profile_tends (unit_finite h hs hp) (fun i => ?_) (fun k => cell _ _ (from_l h hs k) (h.l_lt k)) fun j => cell _ _ (hs.2 j) (h.a_lt j)
  have ne : aa p.1 p.2 (D.x i - s) ≠ 0 := (hp _ (from_x h hs i)).ne'
  exact unit_tend t.fst_nhds t.snd_nhds tendsto_const_nhds ne

/-- `P` of a curve of the model, and of its place in the chart. -/
lemma infl_profile (h : D.Legal) {s b ψ : ℝ} (hs : From D s) (hb : 0 < b) (hψ : -1 < ψ) : Up s (b, hOf s b ψ) ∧ profile D (infl b ψ) = profile D fun t => unitR b (hOf s b ψ) (t - s) := by
  have up : Up s (b, hOf s b ψ) := fun t ht => (infl_unit hs.1 hb hψ ht).1
  have ds := denom_pos hb hψ hs.1
  have p2 : 0 < 1 + ψ := by linarith
  have c : 0 < b * (1 + ψ) * exp (-(b * s)) / (1 + ψ * exp (-(b * s))) ^ 2 := by positivity
  have fin := unit_finite h hs up
  exact ⟨up, (profile_of h hs c (fun t ht => (infl_unit hs.1 hb hψ ht).2) fin).2⟩

/-! ## The ways out of the model -/

/-- Times factors, the rates of the curves tend to `g` at each time from `s` on. -/
def Toward (s : ℝ) (u : ℕ → ℝ × ℝ) (g : ℝ → ℝ) : Prop := ∃ c : ℕ → ℝ, (∀ n, 0 < c n) ∧ ∀ t, s ≤ t → Tendsto (fun n => c n * infl (u n).1 (u n).2 t) atTop (𝓝 (g t))

/-- The page's `σ` of a curve watched from the time 0. -/
noncomputable def sig (p : ℝ × ℝ) : ℝ := p.1 / 2 * (1 - p.2) / (1 + p.2)

/-- The list of Theorem 9. -/
inductive Way (s : ℝ) (u : ℕ → ℝ × ℝ) : Prop
  | flat (τ : ℝ) (_ : 0 ≤ τ) (_ : τ * s < 1) (_ : Tendsto (fun n => (u n).1) atTop (𝓝 0)) (_ : Toward s u fun t => 1 / (1 + τ * (t - s)) ^ 2)
  | edge (b : ℝ) (_ : 0 < s) (_ : 0 < b) (_ : Tendsto u atTop (𝓝 (b, -1))) (_ : Toward s u fun t => 1 / sinh (b * t / 2) ^ 2)
  | corner (_ : 0 < s) (_ : Tendsto u atTop (𝓝 (0, -1))) (_ : Toward s u fun t => 1 / t ^ 2)
  | start (b : ℝ) (_ : s = 0) (_ : 0 ≤ b) (_ : Tendsto (fun n => (u n).1) atTop (𝓝 b)) (_ : Tendsto (fun n => sig (u n)) atTop atTop) (_ : ∀ t T, 0 < t → t < T → Tendsto (fun n => (∫ v in t..T, infl (u n).1 (u n).2 v) / ∫ v in (0:ℝ)..T, infl (u n).1 (u n).2 v) atTop (𝓝 0))
  | rising (b : ℝ) (_ : 0 < b) (_ : Tendsto (fun n => (u n).1) atTop (𝓝 b)) (_ : Tendsto (fun n => (u n).2) atTop atTop) (_ : Toward s u fun t => exp (b * t))
  | steep (_ : Tendsto (fun n => (u n).1) atTop atTop)

lemma toward_of {s : ℝ} (hs : 0 ≤ s) {u : ℕ → ℝ × ℝ} (hu : ∀ n, u n ∈ Shapes) {b h C : ℝ} (hC : 0 < C) {g : ℝ → ℝ} (tb : Tendsto (fun n => (u n).1) atTop (𝓝 b)) (th : Tendsto (fun n => hOf s (u n).1 (u n).2) atTop (𝓝 h))
    (pos : ∀ t, s ≤ t → aa b h (t - s) ≠ 0) (e : ∀ t, s ≤ t → C * unitR b h (t - s) = g t) : Toward s u g := by
  refine ⟨fun n => C / ((u n).1 * (1 + (u n).2) * exp (-((u n).1 * s)) / (1 + (u n).2 * exp (-((u n).1 * s))) ^ 2), fun n => ?_, fun t ht => ?_⟩
  · have p1 := (hu n).1
    have p2 : 0 < 1 + (u n).2 := by linarith [(hu n).2]
    have p3 := denom_pos (hu n).1 (hu n).2 hs
    positivity
  · rw [← e t ht]
    have l := (unit_tend tb th (tendsto_const_nhds (x := t - s)) (pos t ht)).const_mul C
    refine l.congr fun n => ?_
    have p1 := (hu n).1
    have p2 : 0 < 1 + (u n).2 := by linarith [(hu n).2]
    have p3 := denom_pos (hu n).1 (hu n).2 hs
    rw [(infl_unit hs (hu n).1 (hu n).2 ht).2, ← mul_assoc, div_mul_cancel₀ _ (by positivity)]

end Surpyval.GrowthInflectionLimits
