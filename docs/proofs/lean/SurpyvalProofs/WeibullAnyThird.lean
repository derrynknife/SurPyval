import SurpyvalProofs.WeibullAnyNewton
import SurpyvalProofs.WeibullAnyStretch

/-!
# The slopes of the log-likelihood along a line, up to the third

For Theorem 2 of `docs/proofs/weibull_direct_any.rst`. The place is `x = (b, φ)`, the hazard `e^(φ + b t)` on the log age, and `value rows x` the log-likelihood (`value_is_logLik`). `along1`, `along2` and `along3` are its first three slopes
along the direction `v`, one row at a time.
-/

open Real Set Filter Topology

namespace Surpyval.WeibullAnyThird

open WeibullAnyNear WeibullAnyNewton WeibullAnyNumbers WeibullAnyStretch

/-- The log-likelihood at `(b, φ)`. -/
noncomputable def value (rows : List Row) (x : ℝ × ℝ) : ℝ := sumRows rows fun row => row.valueAt x.1 (exp x.2)

/-- Where a Weibull is. -/
def Shapes : Set (ℝ × ℝ) := {x | 0 < x.1}

/-- `z_S`: the hazard that adds up over a stretch. -/
noncomputable def zOf (p q : ℝ) (x : ℝ × ℝ) : ℝ := exp x.2 * hazSize p q x.1

/-- The slopes of `ζ_S = log z_S` along `v`. -/
noncomputable def ze1 (p q : ℝ) (x v : ℝ × ℝ) : ℝ := v.2 + v.1 * ageMean p q x.1
noncomputable def ze2 (p q : ℝ) (x v : ℝ × ℝ) : ℝ := v.1 ^ 2 * ageVar p q x.1
noncomputable def ze3 (p q : ℝ) (x v : ℝ × ℝ) : ℝ := v.1 ^ 3 * ageThird p q x.1

/-- Those of `G(z_S)`. -/
noncomputable def ge1 (p q : ℝ) (x v : ℝ × ℝ) : ℝ := etaOf (zOf p q x) * ze1 p q x v
noncomputable def ge2 (p q : ℝ) (x v : ℝ × ℝ) : ℝ := -second (zOf p q x) * ze1 p q x v ^ 2 + etaOf (zOf p q x) * ze2 p q x v
noncomputable def ge3 (p q : ℝ) (x v : ℝ × ℝ) : ℝ := thirdOf (zOf p q x) * ze1 p q x v ^ 3 + 3 * (-second (zOf p q x)) * ze1 p q x v * ze2 p q x v + etaOf (zOf p q x) * ze3 p q x v

/-- Those of a row. -/
noncomputable def along1 (row : Row) (x v : ℝ × ℝ) : ℝ :=
  row.n * (row.exact * (v.2 + v.1 * log row.aliveAt) - zOf row.l row.aliveAt x * ze1 row.l row.aliveAt x v + onEnd (fun q => ge1 row.aliveAt q x v) row.goneBy - onEnd (fun r => ge1 row.l r x v) row.r)
noncomputable def along2 (row : Row) (x v : ℝ × ℝ) : ℝ :=
  row.n * (-(zOf row.l row.aliveAt x * (ze1 row.l row.aliveAt x v ^ 2 + ze2 row.l row.aliveAt x v)) + onEnd (fun q => ge2 row.aliveAt q x v) row.goneBy - onEnd (fun r => ge2 row.l r x v) row.r)
noncomputable def along3 (row : Row) (x v : ℝ × ℝ) : ℝ :=
  row.n * (-(zOf row.l row.aliveAt x * (ze1 row.l row.aliveAt x v ^ 3 + 3 * ze1 row.l row.aliveAt x v * ze2 row.l row.aliveAt x v + ze3 row.l row.aliveAt x v)) + onEnd (fun q => ge3 row.aliveAt q x v) row.goneBy -
    onEnd (fun r => ge3 row.l r x v) row.r)

section
variable {p q : ℝ} {x v : ℝ × ℝ}

lemma line1 (x v : ℝ × ℝ) : HasDerivAt (fun t : ℝ => (x + t • v).1) v.1 0 := by
  have : HasDerivAt (fun t : ℝ => x.1 + t * v.1) v.1 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const v.1).const_add x.1
  exact this
lemma line2 (x v : ℝ × ℝ) : HasDerivAt (fun t : ℝ => (x + t • v).2) v.2 0 := by
  have : HasDerivAt (fun t : ℝ => x.2 + t * v.2) v.2 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const v.2).const_add x.2
  exact this
lemma at0 (x v : ℝ × ℝ) : x + (0 : ℝ) • v = x := by rw [zero_smul, add_zero]

/-- A function of the shape alone along the line. -/
lemma of_shape {f : ℝ → ℝ} {c : ℝ} (h : HasDerivAt f c x.1) : HasDerivAt (fun t : ℝ => f (x + t • v).1) (v.1 * c) 0 :=
  (HasDerivAt.comp_of_eq (0 : ℝ) h (line1 x v) (by rw [at0])).congr_deriv (mul_comm _ _)

lemma z_pos (hp : 0 ≤ p) (hpq : p < q) (hx : 0 < x.1) : 0 < zOf p q x := mul_pos (exp_pos _) (hazSize_pos hp hpq hx)

lemma z_line (hp : 0 ≤ p) (hpq : p ≤ q) (hx : 0 < x.1) : HasDerivAt (fun t : ℝ => zOf p q (x + t • v)) (zOf p q x * ze1 p q x v) 0 := by
  rcases hpq.eq_or_lt with rfl | hpq
  · have e : ∀ x, zOf p p x = 0 := fun x => by simp [zOf, hazSize]
    simpa [e] using hasDerivAt_const (0 : ℝ) (0 : ℝ)
  · have a := ((line2 x v).exp).mul (of_shape (v := v) (hasDeriv_hazSize hp hpq hx))
    refine (a.congr_of_eventuallyEq (Eventually.of_forall fun t => rfl)).congr_deriv ?_
    rw [at0]; unfold zOf ze1; ring

lemma ze_line (hp : 0 ≤ p) (hpq : p < q) (hx : 0 < x.1) : HasDerivAt (fun t : ℝ => ze1 p q (x + t • v) v) (ze2 p q x v) 0 ∧ HasDerivAt (fun t : ℝ => ze2 p q (x + t • v) v) (ze3 p q x v) 0 := by
  constructor
  · refine (((of_shape (v := v) (hasDeriv_ageMean hp hpq hx)).const_mul v.1).const_add v.2).congr_deriv ?_
    unfold ze2; ring
  · refine ((of_shape (v := v) (hasDeriv_ageVar hp hpq hx)).const_mul (v.1 ^ 2)).congr_deriv ?_
    unfold ze3; ring

/-- Slopes of a function of `ζ`. -/
lemma of_zeta (hp : 0 ≤ p) (hpq : p < q) (hx : 0 < x.1) {f : ℝ → ℝ} {f' : ℝ} (h : HasDerivAt (fun ζ => f (exp ζ)) f' (log (zOf p q x))) : HasDerivAt (fun t : ℝ => f (zOf p q (x + t • v))) (f' * ze1 p q x v) 0 := by
  have z0 := z_pos hp hpq hx
  have l : HasDerivAt (fun t : ℝ => log (zOf p q (x + t • v))) (ze1 p q x v) 0 := by
    refine ((z_line (v := v) hp hpq.le hx).log (by rw [at0]; exact z0.ne')).congr_deriv ?_
    rw [at0]; exact mul_div_cancel_left₀ _ z0.ne'
  have c := HasDerivAt.comp_of_eq (0 : ℝ) h l (by rw [at0])
  refine c.congr_of_eventuallyEq ?_
  have near : ∀ᶠ t in 𝓝 (0 : ℝ), 0 < zOf p q (x + t • v) := (z_line (v := v) hp hpq.le hx).continuousAt.eventually (lt_mem_nhds (by simp only [at0]; exact z0))
  exact near.mono fun t ht => by simp only [Function.comp]; rw [exp_log ht]

lemma ge_line (hp : 0 ≤ p) (hpq : p < q) (hx : 0 < x.1) : HasDerivAt (fun t : ℝ => log (1 - exp (-zOf p q (x + t • v)))) (ge1 p q x v) 0 ∧
    HasDerivAt (fun t : ℝ => ge1 p q (x + t • v) v) (ge2 p q x v) 0 ∧ HasDerivAt (fun t : ℝ => ge2 p q (x + t • v) v) (ge3 p q x v) 0 := by
  have z0 := z_pos hp hpq hx
  obtain ⟨g1, g2, g3⟩ := g_slopes (log (zOf p q x))
  rw [exp_log z0] at g1 g2 g3
  have a1 := of_zeta (v := v) (f := fun z => log (1 - exp (-z))) hp hpq hx g1
  have a2 := of_zeta (v := v) (f := etaOf) hp hpq hx g2
  have a3 := of_zeta (v := v) (f := fun z => -second z) hp hpq hx g3
  obtain ⟨b1, b2⟩ := ze_line (v := v) hp hpq hx
  refine ⟨a1, ?_, ?_⟩
  · refine (a2.mul b1).congr_deriv ?_
    rw [at0]; unfold ge2; ring
  · refine ((a3.mul (b1.pow 2)).add (a2.mul b2)).congr_deriv ?_
    simp only [Pi.pow_apply, at0]; unfold ge3; push_cast; ring

lemma onEnd_line {F G : ℝ → ℝ × ℝ → ℝ} {e : WithTop ℝ} (h : ∀ q' : ℝ, e = q' → HasDerivAt (fun t : ℝ => F q' (x + t • v)) (G q' x) 0) :
    HasDerivAt (fun t : ℝ => onEnd (fun q => F q (x + t • v)) e) (onEnd (fun q => G q x) e) 0 := by
  induction e with
  | top => exact hasDerivAt_const 0 0
  | coe q => exact h q rfl

/-- **The slopes of a row along a line.** -/
lemma row_line {row : Row} (h : row.Legal) (hx : 0 < x.1) : HasDerivAt (fun t : ℝ => row.valueAt (x + t • v).1 (exp (x + t • v).2)) (along1 row x v) 0 ∧
    HasDerivAt (fun t : ℝ => along1 row (x + t • v) v) (along2 row x v) 0 ∧ HasDerivAt (fun t : ℝ => along2 row (x + t • v) v) (along3 row x v) 0 := by
  obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts h
  have ha : 0 ≤ row.aliveAt := hl.trans hls
  have g := fun q (e : row.goneBy = ((q : ℝ) : WithTop ℝ)) => ge_line (v := v) ha (show row.aliveAt < q from by have := hstop; rw [e] at this; exact WithTop.coe_lt_coe.mp this) hx
  have r := fun q (e : row.r = ((q : ℝ) : WithTop ℝ)) => ge_line (v := v) hl (show row.l < q from by have := hlr; rw [e] at this; exact WithTop.coe_lt_coe.mp this) hx
  have z := z_line (v := v) hl hls hx
  have zz : HasDerivAt (fun t : ℝ => zOf row.l row.aliveAt (x + t • v) * ze1 row.l row.aliveAt (x + t • v) v) (zOf row.l row.aliveAt x * (ze1 row.l row.aliveAt x v ^ 2 + ze2 row.l row.aliveAt x v)) 0 ∧
      HasDerivAt (fun t : ℝ => zOf row.l row.aliveAt (x + t • v) * (ze1 row.l row.aliveAt (x + t • v) v ^ 2 + ze2 row.l row.aliveAt (x + t • v) v))
        (zOf row.l row.aliveAt x * (ze1 row.l row.aliveAt x v ^ 3 + 3 * ze1 row.l row.aliveAt x v * ze2 row.l row.aliveAt x v + ze3 row.l row.aliveAt x v)) 0 := by
    rcases hls.eq_or_lt with e | hlt
    · have e' : ∀ x, zOf row.l row.aliveAt x = 0 := fun x => by rw [← e]; simp [zOf, hazSize]
      constructor <;> simpa [e'] using hasDerivAt_const (0 : ℝ) (0 : ℝ)
    · obtain ⟨b1, b2⟩ := ze_line (v := v) hl hlt hx
      constructor
      · refine (z.mul b1).congr_deriv ?_
        rw [at0]; ring
      · refine (z.mul ((b1.pow 2).add b2)).congr_deriv ?_
        simp only [Pi.add_apply, Pi.pow_apply, at0]; push_cast; ring
  have ex : HasDerivAt (fun t : ℝ => row.exact * (log (exp (x + t • v).2) + (x + t • v).1 * log row.aliveAt - log row.aliveAt)) (row.exact * (v.2 + v.1 * log row.aliveAt)) 0 := by
    simp only [log_exp]
    exact (((line2 x v).add ((line1 x v).mul_const _)).sub_const _).const_mul _
  refine ⟨?_, ?_, ?_⟩
  · exact ((((ex.sub z).add (onEnd_line (F := fun q x => log (1 - exp (-zOf row.aliveAt q x))) (G := fun q x => ge1 row.aliveAt q x v) fun q e => (g q e).1)).sub
      (onEnd_line (F := fun q x => log (1 - exp (-zOf row.l q x))) (G := fun q x => ge1 row.l q x v) fun q e => (r q e).1)).const_mul row.n)
  · refine ((((zz.1.const_sub (row.exact * (v.2 + v.1 * log row.aliveAt))).add (onEnd_line (F := fun q x => ge1 row.aliveAt q x v) (G := fun q x => ge2 row.aliveAt q x v) fun q e => (g q e).2.1)).sub
      (onEnd_line (F := fun q x => ge1 row.l q x v) (G := fun q x => ge2 row.l q x v) fun q e => (r q e).2.1)).const_mul row.n)
  · exact ((((zz.2.neg).add (onEnd_line (F := fun q x => ge2 row.aliveAt q x v) (G := fun q x => ge3 row.aliveAt q x v) fun q e => (g q e).2.2)).sub
      (onEnd_line (F := fun q x => ge2 row.l q x v) (G := fun q x => ge3 row.l q x v) fun q e => (r q e).2.2)).const_mul row.n)
end

/-! ## Smooth -/

section
variable {rows : List Row}

lemma shapes_open : IsOpen Shapes := isOpen_lt continuous_const continuous_fst

lemma power_smooth {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) : ContDiffAt ℝ 3 (fun b : ℝ => q ^ b) b := by
  rcases hq.eq_or_lt with rfl | hq
  · refine (contDiffAt_const (c := (0 : ℝ))).congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds hb] with x hx using zero_rpow hx.ne'
  · have : (fun b : ℝ => q ^ b) = fun b => exp (log q * b) := by funext b; rw [rpow_def_of_pos hq]
    rw [this]; exact (contDiff_const.mul contDiff_id).exp.contDiffAt

lemma z_smooth {p q : ℝ} (hp : 0 ≤ p) (hpq : p ≤ q) {x : ℝ × ℝ} (hx : 0 < x.1) : ContDiffAt ℝ 3 (zOf p q) x := by
  have h : ContDiffAt ℝ 3 (hazSize p q) x.1 := ((power_smooth (hp.trans hpq) hx).sub (power_smooth hp hx)).div contDiffAt_id hx.ne'
  exact (contDiff_snd.exp.contDiffAt).mul (h.comp x contDiffAt_fst)

lemma onEnd_smooth {F : ℝ → ℝ × ℝ → ℝ} {e : WithTop ℝ} {x : ℝ × ℝ} (h : ∀ q' : ℝ, e = q' → ContDiffAt ℝ 3 (F q') x) : ContDiffAt ℝ 3 (fun x => onEnd (fun q => F q x) e) x := by
  induction e with
  | top => exact contDiffAt_const
  | coe q => exact h q rfl

lemma row_smooth {row : Row} (h : row.Legal) {x : ℝ × ℝ} (hx : 0 < x.1) : ContDiffAt ℝ 3 (fun x : ℝ × ℝ => row.valueAt x.1 (exp x.2)) x := by
  obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts h
  have ha : 0 ≤ row.aliveAt := hl.trans hls
  have g : ∀ {p q : ℝ}, 0 ≤ p → p < q → ContDiffAt ℝ 3 (fun x => log (1 - exp (-zOf p q x))) x := fun {p q} hp hpq => by
    have z0 := z_pos hp hpq hx
    exact (contDiffAt_const.sub (z_smooth hp hpq.le hx).neg.exp).log (sub_pos.mpr (exp_lt_one_iff.mpr (neg_lt_zero.mpr z0))).ne'
  have e : (fun x : ℝ × ℝ => row.valueAt x.1 (exp x.2)) = fun x => row.n * (row.exact * (x.2 + x.1 * log row.aliveAt - log row.aliveAt) - zOf row.l row.aliveAt x +
      onEnd (fun q => log (1 - exp (-zOf row.aliveAt q x))) row.goneBy - onEnd (fun r => log (1 - exp (-zOf row.l r x))) row.r) := by
    funext x; simp only [Row.valueAt, log_exp, zOf]
  rw [e]
  refine contDiffAt_const.mul ((((contDiffAt_const.mul ((contDiffAt_snd.add (contDiffAt_fst.mul contDiffAt_const)).sub contDiffAt_const)).sub (z_smooth hl hls hx)).add ?_).sub ?_)
  · exact onEnd_smooth (F := fun q x => log (1 - exp (-zOf row.aliveAt q x))) fun q e => g ha (by have := hstop; rw [e] at this; exact WithTop.coe_lt_coe.mp this)
  · exact onEnd_smooth (F := fun r x => log (1 - exp (-zOf row.l r x))) fun q e => g hl (by have := hlr; rw [e] at this; exact WithTop.coe_lt_coe.mp this)

lemma value_smooth (h : ∀ row ∈ rows, row.Legal) : ContDiffOn ℝ 3 (value rows) Shapes := by
  refine fun x hx => ContDiffAt.contDiffWithinAt ?_
  induction rows with
  | nil =>
    have e : value [] = fun _ => 0 := by funext x; simp [value, sumRows]
    rw [e]; exact contDiffAt_const
  | cons row rows ih =>
    have e : value (row :: rows) = fun x => row.valueAt x.1 (exp x.2) + value rows x := by funext x; simp [value, sumRows]
    rw [e]; exact (row_smooth (h row List.mem_cons_self) hx).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))

lemma sum_line {F G : Row → ℝ × ℝ → ℝ} {x v : ℝ × ℝ} (h : ∀ row ∈ rows, HasDerivAt (fun t : ℝ => F row (x + t • v)) (G row x) 0) :
    HasDerivAt (fun t : ℝ => sumRows rows fun row => F row (x + t • v)) (sumRows rows fun row => G row x) 0 := by
  induction rows with
  | nil => simpa [sumRows] using hasDerivAt_const (0 : ℝ) (0 : ℝ)
  | cons row rows ih =>
    have := (h row List.mem_cons_self).fun_add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))
    have e : ∀ F : Row → ℝ, sumRows (row :: rows) F = F row + sumRows rows F := fun F => by simp [sumRows]
    simp only [e]; exact this

/-- **The three slopes of the log-likelihood along a direction**, row by row. -/
lemma value_slopes (h : ∀ row ∈ rows, row.Legal) {x : ℝ × ℝ} (hx : x ∈ Shapes) (v : ℝ × ℝ) : slope (value rows) x v = (sumRows rows fun row => along1 row x v) ∧
    bend (value rows) x v v = (sumRows rows fun row => along2 row x v) ∧ third (value rows) x v v v = sumRows rows fun row => along3 row x v := by
  have hc := value_smooth h
  have line : ∀ {x : ℝ × ℝ}, x ∈ Shapes → x + (0 : ℝ) • v ∈ Shapes := fun {x} hx => by rwa [at0]
  have near : ∀ {x : ℝ × ℝ}, x ∈ Shapes → ∀ᶠ t in 𝓝 (0 : ℝ), x + t • v ∈ Shapes := fun {x} hx =>
    (continuous_const.add (continuous_id.smul continuous_const)).continuousAt.eventually_mem (shapes_open.mem_nhds (line hx))
  have s1 : ∀ {x : ℝ × ℝ}, x ∈ Shapes → slope (value rows) x v = sumRows rows fun row => along1 row x v := fun {x} hx => by
    have a := (along shapes_open hc (line hx)).1
    rw [at0] at a
    exact a.unique (sum_line (F := fun row x => row.valueAt x.1 (exp x.2)) (G := fun row x => along1 row x v) fun row hr => (row_line (h row hr) hx).1)
  have s2 : ∀ {x : ℝ × ℝ}, x ∈ Shapes → bend (value rows) x v v = sumRows rows fun row => along2 row x v := fun {x} hx => by
    have a := (along shapes_open hc (line hx)).2.1 v
    rw [at0] at a
    exact a.unique ((sum_line (F := fun row x => along1 row x v) (G := fun row x => along2 row x v) fun row hr => (row_line (h row hr) hx).2.1).congr_of_eventuallyEq ((near hx).mono fun t ht => s1 ht))
  refine ⟨s1 hx, s2 hx, ?_⟩
  have a := (along shapes_open hc (line hx)).2.2 v v
  rw [at0] at a
  exact a.unique ((sum_line (F := fun row x => along2 row x v) (G := fun row x => along3 row x v) fun row hr => (row_line (h row hr) hx).2.2).congr_of_eventuallyEq ((near hx).mono fun t ht => s2 ht))
end

end Surpyval.WeibullAnyThird
