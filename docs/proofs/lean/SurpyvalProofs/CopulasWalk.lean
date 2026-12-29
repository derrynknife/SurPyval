import Mathlib

/-!
# The ceiling along one number

`docs/proofs/copulas.rst`, Lemma 5 and Theorem 5: a bound on the second derivative of the
log-likelihood on each of some cells, going outwards from a fit, gives a ceiling on the whole
range; and Lemma 6, the second derivative of the log of a sum or an integral of positive terms.
-/

open Set MeasureTheory Filter Topology

namespace Surpyval.CopulasWalk

/-! ## Lemma 5 -/

/-- `l` has the slope `d` and the second derivative `e` all over the interval from `a` to `b`, at
its ends from the inside. -/
structure Twice (l d e : ℝ → ℝ) (a b : ℝ) : Prop where
  first : ∀ y ∈ Icc a b, HasDerivWithinAt l (d y) (Icc a b) y
  second : ∀ y ∈ Icc a b, HasDerivWithinAt d (e y) (Icc a b) y

lemma Twice.mono {l d e : ℝ → ℝ} {a b a' b' : ℝ} (h : Twice l d e a b) (ha : a ≤ a')
    (hb : b' ≤ b) : Twice l d e a' b' :=
  ⟨fun y hy => (h.first y ⟨ha.trans hy.1, hy.2.trans hb⟩).mono (Icc_subset_Icc ha hb),
   fun y hy => (h.second y ⟨ha.trans hy.1, hy.2.trans hb⟩).mono (Icc_subset_Icc ha hb)⟩

/-- A function whose slope is at most 0 between `a` and `b` is no higher at `b`. -/
lemma falls {f f' : ℝ → ℝ} {a b : ℝ} (hf : ∀ y ∈ Icc a b, HasDerivWithinAt f (f' y) (Icc a b) y)
    (h0 : ∀ y ∈ Icc a b, f' y ≤ 0) {y : ℝ} (hy : y ∈ Icc a b) : f y ≤ f a := by
  have hab : a ≤ b := hy.1.trans hy.2
  have : AntitoneOn f (Icc a b) := by
    refine antitoneOn_of_hasDerivWithinAt_nonpos (f' := f') (convex_Icc a b)
      (fun z hz => (hf z hz).continuousWithinAt) (fun z hz => ?_) (fun z hz => ?_)
    · exact (hf z (interior_subset hz)).mono interior_subset
    · exact h0 z (interior_subset hz)
  exact this ⟨le_rfl, hab⟩ hy hy.1

/-- **Lemma 5**, first part, of copulas.rst. A second derivative of at most `K` on a cell, with the
value and the slope at its start, bounds the value in all of the cell and the slope. -/
theorem copulas_cell {l d e : ℝ → ℝ} {x s K T G : ℝ} (h : Twice l d e x (x + s))
    (hK : ∀ y ∈ Icc x (x + s), e y ≤ K) (hT : l x ≤ T) (hG : d x ≤ G) {r : ℝ}
    (hr : r ∈ Icc 0 s) :
    l (x + r) ≤ T + G * r + K * r ^ 2 / 2 ∧ d (x + r) ≤ G + K * r := by
  have hin : ∀ q ∈ Icc (0 : ℝ) s, x + q ∈ Icc x (x + s) := fun q hq =>
    ⟨by linarith [hq.1], by linarith [hq.2]⟩
  have slope : ∀ y ∈ Icc x (x + s), d y ≤ G + K * (y - x) := by
    intro y hy
    have := falls (f := fun y => d y - K * (y - x)) (f' := fun y => e y - K)
      (fun z hz => by
        have h1 := ((hasDerivWithinAt_id z (Icc x (x + s))).sub_const x).const_mul K
        simpa using (h.second z hz).fun_sub h1)
      (fun z hz => by simpa using hK z hz) hy
    simp only [sub_self, mul_zero, sub_zero] at this
    linarith
  refine ⟨?_, by simpa using slope _ (hin r hr)⟩
  have := falls (f := fun y => l y - (G * (y - x) + K * (y - x) ^ 2 / 2))
    (f' := fun y => d y - (G + K * (y - x)))
    (fun z hz => by
      have h1 := (hasDerivWithinAt_id z (Icc x (x + s))).sub_const x
      have h2 := (h1.const_mul G).add (((h1.pow 2).const_mul K).div_const 2)
      refine ((h.first z hz).sub h2).congr_deriv ?_
      simp only [id]
      norm_num
      ring)
    (fun z hz => by simpa using slope z hz) (hin r hr)
  simp only [sub_self, mul_zero, add_sub_cancel_left] at this
  norm_num at this
  linarith

/-- **Lemma 5**, second part, of copulas.rst. The slope at a point is at most the rise from a point
before it over the way, and half of `K` times the way. -/
theorem copulas_slope {l d e : ℝ → ℝ} {x h K : ℝ} (hh : 0 < h) (H : Twice l d e (x - h) x)
    (hK : ∀ y ∈ Icc (x - h) x, e y ≤ K) :
    d x ≤ (l x - l (x - h)) / h + K * h / 2 := by
  have hx : x ∈ Icc (x - h) x := ⟨by linarith, le_rfl⟩
  have slope : ∀ y ∈ Icc (x - h) x, d x - K * (x - y) ≤ d y := by
    intro y hy
    have := falls (f := fun y => d y - K * y) (f' := fun y => e y - K)
      (a := y) (b := x)
      (fun z hz => by
        have h1 := (hasDerivWithinAt_id z (Icc y x)).const_mul K
        simpa using ((H.mono hy.1 le_rfl).second z hz).fun_sub h1)
      (fun z hz => by simpa using hK z ⟨hy.1.trans hz.1, hz.2⟩) (y := x) ⟨hy.2, le_rfl⟩
    linarith
  have := falls (f := fun y => (d x * y + K * (x - y) ^ 2 / 2) - l y)
    (f' := fun y => (d x - K * (x - y)) - d y)
    (fun z hz => by
      have h1 := hasDerivWithinAt_id z (Icc (x - h) x)
      have h2 := (h1.const_mul (d x)).add ((((h1.const_sub x).pow 2).const_mul K).div_const 2)
      refine (h2.sub (H.first z hz)).congr_deriv ?_
      simp only [id]
      norm_num
      ring)
    (fun z hz => by simpa using slope z hz) hx
  simp only [sub_self, sub_sub_cancel] at this
  norm_num at this
  have h3 : d x * h - K * h ^ 2 / 2 ≤ l x - l (x - h) := by linarith
  have h4 : d x * h ≤ ((l x - l (x - h)) / h + K * h / 2) * h := by
    have : (l x - l (x - h)) / h * h = l x - l (x - h) := div_mul_cancel₀ _ hh.ne'
    nlinarith
  exact le_of_mul_le_mul_right h4 hh

/-! ## Theorem 5 -/

/-- The walk of Theorem 5 out from 0, along a function `l` of the way from the fit: it has come to
`x`, and there `T` and `G` are its bounds on the value and the slope. It goes on by a cell with the
bounds of Lemma 5, all at most `M`; it can start again from a value of `l`; and it can take the
slope from two values. -/
inductive Walk (l d e : ℝ → ℝ) (M : ℝ) : ℝ → ℝ → ℝ → Prop
  | start {T G : ℝ} : l 0 ≤ T → T ≤ M → d 0 ≤ G → Walk l d e M 0 T G
  | cell {x T G : ℝ} (s K : ℝ) : Walk l d e M x T G → 0 ≤ s → Twice l d e x (x + s) →
      (∀ y ∈ Icc x (x + s), e y ≤ K) → (∀ r ∈ Icc 0 s, T + G * r + K * r ^ 2 / 2 ≤ M) →
      Walk l d e M (x + s) (T + G * s + K * s ^ 2 / 2) (G + K * s)
  | value {x T G : ℝ} (T' : ℝ) : Walk l d e M x T G → l x ≤ T' → Walk l d e M x T' G
  | slope {x T G : ℝ} (h K : ℝ) : Walk l d e M x T G → 0 < h → Twice l d e (x - h) x →
      (∀ y ∈ Icc (x - h) x, e y ≤ K) →
      Walk l d e M x T ((l x - l (x - h)) / h + K * h / 2)

lemma Walk.sound {l d e : ℝ → ℝ} {M x T G : ℝ} (w : Walk l d e M x T G) :
    0 ≤ x ∧ l x ≤ T ∧ d x ≤ G ∧ ∀ y ∈ Icc 0 x, l y ≤ M := by
  induction w with
  | start hT hM hG =>
    refine ⟨le_rfl, hT, hG, fun y hy => ?_⟩
    obtain rfl : y = 0 := le_antisymm hy.2 hy.1
    exact hT.trans hM
  | @cell x T G s K _ hs h hK hM ih =>
    obtain ⟨h0, hT, hG, hl⟩ := ih
    have c := fun r hr => copulas_cell h hK hT hG (r := r) hr
    refine ⟨by linarith, (c s ⟨hs, le_rfl⟩).1, (c s ⟨hs, le_rfl⟩).2, fun y hy => ?_⟩
    rcases le_total y x with hyx | hyx
    · exact hl y ⟨hy.1, hyx⟩
    · have hr : y - x ∈ Icc 0 s := ⟨by linarith, by linarith [hy.2]⟩
      have := (c _ hr).1.trans (hM _ hr)
      simpa using this
  | value T' _ hT' ih => exact ⟨ih.1, hT', ih.2.2.1, ih.2.2.2⟩
  | slope h K _ hh H hK ih => exact ⟨ih.1, ih.2.1, copulas_slope hh H hK, ih.2.2.2⟩

/-- **Theorem 5** of copulas.rst. Let `p` be the fit, in the range `I` of the parameter. If a walk
on each side of it, by cells with a bound on the second derivative, stays at most `M` as far as
`x`, and past `x` the log-likelihood is at most `M` (or the range ends there), it is at most `M`
everywhere in the range. -/
theorem copulas_ceiling {l d e d' e' : ℝ → ℝ} {I : Set ℝ} {p M x T G x' T' G' : ℝ}
    (right : Walk (fun r => l (p + r)) d e M x T G)
    (left : Walk (fun r => l (p - r)) d' e' M x' T' G')
    (pastRight : ∀ q ∈ I, p + x < q → l q ≤ M) (pastLeft : ∀ q ∈ I, q < p - x' → l q ≤ M) :
    ∀ q ∈ I, l q ≤ M := by
  intro q hq
  rcases lt_or_ge (p + x) q with h1 | h1
  · exact pastRight q hq h1
  rcases lt_or_ge q (p - x') with h2 | h2
  · exact pastLeft q hq h2
  rcases le_total p q with h | h
  · simpa using right.sound.2.2.2 (q - p) ⟨by linarith, by linarith⟩
  · simpa using left.sound.2.2.2 (p - q) ⟨by linarith, by linarith⟩

/-! ## Lemma 6 -/

/-- The variance of numbers between `a` and `b` is at most a quarter of `(b - a)^2`, and with it
the second derivative of the log of an integral. The numbers are `f'/f`, with the shares `f / P`. -/
lemma log_bend {Ω : Type*} [MeasurableSpace Ω] {m : Measure Ω} {f f1 f2 : Ω → ℝ} {A a b : ℝ}
    (hf : Integrable f m) (h1 : Integrable f1 m) (h2 : Integrable f2 m) (pos : ∀ s, 0 < f s)
    (hP : 0 < ∫ s, f s ∂m) (hA : ∀ s, f2 s / f s - (f1 s / f s) ^ 2 ≤ A)
    (hab : ∀ s, f1 s / f s ∈ Icc a b) :
    (∫ s, f2 s ∂m) / (∫ s, f s ∂m) - ((∫ s, f1 s ∂m) / ∫ s, f s ∂m) ^ 2
      ≤ A + (b - a) ^ 2 / 4 := by
  have key : ∀ s, f2 s ≤ (A - a * b) * f s + (a + b) * f1 s := by
    intro s
    have p := pos s
    set u := f1 s / f s with hu
    have e1 : f1 s = u * f s := by rw [hu, div_mul_cancel₀ _ p.ne']
    have e2 : f2 s = f2 s / f s * f s := (div_mul_cancel₀ _ p.ne').symm
    have k1 : f2 s / f s ≤ A + u ^ 2 := by linarith [hA s]
    have k2 : 0 ≤ (b - u) * (u - a) :=
      mul_nonneg (by linarith [(hab s).2]) (by linarith [(hab s).1])
    rw [e2, e1]
    have k3 : f2 s / f s ≤ A - a * b + (a + b) * u := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_right k3 p.le]
  have I := integral_mono h2 ((hf.const_mul (A - a * b)).add (h1.const_mul (a + b))) key
  simp only [Pi.add_apply] at I
  rw [integral_add (hf.const_mul _) (h1.const_mul _), integral_const_mul,
    integral_const_mul] at I
  set P := ∫ s, f s ∂m
  set Q := ∫ s, f1 s ∂m
  have : (∫ s, f2 s ∂m) / P ≤ (A - a * b) + (a + b) * (Q / P) := by
    rw [div_le_iff₀ hP]
    have : (A - a * b + (a + b) * (Q / P)) * P = (A - a * b) * P + (a + b) * Q := by
      field_simp
    linarith
  nlinarith [sq_nonneg (Q / P - (a + b) / 2)]

/-- **Lemma 6** of copulas.rst. `P t = ∫ f t s ds` over a set that does not depend on `t`, with
every `f t s` above 0. The second derivative of its log is at most the highest one of the
`log (f t s)` and a quarter of the square of the length of the range of their slopes. (`g1`, `g2`:
the integrals can be differentiated twice, as the derivatives have integrable bounds near `t`.) -/
theorem copulas_log_integral {Ω : Type*} [MeasurableSpace Ω] {m : Measure Ω}
    {f f1 f2 : ℝ → Ω → ℝ} {g1 g2 : Ω → ℝ} {t A a b : ℝ} {U : Set ℝ} (hU : U ∈ 𝓝 t)
    (hm : ∀ u ∈ U, AEStronglyMeasurable (f u) m) (hm1 : ∀ u ∈ U, AEStronglyMeasurable (f1 u) m)
    (hm2 : AEStronglyMeasurable (f2 t) m) (hf : ∀ u ∈ U, Integrable (f u) m)
    (d1 : ∀ s, ∀ u ∈ U, HasDerivAt (fun u => f u s) (f1 u s) u)
    (d2 : ∀ s, ∀ u ∈ U, HasDerivAt (fun u => f1 u s) (f2 u s) u)
    (hg1 : Integrable g1 m) (b1 : ∀ s, ∀ u ∈ U, |f1 u s| ≤ g1 s)
    (hg2 : Integrable g2 m) (b2 : ∀ s, ∀ u ∈ U, |f2 u s| ≤ g2 s)
    (pos : ∀ u ∈ U, ∀ s, 0 < f u s) (hP : m ≠ 0)
    (hA : ∀ s, deriv (deriv fun u => Real.log (f u s)) t ≤ A)
    (hab : ∀ s, deriv (fun u => Real.log (f u s)) t ∈ Icc a b) :
    deriv (deriv fun u => Real.log (∫ s, f u s ∂m)) t ≤ A + (b - a) ^ 2 / 4 := by
  have ht : t ∈ U := mem_of_mem_nhds hU
  have hV : interior U ∈ 𝓝 t := interior_mem_nhds.mpr hU
  have i1 : ∀ u ∈ U, Integrable (f1 u) m := fun u hu =>
    hg1.mono' (hm1 u hu) (Eventually.of_forall fun s => b1 s u hu)
  have i2 : Integrable (f2 t) m :=
    hg2.mono' hm2 (Eventually.of_forall fun s => b2 s t ht)
  have posP : ∀ u ∈ U, 0 < ∫ s, f u s ∂m := fun u hu => by
    rw [integral_pos_iff_support_of_nonneg (fun s => (pos u hu s).le) (hf u hu)]
    have : Function.support (f u) = univ := by
      ext s; simp [(pos u hu s).ne']
    rw [this]
    exact (Measure.measure_univ_pos).mpr hP
  have D1 : ∀ u ∈ interior U, HasDerivAt (fun u => ∫ s, f u s ∂m) (∫ s, f1 u s ∂m) u := by
    intro u hu
    have hu' : U ∈ 𝓝 u := mem_interior_iff_mem_nhds.mp hu
    exact (hasDerivAt_integral_of_dominated_loc_of_deriv_le (bound := g1) hu'
      (Filter.eventually_of_mem hu' hm) (hf u (interior_subset hu)) (hm1 u (interior_subset hu))
      (Eventually.of_forall b1) hg1 (Eventually.of_forall d1)).2
  have D2 : HasDerivAt (fun u => ∫ s, f1 u s ∂m) (∫ s, f2 t s ∂m) t :=
    (hasDerivAt_integral_of_dominated_loc_of_deriv_le (bound := g2) hU
      (Filter.eventually_of_mem hU hm1) (i1 t ht) hm2
      (Eventually.of_forall b2) hg2 (Eventually.of_forall d2)).2
  -- the first two derivatives of a log
  have L1 : ∀ {F F1 : ℝ → ℝ}, (∀ u ∈ interior U, HasDerivAt F (F1 u) u) →
      (∀ u ∈ U, 0 < F u) → ∀ u ∈ interior U, deriv (fun u => Real.log (F u)) u = F1 u / F u :=
    fun h p u hu => ((h u hu).log (p u (interior_subset hu)).ne').deriv
  have L2 : ∀ {F F1 : ℝ → ℝ} {c : ℝ}, (∀ u ∈ interior U, HasDerivAt F (F1 u) u) →
      (∀ u ∈ U, 0 < F u) → HasDerivAt F1 c t →
      deriv (deriv fun u => Real.log (F u)) t = c / F t - (F1 t / F t) ^ 2 := by
    intro F F1 c h p h2
    have e : (deriv fun u => Real.log (F u)) =ᶠ[𝓝 t] fun u => F1 u / F u :=
      Filter.eventually_of_mem hV (L1 h p)
    rw [e.deriv_eq, (h2.fun_div (h t (mem_of_mem_nhds hV)) (p t ht).ne').deriv]
    have := (p t ht).ne'
    field_simp
  rw [L2 D1 posP D2]
  have dd : ∀ s, ∀ u ∈ interior U, HasDerivAt (fun u => f u s) (f1 u s) u :=
    fun s u hu => d1 s u (interior_subset hu)
  refine log_bend (hf t ht) (i1 t ht) i2 (pos t ht) (posP t ht) (fun s => ?_) (fun s => ?_)
  · rw [← L2 (dd s) (fun u hu => pos u hu s) (d2 s t ht)]
    exact hA s
  · rw [← L1 (dd s) (fun u hu => pos u hu s) t (mem_of_mem_nhds hV)]
    exact hab s

end Surpyval.CopulasWalk

#print axioms Surpyval.CopulasWalk.copulas_cell
#print axioms Surpyval.CopulasWalk.copulas_slope
#print axioms Surpyval.CopulasWalk.copulas_ceiling
#print axioms Surpyval.CopulasWalk.copulas_log_integral
