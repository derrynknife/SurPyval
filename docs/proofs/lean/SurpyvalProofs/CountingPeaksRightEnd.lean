import SurpyvalProofs.CountingPeaksCurveEnd
import SurpyvalProofs.CountingPeaksCount
import SurpyvalProofs.CountingPeaksSimple

/-!
# One right truncation

**Theorem 9** of `docs/proofs/counting_peaks.rst`, for the log-likelihood of `Definitions.lean`. All units failed, at known ages of which two are different, and are in the data because they failed by the age `T` (`FailedBy`). `(T / α) ^ β` is the cumulative
hazard at `T`.

* `ridge_rises`: it rises with the shape along the ridge;
* `slope_down`: where it is 3 or more, the slope of the highest log-likelihood falls at each of its zeros;
* `one_peak`: at most one peak has it 3 or more, and exactly one if the slope is above 0 where it is 3.
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksRightEnd

open CountingPeaksWatched CountingPeaksWindows CountingPeaksSteps CountingPeaksUnits CountingPeaksCount CountingPeaksCurveEnd CountingPeaksSimple

variable {ι : Type*} [Fintype ι]

/-- Failures at the ages `x i`, with the weights `n i`, in the data because they came by `T`. -/
structure FailedBy (D : ι → Row) (T : ℝ) (x : ι → ℝ) : Prop where
  rows : ∀ i, (D i).seen = .failedAt (x i) ∧ (D i).l = 0 ∧ (D i).r = (T : WithTop ℝ) ∧ 0 < (D i).n
  ages : ∀ i, 0 < x i ∧ x i ≤ T
  two : ∃ i j, x i ≠ x j

variable {D : ι → Row} {T : ℝ} {x : ι → ℝ} {b : ℝ}

/-- The number of the failures. -/
noncomputable def total (D : ι → Row) : ℝ := ∑ i, (D i).n
/-- Their shares, and their distances from the end on the log of the age. -/
noncomputable def share (D : ι → Row) (i : ι) : ℝ := (D i).n / total D
noncomputable def back (T : ℝ) (x : ι → ℝ) (i : ι) : ℝ := log (T / x i)

variable (h : FailedBy D T x)
include h

lemma alive (i : ι) : (D i).aliveAt = x i := by unfold Row.aliveAt; rw [(h.rows i).1]

lemma T_pos : 0 < T := by obtain ⟨i, -⟩ := h.two; exact (h.ages i).1.trans_le (h.ages i).2

lemma through (i : ι) : (D i).Through := by
  obtain ⟨h1, h2, h3, h4⟩ := h.rows i
  refine ⟨⟨h4, h2.ge, ?_⟩, by rw [h2, alive h]; exact (h.ages i).1, Or.inl ⟨_, h1⟩⟩
  rw [h1, h2, h3]
  exact ⟨(h.ages i).1, WithTop.coe_le_coe.mpr (h.ages i).2⟩

omit [Fintype ι] in
lemma failed : ∃ i x, (D i).seen = .failedAt x := by obtain ⟨i, -⟩ := h.two; exact ⟨i, _, (h.rows i).1⟩

lemma no_open : openOnes D = ∅ := Finset.eq_empty_of_forall_notMem fun i hi => by have := (mem_open.mp hi).2; rw [(h.rows i).2.2.1] at this; exact WithTop.coe_ne_top this

lemma all_shut : shutOnes D = Finset.univ := Finset.eq_univ_of_forall fun i => mem_shut.mpr ⟨⟨_, (h.rows i).1⟩, by rw [(h.rows i).2.2.1]; exact WithTop.coe_ne_top⟩

omit [Fintype ι] in
lemma the_end (i : ι) : windowEnd (D i) = T := by unfold windowEnd; rw [(h.rows i).2.2.1]; rfl

lemma total_pos : 0 < total D := by
  obtain ⟨i, -⟩ := h.two
  exact Finset.sum_pos (fun i _ => (h.rows i).2.2.2) ⟨i, Finset.mem_univ i⟩

lemma dist : Dist (share D) (back T x) where
  pos i := div_pos (h.rows i).2.2.2 (total_pos h)
  one := by unfold share; rw [← Finset.sum_div]; exact div_self (total_pos h).ne'
  nonneg i := log_nonneg ((one_le_div (h.ages i).1).mpr (h.ages i).2)
  two := by
    obtain ⟨i, j, hij⟩ := h.two
    refine ⟨i, j, fun e => hij ?_⟩
    have T0 := T_pos h
    have e2 : T / x i = T / x j := log_injOn_pos (div_pos T0 (h.ages i).1) (div_pos T0 (h.ages j).1) e
    have := (h.ages i).1.ne'; have := (h.ages j).1.ne'
    field_simp at e2; exact e2.symm

lemma age_pow (b : ℝ) (i : ι) : x i ^ b = T ^ b * exp (-(b * back T x i)) := by
  have T0 := T_pos h
  have x0 := (h.ages i).1
  rw [rpow_def_of_pos x0, rpow_def_of_pos T0, ← exp_add]; unfold back
  rw [log_div T0.ne' x0.ne']; congr 1; ring

/-- The units: the size of all stretches together, that of a window over it, and the mean of the log of the age. -/
lemma sizes (hb : 0 < b) : (weibUnits D).A b = total D * mom (share D) (back T x) 0 b * (T ^ b / b) ∧ (∀ i, (weibUnits D).e i b = 1 / (total D * mom (share D) (back T x) 0 b)) ∧
    (weibUnits D).M b = log T - 1 / b - mom (share D) (back T x) 1 b / mom (share D) (back T x) 0 b := by
  have T0 := T_pos h
  have N0 := total_pos h
  have Tb : 0 < T ^ b := rpow_pos_of_pos T0 b
  have S0 := mom_pos (dist h) 0 b
  have E0 : ∀ i, (weibUnits D).E₀ i b = T ^ b / b * exp (-(b * back T x i)) := fun i => by
    show hazSize (D i).l (D i).aliveAt b = _
    unfold hazSize; rw [(h.rows i).2.1, alive h, zero_rpow hb.ne', sub_zero, age_pow h]; ring
  have E1 : ∀ i, (weibUnits D).E₁ i b = T ^ b / b := fun i => by
    show hazSize (D i).l (windowEnd (D i)) b = _
    unfold hazSize; rw [(h.rows i).2.1, the_end h, zero_rpow hb.ne', sub_zero]
  have m0 : ∀ i, (weibUnits D).m₀ i b = log T - 1 / b - back T x i := fun i => by
    show ageMean (D i).l (D i).aliveAt b = _
    have x0 := (h.ages i).1
    have : x i ^ b ≠ 0 := (rpow_pos_of_pos x0 b).ne'
    unfold ageMean back; rw [(h.rows i).2.1, alive h, zero_rpow hb.ne', log_div T0.ne' x0.ne']; simp only [zero_mul, sub_zero]; field_simp; ring
  have n : ∀ i, (weibUnits D).n i = total D * share D i := fun i => by show (D i).n = _; unfold share; field_simp
  have A : (weibUnits D).A b = total D * mom (share D) (back T x) 0 b * (T ^ b / b) := by
    unfold Watched.A mom; rw [Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by rw [E0, n]; ring
  refine ⟨A, fun i => by unfold Watched.e; rw [A, E1]; field_simp, ?_⟩
  unfold Watched.M
  have num : ∑ i, (weibUnits D).n i * ((weibUnits D).E₀ i b * (weibUnits D).m₀ i b) = total D * (T ^ b / b) * ((log T - 1 / b) * mom (share D) (back T x) 0 b - mom (share D) (back T x) 1 b) := by
    unfold mom; rw [mul_sub, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [E0, n, m0]; ring
  rw [num, A]; field_simp

lemma good : Good (weibUnits D) := weib_good (through h) (failed h)

/-- The root `c` of the units is `n M` times the cumulative hazard at `T`. -/
lemma root_at (hb : 0 < b) : b ∈ R (weibUnits D) ∧ cc (weibUnits D) b = total D * mom (share D) (back T x) 0 b * cT (share D) (back T x) b := by
  have N0 := total_pos h
  have S0 := mom_pos (dist h) 0 b
  obtain ⟨-, e, -⟩ := sizes h hb
  have O : (weibUnits D).O = ∅ := no_open h
  have U : (weibUnits D).U = Finset.univ := all_shut h
  have z : (weibUnits D).Lc b (total D * mom (share D) (back T x) 0 b * cT (share D) (back T x) b) = 0 := by
    unfold Watched.Lc
    rw [nO_zero O, zero_div, zero_add, U]
    have : ∀ i, (weibUnits D).n i * ((weibUnits D).e i b * mm (total D * mom (share D) (back T x) 0 b * cT (share D) (back T x) b * (weibUnits D).e i b)) = (weibUnits D).n i * (1 / total D) := fun i => by
      rw [e i, show total D * mom (share D) (back T x) 0 b * cT (share D) (back T x) b * (1 / (total D * mom (share D) (back T x) 0 b)) = cT (share D) (back T x) b by field_simp, cT_spec (dist h) hb]; field_simp
    rw [Finset.sum_congr rfl fun i _ => this i, ← Finset.sum_mul]
    show total D * (1 / total D) - 1 = 0
    field_simp; ring
  obtain ⟨r, e⟩ := root_best (good h) (show b ∈ (weibUnits D).B from hb) (Or.inl O) z
  exact ⟨r, e.symm⟩

lemma gg_eq (hb : 0 < b) : gg (weibUnits D) b = total D / b * slopeT (share D) (back T x) b := by
  have N0 := total_pos h
  have S0 := mom_pos (dist h) 0 b
  obtain ⟨-, e, mM⟩ := sizes h hb
  have U : (weibUnits D).U = Finset.univ := all_shut h
  have O : (weibUnits D).O = ∅ := no_open h
  have T0 := T_pos h
  unfold gg Watched.g
  rw [O, U, Finset.sum_empty, zero_add, (root_at h hb).2]
  set C := cT (share D) (back T x) b with hC
  have ps : psi C = C * mom (share D) (back T x) 0 b := by rw [← cT_spec (dist h) hb]; rfl
  have t : ∀ i, (weibUnits D).n i * ((weibUnits D).x i - (1 - psi (total D * mom (share D) (back T x) 0 b * C * (weibUnits D).e i b)) * (weibUnits D).m₁ i b - psi (total D * mom (share D) (back T x) 0 b * C * (weibUnits D).e i b) * (weibUnits D).M b) =
      total D * (share D i * (1 / b + C * mom (share D) (back T x) 1 b)) - total D * (share D i * back T x i) := fun i => by
    have m1 : (weibUnits D).m₁ i b = log T - 1 / b := by
      show ageMean (D i).l (windowEnd (D i)) b = _
      have : T ^ b ≠ 0 := (rpow_pos_of_pos T0 b).ne'
      unfold ageMean; rw [(h.rows i).2.1, the_end h, zero_rpow hb.ne']; simp only [zero_mul, sub_zero]; field_simp
    have x1 : (weibUnits D).x i = log T - back T x i := by
      show log (D i).aliveAt = _
      unfold back; rw [alive h, log_div T0.ne' (h.ages i).1.ne']; ring
    have n : (weibUnits D).n i = total D * share D i := by show (D i).n = _; unfold share; field_simp
    rw [e i, show total D * mom (share D) (back T x) 0 b * C * (1 / (total D * mom (share D) (back T x) 0 b)) = C by field_simp, ps, mM, m1, x1, n]
    field_simp; ring
  rw [Finset.sum_congr rfl fun i _ => t i, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.sum_mul, (dist h).one]
  unfold slopeT; rw [← hC]; field_simp; ring

lemma hasDeriv_gg (hb : 0 < b) (z : gg (weibUnits D) b = 0) : slopeT (share D) (back T x) b = 0 ∧ HasDerivAt (gg (weibUnits D)) (total D / b * bendT (share D) (back T x) b) b := by
  have N0 := total_pos h
  have z' : slopeT (share D) (back T x) b = 0 := by
    rw [gg_eq h hb] at z
    exact (mul_eq_zero.mp z).resolve_left (div_pos N0 hb).ne'
  refine ⟨z', ?_⟩
  have d := ((hasDerivAt_const b (total D)).div (hasDerivAt_id b) hb.ne').mul (hasDeriv_slopeT (dist h) hb)
  refine (d.congr_of_eventuallyEq (Filter.eventually_of_mem (Ioi_mem_nhds hb) fun y hy => gg_eq h hy)).congr_deriv ?_
  rw [z', mul_zero, zero_add]; rfl

/-! ## In the scale and the shape -/

/-- The best scale at a shape, and the best `θ`; and the cumulative hazard at `T` there. -/
lemma best_scale {α β : ℝ} (ha : 0 < α) (hb : 0 < β) : (∀ a, 0 < a → logLik (rowsOf D) a β ≤ logLik (rowsOf D) α β) ↔ IsBestRate (weibUnits D) β (β * α ^ (-β)) := by
  set K := ∑ i, (D i).n * ((D i).exact * log (D i).aliveAt)
  have e : ∀ a, 0 < a → logLik (rowsOf D) a β = (weibUnits D).lik β (β * a ^ (-β)) - K := fun a h0 => by
    have := lik_rates D (q := (a, β)) ⟨h0, hb⟩
    rw [← weib_lik (through h) hb (mul_pos hb (rpow_pos_of_pos h0 _))]; exact this.symm
  constructor
  · intro H
    refine ⟨mul_pos hb (rpow_pos_of_pos ha _), fun θ hθ => ?_⟩
    have s0 : 0 < scaleAt β (θ / β) := scaleAt_pos (div_pos hθ hb)
    have := H _ s0
    rw [e _ s0, e _ ha, rate_scaleAt hb (div_pos hθ hb), mul_div_cancel₀ _ hb.ne'] at this
    linarith
  · intro H a h0
    rw [e _ h0, e _ ha]
    have := H.2 (β * a ^ (-β)) (mul_pos hb (rpow_pos_of_pos h0 _))
    linarith

lemma hazard_at {α β : ℝ} (ha : 0 < α) (hb : 0 < β) (e : β * α ^ (-β) = cc (weibUnits D) β / (weibUnits D).A β) : (T / α) ^ β = cT (share D) (back T x) β := by
  have T0 := T_pos h
  have Tb : 0 < T ^ β := rpow_pos_of_pos T0 β
  have N0 := total_pos h
  have S0 := mom_pos (dist h) 0 β
  rw [(root_at h hb).2, (sizes h hb).1] at e
  rw [div_rpow T0.le ha.le, div_eq_mul_inv, ← rpow_neg ha.le]
  have : α ^ (-β) = cT (share D) (back T x) β / T ^ β := by
    have e2 : β * α ^ (-β) = β * (cT (share D) (back T x) β / T ^ β) := by rw [e]; field_simp
    exact mul_left_cancel₀ hb.ne' e2
  rw [this]; field_simp

lemma best_hazard {α β : ℝ} (ha : 0 < α) (hb : 0 < β) (H : ∀ a, 0 < a → logLik (rowsOf D) a β ≤ logLik (rowsOf D) α β) : (T / α) ^ β = cT (share D) (back T x) β := by
  obtain ⟨-, -, e⟩ := (best_rate_iff (good h) (show β ∈ (weibUnits D).B from hb)).mp ((best_scale h ha hb).mp H)
  exact hazard_at h ha hb e

/-- **Theorem 9** of counting_peaks.rst, its first claim: the cumulative hazard at `T` rises with the shape along the ridge. -/
theorem ridge_rises {α β α' β' : ℝ} (ha : 0 < α) (hb : 0 < β) (ha' : 0 < α') (H : ∀ a, 0 < a → logLik (rowsOf D) a β ≤ logLik (rowsOf D) α β) (H' : ∀ a, 0 < a → logLik (rowsOf D) a β' ≤ logLik (rowsOf D) α' β') (hbb : β < β') :
    (T / α) ^ β < (T / α') ^ β' := by
  rw [best_hazard h ha hb H, best_hazard h ha' (hb.trans hbb) H']
  exact cT_rises (dist h) hb (hb.trans hbb) hbb

/-- Near a shape with a best scale the curve of the highest log-likelihood is that of the units, but for a number. -/
lemma curve_near {β : ℝ} (hb : 0 < β) (hc : 0 < cT (share D) (back T x) β) : ∀ᶠ y in 𝓝 β, 0 < y ∧ 0 < cT (share D) (back T x) y ∧ HasDerivAt (bestLik (rowsOf D)) (gg (weibUnits D) y) y := by
  set K := ∑ i, (D i).n * ((D i).exact * log (D i).aliveAt) with hK
  have near : ∀ᶠ y in 𝓝 β, 0 < y ∧ 0 < cT (share D) (back T x) y := (eventually_gt_nhds hb).and ((hasDeriv_cT (dist h) hb).continuousAt.eventually_const_lt hc)
  have eq : ∀ y, 0 < y ∧ 0 < cT (share D) (back T x) y → bestLik (rowsOf D) y = curve (weibUnits D).L (weibUnits D).J y - K := fun y ⟨y0, yc⟩ => by
    obtain ⟨r, e⟩ := root_at h y0
    have c0 : 0 < cc (weibUnits D) y := by rw [e]; exact mul_pos (mul_pos (total_pos h) (mom_pos (dist h) 0 y)) yc
    have A0 := A_pos (good h) (show y ∈ (weibUnits D).B from y0)
    set θ := cc (weibUnits D) y / (weibUnits D).A y with hθ
    have t0 : 0 < θ := div_pos c0 A0
    have br : IsBestRate (weibUnits D) y θ := (best_rate_iff (good h) (show y ∈ (weibUnits D).B from y0)).mpr ⟨r, c0, rfl⟩
    have s0 : 0 < scaleAt y (θ / y) := scaleAt_pos (div_pos t0 y0)
    have back' : y * scaleAt y (θ / y) ^ (-y) = θ := by rw [rate_scaleAt y0 (div_pos t0 y0), mul_div_cancel₀ _ y0.ne']
    have H := (best_scale h s0 y0).mpr (by rw [back']; exact br)
    rw [bestLik_eq s0 H, ← on_ridge (good h) r c0]
    have := lik_rates D (q := (scaleAt y (θ / y), y)) ⟨s0, y0⟩
    rw [← weib_lik (through h) y0 t0, ← this]
    show weibLikOf D y (y * scaleAt y (θ / y) ^ (-y)) = _
    rw [back']
  filter_upwards [near.eventually_nhds] with y hy
  obtain ⟨y0, yc⟩ := hy.self_of_nhds
  exact ⟨y0, yc, ((ridge_facts (good h) (root_at h y0).1).2.1.sub_const K).congr_of_eventuallyEq (hy.mono eq)⟩

/-- **Theorem 9** of counting_peaks.rst: where the cumulative hazard at `T` is 3 or more, the slope of the highest log-likelihood falls at each of its zeros. -/
theorem slope_down {α β : ℝ} (ha : 0 < α) (hb : 0 < β) (H : ∀ a, 0 < a → logLik (rowsOf D) a β ≤ logLik (rowsOf D) α β) (three : 3 ≤ (T / α) ^ β) (zero : HasDerivAt (bestLik (rowsOf D)) 0 β) :
    ∃ d < 0, HasDerivAt (deriv (bestLik (rowsOf D))) d β := by
  rw [best_hazard h ha hb H] at three
  have near := curve_near h hb (by linarith)
  have z := near.self_of_nhds.2.2.unique zero
  obtain ⟨s, d⟩ := hasDeriv_gg h hb z
  exact ⟨_, mul_neg_of_pos_of_neg (div_pos (total_pos h) hb) (slope_falls (dist h) hb three s), d.congr_of_eventuallyEq (near.mono fun y hy => hy.2.2.deriv)⟩

/-- A peak with 3 or more is a zero of the slope with 3 or more, and the other way round. -/
lemma peak_zero {α β : ℝ} (ha : 0 < α) (hb : 0 < β) (three : 3 ≤ cT (share D) (back T x) β) : IsPeak (rowsOf D) α β ↔ slopeT (share D) (back T x) β = 0 ∧ β * α ^ (-β) = cc (weibUnits D) β / (weibUnits D).A β := by
  set K := ∑ i, (D i).n * ((D i).exact * log (D i).aliveAt)
  have sh : IsPeakOf (fun p : ℝ × ℝ => weibLikOf D p.1 p.2) (Ioi 0 ×ˢ Ioi 0) (β, β * α ^ (-β)) ↔ IsPeakOf (onPairs (weibUnits D)) (Ioi 0 ×ˢ Ioi 0) (β, β * α ^ (-β)) := by
    have eq : ∀ q ∈ Ioi (0:ℝ) ×ˢ Ioi (0:ℝ), weibLikOf D q.1 q.2 = onPairs (weibUnits D) q - K := fun q hq => weib_lik (through h) hq.1 hq.2
    refine and_congr_right fun m => ?_
    refine eventually_congr (Eventually.of_forall fun y => ?_)
    refine forall_congr' fun my => forall_congr' fun _ => ?_
    simp only; rw [eq _ my, eq _ m]; constructor <;> intro <;> linarith
  rw [peak_rates D (q := (α, β)) ⟨ha, hb⟩]
  refine sh.trans ?_
  rw [peak_iff (good h) isOpen_Ioi (Subset.refl _)]
  have c0 : 0 < cc (weibUnits D) β := by rw [(root_at h hb).2]; exact mul_pos (mul_pos (total_pos h) (mom_pos (dist h) 0 β)) (by linarith)
  constructor
  · rintro ⟨-, r, -, e, pk⟩
    exact ⟨(hasDeriv_gg h hb (top_zero (good h) pk.isTop)).1, e⟩
  · rintro ⟨z, e⟩
    refine ⟨hb, (root_at h hb).1, c0, e, (root_at h hb).1, ?_⟩
    have g0 : gg (weibUnits D) β = 0 := by rw [gg_eq h hb, z, mul_zero]
    have top := strict_top (ell := curve (weibUnits D).L (weibUnits D).J) (Filter.eventually_of_mem (Ioi_mem_nhds hb) fun y hy => (ridge_facts (good h) (root_at h hy).1).2.1) g0 (hasDeriv_gg h hb g0).2
      (mul_neg_of_pos_of_neg (div_pos (total_pos h) hb) (slope_falls (dist h) hb three z))
    exact (eventually_nhdsWithin_iff.mp top).mono fun y hy _ hne => hy hne

/-- **Theorem 9** of counting_peaks.rst: at most one peak has a cumulative hazard of 3 or more at `T`, that is a chance of at least `1 - e ^ (-3)` to fail by `T`; and exactly one has if the slope of the highest log-likelihood is above 0 at a shape whose best
Weibull has 3. -/
theorem one_peak : {q : ℝ × ℝ | IsPeak (rowsOf D) q.1 q.2 ∧ 3 ≤ (T / q.1) ^ q.2}.encard ≤ 1 ∧
    ∀ α₃ β₃ s, 0 < α₃ → 0 < β₃ → (∀ a, 0 < a → logLik (rowsOf D) a β₃ ≤ logLik (rowsOf D) α₃ β₃) → (T / α₃) ^ β₃ = 3 → HasDerivAt (bestLik (rowsOf D)) s β₃ → 0 < s →
      {q : ℝ × ℝ | IsPeak (rowsOf D) q.1 q.2 ∧ 3 ≤ (T / q.1) ^ q.2}.encard = 1 := by
  -- the hazard of a peak
  have hz : ∀ q : ℝ × ℝ, IsPeak (rowsOf D) q.1 q.2 → (T / q.1) ^ q.2 = cT (share D) (back T x) q.2 := fun q hq => by
    refine best_hazard h hq.1 hq.2.1 ((best_scale h hq.1 hq.2.1).mpr ?_)
    have h1 := (peak_rates D (q := q) ⟨hq.1, hq.2.1⟩).mp hq
    have h2 : IsTopOf (onPairs (weibUnits D)) (Ioi 0 ×ˢ Ioi 0) (q.2, q.2 * q.1 ^ (-q.2)) := by
      refine ⟨h1.1, h1.isTop.2.mono fun y hy my => ?_⟩
      have := hy my
      have e1 := weib_lik (through h) (show 0 < y.1 from my.1) (show 0 < y.2 from my.2)
      have e2 := weib_lik (through h) (show 0 < q.2 from h1.1.1) (show 0 < q.2 * q.1 ^ (-q.2) from h1.1.2)
      have this : weibLikOf D y.1 y.2 ≤ weibLikOf D q.2 (q.2 * q.1 ^ (-q.2)) := this
      rw [e1, e2] at this
      show (weibUnits D).lik y.1 y.2 ≤ (weibUnits D).lik q.2 (q.2 * q.1 ^ (-q.2)); linarith
    obtain ⟨-, r, c, e⟩ := top_on_ridge (good h) (Subset.refl _) h2
    exact (best_rate_iff (good h) (show q.2 ∈ (weibUnits D).B from hq.2.1)).mpr ⟨r, c, e⟩
  have most : {q : ℝ × ℝ | IsPeak (rowsOf D) q.1 q.2 ∧ 3 ≤ (T / q.1) ^ q.2}.encard ≤ 1 := by
    refine Set.encard_le_one_iff.mpr fun q q' ⟨p, t⟩ ⟨p', t'⟩ => ?_
    rw [hz q p] at t; rw [hz q' p'] at t'
    obtain ⟨z, e⟩ := (peak_zero h p.1 p.2.1 t).mp p
    obtain ⟨z', e'⟩ := (peak_zero h p'.1 p'.2.1 t').mp p'
    have eb := (one_zero (dist h)).1 _ _ p.2.1 p'.2.1 t t' z z'
    refine toRates.injOn (show q ∈ Ioi (0:ℝ) ×ˢ Ioi (0:ℝ) from ⟨p.1, p.2.1⟩) (show q' ∈ Ioi (0:ℝ) ×ˢ Ioi (0:ℝ) from ⟨p'.1, p'.2.1⟩) (Prod.ext eb ?_)
    show q.2 * q.1 ^ (-q.2) = q'.2 * q'.1 ^ (-q'.2)
    rw [e, e', eb]
  refine ⟨most, fun α₃ β₃ s ha hb H t hs s0 => le_antisymm most (Set.one_le_encard_iff_nonempty.mpr ?_)⟩
  rw [best_hazard h ha hb H] at t
  have e := (curve_near h hb (by linarith)).self_of_nhds.2.2.unique hs
  rw [gg_eq h hb] at e
  have sl : 0 < slopeT (share D) (back T x) β₃ := by rw [← e] at s0; exact (mul_pos_iff_of_pos_left (div_pos (total_pos h) hb)).mp s0
  obtain ⟨β, hβ, z⟩ := (one_zero (dist h)).2 β₃ hb t sl
  have b0 := hb.trans hβ
  have t3 : 3 ≤ cT (share D) (back T x) β := by rw [← t]; exact (cT_rises (dist h) hb b0 hβ).le
  have c0 : 0 < cc (weibUnits D) β := by rw [(root_at h b0).2]; exact mul_pos (mul_pos (total_pos h) (mom_pos (dist h) 0 β)) (by linarith)
  have t0 : 0 < cc (weibUnits D) β / (weibUnits D).A β := div_pos c0 (A_pos (good h) (show β ∈ (weibUnits D).B from b0))
  have a0 : 0 < scaleAt β (cc (weibUnits D) β / (weibUnits D).A β / β) := scaleAt_pos (div_pos t0 b0)
  have e2 : β * scaleAt β (cc (weibUnits D) β / (weibUnits D).A β / β) ^ (-β) = cc (weibUnits D) β / (weibUnits D).A β := by rw [rate_scaleAt b0 (div_pos t0 b0), mul_div_cancel₀ _ b0.ne']
  exact ⟨(_, β), (peak_zero h a0 b0 t3).mpr ⟨z, e2⟩, t3.trans_eq (hazard_at h a0 b0 e2).symm⟩

end Surpyval.CountingPeaksRightEnd

#print axioms Surpyval.CountingPeaksRightEnd.ridge_rises
#print axioms Surpyval.CountingPeaksRightEnd.slope_down
#print axioms Surpyval.CountingPeaksRightEnd.one_peak
