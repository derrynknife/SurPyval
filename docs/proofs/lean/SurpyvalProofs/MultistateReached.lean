import SurpyvalProofs.MultistateTwoWay

/-!
# Units seen only because they reached a state in time

Theorem 18 of `docs/proofs/multistate.rst`. Every time is known. `H` are the ways (moves) and `src h` the state that `h` leaves; `D h` is the weight of
the moves by `h`, and `T r` the time that the units spent in the state `r`, both with their weights. A unit `i` of those that are in the data only because
they reached a state within the time `c i` of their entry had one way alone to it, by the moves `way i 0, way i 1, ...`; its likelihood is divided by the
chance of that, `reached`.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateReached

variable {S H ρ : Type*} [Fintype S] [DecidableEq S] [Fintype H] [DecidableEq H] [Fintype ρ]

/-- The total rate out of a state. -/
noncomputable def leave (src : H → S) (q : H → ℝ) (r : S) : ℝ := ∑ h, if src h = r then q h else 0

/-- A unit that is in the data only because it went through `m` moves within `c`; `n` is its weight. -/
structure Late (H : Type*) where
  m : ℕ
  way : Fin m → H
  c : ℝ
  n : ℝ

/-- The times in the states on the way that add to at most `c`. -/
def Late.times (u : Late H) : Set (Fin u.m → ℝ) := {x | (∀ j, 0 ≤ x j) ∧ ∑ j, x j ≤ u.c}

/-- The chance to have gone the way within `c`: the density of the time in each state, `q e^{-Λ x}`, integrated over the times that add to at most `c`. -/
noncomputable def Late.reached (u : Late H) (src : H → S) (q : H → ℝ) : ℝ :=
  ∫ x in u.times, ∏ j, q (u.way j) * exp (-(leave src q (src (u.way j)) * x j))

/-- The page's `I(Λ)`. -/
noncomputable def Late.inner (u : Late H) (src : H → S) (q : H → ℝ) : ℝ :=
  ∫ x in u.times, exp (-∑ j, leave src q (src (u.way j)) * x j)

/-- `N_h`: the weight of the units of that kind on whose way `h` is. -/
noncomputable def onWay (u : ρ → Late H) (h : H) : ℝ := ∑ i, (u i).n * ∑ j, if (u i).way j = h then 1 else 0

/-- The likelihood, for rates above 0. -/
noncomputable def lik (src : H → S) (D : H → ℝ) (T : S → ℝ) (u : ρ → Late H) (q : H → ℝ) : ℝ :=
  (∏ h, q h ^ D h) * exp (-∑ r, leave src q r * T r) / ∏ i, (u i).reached src q ^ (u i).n

/-- The same with the rates of the moves on the way, which the unit made, cancelled: it has a meaning for rates of 0. -/
noncomputable def likC (src : H → S) (D : H → ℝ) (T : S → ℝ) (u : ρ → Late H) (q : H → ℝ) : ℝ :=
  (∏ h, q h ^ (D h - onWay u h)) * exp (-∑ r, leave src q r * T r) / ∏ i, (u i).inner src q ^ (u i).n

lemma leave_nonneg {src : H → S} {q : H → ℝ} (hq : ∀ h, 0 ≤ q h) (r : S) : 0 ≤ leave src q r :=
  Finset.sum_nonneg fun h _ => by split_ifs; exacts [hq h, le_rfl]

lemma leave_line (src : H → S) (q q' : H → ℝ) (a b : ℝ) (r : S) :
    leave src (fun h => a * q h + b * q' h) r = a * leave src q r + b * leave src q' r := by
  unfold leave
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun h _ => by split_ifs <;> ring

lemma times_compact (u : Late H) : IsCompact u.times := by
  have h1 : IsCompact (Set.pi univ fun _ : Fin u.m => Icc (0 : ℝ) u.c) := isCompact_univ_pi fun _ => isCompact_Icc
  refine h1.of_isClosed_subset ?_ fun x hx j _ => ⟨hx.1 j, ?_⟩
  · have e : u.times = (⋂ j, {x : Fin u.m → ℝ | 0 ≤ x j}) ∩ {x | ∑ j, x j ≤ u.c} := by ext x; simp [Late.times]
    rw [e]
    exact (isClosed_iInter fun j => isClosed_le continuous_const (by fun_prop)).inter (isClosed_le (by fun_prop) continuous_const)
  · exact (Finset.single_le_sum (fun j _ => hx.1 j) (Finset.mem_univ j)).trans hx.2

lemma inner_integrable (u : Late H) (src : H → S) (q : H → ℝ) :
    IntegrableOn (fun x : Fin u.m → ℝ => exp (-∑ j, leave src q (src (u.way j)) * x j)) u.times :=
  (by fun_prop : Continuous fun x : Fin u.m → ℝ => exp (-∑ j, leave src q (src (u.way j)) * x j)).continuousOn.integrableOn_compact
    (times_compact u)

/-- On a small cube the function under the integral is at least `e^{-η ∑ Λ}`. -/
lemma inner_ge (u : Late H) (src : H → S) {q : H → ℝ} (hq : ∀ h, 0 ≤ q h) {η : ℝ} (hη : 0 < η) (hm : u.m * η ≤ u.c) :
    η ^ u.m * exp (-(η * ∑ j, leave src q (src (u.way j)))) ≤ u.inner src q := by
  set cube : Set (Fin u.m → ℝ) := Set.pi univ fun _ => Icc 0 η
  have hsub : cube ⊆ u.times := fun x hx => ⟨fun j => (hx j (mem_univ j)).1, by
    refine (Finset.sum_le_sum fun j _ => (hx j (mem_univ j)).2).trans ?_
    simpa using hm⟩
  have hcube : MeasurableSet cube := MeasurableSet.univ_pi fun _ => measurableSet_Icc
  have hvol : (volume cube).toReal = η ^ u.m := by
    rw [volume_pi_pi]; simp [hη.le]
  have hcomp : IsCompact cube := isCompact_univ_pi fun _ => isCompact_Icc
  calc η ^ u.m * exp (-(η * ∑ j, leave src q (src (u.way j))))
      = ∫ _ in cube, exp (-(η * ∑ j, leave src q (src (u.way j)))) := by
        rw [setIntegral_const, smul_eq_mul, Measure.real, hvol]
    _ ≤ ∫ x in cube, exp (-∑ j, leave src q (src (u.way j)) * x j) := by
        refine setIntegral_mono_on (integrableOn_const hcomp.measure_lt_top.ne) ((inner_integrable u src q).mono_set hsub) hcube
          fun x hx => exp_le_exp.mpr (neg_le_neg ?_)
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun j _ => by
          rw [mul_comm η]; exact mul_le_mul_of_nonneg_left (hx j (mem_univ j)).2 (leave_nonneg hq _)
    _ ≤ u.inner src q := setIntegral_mono_set (inner_integrable u src q) (Eventually.of_forall fun _ => (exp_pos _).le)
        (Eventually.of_forall hsub)

lemma inner_pos (u : Late H) (hc : 0 < u.c) (src : H → S) {q : H → ℝ} (hq : ∀ h, 0 ≤ q h) : 0 < u.inner src q := by
  have hη : 0 < u.c / (u.m + 1) := by positivity
  refine lt_of_lt_of_le (by positivity) (inner_ge u src hq hη ?_)
  rw [mul_div_assoc', div_le_iff₀ (by positivity)]
  nlinarith

lemma reached_eq (u : Late H) (src : H → S) (q : H → ℝ) : u.reached src q = (∏ j, q (u.way j)) * u.inner src q := by
  rw [Late.reached, Late.inner, ← integral_const_mul]
  congr 1; ext x
  rw [Finset.prod_mul_distrib, ← exp_sum, Finset.sum_neg_distrib]

/-- For rates above 0 the two are the same. -/
lemma lik_eq (src : H → S) (D : H → ℝ) (T : S → ℝ) {u : ρ → Late H} (hc : ∀ i, 0 < (u i).c) {q : H → ℝ} (hq : ∀ h, 0 < q h) :
    lik src D T u q = likC src D T u q := by
  have h1 : ∏ i, (u i).reached src q ^ (u i).n = (∏ h, q h ^ onWay u h) * ∏ i, (u i).inner src q ^ (u i).n := by
    have h2 : ∀ i, (∏ j, q ((u i).way j)) ^ (u i).n = ∏ h, q h ^ ((u i).n * ∑ j, if (u i).way j = h then (1 : ℝ) else 0) := fun i => by
      have h3 : ∏ j, q ((u i).way j) = ∏ h, q h ^ (∑ j, if (u i).way j = h then (1 : ℝ) else 0) := by
        simp_rw [fun h => rpow_sum_of_pos (hq h) (fun j => if (u i).way j = h then (1 : ℝ) else 0) Finset.univ]
        rw [Finset.prod_comm]
        refine Finset.prod_congr rfl fun j _ => ?_
        rw [Finset.prod_eq_single ((u i).way j) (fun h _ hne => by simp [Ne.symm hne]) (fun h => absurd (Finset.mem_univ _) h)]
        simp
      rw [h3, ← finsetProd_rpow _ _ fun h _ => rpow_nonneg (hq h).le _]
      exact Finset.prod_congr rfl fun h _ => by rw [← rpow_mul (hq h).le, mul_comm]
    have h4 : ∏ h, q h ^ onWay u h = ∏ i, (∏ j, q ((u i).way j)) ^ (u i).n := by
      simp_rw [h2, onWay, fun h => rpow_sum_of_pos (hq h) (fun i => (u i).n * ∑ j, if (u i).way j = h then (1 : ℝ) else 0) Finset.univ]
      rw [Finset.prod_comm]
    rw [h4, ← Finset.prod_mul_distrib]
    exact Finset.prod_congr rfl fun i _ => by
      rw [reached_eq, mul_rpow (Finset.prod_nonneg fun j _ => (hq _).le) (inner_pos (u i) (hc i) src fun h => (hq h).le).le]
  have h5 : ∏ h, q h ^ (D h - onWay u h) = (∏ h, q h ^ D h) / ∏ h, q h ^ onWay u h := by
    rw [← Finset.prod_div_distrib]
    exact Finset.prod_congr rfl fun h _ => rpow_sub (hq h) _ _
  have h6 : ∏ h, q h ^ onWay u h ≠ 0 := (Finset.prod_pos fun h _ => rpow_pos_of_pos (hq h) _).ne'
  rw [lik, likC, h1, h5]
  field_simp

/-- `I` is log-convex (Hölder's inequality). -/
lemma inner_convex (u : Late H) (hc : 0 < u.c) (src : H → S) {q q' : H → ℝ} (hq : ∀ h, 0 ≤ q h) (hq' : ∀ h, 0 ≤ q' h) {a b : ℝ}
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) :
    u.inner src (fun h => a * q h + b * q' h) ≤ u.inner src q ^ a * u.inner src q' ^ b := by
  have hI := inner_pos u hc src hq
  have hI' := inner_pos u hc src hq'
  set I := u.inner src q
  set I' := u.inner src q'
  have hP : 0 < I ^ a * I' ^ b := mul_pos (rpow_pos_of_pos hI _) (rpow_pos_of_pos hI' _)
  have hpt : ∀ x : Fin u.m → ℝ, exp (-∑ j, leave src (fun h => a * q h + b * q' h) (src (u.way j)) * x j) / (I ^ a * I' ^ b)
      ≤ a * (exp (-∑ j, leave src q (src (u.way j)) * x j) / I) + b * (exp (-∑ j, leave src q' (src (u.way j)) * x j) / I') := fun x => by
    have h1 := geom_mean_le_arith_mean2_weighted ha hb (div_pos (exp_pos (-∑ j, leave src q (src (u.way j)) * x j)) hI).le
      (div_pos (exp_pos (-∑ j, leave src q' (src (u.way j)) * x j)) hI').le hab
    refine le_trans (le_of_eq ?_) h1
    rw [div_rpow (exp_pos _).le hI.le, div_rpow (exp_pos _).le hI'.le, div_mul_div_comm, ← exp_mul, ← exp_mul, ← exp_add]
    congr 2
    simp_rw [leave_line]
    rw [neg_mul, neg_mul, ← neg_add, Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by ring
  have hint : (∫ x in u.times, exp (-∑ j, leave src (fun h => a * q h + b * q' h) (src (u.way j)) * x j) / (I ^ a * I' ^ b)) ≤ 1 := by
    have i1 := ((inner_integrable u src q).div_const I).const_mul a
    have i2 := ((inner_integrable u src q').div_const I').const_mul b
    refine (integral_mono ((inner_integrable u src _).div_const _) (i1.add i2) hpt).trans (le_of_eq ?_)
    simp only [Pi.add_apply]
    rw [integral_add i1 i2, integral_const_mul, integral_const_mul, integral_div, integral_div]
    change a * (I / I) + b * (I' / I') = 1
    rw [div_self hI.ne', div_self hI'.ne', mul_one, mul_one, hab]
  rw [integral_div, div_le_one hP] at hint
  exact hint

/-- What the data of the theorem are: counts and times that go together. -/
structure Data (src : H → S) (D : H → ℝ) (T : S → ℝ) (u : ρ → Late H) : Prop where
  /-- weights and limits above 0 -/
  pos : ∀ i, 0 < (u i).c ∧ 0 < (u i).n
  /-- the units made the moves on their way -/
  made : ∀ h, onWay u h ≤ D h
  /-- a time was spent in every state that is left -/
  time : ∀ h, 0 < T (src h)

lemma likC_pos_iff {src : H → S} {D : H → ℝ} {T : S → ℝ} {u : ρ → Late H} (hd : Data src D T u) {q : H → ℝ} (hq : ∀ h, 0 ≤ q h) :
    0 ≤ likC src D T u q ∧ (0 < likC src D T u q ↔ ∀ h, onWay u h < D h → 0 < q h) := by
  have hI : 0 < ∏ i, (u i).inner src q ^ (u i).n := Finset.prod_pos fun i _ => rpow_pos_of_pos (inner_pos (u i) (hd.pos i).1 src hq) _
  have hP : 0 ≤ ∏ h, q h ^ (D h - onWay u h) := Finset.prod_nonneg fun h _ => rpow_nonneg (hq h) _
  refine ⟨div_nonneg (mul_nonneg hP (exp_pos _).le) hI.le, ?_⟩
  rw [likC, div_pos_iff_of_pos_right hI, mul_pos_iff_of_pos_right (exp_pos _)]
  constructor
  · intro h k hk
    refine lt_of_le_of_ne (hq k) fun h0 => h.ne' (Finset.prod_eq_zero (Finset.mem_univ k) ?_)
    rw [← h0, zero_rpow (by linarith)]
  · intro h
    refine Finset.prod_pos fun k _ => ?_
    rcases eq_or_lt_of_le (hd.made k) with hk | hk
    · rw [hk, sub_self, rpow_zero]; exact one_pos
    · exact rpow_pos_of_pos (h k hk) _

/-- **Theorem 18** of multistate.rst: `ℓ` is concave in the rates, those of 0 included: the likelihood between two sets of rates is at least the
weighted geometric mean of those at the two. -/
theorem reached_concave {src : H → S} {D : H → ℝ} {T : S → ℝ} {u : ρ → Late H} (hd : Data src D T u) {q q' : H → ℝ}
    (hq : ∀ h, 0 ≤ q h) (hq' : ∀ h, 0 ≤ q' h) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) :
    likC src D T u q ^ a * likC src D T u q' ^ b ≤ likC src D T u fun h => a * q h + b * q' h := by
  have hm : ∀ h, 0 ≤ a * q h + b * q' h := fun h => add_nonneg (mul_nonneg ha (hq h)) (mul_nonneg hb (hq' h))
  set P : (H → ℝ) → ℝ := fun q => ∏ h, q h ^ (D h - onWay u h)
  set E : (H → ℝ) → ℝ := fun q => exp (-∑ r, leave src q r * T r)
  set J : (H → ℝ) → ℝ := fun q => ∏ i, (u i).inner src q ^ (u i).n
  have hP : ∀ q : H → ℝ, (∀ h, 0 ≤ q h) → 0 ≤ P q := fun q hq => Finset.prod_nonneg fun h _ => rpow_nonneg (hq h) _
  have hJ : ∀ q : H → ℝ, (∀ h, 0 ≤ q h) → 0 < J q := fun q hq =>
    Finset.prod_pos fun i _ => rpow_pos_of_pos (inner_pos (u i) (hd.pos i).1 src hq) _
  have h1 : P q ^ a * P q' ^ b ≤ P fun h => a * q h + b * q' h := by
    simp only [P]
    rw [← finsetProd_rpow _ _ fun h _ => rpow_nonneg (hq h) _, ← finsetProd_rpow _ _ fun h _ => rpow_nonneg (hq' h) _,
      ← Finset.prod_mul_distrib]
    exact Finset.prod_le_prod₀ (fun h _ => mul_nonneg (rpow_nonneg (rpow_nonneg (hq h) _) _) (rpow_nonneg (rpow_nonneg (hq' h) _) _))
      fun h _ => MultistateTwoWay.mean_pow (hq h) (hq' h) ha hb hab (sub_nonneg.mpr (hd.made h))
  have h2 : E q ^ a * E q' ^ b = E fun h => a * q h + b * q' h := by
    simp only [E]
    rw [← exp_mul, ← exp_mul, ← exp_add]
    congr 1
    simp_rw [leave_line]
    rw [neg_mul, neg_mul, ← neg_add, Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib]
    congr 1
    exact Finset.sum_congr rfl fun r _ => by ring
  have h3 : J (fun h => a * q h + b * q' h) ≤ J q ^ a * J q' ^ b := by
    have k : ∀ q : H → ℝ, (∀ h, 0 ≤ q h) → ∀ i ∈ Finset.univ, 0 ≤ (u i).inner src q ^ (u i).n := fun q hq i _ =>
      rpow_nonneg (inner_pos (u i) (hd.pos i).1 src hq).le _
    simp only [J]
    rw [← finsetProd_rpow _ _ (k q hq), ← finsetProd_rpow _ _ (k q' hq'), ← Finset.prod_mul_distrib]
    refine Finset.prod_le_prod₀ (k _ hm) fun i _ => ?_
    have p := (inner_pos (u i) (hd.pos i).1 src hq).le
    have p' := (inner_pos (u i) (hd.pos i).1 src hq').le
    refine (rpow_le_rpow (inner_pos (u i) (hd.pos i).1 src hm).le (inner_convex (u i) (hd.pos i).1 src hq hq' ha hb hab)
      (hd.pos i).2.le).trans (le_of_eq ?_)
    rw [mul_rpow (rpow_nonneg p _) (rpow_nonneg p' _), ← rpow_mul p, ← rpow_mul p', ← rpow_mul p, ← rpow_mul p', mul_comm a, mul_comm b]
  have e : ∀ q, likC src D T u q = P q * E q / J q := fun _ => rfl
  rw [e, e, e, div_rpow (mul_nonneg (hP q hq) (exp_pos _).le) (hJ q hq).le,
    div_rpow (mul_nonneg (hP q' hq') (exp_pos _).le) (hJ q' hq').le, div_mul_div_comm]
  refine div_le_div₀ (mul_nonneg (hP _ hm) (exp_pos _).le) ?_ (hJ _ hm) h3
  rw [mul_rpow (hP q hq) (exp_pos _).le, mul_rpow (hP q' hq') (exp_pos _).le, ← h2]
  have h4 := mul_le_mul_of_nonneg_right h1 (mul_pos (rpow_pos_of_pos (exp_pos (-∑ r, leave src q r * T r)) a)
    (rpow_pos_of_pos (exp_pos (-∑ r, leave src q' r * T r)) b)).le
  refine le_trans (le_of_eq ?_) h4
  ring

/-- `x^d e^{-x τ}` is bounded for `x ≥ 0`, and small for large `x`. -/
lemma power_exp {d τ : ℝ} (hd : 0 ≤ d) (hτ : 0 < τ) :
    (∃ B, 0 < B ∧ ∀ x, 0 ≤ x → x ^ d * exp (-(x * τ)) ≤ B) ∧ Tendsto (fun x : ℝ => x ^ d * exp (-(x * τ))) atTop (𝓝 0) := by
  have h1 : Tendsto (fun x : ℝ => x ^ d * exp (-(x * τ))) atTop (𝓝 0) := by
    refine (tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero d τ hτ).congr fun x => ?_
    congr 2; ring
  refine ⟨?_, h1⟩
  obtain ⟨X, hX⟩ := eventually_atTop.mp (h1.eventually (gt_mem_nhds one_pos))
  have hc : Continuous fun x : ℝ => x ^ d * exp (-(x * τ)) := (continuous_rpow_const hd).mul (by fun_prop)
  obtain ⟨m, -, hm⟩ := isCompact_Icc.exists_isMaxOn (⟨0, le_rfl, le_max_right X 0⟩ : (Icc 0 (max X 0)).Nonempty) hc.continuousOn
  refine ⟨max (m ^ d * exp (-(m * τ))) 1, lt_max_of_lt_right one_pos, fun x hx => ?_⟩
  by_cases h : x ≤ max X 0
  · exact (isMaxOn_iff.mp hm x ⟨hx, h⟩).trans (le_max_left _ _)
  · exact (hX x ((le_max_left _ _).trans (not_le.mp h).le)).le.trans (le_max_right _ _)

lemma leave_time (src : H → S) (T : S → ℝ) (q : H → ℝ) : ∑ r, leave src q r * T r = ∑ h, q h * T (src h) := by
  unfold leave
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun h _ => by simp [ite_mul]

lemma likC_continuous {src : H → S} {D : H → ℝ} {T : S → ℝ} {u : ρ → Late H} (hd : Data src D T u) :
    ContinuousOn (likC src D T u) {q | ∀ h, 0 ≤ q h} := by
  have hl : ∀ r, Continuous fun q : H → ℝ => leave src q r := fun r =>
    continuous_finsetSum _ fun h _ => by split_ifs <;> fun_prop
  have hI : ∀ i, Continuous fun q : H → ℝ => (u i).inner src q := fun i => by
    refine continuous_parametric_integral_of_continuous (f := fun (q : H → ℝ) (x : Fin (u i).m → ℝ) =>
      exp (-∑ j, leave src q (src ((u i).way j)) * x j)) ?_ (times_compact (u i))
    have h1 : Continuous fun p : (H → ℝ) × (Fin (u i).m → ℝ) => ∑ j, leave src p.1 (src ((u i).way j)) * p.2 j :=
      continuous_finsetSum _ fun j _ => ((hl _).comp continuous_fst).mul ((continuous_apply j).comp continuous_snd)
    exact continuous_exp.comp h1.neg
  refine ContinuousOn.div (Continuous.continuousOn ?_) (Continuous.continuousOn ?_) fun q hq =>
    (Finset.prod_pos fun i _ => rpow_pos_of_pos (inner_pos (u i) (hd.pos i).1 src hq) _).ne'
  · refine Continuous.mul (continuous_finsetProd _ fun h _ => ?_) (continuous_exp.comp (Continuous.neg
      (continuous_finsetSum _ fun r _ => (hl r).mul continuous_const)))
    exact (continuous_rpow_const (sub_nonneg.mpr (hd.made h))).comp (continuous_apply h)
  · exact continuous_finsetProd _ fun i _ => (continuous_rpow_const (hd.pos i).2.le).comp (hI i)

/-- The likelihood is at most a number times a product, a factor for each rate, of powers and falling exponentials. -/
lemma likC_le {src : H → S} {D : H → ℝ} {T : S → ℝ} {u : ρ → Late H} (hd : Data src D T u) :
    ∃ C, 0 < C ∧ ∀ q : H → ℝ, (∀ h, 0 ≤ q h) →
      likC src D T u q ≤ C * ∏ h, q h ^ (D h - onWay u h) * exp (-(q h * (T (src h) / 2))) := by
  -- a cube so small that its exponential takes away at most half of the time in each state
  set M := ∑ i, (u i).n * (u i).m
  have hM : 0 ≤ M := Finset.sum_nonneg fun i _ => mul_nonneg (hd.pos i).2.le (Nat.cast_nonneg _)
  obtain ⟨η, hη, h1, h2⟩ : ∃ η : ℝ, 0 < η ∧ (∀ i, (u i).m * η ≤ (u i).c) ∧ ∀ h, η * M ≤ T (src h) / 2 := by
    have small : ∀ (k c : ℝ), 0 < c → ∀ᶠ η : ℝ in 𝓝[>] 0, k * η ≤ c := fun k c hc => by
      have h : Tendsto (fun η : ℝ => k * η) (𝓝[>] 0) (𝓝 0) := by
        have : Continuous fun η : ℝ => k * η := by fun_prop
        simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
      exact (h.eventually (gt_mem_nhds hc)).mono fun _ h => h.le
    obtain ⟨η, ⟨h0, h1⟩, h2⟩ := ((eventually_mem_nhdsWithin.and (eventually_all.mpr fun i => small (u i).m (u i).c (hd.pos i).1)).and
      (eventually_all.mpr fun h => small M (T (src h) / 2) (by linarith [hd.time h]))).exists
    exact ⟨η, h0, h1, fun h => by rw [mul_comm]; exact h2 h⟩
  have hC : 0 < ∏ i, (η ^ (u i).m) ^ (u i).n := Finset.prod_pos fun i _ => rpow_pos_of_pos (pow_pos hη _) _
  refine ⟨(∏ i, (η ^ (u i).m) ^ (u i).n)⁻¹, inv_pos.mpr hC, fun q hq => ?_⟩
  set Q := ∑ h, q h
  have hleave : ∀ r, leave src q r ≤ Q := fun r => Finset.sum_le_sum fun h _ => by split_ifs; exacts [le_rfl, hq h]
  have hJ : (∏ i, (η ^ (u i).m) ^ (u i).n) * exp (-(η * M * Q)) ≤ ∏ i, (u i).inner src q ^ (u i).n := by
    have e : exp (-(η * M * Q)) = ∏ i, exp (-(η * ((u i).m * Q))) ^ (u i).n := by
      simp_rw [← exp_mul]
      rw [← exp_sum]
      congr 1
      simp only [M, Finset.mul_sum, Finset.sum_mul, ← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [e, ← Finset.prod_mul_distrib]
    refine Finset.prod_le_prod₀ (fun i _ => by positivity) fun i _ => ?_
    rw [← mul_rpow (pow_pos hη _).le (exp_pos _).le]
    refine rpow_le_rpow (by positivity) (le_trans ?_ (inner_ge (u i) src hq hη (h1 i))) (hd.pos i).2.le
    refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_left ?_ hη.le))) (pow_pos hη _).le
    refine (Finset.sum_le_sum fun j _ => hleave (src ((u i).way j))).trans (le_of_eq ?_)
    simp
  have hP : 0 ≤ ∏ h, q h ^ (D h - onWay u h) := Finset.prod_nonneg fun h _ => rpow_nonneg (hq h) _
  have hpos : 0 < (∏ i, (η ^ (u i).m) ^ (u i).n) * exp (-(η * M * Q)) := mul_pos hC (exp_pos _)
  refine (div_le_div_of_nonneg_left (mul_nonneg hP (exp_pos _).le) hpos hJ).trans ?_
  rw [leave_time, Finset.prod_mul_distrib, ← exp_sum]
  have e2 : (∏ h, q h ^ (D h - onWay u h)) * exp (-∑ h, q h * T (src h)) / ((∏ i, (η ^ (u i).m) ^ (u i).n) * exp (-(η * M * Q)))
      = (∏ i, (η ^ (u i).m) ^ (u i).n)⁻¹ * ((∏ h, q h ^ (D h - onWay u h)) * exp (-∑ h, q h * T (src h) + η * M * Q)) := by
    rw [exp_add, exp_neg (η * M * Q)]
    have := (exp_pos (η * M * Q)).ne'
    field_simp
  rw [e2]
  refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) hP) (inv_pos.mpr hC).le
  simp only [Q, Finset.mul_sum]
  rw [← Finset.sum_neg_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun h _ => by nlinarith [mul_le_mul_of_nonneg_right (h2 h) (hq h)]

/-- Best rates, of which some can be 0. -/
def IsBest (src : H → S) (D : H → ℝ) (T : S → ℝ) (u : ρ → Late H) (q : H → ℝ) : Prop :=
  (∀ h, 0 ≤ q h) ∧ ∀ q', (∀ h, 0 ≤ q' h) → likC src D T u q' ≤ likC src D T u q

/-- **Theorem 18** of multistate.rst: there is a best answer if rates of 0 are allowed. -/
theorem reached_best_exists {src : H → S} {D : H → ℝ} {T : S → ℝ} {u : ρ → Late H} (hd : Data src D T u) :
    ∃ q, IsBest src D T u q := by
  obtain ⟨C, hC, hle⟩ := likC_le hd
  have h1 : 0 < likC src D T u fun _ => 1 := (likC_pos_iff hd fun _ => zero_le_one).2.mpr fun _ _ => one_pos
  have hpe := fun h => power_exp (sub_nonneg.mpr (hd.made h)) (by linarith [hd.time h] : 0 < T (src h) / 2)
  choose B hB0 hB using fun h => (hpe h).1
  have hPB : 0 < ∏ h, B h := Finset.prod_pos fun h _ => hB0 h
  have hfar : ∀ h, ∃ U, ∀ x, U ≤ x → x ^ (D h - onWay u h) * exp (-(x * (T (src h) / 2)))
      < likC src D T u (fun _ => 1) / (C * ∏ h, B h) * B h := fun h =>
    eventually_atTop.mp ((hpe h).2.eventually (gt_mem_nhds (mul_pos (div_pos h1 (mul_pos hC hPB)) (hB0 h))))
  choose U hU using hfar
  have hbound : ∀ q : H → ℝ, (∀ h, 0 ≤ q h) → likC src D T u (fun _ => 1) ≤ likC src D T u q → ∀ h, q h ≤ U h := fun q hq hge h => by
    by_contra hlt
    push Not at hlt
    have h2 := hge.trans (hle q hq)
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ h)] at h2
    have h3 : ∏ k ∈ Finset.univ.erase h, q k ^ (D k - onWay u k) * exp (-(q k * (T (src k) / 2))) ≤ ∏ k ∈ Finset.univ.erase h, B k :=
      Finset.prod_le_prod₀ (fun k _ => mul_nonneg (rpow_nonneg (hq k) _) (exp_pos _).le) fun k _ => hB k (q k) (hq k)
    have h4 := hU h (q h) hlt.le
    have h5 : 0 < ∏ k ∈ Finset.univ.erase h, B k := Finset.prod_pos fun k _ => hB0 k
    have h6 : q h ^ (D h - onWay u h) * exp (-(q h * (T (src h) / 2)))
          * ∏ k ∈ Finset.univ.erase h, q k ^ (D k - onWay u k) * exp (-(q k * (T (src k) / 2)))
        < likC src D T u (fun _ => 1) / (C * ∏ h, B h) * B h * ∏ k ∈ Finset.univ.erase h, B k :=
      lt_of_le_of_lt (mul_le_mul_of_nonneg_left h3 (mul_nonneg (rpow_nonneg (hq h) _) (exp_pos _).le)) (mul_lt_mul_of_pos_right h4 h5)
    rw [mul_assoc (_ / _) (B h), Finset.mul_prod_erase _ B (Finset.mem_univ h)] at h6
    have h7 := mul_lt_mul_of_pos_left h6 hC
    have h8 : C * (likC src D T u (fun _ => 1) / (C * ∏ h, B h) * ∏ h, B h) = likC src D T u fun _ => 1 := by field_simp
    rw [h8] at h7
    linarith
  have hcomp : IsCompact (Set.pi univ fun h => Icc (0 : ℝ) (max (U h) 1)) := isCompact_univ_pi fun _ => isCompact_Icc
  have hmem : (fun _ => (1 : ℝ)) ∈ Set.pi univ fun h => Icc (0 : ℝ) (max (U h) 1) := fun h _ => ⟨zero_le_one, le_max_right _ _⟩
  obtain ⟨q, hq, hmax⟩ := hcomp.exists_isMaxOn ⟨_, hmem⟩ ((likC_continuous hd).mono fun q hq h => (hq h (mem_univ h)).1)
  refine ⟨q, fun h => (hq h (mem_univ h)).1, fun q' hq' => ?_⟩
  by_cases h : likC src D T u (fun _ => 1) ≤ likC src D T u q'
  · exact isMaxOn_iff.mp hmax q' fun k _ => ⟨hq' k, (hbound q' hq' h k).trans (le_max_left _ _)⟩
  · exact (not_le.mp h).le.trans (isMaxOn_iff.mp hmax _ hmem)

/-- **Theorem 18** of multistate.rst: if `D_h > N_h` for every way `h`, the best answer is the only one, and has no rate of 0. -/
theorem reached_only_best {src : H → S} {D : H → ℝ} {T : S → ℝ} {u : ρ → Late H} (hd : Data src D T u)
    (hmore : ∀ h, onWay u h < D h) {q : H → ℝ} (hb : IsBest src D T u q) :
    (∀ h, 0 < q h) ∧ ∀ q', IsBest src D T u q' → q' = q := by
  have h1 : 0 < likC src D T u fun _ => 1 := (likC_pos_iff hd fun _ => zero_le_one).2.mpr fun _ _ => one_pos
  have pos : ∀ q, IsBest src D T u q → ∀ h, 0 < q h := fun q hb h =>
    (likC_pos_iff hd hb.1).2.mp (lt_of_lt_of_le h1 (hb.2 _ fun _ => zero_le_one)) h (hmore h)
  refine ⟨pos q hb, fun q' hb' => ?_⟩
  by_contra hne
  obtain ⟨k, hk⟩ := Function.ne_iff.mp hne
  have hq := pos q hb
  have hq' := pos q' hb'
  have heq : likC src D T u q' = likC src D T u q := le_antisymm (hb.2 _ hb'.1) (hb'.2 _ hb.1)
  -- the rates halfway between: as `reached_concave`, with one factor strictly higher
  set m : H → ℝ := fun h => 1 / 2 * q h + 1 / 2 * q' h
  have hm : ∀ h, 0 < m h := fun h => by have := hq h; have := hq' h; positivity
  -- the counts changed so that the way `k` has none beyond those on the way
  set D' : H → ℝ := Function.update D k (onWay u k)
  have hd' : Data src D' T u := ⟨hd.pos, fun h => by
    by_cases hh : h = k
    · subst hh; simp [D']
    · simpa [D', hh] using hd.made h, hd.time⟩
  have hsplit : ∀ x : H → ℝ, likC src D T u x = x k ^ (D k - onWay u k) * likC src D' T u x := fun x => by
    unfold likC
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ k), ← Finset.mul_prod_erase _ (fun h => x h ^ (D' h - onWay u h)) (Finset.mem_univ k)]
    have e1 : x k ^ (D' k - onWay u k) = 1 := by simp [D']
    have e2 : ∏ h ∈ Finset.univ.erase k, x h ^ (D' h - onWay u h) = ∏ h ∈ Finset.univ.erase k, x h ^ (D h - onWay u h) :=
      Finset.prod_congr rfl fun h hh => by simp [D', Finset.ne_of_mem_erase hh]
    rw [e1, e2]; ring
  have hc := reached_concave hd' hb.1 hb'.1 (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
  have h2 : (q k ^ (D k - onWay u k)) ^ (1 / 2 : ℝ) * (q' k ^ (D k - onWay u k)) ^ (1 / 2 : ℝ) < m k ^ (D k - onWay u k) := by
    have hdk : 0 < D k - onWay u k := sub_pos.mpr (hmore k)
    rw [← rpow_mul (hq k).le, ← rpow_mul (hq' k).le, mul_comm (D k - onWay u k), rpow_mul (hq k).le, rpow_mul (hq' k).le,
      ← mul_rpow (rpow_nonneg (hq k).le _) (rpow_nonneg (hq' k).le _)]
    refine rpow_lt_rpow (mul_nonneg (rpow_nonneg (hq k).le _) (rpow_nonneg (hq' k).le _)) ?_ hdk
    rw [← sqrt_eq_rpow, ← sqrt_eq_rpow, ← sqrt_mul (hq k).le]
    refine (sqrt_lt' (hm k)).mpr ?_
    have : 0 < (q k - q' k) ^ 2 := by
      have h0 : q k - q' k ≠ 0 := sub_ne_zero.mpr (Ne.symm hk)
      positivity
    simp only [m]; nlinarith
  have p0 : 0 < likC src D' T u q ^ (1 / 2 : ℝ) * likC src D' T u q' ^ (1 / 2 : ℝ) :=
    mul_pos (rpow_pos_of_pos ((likC_pos_iff hd' hb.1).2.mpr fun h _ => hq h) _)
      (rpow_pos_of_pos ((likC_pos_iff hd' hb'.1).2.mpr fun h _ => hq' h) _)
  have h3 : likC src D T u q ^ (1 / 2 : ℝ) * likC src D T u q' ^ (1 / 2 : ℝ) < likC src D T u m := by
    rw [hsplit q, hsplit q', hsplit m, mul_rpow (rpow_nonneg (hq k).le _) (likC_pos_iff hd' hb.1).1,
      mul_rpow (rpow_nonneg (hq' k).le _) (likC_pos_iff hd' hb'.1).1]
    calc _ = ((q k ^ (D k - onWay u k)) ^ (1 / 2 : ℝ) * (q' k ^ (D k - onWay u k)) ^ (1 / 2 : ℝ))
          * (likC src D' T u q ^ (1 / 2 : ℝ) * likC src D' T u q' ^ (1 / 2 : ℝ)) := by ring
      _ < m k ^ (D k - onWay u k) * (likC src D' T u q ^ (1 / 2 : ℝ) * likC src D' T u q' ^ (1 / 2 : ℝ)) :=
        mul_lt_mul_of_pos_right h2 p0
      _ ≤ _ := mul_le_mul_of_nonneg_left hc (rpow_nonneg (hm k).le _)
  have hLq : 0 < likC src D T u q := (likC_pos_iff hd hb.1).2.mpr fun h _ => hq h
  rw [heq, ← rpow_add hLq] at h3
  norm_num at h3
  exact absurd (hb.2 m fun h => (hm h).le) (not_le.mpr h3)

end Surpyval.MultistateReached

#print axioms Surpyval.MultistateReached.reached_concave
#print axioms Surpyval.MultistateReached.reached_best_exists
#print axioms Surpyval.MultistateReached.reached_only_best
