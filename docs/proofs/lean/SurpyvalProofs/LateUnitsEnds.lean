import SurpyvalProofs.LateUnits
import SurpyvalProofs.LateEnds

/-!
# Two ends for the search, for units on a line

Lemma 2 of `docs/proofs/weibull_direct_late.rst` for the units of `LateUnits.lean`, and so for a Gumbel, a GumbelLEV and a Gompertz: a shape `c` that is not below the root (`upper_end`) and one `b` that is not above it (`lower_end_start`, `lower_end_page`). `g` is any number: the mean time of the failures, or, for a
falling Gompertz, that with the other sign, with the time turned round. With no unit from the start the lower end `4 |F 0| / R ^ 2` is `root_within_pos` in `LateMeasureExists.lean`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.LateUnits

open LateMeasure

/-- What a unit adds to the sum that has the sign of `F`. -/
noncomputable def Watchee.adds (g b : ℝ) (u : Watchee) : ℝ := psiOf (b * (u.t - g)) - match u.a with
  | none => 0
  | some a => psiOf (b * (a - g))

open Classical in
/-- The number of units that were watched for some time. -/
noncomputable def seenAll (units : List Watchee) : ℝ := (units.map fun u => if u.Seen then u.n else 0).sum

open Classical in
/-- Those of them that end at `L`. -/
noncomputable def seenAt (units : List Watchee) (L : ℝ) : ℝ := (units.map fun u => if u.Seen ∧ u.t = L then u.n else 0).sum

/-- Those from the start. -/
noncomputable def seenStart (units : List Watchee) : ℝ := (units.map fun u => if u.a = none then u.n else 0).sum

/-- An integral of `(x - g) exp (b x)`. -/
noncomputable def grow (g b x : ℝ) : ℝ := exp (b * g) / b ^ 2 * psiOf (b * (x - g))

lemma grow_deriv (g : ℝ) {b : ℝ} (hb : 0 < b) (x : ℝ) : HasDerivAt (grow g b) ((x - g) * exp (b * x)) x := by
  have d : HasDerivAt (fun x : ℝ => b * (x - g)) b x := by simpa using ((hasDerivAt_id x).sub_const g).const_mul b
  refine (((hasDeriv_psiOf (b * (x - g))).comp x d).const_mul (exp (b * g) / b ^ 2)).congr_deriv ?_
  rw [show b * x = b * g + b * (x - g) by ring, exp_add]; field_simp

lemma grow_start (g : ℝ) {b : ℝ} (hb : 0 < b) : Tendsto (grow g b) atBot (𝓝 0) := by
  have h1 := (power_exp_far hb (g + 1 / b) 1).const_mul (-(1 / b))
  rw [mul_zero] at h1
  refine h1.congr fun x => ?_
  unfold grow psiOf
  rw [pow_one, show b * x = b * g + b * (x - g) by ring, exp_add]; field_simp; ring

/-- One unit. -/
lemma unit_moment (g : ℝ) {b : ℝ} (hb : 0 < b) {u : Watchee} (hu : u.Legal) :
    IntegrableOn (fun x => (x - g) * exp (b * x)) u.stretch ∧ ∫ x in u.stretch, (x - g) * exp (b * x) = exp (b * g) / b ^ 2 * u.adds g b := by
  have all : ∀ c, IntegrableOn (fun x => (x - g) * exp (b * x)) (Set.Iic c) := fun c => by
    have h0 := integrable_pow (even_all hb c) 0
    have h1 := integrable_pow (even_all hb c) 1
    refine (h1.sub (h0.const_mul g)).congr (Eventually.of_forall fun x => ?_)
    simp only [Pi.sub_apply, pow_one, pow_zero]; ring
  have low : ∀ c, ∫ x in Set.Iic c, (x - g) * exp (b * x) = grow g b c := fun c => by
    have := integral_Iic_of_hasDerivAt_of_tendsto' (fun x _ => grow_deriv g hb x) (all c) (grow_start g hb)
    rw [this, sub_zero]
  unfold Watchee.stretch Watchee.adds
  have hle := hu.2
  split
  · next e =>
    refine ⟨(all _).mono_set Set.Iio_subset_Iic_self, ?_⟩
    rw [← integral_Iic_eq_integral_Iio, low, e]; unfold grow; ring
  · next a e =>
    refine ⟨(all u.t).mono_set fun x hx => hx.2.le, ?_⟩
    rw [← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le (hle a e), ← intervalIntegral.integral_Iic_sub_Iic (all _) (all _), low, low, e]
    unfold grow; ring

/-- `F` has the sign of a sum over the units. -/
lemma units_sign {units : List Watchee} (h : ∀ u ∈ units, u.Legal) (H : Watched (watch units) (Set.Ioi 0)) (g : ℝ) {b : ℝ} (hb : 0 < b) :
    whole (watch units) b * off (watch units) g b = exp (b * g) / b ^ 2 * (units.map fun u => u.n * u.adds g b).sum := by
  rw [← whole_off H g (show b ∈ Set.Ioi 0 from hb)]
  have key : ∀ l : List Watchee, (∀ u ∈ l, u ∈ units) → Integrable (fun x : ℝ => (x - g) * exp (b * x)) (watch l) ∧
      ∫ x, (x - g) * exp (b * x) ∂watch l = exp (b * g) / b ^ 2 * (l.map fun u => u.n * u.adds g b).sum := by
    intro l
    induction l with
    | nil => intro _; simp [watch]
    | cons u l ih =>
      intro hl
      obtain ⟨i1, i2⟩ := ih fun r hr => hl r (List.mem_cons_of_mem _ hr)
      have hu := h u (hl u List.mem_cons_self)
      obtain ⟨j1, j2⟩ := unit_moment g hb hu
      have j1' : Integrable (fun x : ℝ => (x - g) * exp (b * x)) (ENNReal.ofReal u.n • volume.restrict u.stretch) := Integrable.smul_measure j1 ENNReal.ofReal_ne_top
      rw [watch_cons]
      refine ⟨j1'.add_measure i1, ?_⟩
      rw [integral_add_measure j1' i1, i2, integral_smul_measure, j2, ENNReal.toReal_ofReal hu.1.le, List.map_cons, List.sum_cons, smul_eq_mul]; ring
  exact (key units fun _ h => h).2

section

variable {units : List Watchee} (h : ∀ u ∈ units, u.Legal) (H : Watched (watch units) (Set.Ioi 0)) (g : ℝ)

include h H

lemma sign_iff {b : ℝ} (hb : 0 < b) : (0 ≤ (units.map fun u => u.n * u.adds g b).sum → 0 ≤ off (watch units) g b) ∧
    ((units.map fun u => u.n * u.adds g b).sum ≤ 0 → off (watch units) g b ≤ 0) := by
  have p := whole_pos H (show b ∈ Set.Ioi 0 from hb)
  have e := units_sign h H g hb
  have q : 0 < exp (b * g) / b ^ 2 := by positivity
  constructor
  · intro k
    by_contra hn
    have := mul_neg_of_pos_of_neg p (not_le.mp hn)
    have := mul_nonneg q.le k
    linarith
  · intro k
    by_contra hn
    have := mul_pos p (not_le.mp hn)
    have := mul_nonpos_of_nonneg_of_nonpos q.le k
    linarith

omit h H in
lemma adds_unseen {u : Watchee} (hu : u.Legal) (hs : ¬u.Seen) (b : ℝ) : u.adds g b = 0 := by
  unfold Watchee.Seen at hs; push Not at hs
  obtain ⟨a, ha, hle⟩ := hs
  have : u.t = a := le_antisymm hle (hu.2 a ha)
  unfold Watchee.adds; rw [ha, this]; simp

open Classical in
/-- **The upper end.** `L` is a time at which some units end, on the page the last, and `a ≥ 0` is not below any time of entry of these, from `g` on. If `(c M - 1) e^(c M) - (c a - 1) e^(c a)` is at least the number of units over the number of those that end at `L`, with
`M = L - g`, then `F` is not below 0 at `c`: the root is at most `c`. -/
theorem upper_end {L a c : ℝ} (ha : 0 ≤ a) (haL : ∀ u ∈ units, u.t = L → ∀ e, u.a = some e → e < u.t → e - g ≤ a) (hc : 0 < c)
    (h4 : seenAll units ≤ seenAt units L * (psiOf (c * (L - g)) - psiOf (c * a))) : 0 ≤ off (watch units) g c := by
  refine (sign_iff h H g hc).1 ?_
  set D := psiOf (c * (L - g)) - psiOf (c * a)
  have cl : 0 ≤ c * a := mul_nonneg hc.le ha
  have low : (units.map fun u => (if u.Seen ∧ u.t = L then u.n else 0) * D + (if u.Seen then u.n else 0) * -1).sum ≤ (units.map fun u => u.n * u.adds g c).sum := by
    refine List.sum_le_sum fun u hu => ?_
    have hl := h u hu
    by_cases hs : u.Seen
    · rw [ite_eq_left hs]
      -- an entry takes away at most as much as its place allows
      have en : -(1:ℝ) ≤ u.adds g c ∧ (u.t = L → D - 1 ≤ u.adds g c) := by
        unfold Watchee.adds
        split
        · refine ⟨by linarith [psiOf_ge (c * (u.t - g))], fun e => ?_⟩
          rw [e]; have := psiOf_ge (c * a); simp only [D]; linarith
        · next e he =>
          have hlt := hs e he
          have hle : c * (e - g) ≤ c * (u.t - g) := mul_le_mul_of_nonneg_left (by linarith) hc.le
          rcases le_total 0 (c * (e - g)) with h2 | h2
          · refine ⟨by linarith [psiOf_up (mem_Ici.mpr h2) (mem_Ici.mpr (h2.trans hle)) hle], fun e' => ?_⟩
            have := psiOf_up (mem_Ici.mpr h2) (mem_Ici.mpr cl) (mul_le_mul_of_nonneg_left (haL u hu e' e he hlt) hc.le)
            rw [e']; simp only [D]; linarith
          · have k := psiOf_nonpos (show c * (e - g) ≤ 1 by linarith)
            refine ⟨by linarith [psiOf_ge (c * (u.t - g))], fun e' => ?_⟩
            rw [e']; have := psiOf_ge (c * a); simp only [D]; linarith
      by_cases hL' : u.t = L
      · rw [ite_eq_left ⟨hs, hL'⟩]
        have := mul_le_mul_of_nonneg_left (en.2 hL') hl.1.le
        linarith
      · rw [ite_eq_right (fun h => hL' h.2)]
        have := mul_le_mul_of_nonneg_left en.1 hl.1.le
        linarith
    · rw [ite_eq_right hs, ite_eq_right (fun h => hs h.1), adds_unseen g hl hs]; simp
  refine le_trans ?_ low
  rw [List.sum_map_add, List.sum_map_mul_right, List.sum_map_mul_right]
  change 0 ≤ seenAt units L * D + seenAll units * -1
  linarith

open Classical in
/-- **The lower end with units from the start.** If `(b M) ^ 2 e^(b R)` is at most twice the share of the units that were watched from the start, `F` is not above 0 at `b`: the root is at least `b`. -/
theorem lower_end_start {al L b : ℝ} (hw : Between units al L) (g1 : al ≤ g) (g2 : g ≤ L) (hb : 0 < b)
    (hsmall : seenAll units * ((b * (L - g)) ^ 2 * exp (b * (L - al))) ≤ 2 * seenStart units) : off (watch units) g b ≤ 0 := by
  refine (sign_iff h H g hb).2 ?_
  set T := psiOf (b * (L - g)) + 1
  have hv : 0 ≤ b * (L - g) := mul_nonneg hb.le (by linarith)
  have hneg : b * (al - g) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hb.le (by linarith)
  have T0 : 0 ≤ T := by simp only [T]; linarith [psiOf_ge (b * (L - g))]
  have rise : ∀ y z, y ≤ z → z ≤ b * (L - g) → psiOf z - psiOf y ≤ T := fun y z hyz hz => by
    rcases le_total 0 z with h0 | h0
    · have := psiOf_up (mem_Ici.mpr h0) (mem_Ici.mpr hv) hz
      have := psiOf_ge y
      simp only [T]; linarith
    · have down : AntitoneOn psiOf (Set.Iic 0) := antitoneOn_of_deriv_nonpos (convex_Iic 0) (fun v _ => (hasDeriv_psiOf v).continuousAt.continuousWithinAt)
        (fun v _ => (hasDeriv_psiOf v).differentiableAt.differentiableWithinAt) fun v hv => by
          rw [(hasDeriv_psiOf v).deriv]; exact mul_nonpos_of_nonpos_of_nonneg (interior_subset hv) (exp_pos v).le
      linarith [down (mem_Iic.mpr (hyz.trans h0)) (mem_Iic.mpr h0) hyz]
  -- one from the start adds at most `T` less the part below `al`
  have start : ∀ z, b * (al - g) ≤ z → z ≤ b * (L - g) → psiOf z ≤ T - exp (b * (al - g)) := fun z h1 h2 => by
    have k1 := rise (b * (al - g)) z h1 h2
    have k2 : psiOf (b * (al - g)) ≤ -exp (b * (al - g)) := by
      unfold psiOf
      have := mul_le_mul_of_nonneg_right (show b * (al - g) - 1 ≤ -1 by linarith) (exp_pos (b * (al - g))).le
      linarith
    linarith
  have up : (units.map fun u => u.n * u.adds g b).sum ≤ (units.map fun u => (if u.Seen then u.n else 0) * T + (if u.a = none then u.n else 0) * -exp (b * (al - g))).sum := by
    refine List.sum_le_sum fun u hu => ?_
    have hl := h u hu
    by_cases hs : u.Seen
    · obtain ⟨w1, w2, w3⟩ := hw u hu hs
      have z1 : b * (al - g) ≤ b * (u.t - g) := mul_le_mul_of_nonneg_left (by linarith) hb.le
      have z2 : b * (u.t - g) ≤ b * (L - g) := mul_le_mul_of_nonneg_left (by linarith) hb.le
      rw [ite_eq_left hs]
      unfold Watchee.adds
      split
      · next e =>
        rw [ite_eq_left e, sub_zero]
        have := mul_le_mul_of_nonneg_left (start _ z1 z2) hl.1.le
        linarith
      · next e he =>
        rw [ite_eq_right (by rw [he]; simp)]
        have := mul_le_mul_of_nonneg_left (rise (b * (e - g)) (b * (u.t - g)) (mul_le_mul_of_nonneg_left (by linarith [hs e he]) hb.le) z2) hl.1.le
        linarith
    · rw [ite_eq_right hs, adds_unseen g hl hs, ite_eq_right (fun e => hs fun a ha => by rw [e] at ha; exact absurd ha (by simp))]; simp
  refine up.trans ?_
  rw [List.sum_map_add, List.sum_map_mul_right, List.sum_map_mul_right]
  change seenAll units * T + seenStart units * -exp (b * (al - g)) ≤ 0
  have N0 : 0 ≤ seenAll units := List.sum_nonneg fun y hy => by
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hy
    split_ifs; exacts [(h u hu).1.le, le_rfl]
  have t1 := mul_le_mul_of_nonneg_left (psiOf_le hv) N0
  have t4 := mul_le_mul_of_nonneg_right hsmall (exp_pos (b * (al - g))).le
  have e3 : exp (b * (L - g)) = exp (b * (L - al)) * exp (b * (al - g)) := by rw [← exp_add]; ring_nf
  rw [e3] at t1
  simp only [T]
  linarith

/-- The lower end as the page has it: `min (1 / R) (sqrt (2 n0 / (e N)) / M)`. -/
theorem lower_end_page {al L b : ℝ} (hw : Between units al L) (g1 : al ≤ g) (g2 : g < L) (hb : 0 < b) (h1 : b ≤ 1 / (L - al))
    (h2 : b ≤ √(2 * seenStart units / (exp 1 * seenAll units)) / (L - g)) : off (watch units) g b ≤ 0 := by
  have N0 : 0 ≤ seenAll units := List.sum_nonneg fun y hy => by
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hy
    split_ifs; exacts [(h u hu).1.le, le_rfl]
  have S0 : 0 ≤ seenStart units := List.sum_nonneg fun y hy => by
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hy
    split_ifs; exacts [(h u hu).1.le, le_rfl]
  refine lower_end_start h H g hw g1 g2.le hb ?_
  have hR : 0 < L - al := by linarith
  have hM' : 0 < L - g := by linarith
  rw [le_div_iff₀ hR] at h1
  rw [le_div_iff₀ hM'] at h2
  have k1 := exp_le_exp.mpr h1
  have k2 := pow_le_pow_left₀ (mul_pos hb hM').le h2 2
  have p : 0 ≤ 2 * seenStart units / (exp 1 * seenAll units) := by positivity
  rw [sq_sqrt p] at k2
  have k3 := mul_le_mul k2 k1 (exp_pos _).le p
  have k4 := mul_le_mul_of_nonneg_left k3 N0
  refine k4.trans ?_
  rcases N0.eq_or_lt with e | N0
  · rw [← e]; simp; exact S0
  · refine le_of_eq ?_
    have := exp_pos (1:ℝ)
    field_simp

end

end Surpyval.LateUnits

#print axioms Surpyval.LateUnits.upper_end
#print axioms Surpyval.LateUnits.lower_end_start
#print axioms Surpyval.LateUnits.lower_end_page
