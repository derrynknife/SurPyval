import SurpyvalProofs.MultistateRecordsBest

/-!
# A state that is only gone through: what faster rates out of it do to one gap

For Theorem 8 of `docs/proofs/multistate.rst`. The state `r` is left for final states only. With its rates of leaving changed, the chance to be in one of
those a time `t` later changes by what goes through `r` (`through`): a unit that comes to `r` at `v` has left it for `k` by `t` with the chance
`σ_k (1 - e^{-Λ (t - v)})`.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory Matrix intervalIntegral

namespace Surpyval.MultistateVisits

variable {S : Type*} [Fintype S] [DecidableEq S] {may : S → S → Prop} {q q' : S → S → ℝ} {r : S}

/-- The state `r` is left for final states only. -/
def OnlyToFinal (may : S → S → Prop) (r : S) : Prop := ∀ k, may r k → Final may k

lemma reach_final {a b : S} (ha : Final may a) (h : Reach may a b) : b = a := by
  induction h with
  | refl => rfl
  | tail _ h2 ih => subst ih; exact absurd h2 (ha _)

lemma reach_from (hr : OnlyToFinal may r) {b : S} (h : Reach may r b) : b = r ∨ may r b := by
  rcases Relation.ReflTransGen.cases_head h with rfl | ⟨c, h1, h2⟩
  · exact Or.inl rfl
  · right; rw [reach_final (hr c h1) h2]; exact h1

/-- What comes into `r` at the time `s`, from the state `a`. -/
noncomputable def inflow (q : S → S → ℝ) (a r : S) (s : ℝ) : ℝ := ∑ c, if c = r then 0 else chance q s a c * q c r

lemma chance_cont_time (q : S → S → ℝ) (a b : S) : Continuous fun t => chance q t a b :=
  continuous_iff_continuousAt.mpr fun t => (chance_forward q t a b).continuousAt

lemma inflow_continuous (q : S → S → ℝ) (a r : S) : Continuous (inflow q a r) :=
  continuous_finsetSum _ fun c _ => by
    split_ifs
    · exact continuous_const
    · exact (chance_cont_time q a c).mul continuous_const

/-- The same but for the rates out of `r`. -/
def SameBut (r : S) (q q' : S → S → ℝ) : Prop := ∀ c, c ≠ r → q c = q' c

section
variable (hr : OnlyToFinal may r) (hq : Allowed may q) (hq' : Allowed may q') (hs : SameBut r q q')
include hr hq hq' hs

/-- Where a unit cannot come from `r` its chance is the same. -/
lemma chance_same {a d : S} (h1 : d ≠ r) (h2 : ¬may r d) (t : ℝ) : chance q t a d = chance q' t a d := by
  refine chance_congr hq hq' (fun x _ hx => ?_) t
  by_cases hxr : x = r
  · subst hxr; exact absurd (reach_from hr hx) (by push Not; exact ⟨h1, h2⟩)
  · exact hs x hxr

lemma inflow_same (a : S) (s : ℝ) : inflow q a r s = inflow q' a r s := by
  refine Finset.sum_congr rfl fun c _ => ?_
  split_ifs with hc
  · rfl
  · by_cases hm : may c r
    · have h2 : ¬may r c := fun h => hr c h r hm
      rw [chance_same hr hq hq' hs hc h2, hs c hc]
    · rw [hq.2 c r hm, hq'.2 c r hm, mul_zero, mul_zero]

end

/-- What has gone through `r` to `k` by the time `t`. -/
noncomputable def through (q : S → S → ℝ) (a r k : S) (t : ℝ) : ℝ :=
  if leave q r = 0 then 0 else q r k / leave q r * ((if a = r then 1 else 0) + (∫ s in (0 : ℝ)..t, inflow q a r s) - chance q t a r)

lemma through_zero (q : S → S → ℝ) (a r k : S) : through q a r k 0 = 0 := by
  unfold through; split_ifs <;> simp_all [chance_zero]

lemma rate_zero_of_leave (hq : Allowed may q) {k : S} (hk : k ≠ r) (h : leave q r = 0) : q r k = 0 := by
  have := (Finset.sum_eq_zero_iff_of_nonneg fun c _ => by split_ifs; exacts [le_rfl, hq.1 r c]).mp h k (Finset.mem_univ k)
  simpa [hk] using this

lemma through_hasDerivAt (hq : Allowed may q) {k : S} (hk : k ≠ r) (a : S) (t : ℝ) :
    HasDerivAt (through q a r k) (chance q t a r * q r k) t := by
  by_cases h : leave q r = 0
  · have : through q a r k = fun _ => 0 := funext fun t => by unfold through; exact ite_eq_left h
    rw [this, rate_zero_of_leave hq hk h, mul_zero]
    exact hasDerivAt_const t 0
  · have e : through q a r k = fun t => q r k / leave q r * ((if a = r then 1 else 0) + (∫ s in (0 : ℝ)..t, inflow q a r s) - chance q t a r) :=
      funext fun t => by unfold through; exact ite_eq_right h
    rw [e]
    have h1 : HasDerivAt (fun t => ∫ s in (0 : ℝ)..t, inflow q a r s) (inflow q a r t) t :=
      integral_hasDerivAt_right ((inflow_continuous q a r).intervalIntegrable _ _) ((inflow_continuous q a r).stronglyMeasurableAtFilter _ _)
        (inflow_continuous q a r).continuousAt
    refine (((h1.const_add _).sub (chance_forward q t a r)).const_mul _).congr_deriv ?_
    rw [forward_split, ← inflow]
    field_simp; ring

/-- The chance changes by what goes through `r`. -/
lemma chance_change (hr : OnlyToFinal may r) (hq : Allowed may q) (hq' : Allowed may q') (hs : SameBut r q q') {k : S} (hk : may r k) (hkr : k ≠ r)
    (a : S) (t : ℝ) : chance q' t a k - chance q t a k = through q' a r k t - through q a r k t := by
  have hfin := hr k hk
  have hd : ∀ {q : S → S → ℝ}, Allowed may q → ∀ t, ∑ c, chance q t a c * gen q c k
      = chance q t a r * q r k + ∑ c, if c = r ∨ c = k then 0 else chance q t a c * q c k := fun {q} hq t => by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ r), ← Finset.add_sum_erase _ (fun c => if c = r ∨ c = k then 0 else chance q t a c * q c k) (Finset.mem_univ r)]
    simp only [true_or, ite_true, zero_add]
    congr 1
    · simp [gen, hkr.symm]
    · refine Finset.sum_congr rfl fun c hc => ?_
      have hc := Finset.ne_of_mem_erase hc
      by_cases hck : c = k
      · subst hck; simp [gen, leave_final hq hfin]
      · simp [gen, hc, hck]
  have key : ∀ t, HasDerivAt (fun t => chance q' t a k - chance q t a k - (through q' a r k t - through q a r k t)) 0 t := fun t => by
    refine (((chance_forward q' t a k).sub (chance_forward q t a k)).sub ((through_hasDerivAt hq' hkr a t).sub (through_hasDerivAt hq hkr a t))).congr_deriv ?_
    rw [hd hq', hd hq]
    have : ∑ c, (if c = r ∨ c = k then 0 else chance q t a c * q c k) = ∑ c, if c = r ∨ c = k then 0 else chance q' t a c * q' c k := by
      refine Finset.sum_congr rfl fun c _ => ?_
      split_ifs with hc
      · rfl
      · push Not at hc
        by_cases hm : may c k
        · rw [chance_same hr hq hq' hs hc.1 (fun h => hr c h k hm), hs c hc.1]
        · rw [hq.2 c k hm, hq'.2 c k hm, mul_zero, mul_zero]
    rw [this]; ring
  have := is_const_of_deriv_eq_zero (fun t => (key t).differentiableAt) (fun t => (key t).deriv) t 0
  simp only [chance_zero, through_zero, sub_self] at this
  linarith

/-- What has gone through `r`, by the time at which it came there. -/
lemma through_eq (q : S → S → ℝ) (a r k : S) (t : ℝ) (h : leave q r ≠ 0) :
    through q a r k t = (if a = r then 1 else 0) * (q r k / leave q r * (1 - exp (-(leave q r * t))))
      + ∫ s in (0 : ℝ)..t, inflow q a r s * (q r k / leave q r * (1 - exp (-(leave q r * (t - s))))) := by
  set L := leave q r
  have hi := inflow_continuous q a r
  have h1 : exp (L * t) * chance q t a r = (if a = r then 1 else 0) + ∫ s in (0 : ℝ)..t, exp (L * s) * inflow q a r s := by
    have := integral_eq_sub_of_hasDerivAt (a := (0 : ℝ)) (b := t) (fun s _ => lifted q a r s)
      ((show Continuous fun s => exp (L * s) * inflow q a r s by fun_prop).intervalIntegrable _ _)
    simp only [mul_zero, exp_zero, one_mul, chance_zero] at this
    change (∫ s in (0 : ℝ)..t, exp (L * s) * inflow q a r s) = _ at this
    rw [this]; ring
  have h2 : chance q t a r = exp (-(L * t)) * (if a = r then 1 else 0) + ∫ s in (0 : ℝ)..t, inflow q a r s * exp (-(L * (t - s))) := by
    have hinv : exp (-(L * t)) * exp (L * t) = 1 := by rw [← exp_add]; simp
    calc chance q t a r = exp (-(L * t)) * (exp (L * t) * chance q t a r) := by rw [← mul_assoc, hinv, one_mul]
      _ = _ := by
        rw [h1, mul_add, ← intervalIntegral.integral_const_mul]
        congr 1
        refine intervalIntegral.integral_congr fun s _ => ?_
        rw [← mul_assoc, ← exp_add, mul_comm]; congr 2; ring
  have h3 : ∫ s in (0 : ℝ)..t, inflow q a r s * (q r k / L * (1 - exp (-(L * (t - s)))))
      = q r k / L * ((∫ s in (0 : ℝ)..t, inflow q a r s) - ∫ s in (0 : ℝ)..t, inflow q a r s * exp (-(L * (t - s)))) := by
    rw [← intervalIntegral.integral_sub (hi.intervalIntegrable _ _) ((show Continuous fun s => inflow q a r s * exp (-(L * (t - s))) by fun_prop).intervalIntegrable _ _),
      ← intervalIntegral.integral_const_mul]
    exact intervalIntegral.integral_congr fun s _ => by ring
  unfold through
  rw [ite_eq_right h, h2, h3]
  ring

/-- Faster and surer: rates out of `r` by which, whatever time `z` up to `T` is left, more units have gone to each `k`. -/
def Faster (r : S) (may : S → S → Prop) (T : ℝ) (q q' : S → S → ℝ) : Prop :=
  0 < leave q' r ∧ ∀ k, may r k → ∀ z, 0 < z → z ≤ T →
    (if leave q r = 0 then 0 else q r k / leave q r * (1 - exp (-(leave q r * z)))) < q' r k / leave q' r * (1 - exp (-(leave q' r * z)))

/-- With such rates no chance to be in `k` is lower, and it is higher if the unit can have been in `r` before. -/
lemma chance_faster (hr : OnlyToFinal may r) (hq : Allowed may q) (hq' : Allowed may q') (hs : SameBut r q q') {T : ℝ} (hf : Faster r may T q q')
    {k : S} (hk : may r k) (hkr : k ≠ r) {t : ℝ} (ht : 0 < t) (htT : t ≤ T) (a : S) :
    chance q t a k ≤ chance q' t a k ∧ (0 < chance q t a r → chance q t a k < chance q' t a k) := by
  have h' := hf.1.ne'
  set old : ℝ → ℝ := fun z => if leave q r = 0 then 0 else q r k / leave q r * (1 - exp (-(leave q r * z)))
  set new : ℝ → ℝ := fun z => q' r k / leave q' r * (1 - exp (-(leave q' r * z)))
  have hlt : ∀ z, 0 < z → z ≤ T → old z < new z := hf.2 k hk
  have hle : ∀ z, 0 ≤ z → z ≤ T → old z ≤ new z := fun z h0 h1 => by
    rcases h0.eq_or_lt with rfl | h0
    · simp only [old, new]; split_ifs <;> simp
    · exact (hlt z h0 h1).le
  have co : Continuous old := by simp only [old]; split_ifs <;> fun_prop
  have cn : Continuous new := by fun_prop
  have ci := inflow_continuous q a r
  have e1 : through q a r k t = (if a = r then 1 else 0) * old t + ∫ s in (0 : ℝ)..t, inflow q a r s * old (t - s) := by
    by_cases h : leave q r = 0
    · simp only [old, h, ite_true, mul_zero, intervalIntegral.integral_zero, add_zero]
      unfold through; exact ite_eq_left h
    · rw [through_eq q a r k t h]; simp only [old, h, ite_false]
  have e2 : through q' a r k t = (if a = r then 1 else 0) * new t + ∫ s in (0 : ℝ)..t, inflow q a r s * new (t - s) := by
    rw [through_eq q' a r k t h']
    simp only [inflow_same hr hq hq' hs a]; rfl
  have hd := chance_change hr hq hq' hs hk hkr a t
  have hin : ∀ s, 0 ≤ s → 0 ≤ inflow q a r s := fun s hs => inflow_nonneg hq.1 hs a r
  have i1 : ∫ s in (0 : ℝ)..t, inflow q a r s * old (t - s) ≤ ∫ s in (0 : ℝ)..t, inflow q a r s * new (t - s) :=
    intervalIntegral.integral_mono_on ht.le ((show Continuous fun s => inflow q a r s * old (t - s) by fun_prop).intervalIntegrable _ _)
      ((show Continuous fun s => inflow q a r s * new (t - s) by fun_prop).intervalIntegrable _ _)
      fun s hs => mul_le_mul_of_nonneg_left (hle _ (by linarith [hs.2]) (by linarith [hs.1])) (hin s hs.1)
  have i2 : (if a = r then (1 : ℝ) else 0) * old t ≤ (if a = r then 1 else 0) * new t :=
    mul_le_mul_of_nonneg_left (hle t ht.le htT) (by split_ifs <;> norm_num)
  refine ⟨by linarith, fun hpos => ?_⟩
  by_cases har : a = r
  · have : (if a = r then (1 : ℝ) else 0) * old t < (if a = r then 1 else 0) * new t := by
      rw [ite_eq_left har, one_mul, one_mul]; exact hlt t ht htT
    linarith
  · -- something comes into `r` at every time after 0
    have hreach : Relation.ReflTransGen (fun x y => 0 < q x y) a r := by
      by_contra hc
      have := chance_not_reach (may := fun x y => 0 < q x y) ⟨hq.1, fun x y h => le_antisymm (not_lt.mp h) (hq.1 x y)⟩ hc t
      linarith
    obtain ⟨c, h1, h2⟩ := (Relation.ReflTransGen.cases_tail hreach).resolve_left fun h => har h.symm
    have hcr : c ≠ r := fun h => by
      subst h
      have := hq.2 c c
      by_cases hm : may c c
      · exact hr c hm c hm
      · linarith [this hm]
    have hinp : ∀ s, 0 < s → 0 < inflow q a r s := fun s hs =>
      Finset.sum_pos' (fun d _ => by split_ifs; exacts [le_rfl, mul_nonneg (chance_nonneg hq.1 hs.le a d) (hq.1 d r)])
        ⟨c, Finset.mem_univ c, by rw [ite_eq_right hcr]; exact mul_pos (chance_pos hq.1 (fun _ _ h => h) hs h1) h2⟩
    have i3 : ∫ s in (0 : ℝ)..t, inflow q a r s * old (t - s) < ∫ s in (0 : ℝ)..t, inflow q a r s * new (t - s) := by
      refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt ht
        (show Continuous fun s => inflow q a r s * old (t - s) by fun_prop).continuousOn
        (show Continuous fun s => inflow q a r s * new (t - s) by fun_prop).continuousOn
        (fun s hs => mul_le_mul_of_nonneg_left (hle _ (by linarith [hs.2]) (by linarith [hs.1])) (hin s hs.1.le)) ⟨t / 2, ⟨by linarith, by linarith⟩, ?_⟩
      exact mul_lt_mul_of_pos_left (hlt _ (by linarith) (by linarith)) (hinp _ (by linarith))
    linarith

/-- There are faster rates out of `r`, for any that there are now. -/
lemma exists_faster (hq : Allowed may q) (hex : ∃ k, may r k) (hrr : ¬may r r) (T : ℝ) : ∃ q', Allowed may q' ∧ SameBut r q q' ∧ Faster r may T q q' := by
  classical
  obtain ⟨k₀, hk₀⟩ := hex
  set Λ := leave q r
  have hΛ : 0 ≤ Λ := leave_nonneg hq.1 r
  set m : ℝ := ∑ k, if may r k then 1 else 0
  have hm : 0 < m := Finset.sum_pos' (fun k _ => by split_ifs <;> norm_num) ⟨k₀, Finset.mem_univ _, by rw [ite_eq_left hk₀]; norm_num⟩
  -- shares `g k` above 0 for all that are allowed, that add to 1, and a total rate `x`
  have build : ∀ (g : S → ℝ) (x : ℝ), 0 < x → (∀ k, 0 ≤ g k) → (∀ k, ¬may r k → g k = 0) → ∑ k, g k = 1 →
      ∃ q', Allowed may q' ∧ SameBut r q q' ∧ leave q' r = x ∧ ∀ k, may r k → q' r k / leave q' r = g k := fun g x hx h0 h1 h2 => by
    refine ⟨fun a b => if a = r then x * g b else q a b, ⟨fun a b => ?_, fun a b h => ?_⟩, fun c hc => ?_, ?_⟩
    · dsimp only; split_ifs; exacts [mul_nonneg hx.le (h0 b), hq.1 a b]
    · dsimp only; split_ifs with ha
      · subst ha; rw [h1 b h, mul_zero]
      · exact hq.2 a b h
    · funext b; exact (ite_eq_right hc).symm
    · have e : leave (fun a b => if a = r then x * g b else q a b) r = x := by
        unfold leave
        have : ∀ c, (if c = r then 0 else if r = r then x * g c else q r c) = x * g c := fun c => by
          split_ifs with h
          · subst h; rw [h1 c hrr, mul_zero]
          · rfl
          · exact absurd rfl ‹_›
        rw [Finset.sum_congr rfl fun c _ => this c, ← Finset.mul_sum, h2, mul_one]
      exact ⟨e, fun k _ => by rw [e]; simp only [ite_true]; field_simp⟩
  by_cases h0 : Λ = 0
  · obtain ⟨q', h1, h2, h3, h4⟩ := build (fun k => (if may r k then 1 else 0) / m) 1 one_pos (fun k => by split_ifs <;> positivity)
      (fun k h => by simp [h]) (by rw [← Finset.sum_div]; exact div_self hm.ne')
    refine ⟨q', h1, h2, by rw [h3]; exact one_pos, fun k hk z hz _ => ?_⟩
    rw [ite_eq_left h0, h4 k hk, h3, ite_eq_left hk]
    refine mul_pos (by positivity) ?_
    rw [sub_pos, exp_lt_one_iff]; linarith
  · have hΛ' : 0 < Λ := lt_of_le_of_ne hΛ (Ne.symm h0)
    set d := exp (-(Λ * T))
    have hd : 0 < d := exp_pos _
    set ε := d / (1 + d)
    have hε : 0 < ε := by positivity
    have hε1 : ε < 1 := by rw [div_lt_one (by positivity)]; linarith
    have hself : q r r = 0 := hq.2 r r hrr
    have hsum : ∑ k, q r k = Λ := Finset.sum_congr rfl fun k _ => by split_ifs with h; exacts [by rw [h, hself], rfl]
    obtain ⟨q', h1, h2, h3, h4⟩ := build (fun k => (1 - ε) * (q r k / Λ) + ε * ((if may r k then 1 else 0) / m)) (2 * Λ) (by positivity)
      (fun k => add_nonneg (mul_nonneg (by linarith) (div_nonneg (hq.1 r k) hΛ)) (mul_nonneg hε.le (by split_ifs <;> positivity)))
      (fun k h => by simp [h, hq.2 r k h])
      (by rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.sum_div, ← Finset.sum_div, hsum, div_self h0, div_self hm.ne']; ring)
    refine ⟨q', h1, h2, by rw [h3]; positivity, fun k hk z hz hzT => ?_⟩
    rw [ite_eq_right h0, h4 k hk, h3, ite_eq_left hk]
    set w := exp (-(Λ * z))
    have hw : d ≤ w := exp_le_exp.mpr (by nlinarith)
    have hw1 : w < 1 := exp_lt_one_iff.mpr (by nlinarith)
    have e : exp (-(2 * Λ * z)) = w * w := by simp only [w]; rw [← exp_add]; congr 1; ring
    rw [e]
    have hσ : 0 ≤ q r k / Λ := div_nonneg (hq.1 r k) hΛ
    have h5 : 1 ≤ (1 - ε) * (1 + w) := by
      have : 1 - ε = 1 / (1 + d) := by simp only [ε]; field_simp; ring
      rw [this, one_div_mul_eq_div, le_div_iff₀ (by positivity)]; linarith
    have h6 : (1 : ℝ) - w * w = (1 - w) * (1 + w) := by ring
    rw [h6]
    have h7 : 0 < ε * (1 / m) * ((1 - w) * (1 + w)) := mul_pos (by positivity) (mul_pos (by linarith) (by linarith [exp_pos (-(Λ * z))]))
    have h8 := mul_le_mul_of_nonneg_left h5 (mul_nonneg hσ (by linarith : (0 : ℝ) ≤ 1 - w))
    nlinarith

end Surpyval.MultistateVisits
