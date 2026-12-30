import SurpyvalProofs.TwoGroups

/-!
# Units seen only because they failed: when two Weibulls are equally the best

Theorem 2 of `docs/proofs/equal_peaks.rst`. Group A is watched from new and looked at once, at the age `y`.
Group B is units that are known only because they had failed by the age `t`; some of them had failed by the
age `x`, sooner than `t`, and some had not.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## Two numbers that climb -/

lemma exp_sub_one_pos' {z : ℝ} (hz : 0 < z) : 0 < exp z - 1 := sub_pos.mpr (one_lt_exp_iff.mpr hz)

/-- `(e^z - 1) / z` climbs. -/
lemma expRatio_lt {v w : ℝ} (hv : 0 < v) (hvw : v < w) : (exp v - 1) / v < (exp w - 1) / w := by
  have h := strictConvexOn_exp.secant_strict_mono (a := 0) (x := v) (y := w) (mem_univ _) (mem_univ _)
    (mem_univ _) hv.ne' (hv.trans hvw).ne' hvw
  simpa using h

/-- `z / (1 - e^(-z))` climbs. -/
lemma decayRatio_lt {v w : ℝ} (hv : 0 < v) (hvw : v < w) :
    v * exp v / (exp v - 1) < w * exp w / (exp w - 1) := by
  have hw := hv.trans hvw
  have h1 := exp_sub_one_pos' hv
  have h2 := exp_sub_one_pos' hw
  have h := strictConvexOn_exp.secant_strict_mono (a := 0) (x := -w) (y := -v) (mem_univ _) (mem_univ _)
    (mem_univ _) (by linarith) (by linarith) (by linarith)
  simp only [exp_zero, sub_zero] at h
  have e : ∀ z : ℝ, 0 < z → (exp (-z) - 1) / -z = (z * exp z / (exp z - 1))⁻¹ := by
    intro z hz
    have := (exp_sub_one_pos' hz).ne'
    have h3 := (exp_pos z).ne'
    rw [exp_neg]; field_simp; ring
  rw [e w hw, e v hv] at h
  exact (inv_lt_inv₀ (by positivity) (by positivity)).mp h

lemma one_lt_decayRatio {v : ℝ} (hv : 0 < v) : 1 < v * exp v / (exp v - 1) := by
  have h1 := exp_sub_one_pos' hv
  rw [lt_div_iff₀ h1]
  have h2 := add_one_lt_exp (show -v ≠ 0 by linarith)
  have h3 : exp (-v) * exp v = 1 := by rw [← exp_add]; simp
  nlinarith [exp_pos v]

/-! ## The Weibulls that give group B its share

`v` is the hazard at `x` and `farHazard p v` the hazard at `t` that goes with it, when the share `p` of the units that failed by `t` had failed by `x`. -/

section Far

variable {p v : ℝ}

/-- `- log (1 - (1 - e^(-v)) / p)` -/
noncomputable def farHazard (p v : ℝ) : ℝ := -log (1 - (1 - exp (-v)) / p)

/-- `v` is below `- log (1 - p)`. -/
noncomputable def farEnd (p : ℝ) : ℝ := -log (1 - p)

lemma farEnd_pos (hp : 0 < p) (hp1 : p < 1) : 0 < farEnd p :=
  neg_pos.mpr (log_neg (by linarith) (by linarith))

lemma left_pos (hp : 0 < p) (hp1 : p < 1) (hv : v ∈ Ioo 0 (farEnd p)) : 0 < 1 - (1 - exp (-v)) / p := by
  have h1 : 1 - p < exp (-v) := by
    have := exp_lt_exp.mpr (show log (1 - p) < -v by have := hv.2; unfold farEnd at this; linarith)
    rwa [exp_log (by linarith)] at this
  rw [sub_pos, div_lt_one hp]; linarith

lemma exp_farHazard (hp : 0 < p) (hp1 : p < 1) (hv : v ∈ Ioo 0 (farEnd p)) :
    exp (-farHazard p v) = 1 - (1 - exp (-v)) / p := by
  rw [farHazard, neg_neg, exp_log (left_pos hp hp1 hv)]

lemma lt_farHazard (hp : 0 < p) (hp1 : p < 1) (hv : v ∈ Ioo 0 (farEnd p)) : v < farHazard p v := by
  have h1 : exp (-v) < 1 := exp_lt_one_iff.mpr (by linarith [hv.1])
  have h2 : exp (-farHazard p v) < exp (-v) := by
    rw [exp_farHazard hp hp1 hv]
    have : 1 - exp (-v) < (1 - exp (-v)) / p := by
      rw [lt_div_iff₀ hp]; nlinarith
    linarith
  linarith [exp_lt_exp.mp h2]

/-- `farHazard` climbs at the rate `(e^w - 1) / (e^v - 1)`. -/
lemma hasDeriv_farHazard (hp : 0 < p) (hp1 : p < 1) (hv : v ∈ Ioo 0 (farEnd p)) :
    HasDerivAt (farHazard p) ((exp (farHazard p v) - 1) / (exp v - 1)) v := by
  have h0 := left_pos hp hp1 hv
  have h1 := exp_sub_one_pos' hv.1
  have h2 : HasDerivAt (fun v : ℝ => 1 - (1 - exp (-v)) / p) (-(exp (-v) / p)) v := by
    have h3 := ((((hasDerivAt_id v).neg.exp).const_sub 1).div_const p).const_sub 1
    refine h3.congr_deriv ?_
    simp
  have h4 := (h2.log h0.ne').neg
  refine h4.congr_deriv ?_
  have e : exp (farHazard p v) = (1 - (1 - exp (-v)) / p)⁻¹ := by
    rw [← exp_farHazard hp hp1 hv, exp_neg, inv_inv]
  rw [e]
  set L := 1 - (1 - exp (-v)) / p with hL
  have h5 : L⁻¹ - 1 = (1 - exp (-v)) / p / L := by
    rw [eq_div_iff h0.ne', sub_mul, inv_mul_cancel₀ h0.ne', hL]; ring
  have h6 : (1 - exp (-v)) = exp (-v) * (exp v - 1) := by
    rw [mul_sub, ← exp_add]; simp
  rw [h5, h6]
  field_simp

/-- `v` times the slope of `farHazard`, over `farHazard`. -/
noncomputable def farSpeed (p v : ℝ) : ℝ := v * ((exp (farHazard p v) - 1) / (exp v - 1)) / farHazard p v

lemma farSpeed_eq (hp : 0 < p) (hp1 : p < 1) (hv : v ∈ Ioo 0 (farEnd p)) :
    farSpeed p v = (exp (farHazard p v) - 1) / farHazard p v / ((exp v - 1) / v) := by
  have h1 := (exp_sub_one_pos' hv.1).ne'
  have h2 := (hv.1.trans (lt_farHazard hp hp1 hv)).ne'
  have h3 := hv.1.ne'
  unfold farSpeed; field_simp

lemma one_lt_farSpeed (hp : 0 < p) (hp1 : p < 1) (hv : v ∈ Ioo 0 (farEnd p)) : 1 < farSpeed p v := by
  rw [farSpeed_eq hp hp1 hv, one_lt_div (div_pos (exp_sub_one_pos' hv.1) hv.1)]
  exact expRatio_lt hv.1 (lt_farHazard hp hp1 hv)

/-- `farSpeed` climbs. -/
lemma farSpeed_mono (hp : 0 < p) (hp1 : p < 1) : StrictMonoOn (farSpeed p) (Ioo 0 (farEnd p)) := by
  have hd : ∀ v ∈ Ioo 0 (farEnd p), HasDerivAt
      (fun v => log (exp (farHazard p v) - 1) - log (farHazard p v) - (log (exp v - 1) - log v))
      (((exp (farHazard p v) - 1) / (exp v - 1)) * exp (farHazard p v) / (exp (farHazard p v) - 1) -
        ((exp (farHazard p v) - 1) / (exp v - 1)) / farHazard p v - (exp v / (exp v - 1) - 1 / v)) v := by
    intro v hv
    have hw := hv.1.trans (lt_farHazard hp hp1 hv)
    have h1 := hasDeriv_farHazard hp hp1 hv
    have h2 := ((h1.exp.sub_const 1).log (exp_sub_one_pos' hw).ne').sub (h1.log hw.ne')
    have h3 := (((hasDerivAt_exp v).sub_const 1).log (exp_sub_one_pos' hv.1).ne').sub
      (hasDerivAt_log hv.1.ne')
    refine (h2.sub h3).congr_deriv ?_
    rw [one_div]; ring
  have key : StrictMonoOn
      (fun v => log (exp (farHazard p v) - 1) - log (farHazard p v) - (log (exp v - 1) - log v))
      (Ioo 0 (farEnd p)) := by
    apply strictMonoOn_of_deriv_pos (convex_Ioo _ _)
    · exact fun v hv => (hd v hv).continuousAt.continuousWithinAt
    · intro v hv
      rw [interior_Ioo] at hv
      rw [(hd v hv).deriv]
      have hvw := lt_farHazard hp hp1 hv
      have hw := hv.1.trans hvw
      have s1 := one_lt_farSpeed hp hp1 hv
      have s2 := decayRatio_lt hv.1 hvw
      have s3 := one_lt_decayRatio hv.1
      have e : ((exp (farHazard p v) - 1) / (exp v - 1)) * exp (farHazard p v) / (exp (farHazard p v) - 1) -
          ((exp (farHazard p v) - 1) / (exp v - 1)) / farHazard p v - (exp v / (exp v - 1) - 1 / v) =
          (farSpeed p v * (farHazard p v * exp (farHazard p v) / (exp (farHazard p v) - 1) - 1) -
            (v * exp v / (exp v - 1) - 1)) / v := by
        have h1 := (exp_sub_one_pos' hv.1).ne'
        have h2 := (exp_sub_one_pos' hw).ne'
        have h3 := hw.ne'
        have h4 := hv.1.ne'
        unfold farSpeed; field_simp
      rw [e]
      refine div_pos ?_ hv.1
      nlinarith
  intro v hv u hu hvu
  have h := key hv hu hvu
  have pos : ∀ z ∈ Ioo 0 (farEnd p), 0 < farSpeed p z ∧ log (farSpeed p z) =
      log (exp (farHazard p z) - 1) - log (farHazard p z) - (log (exp z - 1) - log z) := by
    intro z hz
    have hw := hz.1.trans (lt_farHazard hp hp1 hz)
    refine ⟨one_pos.trans (one_lt_farSpeed hp hp1 hz), ?_⟩
    rw [farSpeed_eq hp hp1 hz, log_div (div_pos (exp_sub_one_pos' hw) hw).ne'
      (div_pos (exp_sub_one_pos' hz.1) hz.1).ne', log_div (exp_sub_one_pos' hw).ne' hw.ne',
      log_div (exp_sub_one_pos' hz.1).ne' hz.1.ne']
  simp only at h
  rw [← (pos v hv).2, ← (pos u hu).2] at h
  exact (log_lt_log_iff (pos v hv).1 (pos u hu).1).mp h

/-- The log of `v * (farHazard p v / v) ^ (-a)`: the log of the hazard that group A goes through, along the
Weibulls that give group B its share. -/
noncomputable def reachLog (p a v : ℝ) : ℝ := (1 + a) * log v - a * log (farHazard p v)

lemma hasDeriv_reachLog (hp : 0 < p) (hp1 : p < 1) (a : ℝ) (hv : v ∈ Ioo 0 (farEnd p)) :
    HasDerivAt (reachLog p a) ((1 + a - a * farSpeed p v) / v) v := by
  have hw := hv.1.trans (lt_farHazard hp hp1 hv)
  have h1 := ((hasDerivAt_log hv.1.ne').const_mul (1 + a)).sub
    (((hasDeriv_farHazard hp hp1 hv).log hw.ne').const_mul a)
  refine h1.congr_deriv ?_
  have := hv.1.ne'
  have := hw.ne'
  have := (exp_sub_one_pos' hv.1).ne'
  unfold farSpeed; field_simp

/-- With `a ≤ 0` it climbs all the way. -/
lemma reachLog_mono (hp : 0 < p) (hp1 : p < 1) {a : ℝ} (ha : a ≤ 0) :
    StrictMonoOn (reachLog p a) (Ioo 0 (farEnd p)) := by
  apply strictMonoOn_of_deriv_pos (convex_Ioo _ _)
  · exact fun v hv => (hasDeriv_reachLog hp hp1 a hv).continuousAt.continuousWithinAt
  · intro v hv
    rw [interior_Ioo] at hv
    rw [(hasDeriv_reachLog hp hp1 a hv).deriv]
    refine div_pos ?_ hv.1
    nlinarith [one_lt_farSpeed hp hp1 hv]

/-- With `a > 0` its slope is 0 at one place at most. -/
lemma reachLog_flat_unique (hp : 0 < p) (hp1 : p < 1) {a : ℝ} (ha : 0 < a) {u v : ℝ}
    (hu : u ∈ Ioo 0 (farEnd p)) (hv : v ∈ Ioo 0 (farEnd p)) (eu : deriv (reachLog p a) u = 0)
    (ev : deriv (reachLog p a) v = 0) : u = v := by
  have key : ∀ z ∈ Ioo 0 (farEnd p), deriv (reachLog p a) z = 0 → a * farSpeed p z = 1 + a := by
    intro z hz e
    rw [(hasDeriv_reachLog hp hp1 a hz).deriv, div_eq_zero_iff] at e
    rcases e with e | e
    · linarith
    · exact absurd e hz.1.ne'
  have e := (key u hu eu).trans (key v hv ev).symm
  exact (farSpeed_mono hp hp1).injOn hu hv (mul_left_cancel₀ ha.ne' e)

/-- Between two places as high as each other there is one where its slope is 0. -/
lemma reachLog_rolle (hp : 0 < p) (hp1 : p < 1) {a u v : ℝ} (hu : u ∈ Ioo 0 (farEnd p))
    (hv : v ∈ Ioo 0 (farEnd p)) (huv : u < v) (e : reachLog p a u = reachLog p a v) :
    ∃ c ∈ Ioo u v, deriv (reachLog p a) c = 0 := by
  refine exists_deriv_eq_zero huv ?_ e
  exact fun z hz => (hasDeriv_reachLog hp hp1 a
    ⟨lt_of_lt_of_le hu.1 hz.1, lt_of_le_of_lt hz.2 hv.2⟩).continuousAt.continuousWithinAt

lemma reachLog_start (hp : 0 < p) (hp1 : p < 1) {a : ℝ} (ha : 0 < a) :
    Tendsto (reachLog p a) (𝓝[>] 0) atBot := by
  refine tendsto_atBot_mono' _ ?_ tendsto_log_nhdsGT_zero
  filter_upwards [show ∀ᶠ v in 𝓝[>] (0:ℝ), v ∈ Ioo 0 (farEnd p) from
    Ioo_mem_nhdsGT (farEnd_pos hp hp1)] with v hv
  have := log_lt_log hv.1 (lt_farHazard hp hp1 hv)
  unfold reachLog; nlinarith

lemma reachLog_end (hp : 0 < p) (hp1 : p < 1) {a : ℝ} (ha : 0 < a) :
    Tendsto (reachLog p a) (𝓝[<] (farEnd p)) atBot := by
  have hV := farEnd_pos hp hp1
  have ev : ∀ᶠ v in 𝓝[<] (farEnd p), v ∈ Ioo 0 (farEnd p) := Ioo_mem_nhdsLT hV
  have h1 : Tendsto (fun v : ℝ => 1 - (1 - exp (-v)) / p) (𝓝[<] (farEnd p)) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · have hc : ContinuousAt (fun v : ℝ => 1 - (1 - exp (-v)) / p) (farEnd p) := by fun_prop
      have h2 := hc.tendsto
      have e : 1 - (1 - exp (-farEnd p)) / p = 0 := by
        rw [farEnd, neg_neg, exp_log (by linarith)]; field_simp; ring
      rw [e] at h2
      exact h2.mono_left nhdsWithin_le_nhds
    · filter_upwards [ev] with v hv using left_pos hp hp1 hv
  have h2 : Tendsto (farHazard p) (𝓝[<] (farEnd p)) atTop :=
    tendsto_neg_atBot_atTop.comp (tendsto_log_nhdsGT_zero.comp h1)
  have h3 : Tendsto (fun v => (1 + a) * log (farEnd p) - a * log (farHazard p v)) (𝓝[<] (farEnd p)) atBot := by
    refine tendsto_atBot_add_const_left _ _ (tendsto_neg_atTop_atBot.comp ?_)
    exact (tendsto_log_atTop.comp h2).const_mul_atTop ha
  refine tendsto_atBot_mono' _ ?_ h3
  filter_upwards [ev] with v hv
  have := log_le_log hv.1 hv.2.le
  unfold reachLog; nlinarith

/-- With `a > 0` it has a highest place. -/
lemma reachLog_top (hp : 0 < p) (hp1 : p < 1) {a : ℝ} (ha : 0 < a) :
    ∃ m ∈ Ioo 0 (farEnd p), ∀ v ∈ Ioo 0 (farEnd p), reachLog p a v ≤ reachLog p a m := by
  have hV := farEnd_pos hp hp1
  have hm₀ : farEnd p / 2 ∈ Ioo 0 (farEnd p) := ⟨by linarith, by linarith⟩
  set q := reachLog p a (farEnd p / 2) with hq
  obtain ⟨u, hu, hu'⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp
    ((reachLog_start hp hp1 ha).eventually_le_atBot q)
  obtain ⟨w, hw, hw'⟩ := mem_nhdsLT_iff_exists_Ioo_subset.mp
    ((reachLog_end hp hp1 ha).eventually_le_atBot q)
  have hu0 : 0 < u := hu
  have hwV : w < farEnd p := hw
  set lo := min (u / 2) (farEnd p / 2) with hlo
  set hi := max ((w + farEnd p) / 2) (farEnd p / 2) with hhi
  have l0 : 0 < lo := lt_min (by linarith) hm₀.1
  have h1 : hi < farEnd p := max_lt (by linarith) hm₀.2
  have hmid : farEnd p / 2 ∈ Icc lo hi := ⟨min_le_right _ _, le_max_right _ _⟩
  have hsub : Icc lo hi ⊆ Ioo 0 (farEnd p) := fun z hz => ⟨lt_of_lt_of_le l0 hz.1, lt_of_le_of_lt hz.2 h1⟩
  obtain ⟨m, hm, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨_, hmid⟩
    (fun z hz => (hasDeriv_reachLog hp hp1 a (hsub hz)).continuousAt.continuousWithinAt :
      ContinuousOn (reachLog p a) (Icc lo hi))
  refine ⟨m, hsub hm, fun v hv => ?_⟩
  rcases lt_or_ge v lo with h | h
  · exact (show reachLog p a v ≤ q from hu' ⟨hv.1, by
      have := min_le_left (u / 2) (farEnd p / 2); linarith⟩).trans (hmax hmid)
  · rcases le_or_gt v hi with h2 | h2
    · exact hmax ⟨h, h2⟩
    · exact (show reachLog p a v ≤ q from hw' ⟨by
        have := le_max_left ((w + farEnd p) / 2) (farEnd p / 2); linarith, hv.2⟩).trans (hmax hmid)

/-- The places at which it is `q`. -/
def reachAt (p a q : ℝ) : Set ℝ := {v | v ∈ Ioo 0 (farEnd p) ∧ reachLog p a v = q}

/-- **Two, one or none**, as `q` is below, at or above its highest value. -/
lemma reachAt_cases (hp : 0 < p) (hp1 : p < 1) {a m : ℝ} (ha : 0 < a) (hm : m ∈ Ioo 0 (farEnd p))
    (hmax : ∀ v ∈ Ioo 0 (farEnd p), reachLog p a v ≤ reachLog p a m) (q : ℝ) :
    (q < reachLog p a m → ∃ u w, u < m ∧ m < w ∧ reachAt p a q = {u, w}) ∧
    (q = reachLog p a m → reachAt p a q = {m}) ∧ (reachLog p a m < q → reachAt p a q = ∅) := by
  have hcont : ∀ {b c : ℝ}, 0 < b → c < farEnd p → ContinuousOn (reachLog p a) (Icc b c) :=
    fun hb hc z hz => (hasDeriv_reachLog hp hp1 a
      ⟨lt_of_lt_of_le hb hz.1, lt_of_le_of_lt hz.2 hc⟩).continuousAt.continuousWithinAt
  refine ⟨fun hq => ?_, fun hq => ?_, fun hq => ?_⟩
  · obtain ⟨b, hb, hbq⟩ := ((show ∀ᶠ v in 𝓝[>] (0:ℝ), v ∈ Ioo 0 m from Ioo_mem_nhdsGT hm.1).and
      ((reachLog_start hp hp1 ha).eventually_lt_atBot q)).exists
    obtain ⟨c, hc, hcq⟩ := ((show ∀ᶠ v in 𝓝[<] (farEnd p), v ∈ Ioo m (farEnd p) from
      Ioo_mem_nhdsLT hm.2).and ((reachLog_end hp hp1 ha).eventually_lt_atBot q)).exists
    obtain ⟨u, hu, eu⟩ := intermediate_value_Ioo hb.2.le (hcont hb.1 hm.2) ⟨hbq, hq⟩
    obtain ⟨w, hw, ew⟩ := intermediate_value_Ioo' hc.1.le (hcont hm.1 hc.2) ⟨hcq, hq⟩
    have hu' : u ∈ Ioo 0 (farEnd p) := ⟨hb.1.trans hu.1, hu.2.trans hm.2⟩
    have hw' : w ∈ Ioo 0 (farEnd p) := ⟨hm.1.trans hw.1, hw.2.trans hc.2⟩
    have huw : u < w := hu.2.trans hw.1
    refine ⟨u, w, hu.2, hw.1, ?_⟩
    -- three places as high as each other would give two with the slope 0
    have three : ∀ x y z, x ∈ Ioo 0 (farEnd p) → y ∈ Ioo 0 (farEnd p) → z ∈ Ioo 0 (farEnd p) → x < y →
        y < z → reachLog p a x = q → reachLog p a y = q → reachLog p a z = q → False := by
      intro x y z hx hy hz hxy hyz ex ey ez
      obtain ⟨c1, h1, e1⟩ := reachLog_rolle hp hp1 hx hy hxy (ex.trans ey.symm)
      obtain ⟨c2, h2, e2⟩ := reachLog_rolle hp hp1 hy hz hyz (ey.trans ez.symm)
      have := reachLog_flat_unique hp hp1 ha ⟨hx.1.trans h1.1, h1.2.trans hy.2⟩
        ⟨hy.1.trans h2.1, h2.2.trans hz.2⟩ e1 e2
      linarith [h1.2, h2.1]
    ext v
    simp only [reachAt, mem_ofPred_eq, mem_insert_iff, mem_singleton_iff]
    constructor
    · rintro ⟨hv, ev⟩
      by_contra hcon
      push Not at hcon
      rcases lt_or_gt_of_ne hcon.1 with h | h
      · exact three v u w hv hu' hw' h huw ev eu ew
      · rcases lt_or_gt_of_ne hcon.2 with h' | h'
        · exact three u v w hu' hv hw' h h' eu ev ew
        · exact three u w v hu' hw' hv huw h' eu ew ev
    · rintro (rfl | rfl)
      · exact ⟨hu', eu⟩
      · exact ⟨hw', ew⟩
  · subst hq
    have flat : ∀ v ∈ Ioo 0 (farEnd p), reachLog p a v = reachLog p a m → deriv (reachLog p a) v = 0 := by
      intro v hv ev
      refine IsLocalMax.deriv_eq_zero ?_
      filter_upwards [Ioo_mem_nhds hv.1 hv.2] with z hz
      rw [ev]; exact hmax z hz
    ext v
    simp only [reachAt, mem_ofPred_eq, mem_singleton_iff]
    constructor
    · rintro ⟨hv, ev⟩
      exact reachLog_flat_unique hp hp1 ha hv hm (flat v hv ev) (flat m hm rfl)
    · rintro rfl; exact ⟨hm, rfl⟩
  · refine eq_empty_iff_forall_notMem.mpr ?_
    rintro v ⟨hv, ev⟩
    linarith [hmax v hv]

end Far

/-! ## The two groups as rows of data -/

/-- Group A: `f` failed by `y` and `s` still working then, watched from new. Group B, all in the data only
because they had failed by `t`: `f'` had failed by `x` and `s'` had not. -/
def cutGroups (y x t f s f' s' : ℝ) : List Row :=
  [⟨.failedBy y, 0, ⊤, f⟩, ⟨.running y, 0, ⊤, s⟩, ⟨.failedBy x, 0, (t : WithTop ℝ), f'⟩,
    ⟨.running x, 0, (t : WithTop ℝ), s'⟩]

/-- The Weibull gives group A exactly the share still working that was seen, and group B exactly the share of
those failed by `t` that had failed by `x`. -/
def GivesCutShares (y x t f s f' s' alpha beta : ℝ) : Prop :=
  surv alpha beta y = s / (f + s) ∧
    (1 - surv alpha beta x) / (1 - surv alpha beta t) = f' / (f' + s')

section Cut

variable {y x t f s f' s' : ℝ}

lemma cutGroups_legal (hy : 0 < y) (hx : 0 < x) (hxt : x < t) (hf : 0 < f) (hs : 0 < s) (hf' : 0 < f')
    (hs' : 0 < s') : ∀ row ∈ cutGroups y x t f s f' s', row.Legal := by
  intro row hrow
  simp only [cutGroups, List.mem_cons, List.not_mem_nil, or_false] at hrow
  rcases hrow with rfl | rfl | rfl | rfl
  · exact ⟨hf, le_rfl, hy, le_top⟩
  · exact ⟨hs, le_rfl, hy.le, WithTop.coe_lt_top _⟩
  · exact ⟨hf', le_rfl, hx, WithTop.coe_le_coe.mpr hxt.le⟩
  · exact ⟨hs', le_rfl, hx.le, WithTop.coe_lt_coe.mpr hxt⟩

/-- The log-likelihood is that of the two groups, group B at the hazard `- log (1 - share)`. -/
lemma logLik_cutGroups (hy : 0 < y) (hx : 0 < x) (hxt : x < t) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    0 < (y / a) ^ b ∧ 0 < (1 - surv a b x) / (1 - surv a b t) ∧ (1 - surv a b x) / (1 - surv a b t) < 1 ∧
    logLik (cutGroups y x t f s f' s') a b = groupLik f s ((y / a) ^ b) +
      groupLik f' s' (-log (1 - (1 - surv a b x) / (1 - surv a b t))) := by
  have ht := hx.trans hxt
  have e0 : surv a b 0 = 1 := surv_zero hb
  have h1 : surv a b x < 1 := e0 ▸ surv_lt ha hb le_rfl hx
  have h2 : surv a b t < surv a b x := surv_lt ha hb hx.le hxt
  have h3 : 0 < 1 - surv a b t := by linarith
  have h4 : 0 < (1 - surv a b x) / (1 - surv a b t) := div_pos (by linarith) h3
  have h5 : (1 - surv a b x) / (1 - surv a b t) < 1 := by rw [div_lt_one h3]; linarith
  refine ⟨rpow_pos_of_pos (div_pos hy ha) _, h4, h5, ?_⟩
  have h6 : 1 - (1 - surv a b x) / (1 - surv a b t) = (surv a b x - surv a b t) / (1 - surv a b t) := by
    field_simp; ring
  have h7 : 0 < (surv a b x - surv a b t) / (1 - surv a b t) := div_pos (by linarith) h3
  simp only [logLik, cutGroups, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    Row.logLik, Row.seenChance, Row.windowChance]
  change f * (log (surv a b 0 - surv a b y) - log (surv a b 0)) +
    (s * (log (surv a b y) - log (surv a b 0)) +
      (f' * (log (surv a b 0 - surv a b x) - log (surv a b 0 - surv a b t)) +
        (s' * (log (surv a b x - surv a b t) - log (surv a b 0 - surv a b t)) + 0))) = _
  have h8 : 1 - surv a b x ≠ 0 := (sub_pos.mpr h1).ne'
  unfold groupLik
  rw [neg_neg, exp_log (by rw [h6]; exact h7), sub_sub_cancel, h6,
    log_div h8 h3.ne',
    log_div (sub_pos.mpr h2).ne' h3.ne', e0, log_one,
    show log (surv a b y) = -(y / a) ^ b by rw [surv, log_exp],
    show surv a b y = exp (-(y / a) ^ b) from rfl]
  ring

lemma share_iff {f s z : ℝ} (hf : 0 < f) (hs : 0 < s) : exp (-z) = s / (f + s) ↔ z = groupTop f s := by
  have e : s / (f + s) = exp (-groupTop f s) := by rw [exp_neg, exp_groupTop hf hs, inv_div]
  rw [e, exp_eq_exp, neg_inj]

/-- **A Weibull that gives both shares is a best answer, and then no other kind is.** -/
theorem cutShares_best (hy : 0 < y) (hx : 0 < x) (hxt : x < t) (hf : 0 < f) (hs : 0 < s) (hf' : 0 < f')
    (hs' : 0 < s') {a₀ b₀ : ℝ} (ha₀ : 0 < a₀) (hb₀ : 0 < b₀)
    (h₀ : GivesCutShares y x t f s f' s' a₀ b₀) (a b : ℝ) :
    IsBest (cutGroups y x t f s f' s') a b ↔ 0 < a ∧ 0 < b ∧ GivesCutShares y x t f s f' s' a b := by
  have hcF := groupTop_pos hf hs
  have hcG := groupTop_pos hf' hs'
  have top : ∀ a b, 0 < a → 0 < b →
      logLik (cutGroups y x t f s f' s') a b ≤ groupLik f s (groupTop f s) + groupLik f' s' (groupTop f' s') ∧
      (logLik (cutGroups y x t f s f' s') a b = groupLik f s (groupTop f s) + groupLik f' s' (groupTop f' s') ↔
        GivesCutShares y x t f s f' s' a b) := by
    intro a b ha hb
    obtain ⟨h1, h2, h3, e⟩ := logLik_cutGroups (f := f) (s := s) (f' := f') (s' := s') hy hx hxt ha hb
    set P := (1 - surv a b x) / (1 - surv a b t) with hP
    have h4 : 0 < -log (1 - P) := neg_pos.mpr (log_neg (by linarith) (by linarith))
    have l1 := (hill_groupLik hf hs).le hcF h1
    have l2 := (hill_groupLik hf' hs').le hcG h4
    have i1 : surv a b y = s / (f + s) ↔ (y / a) ^ b = groupTop f s := share_iff hf hs
    have i2 : P = f' / (f' + s') ↔ -log (1 - P) = groupTop f' s' := by
      rw [← share_iff hf' hs', neg_neg, exp_log (by linarith)]
      have : f' / (f' + s') = 1 - s' / (f' + s') := by field_simp; ring
      rw [this]; constructor <;> intro h <;> linarith
    refine ⟨by rw [e]; exact add_le_add l1 l2, ?_⟩
    unfold GivesCutShares
    rw [e, i1, ← hP, i2]
    constructor
    · intro h
      constructor
      · by_contra hne
        linarith [(hill_groupLik hf hs).lt hcF h1 hne]
      · by_contra hne
        linarith [(hill_groupLik hf' hs').lt hcG h4 hne]
    · rintro ⟨h, h'⟩; rw [h, h']
  have e₀ := (top a₀ b₀ ha₀ hb₀).2.mpr h₀
  constructor
  · rintro ⟨ha, hb, hmax⟩
    refine ⟨ha, hb, (top a b ha hb).2.mp (le_antisymm (top a b ha hb).1 ?_)⟩
    rw [← e₀]; exact hmax a₀ b₀ ha₀ hb₀
  · rintro ⟨ha, hb, h⟩
    refine ⟨ha, hb, fun a' b' ha' hb' => ?_⟩
    rw [(top a b ha hb).2.mpr h]; exact (top a' b' ha' hb').1

/-- `a = log (x / y) / log (t / x)`, above 0 for `y < x`. -/
noncomputable def cutSlope (y x t : ℝ) : ℝ := log (x / y) / log (t / x)

/-- The shape and scale of the Weibull with the hazard `v` at `x` that gives group B its share. -/
noncomputable def cutShape (x t p v : ℝ) : ℝ := log (farHazard p v / v) / log (t / x)

noncomputable def cutPoint (x t p v : ℝ) : ℝ × ℝ :=
  (scaleAt (cutShape x t p v) (v / x ^ cutShape x t p v), cutShape x t p v)

/-- **The Weibulls that give both shares are one to one with the places at which `reachLog` is the log of
group A's hazard.** -/
lemma cut_bijOn (hy : 0 < y) (hx : 0 < x) (hxt : x < t) (hf : 0 < f) (hs : 0 < s) (hf' : 0 < f')
    (hs' : 0 < s') :
    BijOn (cutPoint x t (f' / (f' + s'))) (reachAt (f' / (f' + s')) (cutSlope y x t) (log (groupTop f s)))
      {q : ℝ × ℝ | 0 < q.1 ∧ 0 < q.2 ∧ GivesCutShares y x t f s f' s' q.1 q.2} := by
  set p := f' / (f' + s') with hpdef
  have hp : 0 < p := by positivity
  have hp1 : p < 1 := by rw [hpdef, div_lt_one (by positivity)]; linarith
  have ht := hx.trans hxt
  have hT : 0 < log (t / x) := log_pos (by rwa [lt_div_iff₀ hx, one_mul])
  have hcF := groupTop_pos hf hs
  -- the hazards at `x` and at `t`
  have hazards : ∀ {a b : ℝ}, 0 < a → 0 < b → (t / a) ^ b = (x / a) ^ b * (t / x) ^ b := by
    intro a b ha hb
    rw [← mul_rpow (div_pos hx ha).le (div_pos ht hx).le]; congr 1; field_simp
  have hazardA : ∀ {a b : ℝ}, 0 < a → 0 < b →
      log ((y / a) ^ b) = log ((x / a) ^ b) - cutSlope y x t * (b * log (t / x)) := by
    intro a b ha hb
    have e : (y / a) ^ b = (x / a) ^ b * (y / x) ^ b := by
      rw [← mul_rpow (div_pos hx ha).le (div_pos hy hx).le]; congr 1; field_simp
    rw [e, log_mul (rpow_pos_of_pos (div_pos hx ha) _).ne' (rpow_pos_of_pos (div_pos hy hx) _).ne',
      log_rpow (div_pos hy hx), cutSlope, log_div hx.ne' hy.ne', log_div hy.ne' hx.ne']
    field_simp; ring
  -- group B has its share exactly if the hazard at `t` is `farHazard`
  have shareB : ∀ {a b : ℝ}, 0 < a → 0 < b →
      ((1 - surv a b x) / (1 - surv a b t) = p ↔
        (x / a) ^ b ∈ Ioo 0 (farEnd p) ∧ (t / a) ^ b = farHazard p ((x / a) ^ b)) := by
    intro a b ha hb
    have hv : 0 < (x / a) ^ b := rpow_pos_of_pos (div_pos hx ha) _
    have hw : 0 < (t / a) ^ b := rpow_pos_of_pos (div_pos ht ha) _
    have h1 : exp (-(t / a) ^ b) < 1 := exp_lt_one_iff.mpr (by linarith)
    have h3 : 0 < 1 - surv a b t := by unfold surv; linarith
    rw [div_eq_iff h3.ne']
    unfold surv
    constructor
    · intro e
      have e1 : exp (-(t / a) ^ b) = 1 - (1 - exp (-(x / a) ^ b)) / p := by
        rw [e]; field_simp; ring
      have e2 : 1 - p < exp (-(x / a) ^ b) := by nlinarith [exp_pos (-(t / a) ^ b)]
      have e3 : (x / a) ^ b ∈ Ioo 0 (farEnd p) := by
        refine ⟨hv, ?_⟩
        have := log_lt_log (by linarith) e2
        rw [log_exp] at this
        unfold farEnd; linarith
      refine ⟨e3, ?_⟩
      rw [farHazard, ← e1, log_exp, neg_neg]
    · rintro ⟨h4, e⟩
      rw [e, exp_farHazard hp hp1 h4]; field_simp; ring
  -- the place of a Weibull
  have back : ∀ {v : ℝ}, v ∈ Ioo 0 (farEnd p) → 0 < cutShape x t p v ∧ 0 < (cutPoint x t p v).1 ∧
      (x / (cutPoint x t p v).1) ^ cutShape x t p v = v ∧
      (t / (cutPoint x t p v).1) ^ cutShape x t p v = farHazard p v := by
    intro v hv
    have hvw := lt_farHazard hp hp1 hv
    have hw := hv.1.trans hvw
    have hb : 0 < cutShape x t p v :=
      div_pos (log_pos (by rwa [lt_div_iff₀ hv.1, one_mul])) hT
    have hxb : 0 < x ^ cutShape x t p v := rpow_pos_of_pos hx _
    have hl : 0 < v / x ^ cutShape x t p v := div_pos hv.1 hxb
    have ha : 0 < (cutPoint x t p v).1 := scaleAt_pos hl
    have e1 : (x / (cutPoint x t p v).1) ^ cutShape x t p v = v := by
      rw [show (cutPoint x t p v).1 = scaleAt (cutShape x t p v) (v / x ^ cutShape x t p v) from rfl,
        power_scaleAt hb hl hx.le]; field_simp
    refine ⟨hb, ha, e1, ?_⟩
    rw [hazards ha hb, e1, rpow_def_of_pos (div_pos ht hx), cutShape, mul_div_cancel₀ _ hT.ne',
      exp_log (div_pos hw hv.1)]
    have := hv.1.ne'
    field_simp
  have reach_eq : ∀ {a b : ℝ}, 0 < a → 0 < b → (x / a) ^ b ∈ Ioo 0 (farEnd p) →
      (t / a) ^ b = farHazard p ((x / a) ^ b) →
      reachLog p (cutSlope y x t) ((x / a) ^ b) = log ((y / a) ^ b) := by
    intro a b ha hb hv e
    have h1 : b * log (t / x) = log ((t / a) ^ b) - log ((x / a) ^ b) := by
      rw [hazards ha hb, log_mul hv.1.ne' (rpow_pos_of_pos (div_pos ht hx) _).ne', log_rpow (div_pos ht hx)]
      ring
    rw [hazardA ha hb, h1, e, reachLog]; ring
  refine ⟨?_, ?_, ?_⟩
  · rintro v ⟨hv, ev⟩
    obtain ⟨hb, ha, e1, e2⟩ := back hv
    refine ⟨ha, hb, ?_, ?_⟩
    · have h1 := reach_eq ha hb (e1.symm ▸ hv) (by rw [e1]; exact e2)
      rw [e1, ev] at h1
      exact (share_iff hf hs).mpr
        (log_injOn_pos (mem_Ioi.mpr (rpow_pos_of_pos (div_pos hy ha) _)) (mem_Ioi.mpr hcF) h1.symm)
    · exact (shareB ha hb).mpr ⟨e1.symm ▸ hv, by show (t / (cutPoint x t p v).1) ^ cutShape x t p v = farHazard p ((x / (cutPoint x t p v).1) ^ cutShape x t p v); rw [e1]; exact e2⟩
  · rintro v ⟨hv, -⟩ u ⟨hu, -⟩ e
    obtain ⟨-, -, e1, -⟩ := back hv
    obtain ⟨-, -, e2, -⟩ := back hu
    have e3 : cutShape x t p v = cutShape x t p u := congrArg Prod.snd e
    rw [← e1, ← e2, e, e3]
  · rintro ⟨a, b⟩ ⟨ha, hb, hA, hB⟩
    simp only at ha hb hA hB
    obtain ⟨hv, e⟩ := (shareB ha hb).mp hB
    refine ⟨(x / a) ^ b, ⟨hv, ?_⟩, ?_⟩
    · rw [reach_eq ha hb hv e, (share_iff hf hs).mp hA]
    · have e1 : cutShape x t p ((x / a) ^ b) = b := by
        rw [cutShape, ← e, hazards ha hb, mul_div_cancel_left₀ _ hv.1.ne', log_rpow (div_pos ht hx),
          mul_div_cancel_right₀ _ hT.ne']
      refine Prod.ext ?_ e1
      show scaleAt (cutShape x t p ((x / a) ^ b)) ((x / a) ^ b / x ^ cutShape x t p ((x / a) ^ b)) = a
      rw [e1, div_rpow hx.le ha.le, div_div_cancel_left₀ (rpow_pos_of_pos hx _).ne', ← rpow_neg ha.le,
        scaleAt_rate ha hb]

/-- `C`: the highest value of `v S(v) ^ (-a)`, with `S(v) = farHazard p v / v`. -/
noncomputable def cutCeiling (y x t p : ℝ) : ℝ :=
  sSup ((fun v => v * (farHazard p v / v) ^ (-cutSlope y x t)) '' Ioo 0 (farEnd p))

lemma cutSlope_pos (hy : 0 < y) (hyx : y < x) (hxt : x < t) : 0 < cutSlope y x t :=
  div_pos (log_pos (by rwa [lt_div_iff₀ hy, one_mul]))
    (log_pos (by rwa [lt_div_iff₀ (hy.trans hyx), one_mul]))

lemma reach_exp {p a v : ℝ} (hp : 0 < p) (hp1 : p < 1) (hv : v ∈ Ioo 0 (farEnd p)) :
    v * (farHazard p v / v) ^ (-a) = exp (reachLog p a v) := by
  have hw := hv.1.trans (lt_farHazard hp hp1 hv)
  rw [rpow_def_of_pos (div_pos hw hv.1), log_div hw.ne' hv.1.ne']
  nth_rewrite 1 [← exp_log hv.1]
  rw [← exp_add]; unfold reachLog; congr 1; ring

lemma cutCeiling_eq {p m : ℝ} (hp : 0 < p) (hp1 : p < 1) (hm : m ∈ Ioo 0 (farEnd p))
    (hmax : ∀ v ∈ Ioo 0 (farEnd p), reachLog p (cutSlope y x t) v ≤ reachLog p (cutSlope y x t) m) :
    cutCeiling y x t p = exp (reachLog p (cutSlope y x t) m) := by
  refine IsGreatest.csSup_eq ⟨⟨m, hm, reach_exp hp hp1 hm⟩, ?_⟩
  rintro _ ⟨v, hv, rfl⟩
  simp only
  rw [reach_exp hp hp1 hv]
  exact exp_le_exp.mpr (hmax v hv)

/-- **Theorem 2.** For `y < x`, with `qA = - log (1 - pA)` and the ceiling `C`: exactly two Weibulls give both
shares if `qA < C`, exactly one if `qA = C`, and none if `C < qA`. -/
theorem cut_off_count (hy : 0 < y) (hyx : y < x) (hxt : x < t) (hf : 0 < f) (hs : 0 < s) (hf' : 0 < f')
    (hs' : 0 < s') :
    (groupTop f s < cutCeiling y x t (f' / (f' + s')) →
      {q : ℝ × ℝ | 0 < q.1 ∧ 0 < q.2 ∧ GivesCutShares y x t f s f' s' q.1 q.2}.encard = 2) ∧
    (groupTop f s = cutCeiling y x t (f' / (f' + s')) →
      {q : ℝ × ℝ | 0 < q.1 ∧ 0 < q.2 ∧ GivesCutShares y x t f s f' s' q.1 q.2}.encard = 1) ∧
    (cutCeiling y x t (f' / (f' + s')) < groupTop f s →
      {q : ℝ × ℝ | 0 < q.1 ∧ 0 < q.2 ∧ GivesCutShares y x t f s f' s' q.1 q.2}.encard = 0) := by
  have hx := hy.trans hyx
  have hB := cut_bijOn (f := f) (s := s) (f' := f') (s' := s') hy hx hxt hf hs hf' hs'
  have hp : 0 < f' / (f' + s') := by positivity
  have hp1 : f' / (f' + s') < 1 := by rw [div_lt_one (by positivity)]; linarith
  have hq := groupTop_pos hf hs
  obtain ⟨m, hm, hmax⟩ := reachLog_top hp hp1 (cutSlope_pos hy hyx hxt)
  obtain ⟨c1, c2, c3⟩ := reachAt_cases hp hp1 (cutSlope_pos hy hyx hxt) hm hmax (log (groupTop f s))
  rw [← hB.image_eq, hB.injOn.encard_image, cutCeiling_eq hp hp1 hm hmax]
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_⟩
  · obtain ⟨u, w, h1, h2, e⟩ := c1 ((log_lt_iff_lt_exp hq).mpr h)
    rw [e, encard_pair (h1.trans h2).ne]
  · rw [c2 (by rw [h, log_exp]), encard_singleton]
  · rw [c3 ((lt_log_iff_exp_lt hq).mpr h), encard_empty]

/-- **For `x ≤ y` there is one at most.** -/
theorem cut_off_one (hx : 0 < x) (hxy : x ≤ y) (hxt : x < t) (hf : 0 < f) (hs : 0 < s) (hf' : 0 < f')
    (hs' : 0 < s') :
    {q : ℝ × ℝ | 0 < q.1 ∧ 0 < q.2 ∧ GivesCutShares y x t f s f' s' q.1 q.2}.Subsingleton := by
  have hy := hx.trans_le hxy
  have hB := cut_bijOn (f := f) (s := s) (f' := f') (s' := s') hy hx hxt hf hs hf' hs'
  have hp : 0 < f' / (f' + s') := by positivity
  have hp1 : f' / (f' + s') < 1 := by rw [div_lt_one (by positivity)]; linarith
  have ha : cutSlope y x t ≤ 0 :=
    div_nonpos_of_nonpos_of_nonneg (log_nonpos (div_pos hx hy).le ((div_le_one hy).mpr hxy))
      (log_pos (by rwa [lt_div_iff₀ hx, one_mul])).le
  rw [← hB.image_eq]
  refine Subsingleton.image ?_ _
  rintro u ⟨hu, eu⟩ v ⟨hv, ev⟩
  exact (reachLog_mono hp hp1 ha).injOn hu hv (eu.trans ev.symm)

/-- Where the best answers are few, each is a peak. -/
lemma isPeak_of_few {rows : List Row} (hfin : {q : ℝ × ℝ | IsBest rows q.1 q.2}.Finite) {a b : ℝ}
    (h : IsBest rows a b) : IsPeak rows a b := by
  refine ⟨h.1, h.2.1, ?_⟩
  have h1 : ({q : ℝ × ℝ | IsBest rows q.1 q.2} \ {(a, b)})ᶜ ∈ 𝓝 (a, b) :=
    (hfin.subset sdiff_subset).isClosed.isOpen_compl.mem_nhds fun h => h.2 rfl
  filter_upwards [h1, eventually_pos (q := (a, b)) h.1 h.2.1] with q hq hpos hne
  refine lt_of_le_of_ne (h.2.2 q.1 q.2 hpos.1 hpos.2) fun e => hq ⟨⟨hpos.1, hpos.2, fun a' b' ha' hb' => ?_⟩, hne⟩
  rw [e]; exact h.2.2 a' b' ha' hb'

/-- **Theorem 2, two equal best answers.** For `y < x` and `- log (1 - pA) < C` there are exactly two best
answers. They are equally high, each is a peak, and each gives both shares exactly. -/
theorem cut_off_two_best (hy : 0 < y) (hyx : y < x) (hxt : x < t) (hf : 0 < f) (hs : 0 < s) (hf' : 0 < f')
    (hs' : 0 < s') (hC : groupTop f s < cutCeiling y x t (f' / (f' + s'))) :
    ∃ v w : ℝ × ℝ, v ≠ w ∧ {q : ℝ × ℝ | IsBest (cutGroups y x t f s f' s') q.1 q.2} = {v, w} ∧
      IsPeak (cutGroups y x t f s f' s') v.1 v.2 ∧ IsPeak (cutGroups y x t f s f' s') w.1 w.2 ∧
      logLik (cutGroups y x t f s f' s') v.1 v.2 = logLik (cutGroups y x t f s f' s') w.1 w.2 ∧
      GivesCutShares y x t f s f' s' v.1 v.2 ∧ GivesCutShares y x t f s f' s' w.1 w.2 := by
  have h2 := (cut_off_count hy hyx hxt hf hs hf' hs').1 hC
  obtain ⟨v, w, hne, e⟩ := encard_eq_two.mp h2
  have hv : v ∈ {q : ℝ × ℝ | 0 < q.1 ∧ 0 < q.2 ∧ GivesCutShares y x t f s f' s' q.1 q.2} := by
    rw [e]; exact mem_insert _ _
  have hw : w ∈ {q : ℝ × ℝ | 0 < q.1 ∧ 0 < q.2 ∧ GivesCutShares y x t f s f' s' q.1 q.2} := by
    rw [e]; exact mem_insert_of_mem _ rfl
  have hbest := cutShares_best hy (hy.trans hyx) hxt hf hs hf' hs' hv.1 hv.2.1 hv.2.2
  have e2 : {q : ℝ × ℝ | IsBest (cutGroups y x t f s f' s') q.1 q.2} = {v, w} := by
    rw [← e]; ext q; exact hbest q.1 q.2
  have fin : {q : ℝ × ℝ | IsBest (cutGroups y x t f s f' s') q.1 q.2}.Finite := by
    rw [e2]; exact toFinite _
  have bv := (hbest v.1 v.2).mpr hv
  have bw := (hbest w.1 w.2).mpr hw
  exact ⟨v, w, hne, e2, isPeak_of_few fin bv, isPeak_of_few fin bw,
    le_antisymm (bw.2.2 _ _ bv.1 bv.2.1) (bv.2.2 _ _ bw.1 bw.2.1), hv.2.2, hw.2.2⟩

end Cut

end Surpyval

#print axioms Surpyval.cutShares_best
#print axioms Surpyval.cut_off_count
#print axioms Surpyval.cut_off_one
#print axioms Surpyval.cut_off_two_best
