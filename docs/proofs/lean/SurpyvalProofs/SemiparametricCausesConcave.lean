import SurpyvalProofs.SemiparametricCauses

/-!
# Proportional hazards, the general concave case

**Theorem 3** of `docs/proofs/semiparametric.rst`: with several causes, intervals and late entry, and every failure of one of three kinds, the log-likelihood is concave in the coefficients and the logs of the hazards gathered in the runs, and has no lower peak. The model is in `SemiparametricCauses.lean`.

* `causes_concave`: concave where all gathered hazards are above 0;
* `causes_no_lower_peak`: no lower peak, and none either where the first rises of a run are 0, for which the logs are `-∞`.
-/

open Real Finset Filter Topology
open scoped Matrix Classical

namespace Surpyval.SemiparametricCauses

open SemiparametricMeans

variable {p m C : ℕ} {ι : Type*} [Fintype ι] {K : Steps m C} {D : ι → CauseRow p m C}

/-- *(i) of a known cause, or of the only cause there can be, in steps of one run in which no other cause may strike.* -/
def KindOne (K : Steps m C) (a b : Fin m) (Q : Finset (Fin C)) : Prop :=
  ∃ c ∈ Q, (∀ c', c' ≠ c → ∀ j, a ≤ j → j ≤ b → ¬K.may c' j) ∧ ∀ l, (a : ℕ) < l → l ≤ b → ¬K.cut c l

/-- *(ii) of a known cause* `c`*, where of the steps in its interval cause* `c` *may strike only in one, at which a run of every cause that may strike in it starts; (iii) as (ii), in a step with an infinite hazard.* -/
def KindTwo (K : Steps m C) (a b : Fin m) (Q : Finset (Fin C)) : Prop :=
  ∃ c, Q = {c} ∧ ∃ j, a ≤ j ∧ j ≤ b ∧ (∀ i, a ≤ i → i ≤ b → i ≠ j → ¬K.may c i) ∧ ∀ c', K.may c' j → K.cut c' j

/-- The rows of Theorem 3: a run of every cause starts at each entry, and every failure is of one of the kinds. -/
def CauseRow.Legal (K : Steps m C) (r : CauseRow p m C) : Prop :=
  0 < r.n ∧ (r.start = 0 ∨ ∀ c, K.cut c r.start) ∧ match r.known with
    | .running stop => r.start ≤ stop
    | .failed a b Q => r.start ≤ a ∧ a ≤ b ∧ (KindOne K a b Q ∨ KindTwo K a b Q)

/-- The log-likelihood. -/
noncomputable def causeLik (K : Steps m C) (D : ι → CauseRow p m C) (x : Par p m C) : ℝ := ∑ i, (D i).n * log ((D i).chance K x)

/-- Parameters at which no row has the chance 0. -/
def Fine (K : Steps m C) (D : ι → CauseRow p m C) (x : Par p m C) : Prop := Allowed K x ∧ ∀ i, 0 < (D i).chance K x

/-! ## Between two points -/

variable {t : ℝ} {x v : Par p m C}

lemma allowed_mid (h0 : 0 < t) (h1 : t < 1) (hx : Allowed K x) (hv : Allowed K v) (pos : ∀ c j, 0 < v.2 c j) : Allowed K (mid t x v) := by
  refine ⟨fun c j => gm_nonneg (hx.1 c j) (hv.1 c j), fun c j hm hi => ?_, fun j hi => ?_⟩
  · have a := hx.2.1 c j hm hi
    have b := hv.2.1 c j hm hi
    unfold rise at a b ⊢
    rw [val_mid h1]
    exact sub_nonneg.2 (gm_mono h0.le h1.le (val_nonneg (hx.1 c) _) (val_nonneg (hv.1 c) _) (sub_nonneg.1 a) (sub_nonneg.1 b))
  · obtain ⟨c, hm, hp⟩ := hx.2.2 j hi
    exact ⟨c, hm, gm_pos hp (pos c j)⟩

/-- Every row's chance is at least the geometric mean of its chances at the two. -/
lemma chance_mid (h0 : 0 < t) (h1 : t < 1) (hx : Allowed K x) (hv : Allowed K v) (hz : Allowed K (mid t x v)) {r : CauseRow p m C} (hr : r.Legal K) :
    gm t (r.chance K x) (r.chance K v) ≤ r.chance K (mid t x v) := by
  obtain ⟨-, hs, hr⟩ := hr
  rcases hk : r.known with stop | ⟨a, b, Q⟩
  · rw [hk] at hr
    have := alive_mid h0 h1 hx hv hs hr
    unfold CauseRow.chance; rw [hk]; exact this
  · rw [hk] at hr
    obtain ⟨ha, hab, ⟨c, hc, ho, hrun⟩ | ⟨c, rfl, j, haj, hjb, hj, hcut⟩⟩ := hr
    · exact one_run h0 h1 hx hv hz hs hk ha hab hc ho hrun
    · exact one_step h0 h1 hx hv hs hk ha haj hjb hj hcut

lemma lik_mid (hD : ∀ i, (D i).Legal K) (h0 : 0 < t) (h1 : t < 1) (hx : Fine K D x) (hv : Fine K D v) (pos : ∀ c j, 0 < v.2 c j) :
    Fine K D (mid t x v) ∧ (1 - t) * causeLik K D x + t * causeLik K D v ≤ causeLik K D (mid t x v) := by
  have hz := allowed_mid h0 h1 hx.1 hv.1 pos
  have g := fun i => gm_pos (t := t) (hx.2 i) (hv.2 i)
  have c := fun i => chance_mid h0 h1 hx.1 hv.1 hz (hD i)
  refine ⟨⟨hz, fun i => (g i).trans_le (c i)⟩, ?_⟩
  unfold causeLik
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun i _ => ?_
  have := mul_le_mul_of_nonneg_left (log_le_log (g i) (c i)) (hD i).1.le
  rw [log_gm (hx.2 i) (hv.2 i)] at this; linarith

/-- The parameters with the logs `θ` of the gathered hazards. -/
noncomputable def ofLogs (w : Par p m C) : Par p m C := (w.1, fun c j => exp (w.2 c j))

/-- **Theorem 3** of semiparametric.rst: if every failure is of one of the kinds (i) to (iii), the log-likelihood is concave in the coefficients and the logs `θ` of the gathered hazards, over the convex set on which no rise is below 0 and no row has the chance 0. -/
theorem causes_concave (hD : ∀ i, (D i).Legal K) : ConcaveOn ℝ {w : Par p m C | Fine K D (ofLogs w)} fun w => causeLik K D (ofLogs w) := by
  have e : ∀ (w u : Par p m C) (t : ℝ), ofLogs ((1 - t) • w + t • u) = mid t (ofLogs w) (ofLogs u) := fun w u t => by
    refine Prod.ext rfl ?_
    funext c j
    simp only [ofLogs, mid, gm_exp]; rfl
  have key : ∀ w ∈ {w : Par p m C | Fine K D (ofLogs w)}, ∀ u ∈ {w : Par p m C | Fine K D (ofLogs w)}, ∀ a b : ℝ, 0 ≤ a → 0 ≤ b → a + b = 1 →
      Fine K D (ofLogs (a • w + b • u)) ∧ a * causeLik K D (ofLogs w) + b * causeLik K D (ofLogs u) ≤ causeLik K D (ofLogs (a • w + b • u)) := fun w hw u hu a b ha hb hab => by
    obtain rfl : a = 1 - b := by linarith
    rcases hb.eq_or_lt with h | h
    · subst h; simp only [sub_zero, one_smul, zero_smul, add_zero, one_mul, zero_mul]; exact ⟨hw, le_rfl⟩
    rcases ha.eq_or_lt with h' | h'
    · obtain rfl : b = 1 := by linarith
      simp only [sub_self, one_smul, zero_smul, zero_add, one_mul, zero_mul]; exact ⟨hu, le_rfl⟩
    rw [e]
    exact lik_mid hD h (by linarith) hw hu fun c j => exp_pos _
  exact ⟨fun w hw u hu a b ha hb hab => (key w hw u hu a b ha hb hab).1, fun w hw u hu a b ha hb hab => (key w hw u hu a b ha hb hab).2⟩

/-! ## No lower peak -/

/-- `(1 - exp (-l)) / l`, and 1 at 0. -/
noncomputable def share : ℝ → ℝ := dslope (fun l => 1 - exp (-l)) 0

lemma share_cont : Continuous share := by
  have d : Differentiable ℝ fun l : ℝ => 1 - exp (-l) := by fun_prop
  refine continuous_iff_continuousAt.2 fun l => ?_
  by_cases h : l = 0
  · subst h; exact continuousAt_dslope_same.2 (d 0)
  · exact (continuousAt_dslope_of_ne h).2 (d l).continuousAt

lemma share_eq {l : ℝ} (h : l ≠ 0) : share l = (1 - exp (-l)) / l := by
  rw [share, dslope_of_ne _ h, slope_def_field]; simp

omit [Fintype ι] in
lemma haz_cont (K : Steps m C) (z : Fin p → ℝ) (c : Fin C) (j : Fin m) : Continuous fun x : Par p m C => haz K x z c j := by
  have e : Continuous fun x : Par p m C => exp (x.1 c ⬝ᵥ z) := continuous_exp.comp (continuous_finsetSum _ fun k _ => Continuous.mul (by fun_prop) continuous_const)
  have y : ∀ j, Continuous fun x : Par p m C => x.2 c j := fun j => by fun_prop
  unfold haz
  split_ifs
  · exact (y j).mul e
  · refine Continuous.mul ((y j).sub ?_) e
    rcases K.bef c j with _ | i
    · exact continuous_const
    · exact y i
  · exact continuous_const

omit [Fintype ι] in
lemma lam_cont (K : Steps m C) (z : Fin p → ℝ) (j : Fin m) : Continuous fun x : Par p m C => lam K x z j := continuous_finsetSum _ fun c _ => haz_cont K z c j

omit [Fintype ι] in
lemma upTo_cont (r : CauseRow p m C) (k : ℕ) : Continuous fun x : Par p m C => r.upTo K x k := by
  refine continuous_finsetProd _ fun j _ => ?_
  unfold past; split_ifs
  · exact continuous_const
  · exact continuous_exp.comp (lam_cont K r.z j).neg

omit [Fintype ι] in
lemma fail_cont (z : Fin p → ℝ) (j : Fin m) (c : Fin C) : ContinuousOn (fun x : Par p m C => fail K x z j c) {x | Allowed K x} := by
  by_cases hi : K.inf j
  · have e : ∀ x : Par p m C, fail K x z j c = haz K x z c j / lam K x z j := fun x => by rw [fail, past, ite_eq_left hi, sub_zero, mul_one]
    simp only [e]
    refine (haz_cont K z c j).continuousOn.div (lam_cont K z j).continuousOn fun x hx => ?_
    obtain ⟨c', hm, hp⟩ := hx.2.2 j hi
    refine ((?_ : 0 < haz K x z c' j).trans_le (haz_le hx z c' j)).ne'
    unfold haz; rw [ite_eq_left hm, ite_eq_left hi]; exact mul_pos hp (exp_pos _)
  · refine ((haz_cont K z c j).mul (share_cont.comp (lam_cont K z j))).continuousOn.congr fun x hx => ?_
    change fail K x z j c = haz K x z c j * share (lam K x z j)
    simp only [fail, past, ite_eq_right hi]
    by_cases hl : lam K x z j = 0
    · have : haz K x z c j = 0 := le_antisymm (hl ▸ haz_le hx z c j) (haz_nonneg hx z c j)
      rw [this]; simp
    · rw [share_eq hl]; ring

omit [Fintype ι] in
lemma chance_cont (r : CauseRow p m C) : ContinuousOn (fun x : Par p m C => r.chance K x) {x | Allowed K x} := by
  unfold CauseRow.chance
  rcases r.known with stop | ⟨a, b, Q⟩
  · exact (upTo_cont r stop).continuousOn
  · exact continuousOn_finsetSum _ fun j _ => continuousOn_finsetSum _ fun c _ => (upTo_cont r j).continuousOn.mul (fail_cont r.z j c)

lemma gm_start {a b : ℝ} (ha : 0 ≤ a) (hb : 0 < b) : Tendsto (fun t => gm t a b) (𝓝[>] 0) (𝓝 a) := by
  rcases ha.eq_or_lt with h | h
  · subst h
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [Ioo_mem_nhdsGT (one_pos : (0:ℝ) < 1)] with t ht
    exact (gm_zero_left ht.2).symm
  · have c : Continuous fun t : ℝ => gm t a b := by
      unfold gm
      exact (continuous_const.rpow (by fun_prop) fun _ => .inl h.ne').mul (continuous_const.rpow continuous_id fun _ => .inl hb.ne')
    have := (c.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
    simpa [gm] using this

/-- **Theorem 3** of semiparametric.rst, *so it has no lower peak*: a point that is the best of all near it is the best of all. The hazards are the parameters here, so the first rises of a run may be 0 at the peak, and at the points that it is compared with. -/
theorem causes_no_lower_peak (hD : ∀ i, (D i).Legal K) (hx : Fine K D x) (peak : ∀ᶠ y in 𝓝[{y | Fine K D y}] x, causeLik K D y ≤ causeLik K D x) (hv : Fine K D v) : causeLik K D v ≤ causeLik K D x := by
  -- every point with all gathered hazards above 0
  have main : ∀ u, Fine K D u → (∀ c j, 0 < u.2 c j) → causeLik K D u ≤ causeLik K D x := fun u hu pos => by
    have path : Tendsto (fun t => mid t x u) (𝓝[>] 0) (𝓝[{y | Fine K D y}] x) := by
      refine tendsto_nhdsWithin_iff.2 ⟨Tendsto.prodMk_nhds ?_ ?_, ?_⟩
      · refine tendsto_pi_nhds.2 fun c => tendsto_pi_nhds.2 fun k => ?_
        have c : Continuous fun t : ℝ => (1 - t) * x.1 c k + t * u.1 c k := by fun_prop
        have := (c.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
        simpa using this
      · exact tendsto_pi_nhds.2 fun c => tendsto_pi_nhds.2 fun j => gm_start (hx.1.1 c j) (pos c j)
      · filter_upwards [Ioo_mem_nhdsGT (one_pos : (0:ℝ) < 1)] with t ht
        exact (lik_mid hD ht.1 ht.2 hx hu pos).1
    obtain ⟨t, h1, h2⟩ := ((path.eventually peak).and (Ioo_mem_nhdsGT (one_pos : (0:ℝ) < 1))).exists
    have h3 := (lik_mid hD h2.1 h2.2 hx hu pos).2
    have h4 : t * causeLik K D u ≤ t * causeLik K D x := by linarith
    exact le_of_mul_le_mul_left h4 h2.1
  -- the others are limits of those
  set w : ℝ → Par p m C := fun ε => (v.1, fun c j => v.2 c j + ε)
  have wA : ∀ ε, 0 < ε → Allowed K (w ε) := fun ε hε => by
    refine ⟨fun c j => add_nonneg (hv.1.1 c j) hε.le, fun c j hm hi => ?_, fun j hi => ?_⟩
    · have := hv.1.2.1 c j hm hi
      unfold rise at this ⊢
      revert this
      rcases K.bef c j with _ | i <;> simp only [w, val] <;> intro this <;> linarith
    · obtain ⟨c, hm, hp⟩ := hv.1.2.2 j hi
      exact ⟨c, hm, add_pos hp hε⟩
  have wt : Tendsto w (𝓝[>] 0) (𝓝[{y | Allowed K y}] v) := by
    refine tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩
    · have c : Continuous w := by simp only [w]; fun_prop
      have := (c.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
      simpa [w] using this
    · filter_upwards [self_mem_nhdsWithin] with ε hε using wA ε hε
  have ct : ∀ i, Tendsto (fun ε => (D i).chance K (w ε)) (𝓝[>] 0) (𝓝 ((D i).chance K v)) := fun i => (chance_cont (D i) v hv.1).tendsto.comp wt
  have lt : Tendsto (fun ε => causeLik K D (w ε)) (𝓝[>] 0) (𝓝 (causeLik K D v)) := tendsto_finsetSum _ fun i _ => ((ct i).log (hv.2 i).ne').const_mul _
  refine le_of_tendsto lt ?_
  filter_upwards [self_mem_nhdsWithin, eventually_all.2 fun i => (ct i).eventually_const_lt (hv.2 i)] with ε hε hc
  exact main _ ⟨wA ε hε, hc⟩ fun c j => add_pos_of_nonneg_of_pos (hv.1.1 c j) hε

end Surpyval.SemiparametricCauses

#print axioms Surpyval.SemiparametricCauses.gathered
#print axioms Surpyval.SemiparametricCauses.causes_concave
#print axioms Surpyval.SemiparametricCauses.causes_no_lower_peak
