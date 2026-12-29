import SurpyvalProofs.LimitedShareOneNumber

/-!
# The Exponential and the Rayleigh with a limited share, for units that were looked at once

Theorem 4 of `docs/proofs/limited_share.rst`. At the ages `e` in `E` (all above 0) units were looked at: `f e` is the weight of those found failed, `h e` of those still running. `lookLik` is the log-likelihood, and `oneLik_looked` says that it is that of the rows. `flat` is `L_0`, the highest log-likelihood of a law
with the same chance of failure at every age.
-/

open Real Set Filter Topology

namespace Surpyval.LimitedShareLooked

open FirstPageFamilies LimitedShareRows LimitedShareOneNumber

/-- The log-likelihood at `(p, λ)`. -/
noncomputable def lookLik (g : ℝ → ℝ) (E : Finset ℝ) (f h : ℝ → ℝ) (q : ℝ × ℝ) : ℝ := ∑ e ∈ E, (f e * log (q.1 * oneF g q.2 e) + h e * log (1 - q.1 * oneF g q.2 e))

/-- The data: ages above 0, weights not below 0 and some at each age, some units found failed and some running. -/
structure Looks (E : Finset ℝ) (f h : ℝ → ℝ) : Prop where
  age : ∀ e ∈ E, 0 < e
  f0 : ∀ e ∈ E, 0 ≤ f e
  h0 : ∀ e ∈ E, 0 ≤ h e
  some : ∀ e ∈ E, 0 < f e + h e
  found : 0 < ∑ e ∈ E, f e
  running : 0 < ∑ e ∈ E, h e

/-- `q = n_F / n`. -/
noncomputable def share (E : Finset ℝ) (f h : ℝ → ℝ) : ℝ := (∑ e ∈ E, f e) / (∑ e ∈ E, f e + ∑ e ∈ E, h e)

/-- `L_0`. -/
noncomputable def flat (E : Finset ℝ) (f h : ℝ → ℝ) : ℝ := (∑ e ∈ E, f e) * log (share E f h) + (∑ e ∈ E, h e) * log (1 - share E f h)

/-! ## The rows -/

/-- The age at which a unit was looked at, and its weight as one found failed and as one running. -/
noncomputable def lookAge (u : Units) : ℝ := match u.seen with
  | .failedAt x => x
  | .running x => x
  | .failedBy x => x
  | .failedBetween _ y => y
noncomputable def lookF (u : Units) : ℝ := match u.seen with
  | .running _ => 0
  | _ => u.n
noncomputable def lookH (u : Units) : ℝ := match u.seen with
  | .running _ => u.n
  | _ => 0

/-- What one row adds. -/
noncomputable def rowAdds (g g' : ℝ → ℝ) (q : ℝ × ℝ) (u : Units) : ℝ := u.n * log (match u.seen with
  | .running x => 1 - q.1 * oneF g q.2 x
  | s => q.1 * LS.seenChance (oneF g q.2) (oneDens g g' q.2) s)

lemma oneLik_cons (g g' : ℝ → ℝ) (u : Units) (units : List Units) (q : ℝ × ℝ) : oneLik g g' (u :: units) q = rowAdds g g' q u + oneLik g g' units q := by unfold oneLik; rw [List.map_cons, List.sum_cons]; rfl

lemma look_row {g g' : ℝ → ℝ} (hg : Pace g g') {u : Units} (hu0 : FromZero u ∨ ¬IsFailed u) {q : ℝ × ℝ} : rowAdds g g' q u = lookF u * log (q.1 * oneF g q.2 (lookAge u)) + lookH u * log (1 - q.1 * oneF g q.2 (lookAge u)) := by
  obtain ⟨seen, n⟩ := u
  cases seen with
  | failedAt x => rcases hu0 with h | h <;> [exact absurd h (by simp [FromZero]); exact absurd (fun y => by simp) h]
  | running x => simp [rowAdds, lookF, lookH, lookAge]
  | failedBy x => simp [rowAdds, lookF, lookH, lookAge, LS.seenChance]
  | failedBetween x y =>
    rcases hu0 with h | h
    · have h : x = 0 := h
      subst h; simp [rowAdds, lookF, lookH, lookAge, LS.seenChance, oneF_zero hg]
    · exact absurd (fun y => by simp) h

open Classical in
/-- **The log-likelihood of the rows**, where every row is a range from age 0 or a unit still running, is `lookLik` with the weights at each age. -/
theorem oneLik_looked {g g' : ℝ → ℝ} (hg : Pace g g') {units : List Units} (hu : ∀ u ∈ units, FromZero u ∨ ¬IsFailed u) (q : ℝ × ℝ) {E : Finset ℝ} (hE : ∀ u ∈ units, lookAge u ∈ E) :
    oneLik g g' units q = lookLik g E (fun e => (units.map fun u => if lookAge u = e then lookF u else 0).sum) (fun e => (units.map fun u => if lookAge u = e then lookH u else 0).sum) q := by
  induction units with
  | nil => simp [oneLik, lookLik]
  | cons u units ih =>
    have ih := ih (fun v hv => hu v (List.mem_cons_of_mem _ hv)) fun v hv => hE v (List.mem_cons_of_mem _ hv)
    have hu0 := hu u List.mem_cons_self
    have hE0 := hE u List.mem_cons_self
    rw [oneLik_cons, look_row hg hu0, ih]
    unfold lookLik
    rw [← Finset.add_sum_erase E _ hE0, ← Finset.add_sum_erase E _ hE0]
    simp only [List.map_cons, List.sum_cons, ite_true]
    have e2 : ∀ A : ℝ → ℝ → ℝ → ℝ, ∑ e ∈ E.erase (lookAge u), A ((if lookAge u = e then lookF u else 0) + (units.map fun u => if lookAge u = e then lookF u else 0).sum) ((if lookAge u = e then lookH u else 0) + (units.map fun u => if lookAge u = e then lookH u else 0).sum) e =
        ∑ e ∈ E.erase (lookAge u), A (units.map fun u => if lookAge u = e then lookF u else 0).sum (units.map fun u => if lookAge u = e then lookH u else 0).sum e := fun A => Finset.sum_congr rfl fun e he => by
      have : lookAge u ≠ e := (Finset.mem_erase.mp he).1.symm
      simp [this]
    rw [e2 fun a b e => a * log (q.1 * oneF g q.2 e) + b * log (1 - q.1 * oneF g q.2 e)]
    ring

/-! ## The theorem -/

variable {g g' : ℝ → ℝ} (hg : Pace g g') {E : Finset ℝ} {f h : ℝ → ℝ} (D : Looks E f h)

include D in
lemma share_mem : 0 < share E f h ∧ share E f h < 1 := by
  have h1 := D.found
  have h2 := D.running
  unfold share
  exact ⟨by positivity, by rw [div_lt_one (by positivity)]; linarith⟩

include D in
/-- No constant chance does better than `q`. -/
lemma flat_highest {p : ℝ} (h0 : 0 < p) (h1 : p < 1) : (∑ e ∈ E, f e) * log p + (∑ e ∈ E, h e) * log (1 - p) ≤ flat E f h := by
  obtain ⟨q0, q1⟩ := share_mem D
  have n1 := D.found
  have n2 := D.running
  have a := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos h0 q0)) n1.le
  have b := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos (sub_pos.mpr h1) (sub_pos.mpr q1))) n2.le
  rw [log_div h0.ne' q0.ne'] at a
  rw [log_div (by linarith) (by linarith)] at b
  have e : (∑ e ∈ E, f e) * (p / share E f h - 1) + (∑ e ∈ E, h e) * ((1 - p) / (1 - share E f h) - 1) = 0 := by
    have hq : share E f h = (∑ e ∈ E, f e) / (∑ e ∈ E, f e + ∑ e ∈ E, h e) := rfl
    have hq' : 1 - share E f h = (∑ e ∈ E, h e) / (∑ e ∈ E, f e + ∑ e ∈ E, h e) := by rw [hq]; field_simp; ring
    rw [hq', hq]; field_simp; ring
  unfold flat; linarith

include hg D in
lemma look_share {q : ℝ × ℝ} (hq : q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ)) {e : ℝ} (he : e ∈ E) : 0 < q.1 * oneF g q.2 e ∧ q.1 * oneF g q.2 e < 1 := by
  obtain ⟨a, b⟩ := oneF_mem hg hq.2 (D.age e he)
  exact ⟨mul_pos hq.1.1 a, by nlinarith [hq.1.1, hq.1.2]⟩

include hg D in
lemma continuousOn_lookLik : ContinuousOn (lookLik g E f h) (Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ)) := by
  unfold lookLik
  refine continuousOn_finsetSum _ fun e he => ?_
  have c : ContinuousOn (fun q : ℝ × ℝ => q.1 * oneF g q.2 e) (Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ)) := by unfold oneF; exact (by fun_prop : Continuous fun q : ℝ × ℝ => q.1 * (1 - exp (-(q.2 * g e)))).continuousOn
  exact (continuousOn_const.mul (c.log fun q hq => (look_share hg D hq he).1.ne')).add (continuousOn_const.mul ((continuousOn_const.sub c).log fun q hq => (sub_pos.mpr (look_share hg D hq he).2).ne'))

include hg D in
/-- The levels above `L_0` are closed and bounded. -/
lemma look_levels {c : ℝ} (hc : flat E f h < c) : IsCompact {q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ) | c ≤ lookLik g E f h q} := by
  refine IsSeqCompact.isCompact fun u hu => ?_
  -- a part along which `p` and `e^(-λ)` have limits
  obtain ⟨⟨p, r⟩, hpr, ψ, hψ, ht⟩ := (isCompact_Icc.prod isCompact_Icc : IsCompact (Icc (0 : ℝ) 1 ×ˢ Icc (0 : ℝ) 1)).tendsto_subseq (x := fun k => ((u k).1, exp (-(u k).2))) fun k =>
    ⟨⟨(hu k).1.1.1.le, (hu k).1.1.2⟩, ⟨(exp_pos _).le, exp_le_one_iff.mpr (by have : 0 < (u k).2 := (hu k).1.2; linarith)⟩⟩
  rw [nhds_prod_eq, tendsto_prod_iff'] at ht
  obtain ⟨tp, tr⟩ := ht
  have tp : Tendsto (fun k => (u (ψ k)).1) atTop (𝓝 p) := tp
  have tr : Tendsto (fun k => exp (-(u (ψ k)).2)) atTop (𝓝 r) := tr
  have hp0 : 0 ≤ p := hpr.1.1
  have hr0 : 0 ≤ r := hpr.2.1
  have hr1 : r ≤ 1 := hpr.2.2
  have n1 := D.found
  -- the share failed by each age tends to `p (1 - r ^ g(e))`
  have tG : ∀ e ∈ E, Tendsto (fun k => (u (ψ k)).1 * oneF g (u (ψ k)).2 e) atTop (𝓝 (p * (1 - r ^ g e))) := fun e he => by
    have hge := pace_pos hg (D.age e he)
    have e1 : ∀ lam, oneF g lam e = 1 - exp (-lam) ^ g e := fun lam => by unfold oneF; rw [← exp_mul]; ring_nf
    simp only [e1]
    exact tp.mul (((continuous_rpow_const hge.le).tendsto r |>.comp tr).const_sub 1)
  -- the terms of units found failed are at least `c`, as no term is above 0
  have term0 : ∀ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), ∀ e ∈ E, f e * log (q.1 * oneF g q.2 e) ≤ 0 ∧ h e * log (1 - q.1 * oneF g q.2 e) ≤ 0 := fun q hq e he => by
    obtain ⟨a, b⟩ := look_share hg D hq he
    exact ⟨mul_nonpos_of_nonneg_of_nonpos (D.f0 e he) (log_nonpos a.le b.le), mul_nonpos_of_nonneg_of_nonpos (D.h0 e he) (log_nonpos (by linarith) (by linarith))⟩
  obtain ⟨e0, he0, hf0⟩ : ∃ e ∈ E, 0 < f e := by
    by_contra hn; push Not at hn
    exact absurd (Finset.sum_nonpos hn) (not_le.mpr n1)
  have low : ∀ k, exp (c / f e0) ≤ (u (ψ k)).1 * oneF g (u (ψ k)).2 e0 := fun k => by
    obtain ⟨a, -⟩ := look_share hg D (hu (ψ k)).1 he0
    have h1 : lookLik g E f h (u (ψ k)) ≤ f e0 * log ((u (ψ k)).1 * oneF g (u (ψ k)).2 e0) := by
      unfold lookLik
      rw [← Finset.add_sum_erase E _ he0]
      have h2 : ∑ e ∈ E.erase e0, (f e * log ((u (ψ k)).1 * oneF g (u (ψ k)).2 e) + h e * log (1 - (u (ψ k)).1 * oneF g (u (ψ k)).2 e)) ≤ 0 := Finset.sum_nonpos fun e he => by
        have := term0 _ (hu (ψ k)).1 e (Finset.mem_of_mem_erase he); linarith [this.1, this.2]
      linarith [(term0 _ (hu (ψ k)).1 e0 he0).2]
    rw [← le_log_iff_exp_le a, div_le_iff₀ hf0]
    linarith [(hu (ψ k)).2]
  have hlim := ge_of_tendsto' (tG e0 he0) low
  have hpos : 0 < p * (1 - r ^ g e0) := (exp_pos _).trans_le hlim
  have hp : 0 < p := lt_of_le_of_ne hp0 fun e => by rw [← e] at hpos; simp at hpos
  have hr1' : r < 1 := lt_of_le_of_ne hr1 fun e => by rw [e] at hpos; simp at hpos
  -- `λ` does not go to infinity: the log-likelihood would tend to one of a constant chance
  have hr : 0 < r := by
    refine lt_of_le_of_ne hr0 fun e => ?_
    rw [← e] at tG
    have tG' : ∀ e ∈ E, Tendsto (fun k => (u (ψ k)).1 * oneF g (u (ψ k)).2 e) atTop (𝓝 p) := fun e he => by
      have := tG e he
      rwa [zero_rpow (pace_pos hg (D.age e he)).ne', sub_zero, mul_one] at this
    -- `p` is below 1, as some unit is still running
    obtain ⟨e1, he1, hh1⟩ : ∃ e ∈ E, 0 < h e := by
      by_contra hn; push Not at hn
      exact absurd (Finset.sum_nonpos hn) (not_le.mpr D.running)
    have low' : ∀ k, exp (c / h e1) ≤ 1 - (u (ψ k)).1 * oneF g (u (ψ k)).2 e1 := fun k => by
      obtain ⟨-, a⟩ := look_share hg D (hu (ψ k)).1 he1
      have h1 : lookLik g E f h (u (ψ k)) ≤ h e1 * log (1 - (u (ψ k)).1 * oneF g (u (ψ k)).2 e1) := by
        unfold lookLik
        rw [← Finset.add_sum_erase E _ he1]
        have h2 : ∑ e ∈ E.erase e1, (f e * log ((u (ψ k)).1 * oneF g (u (ψ k)).2 e) + h e * log (1 - (u (ψ k)).1 * oneF g (u (ψ k)).2 e)) ≤ 0 := Finset.sum_nonpos fun e he => by
          have := term0 _ (hu (ψ k)).1 e (Finset.mem_of_mem_erase he); linarith [this.1, this.2]
        linarith [(term0 _ (hu (ψ k)).1 e1 he1).1]
      rw [← le_log_iff_exp_le (by linarith), div_le_iff₀ hh1]
      linarith [(hu (ψ k)).2]
    have hp1 : p < 1 := by
      have := ge_of_tendsto' ((tG' e1 he1).const_sub 1) low'
      linarith [exp_pos (c / h e1)]
    have lim : Tendsto (fun k => lookLik g E f h (u (ψ k))) atTop (𝓝 (∑ e ∈ E, (f e * log p + h e * log (1 - p)))) := by
      unfold lookLik
      refine tendsto_finsetSum _ fun e he => ?_
      exact (((continuousAt_log hp.ne').tendsto.comp (tG' e he)).const_mul (f e)).add (((continuousAt_log (by linarith : (1 : ℝ) - p ≠ 0)).tendsto.comp ((tG' e he).const_sub 1)).const_mul (h e))
    have h1 := ge_of_tendsto' lim fun k => (hu (ψ k)).2
    rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul] at h1
    linarith [flat_highest D hp hp1]
  -- so there is a limit among the members
  have tl : Tendsto (fun k => (u (ψ k)).2) atTop (𝓝 (-log r)) := by
    have := ((continuousAt_log hr.ne').tendsto.comp tr).neg
    refine this.congr fun k => ?_
    simp
  have hmem : (p, -log r) ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ) := ⟨⟨hp, hpr.1.2⟩, by have := log_neg hr hr1'; simp only [mem_Ioi]; linarith⟩
  have tq : Tendsto (u ∘ ψ) atTop (𝓝 (p, -log r)) := by rw [nhds_prod_eq]; exact tp.prodMk tl
  refine ⟨_, ⟨hmem, ?_⟩, ψ, hψ, tq⟩
  have hin : Tendsto (u ∘ ψ) atTop (𝓝[Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ)] (p, -log r)) := tendsto_nhdsWithin_iff.mpr ⟨tq, Eventually.of_forall fun k => (hu (ψ k)).1⟩
  exact ge_of_tendsto' ((continuousOn_lookLik hg D _ hmem).tendsto.comp hin) fun k => (hu (ψ k)).2

include hg D in
/-- Members come as near to `L_0` as wanted. -/
lemma near_flat {x : ℝ} (hx : x < flat E f h) : ∃ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), x < lookLik g E f h q := by
  obtain ⟨q0, q1⟩ := share_mem D
  have tG : ∀ e ∈ E, Tendsto (fun lam => share E f h * oneF g lam e) atTop (𝓝 (share E f h)) := fun e he => by
    have := ((tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (pace_pos hg (D.age e he)))).const_sub 1).const_mul (share E f h)
    simpa [oneF, Function.comp_def] using this
  have lim : Tendsto (fun lam => lookLik g E f h (share E f h, lam)) atTop (𝓝 (flat E f h)) := by
    have : flat E f h = ∑ e ∈ E, (f e * log (share E f h) + h e * log (1 - share E f h)) := by rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul]; rfl
    rw [this]; unfold lookLik
    refine tendsto_finsetSum _ fun e he => ?_
    exact (((continuousAt_log q0.ne').tendsto.comp (tG e he)).const_mul (f e)).add (((continuousAt_log (by linarith : (1 : ℝ) - share E f h ≠ 0)).tendsto.comp ((tG e he).const_sub 1)).const_mul (h e))
  obtain ⟨lam, h1, h2⟩ := ((lim.eventually (lt_mem_nhds hx)).and (eventually_gt_atTop 0)).exists
  exact ⟨(share E f h, lam), ⟨⟨q0, q1.le⟩, h2⟩, h1⟩

include hg D in
/-- **Theorem 4, 1** of limited_share.rst: there is a highest point if and only if some member has `ℓ ≥ L_0`. -/
theorem limited_share_look_iff : (∃ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), ∀ q' ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), lookLik g E f h q' ≤ lookLik g E f h q) ↔ ∃ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), flat E f h ≤ lookLik g E f h q := by
  constructor
  · rintro ⟨q, hq, ht⟩
    refine ⟨q, hq, ?_⟩
    by_contra hlt
    obtain ⟨q', hq', h'⟩ := near_flat hg D (not_le.mp hlt)
    exact absurd (ht q' hq') (not_le.mpr h')
  · rintro ⟨q0, hq0, hle⟩
    by_cases hmore : ∃ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), flat E f h < lookLik g E f h q
    · obtain ⟨q1, hq1, hlt⟩ := hmore
      obtain ⟨q, hq, hmax⟩ := (look_levels hg D hlt).exists_isMaxOn ⟨q1, hq1, le_rfl⟩ ((continuousOn_lookLik hg D).mono fun q hq => hq.1)
      refine ⟨q, hq.1, fun q' hq' => ?_⟩
      by_cases h' : lookLik g E f h q1 ≤ lookLik g E f h q'
      · exact hmax ⟨hq', h'⟩
      · exact (not_le.mp h').le.trans (hmax ⟨hq1, le_rfl⟩)
    · push Not at hmore
      exact ⟨q0, hq0, fun q' hq' => (hmore q' hq').trans hle⟩

include hg D in
/-- **Theorem 4, 2**: there is one if the share found failed at the youngest age `e_1` is below the share over all. -/
theorem limited_share_look_young {e1 : ℝ} (he1 : e1 ∈ E) (hmin : ∀ e ∈ E, e1 ≤ e) (hlt : f e1 / (f e1 + h e1) < share E f h) :
    ∃ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), ∀ q' ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), lookLik g E f h q' ≤ lookLik g E f h q := by
  obtain ⟨q0, q1⟩ := share_mem D
  set s := share E f h with hs
  have q1' : 0 < 1 - s := by linarith
  -- what an age adds, as a function of `ε = e^(-λ g(e))`
  set φ : ℝ → ℝ → ℝ := fun e y => f e * log (1 - y) + h e * log (1 + s / (1 - s) * y) with hφ
  have hd : ∀ e, HasDerivAt (φ e) (h e * (s / (1 - s)) - f e) 0 := fun e => by
    have d1 : HasDerivAt (fun y : ℝ => 1 - y) (-1) 0 := by simpa using (hasDerivAt_id (0 : ℝ)).const_sub 1
    have d2 : HasDerivAt (fun y : ℝ => 1 + s / (1 - s) * y) (s / (1 - s)) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).const_mul (s / (1 - s))).const_add 1
    refine (((d1.log (by norm_num)).const_mul (f e)).add ((d2.log (by norm_num)).const_mul (h e))).congr_deriv ?_
    norm_num; ring
  have h00 : ∀ e, φ e 0 = 0 := fun e => by simp [hφ]
  have eq : ∀ lam, 0 < lam → lookLik g E f h (s, lam) = flat E f h + ∑ e ∈ E, φ e (exp (-(lam * g e))) := fun lam hl => by
    have : flat E f h = ∑ e ∈ E, (f e * log s + h e * log (1 - s)) := by rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul]; rfl
    rw [this, ← Finset.sum_add_distrib]; unfold lookLik
    refine Finset.sum_congr rfl fun e he => ?_
    have hge := mul_pos hl (pace_pos hg (D.age e he))
    have y1 : exp (-(lam * g e)) < 1 := exp_lt_one_iff.mpr (by linarith)
    have y0 := exp_pos (-(lam * g e))
    simp only [hφ, oneF]
    have e2 : 1 - s * (1 - exp (-(lam * g e))) = (1 - s) * (1 + s / (1 - s) * exp (-(lam * g e))) := by field_simp; ring
    rw [log_mul q0.ne' (by linarith), e2, log_mul q1'.ne' (by positivity)]; ring
  -- each `φ(ε_e) / ε_1` has a limit: the slope at 0 for `e_1`, and 0 for the others
  have hg1 := pace_pos hg (D.age e1 he1)
  have t0 : ∀ e ∈ E, Tendsto (fun lam => exp (-(lam * g e))) atTop (𝓝[≠] 0) := fun e he => by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, Eventually.of_forall fun lam => (exp_pos _).ne'⟩
    exact tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (pace_pos hg (D.age e he)))
  have lim : Tendsto (fun lam => (∑ e ∈ E, φ e (exp (-(lam * g e)))) / exp (-(lam * g e1))) atTop (𝓝 (h e1 * (s / (1 - s)) - f e1)) := by
    have e3 : ∀ lam, (∑ e ∈ E, φ e (exp (-(lam * g e)))) / exp (-(lam * g e1)) = ∑ e ∈ E, φ e (exp (-(lam * g e))) / exp (-(lam * g e)) * exp (-(lam * (g e - g e1))) := fun lam => by
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun e _ => ?_
      have : exp (-(lam * (g e - g e1))) = exp (-(lam * g e)) / exp (-(lam * g e1)) := by rw [← exp_sub]; ring_nf
      rw [this]; have := exp_pos (-(lam * g e)); field_simp
    simp only [e3]
    have e4 : h e1 * (s / (1 - s)) - f e1 = ∑ e ∈ E, (h e * (s / (1 - s)) - f e) * if e = e1 then 1 else 0 := by
      simp only [mul_ite, mul_one, mul_zero]; rw [Finset.sum_ite_eq' E e1]; simp [he1]
    rw [e4]
    refine tendsto_finsetSum _ fun e he => Tendsto.mul ?_ ?_
    · have := (hasDerivAt_iff_tendsto_slope.mp (hd e)).comp (t0 e he)
      refine this.congr fun lam => ?_
      simp only [Function.comp, slope_def_field, h00, sub_zero]
    · split_ifs with hee
      · rw [hee]; simp
      · have hlt : g e1 < g e := hg.mono (le_of_lt (D.age e1 he1)) (le_of_lt (D.age e he)) (lt_of_le_of_ne (hmin e he) (Ne.symm hee))
        exact tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (sub_pos.mpr hlt))
  have hbr : 0 < h e1 * (s / (1 - s)) - f e1 := by
    have h1 := D.some e1 he1
    rw [div_lt_iff₀ h1] at hlt
    rw [mul_div_assoc', sub_pos, lt_div_iff₀ q1']; linarith
  obtain ⟨lam, h1, h2⟩ := ((lim.eventually (lt_mem_nhds hbr)).and (eventually_gt_atTop 0)).exists
  have h3 : 0 < ∑ e ∈ E, φ e (exp (-(lam * g e))) := (div_pos_iff_of_pos_right (exp_pos _)).mp h1
  exact (limited_share_look_iff hg D).mpr ⟨(s, lam), ⟨⟨q0, q1.le⟩, h2⟩, by rw [eq lam h2]; linarith⟩

/-- Sums by parts: if all sums `D_k` of the first `d` are at least 0 and that of all is 0, and `G` rises, `Σ G d ≤ 0`. -/
lemma sum_parts (E : Finset ℝ) {G d : ℝ → ℝ} (hG : MonotoneOn G E) (hd : ∀ y ∈ E, 0 ≤ ∑ e ∈ E with e ≤ y, d e) : ∀ m, (∀ e ∈ E, G e ≤ m) → ∑ e ∈ E, G e * d e ≤ m * ∑ e ∈ E, d e := by
  classical
  induction E using Finset.induction_on_max with
  | empty => simp
  | insert a s ha ih =>
    intro m hm
    have has : a ∉ s := fun h => lt_irrefl _ (ha a h)
    have hs : ∀ y ∈ s, 0 ≤ ∑ e ∈ s with e ≤ y, d e := fun y hy => by
      have := hd y (Finset.mem_insert_of_mem hy)
      rwa [Finset.filter_insert, ite_eq_right (not_le.mpr (ha y hy))] at this
    have h1 := ih (hG.mono fun x hx => Finset.mem_insert_of_mem hx) hs (G a) fun e he => hG (Finset.mem_insert_of_mem he) (Finset.mem_insert_self _ _) (ha e he).le
    have h2 := hd a (Finset.mem_insert_self _ _)
    rw [Finset.filter_true_of_mem fun e he => by rcases Finset.mem_insert.mp he with rfl | he; exacts [le_rfl, (ha e he).le]] at h2
    rw [Finset.sum_insert has] at h2 ⊢
    rw [Finset.sum_insert has]
    have h3 := mul_le_mul_of_nonneg_right (hm a (Finset.mem_insert_self _ _)) h2
    nlinarith

include hg D in
/-- **Theorem 4, 3**: let the share found failed among the units looked at up to each age be at least `q`. Then no member is above `L_0`; with two ages or more there is no highest point; and with one age every member with `p G(e_1) = q` has the highest value, one for each `p` above `q`. -/
theorem limited_share_look_falling (hq : ∀ y ∈ E, share E f h ≤ (∑ e ∈ E with e ≤ y, f e) / (∑ e ∈ E with e ≤ y, f e + ∑ e ∈ E with e ≤ y, h e)) :
    (∀ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), lookLik g E f h q ≤ flat E f h) ∧
    (1 < E.card → ¬∃ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), ∀ q' ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), lookLik g E f h q' ≤ lookLik g E f h q) ∧
    (E.card = 1 → ∀ p, share E f h < p → p ≤ 1 → ∃ lam, 0 < lam ∧ lookLik g E f h (p, lam) = flat E f h) := by
  classical
  obtain ⟨q0, q1⟩ := share_mem D
  set s := share E f h with hs
  have q1' : 0 < 1 - s := by linarith
  have mono : ∀ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), ∀ x ∈ E, ∀ y ∈ E, x < y → q.1 * oneF g q.2 x < q.1 * oneF g q.2 y := fun q hq x hx y hy hxy => by
    have h1 := mul_lt_mul_of_pos_left (hg.mono (le_of_lt (D.age x hx)) (le_of_lt (D.age y hy)) hxy) (show 0 < q.2 from hq.2)
    exact mul_lt_mul_of_pos_left (by unfold oneF; linarith [exp_lt_exp.mpr (neg_lt_neg h1)]) hq.1.1
  -- the log below its tangents, and strictly where they do not touch
  have tang : ∀ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), ∀ e ∈ E, (f e * log (q.1 * oneF g q.2 e) + h e * log (1 - q.1 * oneF g q.2 e)) ≤ (f e * log s + h e * log (1 - s)) + (q.1 * oneF g q.2 e - s) * (f e / s - h e / (1 - s)) ∧
      (q.1 * oneF g q.2 e ≠ s → (f e * log (q.1 * oneF g q.2 e) + h e * log (1 - q.1 * oneF g q.2 e)) < (f e * log s + h e * log (1 - s)) + (q.1 * oneF g q.2 e - s) * (f e / s - h e / (1 - s))) := fun q hq e he => by
    obtain ⟨a, b⟩ := look_share hg D hq he
    set G := q.1 * oneF g q.2 e
    have x1 := D.f0 e he
    have x2 := D.h0 e he
    have a1 := log_le_sub_one_of_pos (div_pos a q0)
    have a2 := log_le_sub_one_of_pos (div_pos (sub_pos.mpr b) q1')
    rw [log_div a.ne' q0.ne'] at a1
    rw [log_div (by linarith) q1'.ne'] at a2
    have e1 : (G - s) * (f e / s - h e / (1 - s)) = f e * (G / s - 1) + h e * ((1 - G) / (1 - s) - 1) := by field_simp; ring
    rw [e1]
    refine ⟨by nlinarith [mul_le_mul_of_nonneg_left a1 x1, mul_le_mul_of_nonneg_left a2 x2], fun hne => ?_⟩
    have b1 := log_lt_sub_one_of_pos (div_pos a q0) (by rw [ne_eq, div_eq_one_iff_eq q0.ne']; exact hne)
    have b2 := log_lt_sub_one_of_pos (div_pos (sub_pos.mpr b) q1') (by rw [ne_eq, div_eq_one_iff_eq q1'.ne']; exact fun h => hne (by linarith))
    rw [log_div a.ne' q0.ne'] at b1
    rw [log_div (by linarith) q1'.ne'] at b2
    rcases eq_or_lt_of_le x1 with hf | hf
    · have hh : 0 < h e := by have := D.some e he; linarith
      nlinarith [mul_lt_mul_of_pos_left b2 hh]
    · nlinarith [mul_lt_mul_of_pos_left b1 hf, mul_le_mul_of_nonneg_left a2 x2]
  have hflat : flat E f h = ∑ e ∈ E, (f e * log s + h e * log (1 - s)) := by rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul]; rfl
  -- the sum of the tangents is at most 0
  have dsum : ∑ e ∈ E, (f e / s - h e / (1 - s)) = 0 := by
    rw [Finset.sum_sub_distrib, ← Finset.sum_div, ← Finset.sum_div]
    have n1 := D.found; have n2 := D.running
    have hq1 : s = (∑ e ∈ E, f e) / (∑ e ∈ E, f e + ∑ e ∈ E, h e) := rfl
    have hq2 : 1 - s = (∑ e ∈ E, h e) / (∑ e ∈ E, f e + ∑ e ∈ E, h e) := by rw [hq1]; field_simp; ring
    rw [hq2, hq1]; field_simp; ring
  have dpart : ∀ y ∈ E, 0 ≤ ∑ e ∈ E with e ≤ y, (f e / s - h e / (1 - s)) := fun y hy => by
    have h1 := hq y hy
    have a : ∀ e ∈ E.filter (· ≤ y), 0 ≤ f e ∧ 0 ≤ h e := fun e he => ⟨D.f0 e (Finset.mem_filter.mp he).1, D.h0 e (Finset.mem_filter.mp he).1⟩
    have n0 : 0 < ∑ e ∈ E with e ≤ y, f e + ∑ e ∈ E with e ≤ y, h e := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_pos (fun e he => D.some e (Finset.mem_filter.mp he).1) ⟨y, Finset.mem_filter.mpr ⟨hy, le_rfl⟩⟩
    rw [le_div_iff₀ n0] at h1
    rw [Finset.sum_sub_distrib, ← Finset.sum_div, ← Finset.sum_div, sub_nonneg, div_le_div_iff₀ q1' q0]
    linarith
  have tle : ∀ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), ∑ e ∈ E, (q.1 * oneF g q.2 e - s) * (f e / s - h e / (1 - s)) ≤ 0 := fun q hq => by
    have h1 := sum_parts E (G := fun e => q.1 * oneF g q.2 e) (d := fun e => f e / s - h e / (1 - s)) (fun x hx y hy hxy => by
      rcases eq_or_lt_of_le hxy with rfl | h'
      · exact le_rfl
      · exact (mono q hq x hx y hy h').le) dpart 1 fun e he => (look_share hg D hq he).2.le
    have e1 : ∑ e ∈ E, (q.1 * oneF g q.2 e - s) * (f e / s - h e / (1 - s)) = ∑ e ∈ E, q.1 * oneF g q.2 e * (f e / s - h e / (1 - s)) - s * ∑ e ∈ E, (f e / s - h e / (1 - s)) := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun e _ => by ring
    rw [e1, dsum]
    rw [dsum] at h1; linarith
  have upper : ∀ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), lookLik g E f h q ≤ flat E f h := fun q hq => by
    have h1 : lookLik g E f h q ≤ ∑ e ∈ E, ((f e * log s + h e * log (1 - s)) + (q.1 * oneF g q.2 e - s) * (f e / s - h e / (1 - s))) := Finset.sum_le_sum fun e he => (tang q hq e he).1
    rw [Finset.sum_add_distrib, ← hflat] at h1
    linarith [tle q hq]
  refine ⟨upper, fun hcard hbest => ?_, fun hcard p hp hp1 => ?_⟩
  · obtain ⟨q, hq', hle⟩ := (limited_share_look_iff hg D).mp hbest
    obtain ⟨x, hx, y, hy, hxy⟩ := Finset.one_lt_card.mp hcard
    -- the shares at the two ages differ, so one is not `q`
    have hne : ∃ e ∈ E, q.1 * oneF g q.2 e ≠ s := by
      by_contra hall; push Not at hall
      rcases lt_or_gt_of_ne hxy with h' | h'
      · exact absurd (mono q hq' x hx y hy h') (by rw [hall x hx, hall y hy]; exact lt_irrefl _)
      · exact absurd (mono q hq' y hy x hx h') (by rw [hall x hx, hall y hy]; exact lt_irrefl _)
    obtain ⟨e, he, hne⟩ := hne
    have h1 : lookLik g E f h q < ∑ e ∈ E, ((f e * log s + h e * log (1 - s)) + (q.1 * oneF g q.2 e - s) * (f e / s - h e / (1 - s))) := Finset.sum_lt_sum (fun e he => (tang q hq' e he).1) ⟨e, he, (tang q hq' e he).2 hne⟩
    rw [Finset.sum_add_distrib, ← hflat] at h1
    linarith [tle q hq']
  · obtain ⟨e1, he1⟩ := Finset.card_eq_one.mp hcard
    have hm : e1 ∈ E := by rw [he1]; simp
    have hp0 : 0 < p := q0.trans hp
    have hg1 := pace_pos hg (D.age e1 hm)
    have r1 : 0 < 1 - s / p := by have : s / p < 1 := (div_lt_one hp0).mpr hp; linarith
    have r2 : 1 - s / p < 1 := by have := div_pos q0 hp0; linarith
    refine ⟨-log (1 - s / p) / g e1, div_pos (neg_pos.mpr (log_neg r1 r2)) hg1, ?_⟩
    have e2 : p * oneF g (-log (1 - s / p) / g e1) e1 = s := by
      unfold oneF
      rw [div_mul_cancel₀ _ hg1.ne', neg_neg, exp_log r1]; field_simp; ring
    rw [hflat, lookLik, he1]
    simp only [Finset.sum_singleton]
    rw [e2]

end Surpyval.LimitedShareLooked

#print axioms Surpyval.LimitedShareLooked.limited_share_look_iff
#print axioms Surpyval.LimitedShareLooked.limited_share_look_young
#print axioms Surpyval.LimitedShareLooked.limited_share_look_falling
