import SurpyvalProofs.CountsTrials
import SurpyvalProofs.CountsSeen

/-!
# Is there a best BetaGeometric?

**Theorems 6 and 7** of `docs/proofs/counts.rst`. A BetaGeometric is given by `pi = a / (a + b)` in `(0, 1)` and `theta = 1 / (a + b) > 0`. Theorem 6 (b) allows a late entry.

* `wide pi tau j`: the chance to pass trial `j` with `theta = tau / (1 - tau)`. It is continuous on the closed square `0 ≤ pi ≤ 1`, `0 ≤ tau ≤ 1`, whose sides are the edges: at `pi = 0` a row that ends is impossible, at `pi = 1` one that passed its first trial, at `tau = 0` it is the Geometric with `p = pi`, and at `tau = 1` it is `N_w` with `w = 1 - pi`.
* (a) `betaGeo_none_certain`; (b) `betaGeo_best_iff`; Theorem 7: `betaGeo_seen`.
-/

open Real Set Filter Topology

namespace Surpyval.CountsBetaExists

open CountsDefinitions CountsOneNumber CountsLaws CountsMembers CountsPoissonGeometric CountsTrials CountsSeen

variable {rows : List Row}

/-- **Theorem 6 (a)** of counts.rst. Without late entry there is no best BetaGeometric if no row ends, or if no row starts late. -/
theorem betaGeo_none_certain (hr : PlainRows rows) (hne : rows ≠ []) (h : (∀ r ∈ rows, ¬r.StartsLate) ∨ ∀ r ∈ rows, ¬r.Ends) : ¬∃ x, Highest (fun x : ℝ × ℝ => lik rows (betaGeo x.1 x.2)) BetaSet x := by
  have small : ∀ᶠ p in 𝓝[>] (0:ℝ), p ∈ Ioo (0:ℝ) 1 := Ioo_mem_nhdsGT one_pos
  have id' : Tendsto (fun p : ℝ => p) (𝓝[>] 0) (𝓝 0) := tendsto_nhdsWithin_of_tendsto_nhds tendsto_id
  have below : ∀ x ∈ BetaSet, lik rows (betaGeo x.1 x.2) < 1 := fun x hx => (betaGeo_law hx.1 hx.2.1 hx.2.2).lik_lt_one hr hne
  have pass : ∀ {u : ℝ → ℝ} {c : ℝ}, Tendsto u (𝓝[>] 0) (𝓝 c) → ∀ y, Tendsto (fun p => betaGeo (u p) 1 y) (𝓝[>] 0) (𝓝 (betaGeo c 1 y)) := fun hu y => by
    unfold betaGeo passes
    exact (tendsto_finsetProd _ fun j _ => ((hu.const_sub 1).add_const _).div_const _).mul ((((hu.const_sub 1).add_const _).div_const _).const_sub 1)
  rcases h with h | h
  · refine none_of_limit (k := 𝓝[>] (0:ℝ)) (F := fun p => (1 - p, 1)) below (small.mono fun p hp => ⟨by simpa using hp.2, by simpa using hp.1, one_pos⟩) ?_
    have key : Tendsto (fun p : ℝ => lik rows (betaGeo (1 - p) 1)) (𝓝[>] 0) (𝓝 (lik rows (neverOr 0))) := lik_tendsto hr fun y => ?_
    · rw [lik_all_zero hr h] at key; exact key
    have e : betaGeo (1 - 0) 1 y = neverOr 0 y := by
      cases y with
      | zero => simp [betaGeo, passes, neverOr]
      | succ y => rw [betaGeo, Finset.prod_range_succ']; simp [passes, neverOr]
    have := pass (u := fun p => 1 - p) (id'.const_sub 1) y
    rw [e] at this; exact this
  · refine none_of_limit (k := 𝓝[>] (0:ℝ)) (F := fun p => (p, 1)) below (small.mono fun p hp => ⟨hp.1, hp.2, one_pos⟩) ?_
    have key : Tendsto (fun p : ℝ => lik rows (betaGeo p 1)) (𝓝[>] 0) (𝓝 (lik rows (neverOr 1))) := lik_tendsto hr fun y => ?_
    · rw [lik_never hr h] at key; exact key
    have e : betaGeo 0 1 y = neverOr 1 y := by
      have : ∀ j : ℕ, passes 0 1 j = 1 := fun j => by have := one_sub_passes (pi := 0) (theta := 1) zero_le_one j; simp at this; linarith
      simp [betaGeo, this, neverOr]
    have := pass (u := fun p => p) id' y
    rw [e] at this; exact this

/-! ## The closed square -/

/-- The chance to pass trial `j`, with `theta = tau / (1 - tau)`. -/
noncomputable def wide (pi tau : ℝ) (j : ℕ) : ℝ := if j = 0 then 1 - pi else 1 - pi * (1 - tau) / (1 - tau + j * tau)

/-- The closed square. -/
def Square : Set (ℝ × ℝ) := Icc 0 1 ×ˢ Icc 0 1

lemma wide_continuous (j : ℕ) : ContinuousOn (fun x : ℝ × ℝ => wide x.1 x.2 j) Square := by
  unfold wide
  split_ifs with h
  · fun_prop
  · have h1 : ContinuousOn (fun x : ℝ × ℝ => x.1 * (1 - x.2)) Square := by fun_prop
    have h2 : ContinuousOn (fun x : ℝ × ℝ => 1 - x.2 + (j:ℝ) * x.2) Square := by fun_prop
    refine continuousOn_const.sub (h1.div h2 ?_)
    rintro x ⟨-, h0, h1⟩
    have hj : (1:ℝ) ≤ j := by exact_mod_cast Nat.pos_of_ne_zero h
    have : 0 < 1 - x.2 + j * x.2 := by nlinarith
    exact this.ne'

lemma wide_member {pi theta : ℝ} (ht : 0 ≤ theta) : wide pi (theta / (1 + theta)) = passes pi theta := by
  ext j
  have h1 : 0 < 1 + theta := by positivity
  have h2 : 0 < 1 + (j:ℝ) * theta := by positivity
  unfold wide passes
  split_ifs with h
  · simp [h]
  · have e : 1 - theta / (1 + theta) = 1 / (1 + theta) := by field_simp; ring
    rw [e]
    have e2 : 1 / (1 + theta) + (j:ℝ) * (theta / (1 + theta)) = (1 + j * theta) / (1 + theta) := by field_simp
    rw [e2]; field_simp; ring

lemma wide_geometric (pi : ℝ) : wide pi 0 = fun _ => 1 - pi := by ext j; simp [wide]

lemma wide_neverOr (pi : ℝ) : wide pi 1 = fun j => if j = 0 then 1 - pi else 1 := by ext j; simp [wide]

/-- The likelihood on the closed square. -/
noncomputable def L (rows : List Row) (x : ℝ × ℝ) : ℝ := allKnown rows (wide x.1 x.2)

lemma L_member (hr : Late rows) {pi theta : ℝ} (h1 : pi < 1) (ht : 0 ≤ theta) : L rows (pi, theta / (1 + theta)) = lik rows (betaGeo pi theta) := by
  rw [betaGeo_trials, lik_byTrials hr fun r _ => (Finset.prod_pos fun j _ => passes_pos h1 ht j).ne', L, wide_member ht]

lemma L_geometric (hr : Late rows) {p : ℝ} (h1 : p < 1) : L rows (p, 0) = lik rows (geometric p) := by
  rw [geometric_trials, lik_byTrials hr fun r _ => (Finset.prod_pos fun j _ => sub_pos.2 h1).ne', L, wide_geometric]

lemma L_neverOr (hr : Late rows) {w : ℝ} (h0 : 0 < w) : L rows (1 - w, 1) = lik rows (neverOr w) := by
  rw [neverOr_trials, lik_byTrials hr fun r _ => (Finset.prod_pos fun j _ => by split_ifs <;> simp [h0]).ne', L, wide_neverOr, sub_sub_cancel]

lemma L_zero (hr : Late rows) {r : Row} (m : r ∈ rows) (h : r.Ends) (tau : ℝ) : L rows (0, tau) = 0 := by
  refine allKnown_zero hr m ?_
  have : ∀ j, wide 0 tau j = 1 := fun j => by simp [wide]
  simp [known, h.ne, this]

lemma L_one (hr : Late rows) {r : Row} (m : r ∈ rows) (h : r.StartsLate) (h0 : r.e = 0) (tau : ℝ) : L rows (1, tau) = 0 := by
  refine allKnown_zero hr m ?_
  rw [known, Finset.prod_eq_zero (Finset.mem_Ico.2 ⟨h0.le, h⟩) (by simp [wide]), zero_mul]

lemma member_pos (hr : Late rows) {x : ℝ × ℝ} (hx : x ∈ BetaSet) : 0 < lik rows (betaGeo x.1 x.2) := (betaGeo_law hx.1 hx.2.1 hx.2.2).lik_pos hr.legal

/-- An edge law is a limit of members, so no member is best that is below one. -/
lemma edge_le (hr : Late rows) {x : ℝ × ℝ} (hx : Highest (fun x : ℝ × ℝ => lik rows (betaGeo x.1 x.2)) BetaSet x) {pi tau : ℝ} (h : pi ∈ Ioo (0:ℝ) 1) (ht : tau ∈ Icc (0:ℝ) 1) : L rows (pi, tau) ≤ lik rows (betaGeo x.1 x.2) := by
  -- along `tau' = tau + s (1 / 2 - tau)`, `s → 0`
  have small : ∀ᶠ p in 𝓝[>] (0:ℝ), p ∈ Ioo (0:ℝ) 1 := Ioo_mem_nhdsGT one_pos
  have inside : ∀ s ∈ Ioo (0:ℝ) 1, tau + s * (1 / 2 - tau) ∈ Ioo (0:ℝ) 1 := fun s hs => ⟨by nlinarith [hs.1, hs.2, ht.1, ht.2], by nlinarith [hs.1, hs.2, ht.1, ht.2]⟩
  have lim : Tendsto (fun s : ℝ => (pi, tau + s * (1 / 2 - tau))) (𝓝[>] 0) (𝓝[Square] (pi, tau)) := by
    refine tendsto_nhdsWithin_iff.2 ⟨?_, small.mono fun s hs => ⟨⟨h.1.le, h.2.le⟩, (inside s hs).1.le, (inside s hs).2.le⟩⟩
    have : Continuous fun s : ℝ => (pi, tau + s * (1 / 2 - tau)) := by fun_prop
    simpa using (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
  have hc := (allKnown_continuous hr wide_continuous (pi, tau) ⟨⟨h.1.le, h.2.le⟩, ht⟩).tendsto.comp lim
  refine le_of_tendsto hc (small.mono fun s hs => ?_)
  obtain ⟨a, b⟩ := inside s hs
  set t := tau + s * (1 / 2 - tau)
  have h1 : 0 < 1 - t := by linarith
  have e : t = t / (1 - t) / (1 + t / (1 - t)) := by field_simp; ring
  have := L_member (pi := pi) (theta := t / (1 - t)) hr h.2 (by positivity)
  rw [← e] at this
  show L rows (pi, t) ≤ _
  rw [this]
  exact hx.2 (pi, t / (1 - t)) ⟨h.1, h.2, div_pos a h1⟩

/-- **Theorem 6 (b)** of counts.rst. Let some row end, and let some unit seen from the start be known to have passed its first trial. Then there is a best BetaGeometric exactly if some BetaGeometric is at least as likely as every Geometric and, where no row that ends has `s ≥ 1`, as every law under which a unit fails at its first trial or, with a chance `w` between 0 and 1, never. -/
theorem betaGeo_best_iff (hr : Late rows) (he : ∃ r ∈ rows, r.Ends) (hp : ∃ r ∈ rows, r.StartsLate ∧ r.e = 0) :
    (∃ x, Highest (fun x : ℝ × ℝ => lik rows (betaGeo x.1 x.2)) BetaSet x) ↔
      ∃ x ∈ BetaSet, (∀ p ∈ Ioo (0:ℝ) 1, lik rows (geometric p) ≤ lik rows (betaGeo x.1 x.2)) ∧ ((∀ r ∈ rows, r.Ends → ¬r.StartsLate) → ∀ w ∈ Ioo (0:ℝ) 1, lik rows (neverOr w) ≤ lik rows (betaGeo x.1 x.2)) := by
  constructor
  · rintro ⟨x, hx⟩
    refine ⟨x, hx.1, fun p hp => ?_, fun _ w hw => ?_⟩
    · rw [← L_geometric hr hp.2]; exact edge_le hr hx hp ⟨le_rfl, zero_le_one⟩
    · rw [← L_neverOr hr hw.1]; exact edge_le hr hx ⟨by linarith [hw.2], by linarith [hw.1]⟩ ⟨zero_le_one, le_rfl⟩
  · rintro ⟨x, hx, hg, hw⟩
    obtain ⟨z, hz, hmax⟩ := (isCompact_Icc.prod isCompact_Icc).exists_isMaxOn (s := Square) ⟨(0, 0), by simp [Square]⟩ (allKnown_continuous hr wide_continuous)
    have hz' : z.1 ∈ Icc (0:ℝ) 1 ∧ z.2 ∈ Icc (0:ℝ) 1 := hz
    have top : ∀ y ∈ BetaSet, lik rows (betaGeo y.1 y.2) ≤ L rows z := by
      intro y hy
      rw [← L_member hr hy.2.1 hy.2.2.le]
      have : 0 < 1 + y.2 := by linarith [hy.2.2]
      exact hmax (show (y.1, y.2 / (1 + y.2)) ∈ Square from ⟨⟨hy.1.le, hy.2.1.le⟩, div_nonneg hy.2.2.le this.le, by show y.2 / (1 + y.2) ≤ 1; rw [div_le_one this]; linarith⟩)
    have done : L rows z ≤ lik rows (betaGeo x.1 x.2) → ∃ x, Highest (fun x : ℝ × ℝ => lik rows (betaGeo x.1 x.2)) BetaSet x := fun h => ⟨x, hx, fun y hy => (top y hy).trans h⟩
    have zero := (member_pos hr hx).le
    obtain ⟨r, m, hs, h0⟩ := hp
    obtain ⟨r', m', he⟩ := he
    obtain ⟨p, t⟩ := z
    rcases hz'.1.1.eq_or_lt with h1 | h1
    · simp only at h1; subst h1; exact done (by rw [L_zero hr m' he]; exact zero)
    rcases hz'.1.2.eq_or_lt with h2 | h2
    · simp only at h2; subst h2; exact done (by rw [L_one hr m hs h0]; exact zero)
    rcases hz'.2.1.eq_or_lt with h3 | h3
    · simp only at h3; subst h3; exact done (by rw [L_geometric hr h2]; exact hg p ⟨h1, h2⟩)
    rcases hz'.2.2.eq_or_lt with h4 | h4
    · simp only at h4 h1 h2; subst h4
      have e : L rows (p, 1) = lik rows (neverOr (1 - p)) := by rw [← L_neverOr hr (by linarith)]; simp
      refine done ?_
      rw [e]
      by_cases hall : ∀ r ∈ rows, r.Ends → ¬r.StartsLate
      · exact hw hall _ ⟨by linarith, by linarith⟩
      · push Not at hall
        obtain ⟨q, mq, q1, q2⟩ := hall
        rw [← e]
        refine le_of_eq_of_le (allKnown_zero hr mq ?_) zero
        unfold Row.StartsLate at q2
        have : ∏ j ∈ Finset.Icc q.s q.b.toNat, wide p 1 j = 1 := Finset.prod_eq_one fun j hj => by
          have := (Finset.mem_Icc.1 hj).1
          simp [wide, show j ≠ 0 by omega]
        simp [known, q1.ne, this]
    · simp only at h1 h2 h3 h4
      have h5 : 0 < 1 - t := by linarith
      have e : t = t / (1 - t) / (1 + t / (1 - t)) := by field_simp; ring
      have hm := L_member (pi := p) (theta := t / (1 - t)) hr h2 (by positivity)
      rw [← e] at hm
      exact ⟨(p, t / (1 - t)), ⟨h1, h2, div_pos h3 h5⟩, fun y hy => (top y hy).trans hm.le⟩

/-! ## Counts seen exactly -/

/-- The log mass of the BetaGeometric. -/
noncomputable def logBeta (pi theta : ℝ) (y : ℕ) : ℝ := ∑ j ∈ Finset.range y, (log (1 - pi + j * theta) - log (1 + j * theta)) + (log pi - log (1 + y * theta))

lemma log_betaGeo {pi theta : ℝ} (h0 : 0 < pi) (h1 : pi < 1) (ht : 0 ≤ theta) (y : ℕ) : log (betaGeo pi theta y) = logBeta pi theta y := by
  have hq := sub_pos.2 h1
  rw [betaGeo, one_sub_passes ht, log_mul (Finset.prod_pos fun j _ => passes_pos h1 ht j).ne' (by positivity), log_prod fun j _ => (passes_pos h1 ht j).ne', log_div h0.ne' (by positivity), logBeta]
  congr 1
  exact Finset.sum_congr rfl fun j _ => log_div (by positivity) (by positivity)

/-- The slope of the log mass in `theta`, at `theta = 0`. -/
lemma logBeta_slope {pi : ℝ} (h1 : pi < 1) (y : ℕ) : HasDerivAt (fun t => logBeta pi t y) (pi / (1 - pi) / 2 * ((y:ℝ) ^ 2 + -1 * (y:ℝ)) + -1 * (y:ℝ)) 0 := by
  have hq := (sub_pos.2 h1).ne'
  have d : ∀ (j : ℕ) (c : ℝ), c ≠ 0 → HasDerivAt (fun t : ℝ => log (c + j * t)) (j / c) 0 := fun j c hc => by
    have := (((hasDerivAt_id (0:ℝ)).const_mul (j:ℝ)).const_add c).log (by simpa using hc)
    simpa using this
  have h := (HasDerivAt.fun_sum (u := Finset.range y) fun j _ => (d j _ hq).sub (d j 1 one_ne_zero)).add ((d y 1 one_ne_zero).const_sub (log pi))
  refine h.congr_deriv ?_
  clear h
  have s : ∑ j ∈ Finset.range y, ((j:ℝ) / (1 - pi) - j / 1) = pi / (1 - pi) / 2 * ((y:ℝ) ^ 2 + -1 * (y:ℝ)) := by
    induction y with
    | zero => simp
    | succ y ih => rw [Finset.sum_range_succ, ih]; push_cast; field_simp; ring
  rw [s]; ring

/-- **Theorem 7** of counts.rst. Let every count be seen exactly from the start, not all of them 0. If the variance is above `m (m + 1)`, with `m` the mean, there is a best BetaGeometric. -/
theorem betaGeo_seen (hr : PlainRows rows) (hs : AllSeen rows) (hl : ∃ r ∈ rows, r.StartsLate) (hv : meanCount rows * (meanCount rows + 1) < varCount rows) :
    ∃ x, Highest (fun x : ℝ × ℝ => lik rows (betaGeo x.1 x.2)) BetaSet x := by
  obtain ⟨r, m, hs1⟩ := hl
  have hne := List.ne_nil_of_mem m
  have hu := units_pos hr hne
  have ends : ∀ r ∈ rows, r.Ends := fun r m => by rw [Row.Ends, hs r m]; exact ENat.natCast_lt_top _
  have late := plain_late hr
  have hall : failed rows = units rows := by
    unfold failed units; rw [List.map_congr_left (g := fun r => r.n) fun r m => by simp [(ends r m).ne] ]
  obtain ⟨p01, best⟩ := geometric_share hr (fun r m => Or.inl (hs r m)) ⟨⟨r, m, ends r m⟩, r, m, hs1⟩
  rw [hall, survived_eq hu] at p01 best
  have hm : 0 < meanCount rows := by
    have h0 : 0 < r.n * (r.s:ℝ) := mul_pos (hr.legal r m).weight (by exact_mod_cast hs1)
    have := List.sum_lt_sum (l := rows) (f := fun _ => (0:ℝ)) (g := fun r => r.n * (r.s:ℝ)) (fun r m => mul_nonneg (hr.legal r m).weight.le (by positivity)) ⟨r, m, h0⟩
    exact div_pos (by simpa [survived] using this) hu
  set M := meanCount rows with hM
  set p := units rows / (units rows + units rows * M) with hp
  have ep : p = 1 / (1 + M) := by rw [hp]; field_simp
  have eq : p / (1 - p) = 1 / M := by
    have : 1 - p = M * p := by rw [ep]; field_simp; ring
    have p0 := p01.1.ne'
    rw [this]; field_simp
  -- from the best Geometric the likelihood rises with `theta`
  have d := tally_deriv (rows := rows) fun y => logBeta_slope p01.2 y
  rw [tally_add, tally_smul, tally_smul, tally_add, tally_smul, tally_self, squares hu, survived_eq hu, eq] at d
  have pos : 0 < 1 / M / 2 * (units rows * (varCount rows + M ^ 2) + -1 * (units rows * M)) + -1 * (units rows * M) := by
    have : 1 / M / 2 * (units rows * (varCount rows + M ^ 2) + -1 * (units rows * M)) + -1 * (units rows * M) = units rows * (varCount rows - M * (M + 1)) / (2 * M) := by field_simp; ring
    rw [this]; exact div_pos (mul_pos hu (by linarith)) (by positivity)
  have up := (hasDerivAt_iff_tendsto_slope_zero.1 d).mono_left (nhdsWithin_mono 0 (show Ioi (0:ℝ) ⊆ {0}ᶜ from fun x hx => (ne_of_gt hx)))
  obtain ⟨t, ht, t0⟩ := ((up.eventually (lt_mem_nhds pos)).and self_mem_nhdsWithin).exists
  have t0 : 0 < t := t0
  have gain : tally rows (logBeta p 0) < tally rows (logBeta p t) := by
    simp only [zero_add, smul_eq_mul] at ht
    have := (mul_pos_iff_of_pos_left (inv_pos.2 t0)).1 ht
    linarith
  have lawB := betaGeo_law p01.1 p01.2 t0
  have lawG : Law (geometric p) := by
    have := negBin_law one_pos p01.1 p01.2
    rwa [negBin_one] at this
  have e0 : geometric p = betaGeo p 0 := by rw [geometric_trials, betaGeo_trials]; congr 1; ext j; simp [passes]
  have key : lik rows (geometric p) < lik rows (betaGeo p t) := by
    refine lik_lt_of_log lawG lawB hr.legal ?_
    rw [logLik_seen hr hs, logLik_seen hr hs, e0]
    simp only [log_betaGeo p01.1 p01.2 le_rfl, log_betaGeo p01.1 p01.2 t0.le]
    exact gain
  rw [betaGeo_best_iff late ⟨r, m, ends r m⟩ ⟨r, m, hs1, (hr.plain r m).1⟩]
  refine ⟨(p, t), ⟨p01.1, p01.2, t0⟩, fun p' hp' => ?_, fun h => absurd hs1 (h r m (ends r m))⟩
  rcases eq_or_ne p' p with rfl | hne
  · exact key.le
  · exact (best p' ⟨hp'.1, hp'.2.le⟩ hne).le.trans key.le

end Surpyval.CountsBetaExists

#print axioms Surpyval.CountsBetaExists.betaGeo_none_certain
#print axioms Surpyval.CountsBetaExists.betaGeo_best_iff
#print axioms Surpyval.CountsBetaExists.betaGeo_seen
