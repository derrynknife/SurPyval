import SurpyvalProofs.LimitedShareRows

/-!
# The Exponential and the Rayleigh with a limited share

Theorem 3 of `docs/proofs/limited_share.rst`. The chance to fail by the age `x` is `G(x) = 1 - e^(-λ g(x))`, `λ > 0`, with `g(x) = x` for the Exponential and `g(x) = x² / 2` for the Rayleigh (`λ = 1 / σ²`): `Pace` says what is used of `g`. `oneLik` is the log-likelihood with a limited share, `(p, λ)` its parameters.
-/

open Real Set Filter Topology

namespace Surpyval.LimitedShareOneNumber

open FirstPageFamilies LimitedShareRows

/-- What is used of `g`: it is 0 at age 0, rises strictly from there on, and has the slope `g'` above 0. -/
structure Pace (g g' : ℝ → ℝ) : Prop where
  zero : g 0 = 0
  mono : StrictMonoOn g (Ici 0)
  slope : ∀ x, 0 < x → HasDerivAt g (g' x) x
  pos : ∀ x, 0 < x → 0 < g' x

/-- The Exponential. -/
lemma pace_exponential : Pace (fun x => x) fun _ => 1 := ⟨rfl, strictMonoOn_id, fun x _ => hasDerivAt_id x, fun _ _ => one_pos⟩

/-- The Rayleigh. -/
lemma pace_rayleigh : Pace (fun x => x ^ 2 / 2) fun x => x := by
  refine ⟨by norm_num, fun x hx y hy hxy => ?_, fun x _ => ?_, fun x hx => hx⟩
  · have hx : 0 ≤ x := hx
    change x ^ 2 / 2 < y ^ 2 / 2; nlinarith
  · refine ((hasDerivAt_pow 2 x).div_const 2).congr_deriv ?_
    norm_num

/-- The chance to have failed by `x`, and the density. -/
noncomputable def oneF (g : ℝ → ℝ) (lam x : ℝ) : ℝ := 1 - exp (-(lam * g x))
noncomputable def oneDens (g g' : ℝ → ℝ) (lam x : ℝ) : ℝ := lam * g' x * exp (-(lam * g x))

/-- The log-likelihood with a limited share, at `(p, λ)`. -/
noncomputable def oneLik (g g' : ℝ → ℝ) (units : List Units) (q : ℝ × ℝ) : ℝ :=
  (units.map fun u => u.n * log (match u.seen with
    | .running x => 1 - q.1 * oneF g q.2 x
    | s => q.1 * LS.seenChance (oneF g q.2) (oneDens g g' q.2) s)).sum

/-- The rows of the page: exact failures and running units at ages above 0, and ranges from an age of at least 0. -/
def OneLegal (u : Units) : Prop := 0 < u.n ∧ match u.seen with
  | .failedAt x => 0 < x
  | .running x => 0 < x
  | .failedBy x => 0 < x
  | .failedBetween x y => 0 ≤ x ∧ x < y

/-- An exact failure, or a range that starts after age 0. -/
def Holds (u : Units) : Prop := match u.seen with
  | .failedAt _ => True
  | .failedBetween x _ => 0 < x
  | _ => False

/-- A unit known to have failed, in a range from age 0. -/
def FromZero (u : Units) : Prop := match u.seen with
  | .failedBy _ => True
  | .failedBetween x _ => x = 0
  | _ => False

variable {g g' : ℝ → ℝ} (hg : Pace g g')
include hg

lemma pace_pos {x : ℝ} (hx : 0 < x) : 0 < g x := by
  have := hg.mono (self_mem_Ici) (le_of_lt hx) hx
  rwa [hg.zero] at this

lemma oneF_mem {lam x : ℝ} (hl : 0 < lam) (hx : 0 < x) : 0 < oneF g lam x ∧ oneF g lam x < 1 := by
  have h := mul_pos hl (pace_pos hg hx)
  unfold oneF
  exact ⟨by linarith [exp_lt_one_iff.mpr (neg_lt_zero.mpr h)], by linarith [exp_pos (-(lam * g x))]⟩

lemma oneF_zero (lam : ℝ) : oneF g lam 0 = 0 := by unfold oneF; rw [hg.zero]; simp

/-- The slope of the first is the second. -/
lemma oneF_slope (lam : ℝ) {x : ℝ} (hx : 0 < x) : HasDerivAt (oneF g lam) (oneDens g g' lam x) x := by
  have h1 : HasDerivAt (fun y => -(lam * g y)) (-(lam * g' x)) x := ((hg.slope x hx).const_mul lam).neg
  refine ((h1.exp).const_sub 1).congr_deriv ?_
  unfold oneDens; ring

/-- The chance of what is known of a failed unit is above 0. -/
lemma one_chance_pos {u : Units} (h : OneLegal u) (hf : IsFailed u) {lam : ℝ} (hl : 0 < lam) : 0 < LS.seenChance (oneF g lam) (oneDens g g' lam) u.seen := by
  obtain ⟨seen, n⟩ := u
  obtain ⟨-, h⟩ := h
  cases seen with
  | running x => exact absurd rfl (hf x)
  | failedAt x =>
    have hx : 0 < x := h
    have := hg.pos x hx
    change 0 < lam * g' x * exp (-(lam * g x)); positivity
  | failedBy x => exact (oneF_mem hg hl h).1
  | failedBetween x y =>
    change 0 < oneF g lam y - oneF g lam x
    have := mul_lt_mul_of_pos_left (hg.mono h.1 (h.1.trans h.2.le) h.2) hl
    unfold oneF; linarith [exp_lt_exp.mpr (neg_lt_neg this)]

/-- What the failed rows add, when every unit can fail. -/
noncomputable def oneC (g g' : ℝ → ℝ) (units : List Units) (lam : ℝ) : ℝ := (units.map fun u => u.n * log (LS.seenChance (oneF g lam) (oneDens g g' lam) u.seen)).sum

omit hg in
/-- What the running units add. -/
noncomputable def oneR (g : ℝ → ℝ) (units : List Units) (q : ℝ × ℝ) : ℝ := (units.map fun u => match u.seen with
  | .running x => u.n * log (1 - q.1 * oneF g q.2 x)
  | _ => 0).sum

open Classical in
/-- The log-likelihood in its parts: `n_F log p + C + R`. -/
lemma oneLik_eq {units : List Units} (h : ∀ u ∈ units, OneLegal u) {q : ℝ × ℝ} (hq : q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ)) :
    oneLik g g' units q = ((failedUnits units).map Units.n).sum * log q.1 + oneC g g' (failedUnits units) q.2 + oneR g units q := by
  induction units with
  | nil => simp [oneLik, oneC, oneR, failedUnits]
  | cons u units ih =>
    have ih := ih fun v hv => h v (List.mem_cons_of_mem _ hv)
    have hu := h u List.mem_cons_self
    have e0 : oneLik g g' (u :: units) q = u.n * log (match u.seen with
        | .running x => 1 - q.1 * oneF g q.2 x
        | s => q.1 * LS.seenChance (oneF g q.2) (oneDens g g' q.2) s) + oneLik g g' units q := by simp [oneLik]
    have e2 : oneR g (u :: units) q = (match u.seen with
        | .running x => u.n * log (1 - q.1 * oneF g q.2 x)
        | _ => 0) + oneR g units q := by simp [oneR]
    rw [e0, e2, ih]
    by_cases hf : IsFailed u
    · have e1 : failedUnits (u :: units) = u :: failedUnits units := by unfold failedUnits; rw [List.filter_cons_of_pos (by simpa using hf)]
      have hpos := one_chance_pos hg hu hf hq.2
      rw [e1]
      simp only [List.map_cons, List.sum_cons, oneC]
      have e3 : log (match u.seen with
          | .running x => 1 - q.1 * oneF g q.2 x
          | s => q.1 * LS.seenChance (oneF g q.2) (oneDens g g' q.2) s) = log q.1 + log (LS.seenChance (oneF g q.2) (oneDens g g' q.2) u.seen) := by
        rw [← log_mul hq.1.1.ne' hpos.ne']
        obtain ⟨seen, n⟩ := u
        cases seen <;> first | rfl | exact absurd rfl (hf _)
      have e4 : (match u.seen with
          | .running x => u.n * log (1 - q.1 * oneF g q.2 x)
          | _ => 0) = (0 : ℝ) := by
        obtain ⟨seen, n⟩ := u
        cases seen <;> first | rfl | exact absurd rfl (hf _)
      rw [e3, e4]; ring
    · obtain ⟨x, hx⟩ : ∃ x, u.seen = .running x := by simpa [IsFailed] using hf
      have e1 : failedUnits (u :: units) = failedUnits units := by unfold failedUnits; rw [List.filter_cons_of_neg (by simpa using hf)]
      rw [e1, hx]; ring

omit hg in
lemma continuous_oneF (x : ℝ) : Continuous fun lam => oneF g lam x := by unfold oneF; fun_prop

/-- What an exact failure adds: continuous in `λ`, bounded above, and to minus infinity at both ends. -/
lemma one_exact {x : ℝ} (hx : 0 < x) : ContinuousOn (fun lam => log (oneDens g g' lam x)) (Ioi 0) ∧ (∃ M, ∀ lam, 0 < lam → log (oneDens g g' lam x) ≤ M) ∧
    Tendsto (fun lam => log (oneDens g g' lam x)) (𝓝[>] 0) atBot ∧ Tendsto (fun lam => log (oneDens g g' lam x)) atTop atBot := by
  have g0 := pace_pos hg hx
  have g1 := hg.pos x hx
  have e : ∀ lam, 0 < lam → log (oneDens g g' lam x) = log (g' x) + (log lam - lam * g x) := fun lam hl => by
    unfold oneDens
    rw [log_mul (by positivity) (exp_pos _).ne', log_mul hl.ne' g1.ne', log_exp]; ring
  refine ⟨?_, ⟨log (g' x) + (-log (g x) - 1), fun lam hl => ?_⟩, ?_, ?_⟩
  · have c0 : ContinuousOn (fun lam : ℝ => log lam) (Ioi 0) := fun y hy => (continuousAt_log (ne_of_gt hy)).continuousWithinAt
    have c1 : ContinuousOn (fun lam : ℝ => lam * g x) (Ioi 0) := (continuous_mul_const (g x)).continuousOn
    exact ((continuousOn_const (c := log (g' x))).add (c0.sub c1)).congr fun lam hl => e lam hl
  · rw [e lam hl]
    have := log_le_sub_one_of_pos (mul_pos hl g0)
    rw [log_mul hl.ne' g0.ne'] at this
    linarith
  · have h1 : Tendsto (fun lam => log (g' x) + (log lam - lam * g x)) (𝓝[>] 0) atBot := by
      refine tendsto_atBot_add_const_left _ _ (tendsto_atBot_mono' _ ?_ tendsto_log_nhdsGT_zero)
      filter_upwards [self_mem_nhdsWithin] with lam hl
      have : 0 < lam * g x := mul_pos hl g0
      linarith
    refine h1.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with lam hl using (e lam hl).symm
  · have h1 : Tendsto (fun lam => log (g' x) + (-log (g x / 2) - 1 + -(lam * (g x / 2)))) atTop atBot :=
      tendsto_atBot_add_const_left _ _ (tendsto_atBot_add_const_left _ _ (tendsto_neg_atTop_atBot.comp (tendsto_id.atTop_mul_const (by positivity))))
    refine tendsto_atBot_mono' _ ?_ h1
    filter_upwards [eventually_gt_atTop 0] with lam hl
    rw [e lam hl]
    have := log_le_sub_one_of_pos (mul_pos hl (half_pos g0))
    rw [log_mul hl.ne' (half_pos g0).ne'] at this
    linarith

/-- What a range adds: continuous, at most 0, and to minus infinity at both ends if it starts after age 0. -/
lemma one_range {x y : ℝ} (h0 : 0 ≤ x) (h1 : x < y) : ContinuousOn (fun lam => log (oneF g lam y - oneF g lam x)) (Ioi 0) ∧ (∀ lam, 0 < lam → log (oneF g lam y - oneF g lam x) ≤ 0) ∧
    (0 < x → Tendsto (fun lam => log (oneF g lam y - oneF g lam x)) (𝓝[>] 0) atBot ∧ Tendsto (fun lam => log (oneF g lam y - oneF g lam x)) atTop atBot) := by
  have hy : 0 < y := h0.trans_lt h1
  have e : ∀ lam, oneF g lam y - oneF g lam x = exp (-(lam * g x)) - exp (-(lam * g y)) := fun lam => by unfold oneF; ring
  have g2 := hg.mono h0 hy.le h1
  have gx : 0 ≤ g x := by
    have := hg.mono.monotoneOn self_mem_Ici h0 h0; rwa [hg.zero] at this
  have hpos : ∀ lam, 0 < lam → 0 < oneF g lam y - oneF g lam x := fun lam hl => by
    rw [e]; linarith [exp_lt_exp.mpr (neg_lt_neg (mul_lt_mul_of_pos_left g2 hl))]
  refine ⟨((continuous_oneF y).sub (continuous_oneF x)).continuousOn.log fun lam hl => (hpos lam hl).ne', fun lam hl => log_nonpos (hpos lam hl).le ?_, fun hx => ?_⟩
  · rw [e]
    have : exp (-(lam * g x)) ≤ 1 := exp_le_one_iff.mpr (by have := mul_nonneg hl.le gx; linarith)
    linarith [exp_pos (-(lam * g y))]
  · have g0 := pace_pos hg hx
    constructor
    · have t : Tendsto (fun lam => oneF g lam y - oneF g lam x) (𝓝[>] 0) (𝓝[>] 0) := by
        refine tendsto_nhdsWithin_iff.mpr ⟨?_, by filter_upwards [self_mem_nhdsWithin] with lam hl using hpos lam hl⟩
        have c : Continuous fun lam => exp (-(lam * g x)) - exp (-(lam * g y)) := by fun_prop
        have := c.tendsto 0
        simp only [zero_mul, neg_zero, exp_zero, sub_self] at this
        exact (this.mono_left nhdsWithin_le_nhds).congr fun lam => (e lam).symm
      exact tendsto_log_nhdsGT_zero.comp t
    · refine tendsto_atBot_mono' _ ?_ (tendsto_neg_atTop_atBot.comp (tendsto_id.atTop_mul_const g0))
      filter_upwards [eventually_gt_atTop 0] with lam hl
      have h4 : oneF g lam y - oneF g lam x ≤ exp (-(lam * g x)) := by rw [e]; linarith [exp_pos (-(lam * g y))]
      exact (log_le_log (hpos lam hl) h4).trans (by rw [log_exp]; exact le_rfl)

/-- One failed row: continuous in `λ`, bounded above; and to minus infinity at both ends of `λ` for an exact failure, or a range that starts after age 0. -/
lemma one_row {u : Units} (h : OneLegal u) (hf : IsFailed u) : ContinuousOn (fun lam => log (LS.seenChance (oneF g lam) (oneDens g g' lam) u.seen)) (Ioi 0) ∧
    (∃ M, ∀ lam, 0 < lam → log (LS.seenChance (oneF g lam) (oneDens g g' lam) u.seen) ≤ M) ∧
    (Holds u → Tendsto (fun lam => log (LS.seenChance (oneF g lam) (oneDens g g' lam) u.seen)) (𝓝[>] 0) atBot ∧ Tendsto (fun lam => log (LS.seenChance (oneF g lam) (oneDens g g' lam) u.seen)) atTop atBot) := by
  obtain ⟨seen, n⟩ := u
  obtain ⟨-, h⟩ := h
  cases seen with
  | running x => exact absurd rfl (hf x)
  | failedAt x =>
    obtain ⟨h1, h2, h3⟩ := one_exact hg (x := x) h
    exact ⟨h1, h2, fun _ => h3⟩
  | failedBy x =>
    have hx : 0 < x := h
    refine ⟨?_, ⟨0, fun lam hl => log_nonpos (oneF_mem hg hl hx).1.le (oneF_mem hg hl hx).2.le⟩, fun h => absurd h (by simp [Holds])⟩
    exact (continuous_oneF x).continuousOn.log fun lam hl => (oneF_mem hg hl hx).1.ne'
  | failedBetween x y =>
    obtain ⟨h1, h2, h3⟩ := one_range hg h.1 h.2
    exact ⟨h1, ⟨0, h2⟩, fun hh => h3 hh⟩

/-- The levels of `C` are closed and bounded sets of `λ > 0`. -/
lemma oneC_levels {units : List Units} (h : ∀ u ∈ units, OneLegal u ∧ IsFailed u) (hh : ∃ u ∈ units, Holds u) : ContinuousOn (oneC g g' units) (Ioi 0) ∧ ∀ c, IsCompact {lam ∈ Ioi (0 : ℝ) | c ≤ oneC g g' units lam} := by
  have cont : ∀ units : List Units, (∀ u ∈ units, OneLegal u ∧ IsFailed u) → ContinuousOn (oneC g g' units) (Ioi 0) := fun units h => by
    induction units with
    | nil =>
      have : oneC g g' [] = fun _ => 0 := by funext lam; simp [oneC]
      rw [this]; exact continuousOn_const
    | cons u units ih =>
      have h1 := h u List.mem_cons_self
      have : oneC g g' (u :: units) = fun lam => u.n * log (LS.seenChance (oneF g lam) (oneDens g g' lam) u.seen) + oneC g g' units lam := by funext lam; simp [oneC]
      rw [this]
      exact (continuousOn_const.mul (one_row hg h1.1 h1.2).1).add (ih fun v hv => h v (List.mem_cons_of_mem _ hv))
  have bdd : ∀ units : List Units, (∀ u ∈ units, OneLegal u ∧ IsFailed u) → ∃ M, ∀ lam, 0 < lam → oneC g g' units lam ≤ M := fun units h => by
    induction units with
    | nil => exact ⟨0, fun _ _ => by simp [oneC]⟩
    | cons u units ih =>
      have h1 := h u List.mem_cons_self
      obtain ⟨M, hM⟩ := ih fun v hv => h v (List.mem_cons_of_mem _ hv)
      obtain ⟨M', hM'⟩ := (one_row hg h1.1 h1.2).2.1
      refine ⟨u.n * M' + M, fun lam hl => ?_⟩
      simp only [oneC, List.map_cons, List.sum_cons]
      exact add_le_add (mul_le_mul_of_nonneg_left (hM' lam hl) h1.1.1.le) (hM lam hl)
  have ends : ∀ l : Filter ℝ, (∀ᶠ lam in l, 0 < lam) → (∀ u ∈ units, Holds u → Tendsto (fun lam => log (LS.seenChance (oneF g lam) (oneDens g g' lam) u.seen)) l atBot) → Tendsto (oneC g g' units) l atBot := fun l hl ht => by
    obtain ⟨u, hu, hhu⟩ := hh
    obtain ⟨s, t, rfl⟩ := List.append_of_mem hu
    obtain ⟨M1, h1⟩ := bdd s fun v hv => h v (by simp [hv])
    obtain ⟨M2, h2⟩ := bdd t fun v hv => h v (by simp [hv])
    have hn := (h u hu).1.1
    refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_right l (M1 + M2) ((ht u hu hhu).const_mul_atBot hn))
    filter_upwards [hl] with lam hlam
    have e : oneC g g' (s ++ u :: t) lam = oneC g g' s lam + (u.n * log (LS.seenChance (oneF g lam) (oneDens g g' lam) u.seen) + oneC g g' t lam) := by simp [oneC]
    rw [e]; linarith [h1 lam hlam, h2 lam hlam]
  have hc := cont units h
  refine ⟨hc, fun c => ?_⟩
  have t0 := ends (𝓝[>] 0) self_mem_nhdsWithin fun u hu hhu => ((one_row hg (h u hu).1 (h u hu).2).2.2 hhu).1
  have t1 := ends atTop (eventually_gt_atTop 0) fun u hu hhu => ((one_row hg (h u hu).1 (h u hu).2).2.2 hhu).2
  obtain ⟨a, ha, h0⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp (t0.eventually_lt_atBot c)
  obtain ⟨b, h1⟩ := eventually_atTop.mp (t1.eventually_lt_atBot c)
  have hsub : {lam ∈ Ioi (0 : ℝ) | c ≤ oneC g g' units lam} ⊆ Icc a b := fun lam hl => by
    constructor
    · by_contra hn; exact absurd (h0 ⟨hl.1, not_le.mp hn⟩) (not_lt.mpr hl.2)
    · by_contra hn; exact absurd (h1 lam (not_le.mp hn).le) (not_lt.mpr hl.2)
  have e : {lam ∈ Ioi (0 : ℝ) | c ≤ oneC g g' units lam} = Icc a b ∩ oneC g g' units ⁻¹' Ici c := by
    ext lam; constructor
    · intro hl; exact ⟨hsub hl, hl.2⟩
    · intro hl; exact ⟨show 0 < lam from lt_of_lt_of_le ha hl.1.1, hl.2⟩
  have hab : Icc a b ⊆ Ioi (0 : ℝ) := fun x hx => show 0 < x from lt_of_lt_of_le ha hx.1
  rw [e]
  exact isCompact_Icc.of_isClosed_subset ((hc.mono hab).preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici) inter_subset_left

/-- **Theorem 3** of limited_share.rst, for the Exponential and the Rayleigh: there is a highest point if some failed row is an exact failure or a range that starts after age 0. -/
theorem limited_share_one_exists {units : List Units} (h : ∀ u ∈ units, OneLegal u) (hh : ∃ u ∈ units, Holds u) :
    ∃ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), ∀ q' ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), oneLik g g' units q' ≤ oneLik g g' units q := by
  classical
  have hf : ∀ u ∈ failedUnits units, OneLegal u ∧ IsFailed u := fun u hu => ⟨h u (failedUnits_sub hu).1, (failedUnits_sub hu).2⟩
  obtain ⟨u, hu, hhu⟩ := hh
  have huf : u ∈ failedUnits units := by
    unfold failedUnits
    refine List.mem_filter.mpr ⟨hu, ?_⟩
    simp only [decide_eq_true_eq]
    intro x e; unfold Holds at hhu; rw [e] at hhu; exact hhu
  obtain ⟨hc, hlev⟩ := oneC_levels hg hf ⟨u, huf, hhu⟩
  have hn : 0 < ((failedUnits units).map Units.n).sum := by
    refine lt_of_lt_of_le (hf u huf).1.1 (List.single_le_sum (fun x hx => ?_) _ (List.mem_map_of_mem huf))
    obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hx; exact (hf v hv).1.1.le
  have inside : ∀ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), ∀ x, 0 < x → 0 < q.1 * oneF g q.2 x ∧ q.1 * oneF g q.2 x < 1 := fun q hq x hx => by
    obtain ⟨a, b⟩ := oneF_mem hg hq.2 hx
    exact ⟨mul_pos hq.1.1 a, by nlinarith [hq.1.1, hq.1.2]⟩
  have hRc : ContinuousOn (oneR g units) (Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ)) := by
    clear hu huf hf hn hc hlev hhu
    induction units with
    | nil =>
      have : oneR g [] = fun _ => 0 := by funext q; simp [oneR]
      rw [this]; exact continuousOn_const
    | cons v units ih =>
      have e : oneR g (v :: units) = fun q => (match v.seen with
          | .running x => v.n * log (1 - q.1 * oneF g q.2 x)
          | _ => 0) + oneR g units q := by funext q; simp [oneR]
      rw [e]
      refine ContinuousOn.add ?_ (ih fun w hw => h w (List.mem_cons_of_mem _ hw))
      have hv := h v List.mem_cons_self
      obtain ⟨seen, n⟩ := v
      cases seen <;> try exact continuousOn_const
      rename_i x
      refine continuousOn_const.mul (ContinuousOn.log ?_ fun q hq => ?_)
      · unfold oneF; exact (by fun_prop : Continuous fun q : ℝ × ℝ => 1 - q.1 * (1 - exp (-(q.2 * g x)))).continuousOn
      · linarith [(inside q hq x hv.2).2]
  have hR0 : ∀ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), oneR g units q ≤ 0 := fun q hq => list_sum_nonpos fun x hx => by
    obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hx
    have hl := h v hv
    obtain ⟨seen, n⟩ := v
    cases seen <;> try exact le_rfl
    rename_i x
    have := inside q hq x hl.2
    exact mul_nonpos_of_nonneg_of_nonpos hl.1.le (log_nonpos (by linarith) (by linarith))
  obtain ⟨q, hq, ht⟩ := best_of_levels hn ⟨1, show (0 : ℝ) < 1 from one_pos⟩ hc hlev hRc hR0
  refine ⟨q, hq, fun q' hq' => ?_⟩
  rw [oneLik_eq hg h hq', oneLik_eq hg h hq]; exact ht q' hq'

/-- **Theorem 3** of limited_share.rst, the other half: there is none if there is no failed row, or if there is no running row and every failed row is a range from age 0. (Some row is left.) -/
theorem limited_share_one_none {units : List Units} (h : ∀ u ∈ units, OneLegal u) (hne : units ≠ []) (hh : (∀ u ∈ units, ¬IsFailed u) ∨ ∀ u ∈ units, FromZero u) :
    ¬∃ q ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), ∀ q' ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ), oneLik g g' units q' ≤ oneLik g g' units q := by
  rintro ⟨q, hq, ht⟩
  -- a sum of terms below 0 that can be brought to 0
  have key : ∀ (l : Filter ℝ) [l.NeBot] (γ : ℝ → ℝ × ℝ), (∀ᶠ t in l, γ t ∈ Ioc (0 : ℝ) 1 ×ˢ Ioi (0 : ℝ)) →
      (∀ u ∈ units, (log (match u.seen with
        | .running x => 1 - q.1 * oneF g q.2 x
        | s => q.1 * LS.seenChance (oneF g q.2) (oneDens g g' q.2) s) < 0) ∧ Tendsto (fun t => log (match u.seen with
        | .running x => 1 - (γ t).1 * oneF g (γ t).2 x
        | s => (γ t).1 * LS.seenChance (oneF g (γ t).2) (oneDens g g' (γ t).2) s)) l (𝓝 0)) → False := by
    intro l _ γ hγ hterm
    have low : oneLik g g' units q < 0 := by
      obtain ⟨u, us, rfl⟩ := List.exists_cons_of_ne_nil hne
      unfold oneLik
      rw [List.map_cons, List.sum_cons]
      have h1 := mul_neg_of_pos_of_neg (h u List.mem_cons_self).1 (hterm u List.mem_cons_self).1
      have h2 : (us.map fun u => u.n * log (match u.seen with
        | .running x => 1 - q.1 * oneF g q.2 x
        | s => q.1 * LS.seenChance (oneF g q.2) (oneDens g g' q.2) s)).sum ≤ 0 := list_sum_nonpos fun x hx => by
        obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hx
        exact (mul_neg_of_pos_of_neg (h v (List.mem_cons_of_mem _ hv)).1 (hterm v (List.mem_cons_of_mem _ hv)).1).le
      linarith
    have lim : Tendsto (fun t => oneLik g g' units (γ t)) l (𝓝 0) := by
      unfold oneLik
      clear ht low hne hh
      induction units with
      | nil => simp
      | cons u us ih =>
        simp only [List.map_cons, List.sum_cons]
        have := ((hterm u List.mem_cons_self).2.const_mul u.n).add (ih (fun v hv => h v (List.mem_cons_of_mem _ hv)) fun v hv => hterm v (List.mem_cons_of_mem _ hv))
        simpa using this
    obtain ⟨t, h1, h2⟩ := ((lim.eventually (lt_mem_nhds low)).and hγ).exists
    exact absurd (ht _ h2) (not_le.mpr h1)
  rcases hh with hh | hh
  · -- `p → 0`
    refine key (𝓝[>] 0) (fun t => (t, q.2)) ?_ fun u hu => ?_
    · filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds (zero_lt_one' ℝ))] with t h1 h2 using ⟨⟨h1, le_of_lt h2⟩, hq.2⟩
    · obtain ⟨x, hx⟩ : ∃ x, u.seen = .running x := by simpa [IsFailed] using hh u hu
      have hl := (h u hu).2
      rw [hx] at hl ⊢
      obtain ⟨a, b⟩ := oneF_mem hg hq.2 (show 0 < x from hl)
      have h1 : 0 < q.1 * oneF g q.2 x := mul_pos hq.1.1 a
      have h2 : q.1 * oneF g q.2 x < 1 := by nlinarith [hq.1.1, hq.1.2]
      refine ⟨log_neg (by linarith) (by linarith), ?_⟩
      have c : ContinuousAt (fun t : ℝ => log (1 - t * oneF g q.2 x)) 0 := ContinuousAt.log (by fun_prop) (by simp)
      have := c.tendsto
      simp only [zero_mul, sub_zero, log_one] at this
      exact this.mono_left nhdsWithin_le_nhds
  · -- `p = 1`, `λ → ∞`
    refine key atTop (fun t => (1, t)) ?_ fun u hu => ?_
    · filter_upwards [eventually_gt_atTop 0] with t h1 using ⟨⟨one_pos, le_rfl⟩, h1⟩
    · have hl := (h u hu).2
      have hz := hh u hu
      have one : ∀ x, 0 < x → log (q.1 * oneF g q.2 x) < 0 ∧ Tendsto (fun t => log (1 * oneF g t x)) atTop (𝓝 0) := fun x hx => by
        obtain ⟨a, b⟩ := oneF_mem hg hq.2 hx
        refine ⟨log_neg (mul_pos hq.1.1 a) (by nlinarith [hq.1.1, hq.1.2]), ?_⟩
        have t1 : Tendsto (fun t => 1 * oneF g t x) atTop (𝓝 1) := by
          have := (tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (pace_pos hg hx))).const_sub 1
          simpa [oneF, Function.comp_def] using this
        have := (continuousAt_log one_ne_zero).tendsto.comp t1
        simp only [log_one] at this; exact this
      obtain ⟨seen, n⟩ := u
      cases seen with
      | failedAt x => exact absurd hz (by simp [FromZero])
      | running x => exact absurd hz (by simp [FromZero])
      | failedBy x => exact one x hl
      | failedBetween x y =>
        have hx0 : x = 0 := hz
        subst hx0
        have := one y (hl.1.trans_lt hl.2)
        simpa [LS.seenChance, oneF_zero hg] using this

end Surpyval.LimitedShareOneNumber

#print axioms Surpyval.LimitedShareOneNumber.limited_share_one_exists
#print axioms Surpyval.LimitedShareOneNumber.limited_share_one_none
