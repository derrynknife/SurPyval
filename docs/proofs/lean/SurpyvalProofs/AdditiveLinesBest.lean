import SurpyvalProofs.AdditiveLines

/-!
# Additive hazards with an Exponential or a Rayleigh baseline: the theorem

Theorem A12 of `docs/proofs/additive_distributional.rst` (`additive_line_best_iff`, `line_top_is_best`, `line_best_same`) and the second part of Lemma A2
(`lines_concave`). The definitions are in `AdditiveLines.lean`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveLinesBest

open Surpyval.AdditiveLines

variable {p : ℕ} {ι : Type*} {L : Line} {D : ι → EveryRow p}

/-! ## Concave -/

lemma gain_running {r : EveryRow p} (h : r.known = .running) (y : ℝ) : r.gain y = 0 := by unfold EveryRow.gain; rw [h]

lemma dead_running {r : EveryRow p} (h : r.known = .running) : r.dead L = 0 := by unfold EveryRow.dead; rw [h]

lemma allows_convex (L : Line) (r : EveryRow p) : Convex ℝ {v | r.Allows L v} := by
  intro v hv w hw a b ha hb _
  have key : ∀ φ : Par p →ₗ[ℝ] ℝ, 0 ≤ φ v → 0 ≤ φ w → 0 ≤ φ (a • v + b • w) := fun φ h1 h2 => by
    rw [map_add, map_smul, map_smul]; exact add_nonneg (mul_nonneg ha h1) (mul_nonneg hb h2)
  obtain ⟨h1, h2, h3⟩ := hv
  obtain ⟨k1, k2, k3⟩ := hw
  refine ⟨key _ h1 k1, key _ h2 k2, ?_⟩
  cases hk : r.known with
  | failed => rw [hk] at h3 k3; exact key _ h3 k3
  | foundBy b => rw [hk] at h3 k3; exact ⟨fun h => key _ (h3.1 h) (k3.1 h), key _ h3.2.1 k3.2.1, key _ h3.2.2 k3.2.2⟩
  | running => rw [hk] at h3 k3; exact key _ h3 k3

lemma finite_convex (L : Line) (D : ι → EveryRow p) : Convex ℝ {v | Finite L D v} := by
  intro v hv w hw a b ha hb hab
  refine ⟨⟨add_nonneg (mul_nonneg ha hv.1.1) (mul_nonneg hb hw.1.1), fun i => allows_convex L _ (hv.1.2 i) (hw.1.2 i) ha hb hab⟩, fun i hi => ?_⟩
  exact convex_Ioi (𝕜 := ℝ) (0 : ℝ) |>.is_linear_preimage ((D i).dead L).isLinear (hv.2 i hi) (hw.2 i hi) ha hb hab

variable [Fintype ι]

/-- Between two points at which it is finite, the log-likelihood is not below the line, and above it if some failure's number differs. -/
lemma above_line (hD : ∀ i, (D i).Legal) {v w : Par p} (hv : Finite L D v) (hw : Finite L D w) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) :
    a * logLik L D v + b * logLik L D w ≤ logLik L D (a • v + b • w) ∧
      ((∃ i, (D i).dead L v ≠ (D i).dead L w) → a * logLik L D v + b * logLik L D w < logLik L D (a • v + b • w)) := by
  have hrow : ∀ i, a * ((D i).n * (D i).gain ((D i).dead L v)) + b * ((D i).n * (D i).gain ((D i).dead L w)) ≤
      (D i).n * (D i).gain ((D i).dead L (a • v + b • w)) := by
    intro i
    have hn := (hD i).1
    by_cases hi : (D i).known = .running
    · simp [gain_running hi]
    · have : a * (D i).gain ((D i).dead L v) + b * (D i).gain ((D i).dead L w) ≤ (D i).gain (a * (D i).dead L v + b * (D i).dead L w) :=
        (gain_strictConcave hi).concaveOn.2 (hv.2 i hi) (hw.2 i hi) ha.le hb.le hab
      rw [map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
      nlinarith
  have e : ∀ x y : ι → ℝ, a * (∑ i, x i) + b * (∑ i, y i) = ∑ i, (a * x i + b * y i) := fun x y => by
    rw [Finset.sum_add_distrib, Finset.mul_sum, Finset.mul_sum]
  have hal : a * ∑ i, (D i).n * (D i).alive L v + b * ∑ i, (D i).n * (D i).alive L w = ∑ i, (D i).n * (D i).alive L (a • v + b • w) := by
    rw [e]; exact Finset.sum_congr rfl fun i _ => by rw [map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]; ring
  have h1 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hrow i
  rw [← e] at h1
  refine ⟨by simp only [logLik]; linarith, fun ⟨i, hi⟩ => ?_⟩
  have hr : (D i).known ≠ .running := fun h => hi (by rw [dead_running h]; rfl)
  have h2 : a * ((D i).n * (D i).gain ((D i).dead L v)) + b * ((D i).n * (D i).gain ((D i).dead L w)) <
      (D i).n * (D i).gain ((D i).dead L (a • v + b • w)) := by
    have : a * (D i).gain ((D i).dead L v) + b * (D i).gain ((D i).dead L w) < (D i).gain (a * (D i).dead L v + b * (D i).dead L w) :=
      (gain_strictConcave hr).2 (hv.2 i hr) (hw.2 i hr) hi ha hb hab
    rw [map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
    have hn := (hD i).1
    nlinarith
  have h3 := Finset.sum_lt_sum (fun i (_ : i ∈ Finset.univ) => hrow i) ⟨i, Finset.mem_univ i, h2⟩
  rw [← e] at h3
  simp only [logLik]; linarith

/-- **Lemma A2** of additive_distributional.rst, its second part. The log-likelihood is concave where it is finite. -/
theorem lines_concave (L : Line) (hD : ∀ i, (D i).Legal) : ConcaveOn ℝ {v | Finite L D v} (logLik L D) := by
  refine ⟨finite_convex L D, fun v hv w hw a b ha hb hab => ?_⟩
  rcases ha.eq_or_lt with rfl | ha
  · have : b = 1 := by linarith
    subst this; simp
  rcases hb.eq_or_lt with rfl | hb
  · have : a = 1 := by linarith
    subst this; simp
  exact (above_line hD hv hw ha hb hab).1

/-! ## The limits as lines in the parameters -/

/-- The limits of a row as five lines, with 0 where nothing is asked. -/
noncomputable def limits (L : Line) (r : EveryRow p) : Fin 5 → Par p →ₗ[ℝ] ℝ :=
  open Classical in
  match r.known with
  | .foundBy b => ![cumAt L r.z r.e, cumAt L r.z r.a, if r.e < r.a then hazAt L r.z r.a else 0, hazAt L r.z b, cumAt L r.z b]
  | _ => ![cumAt L r.z r.e, cumAt L r.z r.a, hazAt L r.z r.a, 0, 0]

lemma allows_iff (L : Line) (r : EveryRow p) (v : Par p) : r.Allows L v ↔ ∀ k, 0 ≤ limits L r k v := by
  unfold EveryRow.Allows limits
  cases hk : r.known with
  | failed => simp [Fin.forall_fin_succ]
  | foundBy b =>
    by_cases h : r.e < r.a <;> simp [Fin.forall_fin_succ, h]
  | running => simp [Fin.forall_fin_succ]

/-- What a row adds. -/
noncomputable def part (L : Line) (r : EveryRow p) (v : Par p) : ℝ := r.n * r.gain (r.dead L v) - r.n * r.alive L v

lemma logLik_parts (v : Par p) : logLik L D v = ∑ i, part L (D i) v := by simp only [logLik, part, Finset.sum_sub_distrib]

omit [Fintype ι] in
/-- A row adds at most its weight times a log that is not below 0, less what its time alive costs. -/
lemma part_le (hD : ∀ i, (D i).Legal) {v : Par p} (hv : Finite L D v) {B : ℝ} (hB : 1 ≤ B) (i : ι) (hd : (D i).dead L v ≤ B) :
    part L (D i) v ≤ (D i).n * log B - (D i).n * (D i).alive L v := by
  have hn := (hD i).1.le
  refine sub_le_sub_right (mul_le_mul_of_nonneg_left ?_ hn) _
  by_cases hi : (D i).known = .running
  · rw [gain_running hi]; exact log_nonneg hB
  · exact (gain_nonneg_arg hi (hv.2 i hi)).trans (log_le_log (hv.2 i hi) hd)

/-! ## The theorem -/

omit [Fintype ι] in
/-- With nothing held the log-likelihood is a number somewhere: at `λ = 1` and no effects. -/
lemma finite_somewhere (L : Line) (hD : ∀ i, (D i).Legal) : Finite L D (1, 0) := by
  have hh : ∀ z t, hazAt L z t (1, (0 : Fin p → ℝ)) = L.g t := fun z t => by simp [hazAt_apply]
  have hc : ∀ z t, cumAt L z t (1, (0 : Fin p → ℝ)) = L.G t := fun z t => by simp [cumAt_apply]
  have hg : ∀ t, 0 ≤ t → 0 ≤ L.g t := fun t ht => by cases L; exacts [zero_le_one, ht]
  have hG : ∀ t, 0 ≤ t → 0 ≤ L.G t := fun t ht => by cases L; exacts [ht, by simp only [Line.G]; positivity]
  refine ⟨⟨zero_le_one, fun i => ?_⟩, fun i hi => ?_⟩
  · obtain ⟨-, he, ha, hk⟩ := hD i
    simp only [EveryRow.Allows, hh, hc]
    refine ⟨hG _ he, hG _ (he.trans ha), ?_⟩
    cases h : (D i).known with
    | failed => exact hg _ (he.trans ha)
    | foundBy b => rw [h] at hk; have := (he.trans ha).trans (le_of_lt hk); exact ⟨fun _ => hg _ (he.trans ha), hg _ this, hG _ this⟩
    | running => exact hg _ (he.trans ha)
  · obtain ⟨-, he, ha, hk⟩ := hD i
    unfold EveryRow.dead
    cases h : (D i).known with
    | failed =>
      rw [h] at hk
      simp only [hh]
      have hk : (D i).e < (D i).a := hk
      cases L
      exacts [one_pos, he.trans_lt hk]
    | foundBy b =>
      rw [h] at hk
      have hk : (D i).a < b := hk
      simp only [LinearMap.sub_apply, hc]
      cases L
      · simp only [Line.G]; linarith
      · simp only [Line.G]; nlinarith [he.trans ha]
    | running => exact absurd h hi

/-- **Theorem A12** of additive_distributional.rst. An Exponential or a Rayleigh, any rows without a window that ends, any parameters held, and data that some
member allows: there is a best answer (with `λ = 0` allowed) exactly if no change of the free parameters can be made for ever that costs no unit
anything while it was known to be alive, and makes some failure likelier. -/
theorem additive_line_best_iff (L : Line) (hD : ∀ i, (D i).Legal) {v0 : Par p} {W : Submodule ℝ (Par p)} (hne : ∃ v, v - v0 ∈ W ∧ Finite L D v) :
    (∃ v, IsLineBest L D v0 W v) ↔ ¬ ∃ d, IsFreeRise L D W d := by
  constructor
  · rintro ⟨v, ⟨hvW, hv⟩, hbest⟩ ⟨d, hdW, hd, hal, j, hj⟩
    have hdead := fun i => (lines_not_below L (hD i) hd.1 (hd.2 i)).2
    have hjr : (D j).known ≠ .running := fun h => by rw [dead_running h] at hj; exact lt_irrefl _ hj
    have hf : Finite L D (v + d) := by
      refine ⟨⟨add_nonneg hv.1.1 hd.1, fun i => ?_⟩, fun i hi => ?_⟩
      · rw [allows_iff]
        intro k
        rw [map_add]
        exact add_nonneg ((allows_iff L _ v).1 (hv.1.2 i) k) ((allows_iff L _ d).1 (hd.2 i) k)
      · rw [map_add]; exact add_pos_of_pos_of_nonneg (hv.2 i hi) (hdead i)
    have h1 := hbest (v + d) (by rw [add_sub_right_comm]; exact W.add_mem hvW hdW) hf
    have h2 : logLik L D v < logLik L D (v + d) := by
      simp only [logLik]
      have e : ∑ i, (D i).n * (D i).alive L (v + d) = ∑ i, (D i).n * (D i).alive L v :=
        Finset.sum_congr rfl fun i _ => by rw [map_add, hal i, add_zero]
      rw [e]
      refine sub_lt_sub_right (Finset.sum_lt_sum (fun i _ => ?_) ⟨j, Finset.mem_univ j, ?_⟩) _
      · by_cases hi : (D i).known = .running
        · simp [gain_running hi]
        · refine mul_le_mul_of_nonneg_left ?_ (hD i).1.le
          exact (gain_strictMono hi).monotoneOn (hv.2 i hi) (hf.2 i hi) (show (D i).dead L v ≤ (D i).dead L (v + d) by rw [map_add]; linarith [hdead i])
      · exact mul_lt_mul_of_pos_left (gain_strictMono hjr (hv.2 j hjr) (hf.2 j hjr) (show (D j).dead L v < (D j).dead L (v + d) by rw [map_add]; linarith)) (hD j).1
    exact absurd h1 (not_le.2 h2)
  · classical
    intro hno
    -- the lines that limit, and the numbers on which the log-likelihood depends
    let C' : Option (ι × Fin 5) → Par p →ₗ[ℝ] ℝ := fun k => k.elim (LinearMap.fst ℝ ℝ (Fin p → ℝ)) fun q => limits L (D q.1) q.2
    let A' : ι ⊕ ι → Par p →ₗ[ℝ] ℝ := Sum.elim (fun i => (D i).alive L) (fun i => (D i).dead L)
    have hS : ∀ v, InSupport L D v ↔ ∀ k, 0 ≤ C' k v := fun v => by
      rw [Option.forall, InSupport]
      refine and_congr Iff.rfl ⟨fun h q => (allows_iff L _ v).1 (h q.1) q.2, fun h i => (allows_iff L _ v).2 fun k => h (i, k)⟩
    let P : Set W := {w | Finite L D (v0 + w)}
    let f : W → ℝ := fun w => logLik L D (v0 + w)
    have cont : ∀ φ : Par p →ₗ[ℝ] ℝ, Continuous fun w : W => φ (v0 + w) := fun φ =>
      φ.continuous_of_finiteDimensional.comp (continuous_const.add continuous_subtypeVal)
    have alive0 := fun i {v : Par p} (hv : InSupport L D v) => (lines_not_below L (hD i) hv.1 (hv.2 i)).1
    have dead0 := fun i {v : Par p} (hv : InSupport L D v) => (lines_not_below L (hD i) hv.1 (hv.2 i)).2
    suffices hmain : ∃ w ∈ P, ∀ w' ∈ P, f w' ≤ f w by
      obtain ⟨w, hw, hbest⟩ := hmain
      refine ⟨v0 + w, ⟨by simp, hw⟩, fun v hvW hv => ?_⟩
      have := hbest ⟨v - v0, hvW⟩ (by simpa [P] using hv)
      simpa [f] using this
    refine AdditiveHighest.exists_highest (fun k => (C' k).comp W.subtype) (fun k => C' k v0) (fun j => (A' j).comp W.subtype)
      (P := P) (f := f) (fun w hw k => by
        have := (hS _).1 hw.1 k
        rw [map_add] at this; exact this) ?_ ?_ ?_ ?_
    · -- the same numbers give the same log-likelihood
      intro v hv w hw e
      have e1 : ∀ i, (D i).alive L (v0 + w) = (D i).alive L (v0 + v) := fun i => by rw [map_add, map_add]; exact congrArg _ (e (Sum.inl i))
      have e2 : ∀ i, (D i).dead L (v0 + w) = (D i).dead L (v0 + v) := fun i => by rw [map_add, map_add]; exact congrArg _ (e (Sum.inr i))
      refine ⟨⟨(hS _).2 fun k => by rw [map_add]; exact hw k, fun i hi => by rw [e2]; exact hv.2 i hi⟩, ?_⟩
      simp only [f, logLik, e1, e2]
    · -- the points as good as a given one are a closed set
      intro M
      refine IsSeqClosed.isClosed fun x w hx hlim => ?_
      have hSw : InSupport L D (v0 + w) := (hS _).2 fun k =>
        ge_of_tendsto' (((cont (C' k)).tendsto w).comp hlim) fun n => (hS _).1 (hx n).1.1 k
      have hdlim : ∀ i, Tendsto (fun n => (D i).dead L (v0 + x n)) atTop (𝓝 ((D i).dead L (v0 + w))) := fun i => ((cont _).tendsto w).comp hlim
      have halim : ∀ i, Tendsto (fun n => (D i).alive L (v0 + x n)) atTop (𝓝 ((D i).alive L (v0 + w))) := fun i => ((cont _).tendsto w).comp hlim
      have hfin : Finite L D (v0 + w) := by
        refine ⟨hSw, fun j hj => ?_⟩
        by_contra hneg
        have h0 : (D j).dead L (v0 + w) = 0 := le_antisymm (not_lt.1 hneg) (dead0 j hSw)
        have h1 : Tendsto (fun n => (D j).dead L (v0 + x n)) atTop (𝓝[>] 0) :=
          tendsto_nhdsWithin_iff.2 ⟨h0 ▸ hdlim j, Eventually.of_forall fun n => (hx n).1.2 j hj⟩
        have h2 := (tendsto_log_nhdsGT_zero.comp h1).const_mul_atBot (hD j).1
        -- a bound for all the other rows
        set B := ∑ i, (|(D i).dead L (v0 + w)| + 1) + 1 with hBdef
        have hB : ∀ i, (D i).dead L (v0 + w) < B := fun i => by
          have := Finset.single_le_sum (f := fun i => |(D i).dead L (v0 + w)| + 1) (fun i _ => by positivity) (Finset.mem_univ i)
          have h3 := le_abs_self ((D i).dead L (v0 + w))
          linarith
        have hB1 : 1 ≤ B := by
          have : 0 ≤ ∑ i, (|(D i).dead L (v0 + w)| + 1) := Finset.sum_nonneg fun i _ => by positivity
          linarith
        have h4 : ∀ᶠ n in atTop, ∀ i, (D i).dead L (v0 + x n) ≤ B := eventually_all.2 fun i => ((hdlim i).eventually_lt_const (hB i)).mono fun n h => h.le
        obtain ⟨n, hn, hn2⟩ := (h4.and (h2.eventually_lt_atBot (M - ∑ i, (D i).n * log B))).exists
        have h5 : logLik L D (v0 + x n) ≤ (D j).n * log ((D j).dead L (v0 + x n)) + ∑ i, (D i).n * log B := by
          rw [logLik_parts, ← Finset.add_sum_erase _ _ (Finset.mem_univ j)]
          have hnj := (hD j).1.le
          have a1 : part L (D j) (v0 + x n) ≤ (D j).n * log ((D j).dead L (v0 + x n)) := by
            have a2 := mul_le_mul_of_nonneg_left (gain_nonneg_arg hj ((hx n).1.2 j hj)) hnj
            have a3 := mul_nonneg hnj (alive0 j (hx n).1.1)
            simp only [part]; linarith
          refine add_le_add a1 ((Finset.sum_le_sum fun i _ => ?_).trans (Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset j _) fun i _ _ =>
            mul_nonneg (hD i).1.le (log_nonneg hB1)))
          have := part_le hD (hx n).1 hB1 i (hn i)
          linarith [mul_nonneg (hD i).1.le (alive0 i (hx n).1.1)]
        have h6 := (hx n).2
        simp only [f] at h6
        simp only [Function.comp] at hn2
        linarith
      refine ⟨hfin, ge_of_tendsto' (f := fun n => f (x n)) (x := atTop) ?_ fun n => (hx n).2⟩
      simp only [f, logLik]
      refine (tendsto_finsetSum _ fun i _ => ?_).sub (tendsto_finsetSum _ fun i _ => (halim i).const_mul _)
      refine Tendsto.const_mul _ ?_
      by_cases hi : (D i).known = .running
      · simp only [gain_running hi]; exact tendsto_const_nhds
      · exact (gain_continuousAt _ (hfin.2 i hi)).tendsto.comp (hdlim i)
    · -- it falls along every sequence that runs off in a direction that moves a number
      intro x r d hx hr hlim hd hA M
      have hd' : InSupport L D (d : Par p) := (hS _).2 hd
      have lim : ∀ φ : Par p →ₗ[ℝ] ℝ, Tendsto (fun n => (r n)⁻¹ * φ (v0 + x n)) atTop (𝓝 (φ d)) := by
        intro φ
        have h1 : Tendsto (fun n => (r n)⁻¹ * φ v0 + φ (((r n)⁻¹ • x n : W) : Par p)) atTop (𝓝 (0 * φ v0 + φ d)) :=
          ((tendsto_inv_atTop_zero.comp hr).mul_const _).add
            (((φ.continuous_of_finiteDimensional.comp continuous_subtypeVal).tendsto d).comp hlim)
        rw [zero_mul, zero_add] at h1
        refine h1.congr fun n => ?_
        rw [map_add, Submodule.coe_smul, map_smul, smul_eq_mul]; ring
      obtain ⟨j, hj⟩ : ∃ j, 0 < (D j).alive L d := by
        by_contra hnone
        push Not at hnone
        have h0 : ∀ i, (D i).alive L (d : Par p) = 0 := fun i => le_antisymm (hnone i) (alive0 i hd')
        obtain ⟨j | j, hj⟩ := hA
        · exact hj (h0 j)
        · exact hno ⟨d, d.2, hd', h0, j, lt_of_le_of_ne (dead0 j hd') (Ne.symm hj)⟩
      set c := (D j).alive L d / 2 with hc
      have hc0 : 0 < c := by positivity
      set B := ∑ i, (|(D i).dead L (d : Par p)| + 1) + 1 with hBdef
      have hB : ∀ i, (D i).dead L (d : Par p) < B := fun i => by
        have := Finset.single_le_sum (f := fun i => |(D i).dead L (d : Par p)| + 1) (fun i _ => by positivity) (Finset.mem_univ i)
        have h3 := le_abs_self ((D i).dead L (d : Par p))
        linarith
      have hB1 : 1 ≤ B := by
        have : 0 ≤ ∑ i, (|(D i).dead L (d : Par p)| + 1) := Finset.sum_nonneg fun i _ => by positivity
        linarith
      set N := ∑ i, (D i).n with hN
      have hN0 : 0 ≤ N := Finset.sum_nonneg fun i _ => (hD i).1.le
      -- a log against a line
      have hfall : Tendsto (fun s : ℝ => N * log (B * s) - (D j).n * (c * s)) atTop atBot := by
        have hnc : 0 < (D j).n * c := mul_pos (hD j).1 hc0
        have h1 : Tendsto (fun s : ℝ => s * (N * (log s / s) - (D j).n * c)) atTop atBot := by
          have h2 : Tendsto (fun s : ℝ => N * (log s / s) - (D j).n * c) atTop (𝓝 (N * 0 - (D j).n * c)) :=
            (isLittleO_log_id_atTop.tendsto_div_nhds_zero.const_mul N).sub_const _
          exact tendsto_id.atTop_mul_neg (by linarith) h2
        refine (tendsto_atBot_add_const_left _ (N * log B) h1).congr' ?_
        filter_upwards [eventually_gt_atTop 0] with s hs
        rw [log_mul (by linarith) hs.ne']; field_simp; ring
      have h4 : ∀ᶠ n in atTop, ∀ i, (r n)⁻¹ * (D i).dead L (v0 + x n) ≤ B := eventually_all.2 fun i => ((lim _).eventually_lt_const (hB i)).mono fun n h => h.le
      have h5 : ∀ᶠ n in atTop, c ≤ (r n)⁻¹ * (D j).alive L (v0 + x n) :=
        ((lim ((D j).alive L)).eventually_const_lt (by rw [hc]; linarith)).mono fun n h => h.le
      obtain ⟨n, h6, h7, h8, h9⟩ := (h4.and (h5.and ((hr.eventually_ge_atTop 1).and ((hfall.comp hr).eventually_lt_atBot M)))).exists
      have hr0 : 0 < r n := by linarith
      refine ⟨n, lt_of_le_of_lt ?_ h9⟩
      have hBr : 1 ≤ B * r n := by nlinarith
      have h10 : ∀ i, part L (D i) (v0 + x n) ≤ (D i).n * log (B * r n) - (D i).n * (D i).alive L (v0 + x n) := fun i =>
        part_le hD (hx n) hBr i (by have := h6 i; rwa [inv_mul_le_iff₀ hr0, mul_comm] at this)
      simp only [f, logLik_parts, Function.comp]
      refine (Finset.sum_le_sum fun i _ => h10 i).trans ?_
      rw [Finset.sum_sub_distrib, ← Finset.sum_mul]
      refine sub_le_sub_left ?_ _
      refine le_trans ?_ (Finset.single_le_sum (f := fun i => (D i).n * (D i).alive L (v0 + x n)) (fun i _ => mul_nonneg (hD i).1.le (alive0 i (hx n).1)) (Finset.mem_univ j))
      refine mul_le_mul_of_nonneg_left ?_ (hD j).1.le
      rw [← div_eq_inv_mul, le_div_iff₀ hr0] at h7; exact h7
    · obtain ⟨v, hvW, hv⟩ := hne
      exact ⟨⟨v - v0, hvW⟩, by simpa [P] using hv⟩

/-- **Theorem A12** of additive_distributional.rst, the peaks. A point near which no allowed one is higher is a best answer. -/
theorem line_top_is_best (hD : ∀ i, (D i).Legal) {v0 : Par p} {W : Submodule ℝ (Par p)} {v : Par p} (hvW : v - v0 ∈ W) (hv : Finite L D v)
    (h : ∀ᶠ w in 𝓝 v, w - v0 ∈ W → Finite L D w → logLik L D w ≤ logLik L D v) : IsLineBest L D v0 W v := by
  have hW : Convex ℝ {w : Par p | w - v0 ∈ W} := by
    intro x hx y hy a b _ _ hab
    have e : a • x + b • y - v0 = a • (x - v0) + b • (y - v0) := by
      have : v0 = (a + b) • v0 := by rw [hab, one_smul]
      nth_rewrite 1 [this]
      rw [add_smul, smul_sub, smul_sub]; abel
    simp only [mem_ofPred_eq, e]
    exact W.add_mem (W.smul_mem a hx) (W.smul_mem b hy)
  have hc : ConcaveOn ℝ ({w | w - v0 ∈ W} ∩ {w | Finite L D w}) (logLik L D) := (lines_concave L hD).subset inter_subset_right (hW.inter (finite_convex L D))
  have hloc : IsLocalMaxOn (logLik L D) ({w | w - v0 ∈ W} ∩ {w | Finite L D w}) v := by
    refine eventually_nhdsWithin_iff.2 (h.mono fun w hw hm => hw hm.1 hm.2)
  exact ⟨⟨hvW, hv⟩, fun w h1 h2 => IsMaxOn.of_isLocalMaxOn_of_concaveOn (show v ∈ {w | w - v0 ∈ W} ∩ {w | Finite L D w} from ⟨hvW, hv⟩) hloc hc ⟨h1, h2⟩⟩

/-- **Theorem A12** of additive_distributional.rst, the best answers. Two best answers give each failure the same hazard, and each unit found failed the same
chance. -/
theorem line_best_same (hD : ∀ i, (D i).Legal) {v0 : Par p} {W : Submodule ℝ (Par p)} {v w : Par p} (hv : IsLineBest L D v0 W v)
    (hw : IsLineBest L D v0 W w) (i : ι) : (D i).dead L v = (D i).dead L w := by
  by_contra hne
  have h1 := (above_line hD hv.1.2 hw.1.2 (a := 1 / 2) (b := 1 / 2) (by norm_num) (by norm_num) (by norm_num)).2 ⟨i, hne⟩
  have e : logLik L D v = logLik L D w := le_antisymm (hw.2 v hv.1.1 hv.1.2) (hv.2 w hw.1.1 hw.1.2)
  have h2 := hv.2 ((1 / 2 : ℝ) • v + (1 / 2 : ℝ) • w) (by
    have e : (1 / 2 : ℝ) • v + (1 / 2 : ℝ) • w - v0 = (1 / 2 : ℝ) • (v - v0) + (1 / 2 : ℝ) • (w - v0) := by
      have : v0 = (1 / 2 : ℝ) • v0 + (1 / 2 : ℝ) • v0 := by rw [← add_smul]; norm_num
      nth_rewrite 1 [this]
      rw [smul_sub, smul_sub]; abel
    rw [e]
    exact W.add_mem (W.smul_mem _ hv.1.1) (W.smul_mem _ hw.1.1)) (finite_convex L D hv.1.2 hw.1.2 (by norm_num) (by norm_num) (by norm_num))
  rw [← e] at h1
  linarith

end Surpyval.AdditiveLinesBest

#print axioms Surpyval.AdditiveLinesBest.lines_concave
#print axioms Surpyval.AdditiveLinesBest.additive_line_best_iff
#print axioms Surpyval.AdditiveLinesBest.line_top_is_best
#print axioms Surpyval.AdditiveLinesBest.line_best_same
