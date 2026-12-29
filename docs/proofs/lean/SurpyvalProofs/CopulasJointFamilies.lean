import SurpyvalProofs.CopulasJointMoving
import SurpyvalProofs.CopulasJointMore
import SurpyvalProofs.CopulasBounds

/-!
# Theorem 14: the Clayton, the Gumbel, the Joe and the Frank have the bound of step 2

`docs/proofs/copulas.rst`, Theorem 14.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasJoint

open FirstPageLaw CopulasRows CopulasFar CopulasBounds
open CopulasGauss (Score)
open CopulasAMH (Side)
open CopulasFrankTwo (told told_legal)

lemma Moves.along {ι κ : Type*} {l : Filter ι} {k : Filter κ} {G : ι → Gen} {g0 : Gen} (h : Moves l G g0)
    {f : κ → ι} (hf : Tendsto f k l) : Moves k (fun i => G (f i)) g0 where
  good := hf.eventually h.good
  good0 := h.good0
  psi t ht := (h.psi t ht).comp hf
  tau w hw := (h.tau w hw).comp hf
  g u hu := (h.g u hu).comp hf

lemma both_legal {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    (⟨[u, v], []⟩ : Says).Legal :=
  ⟨fun x hx => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; rcases hx with rfl | rfl <;> assumption,
    fun _ h => by simp at h⟩

lemma like_swap (G : Gen) (u v : ℝ) : G.like ⟨[u, v], []⟩ = G.like ⟨[v, u], []⟩ := by
  simp only [Gen.like, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, List.sum_cons,
    List.sum_nil, List.length_cons, List.length_nil]
  rw [show G.g u * (G.g v * 1) = G.g v * (G.g u * 1) by ring,
    show G.tau u + (G.tau v + 0) = G.tau v + (G.tau u + 0) by ring]

lemma told_le_one {G : Gen} (g : G.Good) (L : Law) {s q : Score} (hs : s.Legal) (hq : q.Legal)
    (h : ¬SeenBoth s q) : G.like (told (toSide L s) (toSide L q)) ≤ 1 := by
  have hs' := toSide_legal L hs
  have hq' := toSide_legal L hq
  have l := told_legal hs' hq'
  cases s with
  | «at» u => cases q with
    | «at» v => exact absurd trivial h
    | range a b => exact one_le_one g hs' l.2
  | range a b => cases q with
    | «at» v => exact one_le_one g hq' l.2
    | range c d =>
      have := none_le_length g l.2 (p := (L.Fe a, L.Fe b)) List.mem_cons_self
      obtain ⟨h1, -, h3⟩ : 0 ≤ L.Fe a ∧ L.Fe a < L.Fe b ∧ L.Fe b ≤ 1 := hs'
      simp only at this
      exact this.trans (by linarith)

/-- A family with a generator, over its range from `t0`, with the bound of step 2 for `z₁ ≤ z₂`. -/
noncomputable def ofFamily {G : ℝ → Gen} {γ : ℝ → ℝ} {t0 : ℝ} (hG : Family G γ t0) {L : Law}
    {d E : ℝ → ℝ → ℝ} (raw : Raw L d E) (C : ℝ)
    (bd : ∀ t ∈ Ici t0, ∀ z₁ z₂, z₁ ≤ z₂ → log ((G t).like ⟨[L.F z₁, L.F z₂], []⟩)
      ≤ C + log (1 + (t - t0)) - (t - t0) * d z₁ z₂ + E z₁ z₂)
    (ap : ∃ c > 0, ∀ z₁ z₂, c * |L.F z₁ - L.F z₂| ≤ d z₁ z₂) : Joint L d E where
  Θ := Ici t0
  far t := t - t0
  lik t s q := (G t).like (told (toSide L s) (toSide L q))
  some := ⟨t0, mem_Ici.mpr le_rfl⟩
  far_nonneg t ht := sub_nonneg.mpr ht
  near_compact M := by
    have : {t | t ∈ Ici t0 ∧ t - t0 ≤ M} = Icc t0 (t0 + M) := by
      ext t; simp only [mem_ofPred_eq, mem_Ici, mem_Icc]; constructor <;> rintro ⟨a, b⟩ <;> constructor <;> linarith
    rw [this]; exact isCompact_Icc
  pos t ht s q hs hq := (hG.good t ht).like_pos (told_legal (toSide_legal L hs) (toSide_legal L hq))
  le_one t ht s q hs hq h := told_le_one (hG.good t ht) L hs hq h
  cont s q hs hq p hp := by
    obtain ⟨h1, h2, h3⟩ := hp
    set D : Set Par := {p | 0 < p.2.1 ∧ 0 < p.2.2.2.1 ∧ p.2.2.2.2 ∈ Ici t0}
    have num : Tendsto (fun p : Par => p.2.2.2.2) (𝓝[D] p) (𝓝[Ici t0] p.2.2.2.2) := by
      refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
      · exact (Continuous.tendsto (by fun_prop) p).mono_left nhdsWithin_le_nhds
      · filter_upwards [self_mem_nhdsWithin] with p hp using hp.2.2
    have mv := Moves.along (hG.moves _ h3) num
    have c : ∀ f : Par → ℝ, Continuous f → Tendsto f (𝓝[D] p) (𝓝 (f p)) := fun f hf =>
      (hf.tendsto p).mono_left nhdsWithin_le_nhds
    exact told_move mv
      (put_move L (c (fun p => p.1) (by fun_prop)) (c (fun p => p.2.1) (by fun_prop)) h1 hs)
      (put_move L (c (fun p => p.2.2.1) (by fun_prop)) (c (fun p => p.2.2.2.1) (by fun_prop)) h2 hq)
  bound := by
    refine ⟨C, 1, one_pos, fun t ht z₁ z₂ => ?_⟩
    show log ((G t).like ⟨[L.F z₁, L.F z₂], []⟩) ≤ _
    rw [one_mul]
    rcases le_total z₁ z₂ with h | h
    · exact bd t ht z₁ z₂ h
    · rw [like_swap, (raw.symm z₁ z₂).1, (raw.symm z₁ z₂).2]; exact bd t ht z₂ z₁ h
  three := raw.three
  apart := ap

/-! ## Logs are further apart than their numbers -/

lemma logs_apart {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) : |u - v| ≤ |log u - log v| := by
  have one : ∀ {u v : ℝ}, 0 < u → u ≤ v → v < 1 → v - u ≤ log v - log u := by
    intro u v hu huv hv
    have v0 := hu.trans_le huv
    have := log_le_sub_one_of_pos (div_pos hu v0)
    rw [log_div hu.ne' v0.ne'] at this
    have : v - u ≤ 1 - u / v := by
      rw [one_sub_div v0.ne', le_div_iff₀ v0]; nlinarith
    linarith
  rcases le_total u v with h | h
  · rw [abs_sub_comm, abs_of_nonneg (by linarith), abs_sub_comm]
    exact (one hu.1 h hv.2).trans (le_abs_self _)
  · rw [abs_of_nonneg (by linarith)]
    exact (one hv.1 h hu.2).trans (le_abs_self _)

lemma log_logs_apart {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    |u - v| ≤ |log (-log u) - log (-log v)| := by
  have one : ∀ {u v : ℝ}, 0 < u → u < v → v < 1 → v - u ≤ log (-log u) - log (-log v) := by
    intro u v hu huv hv
    have hd : ∀ x ∈ Icc u v, HasDerivAt (fun x => log (-log x)) (-x⁻¹ / -log x) x := fun x hx =>
      ((hasDerivAt_log (hu.trans_le hx.1).ne').fun_neg).log
        (neg_pos.mpr (log_neg (hu.trans_le hx.1) (hx.2.trans_lt hv))).ne'
    obtain ⟨x, hx, eq⟩ := exists_hasDerivAt_eq_slope (fun x => log (-log x)) (fun x => -x⁻¹ / -log x) huv
      (fun x hx => (hd x hx).continuousAt.continuousWithinAt) fun x hx => hd x ⟨hx.1.le, hx.2.le⟩
    have x0 := hu.trans hx.1
    have x1 := hx.2.trans hv
    have n := neg_pos.mpr (log_neg x0 x1)
    have a : x * -log x ≤ 1 := by
      have := log_le_sub_one_of_pos (inv_pos.mpr x0)
      rw [log_inv] at this
      have := mul_le_mul_of_nonneg_left this x0.le
      rw [mul_sub, mul_inv_cancel₀ x0.ne'] at this
      linarith
    have b : -x⁻¹ / -log x ≤ -1 := by
      rw [neg_div, neg_le_neg_iff, le_div_iff₀ n, one_mul, le_inv_comm₀ n x0, ← one_div, le_div_iff₀ n]
      exact a
    rw [eq, div_le_iff₀ (by linarith)] at b
    linarith
  rcases lt_trichotomy u v with h | h | h
  · rw [abs_sub_comm, abs_of_nonneg (by linarith)]
    exact (one hu.1 h hv.2).trans (le_abs_self _)
  · rw [h]; simp
  · rw [abs_of_nonneg (by linarith), abs_sub_comm (log (-log u))]
    exact (one hv.1 h hu.2).trans (le_abs_self _)

lemma F_mem (L : Law) (z : ℝ) : L.F z ∈ Ioo (0 : ℝ) 1 := ⟨L.F_pos z, L.F_lt_one z⟩

/-! ## The families -/

lemma log_indep {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    log (indep.like ⟨[u, v], []⟩) = 0 := by
  have : indep.like ⟨[u, v], []⟩ = 1 := by
    simp only [Gen.like, indep, rng, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
      List.sum_cons, List.sum_nil]
    rw [show -(-log u + (-log v + 0)) = log u + log v by ring, exp_add, exp_log hu.1, exp_log hv.1]
    have := hu.1.ne'; have := hv.1.ne'
    field_simp
  rw [this, log_one]

/-- The Clayton, `θ ≥ 0`. -/
noncomputable def claytonJ {L : Law} (h : Tame L) : Joint L (claytonD L) (claytonE L) :=
  ofFamily clayton_family (clayton_raw h) 0 (by
    intro t ht z₁ z₂ h12
    have hu := F_mem L z₁
    have hv := F_mem L z₂
    have m := L.F_mono.monotone h12
    have l := log_le_log hu.1 m
    have eE : claytonE L z₁ z₂ = -log (L.F z₂) := by rw [claytonE, max_eq_right m]
    have eD : claytonD L z₁ z₂ = log (L.F z₂) - log (L.F z₁) := by
      rw [claytonD, abs_sub_comm, abs_of_nonneg (by linarith)]
    rw [eE, eD, sub_zero, zero_add]
    rcases eq_or_lt_of_le (mem_Ici.mp ht) with e | e
    · subst e
      have := log_neg hv.1 hv.2
      simp only [claytonAll, ite_true, log_indep hu hv]
      simp; linarith
    · have := clayton_density e hu (l := [L.F z₂]) (fun v hv' => by
        simp only [List.mem_singleton] at hv'; subst hv'; exact ⟨m, hv.2⟩)
      simp only [claytonAll, ite_eq_right e.ne']
      simp only [logDen, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, List.length_cons,
        List.length_nil, Finset.sum_range_succ, Finset.sum_range_zero] at this
      norm_num at this
      linarith)
    ⟨1, one_pos, fun z₁ z₂ => by rw [one_mul]; exact logs_apart (F_mem L _) (F_mem L _)⟩

/-- The Gumbel, `θ ≥ 1`. -/
noncomputable def gumbelJ {L : Law} (h : Tame L) : Joint L (gumbelD L) (gumbelE L) :=
  ofFamily gumbel_family (gumbel_raw h) (log 2) (by
    intro t ht z₁ z₂ h12
    have ht : 1 ≤ t := ht
    have hu := F_mem L z₁
    have hv := F_mem L z₂
    have m := L.F_mono.monotone h12
    have x0 := neg_log_pos L z₁
    have y0 := neg_log_pos L z₂
    have l := log_le_log y0 (neg_le_neg (log_le_log hu.1 m))
    have eE : gumbelE L z₁ z₂ = log (max 1 (1 / -log (L.F z₁))) - log (L.F z₂) := by
      rw [gumbelE, max_eq_right m, min_eq_left m]
    have eD : gumbelD L z₁ z₂ = log (-log (L.F z₁)) - log (-log (L.F z₂)) := by
      rw [gumbelD, abs_of_nonneg (by linarith)]
    have := gumbel_density ht hu (l := [L.F z₂]) (fun v hv' => by
      simp only [List.mem_singleton] at hv'; subst hv'; exact ⟨m, hv.2⟩)
    simp only [logDen, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, List.length_cons,
      List.length_nil, Finset.sum_range_succ, Finset.sum_range_zero] at this
    norm_num at this
    rw [eE, eD]
    set x := -log (L.F z₁)
    have M0 : 0 < max 1 (1 / x) := lt_max_of_lt_left one_pos
    have key : log (t - 1 + 2 * x) ≤ log 2 + log (1 + (t - 1)) + log (max 1 (1 / x)) + log x := by
      rw [← log_mul two_ne_zero (by linarith), ← log_mul (by nlinarith) M0.ne', ← log_mul (by positivity) x0.ne']
      refine log_le_log (by nlinarith) ?_
      have a : 1 ≤ max 1 (1 / x) * x := by
        have := mul_le_mul_of_nonneg_right (le_max_right 1 (1 / x)) x0.le
        rwa [show 1 / x * x = 1 by field_simp] at this
      have b : x ≤ max 1 (1 / x) * x := by nlinarith [le_max_left 1 (1 / x)]
      nlinarith
    simp only [x] at *
    norm_num at *
    linarith)
    ⟨1, one_pos, fun z₁ z₂ => by rw [one_mul]; exact log_logs_apart (F_mem L _) (F_mem L _)⟩

/-- What a turned series says: the Joe is the Clayton's row with the law mirrored. -/
noncomputable def joeD (L : Law) (z₁ z₂ : ℝ) : ℝ := claytonD L.mirror (-z₁) (-z₂)
noncomputable def joeE (L : Law) (z₁ z₂ : ℝ) : ℝ := claytonE L.mirror (-z₁) (-z₂)

/-- The Joe, `θ ≥ 1`. -/
noncomputable def joeJ {L : Law} (h : Tame L) : Joint L (joeD L) (joeE L) :=
  ofFamily joe_family (Raw.of_mirror (clayton_raw h.mirror)) 0 (by
    intro t ht z₁ z₂ h12
    have ht : 1 ≤ t := ht
    have hu := F_mem L z₁
    have hv := F_mem L z₂
    have m := L.F_mono.monotone h12
    have v1 : 0 < 1 - L.F z₂ := by linarith [hv.2]
    have l := log_le_log v1 (show 1 - L.F z₂ ≤ 1 - L.F z₁ by linarith)
    simp only [joeD, joeE, claytonE, claytonD, mirror_F]
    rw [max_eq_left (by linarith), abs_of_nonneg (by linarith)]
    have := joe_density ht hu (l := [L.F z₂]) (fun v hv' => by
      simp only [List.mem_singleton] at hv'; subst hv'; exact ⟨m, hv.2⟩)
    simp only [logDen, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, List.length_cons,
      List.length_nil] at this
    norm_num at this
    norm_num
    linarith)
    ⟨1, one_pos, fun z₁ z₂ => by
      rw [one_mul]
      simp only [joeD, claytonD, mirror_F]
      have a : ∀ z, 1 - L.F z ∈ Ioo (0 : ℝ) 1 := fun z => ⟨by linarith [L.F_lt_one z], by linarith [L.F_pos z]⟩
      have := logs_apart (a z₁) (a z₂)
      rwa [show 1 - L.F z₁ - (1 - L.F z₂) = -(L.F z₁ - L.F z₂) by ring, abs_neg] at this⟩

/-- The Frank, `θ ≥ 0`. -/
noncomputable def frankJ {L : Law} (h : Tame L) : Joint L (frankD L) fun _ _ => 0 :=
  ofFamily frank_family (frank_raw h) 0 (by
    intro t ht z₁ z₂ _
    have := CopulasCovariates.frank_right_side (t := t) ht (F_mem L z₁) (F_mem L z₂)
    rw [CopulasFrankTwo.like_right (s := .seen (L.F z₁)) (q := .seen (L.F z₂)) ht (F_mem L z₁) (F_mem L z₂)] at this
    simp only [told] at this
    simp only [frankD]
    norm_num
    linarith)
    ⟨1, one_pos, fun z₁ z₂ => by rw [one_mul]; exact le_rfl⟩

end Surpyval.CopulasJoint
