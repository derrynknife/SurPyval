import SurpyvalProofs.CopulasTheorem1
import SurpyvalProofs.CopulasFrank

/-!
# When the Clayton, Gumbel, Joe and Frank copulas have a best answer

`docs/proofs/copulas.rst`, Theorem 1 and its corollary for each family over its whole range, the
value that gives independence included: the likelihood of any row is continuous there.
-/

open Set Filter Topology

namespace Surpyval.CopulasRows

/-! ## Continuity -/

/-- The generators `G i` tend to `g0`: `psi` at every point, `tau`, and its slope. -/
structure Moves {ι : Type*} (l : Filter ι) (G : ι → Gen) (g0 : Gen) : Prop where
  good : ∀ᶠ i in l, (G i).Good
  good0 : g0.Good
  psi : ∀ t > 0, Tendsto (fun i => (G i).D 0 t) l (𝓝 (g0.D 0 t))
  tau : ∀ w ∈ Ioc (0 : ℝ) 1, Tendsto (fun i => (G i).tau w) l (𝓝 (g0.tau w))
  g : ∀ u ∈ Ioo (0 : ℝ) 1, Tendsto (fun i => (G i).g u) l (𝓝 (g0.g u))

section Moves

variable {ι : Type*} {l : Filter ι} {G : ι → Gen} {g0 : Gen}

lemma Moves.rng_pos_point (h : Moves l G g0) (k : ℕ) (r : List (ℝ × ℝ)) (hr : Legal r) :
    ∀ t > 0, ∀ x : ι → ℝ, Tendsto x l (𝓝 t) →
      Tendsto (fun i => rng (G i).D (G i).tau k r (x i)) l (𝓝 (rng g0.D g0.tau k r t)) := by
  have base := chain_limit (F := fun i => (G i).D) (h.good.mono fun i g => g.chain)
    (h.good.mono fun i g k _ => g.pos k) h.good0.chain h.psi
  induction r with
  | nil =>
    intro t ht x hx
    refine limit_along (F := fun i => (G i).D k) ?_ (base k) ht
      (h.good0.chain k t ht).continuousAt hx
    exact h.good.mono fun i g => (rng_anti (r := []) (k := k) g.chain g.falls (k0 := 0)
      (fun k _ => g.pos k) (fun _ h => by simp at h) (by omega)).antitoneOn
  | cons p r ih =>
    obtain ⟨a, b⟩ := p
    obtain ⟨h1, h2, h3⟩ := hr.head
    simp only at h1 h2 h3
    intro t ht x hx
    have mb : b ∈ Ioc (0 : ℝ) 1 := ⟨h1.trans_lt h2, h3⟩
    have tb := ih hr.tail (t + g0.tau b) (by linarith [h.good0.falls.nonneg mb]) _
      (hx.add (h.tau b mb))
    by_cases a0 : a = 0
    · simpa [rng, a0] using tb
    · have ma : a ∈ Ioc (0 : ℝ) 1 := ⟨lt_of_le_of_ne h1 (Ne.symm a0), (h2.trans_le h3).le⟩
      have ta := ih hr.tail (t + g0.tau a) (by linarith [h.good0.falls.nonneg ma]) _
        (hx.add (h.tau a ma))
      simpa [rng, a0] using tb.sub ta

lemma Moves.psi_zero (h : Moves l G g0) {x : ι → ℝ} (hx : Tendsto x l (𝓝 0))
    (h0 : ∀ᶠ i in l, 0 ≤ x i) : Tendsto (fun i => (G i).D 0 (x i)) l (𝓝 1) := by
  refine Metric.tendsto_nhds.mpr fun ε hε => ?_
  have c := h.good0.cont 0 (mem_Ici.mpr le_rfl)
  rw [ContinuousWithinAt, h.good0.zero] at c
  have c' := (Metric.tendsto_nhds.mp (c.mono_left (nhdsWithin_mono (0 : ℝ) Ioi_subset_Ici_self)))
    (ε / 2) (by positivity)
  obtain ⟨d, hd, hd0⟩ := (c'.and self_mem_nhdsWithin).exists
  have hd0 : 0 < d := hd0
  filter_upwards [h.good, h0, hx.eventually_le_const hd0,
    (Metric.tendsto_nhds.mp (h.psi d hd0)) (ε / 2) (by positivity)] with i g a b n
  have anti := (g.rng_anti0 (r := []) (fun _ h => by simp at h)).antitoneOn
  have lo : (G i).D 0 d ≤ (G i).D 0 (x i) := anti (mem_Ici.mpr a) (mem_Ici.mpr hd0.le) b
  have hi : (G i).D 0 (x i) ≤ 1 := by
    rw [← g.zero]; exact anti (mem_Ici.mpr le_rfl) (mem_Ici.mpr a) a
  rw [Real.dist_eq, abs_lt] at hd n ⊢
  constructor <;> linarith [hd.1, n.1]

lemma Moves.rng_zero (h : Moves l G g0) (r : List (ℝ × ℝ)) (hr : Legal r) :
    ∀ t ≥ 0, ∀ x : ι → ℝ, Tendsto x l (𝓝 t) → (∀ᶠ i in l, 0 ≤ x i) →
      Tendsto (fun i => rng (G i).D (G i).tau 0 r (x i)) l (𝓝 (rng g0.D g0.tau 0 r t)) := by
  induction r with
  | nil =>
    intro t ht x hx h0
    rcases ht.eq_or_lt with e | e
    · subst e
      simpa [rng, h.good0.zero] using h.psi_zero hx h0
    · exact h.rng_pos_point 0 [] hr t e x hx
  | cons p r ih =>
    obtain ⟨a, b⟩ := p
    obtain ⟨h1, h2, h3⟩ := hr.head
    simp only at h1 h2 h3
    intro t ht x hx h0
    have step : ∀ v ∈ Ioc (0 : ℝ) 1, Tendsto (fun i => rng (G i).D (G i).tau 0 r
        (x i + (G i).tau v)) l (𝓝 (rng g0.D g0.tau 0 r (t + g0.tau v))) := by
      intro v hv
      refine ih hr.tail _ (add_nonneg ht (h.good0.falls.nonneg hv)) _ (hx.add (h.tau v hv)) ?_
      filter_upwards [h0, h.good] with i i1 g
      exact add_nonneg i1 (g.falls.nonneg hv)
    have tb := step b ⟨h1.trans_lt h2, h3⟩
    by_cases a0 : a = 0
    · simpa [rng, a0] using tb
    · have ta := step a ⟨lt_of_le_of_ne h1 (Ne.symm a0), (h2.trans_le h3).le⟩
      simpa [rng, a0] using tb.sub ta

/-- The likelihood of every row moves with the generator. -/
lemma Moves.like (h : Moves l G g0) {s : Says} (hs : s.Legal) :
    Tendsto (fun i => (G i).like s) l (𝓝 (g0.like s)) := by
  obtain ⟨seen, r⟩ := s
  obtain ⟨hl, hr⟩ := hs
  simp only at hl hr
  have prod : Tendsto (fun i => (seen.map (G i).g).prod) l (𝓝 (seen.map g0.g).prod) :=
    tendsto_list_prod seen fun u hu => h.g u (hl u hu)
  have sum : Tendsto (fun i => (seen.map (G i).tau).sum) l (𝓝 (seen.map g0.tau).sum) :=
    tendsto_list_sum seen fun u hu => h.tau u ⟨(hl u hu).1, (hl u hu).2.le⟩
  refine prod.mul ?_
  rcases eq_or_ne seen [] with rfl | hne
  · simpa using h.rng_zero r hr 0 le_rfl (fun _ => 0) tendsto_const_nhds
      (Eventually.of_forall fun _ => le_rfl)
  · exact h.rng_pos_point _ r hr _ (h.good0.sum_tau_pos hl hne) _ sum

lemma Moves.logLik (h : Moves l G g0) {rows : List Row} (hr : ∀ r ∈ rows, r.Legal) :
    Tendsto (fun i => CopulasRows.logLik rows (G i)) l (𝓝 (CopulasRows.logLik rows g0)) :=
  tendsto_list_sum rows fun r h' =>
    ((h.like (hr r h').1).log (h.good0.like_pos (hr r h').1).ne').const_mul r.n

end Moves

/-! ## The general statement -/

/-- A family over the parameters from `t0` on: each is a generator, it moves with its parameter,
and it runs to perfect dependence. -/
structure Family (G : ℝ → Gen) (γ : ℝ → ℝ) (t0 : ℝ) : Prop where
  runs : Runs G γ
  good : ∀ θ ∈ Ici t0, (G θ).Good
  moves : ∀ θ ∈ Ici t0, Moves (𝓝[Ici t0] θ) G (G θ)

/-- The log-likelihood has a highest value over the range from `t0` on. -/
def HasBest (G : ℝ → Gen) (t0 : ℝ) (rows : List Row) : Prop :=
  ∃ t ∈ Ici t0, ∀ s ∈ Ici t0, logLik rows (G s) ≤ logLik rows (G t)

section Family

variable {G : ℝ → Gen} {γ : ℝ → ℝ} {t0 : ℝ} (hG : Family G γ t0)
include hG

lemma Family.cont {rows : List Row} (hr : ∀ r ∈ rows, r.Legal) :
    ContinuousOn (fun θ => logLik rows (G θ)) (Ici t0) :=
  fun θ hθ => (hG.moves θ hθ).logLik hr

/-- **Theorem 1** of copulas.rst, whole, for a family with one end: there is a best answer exactly
if some row is ruled out; or none is, and the powers sum to less than 0; or to 0, and some parameter
is at least as good as the limit. -/
theorem Family.best_iff {rows : List Row} (hr : ∀ r ∈ rows, r.Legal) :
    HasBest G t0 rows ↔
      (∃ r ∈ rows, ∀ p, ¬r.told.Can p) ∨ powerSum rows < 0 ∨
      (powerSum rows = 0 ∧ ∃ B, Tendsto (fun θ => logLik rows (G θ)) atTop (𝓝 B) ∧
        ∃ t ∈ Ici t0, B ≤ logLik rows (G t)) := by
  by_cases h : ∃ r ∈ rows, ∀ p, ¬r.told.Can p
  · simp only [h, true_or, iff_true]
    exact best_of_falling (hG.cont hr) (ruled_out hG.runs hr h)
  have h' : ∀ r ∈ rows, ∃ p, r.told.Can p := by push Not at h; exact h
  simp only [h, false_or]
  rcases lt_trichotomy (powerSum rows) 0 with s | s | s
  · simp only [s, true_or, iff_true]
    exact best_of_falling (hG.cont hr) (power_down hG.runs hr h' s)
  · obtain ⟨B, hB⟩ := power_none hG.runs hr h' s
    simp only [s, lt_irrefl, false_or, true_and]
    rw [HasBest, best_iff_reaches (hG.cont hr) hB]
    exact ⟨fun t => ⟨B, hB, t⟩, fun ⟨B', hB', t⟩ => tendsto_nhds_unique hB' hB ▸ t⟩
  · refine iff_of_false (none_of_rising (power_up hG.runs hr h' s)) ?_
    rintro (h | ⟨h, -⟩) <;> linarith

/-- **Theorem 1 (c)** of copulas.rst: rows that are each seen in one series, inside the ranges, or
in none, with ranges that all start at 0 or all end at 1. There is no best answer. -/
theorem Family.none_below {rows : List Row} (hr : ∀ r ∈ rows, r.Legal) (h0 : rows ≠ [])
    (h : ∀ r ∈ rows, ∃ B, Below r.told B) : ¬HasBest G t0 rows := by
  obtain ⟨L, h1, h2⟩ := below_everywhere hG.runs hr h0 h
  rw [HasBest, best_iff_reaches (hG.cont hr) h1]
  rintro ⟨t, ht, hL⟩
  exact absurd (h2 _ (hG.good t ht)) (not_lt.mpr hL)

/-- **Corollary** of Theorem 1 of copulas.rst: every row is seen in two series or more. There is a
best answer exactly if some row is ruled out. -/
theorem Family.best_iff_two_seen {rows : List Row} (hr : ∀ r ∈ rows, r.Legal) (h0 : rows ≠ [])
    (h2 : ∀ r ∈ rows, 2 ≤ r.told.seen.length) :
    HasBest G t0 rows ↔ ∃ r ∈ rows, ∀ p, ¬r.told.Can p := by
  have pos : 0 < powerSum rows := by
    refine List.sum_pos _ (fun x hx => ?_) (by simpa using h0)
    obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hx
    have a := h2 r hr'
    have ne : r.told.seen ≠ [] := List.length_pos_iff.mp (by omega)
    have b : (2 : ℝ) ≤ r.told.seen.length := by exact_mod_cast a
    refine mul_pos (hr r hr').2 ?_
    simp only [Says.power, ne, ne_eq, not_false_eq_true, ite_true]
    linarith
  rw [hG.best_iff hr]
  constructor
  · rintro (h | h | ⟨h, -⟩)
    · exact h
    · linarith
    · linarith
  · exact Or.inl

end Family

/-! ## The four families -/

/-- The Clayton over `θ ≥ 0`, with independence at 0. -/
noncomputable def claytonAll (θ : ℝ) : Gen := if θ = 0 then indep else clayton θ

/-- The Frank over `θ ≥ 0`, with independence at 0. -/
noncomputable def frankAll (θ : ℝ) : Gen := if θ = 0 then indep else frank θ

lemma Runs.congr {G H : ℝ → Gen} {γ : ℝ → ℝ} (h : Runs G γ) (e : ∀ᶠ θ in atTop, G θ = H θ) :
    Runs H γ where
  good := by filter_upwards [h.good, e] with θ a b; rwa [← b]
  gpos := h.gpos
  ratio u hu := (h.ratio u hu).congr' (by filter_upwards [e] with θ b; rw [b])
  apart u w h1 h2 h3 := by
    obtain ⟨d, hd, hh⟩ := h.apart u w h1 h2 h3
    exact ⟨d, hd, by filter_upwards [hh, e] with θ a b; rwa [← b]⟩
  near u hu t ht := (h.near u hu t ht).congr' (by filter_upwards [e] with θ b; rw [b])

/-- `f θ / θ` tends to the slope of `f` at 0. -/
lemma slope_right {f : ℝ → ℝ} {c : ℝ} (h : HasDerivAt f c 0) (h0 : f 0 = 0) :
    Tendsto (fun θ => f θ / θ) (𝓝[≠] 0) (𝓝 c) := by
  refine h.tendsto_slope_zero.congr fun θ => ?_
  simp [h0, div_eq_inv_mul]

/-- A family that is `indep` at 0 and `H` elsewhere moves at 0 if `H` tends to it. -/
lemma moves_at_zero {H : ℝ → Gen} (good : ∀ θ > 0, (H θ).Good)
    (psi : ∀ t > 0, Tendsto (fun θ => (H θ).D 0 t) (𝓝[>] 0) (𝓝 (indep.D 0 t)))
    (tau : ∀ w ∈ Ioc (0 : ℝ) 1, Tendsto (fun θ => (H θ).tau w) (𝓝[>] 0) (𝓝 (indep.tau w)))
    (g : ∀ u ∈ Ioo (0 : ℝ) 1, Tendsto (fun θ => (H θ).g u) (𝓝[>] 0) (𝓝 (indep.g u))) :
    Moves (𝓝[Ici 0] 0) (fun θ => if θ = 0 then indep else H θ) indep := by
  have glue : ∀ f : Gen → ℝ, Tendsto (fun θ => f (H θ)) (𝓝[>] 0) (𝓝 (f indep)) →
      Tendsto (fun θ => f (if θ = 0 then indep else H θ)) (𝓝[Ici 0] 0) (𝓝 (f indep)) := by
    intro f hf
    rw [← insert_Ioi, nhdsWithin_insert, tendsto_sup]
    refine ⟨by rw [tendsto_pure_left]; intro s hs; simpa using mem_of_mem_nhds hs,
      hf.congr' ?_⟩
    filter_upwards [self_mem_nhdsWithin] with θ hθ
    rw [ite_eq_right (ne_of_gt hθ)]
  refine ⟨?_, indep_good, fun t ht => glue (fun G => G.D 0 t) (psi t ht),
    fun w hw => glue (fun G => G.tau w) (tau w hw), fun u hu => glue (fun G => G.g u) (g u hu)⟩
  filter_upwards [self_mem_nhdsWithin] with θ hθ
  split_ifs with h
  · exact indep_good
  · exact good θ (lt_of_le_of_ne hθ (Ne.symm h))

/-- Away from 0 it moves as `H` does. -/
lemma moves_off_zero {H : ℝ → Gen} {θ : ℝ} (hθ : 0 < θ) (h : Moves (𝓝 θ) H (H θ)) :
    Moves (𝓝[Ici 0] θ) (fun θ => if θ = 0 then indep else H θ) (H θ) := by
  have e : ∀ᶠ s in 𝓝[Ici 0] θ, H s = if s = 0 then indep else H s := by
    filter_upwards [nhdsWithin_le_nhds (eventually_ne_nhds hθ.ne')] with s hs
    rw [ite_eq_right hs]
  have le : 𝓝[Ici 0] θ ≤ 𝓝 θ := nhdsWithin_le_nhds
  exact ⟨by filter_upwards [le h.good, e] with s a b; rwa [← b], h.good0,
    fun t ht => ((h.psi t ht).mono_left le).congr' (by
      filter_upwards [e] with s b; exact congrArg (fun G : Gen => G.D 0 t) b),
    fun w hw => ((h.tau w hw).mono_left le).congr' (by
      filter_upwards [e] with s b; exact congrArg (fun G : Gen => G.tau w) b),
    fun u hu => ((h.g u hu).mono_left le).congr' (by
      filter_upwards [e] with s b; exact congrArg (fun G : Gen => G.g u) b)⟩

theorem clayton_family : Family claytonAll (fun u => u) 0 where
  runs := clayton_runs.congr (by
    filter_upwards [eventually_gt_atTop 0] with θ h
    rw [claytonAll, ite_eq_right h.ne'])
  good θ hθ := by
    rw [claytonAll]; split_ifs with h
    · exact indep_good
    · exact clayton_good (lt_of_le_of_ne hθ (Ne.symm h))
  moves θ hθ := by
    rcases (mem_Ici.mp hθ).eq_or_lt with h | h
    · subst h
      have : claytonAll 0 = indep := by simp [claytonAll]
      rw [this]
      refine moves_at_zero (fun θ => clayton_good) (fun t ht => ?_) (fun w hw => ?_) fun u hu => ?_
      · -- `(1 + θ t)^(-1/θ) → e^(-t)`
        have d : HasDerivAt (fun θ : ℝ => Real.log (1 + θ * t)) t 0 := by
          have := (((hasDerivAt_id (0 : ℝ)).mul_const t).const_add 1).log (by norm_num)
          simpa using this
        have := ((slope_right d (by simp)).mono_left (nhdsWithin_mono (0 : ℝ) above_ne)).neg.rexp
        refine this.congr' ?_
        filter_upwards [self_mem_nhdsWithin] with θ hθ
        have hθ : 0 < θ := hθ
        simp only [clayton, Finset.range_zero, Finset.prod_empty, one_mul, Nat.cast_zero, sub_zero]
        rw [Real.rpow_def_of_pos (by positivity)]
        congr 1; ring
      · have d : HasDerivAt (fun θ : ℝ => w ^ (-θ) - 1) (-Real.log w) 0 := by
          have := ((hasDerivAt_id (0 : ℝ)).fun_neg.const_rpow hw.1).sub_const 1
          simpa using this
        exact (slope_right d (by simp)).mono_left (nhdsWithin_mono (0 : ℝ) above_ne)
      · have : Continuous fun θ : ℝ => u ^ (-θ - 1) :=
          Real.continuous_const_rpow hu.1.ne' |>.comp (by fun_prop)
        have := (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
        simpa [clayton, indep, Real.rpow_neg_one] using this
    · have : claytonAll θ = clayton θ := by rw [claytonAll, ite_eq_right h.ne']
      rw [this]
      refine moves_off_zero h ⟨(eventually_gt_nhds h).mono fun s => clayton_good, clayton_good h,
        fun t ht => ?_, fun w hw => ?_, fun u hu => ?_⟩
      · simp only [clayton, Finset.range_zero, Finset.prod_empty, one_mul, Nat.cast_zero, sub_zero]
        have p : 0 < 1 + θ * t := by positivity
        have c1 : ContinuousAt (fun s : ℝ => 1 + s * t) θ := by fun_prop
        have c2 : ContinuousAt (fun s : ℝ => -(1 / s)) θ :=
          (continuousAt_const.div continuousAt_id h.ne').neg
        exact c1.rpow c2 (Or.inl p.ne')
      · have c1 : ContinuousAt (fun s : ℝ => w ^ (-s)) θ :=
          (Real.continuous_const_rpow hw.1.ne' |>.comp continuous_neg).continuousAt
        exact (c1.sub continuousAt_const).div continuousAt_id h.ne'
      · exact (Real.continuous_const_rpow hu.1.ne' |>.comp
          (show Continuous fun s : ℝ => -s - 1 by fun_prop)).continuousAt

/-- Where the family moves in a whole neighbourhood, it does within a set. -/
lemma Moves.within {G : ℝ → Gen} {θ : ℝ} {S : Set ℝ} (good : ∀ s ∈ S, (G s).Good) (hθ : θ ∈ S)
    (psi : ∀ t > 0, ContinuousAt (fun s => (G s).D 0 t) θ)
    (tau : ∀ w ∈ Ioc (0 : ℝ) 1, ContinuousAt (fun s => (G s).tau w) θ)
    (g : ∀ u ∈ Ioo (0 : ℝ) 1, ContinuousAt (fun s => (G s).g u) θ) :
    Moves (𝓝[S] θ) G (G θ) :=
  ⟨by filter_upwards [self_mem_nhdsWithin] with s hs using good s hs, good θ hθ,
    fun t ht => (psi t ht).tendsto.mono_left nhdsWithin_le_nhds,
    fun w hw => (tau w hw).tendsto.mono_left nhdsWithin_le_nhds,
    fun u hu => (g u hu).tendsto.mono_left nhdsWithin_le_nhds⟩

theorem gumbel_family : Family gumbel (fun u => -(u * Real.log u)) 1 where
  runs := gumbel_runs
  good θ hθ := gumbel_good hθ
  moves θ hθ := by
    have h : 0 < θ := one_pos.trans_le hθ
    have inv : ContinuousAt (fun s : ℝ => 1 / s) θ := continuousAt_const.div continuousAt_id h.ne'
    refine Moves.within (fun s hs => gumbel_good hs) hθ (fun t ht => ?_) (fun w hw => ?_)
      fun u hu => ?_
    · simp only [gumbel, gumbelPoly, pow_zero, inv_one, one_mul, Polynomial.eval_one, mul_one]
      exact ((continuousAt_const.rpow inv (Or.inl ht.ne')).neg).rexp
    · exact continuousAt_const.rpow continuousAt_id (Or.inr h)
    · have x0 : -Real.log u ≠ 0 := (neg_pos.mpr (Real.log_neg hu.1 hu.2)).ne'
      exact (continuousAt_id.mul (continuousAt_const.rpow
        (continuousAt_id.sub continuousAt_const) (Or.inl x0))).mul continuousAt_const

theorem joe_family : Family joe (fun u => 1 - u) 1 where
  runs := joe_runs
  good θ hθ := joe_good hθ
  moves θ hθ := by
    have h : 0 < θ := one_pos.trans_le hθ
    have inv : ContinuousAt (fun s : ℝ => 1 / s) θ := continuousAt_const.div continuousAt_id h.ne'
    have pow : ∀ v ∈ Ioc (0 : ℝ) 1, ContinuousAt (fun s : ℝ => (1 - v) ^ s) θ ∧
        1 - (1 - v) ^ θ ≠ 0 := fun v hv =>
      ⟨continuousAt_const.rpow continuousAt_id (Or.inr h), by
        have := Real.rpow_lt_one (show 0 ≤ 1 - v by linarith [hv.2]) (by linarith [hv.1]) h
        linarith⟩
    refine Moves.within (fun s hs => joe_good hs) hθ (fun t ht => ?_) (fun w hw => ?_)
      fun u hu => ?_
    · have p : 1 - Real.exp (-t) ≠ 0 := by linarith [exp_below_one (neg_lt_zero.mpr ht)]
      exact continuousAt_const.sub (continuousAt_const.rpow inv (Or.inl p))
    · exact ((continuousAt_const.sub (pow w hw).1).log (pow w hw).2).neg
    · have x0 : 1 - u ≠ 0 := by linarith [hu.2]
      have m : u ∈ Ioc (0 : ℝ) 1 := ⟨hu.1, hu.2.le⟩
      exact (continuousAt_id.mul (continuousAt_const.rpow
        (continuousAt_id.sub continuousAt_const) (Or.inl x0))).div
        (continuousAt_const.sub (pow u m).1) (pow u m).2

/-- `(1 - e^(-θ u)) / θ → u`. -/
lemma frank_small (u : ℝ) :
    Tendsto (fun θ : ℝ => (1 - Real.exp (-(θ * u))) / θ) (𝓝[>] 0) (𝓝 u) := by
  have d : HasDerivAt (fun θ : ℝ => 1 - Real.exp (-(θ * u))) u 0 := by
    have := (((hasDerivAt_id (0 : ℝ)).mul_const u).fun_neg.exp).const_sub 1
    simpa using this
  exact (slope_right d (by simp)).mono_left (nhdsWithin_mono (0 : ℝ) above_ne)

theorem frank_family : Family frankAll (fun _ => 1) 0 where
  runs := frank_runs.congr (by
    filter_upwards [eventually_gt_atTop 0] with θ h
    rw [frankAll, ite_eq_right h.ne'])
  good θ hθ := by
    rw [frankAll]; split_ifs with h
    · exact indep_good
    · exact frank_good (lt_of_le_of_ne hθ (Ne.symm h))
  moves θ hθ := by
    rcases (mem_Ici.mp hθ).eq_or_lt with h | h
    · subst h
      have : frankAll 0 = indep := by simp [frankAll]
      rw [this]
      refine moves_at_zero (fun θ => frank_good) (fun t ht => ?_) (fun w hw => ?_) fun u hu => ?_
      · have d : HasDerivAt (fun θ : ℝ => -Real.log (1 - (1 - Real.exp (-θ)) * Real.exp (-t)))
            (Real.exp (-t)) 0 := by
          have := (((((hasDerivAt_id (0 : ℝ)).fun_neg.exp).const_sub 1).mul_const
            (Real.exp (-t))).const_sub 1).log (by simp)
          simpa using this.fun_neg
        exact (slope_right d (by simp)).mono_left (nhdsWithin_mono (0 : ℝ) above_ne)
      · have a := (frank_small w).div (frank_small 1) one_ne_zero
        have b := (a.log (by simpa using hw.1.ne')).neg
        simp only [div_one] at b
        refine b.congr' ?_
        filter_upwards [self_mem_nhdsWithin] with θ hθ
        have hθ : θ ≠ 0 := ne_of_gt hθ
        simp only [frank, Pi.div_apply, mul_one]
        rw [div_div_div_cancel_right₀ hθ]
      · have e : Tendsto (fun θ : ℝ => Real.exp (-(θ * u))) (𝓝[>] 0) (𝓝 1) := by
          have c : Continuous fun θ : ℝ => Real.exp (-(θ * u)) := by fun_prop
          simpa using (c.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
        have a := e.div (frank_small u) hu.1.ne'
        rw [one_div] at a
        refine a.congr' ?_
        filter_upwards [self_mem_nhdsWithin] with θ hθ
        simp only [frank, Pi.div_apply]
        rw [div_div_eq_mul_div, mul_comm]
    · have : frankAll θ = frank θ := by rw [frankAll, ite_eq_right h.ne']
      rw [this]
      have G0 : ∀ v > (0 : ℝ), 1 - Real.exp (-(θ * v)) ≠ 0 := fun v hv => by
        linarith [exp_below_one (neg_lt_zero.mpr (mul_pos h hv))]
      have G1 : 1 - Real.exp (-θ) ≠ 0 := by simpa using G0 1 one_pos
      refine moves_off_zero h ⟨(eventually_gt_nhds h).mono fun s => frank_good, frank_good h,
        fun t ht => ?_, fun w hw => ?_, fun u hu => ?_⟩
      · have p : 1 - (1 - Real.exp (-θ)) * Real.exp (-t) ≠ 0 := by
          have a := exp_below_one (neg_lt_zero.mpr ht)
          have b := Real.exp_pos (-θ)
          have c := exp_below_one (neg_lt_zero.mpr h)
          have := Real.exp_pos (-t)
          nlinarith
        have c1 : ContinuousAt (fun s : ℝ => 1 - (1 - Real.exp (-s)) * Real.exp (-t)) θ := by
          fun_prop
        exact ((c1.log p).neg).div continuousAt_id h.ne'
      · have c1 : ContinuousAt (fun s : ℝ => 1 - Real.exp (-(s * w))) θ := by fun_prop
        have c2 : ContinuousAt (fun s : ℝ => 1 - Real.exp (-s)) θ := by fun_prop
        exact ((c1.div c2 G1).log (div_ne_zero (G0 w hw.1) G1)).neg
      · have c1 : ContinuousAt (fun s : ℝ => s * Real.exp (-(s * u))) θ := by fun_prop
        have c2 : ContinuousAt (fun s : ℝ => 1 - Real.exp (-(s * u))) θ := by fun_prop
        exact c1.div c2 (G0 u hu.1)

/-! ## Theorem 1, family by family -/

/-- **Theorem 1** of copulas.rst for the Clayton, `θ ≥ 0`. -/
theorem clayton_best_iff {rows : List Row} (hr : ∀ r ∈ rows, r.Legal) :
    HasBest claytonAll 0 rows ↔
      (∃ r ∈ rows, ∀ p, ¬r.told.Can p) ∨ powerSum rows < 0 ∨
      (powerSum rows = 0 ∧ ∃ B, Tendsto (fun θ => logLik rows (claytonAll θ)) atTop (𝓝 B) ∧
        ∃ t ∈ Ici (0 : ℝ), B ≤ logLik rows (claytonAll t)) := clayton_family.best_iff hr

/-- **Theorem 1** of copulas.rst for the Gumbel, `θ ≥ 1`. -/
theorem gumbel_best_iff {rows : List Row} (hr : ∀ r ∈ rows, r.Legal) :
    HasBest gumbel 1 rows ↔
      (∃ r ∈ rows, ∀ p, ¬r.told.Can p) ∨ powerSum rows < 0 ∨
      (powerSum rows = 0 ∧ ∃ B, Tendsto (fun θ => logLik rows (gumbel θ)) atTop (𝓝 B) ∧
        ∃ t ∈ Ici (1 : ℝ), B ≤ logLik rows (gumbel t)) := gumbel_family.best_iff hr

/-- **Theorem 1** of copulas.rst for the Joe, `θ ≥ 1`. -/
theorem joe_best_iff {rows : List Row} (hr : ∀ r ∈ rows, r.Legal) :
    HasBest joe 1 rows ↔
      (∃ r ∈ rows, ∀ p, ¬r.told.Can p) ∨ powerSum rows < 0 ∨
      (powerSum rows = 0 ∧ ∃ B, Tendsto (fun θ => logLik rows (joe θ)) atTop (𝓝 B) ∧
        ∃ t ∈ Ici (1 : ℝ), B ≤ logLik rows (joe t)) := joe_family.best_iff hr

/-- **Theorem 1** of copulas.rst for the Frank over `θ ≥ 0`, as for three series or more. -/
theorem frank_best_iff {rows : List Row} (hr : ∀ r ∈ rows, r.Legal) :
    HasBest frankAll 0 rows ↔
      (∃ r ∈ rows, ∀ p, ¬r.told.Can p) ∨ powerSum rows < 0 ∨
      (powerSum rows = 0 ∧ ∃ B, Tendsto (fun θ => logLik rows (frankAll θ)) atTop (𝓝 B) ∧
        ∃ t ∈ Ici (0 : ℝ), B ≤ logLik rows (frankAll t)) := frank_family.best_iff hr

end Surpyval.CopulasRows

#print axioms Surpyval.CopulasRows.clayton_best_iff
#print axioms Surpyval.CopulasRows.gumbel_best_iff
#print axioms Surpyval.CopulasRows.joe_best_iff
#print axioms Surpyval.CopulasRows.frank_best_iff
#print axioms Surpyval.CopulasRows.Family.none_below
#print axioms Surpyval.CopulasRows.Family.best_iff_two_seen
