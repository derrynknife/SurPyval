import SurpyvalProofs.AdditiveLaws

/-!
# Additive hazards: data on which the log-likelihood has no upper limit

Theorems A1 and A2 of `docs/proofs/additive_distributional.rst`: `additive_no_limit`, for each of the six laws, and `additive_no_limit_paired` for a Weibull
and a Gumbel. The first is proven for any baseline that has a path as in the section "More baselines" (`GathersAt`, `additive_no_limit_path`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveNoLimit

open Surpyval.AdditiveDefinitions

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-! ## What the theorems ask of the data -/

/-- Conditions 1 and 2 of Theorem A1, at the age `A`: for each later age `r` at which a unit was seen, `u r` takes 1 from the units seen at `r` and moves no
other unit; and `d` takes from no unit, but perhaps from those seen at `A`. -/
structure Moves (D : AddData ι p) (A : ℝ) (u : ℝ → Fin p → ℝ) (d : Fin p → ℝ) : Prop where
  at_r : ∀ i j, A < D.x i → D.x j = D.x i → u (D.x i) ⬝ᵥ D.z j = -1
  off_r : ∀ i j, A < D.x i → D.x j ≠ D.x i → u (D.x i) ⬝ᵥ D.z j = 0
  d_up : ∀ i, D.x i ≠ A → 0 ≤ d ⬝ᵥ D.z i

/-- The ages after `A` at which a unit was seen. -/
noncomputable def lateAges (D : AddData ι p) (A : ℝ) : Finset ℝ := (Finset.univ.image D.x).filter (A < ·)

/-- The coefficients of the path: `d`, and `H_0(r) / r` times each `u r`. -/
noncomputable def pathCoef (D : AddData ι p) (A : ℝ) (u : ℝ → Fin p → ℝ) (d : Fin p → ℝ) (B : Base) : Fin p → ℝ :=
  d + ∑ r ∈ lateAges D A, (B.cum r / r) • u r

lemma pathCoef_dot {D : AddData ι p} {A : ℝ} {u : ℝ → Fin p → ℝ} {d : Fin p → ℝ} (h : Moves D A u d) (B : Base) (i : ι) :
    pathCoef D A u d B ⬝ᵥ D.z i = d ⬝ᵥ D.z i - if A < D.x i then B.cum (D.x i) / D.x i else 0 := by
  have h1 : ∀ r ∈ lateAges D A, ((B.cum r / r) • u r) ⬝ᵥ D.z i = if r = D.x i then -(B.cum r / r) else 0 := by
    intro r hr
    obtain ⟨hr, hA⟩ := Finset.mem_filter.1 hr
    obtain ⟨j, -, rfl⟩ := Finset.mem_image.1 hr
    rw [smul_dotProduct, smul_eq_mul]
    split_ifs with e
    · rw [h.at_r j i hA e.symm]; ring
    · rw [h.off_r j i hA fun e' => e e'.symm, mul_zero]
  rw [pathCoef, add_dotProduct, sum_dotProduct, Finset.sum_congr rfl h1, Finset.sum_ite_eq']
  simp only [lateAges, Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and, exists_apply_eq_apply]
  split_ifs <;> ring

/-! ## A path of the baseline -/

/-- The baseline *gathers* at the age `A` along a path (the filter `l`), as far as the age `r` for each `r` with `ok r`: (i) to (iii) of "More baselines".
Before `A` its cumulative hazard goes to 0; at `A` that has a limit above 0, and the hazard goes to infinity; at a later age both go to infinity, with
`r h_0 / H_0` in the end above a number that is above 1. (That the hazard before `A` goes to 0 too is not needed.) -/
structure GathersAt {α : Type*} (l : Filter α) (B : α → Base) (A : ℝ) (ok : ℝ → Prop) : Prop where
  haz_nonneg : ∀ᶠ k in l, ∀ x > 0, 0 ≤ (B k).haz x
  cum_nonneg : ∀ᶠ k in l, ∀ x > 0, 0 ≤ (B k).cum x
  before : ∀ x > 0, x < A → Tendsto (fun k => (B k).cum x) l (𝓝 0)
  cum_at : ∃ H > 0, Tendsto (fun k => (B k).cum A) l (𝓝 H)
  haz_at : Tendsto (fun k => (B k).haz A) l atTop
  after : ∀ r > A, ok r → Tendsto (fun k => (B k).cum r) l atTop ∧ ∃ κ > 1, ∀ᶠ k in l, κ * (B k).cum r ≤ r * (B k).haz r

/-- The six laws gather at every age, with the place there and the spread going to 0. -/
lemma law_gathers (L : Law) {A : ℝ} (hA : 0 < A) : GathersAt atTop (fun s => L.base (L.y A) s) A (L.Reaches A) where
  haz_nonneg := by filter_upwards [eventually_gt_atTop 0] with s hs x hx using (L.base_haz_pos _ hs hx).le
  cum_nonneg := Eventually.of_forall fun s x _ => (L.base_cum_pos _ _ _).le
  before x hx h := (L.before hx h).1
  cum_at := ⟨L.G 0, L.G_pos 0, by simp only [(L.at_place hA).1]; exact tendsto_const_nhds⟩
  haz_at := (L.at_place hA).2
  after r h hr := L.after hA h hr

/-! ## The theorem -/

/-- A finite sum goes to infinity if one term does and every other is, in the end, not below some number. -/
lemma sum_atTop {α κ : Type*} {l : Filter α} (s : Finset κ) (f : κ → α → ℝ) (hb : ∀ i ∈ s, ∃ c, ∀ᶠ k in l, c ≤ f i k) {j : κ} (hj : j ∈ s)
    (ht : Tendsto (f j) l atTop) : Tendsto (fun k => ∑ i ∈ s, f i k) l atTop := by
  classical
  have h1 : ∃ c, ∀ᶠ k in l, c ≤ ∑ i ∈ s.erase j, f i k := by
    choose! c hc using hb
    refine ⟨∑ i ∈ s.erase j, c i, ?_⟩
    have := (Finset.eventually_all (s.erase j)).2 fun i hi => hc i (Finset.mem_of_mem_erase hi)
    filter_upwards [this] with k hk using Finset.sum_le_sum hk
  obtain ⟨c, hc⟩ := h1
  have := tendsto_atTop_add_right_of_le' l c ht hc
  exact this.congr fun k => Finset.add_sum_erase s (fun i => f i k) hj

open Classical in
/-- What a row adds to the log-likelihood. -/
noncomputable def part (D : AddData ι p) (B : Base) (β : Fin p → ℝ) (i : ι) : ℝ :=
  D.n i * ((if i ∈ D.failed then log (D.haz B β i) else 0) - D.cum B β i)

omit [Fintype ι] in
lemma part_failed {D : AddData ι p} {B : Base} {β : Fin p → ℝ} {i : ι} (h : i ∈ D.failed) :
    part D B β i = D.n i * (log (D.haz B β i) - D.cum B β i) := by simp [part, h]

lemma logLik_parts (D : AddData ι p) (B : Base) (β : Fin p → ℝ) : D.logLik B β = ∑ i, part D B β i := by
  classical
  simp only [part, mul_sub, Finset.sum_sub_distrib, AddData.logLik, mul_ite, mul_zero, Finset.sum_ite_mem, Finset.univ_inter]

/-- What holds along the path, with a small enough multiple `ε` of `d`: the coefficients are `pathCoef`, each cumulative hazard is not below 0 in the end and
stays bounded, no hazard is below 0 in the end, those of the units seen at `A` or later go to infinity, and `d` adds to that of an early unit. -/
lemma path_facts {α : Type*} {l : Filter α} {B : α → Base} {A : ℝ} {ok : ℝ → Prop} (hB : GathersAt l B A ok) {D : AddData ι p}
    (hD : D.Legal) {u : ℝ → Fin p → ℝ} {d : Fin p → ℝ} (hm : Moves D A u d) (hok : ∀ i, A < D.x i → ok (D.x i)) :
    ∃ ε > 0, ∃ β : α → Fin p → ℝ,
      (∀ k i, D.haz (B k) (β k) i = (B k).haz (D.x i) + ε * (d ⬝ᵥ D.z i) - if A < D.x i then (B k).cum (D.x i) / D.x i else 0) ∧
      (∀ i, ∀ᶠ k in l, 0 ≤ D.cum (B k) (β k) i) ∧ (∀ i, ∃ c, ∀ᶠ k in l, D.cum (B k) (β k) i ≤ c) ∧
      (∀ i, ∀ᶠ k in l, 0 ≤ D.haz (B k) (β k) i) ∧ (∀ i, A ≤ D.x i → Tendsto (fun k => D.haz (B k) (β k) i) l atTop) ∧
      ∀ i, D.x i < A → ∀ᶠ k in l, ε * (d ⬝ᵥ D.z i) ≤ D.haz (B k) (β k) i := by
  -- a small multiple of `d`
  obtain ⟨H, hH, hHt⟩ := hB.cum_at
  obtain ⟨ε, he, hsmall⟩ : ∃ ε > 0, ∀ i, D.x i = A → -(H / 2) ≤ D.x i * (ε * (d ⬝ᵥ D.z i)) := by
    set S := ∑ i, |D.x i * (d ⬝ᵥ D.z i)| with hS
    have hS0 : 0 ≤ S := Finset.sum_nonneg fun i _ => abs_nonneg _
    refine ⟨H / 2 / (S + 1), by positivity, fun i _ => ?_⟩
    have h1 : |D.x i * (d ⬝ᵥ D.z i)| ≤ S := Finset.single_le_sum (f := fun i => |D.x i * (d ⬝ᵥ D.z i)|) (fun i _ => abs_nonneg _) (Finset.mem_univ i)
    have h2 := neg_abs_le (D.x i * (d ⬝ᵥ D.z i))
    have h3 : 0 < H / 2 / (S + 1) := by positivity
    have h4 : H / 2 / (S + 1) * (S + 1) = H / 2 := by field_simp
    nlinarith
  have hm' : Moves D A u (ε • d) := ⟨hm.at_r, hm.off_r, fun i hi => by
    rw [smul_dotProduct, smul_eq_mul]; exact mul_nonneg he.le (hm.d_up i hi)⟩
  set β := fun k => pathCoef D A u (ε • d) (B k) with hβ
  have dot := fun k i => pathCoef_dot hm' (B k) i
  simp only [smul_dotProduct, smul_eq_mul] at dot
  -- each unit: its hazard, its cumulative hazard and what it adds
  have cum_eq : ∀ k i, D.cum (B k) (β k) i = if A < D.x i then D.x i * (ε * (d ⬝ᵥ D.z i)) else (B k).cum (D.x i) + D.x i * (ε * (d ⬝ᵥ D.z i)) := by
    intro k i
    have := (hD.x_pos i).ne'
    simp only [AddData.cum, hβ, dot]
    split_ifs
    · field_simp; ring
    · ring
  have haz_eq : ∀ k i, D.haz (B k) (β k) i = (B k).haz (D.x i) + ε * (d ⬝ᵥ D.z i) - if A < D.x i then (B k).cum (D.x i) / D.x i else 0 := by
    intro k i; simp only [AddData.haz, hβ, dot]; ring
  -- a late unit
  have late : ∀ i, A < D.x i → Tendsto (fun k => D.haz (B k) (β k) i) l atTop := by
    intro i hi
    obtain ⟨hc, κ, hκ, hr⟩ := hB.after _ hi (hok i hi)
    have hx := hD.x_pos i
    have h1 : Tendsto (fun k => (κ - 1) / D.x i * (B k).cum (D.x i) + ε * (d ⬝ᵥ D.z i)) l atTop :=
      tendsto_atTop_add_const_right _ _ (hc.const_mul_atTop (div_pos (by linarith) hx))
    refine tendsto_atTop_mono' _ ?_ h1
    filter_upwards [hr] with k hk
    rw [haz_eq, ite_eq_left hi]
    have : κ * (B k).cum (D.x i) / D.x i ≤ (B k).haz (D.x i) := by rw [div_le_iff₀ hx]; linarith
    have e : (κ - 1) / D.x i * (B k).cum (D.x i) = κ * (B k).cum (D.x i) / D.x i - (B k).cum (D.x i) / D.x i := by ring
    linarith
  have atA : ∀ i, D.x i = A → Tendsto (fun k => D.haz (B k) (β k) i) l atTop := by
    intro i hi
    have := tendsto_atTop_add_const_right l (ε * (d ⬝ᵥ D.z i)) hB.haz_at
    refine this.congr fun k => ?_
    rw [haz_eq, hi, ite_eq_right (lt_irrefl A), sub_zero]
  have cumlim : ∀ i, ∃ c, 0 ≤ c ∧ Tendsto (fun k => D.cum (B k) (β k) i) l (𝓝 c) ∧ (c = 0 → ∀ᶠ k in l, 0 ≤ D.cum (B k) (β k) i) := by
    intro i
    simp only [cum_eq]
    have hx := hD.x_pos i
    rcases lt_trichotomy (D.x i) A with hi | hi | hi
    · have h0 := mul_nonneg hx.le (mul_nonneg he.le (hm.d_up i hi.ne))
      refine ⟨_, h0, ?_, fun _ => ?_⟩
      · simp only [ite_eq_right hi.not_gt]
        simpa using (hB.before _ hx hi).add_const (D.x i * (ε * (d ⬝ᵥ D.z i)))
      · filter_upwards [hB.cum_nonneg] with k hk
        rw [ite_eq_right hi.not_gt]; linarith [hk _ hx]
    · have h0 : 0 < H + D.x i * (ε * (d ⬝ᵥ D.z i)) := by linarith [hsmall i hi]
      refine ⟨_, h0.le, ?_, fun e => absurd e h0.ne'⟩
      have hi' : ¬ A < D.x i := by rw [hi]; exact lt_irrefl _
      simp only [ite_eq_right hi']
      rw [← hi] at hHt
      exact hHt.add_const _
    · have h0 := mul_nonneg hx.le (mul_nonneg he.le (hm.d_up i hi.ne'))
      refine ⟨_, h0, ?_, fun _ => ?_⟩
      · simp only [ite_eq_left hi]; exact tendsto_const_nhds
      · simp only [ite_eq_left hi]; exact Eventually.of_forall fun _ => h0
  have cumok : ∀ i, ∀ᶠ k in l, 0 ≤ D.cum (B k) (β k) i := by
    intro i
    obtain ⟨c, h0, ht, hc⟩ := cumlim i
    rcases h0.eq_or_lt with h0 | h0
    · exact hc h0.symm
    · filter_upwards [ht.eventually_const_lt h0] with k hk using hk.le
  -- the hazard of an early unit
  have early : ∀ i, D.x i < A → ∀ᶠ k in l, ε * (d ⬝ᵥ D.z i) ≤ D.haz (B k) (β k) i := by
    intro i hi
    filter_upwards [hB.haz_nonneg] with k hk
    rw [haz_eq, ite_eq_right hi.not_gt]; linarith [hk _ (hD.x_pos i)]
  have hazok : ∀ i, ∀ᶠ k in l, 0 ≤ D.haz (B k) (β k) i := by
    intro i
    rcases lt_trichotomy (D.x i) A with hi | hi | hi
    · filter_upwards [early i hi] with k hk using (mul_nonneg he.le (hm.d_up i hi.ne)).trans hk
    · exact (atA i hi).eventually_ge_atTop 0
    · exact (late i hi).eventually_ge_atTop 0
  refine ⟨ε, he, β, haz_eq, cumok, fun i => ?_, hazok, fun i hi => ?_, early⟩
  · obtain ⟨c, -, ht, -⟩ := cumlim i
    exact ⟨c + 1, (ht.eventually_lt_const (lt_add_one c)).mono fun k hk => hk.le⟩
  · rcases hi.eq_or_lt with h | h
    exacts [atA i h.symm, late i h]

/-- **Theorem A1** of additive_distributional.rst with **More baselines**, for any baseline with a path that gathers at `A`. If for each age after `A` at which a
unit was seen the coefficients can cancel the hazard at just the units seen at it, some `d` takes from no unit but perhaps those seen at `A`, a unit
failed at `A` or later, and `d` adds to every failure before `A`, then along the path the log-likelihood is finite and goes to infinity. -/
theorem additive_no_limit_path {α : Type*} {l : Filter α} {B : α → Base} {A : ℝ} {ok : ℝ → Prop} (hB : GathersAt l B A ok) {D : AddData ι p}
    (hD : D.Legal) {u : ℝ → Fin p → ℝ} {d : Fin p → ℝ} (hm : Moves D A u d) (hok : ∀ i, A < D.x i → ok (D.x i))
    (hlate : ∃ i ∈ D.failed, A ≤ D.x i) (hearly : ∀ i ∈ D.failed, D.x i < A → 0 < d ⬝ᵥ D.z i) :
    ∃ β : α → Fin p → ℝ, (∀ᶠ k in l, D.Finite (B k) (β k)) ∧ Tendsto (fun k => D.logLik (B k) (β k)) l atTop := by
  obtain ⟨ε, he, β, -, cumok, cumb, hazok, late, early⟩ := path_facts hB hD hm hok
  have hazfail : ∀ i ∈ D.failed, ∃ c > 0, ∀ᶠ k in l, c ≤ D.haz (B k) (β k) i := by
    intro i hf
    rcases lt_or_ge (D.x i) A with hi | hi
    · exact ⟨_, mul_pos he (hearly i hf hi), early i hi⟩
    · exact ⟨1, one_pos, (late i hi).eventually_ge_atTop 1⟩
  refine ⟨β, ?_, ?_⟩
  · have h1 := eventually_all.2 hazok
    have h2 := eventually_all.2 cumok
    have h3 : ∀ᶠ k in l, ∀ i ∈ D.failed, 0 < D.haz (B k) (β k) i := (Finset.eventually_all _).2 fun i hi => by
      obtain ⟨c, hc, h⟩ := hazfail i hi
      filter_upwards [h] with k hk using hc.trans_le hk
    filter_upwards [h1, h2, h3] with k a b c using ⟨fun i => ⟨a i, b i⟩, c⟩
  · simp only [logLik_parts]
    obtain ⟨j, hj, hjA⟩ := hlate
    refine sum_atTop Finset.univ (fun i k => part D (B k) (β k) i) (fun i _ => ?_) (Finset.mem_univ j) ?_
    · obtain ⟨c, h1⟩ := cumb i
      by_cases hf : i ∈ D.failed
      · obtain ⟨b, hb, h⟩ := hazfail i hf
        refine ⟨D.n i * (log b - c), ?_⟩
        filter_upwards [h1, h] with k hk hk'
        rw [part_failed hf]
        exact mul_le_mul_of_nonneg_left (by linarith [log_le_log hb hk']) (hD.n_pos i).le
      · refine ⟨D.n i * (0 - c), ?_⟩
        filter_upwards [h1] with k hk
        rw [part, ite_eq_right hf]
        exact mul_le_mul_of_nonneg_left (by linarith) (hD.n_pos i).le
    · obtain ⟨c, h1⟩ := cumb j
      have h2 := (tendsto_atTop_add_const_right l (-c) (tendsto_log_atTop.comp (late j hjA))).const_mul_atTop (hD.n_pos j)
      refine tendsto_atTop_mono' _ ?_ h2
      filter_upwards [h1] with k hk
      rw [part_failed hj]
      exact mul_le_mul_of_nonneg_left (by simp only [Function.comp]; linarith) (hD.n_pos j).le

/-- **Theorem A1** of additive_distributional.rst. Take an age `A`. If for each later age at which a unit was seen some coefficients take the same from the units
seen at it and move no other unit, some coefficients `d` take from no unit but perhaps from those seen at `A`, a unit failed at `A` or later, and `d` adds
to every failure before `A`, then the log-likelihood has no upper limit: for a Weibull, Gumbel, Normal or Logistic baseline at any late ages, for a
LogLogistic if they are below `e A`, and for a LogNormal if they are below `e ^ 2 A`. -/
theorem additive_no_limit (L : Law) {D : AddData ι p} (hD : D.Legal) {A : ℝ} (hA : ∃ i, D.x i = A) {u : ℝ → Fin p → ℝ} {d : Fin p → ℝ}
    (hm : Moves D A u d) (hok : ∀ i, A < D.x i → L.Reaches A (D.x i)) (hlate : ∃ i ∈ D.failed, A ≤ D.x i)
    (hearly : ∀ i ∈ D.failed, D.x i < A → 0 < d ⬝ᵥ D.z i) : NoUpperLimit D L := by
  obtain ⟨i, rfl⟩ := hA
  obtain ⟨β, h1, h2⟩ := additive_no_limit_path (law_gathers L (hD.x_pos i)) hD hm hok hlate hearly
  intro M
  obtain ⟨s, hf, hM, hs⟩ := (h1.and ((h2.eventually_gt_atTop M).and (eventually_gt_atTop 0))).exists
  exact ⟨_, s, β s, hs, hf, hM⟩

/-! ## The baseline gathers at an earlier failure, and some failures lose -/

/-- The proof of Theorem A2, for any path of baselines that gathers at `A` and whose hazard and cumulative hazard at each age are of the size `s e ^ (s δ)` and `e ^ (s δ)`. -/
lemma no_limit_paired_path {B : ℝ → Base} {A : ℝ} {ok : ℝ → Prop} (hB : GathersAt atTop B A ok) {D : AddData ι p} (hD : D.Legal) {δ J : ι → ℝ} (hJ : ∀ i, 0 < J i)
    (hhaz : ∀ i, ∀ᶠ s in atTop, s * exp (s * δ i) * J i ≤ (B s).haz (D.x i)) (hcum : ∀ i, ∃ C ≥ 0, ∀ᶠ s in atTop, (B s).cum (D.x i) ≤ C * exp (s * δ i))
    {u : ℝ → Fin p → ℝ} {d : Fin p → ℝ} (hm : Moves D A u d) (hok : ∀ i, A < D.x i → ok (D.x i)) {late lose : Finset ι} (hlate : ∀ i, i ∈ late ↔ i ∈ D.failed ∧ A < D.x i)
    (hlose : ∀ i, i ∈ lose ↔ i ∈ D.failed ∧ D.x i < A ∧ ¬ 0 < d ⬝ᵥ D.z i) (hne : late.Nonempty ∨ lose.Nonempty)
    (hsum : ∑ i ∈ lose, D.n i * -δ i ≤ ∑ i ∈ late, D.n i * δ i) :
    ∃ β : ℝ → Fin p → ℝ, (∀ᶠ s in atTop, D.Finite (B s) (β s)) ∧ Tendsto (fun s => D.logLik (B s) (β s)) atTop atTop := by
  classical
  obtain ⟨ε, he, β, haz_eq, cumok, cumb, hazok, hlate', early⟩ := path_facts hB hD hm hok
  -- which failures gain with the log of `s`, and what a row gains or loses with `s`
  let q : ι → Prop := fun i => i ∈ late ∨ i ∈ lose
  let a : ι → ℝ := fun i => if q i then δ i else 0
  let b : ι → ℝ := fun i => if q i then 1 else 0
  have hdisj : Disjoint late lose := Finset.disjoint_left.2 fun i h1 h2 => by
    have := ((hlate i).1 h1).2; have := ((hlose i).1 h2).2.1; linarith
  have hq : ∀ i, q i ↔ i ∈ late ∪ lose := fun i => Finset.mem_union.symm
  -- a failure that gains
  have gain : ∀ i, q i → ∃ c, ∀ᶠ s in atTop, s * a i + log s * b i - c ≤ log (D.haz (B s) (β s) i) ∧ 0 < D.haz (B s) (β s) i := by
    intro i hi
    have hx := hD.x_pos i
    simp only [a, b, ite_eq_left hi, mul_one]
    rcases hi with h | h
    · have h1 := (hlate i).1 h
      have h0 := mul_nonneg he.le (hm.d_up i h1.2.ne')
      obtain ⟨C, hC, h5⟩ := hcum i
      refine ⟨-log (J i / 2), ?_⟩
      filter_upwards [eventually_gt_atTop 0, eventually_ge_atTop (2 * C / (D.x i * J i)), hhaz i, h5] with s hs hs2 hs3 hs4
      rw [haz_eq, ite_eq_left h1.2]
      set e := exp (s * δ i) with hE
      have he0 : 0 < e := exp_pos _
      have h2 : C / D.x i ≤ s * J i / 2 := by
        rw [div_le_iff₀ (mul_pos hx (hJ i))] at hs2
        rw [div_le_iff₀ hx]; linarith
      have h3 : s * e * (J i / 2) ≤ (B s).haz (D.x i) + ε * (d ⬝ᵥ D.z i) - (B s).cum (D.x i) / D.x i := by
        have h6 : (B s).cum (D.x i) / D.x i ≤ e * (s * J i / 2) := by
          have h7 := div_le_div_of_nonneg_right hs4 hx.le
          have h8 := mul_le_mul_of_nonneg_left h2 he0.le
          have h9 : C * e / D.x i = e * (C / D.x i) := by ring
          linarith
        linarith
      have h4 : 0 < s * e * (J i / 2) := by have := hJ i; positivity
      refine ⟨?_, h4.trans_le h3⟩
      refine le_trans (le_of_eq ?_) (log_le_log h4 h3)
      rw [log_mul (by positivity) (by have := hJ i; positivity), log_mul hs.ne' he0.ne', hE, log_exp]; ring
    · have h1 := (hlose i).1 h
      have h0 : d ⬝ᵥ D.z i = 0 := le_antisymm (not_lt.1 h1.2.2) (hm.d_up i h1.2.1.ne)
      refine ⟨-log (J i), ?_⟩
      filter_upwards [eventually_gt_atTop 0, hhaz i] with s hs hs3
      rw [haz_eq, ite_eq_right h1.2.1.not_gt, h0, mul_zero, add_zero, sub_zero]
      have he0 := exp_pos (s * δ i)
      have h4 : 0 < s * exp (s * δ i) * J i := by have := hJ i; positivity
      refine ⟨le_trans (le_of_eq ?_) (log_le_log h4 hs3), h4.trans_le hs3⟩
      rw [log_mul (by positivity) (hJ i).ne', log_mul hs.ne' he0.ne', log_exp]; ring
  -- the other failures
  have other : ∀ i ∈ D.failed, ¬ q i → ∃ c, ∀ᶠ s in atTop, s * a i + log s * b i - c ≤ log (D.haz (B s) (β s) i) ∧ 0 < D.haz (B s) (β s) i := by
    intro i hf hi
    simp only [a, b, ite_eq_right hi, mul_zero, add_zero, zero_sub]
    obtain ⟨c, hc, h⟩ : ∃ c > 0, ∀ᶠ s in atTop, c ≤ D.haz (B s) (β s) i := by
      rcases lt_or_ge (D.x i) A with h | h
      · have h1 : 0 < d ⬝ᵥ D.z i := by
          by_contra h2; exact hi (Or.inr ((hlose i).2 ⟨hf, h, h2⟩))
        exact ⟨_, mul_pos he h1, early i h⟩
      · exact ⟨1, one_pos, (hlate' i h).eventually_ge_atTop 1⟩
    refine ⟨-log c, ?_⟩
    filter_upwards [h] with s hs using ⟨by rw [neg_neg]; exact log_le_log hc hs, hc.trans_le hs⟩
  have fail : ∀ i ∈ D.failed, ∃ c, ∀ᶠ s in atTop, s * a i + log s * b i - c ≤ log (D.haz (B s) (β s) i) ∧ 0 < D.haz (B s) (β s) i :=
    fun i hf => (em (q i)).elim (gain i) (other i hf)
  -- every row
  have rows : ∀ i, ∃ c, ∀ᶠ s in atTop, s * (D.n i * a i) + log s * (D.n i * b i) - c ≤ part D (B s) (β s) i := by
    intro i
    obtain ⟨c, h1⟩ := cumb i
    have hn := (hD.n_pos i).le
    by_cases hf : i ∈ D.failed
    · obtain ⟨c', h2⟩ := fail i hf
      refine ⟨D.n i * (c' + c), ?_⟩
      filter_upwards [h1, h2] with s hs hs'
      rw [part_failed hf]
      have := mul_le_mul_of_nonneg_left (sub_le_sub hs'.1 hs) hn
      linarith
    · have hi : ¬ q i := by
        rintro (h | h)
        exacts [hf ((hlate i).1 h).1, hf ((hlose i).1 h).1]
      refine ⟨D.n i * c, ?_⟩
      filter_upwards [h1] with s hs
      simp only [part, ite_eq_right hf, a, b, ite_eq_right hi]
      have := mul_le_mul_of_nonneg_left hs hn
      linarith
  choose c hc using rows
  have hsa : 0 ≤ ∑ i, D.n i * a i := by
    have h1 : ∑ i, D.n i * a i = ∑ i ∈ late ∪ lose, D.n i * (δ i) := by
      simp only [a, hq, mul_ite, mul_zero, Finset.sum_ite_mem, Finset.univ_inter]
    have h2 : ∑ i ∈ lose, D.n i * δ i = -∑ i ∈ lose, D.n i * -δ i := by
      rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [h1, Finset.sum_union hdisj, h2]; linarith
  have hsb : 0 < ∑ i, D.n i * b i := by
    obtain ⟨j, hj⟩ : ∃ j, q j := by
      rcases hne with ⟨j, h⟩ | ⟨j, h⟩
      exacts [⟨j, Or.inl h⟩, ⟨j, Or.inr h⟩]
    refine Finset.sum_pos' (fun i _ => mul_nonneg (hD.n_pos i).le ?_) ⟨j, Finset.mem_univ j, ?_⟩
    · simp only [b]; split_ifs <;> norm_num
    · simp only [b, ite_eq_left hj, mul_one]; exact hD.n_pos j
  have h1 : Tendsto (fun s => log s * (∑ i, D.n i * b i) - ∑ i, c i) atTop atTop :=
    tendsto_atTop_add_const_right _ _ (tendsto_log_atTop.atTop_mul_const hsb)
  refine ⟨β, ?_, tendsto_atTop_mono' _ ?_ h1⟩
  · filter_upwards [eventually_all.2 cumok, eventually_all.2 hazok, (Finset.eventually_all D.failed).2 fun i hi => (fail i hi).choose_spec.mono fun s h => h.2] with s h3 h4 h5
    exact ⟨fun i => ⟨h4 i, h3 i⟩, h5⟩
  · filter_upwards [eventually_ge_atTop 0, eventually_all.2 hc] with s hs h2
    rw [logLik_parts]
    refine le_trans ?_ (Finset.sum_le_sum fun i _ => h2 i)
    rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    linarith [mul_nonneg hs hsa]

/-- **Theorem A2** of additive_distributional.rst, for a Weibull and a Gumbel. Let the late units be cancelled and `d` be as in Theorem A1. If the late failures,
by weight, are at least as far after `A` (on the log of the age for a Weibull) as the failures before `A` to which `d` adds nothing are before it, and there is one
of either, then the log-likelihood has no upper limit. -/
theorem additive_no_limit_paired {L : Law} (hL : L = .weibull ∨ L = .gumbel) {D : AddData ι p} (hD : D.Legal) {A : ℝ} (hA : ∃ i, D.x i = A)
    {u : ℝ → Fin p → ℝ} {d : Fin p → ℝ} (hm : Moves D A u d) {late lose : Finset ι} (hlate : ∀ i, i ∈ late ↔ i ∈ D.failed ∧ A < D.x i)
    (hlose : ∀ i, i ∈ lose ↔ i ∈ D.failed ∧ D.x i < A ∧ ¬ 0 < d ⬝ᵥ D.z i) (hne : late.Nonempty ∨ lose.Nonempty)
    (hsum : ∑ i ∈ lose, D.n i * (L.y A - L.y (D.x i)) ≤ ∑ i ∈ late, D.n i * (L.y (D.x i) - L.y A)) : NoUpperLimit D L := by
  have hA0 : 0 < A := by obtain ⟨i, rfl⟩ := hA; exact hD.x_pos i
  have hg : ∀ z, L.g z = exp z := by rcases hL with rfl | rfl <;> exact fun _ => rfl
  have hG : ∀ z, L.G z = exp z := by rcases hL with rfl | rfl <;> exact fun _ => rfl
  have hok : ∀ i, A < D.x i → L.Reaches A (D.x i) := by rcases hL with rfl | rfl <;> exact fun _ _ => trivial
  obtain ⟨β, h1, h2⟩ := no_limit_paired_path (law_gathers L hA0) hD (δ := fun i => L.y (D.x i) - L.y A) (J := fun i => L.J (D.x i)) (fun i => L.J_pos (hD.x_pos i))
    (fun i => Eventually.of_forall fun s => by simp only [Law.base, hg]; exact le_rfl) (fun i => ⟨1, zero_le_one, Eventually.of_forall fun s => by simp only [Law.base, hG, one_mul]; exact le_rfl⟩)
    hm hok hlate hlose hne (by simpa only [neg_sub] using hsum)
  intro M
  obtain ⟨s, hf, hM, hs⟩ := (h1.and ((h2.eventually_gt_atTop M).and (eventually_gt_atTop 0))).exists
  exact ⟨_, s, β s, hs, hf, hM⟩

end Surpyval.AdditiveNoLimit

#print axioms Surpyval.AdditiveNoLimit.additive_no_limit_path
#print axioms Surpyval.AdditiveNoLimit.additive_no_limit
#print axioms Surpyval.AdditiveNoLimit.additive_no_limit_paired
