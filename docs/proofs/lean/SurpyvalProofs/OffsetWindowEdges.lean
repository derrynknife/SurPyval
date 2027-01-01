import SurpyvalProofs.OffsetWindowBest
import SurpyvalProofs.OffsetWindowCorner

/-!
# The best Weibull with an offset in windows: the laws at the edges

**Theorem 11h (b)** of `docs/proofs/offsets_mixtures.rst`. The laws of its list are limits of Weibulls with an offset and a shape of 1 or more, so their log-likelihoods are in the closure of `heights rows`:

* **`gumbel_edge`**: the Gumbel `H = e^(a + b d)`, as `s → 0`;
* **`exponential_edge`**: the Exponential from the first known age `e₀` on, as the offset goes to `e₀` with the shape 1. A range with `q = e₀ < r` or an exact row with `x = r = e₀` must not be there
  (the log-likelihood then goes to minus or plus infinity), and a range with `q = r = e₀`, of which the law itself says nothing, adds `0` in the limit;
* **`power_edge`**, **`growth_edge`** and **`level_edge`**: the scale runs off, `r < ∞` for every exact row and every range with `q < r`. The law gives an age in `(l, r]` the density
  `E' / (E(r) - E(l))`, for `E = (t - γ)_+^β`, `E = e^(b d)` and `E = t` (`edgeTerm`). For `E = t`, level all over, each row whose window ends has to have a start: else its window is not finite and it has
  no such law.

**`edge_within`** is what the page draws from it.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetWindow

variable {ι : Type*} [Fintype ι] {rows : ι → WindowRow}

/-- **Theorem 11h (b), what it is for.** If every Weibull with an offset and a shape of 1 or more is at most `M`, and a law whose log-likelihood `v` is a limit of theirs has `v ≥ M - ε`, then there are
Weibulls as close to `v` as one likes, and none above it by more than `ε`. (`M` and `v` for a density in the same unit: `best_by_cells` gives the first.) -/
theorem edge_within {M v ε : ℝ} (hM : ∀ y ∈ heights rows, y ≤ M) (hv : v ∈ closure (heights rows)) (h : M - ε ≤ v) :
    (∀ δ > 0, ∃ y ∈ heights rows, |y - v| < δ) ∧ (∀ y ∈ heights rows, y ≤ v + ε) ∧ v ≤ M := by
  refine ⟨fun δ hδ => ?_, fun y hy => by linarith [hM y hy], ?_⟩
  · obtain ⟨y, hy, h1⟩ := Metric.mem_closure_iff.mp hv δ hδ
    exact ⟨y, hy, by rw [← Real.dist_eq, dist_comm]; exact h1⟩
  · exact (isClosed_Iic (a := M)).closure_subset_iff.mpr hM hv

/-! ## The Gumbel -/

lemma logWithin_tendsto {α : Type*} {F : Filter α} {A B : α → ℝ} {A₀ B₀ : ℝ} (hA : Tendsto A F (𝓝 A₀)) (hB : Tendsto B F (𝓝 B₀)) (h : A₀ < B₀) :
    Tendsto (fun z => logWithin (A z) (B z : WithTop ℝ)) F (𝓝 (logWithin A₀ (B₀ : WithTop ℝ))) := by
  simp only [logWithin_coe]
  refine (((hB.sub hA).neg.rexp).const_sub 1).log ?_
  have : exp (-(B₀ - A₀)) < 1 := by rw [exp_lt_one_iff]; linarith
  linarith

/-- A row's term moves continuously with the log hazard and the cumulative hazard, where the window and the range have a chance in the limit. -/
lemma term_tendsto {α : Type*} {F : Filter α} {row : WindowRow} {g H : α → ℝ → ℝ} {g₀ H₀ : ℝ → ℝ} (hH : ∀ t, Tendsto (fun z => H z t) F (𝓝 (H₀ t)))
    (hg : ∀ x, row.seen = .exact x → Tendsto (fun z => g z x) F (𝓝 (g₀ x))) (hw : ∀ r : ℝ, row.r = r → atStart H₀ row.l < H₀ r)
    (hq : ∀ p, ∀ q : ℝ, row.seen = .range p q → atStart H₀ p < H₀ q) : Tendsto (fun z => row.term (g z) (H z)) F (𝓝 (row.term g₀ H₀)) := by
  have start : ∀ l : WithBot ℝ, Tendsto (fun z => atStart (H z) l) F (𝓝 (atStart H₀ l)) := fun l => by
    cases l with
    | bot => exact tendsto_const_nhds
    | coe t => exact hH t
  have within : ∀ (l : WithBot ℝ) (r : WithTop ℝ), (∀ t : ℝ, r = t → atStart H₀ l < H₀ t) → Tendsto (fun z => logWithin (atStart (H z) l) (r.map (H z))) F (𝓝 (logWithin (atStart H₀ l) (r.map H₀))) :=
    fun l r h => by
      cases r with
      | top => exact tendsto_const_nhds
      | coe t => exact logWithin_tendsto (start l) (hH t) (h t rfl)
  unfold WindowRow.term
  cases e : row.seen with
  | exact x => exact ((hg x e).sub ((hH x).sub (start row.l))).sub (within _ _ hw)
  | range p q => exact ((((start p).sub (start row.l)).neg).add (within p q fun t h => hq p t (by rw [e, h]))).sub (within _ _ hw)

/-- **Theorem 11h (b): the Gumbel** `H = e^(a + b d)`, `b > 0`, is the limit of the Weibulls `(s, a, b)` as `s → 0`. Its log-likelihood is `chartWindow` at `s = 0`, for a density in the unit `u`. -/
theorem gumbel_edge (hr : ∀ i, (rows i).Legal) {m u b : ℝ} (hu : 0 < u) (hb : 0 < b) (a : ℝ) :
    Tendsto (fun s => chartWindow rows m u s a b) (𝓝[>] 0) (𝓝 (chartWindow rows m u 0 a b)) ∧ chartWindow rows m u 0 a b - exactCount rows * log u ∈ closure (heights rows) := by
  have near : ∀ d : ℝ, ∀ᶠ s : ℝ in 𝓝[>] 0, 0 < 1 + s * d := fun d => by
    have h : ContinuousAt (fun s : ℝ => 1 + s * d) 0 := by fun_prop
    exact (h.eventually (lt_mem_nhds (by simp))).filter_mono nhdsWithin_le_nhds
  have far : ∀ d : ℝ, Tendsto (fun s => farAge s d) (𝓝[>] 0) (𝓝 (farAge 0 d)) := fun d => ((farAge_deriv (by simp)).continuousAt.tendsto).mono_left nhdsWithin_le_nhds
  have cum : ∀ d : ℝ, Tendsto (fun s => chartCum s a b d) (𝓝[>] 0) (𝓝 (chartCum 0 a b d)) := fun d => by
    rw [chartCum_ahead (by simp)]
    refine (((far d).const_mul b).const_add a).rexp.congr' ?_
    filter_upwards [near d] with s hs using (chartCum_ahead hs).symm
  have haz : ∀ d : ℝ, Tendsto (fun s => chartHaz s a b d) (𝓝[>] 0) (𝓝 (chartHaz 0 a b d)) := fun d => by
    have h1 : Tendsto (fun s : ℝ => b - s) (𝓝[>] 0) (𝓝 (b - 0)) := (tendsto_id.mono_left nhdsWithin_le_nhds).const_sub b
    exact (h1.mul (far d)).const_add (a + log b)
  have lim : Tendsto (fun s => chartWindow rows m u s a b) (𝓝[>] 0) (𝓝 (chartWindow rows m u 0 a b)) := by
    refine tendsto_finsetSum _ fun i _ => (term_tendsto (fun t => cum _) (fun x _ => haz _) ?_ ?_).const_mul _
    · intro r h
      cases e : (rows i).seen with
      | exact x =>
        obtain ⟨-, h1, h2⟩ := chart_exact_order (m := m) (a := a) hu le_rfl hb (hr i) e (by simp)
        rw [h] at h2
        exact h1.trans_le (WithTop.coe_le_coe.mp h2)
      | range p q =>
        obtain ⟨-, h1, h2, h3⟩ := chart_range_order (m := m) (a := a) hu le_rfl hb (hr i) e (fun t _ => by simp)
        rw [h] at h3
        exact WithTop.coe_lt_coe.mp (((WithTop.coe_le_coe.mpr h1).trans_lt h2).trans_le h3)
    · intro p q e
      exact WithTop.coe_lt_coe.mp (chart_range_order (m := m) (a := a) hu le_rfl hb (hr i) e (fun t _ => by simp)).2.2.1
  refine ⟨lim, mem_closure_of_tendsto (lim.sub_const _) ?_⟩
  have known : ∀ᶠ s in 𝓝[>] (0:ℝ), ∀ i, ∀ t : ℝ, (rows i).known = t → 0 < 1 + s * ((t - m) / u) := by
    refine eventually_all.mpr fun i => ?_
    cases h : (rows i).known with
    | top => exact Eventually.of_forall fun s t h => absurd h WithTop.top_ne_coe
    | coe t => filter_upwards [near ((t - m) / u)] with s hs t' h'; rw [← WithTop.coe_injective h']; exact hs
  filter_upwards [known, Ioo_mem_nhdsGT hb] with s h1 h2
  have hB : Before rows (m - u / s) := fun i => by
    cases h : (rows i).known with
    | top => exact WithTop.coe_lt_top _
    | coe t => exact WithTop.coe_lt_coe.mpr ((ahead_iff hu h2.1).mp (h1 i t h))
  refine ⟨m - u / s, u * farScale s a b, b / s, hB, mul_pos hu (farScale_pos h2.1 a b), (one_le_div h2.1).mpr h2.2.le, ?_⟩
  rw [chart_is_weibull hu h2.1 hb hB]; ring

/-! ## The Exponential from the first known age on -/

lemma hazAt_one (t gamma alpha : ℝ) : hazAt t gamma alpha 1 = -log alpha := by rw [hazAt, sub_self, rpow_zero, mul_one, one_div, log_inv]

/-- The closure has what the Exponentials before `e₀` tend to. -/
lemma exponential_closure {e0 alpha : ℝ} (ha : 0 < alpha) (h0 : FirstKnown rows e0) {v : ℝ} (h : Tendsto (fun gamma => weibullWindow rows gamma alpha 1) (𝓝[<] e0) (𝓝 v)) :
    v ∈ closure (heights rows) := by
  refine mem_closure_of_tendsto h ?_
  filter_upwards [self_mem_nhdsWithin] with gamma hg
  exact ⟨gamma, alpha, 1, (before_iff h0 gamma).mpr hg, ha, le_rfl, rfl⟩

open Classical in
/-- **Theorem 11h (b): the Exponential from `e₀` on**, `H = (t - e₀)_+ / α`, is the limit of those that start before `e₀`, if no exact row has `x = r = e₀` and no range has `q = e₀ < r`.
Then only a range with `q = r = e₀` can have a window that ends at `e₀`, in which this law has no chance to fail; it adds `0` in the limit. -/
theorem exponential_edge (hr : ∀ i, (rows i).Legal) {e0 alpha : ℝ} (ha : 0 < alpha) (h0 : FirstKnown rows e0) (hx : ∀ i, ¬((rows i).seen = .exact e0 ∧ (rows i).r = e0))
    (hq : ∀ i p, (rows i).seen = .range p e0 → (rows i).r = e0) :
    Tendsto (fun gamma => weibullWindow rows gamma alpha 1) (𝓝[<] e0) (𝓝 (∑ i, (rows i).n * if (rows i).r = e0 then 0 else (rows i).term (fun _ => -log alpha) (offsetCum e0 alpha 1))) ∧
      ∑ i, (rows i).n * (if (rows i).r = e0 then 0 else (rows i).term (fun _ => -log alpha) (offsetCum e0 alpha 1)) ∈ closure (heights rows) := by
  have lim : Tendsto (fun gamma => weibullWindow rows gamma alpha 1) (𝓝[<] e0)
      (𝓝 (∑ i, (rows i).n * if (rows i).r = e0 then 0 else (rows i).term (fun _ => -log alpha) (offsetCum e0 alpha 1))) := by
    refine tendsto_finsetSum _ fun i _ => Tendsto.const_mul _ ?_
    have hk := h0.1 i
    have hl := (hr i).2
    have W := weibull_rises (gamma := e0) ha one_pos
    split_ifs with h
    · -- the range up to the end of its window
      unfold WindowRow.known at hk
      cases e : (rows i).seen with
      | exact x =>
        rw [e] at hk hl
        rw [h] at hl
        have : x = e0 := le_antisymm (WithTop.coe_le_coe.mp hl.2) (WithTop.coe_le_coe.mp hk)
        exact absurd ⟨by rw [e, this], h⟩ (hx i)
      | range p q =>
        rw [e] at hk hl
        obtain ⟨hlp, hpq, hqr⟩ := hl
        rw [h] at hqr
        obtain rfl : q = (e0 : WithTop ℝ) := le_antisymm hqr hk
        have hp : ∀ᶠ gamma in 𝓝[<] e0, ∀ t : ℝ, p = t → t ≤ gamma := by
          cases p with
          | bot => exact Eventually.of_forall fun _ t h => absurd h WithBot.bot_ne_coe
          | coe t =>
            filter_upwards [Ioo_mem_nhdsLT (hpq t e0 rfl rfl)] with gamma hg t' h'
            rw [← WithBot.coe_injective h']; exact hg.1.le
        refine tendsto_const_nhds.congr' ?_
        filter_upwards [hp] with gamma hg
        have hP : atStart (offsetCum gamma alpha 1) p = 0 := by
          cases p with
          | bot => rfl
          | coe t => exact offsetCum_before one_pos (hg t rfl)
        have hL : atStart (offsetCum gamma alpha 1) (rows i).l = 0 := by
          cases hlr : (rows i).l with
          | bot => rfl
          | coe t' =>
            cases p with
            | bot => rw [hlr] at hlp; simp at hlp
            | coe t => rw [hlr] at hlp; exact offsetCum_before one_pos ((WithBot.coe_le_coe.mp hlp).trans (hg t rfl))
        simp only [WindowRow.term, e, hP, hL, h, rangeTerm]; ring
    · have hT := term_tendsto (F := 𝓝[<] e0) (row := rows i) (g := fun gamma t => hazAt t gamma alpha 1) (H := fun gamma => offsetCum gamma alpha 1) (g₀ := fun _ => -log alpha) (H₀ := offsetCum e0 alpha 1)
        (fun t => ((exponential_cum_cont alpha t).tendsto e0).mono_left nhdsWithin_le_nhds) (fun x _ => by simp only [hazAt_one]; exact tendsto_const_nhds) ?_ ?_
      · exact hT
      · intro r hrr
        have hkr : (rows i).known ≤ (rows i).r ∧ (rows i).l < (r : WithBot ℝ) := by
          unfold WindowRow.known
          cases e : (rows i).seen with
          | exact x => rw [e] at hl; exact ⟨hl.2, hl.1.trans_le (WithBot.coe_le_coe.mpr (WithTop.coe_le_coe.mp (by rw [← hrr]; exact hl.2)))⟩
          | range p q =>
            rw [e] at hl
            refine ⟨hl.2.2, ?_⟩
            have h3 := hl.2.2
            rw [hrr] at h3
            cases q with
            | top => simp at h3
            | coe q =>
              refine hl.1.trans_lt ?_
              cases p with
              | bot => exact WithBot.bot_lt_coe r
              | coe p => exact WithBot.coe_lt_coe.mpr ((hl.2.1 p q rfl rfl).trans_le (WithTop.coe_le_coe.mp h3))
        have h1 : e0 ≤ r := by have := hk.trans hkr.1; rw [hrr] at this; exact WithTop.coe_le_coe.mp this
        have h2 : e0 ≠ r := fun h' => h (by rw [hrr, h'])
        exact W.start_lt hkr.2 (lt_of_le_of_ne h1 h2)
      · intro p q e
        unfold WindowRow.known at hk
        rw [e] at hk hl
        have h1 : e0 ≤ q := WithTop.coe_le_coe.mp hk
        have h2 : e0 ≠ q := fun h' => h (hq i p (by rw [e, h']))
        refine W.start_lt ?_ (lt_of_le_of_ne h1 h2)
        cases p with
        | bot => exact WithBot.bot_lt_coe q
        | coe p => exact WithBot.coe_lt_coe.mpr (hl.2.1 p q rfl rfl)
  exact ⟨lim, exponential_closure ha h0 lim⟩

/-- **Theorem 11h (b), its proof**: if a range ends at `e₀` and its window later, the log-likelihood goes to minus infinity there. That needs that no exact row has `x = r = e₀`, which the page does not
say: as many of those as of such ranges leave a finite limit (Theorem 11c (c)). -/
theorem exponential_edge_falls (hr : ∀ i, (rows i).Legal) {e0 alpha : ℝ} (ha : 0 < alpha) (h0 : FirstKnown rows e0) (hx : ∀ i, ¬((rows i).seen = .exact e0 ∧ (rows i).r = e0))
    (hq : ∃ i p, (rows i).seen = .range p e0 ∧ (rows i).r ≠ e0) : Tendsto (fun gamma => weibullWindow rows gamma alpha 1) (𝓝[<] e0) atBot := by
  classical
  obtain ⟨i₀, p₀, e₀', hne⟩ := hq
  have W := fun gamma => weibull_rises (gamma := gamma) ha one_pos
  have cont : ∀ t, Tendsto (fun gamma => offsetCum gamma alpha 1 t) (𝓝[<] e0) (𝓝 (offsetCum e0 alpha 1 t)) := fun t => ((exponential_cum_cont alpha t).tendsto e0).mono_left nhdsWithin_le_nhds
  have bef : ∀ gamma < e0, Before rows gamma := fun gamma h => (before_iff h0 gamma).mpr h
  -- every row stays below a number
  have bounded : ∀ i, ∃ C, ∀ᶠ gamma in 𝓝[<] e0, (rows i).term (fun t => hazAt t gamma alpha 1) (offsetCum gamma alpha 1) ≤ C := fun i => by
    cases e : (rows i).seen with
    | range p q =>
      refine ⟨0, ?_⟩
      filter_upwards [self_mem_nhdsWithin] with gamma hg using range_le_zero (W gamma) (hr i) e (bef gamma hg i) _
    | exact x =>
      have hl := (hr i).2
      rw [e] at hl
      have hk := h0.1 i
      rw [WindowRow.known, e] at hk
      have hT := term_tendsto (F := 𝓝[<] e0) (row := rows i) (g := fun gamma t => hazAt t gamma alpha 1) (H := fun gamma => offsetCum gamma alpha 1) (g₀ := fun _ => -log alpha) (H₀ := offsetCum e0 alpha 1)
        cont (fun x _ => by simp only [hazAt_one]; exact tendsto_const_nhds) (fun r hrr => ?_) fun p q h => by rw [e] at h; cases h
      · exact ⟨_, hT.eventually (ge_mem_nhds (lt_add_one _))⟩
      · have hxr : x ≤ r := WithTop.coe_le_coe.mp (by rw [← hrr]; exact hl.2)
        have h1 : e0 ≤ x := WithTop.coe_le_coe.mp hk
        have h2 : e0 < r := lt_of_le_of_ne (h1.trans hxr) fun h => hx i ⟨by rw [e, le_antisymm (by rw [h]; exact hxr) h1], by rw [hrr, h]⟩
        exact (W e0).start_lt (hl.1.trans_le (WithBot.coe_le_coe.mpr hxr)) h2
  choose C hC using bounded
  -- the range that ends at `e₀`
  have falls : Tendsto (fun gamma => (rows i₀).term (fun t => hazAt t gamma alpha 1) (offsetCum gamma alpha 1)) (𝓝[<] e0) atBot := by
    have h1 : Tendsto (fun gamma => logWithin 0 (offsetCum gamma alpha 1 e0 : WithTop ℝ)) (𝓝[<] e0) atBot := by
      have h2 : Tendsto (fun gamma => 1 - exp (-(offsetCum gamma alpha 1 e0 - 0))) (𝓝[<] e0) (𝓝[>] 0) := by
        refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
        · have h3 := (((cont e0).sub_const 0).neg.rexp).const_sub 1
          rw [offsetCum_before one_pos le_rfl] at h3
          simpa using h3
        · filter_upwards [self_mem_nhdsWithin] with gamma hg
          have := (W gamma).pos hg
          rw [mem_Ioi, sub_pos, exp_lt_one_iff]; linarith
      exact tendsto_log_nhdsGT_zero.comp h2
    have h2 : ∃ K, ∀ᶠ gamma in 𝓝[<] e0, K ≤ logWithin 0 ((rows i₀).r.map (offsetCum gamma alpha 1)) := by
      cases hrr : (rows i₀).r with
      | top => exact ⟨0, Eventually.of_forall fun _ => le_rfl⟩
      | coe r =>
        have hl := (hr i₀).2
        rw [e₀'] at hl
        have h3 := hl.2.2
        rw [hrr] at h3 hne
        have h4 : e0 < r := lt_of_le_of_ne (WithTop.coe_le_coe.mp h3) fun h => hne (by rw [h])
        have h5 := logWithin_tendsto (F := 𝓝[<] e0) (A := fun _ => (0:ℝ)) tendsto_const_nhds (cont r) ((W e0).pos h4)
        exact ⟨_, h5.eventually (le_mem_nhds (sub_one_lt _))⟩
    obtain ⟨K, hK⟩ := h2
    refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_right _ (-K) h1)
    filter_upwards [self_mem_nhdsWithin, hK] with gamma hg hK
    obtain ⟨o1, o2, o3⟩ := (W gamma).range_order (hr i₀) e₀' (bef gamma hg i₀)
    have := rangeTerm_le_found ((W gamma).start_nonneg _) o1 o2 o3
    simp only [WindowRow.term, e₀']
    rw [WithTop.map_coe] at this ⊢
    linarith
  have hn := (hr i₀).1
  refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_right _ (∑ i ∈ Finset.univ.erase i₀, (rows i).n * C i) (falls.const_mul_atBot hn))
  filter_upwards [eventually_all.mpr hC] with gamma h
  unfold weibullWindow windowLogLik
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]
  exact add_le_add_right (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i) (hr i).1.le) _

/-! ## The scale runs off -/

/-- What a row adds under the law that gives an age in `(l, r]` the density `e / (E(r) - E(l))`, `e = E'`; `0` for a unit still running without a window's end. (`E(-∞) = 0`; an exact row without a
window's end, or a range with `q < r = ∞`, has no such law.) -/
noncomputable def edgeTerm (e E : ℝ → ℝ) (row : WindowRow) : ℝ :=
  match row.seen, row.r with
  | .exact x, (r : ℝ) => log (e x / (E r - atStart E row.l))
  | .range p (q : ℝ), (r : ℝ) => log ((E q - atStart E p) / (E r - atStart E row.l))
  | _, _ => 0

/-- `r < ∞` for an exact row and for a range with `q < r`. -/
def WindowRow.Ends (row : WindowRow) : Prop := ((∃ x, row.seen = .exact x) ∨ ∃ p q, row.seen = .range p q ∧ q < row.r) → row.r ≠ ⊤

/-- `log (1 - e^(-κ D)) - log κ → log D` as `κ → 0`. -/
lemma logWithin_scale {α : Type*} {F : Filter α} {k : α → ℝ} (hk : Tendsto k F (𝓝[>] 0)) {A B : ℝ} (h : A < B) :
    Tendsto (fun z => logWithin (k z * A) ((k z * B : ℝ) : WithTop ℝ) - log (k z)) F (𝓝 (log (B - A))) := by
  have hk0 : Tendsto k F (𝓝 0) := hk.mono_right nhdsWithin_le_nhds
  have hD : 0 < B - A := by linarith
  have lo : Tendsto (fun z => log (B - A) - k z * (B - A)) F (𝓝 (log (B - A))) := by simpa using (hk0.mul_const (B - A)).const_sub (log (B - A))
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' lo (tendsto_const_nhds (x := log (B - A))) ?_ ?_
  all_goals
    filter_upwards [hk.eventually self_mem_nhdsWithin] with z hz
    have hz : 0 < k z := hz
    have hv : 0 < k z * (B - A) := mul_pos hz hD
    obtain ⟨b1, b2⟩ := one_sub_exp_bounds (k z * (B - A))
    have b3 : 0 < 1 - exp (-(k z * (B - A))) := by rw [sub_pos, exp_lt_one_iff]; linarith
    rw [logWithin_coe, ← mul_sub]
  · have := log_le_log (mul_pos hv (exp_pos _)) b1
    rw [log_mul hv.ne' (exp_ne_zero _), log_exp, log_mul hz.ne' hD.ne'] at this
    linarith
  · have := log_le_log b3 b2
    rw [log_mul hz.ne' hD.ne'] at this
    linarith

/-- **A row as the scale runs off**: with `H = κ E` and `κ → 0` it adds what it does under the law of the page. -/
lemma scale_off_row {α : Type*} {F : Filter α} {k : α → ℝ} (hk : Tendsto k F (𝓝[>] 0)) {row : WindowRow} (hr : row.Legal) (hends : row.Ends) {e E : ℝ → ℝ} (he : ∀ x, row.seen = .exact x → 0 < e x)
    (hw : ∀ r : ℝ, row.r = r → atStart E row.l < E r) (hq : ∀ p, ∀ q : ℝ, row.seen = .range p q → atStart E p < E q) :
    Tendsto (fun z => row.term (fun t => log (k z) + log (e t)) fun t => k z * E t) F (𝓝 (edgeTerm e E row)) := by
  have hk0 : Tendsto k F (𝓝 0) := hk.mono_right nhdsWithin_le_nhds
  have start : ∀ (z : α) (l : WithBot ℝ), atStart (fun t => k z * E t) l = k z * atStart E l := fun z l => by cases l <;> simp
  obtain ⟨l, seen, r, n⟩ := row
  have hl := hr.2
  have gone : ∀ C : ℝ, Tendsto (fun z => k z * C) F (𝓝 0) := fun C => by simpa using hk0.mul_const C
  cases seen with
  | exact x =>
    cases r with
    | top => exact absurd rfl (hends (.inl ⟨x, rfl⟩))
    | coe r =>
      have h1 := hw r rfl
      have h2 : Tendsto (fun z => log (e x) - (k z * E x - k z * atStart E l) - (logWithin (k z * atStart E l) ((k z * E r : ℝ) : WithTop ℝ) - log (k z))) F (𝓝 (log (e x) - (0 - 0) - log (E r - atStart E l))) :=
        (((gone _).sub (gone _)).const_sub _).sub (logWithin_scale hk h1)
      change Tendsto _ F (𝓝 (log (e x / (E r - atStart E l))))
      rw [log_div (he x rfl).ne' (by change atStart E l < E r at h1; linarith)]
      rw [sub_zero, sub_zero] at h2
      refine h2.congr fun z => ?_
      simp only [WindowRow.term, exactTerm, start, WithTop.map_coe]; ring
  | range p q =>
    cases q with
    | top =>
      obtain rfl : r = ⊤ := top_le_iff.mp hl.2.2
      have h2 : Tendsto (fun z => -(k z * atStart E p - k z * atStart E l)) F (𝓝 (-(0 - 0))) := ((gone _).sub (gone _)).neg
      rw [sub_zero, neg_zero] at h2
      refine h2.congr fun z => ?_
      simp only [WindowRow.term, rangeTerm, start, WithTop.map_top, logWithin_top]; ring
    | coe q =>
      cases r with
      | top => exact absurd rfl (hends (.inr ⟨p, q, rfl, WithTop.coe_lt_top q⟩))
      | coe r =>
        have h1 := hw r rfl
        have h3 := hq p q rfl
        have h2 : Tendsto (fun z => -(k z * atStart E p - k z * atStart E l) + (logWithin (k z * atStart E p) ((k z * E q : ℝ) : WithTop ℝ) - log (k z)) -
            (logWithin (k z * atStart E l) ((k z * E r : ℝ) : WithTop ℝ) - log (k z))) F (𝓝 (-(0 - 0) + log (E q - atStart E p) - log (E r - atStart E l))) :=
          (((gone _).sub (gone _)).neg.add (logWithin_scale hk h3)).sub (logWithin_scale hk h1)
        change Tendsto _ F (𝓝 (log ((E q - atStart E p) / (E r - atStart E l))))
        rw [log_div (by linarith) (by change atStart E l < E r at h1; linarith)]
        rw [sub_zero, neg_zero, zero_add] at h2
        refine h2.congr fun z => ?_
        simp only [WindowRow.term, rangeTerm, start, WithTop.map_coe]; ring

omit [Fintype ι] in
/-- The start of a window is before its end. -/
lemma legal_window {row : WindowRow} (hr : row.Legal) {r : ℝ} (h : row.r = r) : row.l < (r : WithBot ℝ) ∧ ∃ t : ℝ, row.known = t ∧ t ≤ r := by
  have hl := hr.2
  rw [h] at hl
  unfold WindowRow.known
  cases e : row.seen with
  | exact x => rw [e] at hl; exact ⟨hl.1.trans_le (WithBot.coe_le_coe.mpr (WithTop.coe_le_coe.mp hl.2)), x, rfl, WithTop.coe_le_coe.mp hl.2⟩
  | range p q =>
    rw [e] at hl
    obtain ⟨h1, h2, h3⟩ := hl
    cases q with
    | top => simp at h3
    | coe q =>
      refine ⟨h1.trans_lt ?_, q, rfl, WithTop.coe_le_coe.mp h3⟩
      cases p with
      | bot => exact WithBot.bot_lt_coe r
      | coe p => exact WithBot.coe_lt_coe.mpr ((h2 p q rfl rfl).trans_le (WithTop.coe_le_coe.mp h3))

lemma range_start_lt {row : WindowRow} (hr : row.Legal) {p : WithBot ℝ} {q : ℝ} (e : row.seen = .range p q) : p < (q : WithBot ℝ) := by
  have hl := hr.2
  rw [e] at hl
  cases p with
  | bot => exact WithBot.bot_lt_coe q
  | coe p => exact WithBot.coe_lt_coe.mpr (hl.2.1 p q rfl rfl)

/-- **Theorem 11h (b): the powers.** With an offset before the first known age and a shape of 1 or more, as the scale runs off the log-likelihood goes to that of `E = (t - γ)_+^β`. -/
theorem power_edge (hr : ∀ i, (rows i).Legal) (hends : ∀ i, (rows i).Ends) {gamma beta : ℝ} (hg : Before rows gamma) (hb : 1 ≤ beta) :
    Tendsto (fun alpha => weibullWindow rows gamma alpha beta) atTop (𝓝 (∑ i, (rows i).n * edgeTerm (fun t => beta * (t - gamma) ^ (beta - 1)) (fun t => max (t - gamma) 0 ^ beta) (rows i))) ∧
      ∑ i, (rows i).n * edgeTerm (fun t => beta * (t - gamma) ^ (beta - 1)) (fun t => max (t - gamma) 0 ^ beta) (rows i) ∈ closure (heights rows) := by
  have hb0 : 0 < beta := by linarith
  have hk : Tendsto (fun alpha : ℝ => alpha ^ (-beta)) atTop (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨tendsto_rpow_neg_atTop hb0, ?_⟩
    filter_upwards [eventually_gt_atTop 0] with a ha using rpow_pos_of_pos ha _
  have W := weibull_rises (gamma := gamma) (one_pos : (0:ℝ) < 1) hb0
  have hE : (fun t => max (t - gamma) 0 ^ beta) = offsetCum gamma 1 beta := funext fun t => by rw [offsetCum, div_one]
  have lim : Tendsto (fun alpha => weibullWindow rows gamma alpha beta) atTop
      (𝓝 (∑ i, (rows i).n * edgeTerm (fun t => beta * (t - gamma) ^ (beta - 1)) (fun t => max (t - gamma) 0 ^ beta) (rows i))) := by
    have h1 : Tendsto (fun alpha : ℝ => ∑ i, (rows i).n * (rows i).term (fun t => log (alpha ^ (-beta)) + log (beta * (t - gamma) ^ (beta - 1))) fun t => alpha ^ (-beta) * max (t - gamma) 0 ^ beta) atTop
        (𝓝 (∑ i, (rows i).n * edgeTerm (fun t => beta * (t - gamma) ^ (beta - 1)) (fun t => max (t - gamma) 0 ^ beta) (rows i))) := by
      refine tendsto_finsetSum _ fun i _ => (scale_off_row hk (hr i) (hends i) (fun x e => ?_) (fun r h => ?_) fun p q e => ?_).const_mul _
      · have := hg i
        rw [WindowRow.known, e] at this
        have := WithTop.coe_lt_coe.mp this
        exact mul_pos hb0 (rpow_pos_of_pos (by linarith) _)
      · obtain ⟨h1, t, h2, h3⟩ := legal_window (hr i) h
        have h4 := hg i
        rw [h2] at h4
        rw [hE]; exact (W.start_lt h1 ((WithTop.coe_lt_coe.mp h4).trans_le h3)).trans_eq (congrFun hE r).symm
      · have h4 := hg i
        rw [WindowRow.known, e] at h4
        rw [hE]; exact (W.start_lt (range_start_lt (hr i) e) (WithTop.coe_lt_coe.mp h4)).trans_eq (congrFun hE q).symm
    refine h1.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with alpha ha
    refine Finset.sum_congr rfl fun i _ => ?_
    have hc := WindowRow.term_congr (row := rows i) (k := 0) (g := fun t => hazAt t gamma alpha beta) (g' := fun t => log (alpha ^ (-beta)) + log (beta * (t - gamma) ^ (beta - 1)))
      (H := offsetCum gamma alpha beta) (H' := fun t => alpha ^ (-beta) * max (t - gamma) 0 ^ beta) (fun t => ?_) fun x e => ?_
    · rw [mul_zero, add_zero] at hc; exact hc.symm
    · rw [offsetCum, div_rpow (le_max_right _ _) ha.le, rpow_neg ha.le]; ring
    · have := hg i
      rw [WindowRow.known, e] at this
      have hx : 0 < x - gamma := sub_pos.mpr (WithTop.coe_lt_coe.mp this)
      rw [add_zero, hazAt, ← log_mul (rpow_pos_of_pos ha _).ne' (mul_pos hb0 (rpow_pos_of_pos hx _)).ne']
      congr 1
      rw [div_rpow hx.le ha.le, rpow_neg ha.le, rpow_sub_one ha.ne' beta]
      field_simp
  refine ⟨lim, mem_closure_of_tendsto lim ?_⟩
  filter_upwards [eventually_gt_atTop 0] with alpha ha using ⟨gamma, alpha, beta, hg, ha, hb, rfl⟩

/-- **Theorem 11h (b): growth by the same factor over equal times.** The Gumbel with `a → -∞` goes to the law of `E = e^(b d)`, in the ages `d = (t - m) / u` and for a density in the unit `u`. -/
theorem growth_edge (hr : ∀ i, (rows i).Legal) (hends : ∀ i, (rows i).Ends) {m u b : ℝ} (hu : 0 < u) (hb : 0 < b) :
    Tendsto (fun a => chartWindow rows m u 0 a b) atBot (𝓝 (∑ i, (rows i).n * edgeTerm (fun t => b * exp (b * ((t - m) / u))) (fun t => exp (b * ((t - m) / u))) (rows i))) ∧
      ∑ i, (rows i).n * edgeTerm (fun t => b * exp (b * ((t - m) / u))) (fun t => exp (b * ((t - m) / u))) (rows i) - exactCount rows * log u ∈ closure (heights rows) := by
  have hk : Tendsto (fun a : ℝ => exp a) atBot (𝓝[>] 0) := tendsto_exp_atBot_nhdsGT
  have up : ∀ (s : WithBot ℝ) (t : ℝ), s < t → atStart (fun t => exp (b * ((t - m) / u))) s < exp (b * ((t - m) / u)) := fun s t h => by
    cases s with
    | bot => exact exp_pos _
    | coe s =>
      refine exp_lt_exp.mpr (mul_lt_mul_of_pos_left ((div_lt_div_iff_of_pos_right hu).mpr ?_) hb)
      linarith [WithBot.coe_lt_coe.mp h]
  have lim : Tendsto (fun a => chartWindow rows m u 0 a b) atBot (𝓝 (∑ i, (rows i).n * edgeTerm (fun t => b * exp (b * ((t - m) / u))) (fun t => exp (b * ((t - m) / u))) (rows i))) := by
    have h1 := tendsto_finsetSum Finset.univ fun i _ => (scale_off_row hk (hr i) (hends i) (e := fun t => b * exp (b * ((t - m) / u))) (E := fun t => exp (b * ((t - m) / u))) (fun x _ => mul_pos hb (exp_pos _))
      (fun r h => up _ r (legal_window (hr i) h).1) fun p q e => up p q (range_start_lt (hr i) e)).const_mul (rows i).n
    refine h1.congr fun a => ?_
    rw [chartWindow_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    unfold chartTerm
    congr 2
    · funext t
      rw [log_exp, log_mul hb.ne' (exp_ne_zero _), log_exp, chartHaz]; simp [farAge]; ring
    · funext t
      rw [chartCum_ahead (by simp), exp_add]; simp [farAge]
  refine ⟨lim, isClosed_closure.mem_of_tendsto (lim.sub_const _) (Eventually.of_forall fun a => (gumbel_edge hr hu hb a).2)⟩

/-- **Theorem 11h (b): level all over.** If each row whose window ends also has a start, the law of `E = t`, the same chance for equal times in the window, is a limit as well: of the powers with the shape 1
and an offset before all the ages. -/
theorem level_edge (hr : ∀ i, (rows i).Legal) (hends : ∀ i, (rows i).Ends) (hstart : ∀ i, (rows i).r ≠ ⊤ → (rows i).l ≠ ⊥) :
    ∑ i, (rows i).n * edgeTerm (fun _ => 1) (fun t => t) (rows i) ∈ closure (heights rows) := by
  -- an offset before every start and every known age
  have below : ∀ i, ∃ c : ℝ, ∀ gamma < c, (∀ l : ℝ, (rows i).l = l → gamma < l) ∧ (gamma : WithTop ℝ) < (rows i).known := fun i => by
    have h1 : ∃ c : ℝ, ∀ gamma < c, ∀ l : ℝ, (rows i).l = l → gamma < l := by
      cases h : (rows i).l with
      | bot => exact ⟨0, fun _ _ l h => absurd h WithBot.bot_ne_coe⟩
      | coe l => exact ⟨l, fun gamma hg l' h' => by rw [← WithBot.coe_injective h']; exact hg⟩
    have h2 : ∃ c : ℝ, ∀ gamma < c, (gamma : WithTop ℝ) < (rows i).known := by
      cases h : (rows i).known with
      | top => exact ⟨0, fun _ _ => WithTop.coe_lt_top _⟩
      | coe t => exact ⟨t, fun gamma hg => WithTop.coe_lt_coe.mpr hg⟩
    obtain ⟨c1, h1⟩ := h1
    obtain ⟨c2, h2⟩ := h2
    exact ⟨min c1 c2, fun gamma hg => ⟨h1 gamma (hg.trans_le (min_le_left _ _)), h2 gamma (hg.trans_le (min_le_right _ _))⟩⟩
  choose c hc using below
  obtain ⟨B, hB⟩ := (Set.finite_range c).bddBelow
  have hall : ∀ i, (∀ l : ℝ, (rows i).l = l → B - 1 < l) ∧ ((B - 1 : ℝ) : WithTop ℝ) < (rows i).known := fun i => hc i _ (by linarith [hB (mem_range_self i)])
  have h := (power_edge hr hends (gamma := B - 1) (fun i => (hall i).2) le_rfl).2
  convert h using 1
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  have up : ∀ t, B - 1 ≤ t → max (t - (B - 1)) 0 ^ (1:ℝ) = t - (B - 1) := fun t ht => by rw [rpow_one, max_eq_left (by linarith)]
  have hl := (hr i).2
  have hi := hall i
  have hs := hstart i
  generalize rows i = row at hl hi hs ⊢
  obtain ⟨l, seen, r, n⟩ := row
  cases r with
  | top => cases seen with | exact x => rfl | range p q => cases q <;> rfl
  | coe r =>
    cases l with
    | bot => exact absurd rfl (hs WithTop.coe_ne_top)
    | coe l =>
      have h1 := hi.1 l rfl
      cases seen with
      | exact x =>
        have hx : B - 1 < x := WithTop.coe_lt_coe.mp hi.2
        have hr' : x ≤ r := WithTop.coe_le_coe.mp hl.2
        simp only [edgeTerm, atStart_coe]
        rw [up l h1.le, up r (by linarith), sub_self, rpow_zero, mul_one]
        congr 2; ring
      | range p q =>
        cases q with
        | top => rfl
        | coe q =>
          have hq : B - 1 < q := WithTop.coe_lt_coe.mp hi.2
          have hr' : q ≤ r := WithTop.coe_le_coe.mp hl.2.2
          cases p with
          | bot => simp at hl
          | coe p =>
            have hp : l ≤ p := WithBot.coe_le_coe.mp hl.1
            simp only [edgeTerm, atStart_coe]
            rw [up l h1.le, up r (by linarith), up q hq.le, up p (by linarith)]
            congr 2 <;> ring

end Surpyval.OffsetWindow
