import SurpyvalProofs.GrowthSpans

/-!
# Growth models with one shape: the profile, its slopes, and its ends

For the models of the table of `docs/proofs/growth.rst`. `P` of the page is `prof`, on the scale of `z`: `s Σ w z(x) + Σ n log ∫_I - N log ∫_W`, but for a number. `slopeP` and `bendP` are its slopes, `Wm` the measure of all that was watched.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.GrowthOne

open GrowthMeans GrowthRates GrowthCut GrowthSpans

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ]

/-- What the page assumes: a failure is after the time 0, where the rate has a value there (0 for `YamadaDelayedS` and `RayleighDefects`, none for the power law). -/
def Timed (K : Kind) (D : History ι κ σ) : Prop := ∀ i, 0 < D.x i ∨ K = .goel ∨ K = .cox

/-- The measure of all that was watched. -/
noncomputable def Wm (K : Kind) (D : History ι κ σ) : Measure ℝ := ∑ j, Tm K (D.a j) (D.e j)

/-- The log of the integral over a counted interval, and over all that was watched. -/
noncomputable def lk (K : Kind) (D : History ι κ σ) (k : κ) (s : ℝ) : ℝ := lg (fun z => z) (Tm K (D.l k) (D.r k)) s
noncomputable def mI (K : Kind) (D : History ι κ σ) (k : κ) (s : ℝ) : ℝ := mn (fun z => z) (Tm K (D.l k) (D.r k)) s
noncomputable def vk (K : Kind) (D : History ι κ σ) (k : κ) (s : ℝ) : ℝ := vr (fun z => z) (Tm K (D.l k) (D.r k)) s
noncomputable def lW (K : Kind) (D : History ι κ σ) (s : ℝ) : ℝ := lg (fun z => z) (Wm K D) s
noncomputable def mW (K : Kind) (D : History ι κ σ) (s : ℝ) : ℝ := mn (fun z => z) (Wm K D) s
noncomputable def vW (K : Kind) (D : History ι κ σ) (s : ℝ) : ℝ := vr (fun z => z) (Wm K D) s

/-- `Σ z(x)` over the failures at known times. -/
noncomputable def Zx (K : Kind) (D : History ι κ σ) : ℝ := ∑ i, D.w i * K.z (D.x i)

noncomputable def prof (K : Kind) (D : History ι κ σ) (s : ℝ) : ℝ := s * Zx K D + ∑ k, D.n k * lk K D k s - D.N * lW K D s
noncomputable def slopeP (K : Kind) (D : History ι κ σ) (s : ℝ) : ℝ := Zx K D + ∑ k, D.n k * mI K D k s - D.N * mW K D s
noncomputable def bendP (K : Kind) (D : History ι κ σ) (s : ℝ) : ℝ := ∑ k, D.n k * vk K D k s - D.N * vW K D s

variable {K : Kind} {D : History ι κ σ} {s : ℝ}

lemma _root_.Surpyval.GrowthRates.History.Legal.cell (h : D.Legal) (k : κ) : Times (D.l k) (D.r k) := ⟨h.l_nonneg k, h.l_lt k⟩
lemma _root_.Surpyval.GrowthRates.History.Legal.watch (h : D.Legal) (j : σ) : Times (D.a j) (D.e j) := ⟨h.a_nonneg j, h.a_lt j⟩

lemma _root_.Surpyval.GrowthRates.History.Legal.someW (h : D.Legal) : Nonempty σ := by
  obtain ⟨i | k⟩ := h.some_event
  · exact ⟨(h.x_in i).choose⟩
  · exact ⟨(h.k_in k).choose⟩

/-- The shapes at which everything is finite: those of the model, and 0 if no interval of a power law is from the time 0. -/
def Able (K : Kind) (D : History ι κ σ) (s : ℝ) : Prop := s ∈ K.shapes ∨ (K = .power → ∀ j, D.a j ≠ 0)

lemma able_cell (h : D.Legal) (hs : Able K D s) (k : κ) : s ∈ K.shapes ∨ (K = .power → D.l k ≠ 0) := hs.imp_right fun g hK hl => by
  obtain ⟨j, h1, -⟩ := h.k_in k
  exact g hK j (le_antisymm (by linarith) (h.a_nonneg j))

lemma dm_of {l r : ℝ} (h : Times l r) (hs : s ∈ K.shapes ∨ (K = .power → l ≠ 0)) : s ∈ Dm (fun z => z) (Tm K l r) := by
  rcases hs with hs | hs
  · exact (Tm_fin h).1 s hs
  · rw [(Tm_fin h).2 hs]; trivial

lemma Wm_exp (K : Kind) (D : History ι κ σ) : integrableExpSet (fun z : ℝ => z) (Wm K D) = ⋂ j, integrableExpSet (fun z : ℝ => z) (Tm K (D.a j) (D.e j)) := by
  ext s
  simp only [mem_iInter]
  show Integrable _ _ ↔ ∀ j, Integrable _ _
  unfold Wm
  rw [integrable_finsetSum_measure]; simp

lemma dm_W (h : D.Legal) (hs : Able K D s) : s ∈ Dm (fun z => z) (Wm K D) := by
  unfold Dm
  rw [Wm_exp, interior_iInter_of_finite, mem_iInter]
  exact fun j => dm_of (h.watch j) (hs.imp_right fun g hK => g hK j)

lemma Tm_le_W (j : σ) : Tm K (D.a j) (D.e j) ≤ Wm K D := Finset.single_le_sum (f := fun j => Tm K (D.a j) (D.e j)) (fun _ _ => Measure.zero_le _) (Finset.mem_univ j)

lemma Wm_ne (h : D.Legal) : Wm K D ≠ 0 := by
  obtain ⟨j⟩ := h.someW
  intro e
  exact Tm_ne (h.watch j) (le_antisymm (e ▸ Tm_le_W j) (Measure.zero_le _))

lemma Wm_spread (h : D.Legal) (c : ℝ) : ¬∀ᵐ z ∂(Wm K D), z = c := by
  obtain ⟨j⟩ := h.someW
  intro e
  exact Tm_spread (h.watch j) c (ae_mono (Tm_le_W j) e)

lemma it_W (h : D.Legal) (hs : Able K D s) : it (fun z => z) (Wm K D) s = ∑ j, it (fun z => z) (Tm K (D.a j) (D.e j)) s := by
  unfold it Wm
  exact integral_finsetSum_measure fun j _ => interior_subset (s := integrableExpSet (fun z : ℝ => z) (Tm K (D.a j) (D.e j))) (dm_of (h.watch j) (hs.imp_right fun g hK => g hK j))

/-- **`P` of the page is this.** -/
theorem profile_eq (h : D.Legal) (ht : Timed K D) (hs : Able K D s) : profile D (K.rate s) = ∑ i, D.w i * log (K.h (D.x i)) + prof K D s ∧ D.Finite (K.rate s) := by
  have ek : ∀ k, ∫ t in (D.l k)..(D.r k), K.rate s t = it (fun z => z) (Tm K (D.l k) (D.r k)) s := fun k => rate_span (h.cell k) (able_cell h hs k)
  have eG : D.G (K.rate s) = it (fun z => z) (Wm K D) s := by
    rw [it_W h hs]; exact Finset.sum_congr rfl fun j _ => rate_span (h.watch j) (hs.imp_right fun g hK => g hK j)
  have hh : ∀ i, 0 < K.h (D.x i) := fun i => by
    have := ht i
    cases K <;> simp only [Kind.h, reduceCtorEq, or_false, or_true, zero_lt_one] at this ⊢
    · exact this
    · exact this
    · exact one_div_pos.2 this
  constructor
  · unfold profile prof Zx lk lW lg
    rw [eG]
    simp only [ek]
    have : ∀ i, D.w i * log (K.rate s (D.x i)) = D.w i * log (K.h (D.x i)) + s * (D.w i * K.z (D.x i)) := fun i => by
      unfold Kind.rate; rw [log_mul (hh i).ne' (exp_pos _).ne', log_exp]; ring
    simp only [this, Finset.sum_add_distrib, Finset.mul_sum]; ring
  · refine ⟨fun i => mul_pos (hh i) (exp_pos _), fun k => ?_, ?_⟩
    · rw [ek]; exact it_pos (Tm_ne (h.cell k)) (dm_of (h.cell k) (able_cell h hs k))
    · rw [eG]; exact it_pos (Wm_ne h) (dm_W h hs)

/-- The slopes of `P`. -/
theorem prof_slopes (h : D.Legal) (hs : Able K D s) : HasDerivAt (prof K D) (slopeP K D s) s ∧ HasDerivAt (slopeP K D) (bendP K D s) s := by
  have ck := fun k => growth_log_slopes (dm_of (K := K) (h.cell k) (able_cell h hs k))
  have cW := growth_log_slopes (dm_W h hs)
  constructor
  · have := (((hasDerivAt_id s).mul_const (Zx K D)).add (HasDerivAt.fun_sum (u := Finset.univ) fun k _ => (ck k).1.const_mul (D.n k))).sub (cW.1.const_mul D.N)
    exact this.congr_deriv (by rw [one_mul]; rfl)
  · have := ((HasDerivAt.fun_sum (u := Finset.univ) fun k _ => (ck k).2.const_mul (D.n k)).const_add (Zx K D)).sub (cW.2.const_mul D.N)
    exact this

/-! ## Far out -/

/-- The greatest value of `z` over all that was watched. -/
noncomputable def top (K : Kind) (D : History ι κ σ) (h : D.Legal) : ℝ := Finset.univ.sup' (Finset.univ_nonempty_iff.2 h.someW) fun j => (span K (D.a j) (D.e j)).hi

/-- What the events miss it by: `d` of the page. -/
noncomputable def miss (K : Kind) (D : History ι κ σ) (h : D.Legal) : ℝ := ∑ i, D.w i * (top K D h - K.z (D.x i)) + ∑ k, D.n k * (top K D h - (span K (D.l k) (D.r k)).hi)

lemma hi_mono {l r a e : ℝ} (h : Times l r) (h' : Times a e) (h1 : a ≤ l) (h2 : r ≤ e) : (span K l r).hi ≤ (span K a e).hi := by
  obtain ⟨h0, h3⟩ := h
  obtain ⟨g0, g3⟩ := h'
  cases K <;> simp only [span]
  · linarith
  · linarith
  · nlinarith
  · exact log_le_log (by linarith) h2
  · exact h2

lemma x_le_top (h : D.Legal) (ht : Timed K D) (i : ι) : K.z (D.x i) ≤ top K D h := by
  obtain ⟨j, h1, h2⟩ := h.x_in i
  refine (z_in (h.watch j) ?_ h1 h2).1.trans (Finset.le_sup' (fun j => (span K (D.a j) (D.e j)).hi) (Finset.mem_univ j))
  rcases ht i with h | h | h <;> [exact Or.inl h; exact Or.inr (by rw [h]; simp); exact Or.inr (by rw [h]; simp)]

lemma k_le_top (h : D.Legal) (k : κ) : (span K (D.l k) (D.r k)).hi ≤ top K D h := by
  obtain ⟨j, h1, h2⟩ := h.k_in k
  exact (hi_mono (h.cell k) (h.watch j) h1 h2).trans (Finset.le_sup' (fun j => (span K (D.a j) (D.e j)).hi) (Finset.mem_univ j))

lemma miss_nonneg (h : D.Legal) (ht : Timed K D) : 0 ≤ miss K D h :=
  add_nonneg (Finset.sum_nonneg fun i _ => mul_nonneg (h.w_pos i).le (sub_nonneg.2 (x_le_top h ht i))) (Finset.sum_nonneg fun k _ => mul_nonneg (h.n_pos k).le (sub_nonneg.2 (k_le_top h k)))

/-- It is above 0 exactly if some event does not reach the top. -/
lemma miss_pos_iff (h : D.Legal) (ht : Timed K D) : 0 < miss K D h ↔ (∃ i, K.z (D.x i) < top K D h) ∨ ∃ k, (span K (D.l k) (D.r k)).hi < top K D h := by
  have a := fun i => mul_nonneg (h.w_pos i).le (sub_nonneg.2 (x_le_top h ht i))
  have b := fun k => mul_nonneg (h.n_pos k).le (sub_nonneg.2 (k_le_top (K := K) h k))
  constructor
  · intro hp
    by_contra hcon
    push Not at hcon
    have : miss K D h = 0 := by
      unfold miss
      rw [Finset.sum_eq_zero fun i _ => by rw [le_antisymm (x_le_top h ht i) (hcon.1 i), sub_self, mul_zero], Finset.sum_eq_zero fun k _ => by rw [le_antisymm (k_le_top h k) (hcon.2 k), sub_self, mul_zero], add_zero]
    linarith
  · rintro (⟨i, hi⟩ | ⟨k, hk⟩)
    · exact add_pos_of_pos_of_nonneg (Finset.sum_pos' (fun i _ => a i) ⟨i, Finset.mem_univ i, mul_pos (h.w_pos i) (sub_pos.2 hi)⟩) (Finset.sum_nonneg fun k _ => b k)
    · exact add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun i _ => a i) (Finset.sum_pos' (fun k _ => b k) ⟨k, Finset.mem_univ k, mul_pos (h.n_pos k) (sub_pos.2 hk)⟩)

lemma shapes_up : Ici (1:ℝ) ⊆ K.shapes := fun s hs => by
  have hs : 1 ≤ s := hs
  cases K <;> first | trivial | exact (show (0:ℝ) < s by linarith)

/-- Far out the slope of `P` goes to `-d`. -/
theorem slope_far (h : D.Legal) : Tendsto (slopeP K D) atTop (𝓝 (-miss K D h)) := by
  have ck := fun k => growth_mean_far (Tm_ne (K := K) (h.cell k)) (s0 := 1) (fun s hs => dm_of (h.cell k) (Or.inl (shapes_up hs))) (Tm_top (h.cell k)).1 (Tm_top (h.cell k)).2
  have cW : Tendsto (mW K D) atTop (𝓝 (top K D h)) := by
    refine growth_mean_far (Wm_ne h) (s0 := 1) (fun s hs => dm_W h (Or.inl (shapes_up hs))) ?_ fun c hc => ?_
    · unfold Wm
      rw [ae_finsetSum_measure_iff]
      intro j _
      filter_upwards [(Tm_top (K := K) (h.watch j)).1] with z hz
      exact hz.trans (Finset.le_sup' (fun j => (span K (D.a j) (D.e j)).hi) (Finset.mem_univ j))
    · obtain ⟨j, -, hj⟩ := (Finset.lt_sup'_iff _).1 hc
      intro e
      exact (Tm_top (h.watch j)).2 c hj (le_antisymm (e ▸ Tm_le_W j _) zero_le)
  have := ((tendsto_finsetSum Finset.univ fun k _ => (ck k).const_mul (D.n k)).const_add (Zx K D)).sub (cW.const_mul D.N)
  refine this.trans (le_of_eq ?_)
  congr 1
  unfold miss Zx History.N
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]; ring

end Surpyval.GrowthOne

#print axioms Surpyval.GrowthOne.profile_eq
#print axioms Surpyval.GrowthOne.slope_far
