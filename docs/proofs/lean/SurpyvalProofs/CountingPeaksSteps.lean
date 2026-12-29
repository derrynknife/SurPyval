import SurpyvalProofs.CountingPeaksWindowsBest

/-!
# The count by steps

**Theorem 5** of `docs/proofs/counting_peaks.rst`, on the units of `CountingPeaksWindows.lean`. `S` are the shapes that are members (all for a Gompertz, those above 0 for a Weibull; the sizes may be there for more). The steps are of the page's kinds: `NoMember`,
`NoZero`, `OneWayStep`, where `cc b` is the best `c` at `b`, continued below 0 as the page does, and `gg b` the slope of the ridge there.

* `count_steps`: a count of the zeros of any set by steps;
* `peaks_by_steps`: the peaks are as many as the steps of the third kind with `g > 0` at the left end and `g < 0` at the right;
* `tops_are_peaks`: there are no other tops;
* `passes_by_steps`: the points with both slopes 0 that are no peaks are as many as the steps with the signs the other way round.
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksSteps

open CountingPeaksWatched CountingPeaksWindows CountingPeaksSlopes CountingPeaksKinds

/-- The step that holds a point. -/
lemma locate {e : ℕ → ℝ} {n : ℕ} (hn : 0 < n) (order : ∀ i < n, e i < e (i + 1)) {y : ℝ} (hy : y ∈ Icc (e 0) (e n)) : ∃ i < n, y ∈ Icc (e i) (e (i + 1)) := by
  have find : ∀ m ≤ n, y ≤ e m → (∃ i < m, y ∈ Icc (e i) (e (i + 1))) ∨ y = e 0 := fun m => by
    induction m with
    | zero => exact fun _ hm => Or.inr (le_antisymm hm hy.1)
    | succ m ih =>
      intro hm hq'
      rcases le_total y (e m) with c | c
      · rcases ih (by omega) c with ⟨i, hi, k⟩ | k
        · exact Or.inl ⟨i, by omega, k⟩
        · exact Or.inr k
      · exact Or.inl ⟨m, by omega, c, hq'⟩
  rcases find n le_rfl hy.2 with k | k
  · exact k
  · exact ⟨0, hn, k.ge, k.le.trans (order 0 hn).le⟩

/-- A set has as many points as there are steps that hold one, if none holds more. -/
lemma count_steps {Z : Set ℝ} {P : ℕ → Prop} {e : ℕ → ℝ} {n : ℕ} (hn : 0 < n) (order : ∀ i < n, e i < e (i + 1)) (inside : Z ⊆ Icc (e 0) (e n))
    (on : ∀ i < n, P i → ∃ z ∈ Ioo (e i) (e (i + 1)), z ∈ Z ∧ ∀ y ∈ Z, y ∈ Icc (e i) (e (i + 1)) → y = z) (off : ∀ i < n, ¬P i → ∀ y ∈ Z, y ∉ Icc (e i) (e (i + 1))) :
    Z.encard = {i | i < n ∧ P i}.encard := by
  classical
  have ex : ∀ i, ∃ z, (i < n ∧ P i) → z ∈ Ioo (e i) (e (i + 1)) ∧ z ∈ Z ∧ ∀ y ∈ Z, y ∈ Icc (e i) (e (i + 1)) → y = z := fun i => by
    by_cases hi : i < n ∧ P i
    · obtain ⟨z, h1, h2, h3⟩ := on i hi.1 hi.2; exact ⟨z, fun _ => ⟨h1, h2, h3⟩⟩
    · exact ⟨0, fun h => absurd h hi⟩
  choose z hz using ex
  have im : Z = z '' {i | i < n ∧ P i} := by
    ext y
    constructor
    · intro hy
      obtain ⟨i, hin, hi⟩ := locate hn order (inside hy)
      have hP : P i := by by_contra hc; exact off i hin hc y hy hi
      exact ⟨i, ⟨hin, hP⟩, ((hz i ⟨hin, hP⟩).2.2 y hy hi).symm⟩
    · rintro ⟨i, hi, rfl⟩
      exact (hz i hi).2.1
  have inj : InjOn z {i | i < n ∧ P i} := by
    have up : ∀ i j, i ≤ j → j ≤ n → e i ≤ e j := fun i j hij => by
      induction j, hij using Nat.le_induction with
      | base => exact fun _ => le_rfl
      | succ j _ ih => exact fun hj => (ih (by omega)).trans (order j (by omega)).le
    have apart : ∀ i j, i < j → (i < n ∧ P i) → (j < n ∧ P j) → z i ≠ z j := fun i j hij hi hj e' => by
      have h1 := (hz i hi).1.2
      have h2 := (hz j hj).1.1
      have h3 := up (i + 1) j hij hj.1.le
      rw [e'] at h1; linarith
    intro i hi j hj e'
    rcases lt_trichotomy i j with k | k | k
    · exact absurd e' (apart i j k hi hj)
    · exact k
    · exact absurd e'.symm (apart j i k hj hi)
  conv_lhs => rw [im]
  rw [inj.encard_image]

variable {ι : Type*} [Fintype ι] {W : Watched ι} {S : Set ℝ}

/-- The best `c` at `b`, below 0 too where the page continues it. -/
noncomputable def cc (W : Watched ι) (b : ℝ) : ℝ := bestAt W.L W.J b
/-- The slope of the ridge. -/
noncomputable def gg (W : Watched ι) (b : ℝ) : ℝ := W.g b (cc W b)
/-- The shapes at which there is a root `c`. -/
noncomputable def R (W : Watched ι) : Set ℝ := ridgeSet W.L W.B W.J

/-- **A step of the first kind**: nowhere on it is there a root `c > 0`. -/
def NoMember (W : Watched ι) (u v : ℝ) : Prop := ∀ b ∈ Icc u v, ¬(b ∈ R W ∧ 0 < cc W b)
/-- **Of the second**: `g ≠ 0` all over it. -/
def NoZero (W : Watched ι) (u v : ℝ) : Prop := ∀ b ∈ Icc u v, b ∈ R W → gg W b ≠ 0
/-- **Of the third**: there is a root all over it, `g' ≠ 0` all over it, `g ≠ 0` at both ends, and if `g` has different signs there, `c > 0` all over it. -/
def OneWayStep (W : Watched ι) (u v : ℝ) : Prop :=
  Icc u v ⊆ R W ∧ (∀ b ∈ Icc u v, W.bend b (cc W b) ≠ 0) ∧ gg W u ≠ 0 ∧ gg W v ≠ 0 ∧ (gg W u * gg W v < 0 → ∀ b ∈ Icc u v, 0 < cc W b)

/-- A shape at which the ridge has a member with the slope 0. -/
def Zero (W : Watched ι) (S : Set ℝ) (b : ℝ) : Prop := b ∈ S ∧ b ∈ R W ∧ 0 < cc W b ∧ gg W b = 0

variable (h : Good W)
include h

lemma open_R : IsOpen (R W) := (ridge_continuous h.op isOpen_J (L_smooth h).continuousOn (L_ridge h)).1

/-- The slope of the ridge moves one way over a step of the third kind. -/
lemma step_way {u v : ℝ} (st : OneWayStep W u v) : StrictMonoOn (gg W) (Icc u v) ∨ StrictAntiOn (gg W) (Icc u v) := by
  obtain ⟨sub, bend, -⟩ := st
  have d : ∀ b ∈ Icc u v, HasDerivAt (gg W) (W.bend b (cc W b)) b := fun b hb => by
    refine (ridge_facts h (sub hb)).2.2.1.congr_of_eventuallyEq ?_
    filter_upwards [(open_R h).mem_nhds (sub hb)] with y hy using ((ridge_facts h hy).2.1.deriv).symm
  rcases hasDerivWithinAt_forall_lt_or_forall_gt_of_forall_ne (convex_Icc u v) (fun b hb => (d b hb).hasDerivWithinAt) bend with neg | pos
  · refine Or.inr (strictAntiOn_of_deriv_neg (convex_Icc u v) (fun b hb => (d b hb).continuousAt.continuousWithinAt) fun b hb => ?_)
    have hb := interior_subset hb; rw [(d b hb).deriv]; exact neg b hb
  · refine Or.inl (strictMonoOn_of_deriv_pos (convex_Icc u v) (fun b hb => (d b hb).continuousAt.continuousWithinAt) fun b hb => ?_)
    have hb := interior_subset hb; rw [(d b hb).deriv]; exact pos b hb

lemma step_cont {u v : ℝ} (sub : Icc u v ⊆ R W) : ContinuousOn (gg W) (Icc u v) := fun b hb => by
  have : HasDerivAt (gg W) (W.bend b (cc W b)) b := by
    refine (ridge_facts h (sub hb)).2.2.1.congr_of_eventuallyEq ?_
    filter_upwards [(open_R h).mem_nhds (sub hb)] with y hy using ((ridge_facts h hy).2.1.deriv).symm
  exact this.continuousAt.continuousWithinAt

/-! ## Peaks of the likelihood and of the ridge -/

/-- The log-likelihood of the members. -/
noncomputable def onPairs (W : Watched ι) (q : ℝ × ℝ) : ℝ := W.lik q.1 q.2

/-- On the ridge the likelihood is the curve. -/
lemma on_ridge {b : ℝ} (hb : b ∈ R W) (hc : 0 < cc W b) : W.lik b (cc W b / W.A b) = curve W.L W.J b := by
  have p := A_pos h hb.1
  rw [lik_eq h hb.1 (div_pos hc p), div_mul_cancel₀ _ p.ne']; rfl

lemma below_ridge {b θ : ℝ} (hb : b ∈ R W) (hθ : 0 < θ) : W.lik b θ ≤ curve W.L W.J b ∧ (θ ≠ cc W b / W.A b → W.lik b θ < curve W.L W.J b) := by
  have p := A_pos h hb.1
  have m : θ * W.A b ∈ W.J := pos_J (mul_pos hθ p)
  rw [lik_eq h hb.1 hθ]
  exact ⟨(ridge_spec hb.2).le m, fun hne => (ridge_spec hb.2).lt m fun e => hne (by rw [show cc W b = θ * W.A b from e.symm]; field_simp)⟩

/-- Near a member of the ridge the ridge is made of members. -/
lemma way {b : ℝ} (hb : b ∈ R W) (hc : 0 < cc W b) : Tendsto (fun b' => (b', cc W b' / W.A b')) (𝓝 b) (𝓝 (b, cc W b / W.A b)) ∧ ∀ᶠ b' in 𝓝 b, b' ∈ R W ∧ 0 < cc W b' := by
  have c1 : ContinuousAt (cc W) b := (ridge_facts h hb).2.2.2
  have c2 : ContinuousAt W.A b := (hasDeriv_A h hb.1).continuousAt
  exact ⟨tendsto_id.prodMk_nhds (c1.div c2 (A_pos h hb.1).ne'), (show ∀ᶠ b' in 𝓝 b, b' ∈ R W from (open_R h).mem_nhds hb).and (c1.eventually (lt_mem_nhds hc))⟩

/-- At a top the rate is the best one. -/
lemma top_on_ridge {b θ : ℝ} (hS : S ⊆ W.B) (ht : IsTopOf (onPairs W) (S ×ˢ Ioi 0) (b, θ)) : b ∈ S ∧ b ∈ R W ∧ 0 < cc W b ∧ θ = cc W b / W.A b := by
  obtain ⟨⟨hb, hθ⟩, ht⟩ := ht
  have hB := hS hb
  have hθ : 0 < θ := hθ
  have p := A_pos h hB
  have m : 0 < θ * W.A b := mul_pos hθ p
  have loc : IsLocalMax (W.L b) (θ * W.A b) := by
    have w : Tendsto (fun c => (b, c / W.A b)) (𝓝 (θ * W.A b)) (𝓝 (b, θ)) := by
      have : ContinuousAt (fun c => (b, c / W.A b)) (θ * W.A b) := continuousAt_const.prodMk (continuousAt_id.div_const _)
      have t := this.tendsto
      simp only [mul_div_cancel_right₀ _ p.ne'] at t; exact t
    filter_upwards [w.eventually ht, lt_mem_nhds m] with c h1 h2
    have q : 0 < c / W.A b := div_pos h2 p
    have := h1 ⟨hb, q⟩
    simp only [onPairs] at this
    rwa [lik_eq h hB q, lik_eq h hB hθ, div_mul_cancel₀ _ p.ne'] at this
  have m' : θ * W.A b ∈ W.J := pos_J m
  have e : W.Lc b (θ * W.A b) = 0 := loc.hasDerivAt_eq_zero (deriv_c m').1
  obtain ⟨r1, r2⟩ := root_best h hB m' e
  have r2 : θ * W.A b = cc W b := r2
  exact ⟨hb, r1, r2 ▸ m, by rw [← r2]; field_simp⟩

/-- A top of the likelihood is one of the ridge, at a best `θ`. -/
lemma top_iff (oS : IsOpen S) (hS : S ⊆ W.B) {b θ : ℝ} : IsTopOf (onPairs W) (S ×ˢ Ioi 0) (b, θ) ↔ b ∈ S ∧ b ∈ R W ∧ 0 < cc W b ∧ θ = cc W b / W.A b ∧ IsTopOf (curve W.L W.J) (R W) b := by
  constructor
  · intro ht
    obtain ⟨h1, h2, h3, h4⟩ := top_on_ridge h hS ht
    refine ⟨h1, h2, h3, h4, h2, ?_⟩
    obtain ⟨w, near⟩ := way h h2 h3
    rw [← h4] at w
    filter_upwards [w.eventually ht.2, near, oS.mem_nhds h1] with b' k1 k2 k3 _
    have := k1 ⟨k3, div_pos k2.2 (A_pos h k2.1.1)⟩
    simp only [onPairs] at this
    rwa [on_ridge h k2.1 k2.2, h4, on_ridge h h2 h3] at this
  · rintro ⟨h1, h2, h3, rfl, -, ht⟩
    refine ⟨⟨h1, div_pos h3 (A_pos h h2.1)⟩, ?_⟩
    filter_upwards [(continuous_fst.tendsto (b, cc W b / W.A b)).eventually (ht.and ((open_R h).mem_nhds h2))] with q k1 k2
    simp only [onPairs]
    rw [on_ridge h h2 h3]
    exact (below_ridge h k1.2 k2.2).1.trans (k1.1 k1.2)

/-- And a peak is one of the ridge. -/
lemma peak_iff (oS : IsOpen S) (hS : S ⊆ W.B) {b θ : ℝ} : IsPeakOf (onPairs W) (S ×ˢ Ioi 0) (b, θ) ↔ b ∈ S ∧ b ∈ R W ∧ 0 < cc W b ∧ θ = cc W b / W.A b ∧ IsPeakOf (curve W.L W.J) (R W) b := by
  constructor
  · intro ht
    obtain ⟨h1, h2, h3, h4⟩ := top_on_ridge h hS ht.isTop
    refine ⟨h1, h2, h3, h4, h2, ?_⟩
    obtain ⟨w, near⟩ := way h h2 h3
    rw [← h4] at w
    filter_upwards [w.eventually ht.2, near, oS.mem_nhds h1] with b' k1 k2 k3 _ hne
    have := k1 ⟨k3, div_pos k2.2 (A_pos h k2.1.1)⟩ fun e => hne (congrArg Prod.fst e)
    simp only [onPairs] at this
    rwa [on_ridge h k2.1 k2.2, h4, on_ridge h h2 h3] at this
  · rintro ⟨h1, h2, h3, rfl, -, ht⟩
    refine ⟨⟨h1, div_pos h3 (A_pos h h2.1)⟩, ?_⟩
    filter_upwards [(continuous_fst.tendsto (b, cc W b / W.A b)).eventually (ht.and ((open_R h).mem_nhds h2))] with q k1 k2 hne
    simp only [onPairs]
    rw [on_ridge h h2 h3]
    by_cases e : q.1 = b
    · have : q.2 ≠ cc W q.1 / W.A q.1 := fun e' => hne (Prod.ext e (by rw [e', e]))
      have := (below_ridge h k1.2 k2.2).2 this
      rw [e] at this ⊢; exact this
    · exact (below_ridge h k1.2 k2.2).1.trans_lt (k1.1 k1.2 e)

/-- A top has the slope 0. -/
lemma top_zero {b : ℝ} (ht : IsTopOf (curve W.L W.J) (R W) b) : gg W b = 0 := by
  have loc : IsLocalMax (curve W.L W.J) b := by
    filter_upwards [ht.2, (open_R h).mem_nhds ht.1] with y h1 h2 using h1 h2
  exact loc.hasDerivAt_eq_zero (ridge_facts h ht.1).2.1

/-- Where the slope falls through 0 on a step there is a peak, and where it rises there is no top. -/
lemma zero_kind {u v b : ℝ} (sub : Icc u v ⊆ R W) (hb : b ∈ Ioo u v) (z : gg W b = 0) : (StrictAntiOn (gg W) (Icc u v) → IsPeakOf (curve W.L W.J) (R W) b) ∧
    (StrictMonoOn (gg W) (Icc u v) → ¬IsTopOf (curve W.L W.J) (R W) b) := by
  have d : ∀ y ∈ Icc u v, HasDerivAt (curve W.L W.J) (gg W y) y := fun y hy => (ridge_facts h (sub hy)).2.1
  have mb : b ∈ Icc u v := ⟨hb.1.le, hb.2.le⟩
  constructor
  · intro anti
    refine ⟨sub mb, ?_⟩
    filter_upwards [Ioo_mem_nhds hb.1 hb.2] with y hy _ hne
    have my : y ∈ Icc u v := ⟨hy.1.le, hy.2.le⟩
    rcases lt_or_gt_of_ne hne with lt | lt
    · have m : StrictMonoOn (curve W.L W.J) (Icc y b) := by
        refine strictMonoOn_of_deriv_pos (convex_Icc _ _) (fun x hx => (d x ⟨my.1.trans hx.1, hx.2.trans mb.2⟩).continuousAt.continuousWithinAt) fun x hx => ?_
        rw [interior_Icc] at hx
        have mx : x ∈ Icc u v := ⟨my.1.trans hx.1.le, hx.2.le.trans mb.2⟩
        rw [(d x mx).deriv]; have := anti mx mb hx.2; linarith
      exact m ⟨le_rfl, lt.le⟩ ⟨lt.le, le_rfl⟩ lt
    · have m : StrictAntiOn (curve W.L W.J) (Icc b y) := by
        refine strictAntiOn_of_deriv_neg (convex_Icc _ _) (fun x hx => (d x ⟨mb.1.trans hx.1, hx.2.trans my.2⟩).continuousAt.continuousWithinAt) fun x hx => ?_
        rw [interior_Icc] at hx
        have mx : x ∈ Icc u v := ⟨mb.1.trans hx.1.le, hx.2.le.trans my.2⟩
        rw [(d x mx).deriv]; have := anti mb mx hx.1; linarith
      exact m ⟨le_rfl, lt.le⟩ ⟨lt.le, le_rfl⟩ lt
  · rintro mono ⟨-, top⟩
    obtain ⟨y, ⟨h1, h2⟩, h3⟩ := ((top.and (Ioo_mem_nhds hb.1 hb.2)).filter_mono nhdsWithin_le_nhds |>.and (self_mem_nhdsWithin (s := Ioi b))).exists
    have lt : b < y := h3
    have my : y ∈ Icc u v := ⟨h2.1.le, h2.2.le⟩
    have m : StrictMonoOn (curve W.L W.J) (Icc b y) := by
      refine strictMonoOn_of_deriv_pos (convex_Icc _ _) (fun x hx => (d x ⟨mb.1.trans hx.1, hx.2.trans my.2⟩).continuousAt.continuousWithinAt) fun x hx => ?_
      rw [interior_Icc] at hx
      have mx : x ∈ Icc u v := ⟨mb.1.trans hx.1.le, hx.2.le.trans my.2⟩
      rw [(d x mx).deriv]; have := mono mb mx hx.1; linarith
    have := m ⟨le_rfl, lt.le⟩ ⟨lt.le, le_rfl⟩ lt
    linarith [h1 (sub my)]

/-- What a step holds: on one of the third kind with different signs one zero, and on any other none. -/
lemma step_zeros {u v : ℝ} (huv : u < v) (inS : Ioo u v ⊆ S) :
    (OneWayStep W u v → 0 < gg W u → gg W v < 0 → StrictAntiOn (gg W) (Icc u v) ∧ ∃ z ∈ Ioo u v, Zero W S z ∧ ∀ y, Zero W S y → y ∈ Icc u v → y = z) ∧
    (OneWayStep W u v → gg W u < 0 → 0 < gg W v → StrictMonoOn (gg W) (Icc u v) ∧ ∃ z ∈ Ioo u v, Zero W S z ∧ ∀ y, Zero W S y → y ∈ Icc u v → y = z) ∧
    ((NoMember W u v ∨ NoZero W u v ∨ OneWayStep W u v) → ¬(OneWayStep W u v ∧ 0 < gg W u ∧ gg W v < 0) → ¬(OneWayStep W u v ∧ gg W u < 0 ∧ 0 < gg W v) → ∀ y, Zero W S y → y ∉ Icc u v) := by
  have mu : u ∈ Icc u v := ⟨le_rfl, huv.le⟩
  have mv : v ∈ Icc u v := ⟨huv.le, le_rfl⟩
  have one : ∀ (st : OneWayStep W u v), gg W u * gg W v < 0 → InjOn (gg W) (Icc u v) → ∃ z ∈ Ioo u v, Zero W S z ∧ ∀ y, Zero W S y → y ∈ Icc u v → y = z := fun st neg inj => by
    have c := step_cont h st.1
    have zin : (0:ℝ) ∈ uIcc (gg W u) (gg W v) := by
      rcases mul_neg_iff.mp neg with ⟨a, b⟩ | ⟨a, b⟩
      · rw [uIcc_of_ge (b.le.trans a.le)]; exact ⟨b.le, a.le⟩
      · rw [uIcc_of_le (a.le.trans b.le)]; exact ⟨a.le, b.le⟩
    rw [← uIcc_of_le huv.le] at c
    obtain ⟨z, hz, e⟩ := intermediate_value_uIcc c zin
    rw [uIcc_of_le huv.le] at hz
    have hz' : z ∈ Ioo u v := ⟨lt_of_le_of_ne hz.1 fun e' => st.2.2.1 (e' ▸ e), lt_of_le_of_ne hz.2 fun e' => st.2.2.2.1 (e' ▸ e)⟩
    exact ⟨z, hz', ⟨inS hz', st.1 hz, st.2.2.2.2 neg z hz, e⟩, fun y hy my => inj my hz (hy.2.2.2.trans e.symm)⟩
  refine ⟨fun st a b => ?_, fun st a b => ?_, fun kind n1 n2 y hy my => ?_⟩
  · have an : StrictAntiOn (gg W) (Icc u v) := (step_way h st).resolve_left fun m => by have := m mu mv huv; linarith
    exact ⟨an, one st (mul_neg_of_pos_of_neg a b) an.injOn⟩
  · have mo : StrictMonoOn (gg W) (Icc u v) := (step_way h st).resolve_right fun m => by have := m mu mv huv; linarith
    exact ⟨mo, one st (mul_neg_of_neg_of_pos a b) mo.injOn⟩
  · rcases kind with k | k | st
    · exact k y my ⟨hy.2.1, hy.2.2.1⟩
    · exact k y my hy.2.1 hy.2.2.2
    · have z := hy.2.2.2
      rcases step_way h st with m | m
      · have a := (m.monotoneOn mu my my.1).lt_of_ne fun e => st.2.2.1 (e.trans z)
        have b := (m.monotoneOn my mv my.2).lt_of_ne fun e => st.2.2.2.1 (e.symm.trans z)
        rw [z] at a b; exact n2 ⟨st, a, b⟩
      · have a := (m.antitoneOn mu my my.1).lt_of_ne fun e => st.2.2.1 (e.symm.trans z)
        have b := (m.antitoneOn my mv my.2).lt_of_ne fun e => st.2.2.2.1 (e.trans z)
        rw [z] at a b; exact n1 ⟨st, a, b⟩

/-- A point with both slopes 0, a member. -/
def Flat (W : Watched ι) (S : Set ℝ) (q : ℝ × ℝ) : Prop := q ∈ S ×ˢ Ioi 0 ∧ HasDerivAt (fun b => W.lik b q.2) 0 q.1 ∧ HasDerivAt (W.lik q.1) 0 q.2

/-- Such points are the zeros of the slope of the ridge at the members on it. -/
lemma flat_iff (hS : S ⊆ W.B) {b θ : ℝ} : Flat W S (b, θ) ↔ Zero W S b ∧ θ = cc W b / W.A b := by
  -- the two slopes at a member
  have slopes : ∀ {b θ : ℝ}, b ∈ W.B → 0 < θ → HasDerivAt (W.lik b) (W.Lc b (θ * W.A b) * W.A b) θ ∧
      HasDerivAt (fun b => W.lik b θ) (W.g b (θ * W.A b) + θ * (W.A b * W.M b) * W.Lc b (θ * W.A b)) b := fun {b θ} hb hθ => by
    have p := A_pos h hb
    have m : θ * W.A b ∈ W.J := pos_J (mul_pos hθ p)
    constructor
    · have := HasDerivAt.comp (h₂ := W.L b) (h := fun θ => θ * W.A b) θ (deriv_c (W := W) m).1 ((hasDerivAt_id θ).mul_const (W.A b))
      rw [one_mul] at this
      refine this.congr_of_eventuallyEq ?_
      filter_upwards [lt_mem_nhds hθ] with t ht using lik_eq h hb ht
    · have oBJ : IsOpen (W.B ×ˢ W.J) := h.op.prod isOpen_J
      have sm := L_smooth h
      have sm1 : ContDiffOn ℝ 1 (both W.L) (W.B ×ˢ W.J) := sm.of_le one_le_two
      have mem : (b, θ * W.A b) ∈ W.B ×ˢ W.J := ⟨hb, m⟩
      have k := HasFDerivAt.comp_hasDerivAt (l := both W.L) (f := fun b => (b, θ * W.A b)) b ((sm.contDiffAt (oBJ.mem_nhds mem)).differentiableAt two_ne_zero).hasFDerivAt
        ((hasDerivAt_id b).prodMk ((hasDeriv_A h hb).const_mul θ))
      have e1 : SolvedManyPeaksBend.inShape (both W.L) (b, θ * W.A b) = W.g b (θ * W.A b) := (SolvedManyPeaksBend.hasDeriv_inShape oBJ sm1 mem).unique (deriv_b h hb).1
      have e2 : SolvedManyPeaksBend.inRate (both W.L) (b, θ * W.A b) = W.Lc b (θ * W.A b) := (SolvedManyPeaksBend.hasDeriv_inRate oBJ sm1 mem).unique (deriv_c m).1
      refine (k.congr_of_eventuallyEq ?_).congr_deriv ?_
      · filter_upwards [h.op.mem_nhds hb] with b' hb' using lik_eq h hb' hθ
      · rw [show ((1:ℝ), θ * (W.A b * W.M b)) = (1, 0) + (θ * (W.A b * W.M b)) • ((0:ℝ), (1:ℝ)) by simp, map_add, map_smul, ← e1, ← e2, ← smul_eq_mul]; rfl
  constructor
  · rintro ⟨⟨hb, hθ⟩, k1, k2⟩
    have hB := hS hb
    have hθ : 0 < θ := hθ
    have p := A_pos h hB
    obtain ⟨s1, s2⟩ := slopes hB hθ
    have z1 : W.Lc b (θ * W.A b) = 0 := (mul_eq_zero.mp (s1.unique k2)).resolve_right p.ne'
    have z2 := s2.unique k1
    rw [z1, mul_zero, add_zero] at z2
    obtain ⟨r1, r2⟩ := root_best h hB (pos_J (mul_pos hθ p)) z1
    have r2 : θ * W.A b = cc W b := r2
    exact ⟨⟨hb, r1, r2 ▸ mul_pos hθ p, by unfold gg; rw [← r2]; exact z2⟩, by rw [← r2]; field_simp⟩
  · rintro ⟨⟨hb, hR, hc, hz⟩, rfl⟩
    have p := A_pos h hR.1
    have q := div_pos hc p
    obtain ⟨s1, s2⟩ := slopes hR.1 q
    have e : cc W b / W.A b * W.A b = cc W b := div_mul_cancel₀ _ p.ne'
    rw [e] at s1 s2
    have z : W.Lc b (cc W b) = 0 := (ridge_facts h hR).1
    rw [z] at s1 s2
    exact ⟨⟨hb, q⟩, s2.congr_deriv (by rw [show W.g b (cc W b) = 0 from hz]; ring), s1.congr_deriv (zero_mul _)⟩

variable {e : ℕ → ℝ} {n : ℕ} (hn : 0 < n) (order : ∀ i < n, e i < e (i + 1)) (oS : IsOpen S) (hS : S ⊆ W.B) (inS : Ioo (e 0) (e n) ⊆ S) (ends : ∀ b, Zero W S b → e 0 ≤ b ∧ b ≤ e n)
  (kinds : ∀ i < n, NoMember W (e i) (e (i + 1)) ∨ NoZero W (e i) (e (i + 1)) ∨ OneWayStep W (e i) (e (i + 1)))
include hn order oS hS inS ends kinds

/-- **Theorem 5** of counting_peaks.rst. The stretch from `e 0` to `e n` holds every zero of the slope at a member, and is cut into steps, each of one of the three kinds. The peaks of the likelihood are as many as the steps of the third kind with
`g > 0` at the left end and `g < 0` at the right; there are no other tops; and the points with both slopes 0 that are no peaks are as many as the steps with the signs the other way round. -/
theorem peaks_by_steps :
    {q | IsPeakOf (onPairs W) (S ×ˢ Ioi 0) q}.encard = {i | i < n ∧ OneWayStep W (e i) (e (i + 1)) ∧ 0 < gg W (e i) ∧ gg W (e (i + 1)) < 0}.encard ∧
    (∀ q, IsTopOf (onPairs W) (S ×ˢ Ioi 0) q → IsPeakOf (onPairs W) (S ×ˢ Ioi 0) q) ∧
    {q | Flat W S q ∧ ¬IsPeakOf (onPairs W) (S ×ˢ Ioi 0) q}.encard = {i | i < n ∧ OneWayStep W (e i) (e (i + 1)) ∧ gg W (e i) < 0 ∧ 0 < gg W (e (i + 1))}.encard := by
  classical
  set P : ℕ → Prop := fun i => OneWayStep W (e i) (e (i + 1)) ∧ 0 < gg W (e i) ∧ gg W (e (i + 1)) < 0
  set Q : ℕ → Prop := fun i => OneWayStep W (e i) (e (i + 1)) ∧ gg W (e i) < 0 ∧ 0 < gg W (e (i + 1))
  have up : ∀ i j, i ≤ j → j ≤ n → e i ≤ e j := fun i j hij => by
    induction j, hij using Nat.le_induction with
    | base => exact fun _ => le_rfl
    | succ j _ ih => exact fun hj => (ih (by omega)).trans (order j (by omega)).le
  have inner : ∀ i < n, Ioo (e i) (e (i + 1)) ⊆ S := fun i hi => (Ioo_subset_Ioo (up 0 i (Nat.zero_le _) hi.le) (up (i + 1) n hi le_rfl)).trans inS
  -- on a step with a falling slope the zero is a peak of the ridge, on one with a rising one it is no top
  have fall : ∀ i < n, P i → ∃ z ∈ Ioo (e i) (e (i + 1)), Zero W S z ∧ IsPeakOf (curve W.L W.J) (R W) z ∧ ∀ y, Zero W S y → y ∈ Icc (e i) (e (i + 1)) → y = z := fun i hi hP => by
    obtain ⟨an, z, hz, zz, uniq⟩ := (step_zeros h (order i hi) (inner i hi)).1 hP.1 hP.2.1 hP.2.2
    exact ⟨z, hz, zz, (zero_kind h hP.1.1 hz zz.2.2.2).1 an, uniq⟩
  have rise : ∀ i < n, Q i → ∃ z ∈ Ioo (e i) (e (i + 1)), Zero W S z ∧ ¬IsTopOf (curve W.L W.J) (R W) z ∧ ∀ y, Zero W S y → y ∈ Icc (e i) (e (i + 1)) → y = z := fun i hi hQ => by
    obtain ⟨mo, z, hz, zz, uniq⟩ := (step_zeros h (order i hi) (inner i hi)).2.1 hQ.1 hQ.2.1 hQ.2.2
    exact ⟨z, hz, zz, (zero_kind h hQ.1.1 hz zz.2.2.2).2 mo, uniq⟩
  have none : ∀ i < n, ¬P i → ¬Q i → ∀ y, Zero W S y → y ∉ Icc (e i) (e (i + 1)) := fun i hi a b => (step_zeros h (order i hi) (inner i hi)).2.2 (kinds i hi) a b
  have topPeak : ∀ b, Zero W S b → IsTopOf (curve W.L W.J) (R W) b → IsPeakOf (curve W.L W.J) (R W) b := fun b hb ht => by
    obtain ⟨i, hi, hbi⟩ := locate hn order (ends b hb)
    by_cases hP : P i
    · obtain ⟨z, -, -, pk, uniq⟩ := fall i hi hP
      rw [uniq b hb hbi]; exact pk
    · by_cases hQ : Q i
      · obtain ⟨z, -, -, nt, uniq⟩ := rise i hi hQ
        rw [uniq b hb hbi] at ht; exact absurd ht nt
      · exact absurd hbi (none i hi hP hQ b hb)
  have inj : ∀ Z : Set ℝ, InjOn (fun b => (b, cc W b / W.A b)) Z := fun Z x _ y _ hxy => congrArg Prod.fst hxy
  refine ⟨?_, ?_, ?_⟩
  · have im : {q | IsPeakOf (onPairs W) (S ×ˢ Ioi 0) q} = (fun b => (b, cc W b / W.A b)) '' {b | Zero W S b ∧ IsPeakOf (curve W.L W.J) (R W) b} := by
      ext ⟨b, θ⟩
      constructor
      · intro hq
        obtain ⟨h1, h2, h3, h4, h5⟩ := (peak_iff h oS hS).mp hq
        exact ⟨b, ⟨⟨h1, h2, h3, top_zero h h5.isTop⟩, h5⟩, by rw [h4]⟩
      · rintro ⟨b', ⟨z, pk⟩, e'⟩
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj e'
        exact (peak_iff h oS hS).mpr ⟨z.1, z.2.1, z.2.2.1, rfl, pk⟩
    rw [im, (inj _).encard_image]
    refine count_steps hn order (fun b hb => ends b hb.1) (fun i hi hP => ?_) fun i hi hP y hy my => ?_
    · obtain ⟨z, hz, zz, pk, uniq⟩ := fall i hi hP
      exact ⟨z, hz, ⟨zz, pk⟩, fun y hy my => uniq y hy.1 my⟩
    · by_cases hQ : Q i
      · obtain ⟨z, -, -, nt, uniq⟩ := rise i hi hQ
        rw [uniq y hy.1 my] at hy; exact nt hy.2.isTop
      · exact none i hi hP hQ y hy.1 my
  · rintro ⟨b, θ⟩ ht
    obtain ⟨h1, h2, h3, h4, h5⟩ := (top_iff h oS hS).mp ht
    exact (peak_iff h oS hS).mpr ⟨h1, h2, h3, h4, topPeak b ⟨h1, h2, h3, top_zero h h5⟩ h5⟩
  · have im : {q | Flat W S q ∧ ¬IsPeakOf (onPairs W) (S ×ˢ Ioi 0) q} = (fun b => (b, cc W b / W.A b)) '' {b | Zero W S b ∧ ¬IsPeakOf (curve W.L W.J) (R W) b} := by
      ext ⟨b, θ⟩
      constructor
      · rintro ⟨hq, np⟩
        obtain ⟨z, rfl⟩ := (flat_iff h hS).mp hq
        exact ⟨b, ⟨z, fun pk => np ((peak_iff h oS hS).mpr ⟨z.1, z.2.1, z.2.2.1, rfl, pk⟩)⟩, rfl⟩
      · rintro ⟨b', ⟨z, np⟩, e'⟩
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj e'
        exact ⟨(flat_iff h hS).mpr ⟨z, rfl⟩, fun pk => np ((peak_iff h oS hS).mp pk).2.2.2.2⟩
    rw [im, (inj _).encard_image]
    refine count_steps hn order (fun b hb => ends b hb.1) (fun i hi hQ => ?_) fun i hi hQ y hy my => ?_
    · obtain ⟨z, hz, zz, nt, uniq⟩ := rise i hi hQ
      exact ⟨z, hz, ⟨zz, fun pk => nt pk.isTop⟩, fun y hy my => uniq y hy.1 my⟩
    · by_cases hP : P i
      · obtain ⟨z, -, -, pk, uniq⟩ := fall i hi hP
        rw [uniq y hy.1 my] at hy; exact hy.2 pk
      · exact none i hi hP hQ y hy.1 my

end Surpyval.CountingPeaksSteps

#print axioms Surpyval.CountingPeaksSteps.peaks_by_steps
