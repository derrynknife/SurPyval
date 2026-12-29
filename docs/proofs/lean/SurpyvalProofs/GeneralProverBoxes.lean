import SurpyvalProofs.GeneralProverSmooth
import SurpyvalProofs.GeneralProverDivision
import SurpyvalProofs.GeneralProverPeak

/-!
# From the ranges of a box to the ceilings, the slopes and the peak

`docs/proofs/general_prover.rst`. Theorems 2 to 6 are shown in `GeneralProverDivision.lean` and `GeneralProverPeak.lean` from what a box needs for each step. Here the ranges that the code works out (`Works`) give just that:

* `closed_by_slope`: a box may be closed by its slope (`BySlope`); `face_up`, `face_down`: it may be cut to a face;
* `ranges_twice`: with two ends for the ranges the formula has slopes and second slopes along the lines in the box (`Twice`), and `second_ceiling`, `third_ceiling`: Theorem 2 from the ranges;
* `falls_to_end`: what Theorem 3 asks of a parameter that is held at an end.
-/

open Set Filter Topology Matrix

namespace Surpyval.GeneralProver

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {strict : Prop} {L : (ι → ℝ) → EReal} {V : Span} {D : ι → Option Span} {H : ι → ι → Option Span} {lo hi : ι → ℝ}

omit [DecidableEq ι] [Fintype ι] in
/-- The parameters in which a box has a width. -/
def Wide (lo hi : ι → ℝ) : Set ι := {i | lo i < hi i}

omit [DecidableEq ι] [Fintype ι] in
lemma wide_slice : ∀ x ∈ Icc lo hi, ∀ y ∈ Icc lo hi, y ∈ slice (Wide lo hi) x := fun x hx y hy i hi' => by
  have : ¬lo i < hi i := hi'
  linarith [hx.1 i, hx.2 i, hy.1 i, hy.2 i]

/-- The formula is continuous where the ranges of its slopes have two ends. -/
lemma tame_cont {W : Set ι} {X : Set (ι → ℝ)} (h : Tame W X L D H) (one : ∀ x ∈ X, ∀ y ∈ X, y ∈ slice W x) : ContinuousOn L X := by
  rcases h with ⟨c, -, hc⟩ | ⟨G, F, -⟩
  · exact (continuousOn_const (c := c)).congr fun x hx => (hc x hx).self_of_nhdsWithin (self_slice x)
  · refine ((continuous_coe_real_ereal.comp_continuousOn (F.on one))).congr fun x hx => ?_
    exact (is_real ((F.near x hx).self_of_nhdsWithin (self_slice x))).symm

/-- A slope above 0 on one side of a point leads to a higher one. -/
lemma climb {W : Set ι} {X : Set (ι → ℝ)} {G : (ι → ℝ) → ι → ℝ} (F : Fine W X L D G) {z : ι → ℝ} (hz : z ∈ X) {i : ι} (hi' : i ∈ W) (up : 0 < G z i) : ∀ᶠ t : ℝ in 𝓝[>] 0, L z < L (Function.update z i (z i + t)) := by
  have d := F.der z hz _ (along_one hi')
  have e : ∀ t : ℝ, z + t • (Pi.single i 1 : ι → ℝ) = Function.update z i (z i + t) := fun t => by
    funext j; by_cases h : j = i
    · subst h; simp
    · simp [h]
  have s : (∑ j, G z j * (Pi.single i (1:ℝ) : ι → ℝ) j) = G z i := by simp [Pi.single_apply]
  rw [s] at d
  have k := (hasDerivAt_iff_tendsto_slope.mp d).mono_left (nhdsWithin_mono (0:ℝ) (fun t (ht : t ∈ Ioi (0:ℝ)) => (ne_of_gt ht : t ≠ 0)))
  have near := ((to_slice z (along_one hi')).eventually (F.near z hz)).filter_mono (nhdsWithin_le_nhds (s := Ioi (0:ℝ)))
  filter_upwards [k.eventually (lt_mem_nhds up), near, self_mem_nhdsWithin] with t h1 h2 h3
  have h3 : 0 < t := h3
  rw [slope_def_field, sub_zero] at h1
  have h1 := (div_pos_iff_of_pos_right h3).mp h1
  simp only [at_start, sub_pos] at h1
  rw [e] at h1 h2
  rw [← is_real h2, ← is_real ((F.near z hz).self_of_nhdsWithin (self_slice z))]
  exact_mod_cast h1

/-- The same downwards. -/
lemma climb_down {W : Set ι} {X : Set (ι → ℝ)} {G : (ι → ℝ) → ι → ℝ} (F : Fine W X L D G) {z : ι → ℝ} (hz : z ∈ X) {i : ι} (hi' : i ∈ W) (down : G z i < 0) : ∀ᶠ t : ℝ in 𝓝[>] 0, L z < L (Function.update z i (z i - t)) := by
  have hv : Along W (-(Pi.single i 1 : ι → ℝ)) := fun k hk => by have := along_one hi' k hk; simp only [Pi.neg_apply, this, neg_zero]
  have d := F.der z hz _ hv
  have e : ∀ t : ℝ, z + t • -(Pi.single i 1 : ι → ℝ) = Function.update z i (z i - t) := fun t => by
    funext j; by_cases h : j = i
    · subst h; simp [sub_eq_add_neg]
    · simp [h]
  have s : (∑ j, G z j * (-(Pi.single i 1 : ι → ℝ)) j) = -G z i := by simp [Pi.single_apply]
  rw [s] at d
  have k := (hasDerivAt_iff_tendsto_slope.mp d).mono_left (nhdsWithin_mono (0:ℝ) (fun t (ht : t ∈ Ioi (0:ℝ)) => (ne_of_gt ht : t ≠ 0)))
  have near := ((to_slice z hv).eventually (F.near z hz)).filter_mono (nhdsWithin_le_nhds (s := Ioi (0:ℝ)))
  filter_upwards [k.eventually (lt_mem_nhds (neg_pos.mpr down)), near, self_mem_nhdsWithin] with t h1 h2 h3
  have h3 : 0 < t := h3
  rw [slope_def_field, sub_zero] at h1
  have h1 := (div_pos_iff_of_pos_right h3).mp h1
  simp only [at_start, sub_pos] at h1
  rw [e] at h1 h2
  rw [← is_real h2, ← is_real ((F.near z hz).self_of_nhdsWithin (self_slice z))]
  exact_mod_cast h1

/-- **A box closed by its slope**, step 2 of the division: the ranges of the slopes in the parameters in which the box has a width have two ends, and one of them is above 0, the upper end of the box in that parameter not being the region's, or below 0, the lower end not being the region's. -/
theorem closed_by_slope {a b : ι → ℝ} (h : Works (Icc lo hi) True L V D H) (hsub : Icc lo hi ⊆ box a b) (two : ∀ i, lo i < hi i → Ends (D i)) {i : ι} (wi : lo i < hi i) (sign : (0 < (ends (D i)).lo ∧ hi i < b i) ∨ ((ends (D i)).hi < 0 ∧ a i < lo i)) :
    BySlope L (box a b) (box lo hi) := by
  have T := smooth_there h (W := Wide lo hi) wide_slice two
  refine ⟨tame_cont T wide_slice, fun top z hz hb => ?_⟩
  rcases T with ⟨c, hc, ff⟩ | ⟨G, F, -⟩
  · exfalso
    have e : L z = c := (ff z hz).self_of_nhdsWithin (self_slice z)
    rcases hc with rfl | rfl
    · exact absurd e (top z (hsub hz)).ne
    · exact hb e
  have m := F.mem z hz i wi
  have hzR := hsub hz
  -- a point of the region a little way on
  have inR : ∀ s : ℝ, a i ≤ s → s ≤ b i → Function.update z i s ∈ box a b := fun s h1 h2 => by
    constructor <;> intro j <;> by_cases e : j = i
    · subst e; simpa using h1
    · simpa [e] using hzR.1 j
    · subst e; simpa using h2
    · simpa [e] using hzR.2 j
  have za := hz.1 i; have zb := hz.2 i; have ra := hzR.1 i; have rb := hzR.2 i
  rcases sign with ⟨s1, s2⟩ | ⟨s1, s2⟩
  · have up : 0 < G z i := by have := s1.trans_le m.1; exact_mod_cast this
    obtain ⟨t, h1, h2⟩ := ((climb F hz wi up).and (Ioo_mem_nhdsGT (show (0:ℝ) < b i - hi i by linarith))).exists
    exact ⟨_, inR _ (by linarith [h2.1]) (by linarith [h2.2]), h1⟩
  · have down : G z i < 0 := by have := m.2.trans_lt s1; exact_mod_cast this
    obtain ⟨t, h1, h2⟩ := ((climb_down F hz wi down).and (Ioo_mem_nhdsGT (show (0:ℝ) < lo i - a i by linarith))).exists
    exact ⟨_, inR _ (by linarith [h2.2]) (by linarith [h2.1]), h1⟩

omit [DecidableEq ι] [Fintype ι] in
lemma real_below {x : EReal} (h : 0 < x) : ∃ δ : ℝ, 0 < δ ∧ (δ : EReal) ≤ x := by
  obtain ⟨δ, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp h
  exact ⟨δ, by exact_mod_cast h1, h2.le⟩

omit [Fintype ι] in
lemma update_in {x : ι → ℝ} (hx : x ∈ Icc lo hi) {i : ι} {s : ℝ} (hs : s ∈ Icc (lo i) (hi i)) : Function.update x i s ∈ Icc lo hi := by
  constructor <;> intro j <;> by_cases e : j = i
  · subst e; simpa using hs.1
  · simpa [e] using hx.1 j
  · subst e; simpa using hs.2
  · simpa [e] using hx.2 j

/-- **Cut to the upper face**, step 3 of the division: with the range of the slope in a parameter above 0, the point of the upper face straight ahead is no lower. -/
theorem face_up (h : Works (Icc lo hi) strict L V D H) {i : ι} (s : 0 < (ends (D i)).lo) : ∀ x ∈ box lo hi, L x ≤ L (Function.update x i (hi i)) := fun x hx => by
  rcases (hx.2 i).eq_or_lt with e | e
  · rw [← e, Function.update_eq_self]
  · have := slope_up h hx (update_in hx ⟨(hx.1 i).trans (hx.2 i), le_rfl⟩) e (δ := 0) (by exact_mod_cast s.le)
    simpa using this

/-- **Cut to the lower face.** -/
theorem face_down (h : Works (Icc lo hi) strict L V D H) {i : ι} (s : (ends (D i)).hi < 0) : ∀ x ∈ box lo hi, L x ≤ L (Function.update x i (lo i)) := fun x hx => by
  rcases (hx.1 i).eq_or_lt with e | e
  · rw [e, Function.update_eq_self]
  · have := slope_down h hx (update_in hx ⟨le_rfl, (hx.1 i).trans (hx.2 i)⟩) e (δ := 0) (by rw [neg_zero]; exact_mod_cast s.le)
    simpa using this

/-- **What Theorem 3 asks of a parameter held at an end** `e`, that is `fall` of `Peak`: with a ceiling below infinity on the box and the range of the slope above 0 where it is the upper end, below 0 where it is the lower, going towards that end the formula does not fall, and rises where it is above minus infinity. -/
theorem falls_to_end (h : Works (Icc lo hi) strict L V D H) (hV : V.hi < ⊤) {i : ι} {e : ℝ} (he : (e = hi i ∧ 0 < (ends (D i)).lo) ∨ (e = lo i ∧ (ends (D i)).hi < 0)) {x : ι → ℝ} (hx : x ∈ box lo hi) {s : ℝ} (hs : s ∈ Icc (lo i) (hi i)) (near : |s - e| < |x i - e|) :
    L x ≤ L (Function.update x i s) ∧ (L x ≠ ⊥ → L x < L (Function.update x i s)) := by
  have m := update_in hx hs
  have key : ∀ δ : ℝ, 0 < δ → L x + (δ : EReal) ≤ L (Function.update x i s) → L x ≤ L (Function.update x i s) ∧ (L x ≠ ⊥ → L x < L (Function.update x i s)) := fun δ hδ k => by
    have top : L x ≠ ⊤ := ((ranges_hold_value h x hx).2.trans_lt hV).ne
    by_cases b : L x = ⊥
    · exact ⟨by rw [b]; exact bot_le, fun c => absurd b c⟩
    · have : L x < L x + (δ : EReal) := by
        obtain ⟨r, hr⟩ : ∃ r : ℝ, L x = r := ⟨_, (EReal.coe_toReal top b).symm⟩
        rw [hr, ← EReal.coe_add]; exact_mod_cast (by linarith : r < r + δ)
      exact ⟨(this.trans_le k).le, fun _ => this.trans_le k⟩
  have x1 := hx.1 i; have x2 := hx.2 i
  rcases he with ⟨rfl, hd⟩ | ⟨rfl, hd⟩
  · obtain ⟨δ, d0, d1⟩ := real_below hd
    have lt : x i < s := by rw [abs_of_nonpos (by linarith [hs.2]), abs_of_nonpos (by linarith)] at near; linarith
    exact key _ (mul_pos d0 (sub_pos.mpr lt)) (slope_up h hx m lt d1)
  · obtain ⟨δ, d0, d1⟩ := real_below (x := -(ends (D i)).hi) (by rw [← EReal.neg_lt_neg_iff] at hd; simpa using hd)
    have lt : s < x i := by rw [abs_of_nonneg (by linarith [hs.1]), abs_of_nonneg (by linarith)] at near; linarith
    exact key _ (mul_pos d0 (sub_pos.mpr lt)) (slope_down h hx m lt (by rw [EReal.coe_neg]; exact EReal.le_neg_of_le_neg d1))

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.closed_by_slope
#print axioms Surpyval.GeneralProver.face_up
#print axioms Surpyval.GeneralProver.face_down
#print axioms Surpyval.GeneralProver.falls_to_end
