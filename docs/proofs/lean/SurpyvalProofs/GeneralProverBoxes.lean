import SurpyvalProofs.GeneralProverSmooth
import SurpyvalProofs.GeneralProverDivision
import SurpyvalProofs.GeneralProverPeak

/-!
# From the ranges of a box to the ceilings, the slopes and the peak

`docs/proofs/general_prover.rst`. Theorems 2 to 6 are shown in `GeneralProverDivision.lean` and `GeneralProverPeak.lean` from what a box needs for each step. Here the ranges that the code works out (`Works`) give just that:

* `closed_by_slope`: a box may be closed by its slope (`BySlope`); `face_up`, `face_down`: it may be cut to a face;
* `ranges_twice`: with two ends for the ranges the formula has slopes and second slopes along the lines in the box (`Twice`), and `second_ceiling`, `third_ceiling`: Theorem 2 from the ranges;
* `slopes_cut`: the ranges of the slopes cut by those of the second derivatives, and `closed_by_slope`, `second_ceiling`, `face_up_cut`, `face_down_cut` with them;
* `falls_to_end`: what Theorem 3 asks of a parameter that is held at an end.
-/

open Set Filter Topology Matrix

namespace Surpyval.GeneralProver

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {strict turn : Prop} {L : (ι → ℝ) → EReal} {V : Span} {D : ι → Option Span} {H : ι → ι → Option Span} {lo hi : ι → ℝ}

omit [DecidableEq ι] [Fintype ι] in
/-- The parameters in which a box has a width. -/
def Wide (lo hi : ι → ℝ) : Set ι := {i | lo i < hi i}

omit [DecidableEq ι] [Fintype ι] in
lemma wide_slice : ∀ x ∈ Icc lo hi, ∀ y ∈ Icc lo hi, y ∈ slice (Wide lo hi) x := fun x hx y hy i hi' => by
  have : ¬lo i < hi i := hi'
  linarith [hx.1 i, hx.2 i, hy.1 i, hy.2 i]

/-- The formula is continuous where the ranges of its slopes have two ends. -/
lemma tame_cont {W : Set ι} {X : Set (ι → ℝ)} (h : Tame turn W X L D H) (one : ∀ x ∈ X, ∀ y ∈ X, y ∈ slice W x) : ContinuousOn L X := by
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

/-- On the box the formula is the same infinity throughout, or has slopes that the ranges `C` hold. -/
def Sloped (L : (ι → ℝ) → EReal) (C : ι → Option Span) (lo hi : ι → ℝ) : Prop := Same (Wide lo hi) (Icc lo hi) L ∨ ∃ G, Fine (Wide lo hi) (Icc lo hi) L C G

/-- So it is with the ranges of a box, where those in the parameters in which it has a width have two ends. -/
theorem slopes_from_ranges (h : Works (Icc lo hi) True turn L V D H) (two : ∀ i, lo i < hi i → Ends (D i)) : Sloped L D lo hi := by
  rcases smooth_there h (W := Wide lo hi) wide_slice two with a | ⟨G, F, -⟩
  · exact Or.inl a
  · exact Or.inr ⟨G, F⟩

lemma sloped_cont (h : Sloped L D lo hi) : ContinuousOn L (Icc lo hi) := by
  rcases h with ⟨c, -, hc⟩ | ⟨G, F⟩
  · exact (continuousOn_const (c := c)).congr fun x hx => (hc x hx).self_of_nhdsWithin (self_slice x)
  · refine ((continuous_coe_real_ereal.comp_continuousOn (F.on wide_slice))).congr fun x hx => ?_
    exact (is_real ((F.near x hx).self_of_nhdsWithin (self_slice x))).symm

/-- **A box closed by its slope**, step 2 of the division: the formula is smooth on the box (`slopes_from_ranges`, or `slopes_cut`), and one of the ranges of its slopes in the parameters in which the box has a width is above 0, the upper end of the box in that parameter not being the region's, or below 0, the lower end not being the region's. -/
theorem closed_by_slope {a b : ι → ℝ} (T : Sloped L D lo hi) (hsub : Icc lo hi ⊆ box a b) {i : ι} (wi : lo i < hi i) (sign : (0 < (ends (D i)).lo ∧ hi i < b i) ∨ ((ends (D i)).hi < 0 ∧ a i < lo i)) :
    BySlope L (box a b) (box lo hi) := by
  refine ⟨sloped_cont T, fun top z hz hb => ?_⟩
  rcases T with ⟨c, hc, ff⟩ | ⟨G, F⟩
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
theorem face_up (h : Works (Icc lo hi) strict turn L V D H) {i : ι} (s : 0 < (ends (D i)).lo) : ∀ x ∈ box lo hi, L x ≤ L (Function.update x i (hi i)) := fun x hx => by
  rcases (hx.2 i).eq_or_lt with e | e
  · rw [← e, Function.update_eq_self]
  · have := slope_up h hx (update_in hx ⟨(hx.1 i).trans (hx.2 i), le_rfl⟩) e (δ := 0) (by exact_mod_cast s.le)
    simpa using this

/-- **Cut to the lower face.** -/
theorem face_down (h : Works (Icc lo hi) strict turn L V D H) {i : ι} (s : (ends (D i)).hi < 0) : ∀ x ∈ box lo hi, L x ≤ L (Function.update x i (lo i)) := fun x hx => by
  rcases (hx.1 i).eq_or_lt with e | e
  · rw [e, Function.update_eq_self]
  · have := slope_down h hx (update_in hx ⟨le_rfl, (hx.1 i).trans (hx.2 i)⟩) e (δ := 0) (by rw [neg_zero]; exact_mod_cast s.le)
    simpa using this

/-- **What Theorem 3 asks of a parameter held at an end** `e`, that is `fall` of `Peak`: with a ceiling below infinity on the box and the range of the slope above 0 where it is the upper end, below 0 where it is the lower, going towards that end the formula does not fall, and rises where it is above minus infinity. -/
theorem falls_to_end (h : Works (Icc lo hi) strict turn L V D H) (hV : V.hi < ⊤) {i : ι} {e : ℝ} (he : (e = hi i ∧ 0 < (ends (D i)).lo) ∨ (e = lo i ∧ (ends (D i)).hi < 0)) {x : ι → ℝ} (hx : x ∈ box lo hi) {s : ℝ} (hs : s ∈ Icc (lo i) (hi i)) (near : |s - e| < |x i - e|) :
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

/-! ## Theorem 2 from the ranges -/

omit [DecidableEq ι] in
/-- With slopes that have slopes along the lines in a convex set, they are those that Theorems 2 and 3 use. -/
lemma fine_twice {W : Set ι} {X : Set (ι → ℝ)} (hX : Convex ℝ X) (one : ∀ x ∈ X, ∀ y ∈ X, y ∈ slice W x) {G : (ι → ℝ) → ι → ℝ} {K : (ι → ℝ) → ι → ι → ℝ} (F : Fine W X L D G) (m : Fine₂ W X H G K) :
    Twice (fun x => (L x).toReal) G (fun x => Matrix.of (K x)) X := by
  have al : ∀ x ∈ X, ∀ y ∈ X, Along W (y - x) := fun x hx y hy i hi => by simp [one x hx y hy i hi]
  have shift : ∀ (x v : ι → ℝ) (t s : ℝ), x + (t + s) • v = (x + t • v) + s • v := fun x v t s => by module
  refine ⟨hX, fun x hx y hy t ht => ?_, fun x hx y hy t ht => ?_⟩
  · have p := on_way hX hx hy ht
    have d := F.der _ p _ (al x hx y hy)
    have k : HasDerivAt (fun s : ℝ => (L (x + s • (y - x))).toReal) (∑ i, G (x + t • (y - x)) i * (y - x) i) t := by
      have c := HasDerivAt.comp_sub_const (x := t) t (f := fun s : ℝ => (L (x + t • (y - x) + s • (y - x))).toReal) (by rw [sub_self]; exact d)
      refine c.congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)
      simp only; rw [← shift, add_sub_cancel]
    exact k.hasDerivWithinAt
  · have p := on_way hX hx hy ht
    have each : ∀ i, HasDerivWithinAt (fun s : ℝ => G (x + s • (y - x)) i * (y - x) i) ((∑ j, K (x + t • (y - x)) i j * (y - x) j) * (y - x) i) (Icc 0 1) t := fun i => by
      by_cases hi : i ∈ W
      · refine HasDerivWithinAt.mul_const ?_ _
        have d := m.der _ p _ (al x hx y hy) i hi
        have d' : HasDerivWithinAt (fun s : ℝ => G (x + t • (y - x) + s • (y - x)) i) (∑ j, K (x + t • (y - x)) i j * (y - x) j) {s | x + t • (y - x) + s • (y - x) ∈ X} (t - t) := by rw [sub_self]; exact d
        have c := d'.scomp_of_eq (h := fun s : ℝ => s - t) (h' := 1) (s := Icc 0 1) t ((hasDerivWithinAt_id t _).sub_const t) (fun s hs => by change _ ∈ X; rw [← shift, add_sub_cancel]; exact on_way hX hx hy hs) rfl
        rw [one_smul] at c
        refine c.congr (fun s _ => ?_) ?_ <;> simp only [Function.comp] <;> rw [← shift, add_sub_cancel]
      · have z : (y - x) i = 0 := al x hx y hy i hi
        simp only [z, mul_zero]; exact hasDerivWithinAt_const _ _ _
    have sum := HasDerivWithinAt.fun_sum (u := Finset.univ) fun i _ => each i
    refine sum.congr_deriv ?_
    simp only [dotProduct, mulVec, Matrix.of_apply]
    exact Finset.sum_congr rfl fun i _ => mul_comm _ _

/-- **Theorem 2, the second ceiling, from the ranges**: `D i` within `d i` in size for the parameters in which the box has a width, and `r i` the half widths about `c`. -/
theorem second_ceiling (T : Sloped L D lo hi) {c r d : ι → ℝ} (hc : c ∈ Icc lo hi) (hr : ∀ x ∈ Icc lo hi, ∀ i, |x i - c i| ≤ r i) (hd : ∀ i, lo i < hi i → ((-(d i) : ℝ) : EReal) ≤ (ends (D i)).lo ∧ (ends (D i)).hi ≤ (d i : EReal)) (d0 : ∀ i, 0 ≤ d i) {x : ι → ℝ} (hx : x ∈ Icc lo hi) :
    L x ≤ L c + ((∑ i, r i * d i : ℝ) : EReal) := by
  rcases T with ⟨a, ha, ff⟩ | ⟨G, F⟩
  · have e : ∀ x ∈ Icc lo hi, L x = a := fun x hx => (ff x hx).self_of_nhdsWithin (self_slice x)
    rw [e x hx, e c hc]
    rcases ha with rfl | rfl
    · rw [EReal.top_add_coe]
    · exact bot_le
  · have real : ∀ x ∈ Icc lo hi, L x = ((L x).toReal : EReal) := fun x hx => (is_real ((F.near x hx).self_of_nhdsWithin (self_slice x))).symm
    -- the slopes in the parameters without a width put to 0
    classical
    set g : (ι → ℝ) → ι → ℝ := fun x i => if lo i < hi i then G x i else 0 with hg
    have dir : ∀ x ∈ Icc lo hi, ∀ y ∈ Icc lo hi, ∀ z, ∑ i, G z i * (y - x) i = g z ⬝ᵥ (y - x) := fun x hx y hy z => Finset.sum_congr rfl fun i _ => by
      by_cases w : lo i < hi i
      · simp [hg, w]
      · have : (y - x) i = 0 := by have := wide_slice x hx y hy i w; simp [this]
        rw [this, mul_zero, mul_zero]
    have line : ∀ x ∈ Icc lo hi, ∀ y ∈ Icc lo hi, ∀ t ∈ Icc (0:ℝ) 1, HasDerivWithinAt (fun t : ℝ => (L (x + t • (y - x))).toReal) (g (x + t • (y - x)) ⬝ᵥ (y - x)) (Icc 0 1) t := fun x hx y hy t ht => by
      have p := on_way (convex_Icc lo hi) hx hy ht
      have dd := F.der _ p (y - x) fun i hi' => by simp [wide_slice x hx y hy i hi']
      rw [dir x hx y hy] at dd
      have k := HasDerivAt.comp_sub_const (x := t) t (f := fun s : ℝ => (L (x + t • (y - x) + s • (y - x))).toReal) (by rw [sub_self]; exact dd)
      refine (k.congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)).hasDerivWithinAt
      simp only
      have : x + t • (y - x) + (s - t) • (y - x) = x + s • (y - x) := by module
      rw [this]
    have := slope_ceiling (f := fun x => (L x).toReal) (g := g) (convex_Icc lo hi) line hc hr (D := d) (fun x hx i => by
      by_cases w : lo i < hi i
      · have m := F.mem x hx i w
        rw [show g x i = G x i by simp [hg, w], abs_le]
        exact ⟨by exact_mod_cast (hd i w).1.trans m.1, by exact_mod_cast m.2.trans (hd i w).2⟩
      · rw [show g x i = 0 by simp [hg, w], abs_zero]; exact d0 i) hx
    rw [real x hx, real c hc, ← EReal.coe_add]; exact_mod_cast this

/-- The slope at a point is in the range that the code works out for the box of that one point, if that has two ends. -/
lemma slope_at_point {W : Set ι} {X : Set (ι → ℝ)} {G : (ι → ℝ) → ι → ℝ} (F : Fine W X L D G) {p : ι → ℝ} (hp : p ∈ X) {i : ι} (hi' : i ∈ W) {V' : Span} {D' : ι → Option Span} {H' : ι → ι → Option Span} (h : Works {p} True turn L V' D' H') (two : Ends (D' i)) : (ends (D' i)).has (G p i) := by
  have T := smooth_there h (W := {i}) (fun x hx y hy j _ => by rw [mem_singleton_iff.mp hx, mem_singleton_iff.mp hy]) fun j hj => by rw [mem_singleton_iff.mp hj]; exact two
  rcases T with ⟨c, hc, ff⟩ | ⟨G', F', -⟩
  · have e := (ff p rfl).self_of_nhdsWithin (self_slice p)
    have r := (F.near p hp).self_of_nhdsWithin (self_slice p)
    rcases hc with rfl | rfl
    · exact absurd e r.1
    · exact absurd e r.2
  · have a := F.der p hp _ (along_one hi')
    have b := F'.der p rfl _ (along_one (mem_singleton i))
    have k := a.unique b
    simp only [Pi.single_apply, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true] at k
    rw [k]; exact F'.mem p rfl i (mem_singleton i)

/-- **Theorem 2, the third ceiling, from the ranges**: from a point `p` of a box that reaches from `p i - s i` to `p i + t i`, with any `r i > 0` and any `m ≥ 0` for which no matrix with its entries in the ranges of the second derivatives gives more than `m`, in units of `r`. (Where the formula is the same infinity on the whole box there is nothing to say.) The slopes `g` at `p` are in the ranges that the code
works out for the box of that one point. -/
theorem third_ceiling (h : Works (Icc lo hi) True turn L V D H) (two : ∀ i, lo i < hi i → Ends (D i)) (two' : ∀ i j, lo i < hi i → lo j < hi j → Ends (H i j)) {p s t r : ι → ℝ} (hp : p ∈ Icc lo hi) (hst : ∀ x ∈ Icc lo hi, ∀ i, -s i ≤ x i - p i ∧ x i - p i ≤ t i) (r0 : ∀ i, 0 < r i) {m : ℝ} (m0 : 0 ≤ m)
    (hm : ∀ M : ι → ι → ℝ, (∀ i j, lo i < hi i → lo j < hi j → (ends (H i j)).has (M i j)) → (∀ i j, ¬(lo i < hi i ∧ lo j < hi j) → M i j = 0) → ∀ v : ι → ℝ, ∑ i, ∑ j, v i * r i * M i j * r j * v j ≤ m * ∑ i, v i ^ 2) :
    (∀ x ∈ Icc lo hi, L x = L p) ∨ ∃ g : ι → ℝ, (∀ i, lo i < hi i → ∀ V' D' H', Works {p} True turn L V' D' H' → Ends (D' i) → (ends (D' i)).has (g i)) ∧ (∀ i, ¬lo i < hi i → g i = 0) ∧
      ∀ x ∈ Icc lo hi, L x ≤ L p + ((∑ i, max (t i * g i + m * t i ^ 2 / (2 * r i ^ 2)) (-s i * g i + m * s i ^ 2 / (2 * r i ^ 2)) : ℝ) : EReal) := by
  classical
  rcases smooth_there h (W := Wide lo hi) wide_slice two with ⟨a, ha, ff⟩ | ⟨G, F, F2⟩
  · have e : ∀ x ∈ Icc lo hi, L x = a := fun x hx => (ff x hx).self_of_nhdsWithin (self_slice x)
    exact Or.inl fun x hx => by rw [e x hx, e p hp]
  obtain ⟨K, k, -⟩ := F2 (Or.inl (room_box fun i hi' => hi')) fun i hi' j hj => two' i j hi' hj
  have T := fine_twice (convex_Icc lo hi) wide_slice F k
  -- the parameters without a width put to 0
  set g : (ι → ℝ) → ι → ℝ := fun x i => if lo i < hi i then G x i else 0 with hg
  set M : (ι → ℝ) → ι → ι → ℝ := fun x i j => if lo i < hi i ∧ lo j < hi j then K x i j else 0 with hM
  have still : ∀ x ∈ Icc lo hi, ∀ y ∈ Icc lo hi, ∀ i, ¬lo i < hi i → (y - x) i = 0 := fun x hx y hy i w => by simp [wide_slice x hx y hy i w]
  have dir : ∀ x ∈ Icc lo hi, ∀ y ∈ Icc lo hi, ∀ z, G z ⬝ᵥ (y - x) = g z ⬝ᵥ (y - x) := fun x hx y hy z => Finset.sum_congr rfl fun i _ => by
    by_cases w : lo i < hi i
    · simp [hg, w]
    · rw [still x hx y hy i w, mul_zero, mul_zero]
  have dir2 : ∀ x ∈ Icc lo hi, ∀ y ∈ Icc lo hi, ∀ z, (y - x) ⬝ᵥ Matrix.of (K z) *ᵥ (y - x) = (y - x) ⬝ᵥ Matrix.of (M z) *ᵥ (y - x) := fun x hx y hy z => Finset.sum_congr rfl fun i _ => by
    by_cases w : lo i < hi i
    · congr 1
      refine Finset.sum_congr rfl fun j _ => ?_
      by_cases w' : lo j < hi j
      · simp [hM, w, w']
      · change K z i j * (y - x) j = M z i j * (y - x) j
        rw [still x hx y hy j w', mul_zero, mul_zero]
    · rw [still x hx y hy i w, zero_mul, zero_mul]
  have T' : Twice (fun x => (L x).toReal) g (fun x => Matrix.of (M x)) (Icc lo hi) := ⟨T.conv, fun x hx y hy t ht => by rw [← dir x hx y hy]; exact T.d1 x hx y hy t ht, fun x hx y hy t ht => by
    rw [← dir2 x hx y hy]
    simp only [← dir x hx y hy]; exact T.d2 x hx y hy t ht⟩
  refine Or.inr ⟨g p, fun i w V' D' H' h' tw => ?_, fun i w => by simp [hg, w], fun x hx => ?_⟩
  · rw [show g p i = G p i by simp [hg, w]]; exact slope_at_point F hp w h' tw
  · have b := bend_ceiling T' hp hst r0 m0 (fun z hz v => hm (M z) (fun i j w w' => by rw [show M z i j = K z i j by simp [hM, w, w']]; exact k.mem z hz i w j w') (fun i j w => by simp only [hM, w, ite_false]) v) hx
    have real : ∀ x ∈ Icc lo hi, L x = ((L x).toReal : EReal) := fun x hx => (is_real ((F.near x hx).self_of_nhdsWithin (self_slice x))).symm
    rw [real x hx, real p hp, ← EReal.coe_add]; exact_mod_cast b

/-- Along a parameter towards a place `e` that the slopes point to the formula does not fall. -/
lemma face_goes (T : Sloped L D lo hi) {i : ι} (wi : lo i < hi i) {e : ℝ} (he : e ∈ Icc (lo i) (hi i)) {x : ι → ℝ} (go : ∀ G, Fine (Wide lo hi) (Icc lo hi) L D G → ∀ z ∈ Icc lo hi, 0 ≤ G z i * (e - x i)) (hx : x ∈ box lo hi) : L x ≤ L (Function.update x i e) := by
  have hy : Function.update x i e ∈ Icc lo hi := update_in hx he
  rcases T with ⟨a, -, ff⟩ | ⟨G, F⟩
  · rw [(ff x hx).self_of_nhdsWithin (self_slice x), (ff _ hy).self_of_nhdsWithin (self_slice _)]
  set y := Function.update x i e with hY
  have dv : y - x = (e - x i) • (Pi.single i (1:ℝ) : ι → ℝ) := by
    funext j; by_cases q : j = i
    · subst q; simp [hY]
    · simp [hY, q]
  have al : Along (Wide lo hi) (y - x) := fun j hj => by simp [wide_slice x hx y hy j hj]
  have real : ∀ x ∈ Icc lo hi, L x = ((L x).toReal : EReal) := fun x hx => (is_real ((F.near x hx).self_of_nhdsWithin (self_slice x))).symm
  have d : ∀ t ∈ Icc (0:ℝ) 1, HasDerivAt (fun s : ℝ => (L (x + s • (y - x))).toReal) (G (x + t • (y - x)) i * (e - x i)) t := fun t ht => by
    have p := on_way (convex_Icc lo hi) hx hy ht
    have dd := F.der _ p _ al
    have k := HasDerivAt.comp_sub_const (x := t) t (f := fun s : ℝ => (L (x + t • (y - x) + s • (y - x))).toReal) (by rw [sub_self]; exact dd)
    refine (k.congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)).congr_deriv ?_
    · simp only
      have : x + t • (y - x) + (s - t) • (y - x) = x + s • (y - x) := by module
      rw [this]
    · rw [dv]; simp [Pi.single_apply]
  have m : MonotoneOn (fun s : ℝ => (L (x + s • (y - x))).toReal) (Icc 0 1) :=
    monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 1) (fun t ht => (d t ht).continuousAt.continuousWithinAt) (fun t ht => (d t (interior_subset ht)).hasDerivWithinAt) fun t ht => go G F _ (on_way (convex_Icc lo hi) hx hy (interior_subset ht))
  have := m ⟨le_rfl, zero_le_one⟩ ⟨zero_le_one, le_rfl⟩ zero_le_one
  simp only [zero_smul, add_zero, one_smul, add_sub_cancel] at this
  rw [real x hx, real y hy]; exact_mod_cast this

/-- **The ranges of the slopes cut**: with two ends for all of them and for those of the second derivatives (`h i j` in size at most), the slope in the parameter `i` is within `∑ j, r j * h i j` of that at the centre `c`, whose range `D' i` is worked out for the box of that one point. `C` is any range that holds what is in both. -/
theorem slopes_cut (h : Works (Icc lo hi) True turn L V D H) (two : ∀ i, lo i < hi i → Ends (D i)) {c r : ι → ℝ} {k : ι → ι → ℝ} (hc : c ∈ Icc lo hi) (hr : ∀ x ∈ Icc lo hi, ∀ i, |x i - c i| ≤ r i) (hk : ∀ i j, lo i < hi i → lo j < hi j → ((-(k i j) : ℝ) : EReal) ≤ (ends (H i j)).lo ∧ (ends (H i j)).hi ≤ (k i j : EReal)) (k0 : ∀ i j, 0 ≤ k i j)
    {V' : Span} {D' : ι → Option Span} {H' : ι → ι → Option Span} (at_c : Works {c} True turn L V' D' H') {C : ι → Option Span} (hC : ∀ i, lo i < hi i → ∀ g : ℝ, (ends (D i)).has g → (Ends (D' i) → ∃ a : ℝ, (ends (D' i)).has a ∧ |g - a| ≤ ∑ j, r j * k i j) → (ends (C i)).has g) : Sloped L C lo hi := by
  rcases smooth_there h (W := Wide lo hi) wide_slice two with a | ⟨G, F, F2⟩
  · exact Or.inl a
  obtain ⟨K, m, -⟩ := F2 (Or.inl (room_box fun i hi' => hi')) fun i hi' j hj => ⟨(EReal.bot_lt_coe _).trans_le (hk i j hi' hj).1, (hk i j hi' hj).2.trans_lt (EReal.coe_lt_top _)⟩
  refine Or.inr ⟨G, F.near, F.cont, fun x hx i hi' => hC i hi' _ (F.mem x hx i hi') fun tw => ⟨G c i, slope_at_point F hc hi' at_c tw, ?_⟩, F.der⟩
  have al : Along (Wide lo hi) (x - c) := fun j hj => by simp [wide_slice c hc x hx j hj]
  have shift : ∀ t s : ℝ, c + (t + s) • (x - c) = (c + t • (x - c)) + s • (x - c) := fun t s => by module
  have d : ∀ t ∈ Icc (0:ℝ) 1, HasDerivWithinAt (fun s : ℝ => G (c + s • (x - c)) i) (∑ j, K (c + t • (x - c)) i j * (x - c) j) (Icc 0 1) t := fun t ht => by
    have p := on_way (convex_Icc lo hi) hc hx ht
    have d := m.der _ p _ al i hi'
    have d' : HasDerivWithinAt (fun s : ℝ => G (c + t • (x - c) + s • (x - c)) i) (∑ j, K (c + t • (x - c)) i j * (x - c) j) {s | c + t • (x - c) + s • (x - c) ∈ Icc lo hi} (t - t) := by rw [sub_self]; exact d
    have e := d'.scomp_of_eq (h := fun s : ℝ => s - t) (h' := 1) (s := Icc 0 1) t ((hasDerivWithinAt_id t _).sub_const t) (fun s hs => by change _ ∈ Icc lo hi; rw [← shift, add_sub_cancel]; exact on_way (convex_Icc lo hi) hc hx hs) rfl
    rw [one_smul] at e
    refine e.congr (fun s _ => ?_) ?_ <;> simp only [Function.comp] <;> rw [← shift, add_sub_cancel]
  have b : ∀ t ∈ Icc (0:ℝ) 1, ‖∑ j, K (c + t • (x - c)) i j * (x - c) j‖ ≤ ∑ j, r j * k i j := fun t ht => by
    have p := on_way (convex_Icc lo hi) hc hx ht
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    rw [Real.norm_eq_abs, abs_mul, mul_comm (r j)]
    by_cases w : lo j < hi j
    · have q := m.mem _ p i hi' j w
      exact mul_le_mul (abs_le.mpr ⟨by exact_mod_cast (hk i j hi' w).1.trans q.1, by exact_mod_cast q.2.trans (hk i j hi' w).2⟩) (hr x hx j) (abs_nonneg _) (k0 i j)
    · rw [al j w, abs_zero, mul_zero]; exact mul_nonneg (k0 i j) ((abs_nonneg _).trans (hr x hx j))
  have := (convex_Icc (0:ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le d b ⟨le_rfl, zero_le_one⟩ ⟨zero_le_one, le_rfl⟩
  simpa [Real.norm_eq_abs] using this

/-- **Cut to a face by a slope that was cut**: upwards. (`face_up` asks nothing of the other slopes.) -/
theorem face_up_cut (T : Sloped L D lo hi) {i : ι} (wi : lo i < hi i) (s : 0 < (ends (D i)).lo) : ∀ x ∈ box lo hi, L x ≤ L (Function.update x i (hi i)) := fun x hx =>
  face_goes T wi (e := hi i) ⟨wi.le, le_rfl⟩ (fun G F z hz => mul_nonneg (by have := s.trans_le (F.mem z hz i wi).1; exact_mod_cast this.le) (sub_nonneg.mpr (hx.2 i))) hx

/-- Downwards. -/
theorem face_down_cut (T : Sloped L D lo hi) {i : ι} (wi : lo i < hi i) (s : (ends (D i)).hi < 0) : ∀ x ∈ box lo hi, L x ≤ L (Function.update x i (lo i)) := fun x hx =>
  face_goes T wi (e := lo i) ⟨le_rfl, wi.le⟩ (fun G F z hz => mul_nonneg_of_nonpos_of_nonpos (by have := (F.mem z hz i wi).2.trans_lt s; exact_mod_cast this.le) (sub_nonpos.mpr (hx.1 i))) hx

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.closed_by_slope
#print axioms Surpyval.GeneralProver.slopes_from_ranges
#print axioms Surpyval.GeneralProver.slopes_cut
#print axioms Surpyval.GeneralProver.face_up_cut
#print axioms Surpyval.GeneralProver.face_down_cut
#print axioms Surpyval.GeneralProver.face_up
#print axioms Surpyval.GeneralProver.face_down
#print axioms Surpyval.GeneralProver.falls_to_end
#print axioms Surpyval.GeneralProver.fine_twice
#print axioms Surpyval.GeneralProver.second_ceiling
#print axioms Surpyval.GeneralProver.slope_at_point
#print axioms Surpyval.GeneralProver.third_ceiling
