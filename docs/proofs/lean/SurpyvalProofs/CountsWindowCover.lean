import SurpyvalProofs.CountsWindowCeiling
import SurpyvalProofs.CountsWindowNegBinBest

/-!
# The NegativeBinomial in windows: the cover

What `docs/proofs/counts.rst` says of the corner at `a = 0`, `q = 1`, and Theorem 20.
-/

open Real Set Filter Topology

namespace Surpyval.CountsWindowCover

open CountsDefinitions CountsLaws CountsMembers CountsWindows CountsWindowNegBin CountsWindowCeiling

variable {rows : List Row}

/-- Outside a closed and bounded part of the members none is better than the one in hand: there is a best one. -/
lemma best_of_cover {X : Type*} [TopologicalSpace X] {U K : Set X} {f : X → ℝ} (hf : ContinuousOn f U) (hK : IsCompact K) (hKU : K ⊆ U) {x0 : X} (h0 : x0 ∈ U) (h : ∀ x ∈ U, x ∉ K → f x ≤ f x0) : ∃ x, Highest f U x := by
  have hsub : insert x0 K ⊆ U := insert_subset h0 hKU
  obtain ⟨x, hx, hm⟩ := (hK.insert x0).exists_isMaxOn ⟨x0, mem_insert _ _⟩ (hf.mono hsub)
  refine ⟨x, hsub hx, fun y hy => ?_⟩
  by_cases hyK : y ∈ K
  · exact hm (mem_insert_of_mem _ hyK)
  · exact (h y hy hyK).trans (hm (mem_insert _ _))

/-! ## The corner -/

/-- Seen from the start in a window without an end. -/
def FromStart (r : Row) : Prop := r.e = 0 ∧ r.d = ⊤

/-- **The corner** of counts.rst, near `a = 0` and `q = 1`: of the units seen from the start in a window without an end let `w` be the chance to pass the first trial. A row that may have failed there has a chance of at most `1 - w + δ`, `δ` the sum of `w_0(y)` from 1 to `b`, the largest end of these rows, at the far corner; one that passed the trial has a chance of at most `w`. -/
theorem negBin_window_corner (hr : ∀ r ∈ rows, r.Legal) (hs : ∀ r ∈ rows, FromStart r) {a a1 q : ℝ} (ha : 0 < a) (h1 : a ≤ a1) (hq : 0 < q) (hq' : q < 1) {b : ℕ} (hb : ∀ r ∈ rows, r.s = 0 → r.b ≤ b) :
    ∃ w, 0 < w ∧ w < 1 ∧ logAt rows a q ≤ (rows.map fun r => r.n * if r.s = 0 then log (1 - w + ∑ y ∈ Finset.Icc 1 b, wm a1 1 0 y) else log w).sum := by
  set T := mass a q 0 0 ⊤ with hT
  have split := CountsWindowNegBinBest.tail_split (e := 0) (s := 1) ha.le hq.le hq' (Nat.zero_le 1)
  have one : ∑ y ∈ Finset.Ico 0 1, wm a q 0 y = 1 := by simp [wm]
  have R := mass_pos ha hq.le (e := 0) (s := 1) (Nat.zero_le 1) (b := ⊤) le_top (Or.inl hq')
  rw [one] at split
  have T0 : 0 < T := by rw [hT, split]; linarith
  have hw : 1 - 1 / T = mass a q 0 1 ⊤ / T := by rw [eq_div_iff T0.ne', sub_mul, one_mul, div_mul_cancel₀ _ T0.ne', hT, split]; ring
  have T1 : 1 ≤ T := one_le_mass ha.le hq.le hq' le_top
  refine ⟨1 - 1 / T, by rw [hw]; exact div_pos R T0, by have := one_div_pos.mpr T0; linarith, List.sum_le_sum fun r m => mul_le_mul_of_nonneg_left ?_ (hr r m).weight.le⟩
  obtain ⟨he, hd⟩ := hs r m
  have hl := hr r m
  have num := mass_pos ha hq.le hl.start hl.order (Or.inl hq')
  have δ0 : 0 ≤ ∑ y ∈ Finset.Icc 1 b, wm a1 1 0 y := Finset.sum_nonneg fun y _ => wm_nonneg (ha.le.trans h1) zero_le_one _ _
  unfold winShare
  rw [he] at num
  rw [he, hd, ← hT]
  split_ifs with h
  · -- it ends, by `b`
    refine log_le_log (div_pos num T0) ?_
    have hbb := hb r m h
    obtain ⟨c, hc⟩ : ∃ c : ℕ, r.b = c := ⟨_, (ENat.natCast_toNat (ne_top_of_le_ne_top (by simp) hbb)).symm⟩
    rw [hc] at hbb ⊢
    have hcb : c ≤ b := by exact_mod_cast hbb
    rw [h, mass_coe, sub_sub_cancel, div_le_iff₀ T0, add_mul, one_div, inv_mul_cancel₀ T0.ne']
    have e : Finset.Icc 0 c = insert 0 (Finset.Icc 1 c) := by ext y; simp only [Finset.mem_Icc, Finset.mem_insert]; omega
    rw [e, Finset.sum_insert (by simp), wm_self]
    have h2 : ∑ y ∈ Finset.Icc 1 c, wm a q 0 y ≤ ∑ y ∈ Finset.Icc 1 b, wm a1 1 0 y :=
      (Finset.sum_le_sum fun y _ => wm_mono ha.le hq.le h1 hq'.le 0 y).trans (Finset.sum_le_sum_of_subset_of_nonneg (Finset.Icc_subset_Icc le_rfl hcb) fun y _ _ => wm_nonneg (ha.le.trans h1) zero_le_one _ _)
    nlinarith
  · refine log_le_log (div_pos num T0) ?_
    rw [hw]
    refine div_le_div_of_nonneg_right ?_ T0.le
    have hs1 : 1 ≤ r.s := Nat.one_le_iff_ne_zero.mpr h
    have tail := CountsWindowNegBinBest.tail_split (e := 0) (s := r.s) ha.le hq.le hq' (Nat.zero_le _)
    have low : 1 ≤ ∑ y ∈ Finset.Ico 0 r.s, wm a q 0 y := by
      have := Finset.single_le_sum (f := wm a q 0) (fun y _ => wm_nonneg ha.le hq.le _ _) (Finset.mem_Ico.mpr ⟨le_rfl, hs1⟩ : 0 ∈ _)
      rwa [wm_self] at this
    have : mass a q 0 r.s r.b ≤ mass a q 0 r.s ⊤ := by
      generalize r.b = B
      induction B using ENat.recTopCoe with
      | top => exact le_rfl
      | coe B =>
        rw [mass_coe, mass_top]
        have := (tail_summable (e := 0) (s := r.s) ha.le hq.le hq' (Nat.zero_le _)).sum_le_tsum (Finset.range (B + 1 - r.s)) fun y _ => wm_nonneg ha.le hq.le _ _
        refine le_trans (le_of_eq ?_) this
        rw [← Finset.sum_Ico_eq_sum_range]; exact Finset.sum_congr (by ext y; simp only [Finset.mem_Ico, Finset.mem_Icc]; omega) fun _ _ => rfl
    linarith

/-- **The best `w`** has a closed form: `L (1 + δ) / (E + L)`, or 1 where that is more. -/
theorem corner_best_share {E L δ : ℝ} (hE : 0 ≤ E) (hL : 0 < L) (hδ : 0 ≤ δ) {w : ℝ} (h0 : 0 < w) (h1 : w < 1) :
    E * log (1 - w + δ) + L * log w ≤ E * log (1 - min 1 (L * (1 + δ) / (E + L)) + δ) + L * log (min 1 (L * (1 + δ) / (E + L))) := by
  have tangent : ∀ x y : ℝ, 0 < x → 0 < y → log x ≤ log y + (x - y) / y := fun x y hx hy => by
    have := log_le_sub_one_of_pos (div_pos hx hy)
    rw [log_div hx.ne' hy.ne'] at this
    have e : (x - y) / y = x / y - 1 := by rw [sub_div, div_self hy.ne']
    linarith
  have p1 : 0 < 1 - w + δ := by linarith
  rcases le_total 1 (L * (1 + δ) / (E + L)) with h | h
  · rw [min_eq_left h, log_one, mul_zero, add_zero, sub_self, zero_add]
    rw [one_le_div (by linarith)] at h
    rcases hδ.eq_or_lt with rfl | hδ
    · have : E = 0 := by linarith
      subst this
      simp only [zero_mul, zero_add]
      exact mul_nonpos_of_nonneg_of_nonpos hL.le (log_nonpos h0.le h1.le)
    · have t1 := mul_le_mul_of_nonneg_left (tangent _ _ p1 hδ) hE
      have t2 := mul_le_mul_of_nonneg_left (tangent _ _ h0 one_pos) hL.le
      rw [log_one, zero_add, div_one] at t2
      have e : E * ((1 - w + δ - δ) / δ) = (1 - w) * (E / δ) := by ring
      have h2 : E / δ ≤ L := by rw [div_le_iff₀ hδ]; linarith
      nlinarith
  · rw [min_eq_right h]
    set v := L * (1 + δ) / (E + L) with hv
    have v0 : 0 < v := by positivity
    rcases hE.eq_or_lt with rfl | hE
    · have : v = 1 + δ := by rw [hv, zero_add]; field_simp
      have : v = 1 := le_antisymm h (by linarith)
      rw [this]; simp only [zero_mul, zero_add, log_one, mul_zero]
      exact mul_nonpos_of_nonneg_of_nonpos hL.le (log_nonpos h0.le h1.le)
    · have e1 : 1 - v + δ = E * (1 + δ) / (E + L) := by rw [hv]; field_simp; ring
      have p2 : 0 < 1 - v + δ := by rw [e1]; positivity
      have t1 := mul_le_mul_of_nonneg_left (tangent _ _ p1 p2) hE.le
      have t2 := mul_le_mul_of_nonneg_left (tangent _ _ h0 v0) hL.le
      have e2 : E * ((1 - w + δ - (1 - v + δ)) / (1 - v + δ)) + L * ((w - v) / v) = 0 := by
        have : v * (E + L) = L * (1 + δ) := by rw [hv]; field_simp
        have h3 : (0 : ℝ) < 1 + δ := by linarith
        have h4 : L * ((w - v) / v) = (w - v) * ((E + L) / (1 + δ)) := by
          field_simp
          linear_combination (w - v) * (-this)
        have h5 : E * ((1 - w + δ - (1 - v + δ)) / (1 - v + δ)) = (v - w) * ((E + L) / (1 + δ)) := by
          rw [show 1 - w + δ - (1 - v + δ) = v - w by ring, e1]; field_simp
        rw [h4, h5]; ring
      linarith

/-- The log-likelihood of all rows is that of some of them and that of the others. -/
lemma logAt_parts (rows : List Row) (P : Row → Bool) (a q : ℝ) : logAt rows a q = logAt (rows.filter P) a q + logAt (rows.filter fun r => !P r) a q := by
  unfold logAt
  induction rows with
  | nil => simp
  | cons r rows ih =>
    by_cases h : P r = true
    · simp only [List.filter_cons, h, ite_true, Bool.not_true, Bool.false_eq_true, ite_false, List.map_cons, List.sum_cons, ih]; ring
    · simp only [Bool.not_eq_true] at h
      simp only [List.filter_cons, h, Bool.false_eq_true, ite_false, Bool.not_false, ite_true, List.map_cons, List.sum_cons, ih]; ring

/-! ## Theorem 20 -/

/-- A box of `a` and `q`; `a` can have no end. -/
structure Box where
  a0 : ℝ
  a1 : WithTop ℝ
  q0 : ℝ
  q1 : ℝ

def Box.Has (B : Box) (a q : ℝ) : Prop := B.a0 ≤ a ∧ (a : WithTop ℝ) ≤ B.a1 ∧ B.q0 ≤ q ∧ q ≤ B.q1

/-- It touches no edge. -/
def Box.Inner (B : Box) : Prop := 0 < B.a0 ∧ B.a1 ≠ ⊤ ∧ 0 < B.q0 ∧ B.q1 < 1

lemma cont_lik (hr : ∀ r ∈ rows, r.Legal) : ContinuousOn (fun x : ℝ × ℝ => logLik rows (negBin x.1 x.2)) NegSet := by
  have : ContinuousOn (fun x : ℝ × ℝ => logAt rows (x.1 * (1 - x.2)) (1 - x.2)) NegSet := by
    unfold logAt
    have term : ∀ r ∈ rows, ContinuousOn (fun x : ℝ × ℝ => r.n * log (winShare (x.1 * (1 - x.2)) (1 - x.2) r)) NegSet := fun r m x hx => by
      have ev : ∀ᶠ y in 𝓝[NegSet] x, y ∈ NegSet := self_mem_nhdsWithin
      have hq : 0 < 1 - x.2 := sub_pos.mpr hx.2.2
      have ha : 0 < x.1 * (1 - x.2) := mul_pos hx.1 hq
      have lA : Tendsto (fun y : ℝ × ℝ => y.1 * (1 - y.2)) (𝓝[NegSet] x) (𝓝 (x.1 * (1 - x.2))) := ((by fun_prop : Continuous fun y : ℝ × ℝ => y.1 * (1 - y.2)).tendsto x).mono_left nhdsWithin_le_nhds
      have lQ : Tendsto (fun y : ℝ × ℝ => 1 - y.2) (𝓝[NegSet] x) (𝓝 (1 - x.2)) := ((by fun_prop : Continuous fun y : ℝ × ℝ => 1 - y.2).tendsto x).mono_left nhdsWithin_le_nhds
      have pos : winShare (x.1 * (1 - x.2)) (1 - x.2) r ≠ 0 := by
        rw [← member_share (negBin_law hx.1 hx.2.1 hx.2.2) (hr r m)]; exact ((negBin_law hx.1 hx.2.1 hx.2.2).share_pos (hr r m)).ne'
      exact ((winShare_tendsto lA lQ (ev.mono fun y hy => (mul_pos hy.1 (sub_pos.mpr hy.2.2)).le) (ev.mono fun y hy => (sub_pos.mpr hy.2.2).le) ha.le hq.le (by linarith [hx.2.1]) (hr r m)).log pos).const_mul _
    clear hr
    induction rows with
    | nil => simpa using continuousOn_const
    | cons r rows ih =>
      simp only [List.map_cons, List.sum_cons]
      exact (term r List.mem_cons_self).add (ih fun s hs => term s (List.mem_cons_of_mem _ hs))
  exact this.congr fun x hx => logAt_eq hr hx

/-- **Theorem 20** of counts.rst. Let finitely many boxes hold every member, each with a ceiling `c` over it, such as those of Theorem 19 and of the corner. Let a member have the log-likelihood `ℓ₀`. If the ceiling is at most `ℓ₀` on each box that touches an edge, and at most `ℓ₀ + δ` on each other one, there is a best NegativeBinomial, and none is above `ℓ₀ + δ`. -/
theorem negBin_window_cover (hr : ∀ r ∈ rows, r.Legal) {boxes : Set Box} (hB : boxes.Finite) {c : Box → ℝ} (hc : ∀ B ∈ boxes, ∀ a q, 0 < a → 0 < q → q < 1 → B.Has a q → logAt rows a q ≤ c B) (cover : ∀ a q, 0 < a → 0 < q → q < 1 → ∃ B ∈ boxes, B.Has a q)
    {x0 : ℝ × ℝ} (h0 : x0 ∈ NegSet) {δ : ℝ} (hδ : 0 ≤ δ) (edge : ∀ B ∈ boxes, ¬B.Inner → c B ≤ logLik rows (negBin x0.1 x0.2)) (inner : ∀ B ∈ boxes, B.Inner → c B ≤ logLik rows (negBin x0.1 x0.2) + δ) :
    (∃ x, Highest (fun x : ℝ × ℝ => lik rows (negBin x.1 x.2)) NegSet x) ∧ ∀ x ∈ NegSet, logLik rows (negBin x.1 x.2) ≤ logLik rows (negBin x0.1 x0.2) + δ := by
  classical
  have place : ∀ x ∈ NegSet, 0 < x.1 * (1 - x.2) ∧ 0 < 1 - x.2 ∧ 1 - x.2 < 1 := fun x hx => by
    have hq : 0 < 1 - x.2 := sub_pos.mpr hx.2.2
    exact ⟨mul_pos hx.1 hq, hq, by linarith [hx.2.1]⟩
  constructor
  · -- the members of the inner boxes
    set K : Set (ℝ × ℝ) := ⋃ B ∈ {B ∈ boxes | B.Inner}, (fun y : ℝ × ℝ => (y.1 / y.2, 1 - y.2)) '' (Icc B.a0 (B.a1.untopD 0) ×ˢ Icc B.q0 B.q1) with hK
    have hKc : IsCompact K := by
      refine (hB.subset (sep_subset _ _)).isCompact_biUnion fun B hB => ?_
      refine (isCompact_Icc.prod isCompact_Icc).image_of_continuousOn ?_
      have d : ContinuousOn (fun y : ℝ × ℝ => y.1 / y.2) (Icc B.a0 (B.a1.untopD 0) ×ˢ Icc B.q0 B.q1) := continuousOn_fst.div continuousOn_snd fun y hy => (hB.2.2.2.1.trans_le hy.2.1).ne'
      exact d.prodMk (continuousOn_const.sub continuousOn_snd)
    have hKU : K ⊆ NegSet := fun x hx => by
      obtain ⟨B, hB, y, hy, rfl⟩ := mem_iUnion₂.mp hx
      have y1 := hB.2.1.trans_le hy.1.1
      have y2 := hB.2.2.2.1.trans_le hy.2.1
      have y3 := hy.2.2.trans_lt hB.2.2.2.2
      exact ⟨div_pos y1 y2, by simp only; linarith, by simp only; linarith⟩
    obtain ⟨x, hx, hm⟩ := best_of_cover (cont_lik hr) hKc hKU h0 fun x hx hxK => by
      obtain ⟨h1, h2, h3⟩ := place x hx
      obtain ⟨B, hB, has⟩ := cover _ _ h1 h2 h3
      rw [logAt_eq hr hx]
      refine (hc B hB _ _ h1 h2 h3 has).trans (edge B hB fun hi => hxK ?_)
      refine mem_iUnion₂.mpr ⟨B, ⟨hB, hi⟩, (x.1 * (1 - x.2), 1 - x.2), ⟨⟨has.1, ?_⟩, has.2.2.1, has.2.2.2⟩, ?_⟩
      · have := has.2.1
        obtain ⟨t, ht⟩ := WithTop.ne_top_iff_exists.mp hi.2.1
        rw [← ht] at this ⊢; exact_mod_cast this
      · exact Prod.ext (mul_div_cancel_right₀ _ h2.ne') (sub_sub_cancel _ _)
    refine ⟨x, hx, fun y hy => ?_⟩
    have L := fun z (hz : z ∈ NegSet) => negBin_law hz.1 hz.2.1 hz.2.2
    have h := hm y hy
    change lik rows (negBin y.1 y.2) ≤ lik rows (negBin x.1 x.2)
    simp only at h
    rwa [← (L y hy).log_lik hr, ← (L x hx).log_lik hr, log_le_log_iff ((L y hy).lik_pos hr) ((L x hx).lik_pos hr)] at h
  · intro x hx
    obtain ⟨h1, h2, h3⟩ := place x hx
    obtain ⟨B, hB, has⟩ := cover _ _ h1 h2 h3
    rw [logAt_eq hr hx]
    refine (hc B hB _ _ h1 h2 h3 has).trans ?_
    by_cases hi : B.Inner
    · exact inner B hB hi
    · linarith [edge B hB hi]

end Surpyval.CountsWindowCover

#print axioms Surpyval.CountsWindowCover.negBin_window_corner
#print axioms Surpyval.CountsWindowCover.corner_best_share
#print axioms Surpyval.CountsWindowCover.negBin_window_cover
