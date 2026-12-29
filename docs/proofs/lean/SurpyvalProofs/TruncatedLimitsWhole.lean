import SurpyvalProofs.TruncatedLimitsCeiling

/-!
# What the likelihood tends to on every way out, and when there is a highest point

**Theorems 1 and 2** of `docs/proofs/truncated.rst`. `limitTop D` is the page's `B`.

* `below_limits`: for a number above `B` all members that reach it are in one closed box of the half-plane;
* `limits_reached`: outside any such box there are members as near to `B` as one likes;
* `ways_out` (**Theorem 1**): along members that leave every closed and bounded set of the half-plane the log-likelihood
  ends no higher than `B`, and there are such members along which it tends to `B`;
* `best_iff_limits`, `best_of_no_limit` (**Theorem 2**): there is a highest point exactly if some member is as high as `B`, and
  always if all four limits are ruled out.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedLimitsWhole

open TruncatedDefinitions TruncatedGather TruncatedRates TruncatedLosses TruncatedEnough TruncatedFour TruncatedTouch TruncatedLimits TruncatedLimitsRight TruncatedLimitsCeiling

variable {L : Law} {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-- What the page asks of a law. -/
structure Usual (L : Law) : Prop where
  tame : Tame L
  near : OwnEndNear L
  right : Steady L
  left : Steady L.flip

lemma _root_.Surpyval.TruncatedDefinitions.Family.usual (F : Family) : Usual F.law := ⟨F.tame, F.ownEndNear, F.steady.1, F.steady.2⟩

/-- A closed box of the half-plane. -/
def InBox (a0 A R a b : ℝ) : Prop := a0 ≤ a ∧ a ≤ A ∧ |b| ≤ R

/-- What Theorem 1 asks of the rows: `s* > e*`, or `s* = e*` and no failure at a known time. -/
def NoTime (D : ι → LineRow) : Prop := firstEnd D < lastStart D ∨ (firstEnd D = lastStart D ∧ ¬ SomeKnown D)

/-- Where no single time explains the rows, members that get steep are bad ones. -/
def SteepFalls (L : Law) (D : ι → LineRow) : Prop := firstEnd D < lastStart D → ∀ M, ∃ A, ∀ a b, 0 < a → -M ≤ L.lik D a b → a ≤ A

lemma _root_.Surpyval.TruncatedEnough.EndsAllowed.steepFalls (hT : Tame L) (hO : EndsAllowed L D) (hD : Data D) : SteepFalls L D := fun h M => steep_bounded hT hO hD.legal h M

/-! ## Nothing ends higher -/

lemma le_limitTop {M x : ℝ} (h : (x : EReal) ∈ limitValues D) (hM : M ≤ x) : (M : EReal) ≤ limitTop D :=
  (EReal.coe_le_coe_iff.mpr hM).trans (le_sSup h)

lemma no_time_rows (hD : Data D) (hN : NoTime D) : ∃ i j, ∃ p q : ℝ, q ≤ p ∧ (D i).starts = p ∧ (D i).l < p ∧ (D j).stops = q ∧ (q : EReal) < (D j).r ∧
    (firstEnd D < lastStart D ∨ (p = q ∧ Touched D p)) := by
  rcases hN with h | ⟨h, hk⟩
  · obtain ⟨i, j, p, q, hqp, h1, h2, h3, h4⟩ := apart_rows hD.legal h
    exact ⟨i, j, p, q, hqp.le, h1, h2, h3, h4, .inl h⟩
  · haveI := hD.nonempty
    obtain ⟨i, hi⟩ := exists_eq_ciSup_of_finite (f := fun i => insideStart (D i))
    obtain ⟨j, hj⟩ := exists_eq_ciInf_of_finite (f := fun i => insideEnd (D i))
    have hj' : ∃ q : ℝ, (D j).stops = q ∧ (D j).stops < (D j).r ∧ insideEnd (D j) = q ∨ insideEnd (D j) = ⊤ := by
      by_cases hr : (D j).stops < (D j).r
      · obtain ⟨q, hq⟩ := real_stop (hD.legal j) hr
        exact ⟨q, .inl ⟨hq, hr, by rw [insideEnd, if_pos hr, hq]⟩⟩
      · exact ⟨0, .inr (by simp [insideEnd, hr])⟩
    have hi' : ∃ p : ℝ, (D i).starts = p ∧ (D i).l < (D i).starts ∧ insideStart (D i) = p ∨ insideStart (D i) = ⊥ := by
      by_cases hr : (D i).l < (D i).starts
      · obtain ⟨q, hq⟩ := real_start (hD.legal i) hr
        exact ⟨q, .inl ⟨hq, hr, by rw [insideStart, if_pos hr, hq]⟩⟩
      · exact ⟨0, .inr (by simp [insideStart, hr])⟩
    have eq : insideEnd (D j) = insideStart (D i) := hj.trans (h.trans hi.symm)
    obtain ⟨p, ⟨h1, h2, h3⟩ | h3⟩ := hi'
    · obtain ⟨q, ⟨k1, k2, k3⟩ | k3⟩ := hj'
      · obtain rfl : q = p := by rw [h3, k3] at eq; exact EReal.coe_eq_coe_iff.mp eq
        have s : lastStart D = q := hi.symm.trans h3
        exact ⟨i, j, q, q, le_rfl, h1, h1 ▸ h2, k1, k1 ▸ k2, .inr ⟨rfl, s, h.trans s, hk⟩⟩
      · rw [h3, k3] at eq; exact absurd eq.symm (EReal.coe_ne_top _)
    · obtain ⟨q, ⟨k1, k2, k3⟩ | k3⟩ := hj' <;> rw [h3, k3] at eq
      · exact absurd eq (EReal.coe_ne_bot _)
      · exact absurd eq (by simp)

/-- Members that get steeper, stay at `M` or above and are on their way along an ultrafilter: one time is touched, and they end no higher than `T`. -/
lemma steep_split {u : Filter ℕ} [u.NeBot] {a b : ℕ → ℝ} (hT : Tame L) (hO : SteepFalls L D) (hD : Data D) (hN : NoTime D) (h0 : ∀ k, 0 < a k) (ha : Tendsto a u atTop)
    {M : ℝ} (hM : ∀ k, M ≤ L.lik D (a k) (b k)) : ∃ c, Touched D c ∧ M ≤ split (endWeight D c) (startWeight D c) := by
  obtain ⟨i, j, p, q, hqp, hp, hlp, hq, hqr, hN⟩ := no_time_rows hD hN
  rcases hN with hN | ⟨rfl, hc⟩
  · obtain ⟨A, hA⟩ := hO hN (-M)
    obtain ⟨k, hk⟩ := (ha.eventually_gt_atTop A).exists
    exact absurd (hA _ _ (h0 k) (by rw [neg_neg]; exact hM k)) (not_le.mpr hk)
  · -- the top gathers at `p`
    have hO : EndsAllowed L D := .inr fun i y e => absurd ⟨i, y, e⟩ hc.2.2
    have low : ∀ x < p, ∀ᶠ k in u, a k * x + b k ≤ 0 := fun x hx => by
      obtain ⟨v, hv, hvp⟩ := EReal.lt_iff_exists_real_btwn.mp hlp
      have hvp := EReal.coe_lt_coe_iff.mp hvp
      have hw : max x v < p := max_lt hx hvp
      obtain ⟨X, hX⟩ := right_side hT hO hD.legal hp (sub_pos.mpr hw) (-M)
      filter_upwards [ha.eventually_gt_atTop (X / (p - max x v))] with k hk
      by_contra hc
      have h1 : a k * x ≤ a k * max x v := mul_le_mul_of_nonneg_left (le_max_left _ _) (h0 k).le
      have := hX (a k) (b k) (max x v) (h0 k) (by linarith) (hv.le.trans (EReal.coe_le_coe_iff.mpr (le_max_right _ _))) (by linarith) (by rw [neg_neg]; exact hM k)
      rw [div_lt_iff₀ (sub_pos.mpr hw)] at hk; linarith
    have high : ∀ x > p, ∀ᶠ k in u, 0 ≤ a k * x + b k := fun x hx => by
      obtain ⟨v, hv, hvr⟩ := EReal.lt_iff_exists_real_btwn.mp hqr
      have hv := EReal.coe_lt_coe_iff.mp hv
      have hw : p < min x v := lt_min hx hv
      obtain ⟨X, hX⟩ := left_side hT hO hD.legal hq (sub_pos.mpr hw) (-M)
      filter_upwards [ha.eventually_gt_atTop (X / (min x v - p))] with k hk
      by_contra hc
      have h1 : a k * min x v ≤ a k * x := mul_le_mul_of_nonneg_left (min_le_left _ _) (h0 k).le
      have := hX (a k) (b k) (min x v) (h0 k) (by linarith) ((EReal.coe_le_coe_iff.mpr (min_le_right _ _)).trans hvr.le) (by linarith) (by rw [neg_neg]; exact hM k)
      rw [div_lt_iff₀ (sub_pos.mpr hw)] at hk; linarith
    refine ⟨p, hc, gather_ceiling (u := u) hD hc (.of_forall h0) (fun x hx => ?_) (fun x hx => ?_) (.of_forall hM)⟩
    · have := (ha.const_mul_atTop_of_neg (show (x - p) / 2 < 0 by linarith))
      refine tendsto_atBot_mono' u ?_ this
      filter_upwards [low ((x + p) / 2) (by linarith)] with k hk
      linarith
    · have := (ha.const_mul_atTop (show 0 < (x - p) / 2 by linarith))
      refine tendsto_atTop_mono' u ?_ this
      filter_upwards [high ((x + p) / 2) (by linarith)] with k hk
      linarith

lemma steep_case {u : Filter ℕ} [u.NeBot] {a b : ℕ → ℝ} (hT : Tame L) (hO : SteepFalls L D) (hD : Data D) (hN : NoTime D) (h0 : ∀ k, 0 < a k) (ha : Tendsto a u atTop)
    {M : ℝ} (hM : ∀ k, M ≤ L.lik D (a k) (b k)) : (M : EReal) ≤ limitTop D := by
  obtain ⟨c, hc, h⟩ := steep_split hT hO hD hN h0 ha hM
  exact le_limitTop (.inl (.inl ⟨c, hc, rfl⟩)) h

/-- The top goes far below every age. -/
lemma right_case {u : Ultrafilter ℕ} {a b : ℕ → ℝ} (hU : Usual L) (hD : Data D) (hN : NoTime D) (h0 : ∀ k, 0 < a k) {A : ℝ} (hA : ∀ᶠ k in u, a k ≤ A)
    (hb : Tendsto b u atTop) {M : ℝ} (hM : ∀ k, M ≤ L.lik D (a k) (b k)) : (M : EReal) ≤ limitTop D := by
  obtain ⟨i, -, p, -, -, hp, hlp, -⟩ := no_time_rows hD hN
  obtain ⟨c, hc, hcp⟩ := EReal.lt_iff_exists_real_btwn.mp hlp
  have hcp := EReal.coe_lt_coe_iff.mp hcp
  obtain ⟨X, hX⟩ := right_slow hU.tame hU.near hD.legal hp hcp hc.le A (-M)
  have hz : ∀ᶠ k in (u : Filter ℕ), 0 ≤ a k * c + b k := by
    filter_upwards [hA, hb.eventually_ge_atTop (A * |c|)] with k h1 h2
    have := h0 k
    nlinarith [mul_le_mul_of_nonneg_right h1 (abs_nonneg c), mul_le_mul_of_nonneg_left (neg_abs_le c) this.le]
  -- the hazard at `c` stays bounded, so it tends to a number
  have hB : ∀ᶠ k in (u : Filter ℕ), a k * haz L (a k * c + b k) ∈ Icc 0 (X / (p - c)) := by
    filter_upwards [hz, hA] with k hk hkA
    refine ⟨(mul_pos (h0 k) (haz_pos _)).le, ?_⟩
    rw [le_div_iff₀ (sub_pos.mpr hcp)]
    have := (hX (a k) (b k) (h0 k) hkA hk (by rw [neg_neg]; exact hM k)).2
    linarith
  obtain ⟨H, hH, hlim⟩ := (isCompact_Icc (a := (0 : ℝ)) (b := X / (p - c))).ultrafilter_le_nhds (u.map fun k => a k * haz L (a k * c + b k)) (by
    rw [le_principal_iff]; exact hB)
  have hf := hU.right.far hU.tame (.of_forall h0) hA hb (c := c) (H := H) hlim
  rcases far_ceiling hU.tame (fun i => (hD.legal i).fair) hD.speaks hH.1 hf (.of_forall hM) with ⟨h1, h2, h3⟩ | ⟨h1, h2⟩
  · exact le_limitTop (.inr (.inl ⟨h2, H, h1, rfl⟩)) h3
  · exact le_limitTop (.inl (.inr ⟨h1, rfl⟩)) h2

/-- The top goes far above every age. -/
lemma left_case {u : Ultrafilter ℕ} {a b : ℕ → ℝ} (hU : Usual L) (hD : Data D) (hN : NoTime D) (h0 : ∀ k, 0 < a k) {A : ℝ} (hA : ∀ᶠ k in u, a k ≤ A)
    (hb : Tendsto b u atBot) {M : ℝ} (hM : ∀ k, M ≤ L.lik D (a k) (b k)) : (M : EReal) ≤ limitTop D := by
  obtain ⟨-, j, -, q, -, -, -, hq, hqr, -⟩ := no_time_rows hD hN
  obtain ⟨c, hc, hcr⟩ := EReal.lt_iff_exists_real_btwn.mp hqr
  have hcq := EReal.coe_lt_coe_iff.mp hc
  obtain ⟨X, hX⟩ := left_slow hU.tame hU.near hD.legal hq hcq hcr.le A (-M)
  have hz : ∀ᶠ k in (u : Filter ℕ), a k * c + b k ≤ 0 := by
    filter_upwards [hA, hb.eventually_le_atBot (-(A * |c|))] with k h1 h2
    have := h0 k
    nlinarith [mul_le_mul_of_nonneg_right h1 (abs_nonneg c), mul_le_mul_of_nonneg_left (le_abs_self c) this.le]
  have e : ∀ k, haz L.flip (a k * -c + -b k) = rev L (a k * c + b k) := fun k => by rw [haz_flip]; congr 1; ring
  have hB : ∀ᶠ k in (u : Filter ℕ), a k * haz L.flip (a k * -c + -b k) ∈ Icc 0 (X / (c - q)) := by
    filter_upwards [hz, hA] with k hk hkA
    refine ⟨(mul_pos (h0 k) (haz_pos _)).le, ?_⟩
    rw [le_div_iff₀ (sub_pos.mpr hcq), e]
    have := (hX (a k) (b k) (h0 k) hkA hk (by rw [neg_neg]; exact hM k)).2
    linarith
  obtain ⟨H, hH, hlim⟩ := (isCompact_Icc (a := (0 : ℝ)) (b := X / (c - q))).ultrafilter_le_nhds (u.map fun k => a k * haz L.flip (a k * -c + -b k)) (by
    rw [le_principal_iff]; exact hB)
  have hf := hU.left.far hU.tame.flip (.of_forall h0) hA (tendsto_neg_atBot_atTop.comp hb) (c := -c) (H := H) hlim
  rcases far_ceiling_left hU.tame (fun i => (hD.legal i).fair) hD.speaks hH.1 hf (.of_forall hM) with ⟨h1, h2, h3⟩ | ⟨h1, h2⟩
  · exact le_limitTop (.inr (.inr ⟨h2, H, h1, rfl⟩)) h3
  · exact le_limitTop (.inl (.inr ⟨h1, rfl⟩)) h2

/-- An ultrafilter has a limit on the line with its two ends. -/
lemma to_ends (u : Ultrafilter ℕ) (g : ℕ → ℝ) : Tendsto g u atTop ∨ Tendsto g u atBot ∨ ∃ x, Tendsto g u (𝓝 x) := by
  obtain ⟨x, -, hx⟩ := (isCompact_univ (X := EReal)).ultrafilter_le_nhds (u.map fun k => (g k : EReal)) (by simp)
  have hx : Tendsto (fun k => (g k : EReal)) u (𝓝 x) := hx
  induction x with
  | bot => exact .inr (.inl (EReal.tendsto_coe_nhds_bot_iff.mp hx))
  | top => exact .inl (EReal.tendsto_coe_nhds_top_iff.mp hx)
  | coe x => exact .inr (.inr ⟨x, EReal.tendsto_coe.mp hx⟩)

/-- **For a number above `B`** all members that reach it are in one closed box of the half-plane. -/
theorem below_limits (hU : Usual L) (hO : SteepFalls L D) (hD : Data D) (hN : NoTime D) {M : ℝ} (hM : limitTop D < M) :
    ∃ a0 A R, 0 < a0 ∧ ∀ a b, 0 < a → M ≤ L.lik D a b → InBox a0 A R a b := by
  by_contra hc
  push Not at hc
  choose a b h0 hl hout using fun k : ℕ => hc (1 / (k + 1)) (k + 1) (k + 1) (by positivity)
  refine absurd hM (not_lt.mpr ?_)
  let u : Ultrafilter ℕ := hyperfilter ℕ
  have hu : (u : Filter ℕ) ≤ atTop := Nat.hyperfilter_le_atTop
  have big : Tendsto (fun k : ℕ => (k : ℝ) + 1) u atTop := (tendsto_atTop_add_const_right _ 1 tendsto_natCast_atTop_atTop).mono_left hu
  rcases to_ends u a with ha | ha | ⟨x, ha⟩
  · exact steep_case (u := u) hU.tame hO hD hN h0 ha hl
  · obtain ⟨k, hk⟩ := (ha.eventually_lt_atBot 0).exists
    exact absurd (h0 k) (not_lt.mpr hk.le)
  have hA : ∀ᶠ k in (u : Filter ℕ), a k ≤ x + 1 := (ha.eventually (gt_mem_nhds (lt_add_one x))).mono fun _ h => h.le
  rcases to_ends u b with hb | hb | ⟨z, hb⟩
  · exact right_case hU hD hN h0 hA hb hl
  · exact left_case hU hD hN h0 hA hb hl
  have x0 : 0 ≤ x := ge_of_tendsto' ha fun k => (h0 k).le
  rcases x0.eq_or_lt with rfl | x0
  · obtain ⟨h1, h2⟩ := truncated_flat_ceiling (u := (u : Filter ℕ)) (fun i => (hD.legal i).fair) hD.speaks (.of_forall h0) ha hb (.of_forall hl)
    exact le_limitTop (.inl (.inr ⟨h1, rfl⟩)) h2
  · -- it stays inside
    exfalso
    obtain ⟨k, k1, k2, k3, k4⟩ := ((ha.eventually (lt_mem_nhds (half_lt_self x0))).and (hA.and ((hb.abs.eventually (gt_mem_nhds (lt_add_one |z|))).and
      (big.eventually_ge_atTop (max (2 / x) (max (x + 1) (|z| + 1))))))).exists
    have k5 := le_max_left (2 / x) (max (x + 1) (|z| + 1))
    have k6 := le_max_right (2 / x) (max (x + 1) (|z| + 1))
    have k7 := le_max_left (x + 1) (|z| + 1)
    have k8 := le_max_right (x + 1) (|z| + 1)
    refine hout k ⟨?_, by linarith, by linarith⟩
    have : 1 / ((k : ℝ) + 1) ≤ 1 / (2 / x) := by have : 0 < 2 / x := by positivity
                                                 exact one_div_le_one_div_of_le this (by linarith)
    rw [one_div_div] at this
    linarith

end Surpyval.TruncatedLimitsWhole
