import SurpyvalProofs.TruncatedTiltCorner

/-!
# The limits of the Gamma and the Beta, and of the InverseGaussian

`level_ends`, `falling_ends`: what the log-likelihood tends to on every way out, for the first parts of **Theorems 13 and 14** of `docs/proofs/truncated.rst`: with `w` level (Gamma, Beta), and with `w` falling
(InverseGaussian). The families themselves are in `TruncatedOther.lean`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedTiltLimits

open TruncatedDefinitions TruncatedTilt TruncatedMembers TruncatedTiltMembers TruncatedTiltLaws TruncatedLimits TruncatedLimitsRight TruncatedLimitsCeiling TruncatedTouch TruncatedGoesOut
  TruncatedLimitsWhole TruncatedEnough TruncatedFour TruncatedTiltEdges TruncatedTiltCorner

variable {T : Tilt} {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-! ## Steep members -/

/-- One line for all rows on what they gain. -/
lemma common_gain (h : Shape T) (hD : ∀ i, (D i).Legal) : ∃ K, 1 ≤ K ∧ ∀ i, ∀ θ : Inside, T.add θ (D i) ≤ (D i).n * log (K * (1 + (θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2)) := by
  classical
  have ex : ∀ i, ∃ K, 0 < K ∧ ∀ θ : Inside, ∀ y, (D i).seen = .at y → exp (T.psi θ y) ≤ K * (1 + (θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2) * T.mass θ (D i).l (D i).r := fun i => by
    by_cases hk : ∃ y, (D i).seen = .at y
    · obtain ⟨y, e⟩ := hk
      have hl := hD i
      have : (D i).l < (y : EReal) ∧ (y : EReal) ≤ (D i).r := by
        revert hl e; generalize D i = row; intro e hl
        obtain ⟨seen, l, r, n⟩ := row
        obtain rfl : seen = .at y := e
        exact hl.2
      obtain ⟨K, hK, hb⟩ := tilt_gain h.toSlopes this.1 this.2
      refine ⟨K, hK, fun θ y' e' => ?_⟩
      obtain rfl : y = y' := by rw [e] at e'; simpa using e'
      exact hb θ (inner_corner θ.2) (whole h θ.2 _ _)
    · exact ⟨1, one_pos, fun θ y e => absurd ⟨y, e⟩ hk⟩
  choose K hK hb using ex
  have s0 : 0 ≤ ∑ i, K i := Finset.sum_nonneg fun i _ => (hK i).le
  refine ⟨1 + ∑ i, K i, by linarith, fun i θ => ?_⟩
  have hF := (hD i).fair
  have W : 1 ≤ 1 + (θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2 := by linarith [θ.2.1, θ.2.2]
  have big : 1 ≤ (1 + ∑ i, K i) * (1 + (θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2) := one_le_mul_of_one_le_of_one_le (by linarith) W
  by_cases hk : ∃ y, (D i).seen = .at y
  · obtain ⟨y, e⟩ := hk
    have w := mass_pos hF.window (whole h θ.2 (D i).l (D i).r)
    have h1 : exp (T.psi θ y) ≤ (1 + ∑ i, K i) * (1 + (θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2) * T.mass θ (D i).l (D i).r := by
      refine (hb i θ y e).trans ?_
      have : K i ≤ 1 + ∑ i, K i := by have := Finset.single_le_sum (fun i _ => (hK i).le) (Finset.mem_univ i); linarith
      gcongr
    have h2 := log_le_log (exp_pos _) h1
    rw [log_mul (by linarith) w.ne'] at h2
    unfold Tilt.add
    refine mul_le_mul_of_nonneg_left ?_ hF.weight.le
    rw [e]; simp only [Tilt.seen]; linarith
  · exact (tilt_add_le h hF (fun y e => hk ⟨y, e⟩) θ).trans (mul_nonneg hF.weight.le (log_nonneg big))

section
variable {α : Type*} {u : Filter α} {θ : α → Inside}

/-- One row that loses a multiple of `u + v` is enough. -/
lemma loser (h : Shape T) (hD : ∀ i, (D i).Legal) [u.NeBot] (hW : Tendsto (fun k => (θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) u atTop) {M : ℝ} (hM : ∀ᶠ k in u, M ≤ T.lik D (θ k)) (j : ι)
    {a c : ℝ} (ha : 0 < a) (hj : ∀ᶠ k in u, T.add (θ k) (D j) ≤ (D j).n * (-(a * ((θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2)) + c)) : False := by
  classical
  obtain ⟨K, hK, hg⟩ := common_gain h hD
  have hn := (hD j).1
  set N := ∑ i, (D i).n with hN
  -- a line outweighs the logarithm
  have lim : Tendsto (fun w : ℝ => (D j).n * (-(a * w) + c) + N * log (K * (1 + w))) atTop atBot := by
    have h1 : Tendsto (fun w : ℝ => log (1 + w) / (1 + w)) atTop (𝓝 0) :=
      (isLittleO_log_id_atTop.tendsto_div_nhds_zero).comp (tendsto_atTop_add_const_left atTop 1 tendsto_id)
    have h2 : Tendsto (fun w : ℝ => -((D j).n * a) + N * (log (1 + w) / (1 + w))) atTop (𝓝 (-((D j).n * a) + N * 0)) := (h1.const_mul _).const_add _
    rw [mul_zero, add_zero] at h2
    have h3 := (h2.neg_mul_atTop (neg_neg_of_pos (mul_pos hn ha)) (tendsto_atTop_add_const_left atTop 1 tendsto_id)).atBot_add (tendsto_const_nhds (x := (D j).n * a + (D j).n * c + N * log K))
    refine h3.congr' ?_
    filter_upwards [eventually_ge_atTop 0] with w hw
    have : 0 < 1 + w := by linarith
    simp only [id]
    rw [log_mul (by linarith) this.ne']; field_simp; ring
  obtain ⟨k, k1, k2, k3⟩ := (hM.and (hj.and ((lim.comp hW).eventually_lt_atBot M))).exists
  have e : T.lik D (θ k) = T.add (θ k) (D j) + ∑ i ∈ Finset.univ.erase j, T.add (θ k) (D i) := (Finset.add_sum_erase _ _ (Finset.mem_univ j)).symm
  have W : 0 < (θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2 := add_pos (θ k).2.1 (θ k).2.2
  have l0 : 0 ≤ log (K * (1 + ((θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2))) := log_nonneg (one_le_mul_of_one_le_of_one_le hK (by linarith))
  have s := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ.erase j) => hg i (θ k)
  rw [← Finset.sum_mul, add_assoc] at s
  have s2 : ∑ i ∈ Finset.univ.erase j, (D i).n ≤ N := Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _) fun i _ _ => (hD i).1.le
  have s3 := mul_le_mul_of_nonneg_right s2 l0
  simp only [Function.comp_apply] at k3
  linarith

/-- Where the density falls fast at a time before the start of a row inside its window, that row loses. -/
lemma no_fall (h : Shape T) (hD : ∀ i, (D i).Legal) [u.NeBot] (hW : Tendsto (fun k => (θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) u atTop) {M : ℝ} (hM : ∀ᶠ k in u, M ≤ T.lik D (θ k)) {i : ι} {p y κ w : ℝ}
    (hp : (D i).starts = p) (hl : (D i).l < p) (hy : y < p) (hκ : 0 < κ) (hs : ∀ᶠ k in u, h.slope (θ k) y ≤ -(κ * ((θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) - w)) : False := by
  obtain ⟨x, hx, hxp⟩ := EReal.lt_iff_exists_real_btwn.mp hl
  have hxp := EReal.coe_lt_coe_iff.mp hxp
  set c := max x y with hc
  have hcp : c < p := max_lt hxp hy
  have hlc : (D i).l ≤ c := hx.le.trans (EReal.coe_le_coe_iff.mpr (le_max_left _ _))
  have hd : 0 < p - c := by linarith
  have hF := (hD i).fair
  refine loser h hD hW hM i (a := κ * (p - c) / 2) (c := w * (p - c) / 2 + |log (2 / (p - c))|) (by positivity) ?_
  filter_upwards [hs, (hW.const_mul_atTop hκ).eventually_ge_atTop w] with k k1 k2
  set R := κ * ((θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) - w with hR
  have R0 : 0 ≤ R := by linarith
  have hθ := inner_corner (θ k).2
  obtain ⟨f1, f2⟩ := far_right h.toSlopes hθ (whole h (θ k).2 (D i).l (D i).r) R0 ((h.slope_anti hθ (le_max_right x y)).trans k1) hlc hcp
  have wp := mass_pos hF.window (whole h (θ k).2 (D i).l (D i).r)
  unfold Tilt.add
  refine mul_le_mul_of_nonneg_left ?_ hF.weight.le
  have e : -(κ * (p - c) / 2 * ((θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2)) + (w * (p - c) / 2 + |log (2 / (p - c))|) = -(R * (p - c) / 2) + |log (2 / (p - c))| := by rw [hR]; ring
  rw [e]
  cases es : (D i).seen with
  | «at» z =>
    obtain rfl : z = p := by rw [LineRow.starts, es] at hp; exact EReal.coe_eq_coe_iff.mp hp
    have := log_le_log (exp_pos _) (f2 (hp ▸ hF.order.trans hF.last))
    rw [log_mul (by positivity) wp.ne', log_mul (by positivity) (exp_pos _).ne'] at this
    simp only [log_exp] at this
    have := le_abs_self (log (2 / (z - c)))
    simp only [Tilt.seen, log_exp]; linarith
  | within p' q =>
    obtain rfl : p' = p := by rw [LineRow.starts, es] at hp; exact hp
    have hq : q ≤ (D i).r := by have := hF.last; rwa [LineRow.stops, es] at this
    have := log_le_log (mass_pos (hF.range p q es) (whole h (θ k).2 p q)) (f1 q hq)
    rw [log_mul (exp_pos _).ne' wp.ne', log_exp] at this
    have := abs_nonneg (log (2 / (p - c)))
    have := mul_nonneg R0 hd.le
    simp only [Tilt.seen]; linarith

/-- And the mirror image. -/
lemma no_rise (h : Shape T) (hD : ∀ i, (D i).Legal) [u.NeBot] (hW : Tendsto (fun k => (θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) u atTop) {M : ℝ} (hM : ∀ᶠ k in u, M ≤ T.lik D (θ k)) {i : ι} {q y κ w : ℝ}
    (hq : (D i).stops = q) (hr : (q : EReal) < (D i).r) (hy : q < y) (hκ : 0 < κ) (hs : ∀ᶠ k in u, κ * ((θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) - w ≤ h.slope (θ k) y) : False := by
  obtain ⟨x, hx, hxr⟩ := EReal.lt_iff_exists_real_btwn.mp hr
  have hx := EReal.coe_lt_coe_iff.mp hx
  set c := min x y with hc
  have hcp : q < c := lt_min hx hy
  have hrc : (c : EReal) ≤ (D i).r := (EReal.coe_le_coe_iff.mpr (min_le_left _ _)).trans hxr.le
  have hd : 0 < c - q := by linarith
  have hF := (hD i).fair
  refine loser h hD hW hM i (a := κ * (c - q) / 2) (c := w * (c - q) / 2 + |log (2 / (c - q))|) (by positivity) ?_
  filter_upwards [hs, (hW.const_mul_atTop hκ).eventually_ge_atTop w] with k k1 k2
  set R := κ * ((θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) - w with hR
  have R0 : 0 ≤ R := by linarith
  have hθ := inner_corner (θ k).2
  obtain ⟨f1, f2⟩ := far_left h.toSlopes hθ (whole h (θ k).2 (D i).l (D i).r) R0 (k1.trans (h.slope_anti hθ (min_le_right x y))) hrc hcp
  have wp := mass_pos hF.window (whole h (θ k).2 (D i).l (D i).r)
  unfold Tilt.add
  refine mul_le_mul_of_nonneg_left ?_ hF.weight.le
  have e : -(κ * (c - q) / 2 * ((θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2)) + (w * (c - q) / 2 + |log (2 / (c - q))|) = -(R * (c - q) / 2) + |log (2 / (c - q))| := by rw [hR]; ring
  rw [e]
  cases es : (D i).seen with
  | «at» z =>
    obtain rfl : z = q := by rw [LineRow.stops, es] at hq; exact EReal.coe_eq_coe_iff.mp hq
    have hl : (D i).l ≤ z := by have := hF.first; rwa [LineRow.starts, es] at this
    have := log_le_log (exp_pos _) (f2 hl)
    rw [log_mul (by positivity) wp.ne', log_mul (by positivity) (exp_pos _).ne'] at this
    simp only [log_exp] at this
    have := le_abs_self (log (2 / (c - z)))
    simp only [Tilt.seen, log_exp]; linarith
  | within p q' =>
    obtain rfl : q' = q := by rw [LineRow.stops, es] at hq; exact hq
    have hp : (D i).l ≤ p := by have := hF.first; rwa [LineRow.starts, es] at this
    have := log_le_log (mass_pos (hF.range p q es) (whole h (θ k).2 p q)) (f1 p hp)
    rw [log_mul (exp_pos _).ne' wp.ne', log_exp] at this
    have := abs_nonneg (log (2 / (c - q)))
    have := mul_nonneg R0 hd.le
    simp only [Tilt.seen]; linarith

end

/-- **Members with `u + v` ever larger** end no higher than `T`, where one time is touched from both sides, and else at minus infinity. -/
theorem steep_ceiling (h : Shape T) (hD : Data D) (hN : NoTime D) {α : Type*} {u : Ultrafilter α} {θ : α → Inside} (hW : Tendsto (fun k => (θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) u atTop) {M : ℝ}
    (hM : ∀ᶠ k in (u : Filter α), M ≤ T.lik D (θ k)) : ∃ c : ℝ, Touched D c ∧ M ≤ split (endWeight D c) (startWeight D c) := by
  obtain ⟨i, j, p, q, hqp, hp, hlp, hq, hqr, hN⟩ := no_time_rows hD hN
  -- of two times one is steep, always the same in the end
  have two : ∀ x y : ℝ, x < y → ∃ κ, 0 < κ ∧ ((∀ᶠ k in (u : Filter α), κ * ((θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) - |h.w'| ≤ h.slope (θ k) x) ∨
      ∀ᶠ k in (u : Filter α), h.slope (θ k) y ≤ -(κ * ((θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) - |h.w'|)) := fun x y hxy => by
    obtain ⟨κ, hκ, hs⟩ := h.steep_somewhere hxy
    exact ⟨κ, hκ, Ultrafilter.eventually_or.mp (.of_forall fun k => hs _ (inner_corner (θ k).2))⟩
  rcases hN with hN | ⟨rfl, hc⟩
  · obtain ⟨i, j, p, q, hqp, hp, hlp, hq, hqr⟩ := apart_rows hD.legal hN
    obtain ⟨κ, hκ, hs | hs⟩ := two ((2 * q + p) / 3) ((q + 2 * p) / 3) (by linarith)
    · exact (no_rise h hD.legal hW hM hq hqr (by linarith) hκ hs).elim
    · exact (no_fall h hD.legal hW hM hp hlp (by linarith) hκ hs).elim
  · refine ⟨p, hc, ?_⟩
    have grow : ∀ κ : ℝ, 0 < κ → Tendsto (fun k => κ * ((θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) - |h.w'|) u atTop := fun κ hκ => tendsto_atTop_add_const_right _ _ (hW.const_mul_atTop hκ)
    have small : ∀ {d : ℝ}, 0 < d → ∀ {g : α → ℝ}, Tendsto g u atTop → Tendsto (fun k => exp (-(g k * d))) u (𝓝 0) := fun hd g hg =>
      tendsto_exp_neg_atTop_nhds_zero.comp (hg.atTop_mul_const hd)
    refine members_gather_ceiling (u := (u : Filter α)) (M := fun k => h.member (θ k)) hD hc (fun x hx => ?_) (fun x hx => ?_) (hM.mono fun k hk => by rwa [member_lik h hD.legal])
    · obtain ⟨κ, hκ, hs | hs⟩ := two ((2 * x + p) / 3) ((x + 2 * p) / 3) (by linarith)
      · refine squeeze_zero' (.of_forall fun k => (h.member (θ k)).nonneg _) ?_ (small (show 0 < (2 * x + p) / 3 - x by linarith) (grow κ hκ))
        filter_upwards [hs, (grow κ hκ).eventually_ge_atTop 0] with k k1 k2
        have := (far_left h.toSlopes (inner_corner (θ k).2) (whole h (θ k).2 ⊥ ⊤) k2 k1 le_top (show x < (2 * x + p) / 3 by linarith)).1 ⊥ le_rfl
        simp only [Shape.member]; rwa [div_le_iff₀ (total_pos h (θ k))]
      · exact (no_fall h hD.legal hW hM hp hlp (by linarith) hκ hs).elim
    · obtain ⟨κ, hκ, hs | hs⟩ := two ((x + 2 * p) / 3) ((2 * x + p) / 3) (by linarith)
      · exact (no_rise h hD.legal hW hM hq hqr (by linarith) hκ hs).elim
      · have : Tendsto (fun k => 1 - (h.member (θ k)).upTo (x : ℝ)) u (𝓝 0) := by
          refine squeeze_zero' (.of_forall fun k => sub_nonneg.mpr ((h.member (θ k)).le_one _)) ?_ (small (show 0 < x - (2 * x + p) / 3 by linarith) (grow κ hκ))
          filter_upwards [hs, (grow κ hκ).eventually_ge_atTop 0] with k k1 k2
          have := (far_right h.toSlopes (inner_corner (θ k).2) (whole h (θ k).2 ⊥ ⊤) k2 k1 bot_le (show (2 * x + p) / 3 < x by linarith)).1 ⊤ le_rfl
          rw [member_over]; rwa [div_le_iff₀ (total_pos h (θ k))]
        simpa using this.const_sub 1

/-! ## Ways out -/

lemma out_of_edge {α : Type*} {u : Filter α} {θ : α → Inside} {θ₀ : ℝ × ℝ} (h0 : θ₀ ∉ Inside) (hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀)) : Tendsto θ u (cocompact Inside) := by
  refine (hasBasis_cocompact.tendsto_right_iff).mpr fun K hK => ?_
  have hc := (hK.image continuous_subtype_val).isClosed
  have : θ₀ ∉ ((↑) : Inside → ℝ × ℝ) '' K := fun ⟨x, _, e⟩ => h0 (e ▸ x.2)
  filter_upwards [(hθ.mono_right nhdsWithin_le_nhds).eventually (hc.isOpen_compl.mem_nhds this)] with k hk h'
  exact hk ⟨θ k, h', rfl⟩

lemma out_of_large {α : Type*} {u : Filter α} {θ : α → Inside} (hW : Tendsto (fun k => (θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) u atTop) : Tendsto θ u (cocompact Inside) := by
  refine (hasBasis_cocompact.tendsto_right_iff).mpr fun K hK => ?_
  obtain ⟨B, hB⟩ := (hK.image (f := fun θ : Inside => (θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2) (by fun_prop)).bddAbove
  filter_upwards [hW.eventually_gt_atTop B] with k hk h'
  exact absurd (hB ⟨θ k, h', rfl⟩) (not_le.mpr hk)

lemma out_of_gathers (h : Shape T) {α : Type*} {u : Filter α} {θ : α → Inside} {t z : ℝ} (hG : Gathers u (fun k => h.member (θ k)) t z) : Tendsto θ u (cocompact Inside) := by
  refine (hasBasis_cocompact.tendsto_right_iff).mpr fun K hK => ?_
  rcases K.eq_empty_or_nonempty with rfl | hne
  · exact .of_forall fun k => notMem_empty _
  obtain ⟨m, -, hm⟩ := hK.exists_isMinOn hne (share_cont h (t - 1)).continuousOn
  filter_upwards [(hG.low (x := ((t - 1 : ℝ) : EReal)) (EReal.coe_lt_coe_iff.mpr (sub_one_lt t))).eventually (gt_mem_nhds ((h.member m).pos (t - 1)))] with k hk h'
  exact absurd (isMinOn_iff.mp hm _ h') (not_le.mpr hk)

lemma near_of {f : Inside → ℝ} {α : Type*} {u : Filter α} [u.NeBot] {θ : α → Inside} (ho : Tendsto θ u (cocompact Inside)) {y : ℝ} (hy : ∀ᶠ k in u, y < f (θ k)) : ∃ᶠ x in cocompact Inside, y < f x :=
  ho.frequently hy.frequently

/-- `T` is come near to. -/
lemma touch_way (h : Shape T) (hD : Data D) {c : ℝ} (hc : Touched D c) {y : ℝ} (hy : y < split (endWeight D c) (startWeight D c)) : ∃ᶠ θ : Inside in cocompact Inside, y < T.lik D θ := by
  obtain ⟨θ, z, hG, hl⟩ := member_touch_near (F := h.member) hD hc (tilt_gatherer h c)
  refine near_of (out_of_gathers h hG) ((hl.eventually (lt_mem_nhds hy)).mono fun k hk => ?_)
  rwa [member_lik h hD.legal] at hk

/-- Every edge point is come near to. -/
lemma edge_way {θ₀ : ℝ × ℝ} (h0 : θ₀ ∈ Corner) : ∃ θ : ℕ → Inside, Tendsto (fun k => (θ k : ℝ × ℝ)) atTop (𝓝[Inside] θ₀) := by
  have lim : Tendsto (fun k : ℕ => 1 / ((k : ℝ) + 1)) atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
  refine ⟨fun k => ⟨(θ₀.1 + 1 / ((k : ℝ) + 1), θ₀.2 + 1 / ((k : ℝ) + 1)), add_pos_of_nonneg_of_pos h0.1 (by positivity), add_pos_of_nonneg_of_pos h0.2 (by positivity)⟩,
    tendsto_nhdsWithin_iff.mpr ⟨?_, .of_forall fun k => ⟨add_pos_of_nonneg_of_pos h0.1 (by positivity), add_pos_of_nonneg_of_pos h0.2 (by positivity)⟩⟩⟩
  have := (lim.const_add θ₀.1).prodMk_nhds (lim.const_add θ₀.2)
  simpa using this

/-- The log-likelihood is continuous in the parameters. -/
lemma tilt_lik_cont (h : Shape T) (hD : ∀ i, (D i).Legal) : Continuous fun θ : Inside => T.lik D θ := by
  refine continuous_iff_continuousAt.mpr fun θ => ?_
  exact proper_tends h (fun i => (hD i).fair) (inner_corner θ.2) θ.2.1 (.inl θ.2.2) (u := 𝓝 θ) (θ := id)
    (tendsto_nhdsWithin_iff.mpr ⟨continuous_subtype_val.continuousAt, .of_forall fun θ => θ.2⟩)

instance : LocallyCompactSpace Inside := isOpen_inner.locallyCompactSpace

/-- The ways to go out, by an ultrafilter. -/
lemma ways {α : Type*} (u : Ultrafilter α) (θ : α → Inside) (ho : Tendsto θ u (cocompact Inside)) :
    Tendsto (fun k => (θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) u atTop ∨ ∃ θ₀ ∈ Corner, θ₀ ∉ Inside ∧ Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀) := by
  have no_bot : ∀ g : α → ℝ, (∀ k, 0 < g k) → ¬ Tendsto g u atBot := fun g hg h => by
    obtain ⟨k, hk⟩ := (h.eventually_lt_atBot 0).exists; exact absurd (hg k) (not_lt.mpr hk.le)
  rcases ultra_ends u (fun k => (θ k : ℝ × ℝ).1) with h1 | h1 | ⟨x, h1⟩
  · exact .inl (tendsto_atTop_mono (fun k => by linarith [(θ k).2.2]) h1)
  · exact absurd h1 (no_bot _ fun k => (θ k).2.1)
  rcases ultra_ends u (fun k => (θ k : ℝ × ℝ).2) with h2 | h2 | ⟨y, h2⟩
  · exact .inl (tendsto_atTop_mono (fun k => by linarith [(θ k).2.1]) h2)
  · exact absurd h2 (no_bot _ fun k => (θ k).2.2)
  have lim : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] (x, y)) := tendsto_nhdsWithin_iff.mpr ⟨h1.prodMk_nhds h2, .of_forall fun k => (θ k).2⟩
  refine .inr ⟨(x, y), ⟨ge_of_tendsto' h1 fun k => (θ k).2.1.le, ge_of_tendsto' h2 fun k => (θ k).2.2.le⟩, fun hin => ?_, lim⟩
  have : Tendsto θ u (𝓝 (⟨(x, y), hin⟩ : Inside)) := tendsto_subtype_rng.mpr (lim.mono_right nhdsWithin_le_nhds)
  exact out_not_near (u := (u : Filter α).map θ) ho ⟨(x, y), hin⟩ this

/-! ## With `w` level -/

/-- The values of the Gamma and the Beta: `T`, the flat law, the law that falls, `u = 0 < v`, and the one that rises, `v = 0 < u`. -/
def levelValues (T : Tilt) (D : ι → LineRow) : Set EReal :=
  {x | ∃ c : ℝ, Touched D c ∧ x = (split (endWeight D c) (startWeight D c) : ℝ)} ∪ {x | FlatAllowed D ∧ x = (flatValue D : ℝ)} ∪
    ({x | FallAllowed D ∧ ∃ v : ℝ, 0 < v ∧ x = (fallEdge T D v : ℝ)} ∪ {x | RiseAllowed D ∧ ∃ u : ℝ, 0 < u ∧ x = (riseEdge T D u : ℝ)})

noncomputable def levelTop (T : Tilt) (D : ι → LineRow) : EReal := sSup (levelValues T D)

theorem level_ends (h : Shape T) (hw : h.w' = 0) (hD : Data D) (hN : NoTime D) : Ends (fun θ : Inside => T.lik D θ) (levelTop T D) := by
  have hF := fun i => (hD.legal i).fair
  have le : ∀ {M x : ℝ}, (x : EReal) ∈ levelValues T D → M ≤ x → (M : EReal) ≤ levelTop T D := fun h hM => (EReal.coe_le_coe_iff.mpr hM).trans (le_sSup h)
  constructor
  · refine fun M hM => below_of_ultra (fun u hu hl => ?_) hM
    rcases ways u id (show Tendsto id (u : Filter Inside) (cocompact Inside) from hu) with hW | ⟨θ₀, h0, hn, hθ⟩
    · obtain ⟨c, hc, hb⟩ := steep_ceiling h hD hN (θ := id) hW hl
      exact le (.inl (.inl ⟨c, hc, rfl⟩)) hb
    · rcases h0.1.eq_or_lt with e1 | e1 <;> rcases h0.2.eq_or_lt with e2 | e2
      · have : θ₀ = (0, 0) := Prod.ext e1.symm e2.symm
        rw [this] at hθ
        obtain ⟨h1, h2⟩ := corner_ceiling h hw hθ hF hD.speaks hl
        exact le (.inl (.inr ⟨h1, rfl⟩)) h2
      · obtain ⟨h1, h2⟩ := fall_ceiling h hF h0 e1.symm (.inl e2) hθ hl
        exact le (.inr (.inl ⟨h1, _, e2, rfl⟩)) h2
      · obtain ⟨h1, h2⟩ := rise_ceiling h hw hF h0 e1 e2.symm hθ hl
        exact le (.inr (.inr ⟨h1, _, e1, rfl⟩)) h2
      · exact absurd ⟨e1, e2⟩ hn
  · intro y hy
    obtain ⟨x, hx, hyx⟩ := lt_sSup_iff.mp hy
    rcases hx with (⟨c, hc, rfl⟩ | ⟨hA, rfl⟩) | (⟨hA, v, hv, rfl⟩ | ⟨hA, v, hv, rfl⟩) <;> have hyx := EReal.coe_lt_coe_iff.mp hyx
    · exact touch_way h hD hc hyx
    · obtain ⟨θ, hθ, hl⟩ := corner_near h hw hF hD.speaks hA hyx
      exact near_of (out_of_edge (fun h => lt_irrefl _ h.1) hθ) hl
    · obtain ⟨θ, hθ⟩ := edge_way (θ₀ := (0, v)) ⟨le_rfl, hv.le⟩
      exact near_of (out_of_edge (fun h => lt_irrefl _ h.1) hθ) ((fall_near h hF ⟨le_rfl, hv.le⟩ rfl (.inl hv) hθ hA).eventually (lt_mem_nhds hyx))
    · obtain ⟨θ, hθ⟩ := edge_way (θ₀ := (v, 0)) ⟨hv.le, le_rfl⟩
      exact near_of (out_of_edge (fun h => lt_irrefl _ h.2) hθ) ((rise_near h hw hF ⟨hv.le, le_rfl⟩ hv rfl hθ hA).eventually (lt_mem_nhds hyx))

/-! ## With `w` falling -/

/-- The values of the InverseGaussian: `T`, the laws with `v = 0 < u`, which have all of their chance at finite ages, and those with `u = 0`, `v` any number from 0. -/
def fallingValues (T : Tilt) (D : ι → LineRow) : Set EReal :=
  {x | ∃ c : ℝ, Touched D c ∧ x = (split (endWeight D c) (startWeight D c) : ℝ)} ∪ {x | ∃ u : ℝ, 0 < u ∧ x = (T.lik D (u, 0) : ℝ)} ∪
    {x | FallAllowed D ∧ ∃ v : ℝ, 0 ≤ v ∧ x = (fallEdge T D v : ℝ)}

noncomputable def fallingTop (T : Tilt) (D : ι → LineRow) : EReal := sSup (fallingValues T D)

theorem falling_ends (h : Shape T) (hw : h.w' < 0) (hD : Data D) (hN : NoTime D) : Ends (fun θ : Inside => T.lik D θ) (fallingTop T D) := by
  have hF := fun i => (hD.legal i).fair
  have le : ∀ {M x : ℝ}, (x : EReal) ∈ fallingValues T D → M ≤ x → (M : EReal) ≤ fallingTop T D := fun h hM => (EReal.coe_le_coe_iff.mpr hM).trans (le_sSup h)
  constructor
  · refine fun M hM => below_of_ultra (fun u hu hl => ?_) hM
    rcases ways u id (show Tendsto id (u : Filter Inside) (cocompact Inside) from hu) with hW | ⟨θ₀, h0, hn, hθ⟩
    · obtain ⟨c, hc, hb⟩ := steep_ceiling h hD hN (θ := id) hW hl
      exact le (.inl (.inl ⟨c, hc, rfl⟩)) hb
    · rcases h0.1.eq_or_lt with e1 | e1
      · obtain ⟨h1, h2⟩ := fall_ceiling h hF h0 e1.symm (.inr hw) hθ hl
        exact le (.inr ⟨h1, _, h0.2, rfl⟩) h2
      · rcases h0.2.eq_or_lt with e2 | e2
        · have := ge_of_tendsto (proper_tends h hF h0 e1 (.inr hw) hθ) hl
          have e : θ₀ = (θ₀.1, 0) := Prod.ext rfl e2.symm
          rw [e] at this
          exact le (.inl (.inr ⟨_, e1, rfl⟩)) this
        · exact absurd ⟨e1, e2⟩ hn
  · intro y hy
    obtain ⟨x, hx, hyx⟩ := lt_sSup_iff.mp hy
    rcases hx with (⟨c, hc, rfl⟩ | ⟨v, hv, rfl⟩) | ⟨hA, v, hv, rfl⟩ <;> have hyx := EReal.coe_lt_coe_iff.mp hyx
    · exact touch_way h hD hc hyx
    · obtain ⟨θ, hθ⟩ := edge_way (θ₀ := (v, 0)) ⟨hv.le, le_rfl⟩
      exact near_of (out_of_edge (fun h => lt_irrefl _ h.2) hθ) ((proper_tends h hF ⟨hv.le, le_rfl⟩ hv (.inr hw) hθ).eventually (lt_mem_nhds hyx))
    · obtain ⟨θ, hθ⟩ := edge_way (θ₀ := (0, v)) ⟨le_rfl, hv⟩
      exact near_of (out_of_edge (fun h => lt_irrefl _ h.1) hθ) ((fall_near h hF ⟨le_rfl, hv⟩ rfl (.inr hw) hθ hA).eventually (lt_mem_nhds hyx))

end Surpyval.TruncatedTiltLimits
