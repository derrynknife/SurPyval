import SurpyvalProofs.TruncatedTiltEdges

/-!
# The corner and the steep members, for the Gamma, the Beta and the InverseGaussian

For Theorems 13 and 14 of `docs/proofs/truncated.rst`: next to `u = v = 0` where `w` is level (`corner_ceiling`, `corner_near`), and for members with `u + v` ever larger (`steep_ceiling`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedTiltCorner

open TruncatedDefinitions TruncatedTilt TruncatedMembers TruncatedTiltMembers TruncatedTiltLaws TruncatedLimits TruncatedLimitsRight TruncatedLimitsCeiling TruncatedTouch TruncatedGoesOut
  TruncatedLimitsWhole TruncatedEnough TruncatedFour TruncatedTiltEdges

variable {T : Tilt} {ι : Type*} [Fintype ι] {D : ι → LineRow}

section
variable {α : Type*} {u : Filter α} {θ : α → Inside}

lemma zero_corner : ((0, 0) : ℝ × ℝ) ∈ Corner := ⟨le_rfl, le_rfl⟩

lemma psi_zero (h : Shape T) (hw : h.w' = 0) (y : ℝ) : T.psi (0, 0) y = 0 := by simp [Tilt.psi, h.line, hw]

lemma mass_zero (h : Shape T) (hw : h.w' = 0) {p q : ℝ} (hpq : p ≤ q) : T.mass (0, 0) p q = q - p := by
  rw [mass_between, between_real]
  simp only [psi_zero h hw, exp_zero]
  rw [setIntegral_const, volume_real_Icc_of_le hpq]; simp

variable (h : Shape T) (hw : h.w' = 0) (hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] (0, 0)))

include h hw hθ

lemma corner_real {p q : ℝ} (hpq : p ≤ q) : Tendsto (fun k => T.mass (θ k) p q) u (𝓝 (q - p)) := by
  rw [← mass_zero h hw hpq]; exact (cont_real h zero_corner p q).tendsto.comp (to_corner hθ)

omit hw in
lemma corner_left (q : ℝ) : Tendsto (fun k => T.mass (θ k) ⊥ q) u atTop := (mass_left_infinite h zero_corner rfl q).comp hθ

lemma corner_right (p : ℝ) : Tendsto (fun k => T.mass (θ k) p ⊤) u atTop := (mass_right_infinite h zero_corner rfl hw p).comp hθ

/-- The integrals up to two times are as good as the same. -/
lemma corner_ratio_left (q : ℝ) : Tendsto (fun k => T.mass (θ k) ⊥ q / T.mass (θ k) ⊥ (0 : ℝ)) u (𝓝 1) := by
  have w := corner_left h hθ 0
  rcases le_total 0 q with hq | hq
  · have := ((corner_real h hw hθ hq).div_atTop w).const_add 1
    rw [add_zero] at this
    refine this.congr fun k => ?_
    have m := mass_split (T := T) (θ := θ k) bot_le (EReal.coe_le_coe_iff.mpr hq) (whole h (θ k).2 ⊥ q)
    have := (mass_pos (EReal.bot_lt_coe 0) (whole h (θ k).2 ⊥ (0 : ℝ))).ne'
    rw [← m]; field_simp
  · have := ((corner_real h hw hθ hq).div_atTop w).const_sub 1
    rw [sub_zero] at this
    refine this.congr fun k => ?_
    have m := mass_split (T := T) (θ := θ k) bot_le (EReal.coe_le_coe_iff.mpr hq) (whole h (θ k).2 ⊥ (0 : ℝ))
    have := (mass_pos (EReal.bot_lt_coe 0) (whole h (θ k).2 ⊥ (0 : ℝ))).ne'
    field_simp; linarith

lemma corner_ratio_right (p : ℝ) : Tendsto (fun k => T.mass (θ k) p ⊤ / T.mass (θ k) (0 : ℝ) ⊤) u (𝓝 1) := by
  have w := corner_right h hw hθ 0
  rcases le_total p 0 with hq | hq
  · have := ((corner_real h hw hθ hq).div_atTop w).const_add 1
    rw [add_zero] at this
    refine this.congr fun k => ?_
    have m := mass_split (T := T) (θ := θ k) (EReal.coe_le_coe_iff.mpr hq) le_top (whole h (θ k).2 p ⊤)
    have := (mass_pos (EReal.coe_lt_top 0) (whole h (θ k).2 (0 : ℝ) ⊤)).ne'
    rw [← m]; field_simp; ring
  · have := ((corner_real h hw hθ hq).div_atTop w).const_sub 1
    rw [sub_zero] at this
    refine this.congr fun k => ?_
    have m := mass_split (T := T) (θ := θ k) (EReal.coe_le_coe_iff.mpr hq) le_top (whole h (θ k).2 (0 : ℝ) ⊤)
    have := (mass_pos (EReal.coe_lt_top 0) (whole h (θ k).2 (0 : ℝ) ⊤)).ne'
    field_simp; linarith

/-- A window with an open end has ever more. -/
lemma corner_window {l r : EReal} (hlr : l < r) (ho : l = ⊥ ∨ r = ⊤) : Tendsto (fun k => T.mass (θ k) l r) u atTop := by
  obtain ⟨x, hx, hx'⟩ := EReal.lt_iff_exists_real_btwn.mp hlr
  rcases ho with rfl | rfl
  · exact tendsto_atTop_mono (fun k => mass_mono le_rfl hx'.le (whole h (θ k).2 _ _)) (corner_left h hθ x)
  · exact tendsto_atTop_mono (fun k => mass_mono hx.le le_rfl (whole h (θ k).2 _ _)) (corner_right h hw hθ x)

/-- A row with two finite ends in a window with an open end adds minus infinity. -/
lemma corner_lost {row : LineRow} (hF : Fair row) (ho : row.l = ⊥ ∨ row.r = ⊤) (h1 : row.starts ≠ ⊥) (h2 : row.stops ≠ ⊤) : Tendsto (fun k => T.add (θ k) row) u atBot := by
  refine tilt_atBot h hF ?_
  have w := corner_window h hw hθ hF.window ho
  cases e : row.seen with
  | «at» y => exact (psi_tends hθ y).div_atTop w
  | within p q =>
    have hpq := hF.range p q e
    rw [LineRow.starts, e] at h1; rw [LineRow.stops, e] at h2
    induction p with
    | bot => exact absurd rfl h1
    | top => exact absurd hpq not_top_lt
    | coe p => induction q with
      | bot => exact absurd hpq not_lt_bot
      | top => exact absurd rfl h2
      | coe q => exact (corner_real h hw hθ (EReal.coe_le_coe_iff.mp hpq.le)).div_atTop w

omit hw hθ in
open Classical in
/-- What the units without a window add, by the share before the time 0. -/
noncomputable def openShare (h : Shape T) (row : LineRow) (θ : Inside) : ℝ :=
  (if row.l = ⊥ ∧ row.r = ⊤ ∧ row.starts = ⊥ then row.n else 0) * log ((h.member θ).upTo (0 : ℝ)) + (if row.l = ⊥ ∧ row.r = ⊤ ∧ row.stops = ⊤ then row.n else 0) * log (1 - (h.member θ).upTo (0 : ℝ))

omit hθ in
/-- A row whose window has more after the range than it, which is nothing beside it. -/
lemma fills {seen : LineSeen} {l r : EReal} {n : ℝ} {p q : EReal} (hs : seen = .within p q) (hF : Fair ⟨seen, l, r, n⟩)
    (ho : Tendsto (fun k => (T.mass (θ k) l p + T.mass (θ k) q r) / T.mass (θ k) l r) u (𝓝 0)) : Tendsto (fun k => T.add (θ k) ⟨seen, l, r, n⟩) u (𝓝 0) := by
  subst hs
  have hpq := hF.range p q rfl
  have := ((ho.const_sub 1).log (by norm_num)).const_mul n
  rw [sub_zero, log_one, mul_zero] at this
  refine this.congr fun k => ?_
  have m1 := mass_split (T := T) (θ := θ k) (show l ≤ p from hF.first) (hpq.le.trans hF.last) (whole h (θ k).2 l r)
  have m2 := mass_split (T := T) (θ := θ k) hpq.le hF.last (whole h (θ k).2 p r)
  have w := mass_pos hF.window (whole h (θ k).2 l r)
  have s := mass_pos hpq (whole h (θ k).2 p q)
  simp only [LineRow.stops] at m1 m2 w
  simp only [Tilt.add, Tilt.seen]
  rw [← log_div s.ne' w.ne']; congr 2; field_simp; linarith

/-- Any other row, less what a unit without a window adds, tends to what it adds under the flat law. -/
lemma corner_row {row : LineRow} (hF : Fair row) (hs : row.Says) (hk : row.starts = ⊥ ∨ row.stops = ⊤ ∨ (row.l ≠ ⊥ ∧ row.r ≠ ⊤)) :
    Tendsto (fun k => T.add (θ k) row - openShare h row (θ k)) u (𝓝 (flatAdd row)) := by
  by_cases ho : row.l = ⊥ ∨ row.r = ⊤
  swap
  · -- a window with two ends
    obtain ⟨hl, hr⟩ := not_or.mp ho
    have e0 : ∀ k, openShare h row (θ k) = 0 := fun k => by simp [openShare, hl]
    have fin : ∀ {p q : EReal}, row.l ≤ p → q ≤ row.r → p < q → ∃ a b : ℝ, p = a ∧ q = b ∧ a ≤ b := fun {p q} h1 h2 h3 => by
      have p1 : p ≠ ⊥ := fun e => hl (le_bot_iff.mp (e ▸ h1))
      have q1 : q ≠ ⊤ := fun e => hr (top_le_iff.mp (e ▸ h2))
      refine ⟨p.toReal, q.toReal, (EReal.coe_toReal (h3.trans_le le_top).ne p1).symm, (EReal.coe_toReal q1 (bot_le.trans_lt h3).ne').symm, ?_⟩
      exact EReal.toReal_le_toReal h3.le p1 q1
    have key := tilt_add_tends h hθ hF fun p q h1 h2 h3 => by
      obtain ⟨a, b, rfl, rfl, hab⟩ := fin h1 h2 h3
      exact ⟨(cont_real h zero_corner a b).tendsto.comp (to_corner hθ), finite_real T _ a b⟩
    have e1 : T.add (0, 0) row = flatAdd row := by
      have m : ∀ {p q : EReal}, row.l ≤ p → q ≤ row.r → p < q → T.mass (0, 0) p q = q.toReal - p.toReal := fun h1 h2 h3 => by
        obtain ⟨a, b, rfl, rfl, hab⟩ := fin h1 h2 h3
        rw [mass_zero h hw hab]; rfl
      rw [flatAdd, if_neg ho, Tilt.add, m le_rfl le_rfl hF.window]
      cases e : row.seen with
      | «at» y => simp [Tilt.seen, flatLen, psi_zero h hw]
      | within p q =>
        have h1 := hF.first; have h2 := hF.last
        rw [LineRow.starts, e] at h1; rw [LineRow.stops, e] at h2
        simp only [Tilt.seen, flatLen]; rw [m h1 h2 (hF.range p q e)]
    rw [e1] at key
    simpa only [e0, sub_zero] using key
  · have hk' : row.starts = ⊥ ∨ row.stops = ⊤ := by
      rcases hk with k | k | k
      · exact .inl k
      · exact .inr k
      · exact absurd ho (not_or.mpr k)
    rw [flatAdd, if_pos ho]
    have w := corner_window h hw hθ hF.window ho
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => simp [LineRow.starts, LineRow.stops] at hk'
    | within p q =>
      have hpq := hF.range p q rfl
      have o1 := hF.first
      have o3 := hF.last
      simp only [LineRow.starts, LineRow.stops, LineRow.Says] at hk' hs o1 o3 ho w
      have total : ∀ k, 0 < T.mass (θ k) ⊥ ⊤ := fun k => total_pos h (θ k)
      rcases hk' with rfl | rfl
      · obtain rfl : l = ⊥ := le_bot_iff.mp o1
        have hqr : q < r := hs.resolve_left (lt_irrefl _)
        induction q with
        | bot => exact absurd hpq (lt_irrefl _)
        | top => exact absurd hqr not_top_lt
        | coe q =>
          by_cases hr : r = ⊤
          · subst hr
            have := ((corner_ratio_left h hw hθ q).log one_ne_zero).const_mul n
            rw [log_one, mul_zero] at this
            refine this.congr fun k => ?_
            have a1 := mass_pos (EReal.bot_lt_coe q) (whole h (θ k).2 ⊥ q)
            have a2 := mass_pos (EReal.bot_lt_coe 0) (whole h (θ k).2 ⊥ (0 : ℝ))
            simp only [openShare, LineRow.starts, LineRow.stops, Tilt.add, Tilt.seen, Shape.member, true_and, EReal.coe_ne_top, if_true, if_false, zero_mul, add_zero]
            rw [log_div a1.ne' a2.ne', log_div a2.ne' (total k).ne']; ring
          · have e0 : ∀ k, openShare h ⟨.within ⊥ q, ⊥, r, n⟩ (θ k) = 0 := fun k => by simp [openShare, hr]
            simp only [e0, sub_zero]
            refine fills h hw rfl hF ?_
            obtain ⟨r, rfl⟩ : ∃ r' : ℝ, r = r' := ⟨r.toReal, (EReal.coe_toReal hr (bot_le.trans_lt hqr).ne').symm⟩
            simp only [mass_self, zero_add]
            exact (corner_real h hw hθ (EReal.coe_le_coe_iff.mp hqr.le)).div_atTop w
      · obtain rfl : r = ⊤ := top_le_iff.mp o3
        have hlp : l < p := hs.resolve_right (lt_irrefl _)
        induction p with
        | bot => exact absurd hlp not_lt_bot
        | top => exact absurd hpq (lt_irrefl _)
        | coe p =>
          by_cases hl : l = ⊥
          · subst hl
            have := ((corner_ratio_right h hw hθ p).log one_ne_zero).const_mul n
            rw [log_one, mul_zero] at this
            refine this.congr fun k => ?_
            have a1 := mass_pos (EReal.coe_lt_top p) (whole h (θ k).2 p ⊤)
            have a2 := mass_pos (EReal.coe_lt_top 0) (whole h (θ k).2 (0 : ℝ) ⊤)
            simp only [openShare, LineRow.starts, LineRow.stops, Tilt.add, Tilt.seen, true_and, EReal.coe_ne_bot, if_true, if_false, zero_mul, zero_add]
            rw [member_over, log_div a1.ne' a2.ne', log_div a2.ne' (total k).ne']; ring
          · have e0 : ∀ k, openShare h ⟨.within p ⊤, l, ⊤, n⟩ (θ k) = 0 := fun k => by simp [openShare, hl]
            simp only [e0, sub_zero]
            refine fills h hw rfl hF ?_
            obtain ⟨l, rfl⟩ : ∃ l' : ℝ, l = l' := ⟨l.toReal, (EReal.coe_toReal (hlp.trans_le le_top).ne hl).symm⟩
            simp only [mass_self, add_zero]
            exact (corner_real h hw hθ (EReal.coe_le_coe_iff.mp hlp.le)).div_atTop w

omit hw hθ in
lemma sum_openShare (θ : Inside) : ∑ i, openShare h (D i) θ = foundWeight D * log ((h.member θ).upTo (0 : ℝ)) + runWeight D * log (1 - (h.member θ).upTo (0 : ℝ)) := by
  simp only [openShare, Finset.sum_add_distrib, ← Finset.sum_mul, foundWeight, runWeight]

/-- **Next to the corner** members end no higher than the flat law. -/
lemma corner_ceiling [u.NeBot] (hF : ∀ i, Fair (D i)) (hS : ∀ i, (D i).Says) {M : ℝ} (hM : ∀ᶠ k in u, M ≤ T.lik D (θ k)) : FlatAllowed D ∧ M ≤ flatValue D := by
  have lost : ∀ i, (D i).l = ⊥ ∨ (D i).r = ⊤ → (D i).starts ≠ ⊥ → (D i).stops ≠ ⊤ → Tendsto (fun k => T.add (θ k) (D i) - openShare h (D i) (θ k)) u atBot := fun i ho h1 h2 => by
    have e0 : ∀ k, openShare h (D i) (θ k) = 0 := fun k => by simp [openShare, h1, h2]
    simpa only [e0, sub_zero] using corner_lost h hw hθ (hF i) ho h1 h2
  have key : ∀ i, Under u (fun k => T.add (θ k) (D i) - openShare h (D i) (θ k)) (flatAdd (D i)) := fun i => by
    by_cases hk : (D i).starts = ⊥ ∨ (D i).stops = ⊤ ∨ ((D i).l ≠ ⊥ ∧ (D i).r ≠ ⊤)
    · exact (corner_row h hw hθ (hF i) (hS i) hk).under
    · obtain ⟨k1, k2⟩ := not_or.mp hk
      obtain ⟨k2, k3⟩ := not_or.mp k2
      exact (lost i (by tauto) k1 k2).under_bot _
  have hM' : ∀ᶠ k in u, M - split (foundWeight D) (runWeight D) ≤ ∑ i, (T.add (θ k) (D i) - openShare h (D i) (θ k)) := hM.mono fun k hk => by
    rw [Finset.sum_sub_distrib, sum_openShare]
    have := split_best_zero (weights_nonneg hF).1 (weights_nonneg hF).2 ((h.member (θ k)).pos 0) ((h.member (θ k)).lt_one 0)
    unfold Tilt.lik at hk; linarith
  refine ⟨fun i p q hp hq => ?_, ?_⟩
  · by_contra hc
    exact none_lost key hM' i (lost i (by tauto) (by rw [hp]; exact EReal.coe_ne_bot _) (by rw [hq]; exact EReal.coe_ne_top _))
  · have := sum_under key hM'
    unfold flatValue; linarith

/-- With a share `z` of the failures before 0 they tend to this. -/
lemma corner_tends (hF : ∀ i, Fair (D i)) (hS : ∀ i, (D i).Says) (hA : FlatAllowed D) {z : ℝ} (hz : ∀ k, (h.member (θ k)).upTo (0 : ℝ) = z) :
    Tendsto (fun k => T.lik D (θ k)) u (𝓝 (∑ i, flatAdd (D i) + (foundWeight D * log z + runWeight D * log (1 - z)))) := by
  have key := tendsto_finsetSum Finset.univ fun i (_ : i ∈ Finset.univ) => corner_row h hw hθ (hF i) (hS i) (by
    by_contra hc
    push Not at hc
    obtain ⟨h1, h2, h3⟩ := hc
    have hne : (D i).starts ≠ ⊤ ∧ (D i).stops ≠ ⊥ := by
      cases es : (D i).seen with
      | «at» y => simp [LineRow.starts, LineRow.stops, es]
      | within p q =>
        have := (hF i).range p q es
        simp only [LineRow.starts, LineRow.stops, es]
        exact ⟨(this.trans_le le_top).ne, (bot_le.trans_lt this).ne'⟩
    obtain ⟨k1, k2⟩ := hA i (D i).starts.toReal (D i).stops.toReal (EReal.coe_toReal hne.1 h1).symm (EReal.coe_toReal h2 hne.2).symm
    exact k2 (h3 k1))
  refine (key.add_const (foundWeight D * log z + runWeight D * log (1 - z))).congr fun k => ?_
  rw [Finset.sum_sub_distrib, sum_openShare, hz k]; unfold Tilt.lik; ring

end

/-- Next to the corner there are members with any share before 0. -/
lemma exists_share_small (h : Shape T) (hw : h.w' = 0) {z : ℝ} (h0 : 0 < z) (h1 : z < 1) {e : ℝ} (he : 0 < e) :
    ∃ θ : Inside, (θ : ℝ × ℝ).1 < e ∧ (θ : ℝ × ℝ).2 < e ∧ (h.member θ).upTo (0 : ℝ) = z := by
  let S : Set Inside := {θ | (θ : ℝ × ℝ).1 < e ∧ (θ : ℝ × ℝ).2 < e}
  have hS : IsPreconnected S := by
    have : ((↑) : Inside → ℝ × ℝ) '' S = Ioo 0 e ×ˢ Ioo 0 e := by
      ext x; constructor
      · rintro ⟨θ, hθ, rfl⟩; exact ⟨⟨θ.2.1, hθ.1⟩, ⟨θ.2.2, hθ.2⟩⟩
      · rintro ⟨h1, h2⟩; exact ⟨⟨x, h1.1, h2.1⟩, ⟨h1.2, h2.2⟩, rfl⟩
    rw [← Topology.IsInducing.subtypeVal.isPreconnected_image, this]; exact ((convex_Ioo 0 e).prod (convex_Ioo 0 e)).isPreconnected
  have tiny : ∀ᶠ x : ℝ in 𝓝[>] 0, 0 < x ∧ x < e := (eventually_mem_nhdsWithin).and (nhdsWithin_le_nhds (gt_mem_nhds he))
  -- `v` held, `u` to 0: all is before 0
  obtain ⟨θb, kb, hb⟩ : ∃ θ : Inside, θ ∈ S ∧ z < (h.member θ).upTo (0 : ℝ) := by
    have c0 : ((0, e / 2) : ℝ × ℝ) ∈ Corner := ⟨le_rfl, by simp only; linarith⟩
    have way : Tendsto (fun x : ℝ => ((x, e / 2) : ℝ × ℝ)) (𝓝[>] 0) (𝓝[Inside] (0, e / 2)) := tendsto_nhdsWithin_iff.mpr
      ⟨((continuous_id.prodMk continuous_const).tendsto (0 : ℝ)).mono_left nhdsWithin_le_nhds, tiny.mono fun x hx => ⟨hx.1, by simp only; linarith⟩⟩
    have a1 := (mass_left_infinite h c0 rfl 0).comp way
    have a2 := ((cont_right h c0 (.inl (by simp only; linarith)) 0).tendsto.comp (way.mono_right (nhdsWithin_mono _ fun _ => inner_corner)))
    have a3 := a2.div_atTop a1
    obtain ⟨x, hx, hx'⟩ := (tiny.and (a3.eventually (gt_mem_nhds (div_pos (sub_pos.mpr h1) h0)))).exists
    let θ : Inside := ⟨(x, e / 2), hx.1, by simp only; linarith⟩
    refine ⟨θ, ⟨hx.2, by simp only [θ]; linarith⟩, ?_⟩
    have m1 := mass_pos (EReal.bot_lt_coe 0) (whole h θ.2 ⊥ (0 : ℝ))
    have m := mass_split (T := T) (θ := θ) (q := ((0 : ℝ) : EReal)) bot_le le_top (whole h θ.2 ⊥ ⊤)
    simp only [Function.comp_apply] at hx'
    rw [div_lt_div_iff₀ m1 h0] at hx'
    simp only [Shape.member]
    rw [lt_div_iff₀ (total_pos h θ), ← m]
    change T.mass (x, e / 2) ((0 : ℝ) : EReal) ⊤ * z < (1 - z) * T.mass (x, e / 2) ⊥ ((0 : ℝ) : EReal) at hx'
    linarith
  obtain ⟨θa, ka, ha⟩ : ∃ θ : Inside, θ ∈ S ∧ (h.member θ).upTo (0 : ℝ) < z := by
    have c0 : ((e / 2, 0) : ℝ × ℝ) ∈ Corner := ⟨by simp only; linarith, le_rfl⟩
    have way : Tendsto (fun x : ℝ => ((e / 2, x) : ℝ × ℝ)) (𝓝[>] 0) (𝓝[Inside] (e / 2, 0)) := tendsto_nhdsWithin_iff.mpr
      ⟨((continuous_const.prodMk continuous_id).tendsto (0 : ℝ)).mono_left nhdsWithin_le_nhds, tiny.mono fun x hx => ⟨by simp only; linarith, hx.1⟩⟩
    have a1 := (mass_right_infinite h c0 rfl hw 0).comp way
    have a2 := ((cont_left h c0 (by simp only; linarith) 0).tendsto.comp (way.mono_right (nhdsWithin_mono _ fun _ => inner_corner)))
    have a3 := a2.div_atTop a1
    obtain ⟨x, hx, hx'⟩ := (tiny.and (a3.eventually (gt_mem_nhds (div_pos h0 (sub_pos.mpr h1))))).exists
    let θ : Inside := ⟨(e / 2, x), by simp only; linarith, hx.1⟩
    refine ⟨θ, ⟨by simp only [θ]; linarith, hx.2⟩, ?_⟩
    have m1 := mass_pos (EReal.coe_lt_top 0) (whole h θ.2 (0 : ℝ) ⊤)
    have m := mass_split (T := T) (θ := θ) (q := ((0 : ℝ) : EReal)) bot_le le_top (whole h θ.2 ⊥ ⊤)
    simp only [Function.comp_apply] at hx'
    rw [div_lt_div_iff₀ m1 (sub_pos.mpr h1)] at hx'
    simp only [Shape.member]
    rw [div_lt_iff₀ (total_pos h θ), ← m]
    change T.mass (e / 2, x) ⊥ ((0 : ℝ) : EReal) * (1 - z) < z * T.mass (e / 2, x) ((0 : ℝ) : EReal) ⊤ at hx'
    linarith
  obtain ⟨θ, hθ, e'⟩ := hS.intermediate_value ka kb (share_cont h 0).continuousOn ⟨ha.le, hb.le⟩
  exact ⟨θ, hθ.1, hθ.2, e'⟩

/-- **Next to the corner** there are members as near to the flat law's value as one likes. -/
lemma corner_near (h : Shape T) (hw : h.w' = 0) (hF : ∀ i, Fair (D i)) (hS : ∀ i, (D i).Says) (hA : FlatAllowed D) {y : ℝ} (hy : y < flatValue D) :
    ∃ θ : ℕ → Inside, Tendsto (fun k => (θ k : ℝ × ℝ)) atTop (𝓝[Inside] (0, 0)) ∧ ∀ᶠ k in atTop, y < T.lik D (θ k) := by
  have at_z : ∀ z, 0 < z → z < 1 → y < ∑ i, flatAdd (D i) + (foundWeight D * log z + runWeight D * log (1 - z)) →
      ∃ θ : ℕ → Inside, Tendsto (fun k => (θ k : ℝ × ℝ)) atTop (𝓝[Inside] (0, 0)) ∧ ∀ᶠ k in atTop, y < T.lik D (θ k) := fun z h0 h1 hyz => by
    choose θ a1 a2 a3 using fun k : ℕ => exists_share_small h hw h0 h1 (e := 1 / ((k : ℝ) + 1)) (by positivity)
    have lim : Tendsto (fun k : ℕ => 1 / ((k : ℝ) + 1)) atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
    have hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) atTop (𝓝[Inside] (0, 0)) := by
      refine tendsto_nhdsWithin_iff.mpr ⟨Prod.tendsto_iff _ _ |>.mpr ⟨?_, ?_⟩, .of_forall fun k => (θ k).2⟩
      · exact squeeze_zero (fun k => (θ k).2.1.le) (fun k => (a1 k).le) lim
      · exact squeeze_zero (fun k => (θ k).2.2.le) (fun k => (a2 k).le) lim
    exact ⟨θ, hθ, (corner_tends h hw hθ hF hS hA a3).eventually (lt_mem_nhds hyz)⟩
  obtain ⟨w1, w2⟩ := weights_nonneg hF
  rcases w1.eq_or_lt with e1 | w1
  · have g : Tendsto (fun z : ℝ => ∑ i, flatAdd (D i) + (foundWeight D * log z + runWeight D * log (1 - z))) (𝓝[>] 0) (𝓝 (flatValue D)) := by
      rw [flatValue, ← e1, split_zero']
      have c : Tendsto (fun z : ℝ => 1 - z) (𝓝[>] 0) (𝓝 (1 - 0)) := (continuous_const.sub continuous_id).continuousWithinAt.tendsto
      have := (((c.log (by norm_num)).const_mul (runWeight D)).const_add (0 : ℝ)).const_add (∑ i, flatAdd (D i))
      simpa using this
    obtain ⟨z, hz, h0, h1⟩ := ((g.eventually (lt_mem_nhds hy)).and (eventually_mem_nhdsWithin.and (nhdsWithin_le_nhds (gt_mem_nhds one_pos)))).exists
    exact at_z z h0 h1 hz
  rcases w2.eq_or_lt with e2 | w2
  · have g : Tendsto (fun z : ℝ => ∑ i, flatAdd (D i) + (foundWeight D * log z + runWeight D * log (1 - z))) (𝓝[<] 1) (𝓝 (flatValue D)) := by
      rw [flatValue, ← e2, split_zero]
      have c : Tendsto (fun z : ℝ => z) (𝓝[<] 1) (𝓝 1) := tendsto_id.mono_right nhdsWithin_le_nhds
      have := (((c.log one_ne_zero).const_mul (foundWeight D)).add_const (0 : ℝ)).const_add (∑ i, flatAdd (D i))
      simpa using this
    obtain ⟨z, hz, h1, h0⟩ := ((g.eventually (lt_mem_nhds hy)).and (eventually_mem_nhdsWithin.and (nhdsWithin_le_nhds (lt_mem_nhds zero_lt_one)))).exists
    exact at_z z h0 h1 hz
  · refine at_z (foundWeight D / (foundWeight D + runWeight D)) (by positivity) ((div_lt_one (by positivity)).mpr (by linarith)) ?_
    have e : 1 - foundWeight D / (foundWeight D + runWeight D) = runWeight D / (foundWeight D + runWeight D) := by
      have : foundWeight D + runWeight D ≠ 0 := by positivity
      field_simp; ring
    rw [e]; exact hy

end Surpyval.TruncatedTiltCorner
