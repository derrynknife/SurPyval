import SurpyvalProofs.TruncatedTiltMembers

/-!
# How the members of the Gamma, the Beta and the InverseGaussian move

For Theorems 13 and 14 of `docs/proofs/truncated.rst`. `Shape.member`: the member with `u, v > 0`, whose log-likelihood is that of `TruncatedTilt.lean` (`member_lik`).

* `tilt_gatherer`: some members gather at any time, with any share of the failures before it, as steeply as one likes;
* `mass_cont`, `mass_left_infinite`, `mass_right_infinite`: what the integrals do next to the edges `u = 0` and `v = 0`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedTiltLaws

open TruncatedDefinitions TruncatedTilt TruncatedMembers TruncatedTiltMembers GeneralLogConcave

variable {T : Tilt} {θ : ℝ × ℝ}

/-- The parameters of the members. -/
def Inside : Set (ℝ × ℝ) := {θ | 0 < θ.1 ∧ 0 < θ.2}

lemma inner_corner (h : θ ∈ Inside) : θ ∈ Corner := ⟨h.1.le, h.2.le⟩

lemma isOpen_inner : IsOpen Inside := show IsOpen (Ioi (0 : ℝ) ×ˢ Ioi (0 : ℝ)) from isOpen_Ioi.prod isOpen_Ioi

lemma finite_join {p q r : EReal} (h1 : θ ∈ T.Finite p q) (h2 : θ ∈ T.Finite q r) : θ ∈ T.Finite p r := by
  have e : (stretch p r : Set ℝ) ≤ᵐ[volume] (stretch p q ∪ stretch q r : Set ℝ) := by
    filter_upwards [compl_mem_ae_iff.mpr (measure_singleton (μ := volume) q.toReal)] with y hy h
    rcases lt_or_gt_of_ne (coe_ne hy) with h' | h'
    · exact .inl ⟨h.1, h'⟩
    · exact .inr ⟨h', h.2⟩
  exact (IntegrableOn.union h1 h2).mono_set_ae e

lemma whole (h : Shape T) (hθ : θ ∈ Inside) (p q : EReal) : θ ∈ T.Finite p q :=
  finite_mono (finite_join (h.finiteL θ hθ.1 hθ.2.le 0) (h.finiteR θ hθ.1.le hθ.2 0)) bot_le le_top

lemma mass_self (θ : ℝ × ℝ) (p : EReal) : T.mass θ p p = 0 := by
  have : (stretch p p : Set ℝ) = ∅ := Set.eq_empty_of_forall_notMem fun y hy => absurd (hy.1.trans hy.2) (lt_irrefl _)
  unfold Tilt.mass; rw [this]; simp

/-- The member with the parameters `θ`. -/
noncomputable def _root_.Surpyval.TruncatedTiltMembers.Shape.member (h : Shape T) (θ : Inside) : Member where
  upTo e := T.mass θ ⊥ e / T.mass θ ⊥ ⊤
  dens y := exp (T.psi θ y) / T.mass θ ⊥ ⊤
  bot := by rw [mass_self, zero_div]
  top := div_self (mass_pos bot_lt_top (whole h θ.2 _ _)).ne'
  mono p q hpq := by
    have t := mass_pos bot_lt_top (whole h θ.2 ⊥ ⊤)
    have := mass_split (T := T) (θ := θ) bot_le hpq.le (whole h θ.2 ⊥ q)
    have := mass_pos hpq (whole h θ.2 p q)
    exact div_lt_div_of_pos_right (by linarith) t
  dens_pos y := div_pos (exp_pos _) (mass_pos bot_lt_top (whole h θ.2 _ _))

section
variable (h : Shape T)

include h in
lemma total_pos (θ : Inside) : 0 < T.mass θ ⊥ ⊤ := mass_pos bot_lt_top (whole h θ.2 _ _)

lemma member_chance (θ : Inside) {p q : EReal} (hpq : p ≤ q) : (h.member θ).chance p q = T.mass θ p q / T.mass θ ⊥ ⊤ := by
  have := mass_split (T := T) (θ := θ) bot_le hpq (whole h θ.2 ⊥ q)
  simp only [Member.chance, Shape.member]
  rw [← sub_div]; congr 1; linarith

lemma member_over (θ : Inside) (p : EReal) : 1 - (h.member θ).upTo p = T.mass θ p ⊤ / T.mass θ ⊥ ⊤ := by
  rw [← member_chance h θ le_top, Member.chance, (h.member θ).top]

/-- The log-likelihood is that of `TruncatedTilt.lean`. -/
lemma member_add (θ : Inside) {row : LineRow} (hr : row.Legal) : (h.member θ).add row = T.add θ row := by
  have t := total_pos h θ
  have hF := hr.fair
  have w := mass_pos hF.window (whole h θ.2 row.l row.r)
  unfold Member.add Tilt.add
  rw [member_chance h θ hF.window.le, log_div w.ne' t.ne']
  cases e : row.seen with
  | «at» y =>
    simp only [Member.seen, Tilt.seen]
    change row.n * (log (exp (T.psi θ y) / T.mass θ ⊥ ⊤) - _) = _
    rw [log_div (exp_pos _).ne' t.ne']; ring
  | within p q =>
    have hpq := hF.range p q e
    simp only [Member.seen, Tilt.seen]
    rw [member_chance h θ hpq.le, log_div (mass_pos hpq (whole h θ.2 p q)).ne' t.ne']; ring

lemma member_lik {ι : Type*} [Fintype ι] {D : ι → LineRow} (hD : ∀ i, (D i).Legal) (θ : Inside) : (h.member θ).lik D = T.lik D θ :=
  Finset.sum_congr rfl fun i _ => member_add h θ (hD i)

/-- Each member has a density whose log is concave. -/
lemma member_logConcave (θ : Inside) : LogConcaveLaw (fun y => (h.member θ).upTo (y : ℝ)) (h.member θ).dens (h.slope θ) := by
  have t := total_pos h θ
  have hi : Integrable (fun y => exp (T.psi θ y)) := by
    have := whole h θ.2 ⊥ ⊤
    have e : stretch ⊥ ⊤ = univ := eq_univ_of_forall fun y => ⟨EReal.bot_lt_coe y, EReal.coe_lt_top y⟩
    simpa [Tilt.Finite, e] using this
  have key := LogConcaveLaw.of_density (g := (h.member θ).dens) (ψ := h.slope θ)
    (fun z => by
      have := ((h.deriv_psi θ z).exp).div_const (T.mass θ ⊥ ⊤)
      exact this.congr_deriv (by simp only [Shape.member]; ring))
    (h.member θ).dens_pos (h.slope_anti (inner_corner θ.2)) (hi.div_const _) (by
      have e : stretch ⊥ ⊤ = univ := eq_univ_of_forall fun y => ⟨EReal.bot_lt_coe y, EReal.coe_lt_top y⟩
      simp only [Shape.member]
      rw [integral_div]
      have : ∫ y, exp (T.psi θ y) = T.mass θ ⊥ ⊤ := by unfold Tilt.mass; rw [e, setIntegral_univ]
      rw [this, div_self t.ne'])
  have e : (fun z => ∫ u in Iic z, (h.member θ).dens u) = fun y => (h.member θ).upTo (y : ℝ) := by
    funext z
    have s : (stretch ⊥ z : Set ℝ) =ᵐ[volume] Iic z := but_one z fun y hy =>
      ⟨fun k => (EReal.coe_lt_coe_iff.mp k.2).le, fun k => ⟨EReal.bot_lt_coe y, EReal.coe_lt_coe_iff.mpr (lt_of_le_of_ne k hy)⟩⟩
    simp only [Shape.member, Tilt.mass]
    rw [integral_div, setIntegral_congr_set s]
  rwa [e] at key

end

/-! ## Next to the edges -/

lemma between_real (p q : ℝ) : TruncatedLemmas.between p q = Icc p q :=
  Set.ext fun _ => ⟨fun h => ⟨EReal.coe_le_coe_iff.mp h.1, EReal.coe_le_coe_iff.mp h.2⟩, fun h => ⟨EReal.coe_le_coe_iff.mpr h.1, EReal.coe_le_coe_iff.mpr h.2⟩⟩

/-- Where the integrals are finite near `θ₀`, they are continuous there, the edges included. -/
lemma mass_cont {p q : EReal} {θ₀ : ℝ × ℝ} {e : ℝ} (he : 0 < e) (hf : ∀ θ ∈ Corner, |θ.1 - θ₀.1| ≤ e → |θ.2 - θ₀.2| ≤ e → θ ∈ T.Finite p q) (h0 : θ₀ ∈ Corner) :
    ContinuousWithinAt (fun θ => T.mass θ p q) Corner θ₀ := by
  obtain ⟨u0, v0⟩ := h0
  set u1 := max 0 (θ₀.1 - e) with hu1
  set v1 := max 0 (θ₀.2 - e) with hv1
  have a1 : |u1 - θ₀.1| ≤ e := abs_le.mpr ⟨by have := le_max_right 0 (θ₀.1 - e); linarith, by have := max_le u0 (by linarith : θ₀.1 - e ≤ θ₀.1); linarith⟩
  have a2 : |v1 - θ₀.2| ≤ e := abs_le.mpr ⟨by have := le_max_right 0 (θ₀.2 - e); linarith, by have := max_le v0 (by linarith : θ₀.2 - e ≤ θ₀.2); linarith⟩
  have a3 : |θ₀.1 + e - θ₀.1| ≤ e := by rw [add_sub_cancel_left, abs_of_pos he]
  have a4 : |θ₀.2 + e - θ₀.2| ≤ e := by rw [add_sub_cancel_left, abs_of_pos he]
  have i1 := hf (u1, v1) ⟨le_max_left _ _, le_max_left _ _⟩ a1 a2
  have i2 := hf (u1, θ₀.2 + e) ⟨le_max_left _ _, by simp only; linarith⟩ a1 a4
  have i3 := hf (θ₀.1 + e, v1) ⟨by simp only; linarith, le_max_left _ _⟩ a3 a2
  have i4 := hf (θ₀.1 + e, θ₀.2 + e) ⟨by simp only; linarith, by simp only; linarith⟩ a3 a4
  -- a function between two others is at most their sum
  have two : ∀ a b x c : ℝ, a ≤ x → x ≤ b → exp (x * c) ≤ exp (a * c) + exp (b * c) := fun a b x c h1 h2 => by
    have := exp_pos (a * c); have := exp_pos (b * c)
    rcases le_total 0 c with hc | hc
    · have := exp_le_exp.mpr (mul_le_mul_of_nonneg_right h2 hc); linarith
    · have := exp_le_exp.mpr (mul_le_mul_of_nonpos_right h1 hc); linarith
  refine tendsto_integral_filter_of_dominated_convergence
    (fun y => (exp (T.psi (u1, v1) y) + exp (T.psi (u1, θ₀.2 + e) y)) + (exp (T.psi (θ₀.1 + e, v1) y) + exp (T.psi (θ₀.1 + e, θ₀.2 + e) y)))
    (.of_forall fun θ => (continuous_exp.comp (T.cont_psi θ)).aestronglyMeasurable) ?_ ((Integrable.add i1 i2).add (Integrable.add i3 i4)) (.of_forall fun y => ?_)
  · have near : ∀ᶠ θ in 𝓝[Corner] θ₀, θ ∈ Corner ∧ |θ.1 - θ₀.1| < e ∧ |θ.2 - θ₀.2| < e := by
      have c1 : Tendsto (fun θ : ℝ × ℝ => |θ.1 - θ₀.1|) (𝓝 θ₀) (𝓝 0) := by
        have : Continuous fun θ : ℝ × ℝ => |θ.1 - θ₀.1| := by fun_prop
        simpa using this.tendsto θ₀
      have c2 : Tendsto (fun θ : ℝ × ℝ => |θ.2 - θ₀.2|) (𝓝 θ₀) (𝓝 0) := by
        have : Continuous fun θ : ℝ × ℝ => |θ.2 - θ₀.2| := by fun_prop
        simpa using this.tendsto θ₀
      exact eventually_mem_nhdsWithin.and (nhdsWithin_le_nhds ((c1.eventually (gt_mem_nhds he)).and (c2.eventually (gt_mem_nhds he))))
    filter_upwards [near] with θ ⟨hθ, h1, h2⟩
    refine .of_forall fun y => ?_
    rw [norm_eq_abs, abs_exp]
    have b1 := two u1 (θ₀.1 + e) θ.1 (T.A y) (max_le hθ.1 (by linarith [(abs_lt.mp h1).1])) (by linarith [(abs_lt.mp h1).2])
    have b2 := two v1 (θ₀.2 + e) θ.2 (-T.C y) (max_le hθ.2 (by linarith [(abs_lt.mp h2).1])) (by linarith [(abs_lt.mp h2).2])
    have form : ∀ a b : ℝ, exp (T.psi (a, b) y) = exp (a * T.A y) * exp (b * -T.C y) * exp (T.w y) := fun a b => by
      rw [← exp_add, ← exp_add]; congr 1; simp only [Tilt.psi]; ring
    have b3 := mul_le_mul_of_nonneg_right (mul_le_mul b1 b2 (exp_pos _).le (by positivity)) (exp_pos (T.w y)).le
    rw [show T.psi θ y = T.psi (θ.1, θ.2) y from rfl, form, form, form, form, form]
    refine b3.trans (le_of_eq ?_); ring
  · have : Continuous fun θ : ℝ × ℝ => exp (T.psi θ y) := by unfold Tilt.psi; fun_prop
    exact this.continuousWithinAt.tendsto

section
variable (h : Shape T) {θ₀ : ℝ × ℝ}

include h

lemma cont_real (h0 : θ₀ ∈ Corner) (p q : ℝ) : ContinuousWithinAt (fun θ => T.mass θ p q) Corner θ₀ := mass_cont one_pos (fun θ _ _ _ => finite_real T θ p q) h0

lemma cont_right (h0 : θ₀ ∈ Corner) (hv : 0 < θ₀.2 ∨ h.w' < 0) (l : ℝ) : ContinuousWithinAt (fun θ => T.mass θ l ⊤) Corner θ₀ := by
  rcases hv with hv | hw
  · refine mass_cont (half_pos hv) (fun θ hθ _ h2 => h.finiteR θ hθ.1 ?_ l) h0
    linarith [(abs_le.mp h2).1]
  · exact mass_cont one_pos (fun θ hθ _ _ => h.finiteR' hw θ hθ.1 hθ.2 l) h0

lemma cont_left (h0 : θ₀ ∈ Corner) (hu : 0 < θ₀.1) (r : ℝ) : ContinuousWithinAt (fun θ => T.mass θ ⊥ r) Corner θ₀ := by
  refine mass_cont (half_pos hu) (fun θ hθ h1 _ => h.finiteL θ ?_ hθ.2 r) h0
  linarith [(abs_le.mp h1).1]

lemma cont_whole (h0 : θ₀ ∈ Corner) (hu : 0 < θ₀.1) (hv : 0 < θ₀.2 ∨ h.w' < 0) : ContinuousWithinAt (fun θ => T.mass θ ⊥ ⊤) Corner θ₀ := by
  rcases hv with hv | hw
  · refine mass_cont (lt_min (half_pos hu) (half_pos hv)) (fun θ hθ h1 h2 => whole h ⟨?_, ?_⟩ _ _) h0
    · have := h1.trans (min_le_left _ _); linarith [(abs_le.mp this).1]
    · have := h2.trans (min_le_right _ _); linarith [(abs_le.mp this).1]
  · refine mass_cont (half_pos hu) (fun θ hθ h1 _ => finite_join (h.finiteL θ ?_ hθ.2 0) (h.finiteR' hw θ hθ.1 hθ.2 0)) h0
    linarith [(abs_le.mp h1).1]

/-- As `u` goes to 0 the integral before any time grows without end. -/
lemma mass_left_infinite (h0 : θ₀ ∈ Corner) (hu : θ₀.1 = 0) (r : ℝ) : Tendsto (fun θ => T.mass θ ⊥ r) (𝓝[Inside] θ₀) atTop := by
  refine tendsto_atTop.mpr fun K => ?_
  set k := exp (T.psi θ₀ r) with hk
  have k0 : 0 < k := exp_pos _
  set d := max 1 ((K + 1) / k) with hd
  have d0 : 0 < d := lt_max_of_lt_left one_pos
  have c := (cont_real h h0 (r - d) r).mono_left (nhdsWithin_mono θ₀ fun _ => inner_corner)
  -- at `u = 0` the density does not rise
  have big : K < T.mass θ₀ (r - d : ℝ) r := by
    have e : d * k ≤ T.mass θ₀ (r - d : ℝ) r := by
      rw [mass_between]
      have s : TruncatedLemmas.between ((r - d : ℝ) : EReal) r = Icc (r - d) r := between_real _ _
      rw [s]
      have := setIntegral_mono_on (μ := volume) (s := Icc (r - d) r) (f := fun _ => k) (g := fun y => exp (T.psi θ₀ y)) (integrableOn_const (by simp)) (continuous_exp.comp (T.cont_psi θ₀)).integrableOn_Icc measurableSet_Icc
        fun y hy => exp_le_exp.mpr (by
          have h1 := (h.psi_le h0 hy.2).1
          have h2 : h.slope θ₀ y ≤ 0 := by
            have := mul_nonneg h0.2 (h.posC y).le; have := h.notRising
            unfold Slopes.slope; rw [hu]; linarith
          have := mul_nonpos_of_nonpos_of_nonneg h2 (sub_nonneg.mpr hy.2)
          linarith)
      rw [setIntegral_const, smul_eq_mul, volume_real_Icc_of_le (by linarith), sub_sub_cancel] at this
      exact this
    have : (K + 1) / k ≤ d := le_max_right _ _
    rw [div_le_iff₀ k0] at this; linarith
  filter_upwards [c.eventually (lt_mem_nhds big), eventually_mem_nhdsWithin] with θ h1 h2
  exact h1.le.trans (mass_mono bot_le le_rfl (whole h h2 _ _))

/-- As `v` goes to 0, where `w` is level, the integral after any time grows without end. -/
lemma mass_right_infinite (h0 : θ₀ ∈ Corner) (hv : θ₀.2 = 0) (hw : h.w' = 0) (l : ℝ) : Tendsto (fun θ => T.mass θ l ⊤) (𝓝[Inside] θ₀) atTop := by
  refine tendsto_atTop.mpr fun K => ?_
  set k := exp (T.psi θ₀ l) with hk
  have k0 : 0 < k := exp_pos _
  set d := max 1 ((K + 1) / k) with hd
  have d0 : 0 < d := lt_max_of_lt_left one_pos
  have c := (cont_real h h0 l (l + d)).mono_left (nhdsWithin_mono θ₀ fun _ => inner_corner)
  have big : K < T.mass θ₀ l (l + d : ℝ) := by
    have e : d * k ≤ T.mass θ₀ l (l + d : ℝ) := by
      rw [mass_between]
      have s : TruncatedLemmas.between (l : EReal) ((l + d : ℝ) : EReal) = Icc l (l + d) := between_real _ _
      rw [s]
      have := setIntegral_mono_on (μ := volume) (s := Icc l (l + d)) (f := fun _ => k) (g := fun y => exp (T.psi θ₀ y)) (integrableOn_const (by simp)) (continuous_exp.comp (T.cont_psi θ₀)).integrableOn_Icc measurableSet_Icc
        fun y hy => exp_le_exp.mpr (by
          have h1 := (h.psi_le h0 hy.1).2
          have h2 : 0 ≤ h.slope θ₀ y := by
            have := mul_nonneg h0.1 (h.posA y).le
            unfold Slopes.slope; rw [hv, hw]; linarith
          have := mul_nonneg h2 (sub_nonneg.mpr hy.1)
          linarith)
      rw [setIntegral_const, smul_eq_mul, volume_real_Icc_of_le (by linarith), add_sub_cancel_left] at this
      exact this
    have : (K + 1) / k ≤ d := le_max_right _ _
    rw [div_le_iff₀ k0] at this; linarith
  filter_upwards [c.eventually (lt_mem_nhds big), eventually_mem_nhdsWithin] with θ h1 h2
  exact h1.le.trans (mass_mono le_rfl le_top (whole h h2 _ _))

end

/-! ## Members that gather -/

section
variable (h : Shape T)

/-- Where the share before `t` stays between two numbers, steep members rise ever faster before it. -/
lemma rises_before {α : Type*} {u : Filter α} {θ : α → Inside} (hW : Tendsto (fun k => (θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) u atTop) {t z : ℝ} (hz : z < 1)
    (hU : ∀ᶠ k in u, (h.member (θ k)).upTo t ≤ z) {x : ℝ} (hx : x < t) : Tendsto (fun k => h.slope (θ k) x) u atTop := by
  obtain ⟨κ, hκ, hs⟩ := h.steep_somewhere (show x < (x + t) / 2 by linarith)
  have grow : Tendsto (fun k => κ * ((θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) - |h.w'|) u atTop := tendsto_atTop_add_const_right _ _ (hW.const_mul_atTop hκ)
  refine tendsto_atTop_mono' u ?_ grow
  have small : Tendsto (fun R : ℝ => exp (-(R * (t - (x + t) / 2)))) atTop (𝓝 0) :=
    tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (by linarith))
  filter_upwards [hU, (small.comp grow).eventually (gt_mem_nhds (sub_pos.mpr hz)), grow.eventually_ge_atTop 0] with k h1 h2 h3
  refine (hs _ (inner_corner (θ k).2)).resolve_right fun hc => ?_
  have := (far_right h.toSlopes (inner_corner (θ k).2) (whole h (θ k).2 ⊥ ⊤) h3 hc bot_le (show (x + t) / 2 < t by linarith)).1 ⊤ le_rfl
  have k1 := member_over h (θ k) t
  have k2 : 1 - (h.member (θ k)).upTo t ≤ exp (-((κ * ((θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) - |h.w'|) * (t - (x + t) / 2))) := by
    rw [k1, div_le_iff₀ (total_pos h (θ k))]; exact this
  simp only [Function.comp_apply] at h2
  linarith

lemma falls_after {α : Type*} {u : Filter α} {θ : α → Inside} (hW : Tendsto (fun k => (θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) u atTop) {t z : ℝ} (hz : 0 < z)
    (hU : ∀ᶠ k in u, z ≤ (h.member (θ k)).upTo t) {x : ℝ} (hx : t < x) : Tendsto (fun k => h.slope (θ k) x) u atBot := by
  obtain ⟨κ, hκ, hs⟩ := h.steep_somewhere (show (x + t) / 2 < x by linarith)
  have grow : Tendsto (fun k => κ * ((θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) - |h.w'|) u atTop := tendsto_atTop_add_const_right _ _ (hW.const_mul_atTop hκ)
  refine tendsto_atBot_mono' u ?_ (tendsto_neg_atTop_atBot.comp grow)
  have small : Tendsto (fun R : ℝ => exp (-(R * ((x + t) / 2 - t)))) atTop (𝓝 0) :=
    tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (by linarith))
  filter_upwards [hU, (small.comp grow).eventually (gt_mem_nhds hz), grow.eventually_ge_atTop 0] with k h1 h2 h3
  refine (hs _ (inner_corner (θ k).2)).resolve_left fun hc => ?_
  have := (far_left h.toSlopes (inner_corner (θ k).2) (whole h (θ k).2 ⊥ ⊤) h3 hc le_top (show t < (x + t) / 2 by linarith)).1 ⊥ le_rfl
  have k2 : (h.member (θ k)).upTo t ≤ exp (-((κ * ((θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) - |h.w'|) * ((x + t) / 2 - t))) := by
    simp only [Shape.member]; rw [div_le_iff₀ (total_pos h (θ k))]; exact this
  simp only [Function.comp_apply] at h2
  linarith

/-- The share before `t` is continuous in the parameters. -/
lemma share_cont (t : ℝ) : Continuous fun θ : Inside => (h.member θ).upTo t := by
  refine continuous_iff_continuousAt.mpr fun θ => ?_
  have in' : Tendsto (fun θ : Inside => (θ : ℝ × ℝ)) (𝓝 θ) (𝓝[Corner] (θ : ℝ × ℝ)) :=
    tendsto_nhdsWithin_iff.mpr ⟨continuous_subtype_val.continuousAt, .of_forall fun θ => inner_corner θ.2⟩
  have c1 := (cont_left h (inner_corner θ.2) θ.2.1 t).tendsto.comp in'
  have c2 := (cont_whole h (inner_corner θ.2) θ.2.1 (.inl θ.2.2)).tendsto.comp in'
  exact c1.div c2 (total_pos h θ).ne'

/-- The members with `u + v` above a number are a connected set. -/
lemma steep_connected (K : ℝ) : IsPreconnected {θ : Inside | K < (θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2} := by
  have conv : Convex ℝ (Inside ∩ {θ : ℝ × ℝ | K < θ.1 + θ.2}) := by
    refine Convex.inter ?_ ?_
    · exact (convex_Ioi (0 : ℝ)).prod (convex_Ioi (0 : ℝ)) |> fun c => by
        have : Inside = Ioi (0 : ℝ) ×ˢ Ioi (0 : ℝ) := rfl
        rw [this]; exact c
    · exact (convex_Ioi K).is_linear_preimage (f := fun θ : ℝ × ℝ => θ.1 + θ.2) ⟨fun x y => by simp only [Prod.fst_add, Prod.snd_add]; ring, fun c x => by simp only [Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring⟩
  let S : Set Inside := {θ | K < (θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2}
  have hS : IsPreconnected S := by
    have : ((↑) : Inside → ℝ × ℝ) '' S = Inside ∩ {θ : ℝ × ℝ | K < θ.1 + θ.2} := by
      ext x; constructor
      · rintro ⟨θ, hθ, rfl⟩; exact ⟨θ.2, hθ⟩
      · rintro ⟨h1, h2⟩; exact ⟨⟨x, h1⟩, h2, rfl⟩
    rw [← Topology.IsInducing.subtypeVal.isPreconnected_image, this]; exact conv.isPreconnected
  exact hS

/-- Members as steep as one likes with a given share before `t`. -/
lemma exists_share (t : ℝ) {z : ℝ} (h0 : 0 < z) (h1 : z < 1) (K : ℝ) : ∃ θ : Inside, K < (θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2 ∧ (h.member θ).upTo t = z := by
  have small : ∀ e : ℝ, 0 < e → ∃ R : ℝ, 0 ≤ R ∧ exp (-(R * 1)) < e := fun e he => by
    obtain ⟨R, hR, hR0⟩ := ((tendsto_exp_neg_atTop_nhds_zero.eventually (gt_mem_nhds he)).and (eventually_ge_atTop 0)).exists
    exact ⟨R, hR0, by rwa [mul_one]⟩
  -- with `u` large the law is after `t`
  obtain ⟨θa, ka, ha⟩ : ∃ θ : Inside, K < (θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2 ∧ (h.member θ).upTo t < z := by
    obtain ⟨R, hR, hRz⟩ := small z h0
    have p := h.posA (t + 1)
    obtain ⟨u, hu1, hu2, hu3⟩ := ((eventually_gt_atTop (0 : ℝ)).and ((eventually_gt_atTop K).and ((tendsto_id.atTop_mul_const p).eventually_ge_atTop (R + h.C' (t + 1) - h.w')))).exists
    refine ⟨⟨(u, 1), hu1, one_pos⟩, by simp only; linarith, ?_⟩
    have := (far_left h.toSlopes (θ := (u, 1)) ⟨hu1.le, zero_le_one⟩ (whole h ⟨hu1, one_pos⟩ ⊥ ⊤) hR (c := t + 1) (by unfold Slopes.slope; simp only [id] at hu3 ⊢; linarith) le_top (lt_add_one t)).1 ⊥ le_rfl
    rw [add_sub_cancel_left] at this
    simp only [Shape.member]
    rw [div_lt_iff₀ (total_pos h ⟨(u, 1), hu1, one_pos⟩)]
    exact this.trans_lt (mul_lt_mul_of_pos_right hRz (total_pos h ⟨(u, 1), hu1, one_pos⟩))
  obtain ⟨θb, kb, hb⟩ : ∃ θ : Inside, K < (θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2 ∧ z < (h.member θ).upTo t := by
    obtain ⟨R, hR, hRz⟩ := small (1 - z) (sub_pos.mpr h1)
    have p := h.posC (t - 1)
    obtain ⟨v, hu1, hu2, hu3⟩ := ((eventually_gt_atTop (0 : ℝ)).and ((eventually_gt_atTop K).and ((tendsto_id.atTop_mul_const p).eventually_ge_atTop (R + h.A' (t - 1) + h.w')))).exists
    refine ⟨⟨(1, v), one_pos, hu1⟩, by simp only; linarith, ?_⟩
    have := (far_right h.toSlopes (θ := (1, v)) ⟨zero_le_one, hu1.le⟩ (whole h ⟨one_pos, hu1⟩ ⊥ ⊤) hR (c := t - 1) (by unfold Slopes.slope; simp only [id] at hu3 ⊢; linarith) bot_le (sub_one_lt t)).1 ⊤ le_rfl
    rw [sub_sub_cancel] at this
    have k := member_over h ⟨(1, v), one_pos, hu1⟩ t
    have k2 : 1 - (h.member ⟨(1, v), one_pos, hu1⟩).upTo t < 1 - z := by
      rw [k, div_lt_iff₀ (total_pos h ⟨(1, v), one_pos, hu1⟩)]
      exact this.trans_lt (mul_lt_mul_of_pos_right hRz (total_pos h ⟨(1, v), one_pos, hu1⟩))
    linarith
  -- and between them
  obtain ⟨θ, hθ, e⟩ := (steep_connected K).intermediate_value ka kb (share_cont h t).continuousOn ⟨ha.le, hb.le⟩
  exact ⟨θ, hθ, e⟩

/-- Ever larger `u + v` with a share `z` before `t` that stays: they gather at `t`, as steeply as one likes. -/
theorem gathers_of_share {t z : ℝ} (h0 : 0 < z) (h1 : z < 1) {θ : ℕ → Inside} (hW : Tendsto (fun k => (θ k : ℝ × ℝ).1 + (θ k : ℝ × ℝ).2) atTop atTop) (hz : ∀ k, (h.member (θ k)).upTo t = z) :
    Gathers atTop (fun k => h.member (θ k)) t z ∧ Steeply atTop (fun k => h.member (θ k)) t := by
  have up : ∀ x < t, Tendsto (fun k => h.slope (θ k) x) atTop atTop := fun x hx => rises_before h hW h1 (.of_forall fun k => (hz k).le) hx
  have down : ∀ x > t, Tendsto (fun k => h.slope (θ k) x) atTop atBot := fun x hx => falls_after h hW h0 (.of_forall fun k => (hz k).ge) hx
  have small : ∀ {d : ℝ}, 0 < d → ∀ {g : ℕ → ℝ}, Tendsto g atTop atTop → Tendsto (fun k => exp (-(g k * d))) atTop (𝓝 0) := fun hd g hg =>
    tendsto_exp_neg_atTop_nhds_zero.comp (hg.atTop_mul_const hd)
  have G : Gathers atTop (fun k => h.member (θ k)) t z := by
    refine ⟨⟨h0, h1⟩, tendsto_const_nhds.congr fun k => (hz k).symm, fun x y hxy hyt => ?_, fun x y hxt hxy => ?_⟩
    · induction x with
      | bot => simpa [Member.bot] using tendsto_const_nhds
      | top => exact absurd hxy not_top_lt
      | coe x =>
        have hxy := EReal.coe_lt_coe_iff.mp hxy
        have hm : (x + y) / 2 < t := by linarith
        refine squeeze_zero' (.of_forall fun k => div_nonneg ((h.member (θ k)).nonneg _) ((h.member (θ k)).nonneg _)) ?_ (small (show 0 < (x + y) / 2 - x by linarith) (up _ hm))
        filter_upwards [(up _ hm).eventually_ge_atTop 0] with k hk
        have := (far_left h.toSlopes (inner_corner (θ k).2) (whole h (θ k).2 ⊥ y) hk le_rfl (EReal.coe_le_coe_iff.mpr (by linarith)) (show x < (x + y) / 2 by linarith)).1 ⊥ le_rfl
        rw [div_le_iff₀ ((h.member (θ k)).pos y)]
        simp only [Shape.member]
        rw [← mul_div_assoc]; exact div_le_div_of_nonneg_right this (total_pos h (θ k)).le
    · induction y with
      | bot => exact absurd hxy not_lt_bot
      | top => simpa [Member.top] using tendsto_const_nhds
      | coe y =>
        have hxy := EReal.coe_lt_coe_iff.mp hxy
        have hm : t < (x + y) / 2 := by linarith
        have dn : Tendsto (fun k => -h.slope (θ k) ((x + y) / 2)) atTop atTop := tendsto_neg_atBot_atTop.comp (down _ hm)
        refine squeeze_zero' (.of_forall fun k => div_nonneg (sub_nonneg.mpr ((h.member (θ k)).le_one _)) (sub_nonneg.mpr ((h.member (θ k)).le_one _))) ?_ (small (show 0 < y - (x + y) / 2 by linarith) dn)
        filter_upwards [dn.eventually_ge_atTop 0] with k hk
        have := (far_right h.toSlopes (inner_corner (θ k).2) (whole h (θ k).2 x ⊤) hk (by rw [neg_neg]) (EReal.coe_le_coe_iff.mpr (by linarith)) (show (x + y) / 2 < y by linarith)).1 ⊤ le_rfl
        rw [div_le_iff₀ (sub_pos.mpr ((h.member (θ k)).lt_one x)), member_over, member_over, ← mul_div_assoc]
        exact div_le_div_of_nonneg_right this (total_pos h (θ k)).le
  refine ⟨G, fun y hy => tendsto_atTop.mpr fun K => ?_⟩
  -- the log of the chance up to a time is concave, and it still has to get from `log z` to 0
  have lz : 0 < -log z := by have := log_neg h0 h1; linarith
  set d := -log z / (2 * max K 1) with hd
  have K1 : 0 < max K 1 := lt_max_of_lt_right one_pos
  have d0 : 0 < d := by positivity
  have hi := (G.high (x := ((t + d : ℝ) : EReal)) (EReal.coe_lt_coe_iff.mpr (by linarith))).log one_ne_zero
  rw [log_one] at hi
  filter_upwards [hi.eventually (lt_mem_nhds (show -(-log z / 2) < 0 by linarith))] with k hk
  have L := member_logConcave h (θ k)
  have anti : Antitone fun y : ℝ => (h.member (θ k)).dens y / (h.member (θ k)).upTo y := by
    refine antitone_of_hasDerivAt_nonpos (fun z => (L.hasDeriv_log_below z).2) fun z => ?_
    exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (L.pos z).le (by linarith [(L.below z).1])) (sq_nonneg _)
  refine le_trans ?_ (anti hy)
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun y : ℝ => log ((h.member (θ k)).upTo y)) _ (show t < t + d by linarith)
    (fun x _ => (L.hasDeriv_log_below x).1.continuousAt.continuousWithinAt) fun x _ => (L.hasDeriv_log_below x).1
  have a1 := anti hc.1.le
  simp only at a1 e ⊢
  rw [e] at a1
  refine le_trans ?_ a1
  rw [hz k]
  rw [add_sub_cancel_left, le_div_iff₀ d0]
  have : max K 1 * d = -log z / 2 := by rw [hd]; field_simp
  calc K * d ≤ max K 1 * d := by gcongr; exact le_max_left _ _
    _ ≤ _ := by rw [this]; linarith

/-- **Some members gather at any time**, with any share of the failures before it, and as steeply as one likes. -/
theorem tilt_gatherer (t : ℝ) : Gatherer h.member t := fun z h0 h1 => by
  choose θ hK hz using fun k : ℕ => exists_share h t h0 h1 k
  exact ⟨θ, gathers_of_share h h0 h1 (tendsto_atTop_mono (fun k => (hK k).le) tendsto_natCast_atTop_atTop) hz⟩

include h in
/-- Of the members with `u + v` above any number some give the side of a window up to `t` any share that is asked for. -/
lemma window_share {t : ℝ} {lw rw : EReal} (hl : lw < t) (hr : (t : EReal) < rw) {w : ℝ} (h0 : 0 < w) (h1 : w < 1) (K : ℝ) :
    ∃ θ : Inside, K < (θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2 ∧ T.mass θ lw t / T.mass θ lw rw = w := by
  -- with the share `z` before `t` the share of the window tends to `z`
  have at_z : ∀ z, 0 < z → z < 1 → ∀ V ∈ 𝓝 z, ∃ θ : Inside, K < (θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2 ∧ T.mass θ lw t / T.mass θ lw rw ∈ V := fun z z0 z1 V hV => by
    choose θ hK hz using fun k : ℕ => exists_share h t z0 z1 (max K k)
    have G := (gathers_of_share h z0 z1 (tendsto_atTop_mono (fun k => ((le_max_right _ _).trans_lt (hK k)).le) tendsto_natCast_atTop_atTop) hz).1
    have lim := (G.here.sub (G.low hl)).div ((G.high hr).sub (G.low hl)) (by norm_num)
    rw [sub_zero, sub_zero, div_one] at lim
    obtain ⟨k, hk⟩ := (lim.eventually_mem hV).exists
    refine ⟨θ k, (le_max_left _ _).trans_lt (hK k), ?_⟩
    have e : ((h.member (θ k)).upTo t - (h.member (θ k)).upTo lw) / ((h.member (θ k)).upTo rw - (h.member (θ k)).upTo lw) = T.mass (θ k) lw t / T.mass (θ k) lw rw := by
      have c1 := member_chance h (θ k) hl.le
      have c2 := member_chance h (θ k) (hl.trans hr).le
      unfold Member.chance at c1 c2
      rw [c1, c2, div_div_div_cancel_right₀ (total_pos h (θ k)).ne']
    rw [← e]; exact hk
  obtain ⟨θa, ka, ha⟩ := at_z (w / 2) (by linarith) (by linarith) (Iio w) (Iio_mem_nhds (by linarith))
  obtain ⟨θb, kb, hb⟩ := at_z ((1 + w) / 2) (by linarith) (by linarith) (Ioi w) (Ioi_mem_nhds (by linarith))
  have cont : Continuous fun θ : Inside => T.mass θ lw t / T.mass θ lw rw := by
    refine continuous_iff_continuousAt.mpr fun θ => ?_
    have c : ∀ e : EReal, ContinuousAt (fun θ : Inside => T.mass θ ⊥ e) θ := fun e => by
      have in' : Tendsto (fun θ : Inside => (θ : ℝ × ℝ)) (𝓝 θ) (𝓝[Corner] (θ : ℝ × ℝ)) :=
        tendsto_nhdsWithin_iff.mpr ⟨continuous_subtype_val.continuousAt, .of_forall fun θ => inner_corner θ.2⟩
      induction e with
      | bot => simp only [mass_self]; exact continuousAt_const
      | top => exact (cont_whole h (inner_corner θ.2) θ.2.1 (.inl θ.2.2)).tendsto.comp in'
      | coe e => exact (cont_left h (inner_corner θ.2) θ.2.1 e).tendsto.comp in'
    have d : ∀ {p q : EReal}, p ≤ q → ContinuousAt (fun θ : Inside => T.mass θ p q) θ := fun {p q} hpq => by
      refine ((c q).sub (c p)).congr (.of_forall fun θ => ?_)
      have := mass_split (T := T) (θ := θ) bot_le hpq (whole h θ.2 ⊥ q)
      simp only [Pi.sub_apply]; linarith
    exact (d hl.le).div (d (hl.trans hr).le) (mass_pos (hl.trans hr) (whole h θ.2 lw rw)).ne'
  obtain ⟨θ, hθ, e⟩ := (steep_connected K).intermediate_value ka kb cont.continuousOn ⟨le_of_lt ha, le_of_lt hb⟩
  exact ⟨θ, hθ, e⟩

end

end Surpyval.TruncatedTiltLaws
