import SurpyvalProofs.TruncatedTwoScales

/-!
# Two peaks for a family that is, close to one time, a law of a place and a spread

For **Theorem 9a** of `docs/proofs/truncated.rst`: `two_scales`. What it takes is `Scaled` (`TruncatedTwoScales.lean`).
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedTwoPeaks

open TruncatedDefinitions TruncatedTwoScales

variable {L : Law} {t : ℝ} {e₀ : EReal} {U : ℝ × ℝ → EReal → ℝ} {g : ℝ × ℝ → ℝ}

/-- With other parameters `(s, ζ)`, `s` a multiple, and a constant less. -/
lemma peak_scale {f : ℝ × ℝ → ℝ} {r c a b l h : ℝ} (hr : 0 < r) (hp : PeakIn (fun q : ℝ × ℝ => f (q.1 / r, q.2) + c) (InBox' a b l h) (Box a b l h)) : PeakIn f (InBox' (a / r) (b / r) l h) (Box (a / r) (b / r) l h) := by
  obtain ⟨-, -, -, p, hpU, hmax⟩ := hp
  refine ⟨isOpen_Ioo.prod isOpen_Ioo, isCompact_Icc.prod isCompact_Icc, prod_mono Ioo_subset_Icc_self Ioo_subset_Icc_self, (p.1 / r, p.2), ⟨⟨by have := hpU.1.1; dsimp only; gcongr, by have := hpU.1.2; dsimp only; gcongr⟩, hpU.2⟩, fun q hq => ?_⟩
  have e : ((q.1 * r) / r, q.2) = q := by rw [mul_div_cancel_right₀ _ hr.ne']
  have h1 := hq.1.1; have h2 := hq.1.2
  rw [div_le_iff₀ hr] at h1; rw [le_div_iff₀ hr] at h2
  obtain ⟨m1, m2⟩ := hmax (q.1 * r, q.2) ⟨⟨h1, h2⟩, hq.2⟩
  dsimp only at m1 m2
  rw [e] at m1 m2
  refine ⟨by linarith, fun hn => ?_⟩
  have := m2 fun h => hn ⟨⟨by have := h.1.1; dsimp only at this; rwa [div_lt_iff₀ hr], by have := h.1.2; dsimp only at this; rwa [lt_div_iff₀ hr]⟩, h.2⟩
  linarith

section
variable (hS : Scaled L t e₀ U g)
include hS

/-- What is far before `t` for the steepness is before nearly all. -/
lemma far_before {u : Ultrafilter ℕ} {s ζ d : ℕ → ℝ} {z R : ℝ} (hs : Tendsto s u atTop) (hζ : Tendsto ζ u (𝓝 z)) (hR : ∀ k, |ζ k| ≤ R) (hd : Tendsto (fun k => d k * s k) u atTop) : Tendsto (fun k => U (s k, ζ k) ((t - d k : ℝ) : EReal)) u (𝓝 0) := by
  obtain ⟨S, S0, fair, -⟩ := hS.fair R
  refine tendsto_order.mpr ⟨fun a ha => ?_, fun a ha => ?_⟩
  · filter_upwards [hs.eventually_ge_atTop S] with k hk
    obtain ⟨m, b, -⟩ := fair (s k, ζ k) hk (hR k)
    exact ha.trans_le (b.trans (m.monotone bot_le))
  · obtain ⟨y, hy⟩ := (L.low.eventually (gt_mem_nhds ha)).exists
    have near := hS.near u s ζ (fun _ => y - z) z (y - z) hs hζ tendsto_const_nhds
    rw [add_sub_cancel] at near
    filter_upwards [near.eventually (gt_mem_nhds hy), hs.eventually_ge_atTop S, hd.eventually_ge_atTop (-(y - z))] with k k1 k2 k3
    obtain ⟨m, -⟩ := fair (s k, ζ k) k2 (hR k)
    refine lt_of_le_of_lt (m.monotone (EReal.coe_le_coe_iff.mpr ?_)) k1
    have sk : 0 < s k := S0.trans_le k2
    have : -(d k) ≤ (y - z) / s k := by rw [le_div_iff₀ sk]; linarith
    linarith

/-- The log-likelihood is continuous where all is in order. -/
lemma lik_cont {R S : ℝ} (hfair : (∀ p : ℝ × ℝ, S ≤ p.1 → |p.2| ≤ R → StrictMono (U p) ∧ 0 ≤ U p ⊥ ∧ U p ⊤ = 1 ∧ 0 < g p) ∧ (∀ e, ContinuousOn (fun p => U p e) {p | S ≤ p.1 ∧ |p.2| ≤ R}) ∧ ContinuousOn g {p | S ≤ p.1 ∧ |p.2| ≤ R})
    {d e M w : ℝ} (he : e₀ < ((t - e : ℝ) : EReal)) : ContinuousOn (fun p => threeLik t e₀ d e M w (U p) (g p)) {p | S ≤ p.1 ∧ |p.2| ≤ R} := by
  obtain ⟨f1, f2, f3⟩ := hfair
  have top : ∀ x : EReal, x < ⊤ → ContinuousOn (fun p => log (1 - U p x)) {p | S ≤ p.1 ∧ |p.2| ≤ R} := fun x hx =>
    (continuousOn_const.sub (f2 x)).log fun p hp => by obtain ⟨m, -, h1, -⟩ := f1 p hp.1 hp.2; have := m hx; rw [h1] at this; exact (sub_pos.mpr this).ne'
  have e0 : e₀ < ⊤ := hS.before.trans (EReal.coe_lt_top t)
  unfold threeLik
  refine (((f3.log fun p hp => (f1 p hp.1 hp.2).2.2.2.ne').sub (top _ (EReal.coe_lt_top _))).add (continuousOn_const.mul (ContinuousOn.sub ?_ (top _ e0)))).add (continuousOn_const.mul ((top _ (EReal.coe_lt_top _)).sub (top _ e0)))
  exact ((f2 _).sub (f2 _)).log fun p hp => (sub_pos.mpr ((f1 p hp.1 hp.2).1 he)).ne'

/-- **Two peaks.** For a law whose tails fall fast enough and whose density is bounded, and a family that close to `t` is that law's: there are data of the three kinds with two peaks, with a steepness above any number that is asked for and places in one range, and an entry as close to `t` as one likes. -/
theorem two_scales (h : L.Steep) {C : ℝ} (hC : ∀ z, L.f z ≤ C) : ∃ R, 0 < R ∧ ∀ S r, 0 < r → ∃ d e M w, 0 < d ∧ d < r ∧ 0 < e ∧ e₀ < ((t - e : ℝ) : EReal) ∧ 0 < M ∧ 0 < w ∧ w < 1 ∧
    ∃ a₁ b₁ l₁ h₁ a₂ b₂ l₂ h₂, S ≤ a₁ ∧ b₁ < a₂ ∧ -R ≤ l₁ ∧ h₁ ≤ R ∧ -R ≤ l₂ ∧ h₂ ≤ R ∧ PeakIn (fun p => threeLik t e₀ d e M w (U p) (g p)) (InBox' a₁ b₁ l₁ h₁) (Box a₁ b₁ l₁ h₁) ∧
      PeakIn (fun p => threeLik t e₀ d e M w (U p) (g p)) (InBox' a₂ b₂ l₂ h₂) (Box a₂ b₂ l₂ h₂) := by
  obtain ⟨ζ₀, M, a, b, δ, M0, a0, δ0, in1, bd1⟩ := first_box h hC
  obtain ⟨a', b', Z, a0', Z0, in2, bd2⟩ := second_box h hC ζ₀ M0
  set w := L.F ζ₀ with hw
  set R := max (|ζ₀| + δ) Z with hR
  have R0 : 0 < R := lt_max_of_lt_right Z0
  obtain ⟨S₀, S0, fair⟩ := hS.fair R
  let d : ℕ → ℝ := fun k => 1 / ((k : ℝ) + 1)
  have d0 : ∀ k, 0 < d k := fun k => by simp only [d]; positivity
  have dl : Tendsto d atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
  have di : Tendsto (fun k => (d k)⁻¹) atTop atTop := by
    have : Tendsto (fun k : ℕ => (k : ℝ) + 1) atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
    refine this.congr fun k => ?_; simp only [d, one_div, inv_inv]
  let e : ℕ → ℝ := fun k => d k ^ 2
  have ed : ∀ k, 0 < e k := fun k => by simp only [e]; have := d0 k; positivity
  have el : Tendsto e atTop (𝓝 0) := by have := dl.pow 2; simpa using this
  have eok : ∀ᶠ k in atTop, e₀ < ((t - e k : ℝ) : EReal) := by
    obtain ⟨c, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hS.before
    have h2 := EReal.coe_lt_coe_iff.mp h2
    filter_upwards [el.eventually (gt_mem_nhds (sub_pos.mpr h2))] with k hk
    exact h1.trans (EReal.coe_lt_coe_iff.mpr (by linarith))
  -- places of both boxes are in range
  have r1 : ∀ ζ ∈ Icc (ζ₀ - δ) (ζ₀ + δ), |ζ| ≤ R := fun ζ hζ => by
    refine le_trans (abs_le.mpr ⟨?_, ?_⟩) (le_max_left _ _)
    · have := neg_abs_le ζ₀; linarith [hζ.1]
    · have := le_abs_self ζ₀; linarith [hζ.2]
  have r2 : ∀ ζ ∈ Icc (-Z) Z, |ζ| ≤ R := fun ζ hζ => (abs_le.mpr hζ).trans (le_max_right _ _)
  -- the parts that both limits have
  have common : ∀ (u : Ultrafilter ℕ) (s ζ x : ℕ → ℝ) (z y : ℝ), (u : Filter ℕ) ≤ atTop → Tendsto s u atTop → Tendsto ζ u (𝓝 z) → Tendsto x u (𝓝 y) → (∀ᶠ k in (u : Filter ℕ), -(e k) = x k / s k) →
      Tendsto (fun k => M * w * (log (U (s k, ζ k) ((t - e k : ℝ) : EReal) - U (s k, ζ k) e₀) - log (1 - U (s k, ζ k) e₀)) + M * (1 - w) * (log (1 - U (s k, ζ k) t) - log (1 - U (s k, ζ k) e₀))) u
        (𝓝 (M * (w * log (L.F (z + y)) + (1 - w) * log (TruncatedTwoScales.past L z)))) := fun u s ζ x z y _ hs hζ hx hex => by
    have s0 := hS.start u s ζ z hs hζ
    have s1 := (hS.near u s ζ x z y hs hζ hx).congr' (hex.mono fun k hk => by rw [← hk, ← sub_eq_add_neg])
    have s2 := hS.near u s ζ (fun _ => 0) z 0 hs hζ tendsto_const_nhds
    simp only [zero_div, add_zero] at s2
    have l0 := (s0.const_sub 1).log (by norm_num)
    rw [sub_zero, log_one] at l0
    have l1 := (s1.sub s0).log (by rw [sub_zero]; exact (L.F_pos _).ne')
    have l2 := (s2.const_sub 1).log (sub_pos.mpr (L.F_lt_one z)).ne'
    have := ((l1.sub l0).const_mul (M * w)).add ((l2.sub l0).const_mul (M * (1 - w)))
    rw [sub_zero, sub_zero, sub_zero] at this
    refine this.trans (le_of_eq ?_)
    congr 1; unfold TruncatedTwoScales.past; ring
  have dens : ∀ (u : Ultrafilter ℕ) (s ζ : ℕ → ℝ) (z : ℝ), (∀ k, |ζ k| ≤ R) → Tendsto s u atTop → Tendsto ζ u (𝓝 z) → Tendsto (fun k => log (g (s k, ζ k)) - log (s k)) u (𝓝 (log (L.f z))) := fun u s ζ z hb hs hζ => by
    refine ((hS.dens u s ζ z hs hζ).log (L.pos z).ne').congr' ?_
    filter_upwards [hs.eventually_ge_atTop S₀] with k hk
    exact log_div (fair.1 (s k, ζ k) hk (hb k)).2.2.2.ne' (S0.trans_le hk).ne'
  -- the first scale
  have one := peak_of_limit (g := fun k q => threeLik t e₀ (d k) (e k) M w (U (q.1 / d k, q.2)) (g (q.1 / d k, q.2)) + log (d k)) in1 bd1 (by
      filter_upwards [eok, di.eventually_ge_atTop (S₀ / a)] with k k1 k2
      refine ContinuousOn.add ?_ continuousOn_const
      refine (lik_cont hS fair k1).comp (f := fun q : ℝ × ℝ => (q.1 / d k, q.2)) (by fun_prop) fun q hq => ⟨?_, r1 _ hq.2⟩
      rw [div_le_iff₀ a0] at k2
      have := mul_le_mul_of_nonneg_left hq.1.1 (inv_pos.mpr (d0 k)).le
      dsimp only; rw [div_eq_inv_mul]; linarith) fun u q q₀ hu hq h0 hlim => by
    have h1 : Tendsto (fun k => (q k).1) u (𝓝 q₀.1) := (continuous_fst.tendsto _).comp hlim
    have h2 : Tendsto (fun k => (q k).2) u (𝓝 q₀.2) := (continuous_snd.tendsto _).comp hlim
    have q0 : 0 < q₀.1 := a0.trans_le h0.1.1
    have qk : ∀ k, 0 < (q k).1 := fun k => a0.trans_le (hq k).1.1
    have hs : Tendsto (fun k => (q k).1 / d k) u atTop := by simp only [div_eq_mul_inv]; exact h1.pos_mul_atTop q0 (di.mono_left hu)
    have n1 := hS.near u _ _ (fun k => -(q k).1) q₀.2 (-q₀.1) hs h2 h1.neg
    have n1 : Tendsto (fun k => U ((q k).1 / d k, (q k).2) ((t - d k : ℝ) : EReal)) u (𝓝 (L.F (q₀.2 - q₀.1))) := by
      rw [← sub_eq_add_neg] at n1
      refine n1.congr fun k => ?_
      have : t + -(q k).1 / ((q k).1 / d k) = t - d k := by have := (qk k).ne'; have := (d0 k).ne'; field_simp; ring
      rw [this]
    have c := common u _ _ (fun k => -((q k).1 * d k)) q₀.2 0 hu hs h2 (by have := (h1.mul (dl.mono_left hu)).neg; simpa using this) (.of_forall fun k => by
      simp only [e]; have := (qk k).ne'; have := (d0 k).ne'; field_simp)
    rw [add_zero] at c
    have dd := dens u _ _ q₀.2 (fun k => r1 _ (hq k).2) hs h2
    have p1 := (n1.const_sub 1).log (sub_pos.mpr (L.F_lt_one _)).ne'
    have := ((dd.add (h1.log q0.ne')).sub p1).add c
    refine (this.congr fun k => ?_).trans (le_of_eq ?_)
    · rw [log_div (qk k).ne' (d0 k).ne']; simp only [threeLik]; ring
    · congr 1; unfold firstV TruncatedTwoScales.past; ring
  -- the second scale
  have two := peak_of_limit (g := fun k q => threeLik t e₀ (d k) (e k) M w (U (q.1 / e k, q.2)) (g (q.1 / e k, q.2)) + log (e k)) in2 bd2 (by
      have ei : Tendsto (fun k => (e k)⁻¹) atTop atTop := by have := di.atTop_mul_atTop₀ di; exact this.congr fun k => by simp only [e]; rw [sq, mul_inv]
      filter_upwards [eok, ei.eventually_ge_atTop (S₀ / a')] with k k1 k2
      refine ContinuousOn.add ?_ continuousOn_const
      refine (lik_cont hS fair k1).comp (f := fun q : ℝ × ℝ => (q.1 / e k, q.2)) (by fun_prop) fun q hq => ⟨?_, r2 _ hq.2⟩
      rw [div_le_iff₀ a0'] at k2
      have := mul_le_mul_of_nonneg_left hq.1.1 (inv_pos.mpr (ed k)).le
      dsimp only; rw [div_eq_inv_mul]; linarith) fun u q q₀ hu hq h0 hlim => by
    have h1 : Tendsto (fun k => (q k).1) u (𝓝 q₀.1) := (continuous_fst.tendsto _).comp hlim
    have h2 : Tendsto (fun k => (q k).2) u (𝓝 q₀.2) := (continuous_snd.tendsto _).comp hlim
    have q0 : 0 < q₀.1 := a0'.trans_le h0.1.1
    have qk : ∀ k, 0 < (q k).1 := fun k => a0'.trans_le (hq k).1.1
    have ei : Tendsto (fun k => (e k)⁻¹) atTop atTop := by have := di.atTop_mul_atTop₀ di; exact this.congr fun k => by simp only [e]; rw [sq, mul_inv]
    have hs : Tendsto (fun k => (q k).1 / e k) u atTop := by simp only [div_eq_mul_inv]; exact h1.pos_mul_atTop q0 (ei.mono_left hu)
    have n1 := far_before hS (d := d) hs h2 (fun k => r2 _ (hq k).2) (by
      have := h1.pos_mul_atTop q0 (di.mono_left hu)
      refine this.congr fun k => ?_
      simp only [e]; have := (d0 k).ne'; field_simp)
    have c := common u _ _ (fun k => -(q k).1) q₀.2 (-q₀.1) hu hs h2 h1.neg (.of_forall fun k => by
      have := (qk k).ne'; have := (ed k).ne'; field_simp)
    rw [← sub_eq_add_neg] at c
    have dd := dens u _ _ q₀.2 (fun k => r2 _ (hq k).2) hs h2
    have p1 := (n1.const_sub 1).log (by norm_num)
    rw [sub_zero, log_one] at p1
    have := ((dd.add (h1.log q0.ne')).sub p1).add c
    refine (this.congr fun k => ?_).trans (le_of_eq ?_)
    · rw [log_div (qk k).ne' (ed k).ne']; simp only [threeLik]; ring
    · congr 1; unfold secondV; ring
  refine ⟨R, R0, fun S r hr => ?_⟩
  obtain ⟨k, k1, k2, k3, k4, k5, k6⟩ := (one.and (two.and (eok.and ((di.eventually_ge_atTop (S / a)).and ((di.eventually_gt_atTop (b / a')).and (dl.eventually (gt_mem_nhds hr))))))).exists
  have b0 : 0 < b := a0.trans (in1.1.1.trans in1.1.2)
  refine ⟨d k, e k, M, w, d0 k, k6, ed k, k3, M0, L.F_pos _, L.F_lt_one _, a / d k, b / d k, ζ₀ - δ, ζ₀ + δ, a' / e k, b' / e k, -Z, Z, ?_, ?_, ?_, ?_, ?_, ?_, peak_scale (d0 k) k1, peak_scale (ed k) k2⟩
  · rw [div_le_iff₀ a0] at k4; rw [div_eq_inv_mul]; exact k4
  · rw [div_lt_iff₀ a0'] at k5
    have : a' / e k = (d k)⁻¹ * a' / d k := by simp only [e]; have := (d0 k).ne'; field_simp
    rw [this]; exact div_lt_div_of_pos_right k5 (d0 k)
  · have := (abs_le.mp (r1 (ζ₀ - δ) ⟨le_rfl, by linarith⟩)).1; linarith
  · exact (abs_le.mp (r1 (ζ₀ + δ) ⟨by linarith, le_rfl⟩)).2
  · exact neg_le_neg (le_max_right _ _)
  · exact le_max_right _ _

end

end Surpyval.TruncatedTwoPeaks
