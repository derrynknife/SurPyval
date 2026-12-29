import SurpyvalProofs.MultistateNearFit
import SurpyvalProofs.FirstPageExists

/-!
# Causes with a law each, and windows: Theorem 23

Of `docs/proofs/multistate.rst`: next to the fit the second derivatives of the windows are bounded over a whole box, and where the bounds add to something that is
not below 0 in any direction the log-likelihood is concave there; and what follows for the fit.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateRatio

open FirstPageLaw FirstPageFamilies FirstPageLooked MultistateLaws

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-! ## Second derivatives along lines -/

/-- Along the line from `θ` in the direction `v` the function `f` has a second derivative at `θ`, and minus that is at least `w`. -/
def Bends (f : E → ℝ) (θ v : E) (w : ℝ) : Prop :=
  ∃ (D : ℝ → ℝ) (d : ℝ), (∀ᶠ t in 𝓝 (0 : ℝ), HasDerivAt (fun t => f (θ + t • v)) (D t) t) ∧ HasDerivAt D d 0 ∧ w ≤ -d

lemma Bends.add {f g : E → ℝ} {θ v : E} {w w' : ℝ} (hf : Bends f θ v w) (hg : Bends g θ v w') : Bends (fun θ => f θ + g θ) θ v (w + w') := by
  obtain ⟨D, d, h1, h2, h3⟩ := hf
  obtain ⟨D', d', h1', h2', h3'⟩ := hg
  refine ⟨fun t => D t + D' t, d + d', ?_, h2.add h2', by linarith⟩
  filter_upwards [h1, h1'] with t a b using a.add b

lemma Bends.smul {f : E → ℝ} {θ v : E} {w n : ℝ} (hn : 0 ≤ n) (hf : Bends f θ v w) : Bends (fun θ => n * f θ) θ v (n * w) := by
  obtain ⟨D, d, h1, h2, h3⟩ := hf
  refine ⟨fun t => n * D t, n * d, ?_, h2.const_mul n, by nlinarith [mul_le_mul_of_nonneg_left h3 hn]⟩
  filter_upwards [h1] with t a using a.const_mul n

lemma bends_const (c : ℝ) (θ v : E) : Bends (fun _ => c) θ v 0 :=
  ⟨fun _ => 0, 0, Eventually.of_forall fun t => hasDerivAt_const t c, hasDerivAt_const 0 0, by simp⟩

lemma Bends.sum {ι : Type*} (s : Finset ι) {f : ι → E → ℝ} {θ v : E} {w : ι → ℝ} (h : ∀ i ∈ s, Bends (f i) θ v (w i)) :
    Bends (fun θ => ∑ i ∈ s, f i θ) θ v (∑ i ∈ s, w i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using bends_const 0 θ v
  | insert i s hi ih =>
    simp only [Finset.sum_insert hi]
    exact (h i (Finset.mem_insert_self i s)).add (ih fun j hj => h j (Finset.mem_insert_of_mem hj))

lemma Bends.mono {f : E → ℝ} {θ v : E} {w w' : ℝ} (h : Bends f θ v w) (hw : w' ≤ w) : Bends f θ v w' := by
  obtain ⟨D, d, h1, h2, h3⟩ := h; exact ⟨D, d, h1, h2, hw.trans h3⟩

lemma Bends.congr {f g : E → ℝ} {θ v : E} {w : ℝ} (h : Bends f θ v w) (hfg : ∀ᶠ t in 𝓝 (0 : ℝ), g (θ + t • v) = f (θ + t • v)) : Bends g θ v w := by
  obtain ⟨D, d, h1, h2, h3⟩ := h
  refine ⟨D, d, ?_, h2, h3⟩
  filter_upwards [h1, eventually_eventually_nhds.mpr hfg] with t a b using a.congr_of_eventuallyEq b

lemma affine_line (f : E →ᵃ[ℝ] ℝ) (θ v : E) (t : ℝ) : f (θ + t • v) = f θ + t * f.linear v := by
  have := f.map_vadd θ (t • v)
  rw [vadd_eq_add, vadd_eq_add, map_smul, smul_eq_mul] at this
  rw [add_comm θ, this, add_comm]

/-- A piece at a place that is linear in the parameters. -/
lemma Piece.bends {q q₁ q₂ : ℝ → ℝ} (h : Piece q q₁ q₂) (f : E →ᵃ[ℝ] ℝ) (θ v : E) : Bends (fun θ => q (f θ)) θ v (-q₂ (f θ) * f.linear v ^ 2) := by
  have hz : ∀ t : ℝ, HasDerivAt (fun t : ℝ => f (θ + t • v)) (f.linear v) t := fun t => by
    simp only [affine_line]; simpa using ((hasDerivAt_id t).mul_const (f.linear v)).const_add (f θ)
  refine ⟨fun t => q₁ (f (θ + t • v)) * f.linear v, q₂ (f θ) * f.linear v ^ 2, Eventually.of_forall fun t => (h.d1 _).comp t (hz t), ?_, by linarith⟩
  have h1 := ((h.d2 (f (θ + (0 : ℝ) • v))).comp (0 : ℝ) (hz 0)).mul_const (f.linear v)
  refine h1.congr_deriv ?_
  rw [zero_smul, add_zero]; ring

/-- The log of a slope: its second derivative is `-(v_b / b) ^ 2`. -/
lemma log_bends (f : E →ᵃ[ℝ] ℝ) {θ : E} (hθ : 0 < f θ) (v : E) : Bends (fun θ => log (f θ)) θ v ((f.linear v / f θ) ^ 2) := by
  have hz : ∀ t : ℝ, HasDerivAt (fun t : ℝ => f (θ + t • v)) (f.linear v) t := fun t => by
    simp only [affine_line]; simpa using ((hasDerivAt_id t).mul_const (f.linear v)).const_add (f θ)
  have h0 : f (θ + (0 : ℝ) • v) = f θ := by simp
  have hpos : ∀ᶠ t in 𝓝 (0 : ℝ), 0 < f (θ + t • v) := (hz 0).continuousAt.eventually (lt_mem_nhds (show 0 < f (θ + (0 : ℝ) • v) by rwa [h0]))
  refine ⟨fun t => f.linear v / f (θ + t • v), -(f.linear v / f θ) ^ 2, ?_, ?_, by simp⟩
  · filter_upwards [hpos] with t ht using (hz t).log ht.ne'
  · have := (hasDerivAt_const (0 : ℝ) (f.linear v)).div (hz 0) (by rw [h0]; exact hθ.ne')
    refine this.congr_deriv ?_
    rw [h0]; field_simp; ring

/-- Where minus the second derivatives are not below 0 along any line, a function is concave. -/
lemma concave_of_bends {f : E → ℝ} {Q : Set E} (hQ : Convex ℝ Q) (h : ∀ θ ∈ Q, ∀ v, Bends f θ v 0) : ConcaveOn ℝ Q f := by
  refine GeneralBest.concaveOn_of_lines hQ fun x hx y hy => ?_
  set F : ℝ → ℝ := fun t => f (x + t • (y - x))
  have key : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt F (deriv F t) t ∧ ∃ d ≤ 0, HasDerivAt (deriv F) d t := fun t ht => by
    have hθ : x + t • (y - x) ∈ Q := hQ.add_smul_sub_mem hx hy ht
    obtain ⟨D, d, h1, h2, h3⟩ := h _ hθ (y - x)
    -- the same line, begun at `t`
    have e : ∀ s : ℝ, f (x + t • (y - x) + s • (y - x)) = F (t + s) := fun s => by simp only [F]; congr 1; rw [add_smul]; abel
    simp only [e] at h1
    have h4 : ∀ᶠ s in 𝓝 (0 : ℝ), HasDerivAt F (D s) (t + s) := by
      filter_upwards [h1] with s hs
      have h6 : HasDerivAt (fun r : ℝ => F (t + (r - t))) (D s) (t + s) :=
        HasDerivAt.comp_sub_const (f := fun r => F (t + r)) (t + s) t (by simpa using hs)
      simpa using h6
    have h7 : ∀ᶠ r in 𝓝 t, HasDerivAt F (D (r - t)) r := by
      have h8 : Tendsto (fun r : ℝ => r - t) (𝓝 t) (𝓝 0) := by simpa using (continuous_id.sub continuous_const).tendsto t (f := fun r : ℝ => r - t)
      filter_upwards [h8.eventually h4] with r hr
      simpa using hr
    have h9 : HasDerivAt F (D 0) t := by simpa using h7.self_of_nhds
    refine ⟨by rw [h9.deriv]; exact h9, d, by linarith, ?_⟩
    have h10 : HasDerivAt (fun r : ℝ => D (r - t)) d t := HasDerivAt.comp_sub_const (f := D) t t (by simpa using h2)
    refine h10.congr_of_eventuallyEq ?_
    filter_upwards [h7] with r hr using hr.deriv
  classical
  refine ⟨deriv F, fun t => if ht : t ∈ Icc (0 : ℝ) 1 then (key t ht).2.choose else 0, fun t ht => ⟨(key t ht).1, ?_, ?_⟩⟩
  · simp only [ht, dite_true]; exact (key t ht).2.choose_spec.2
  · simp only [ht, dite_true]; exact (key t ht).2.choose_spec.1

/-! ## The windows of the model -/

variable {K : Type*} [Fintype K] [DecidableEq K] {m : ℕ}

/-- The pieces of `g` for a window of `k`: the log density of its law, and the log survivals of the others. -/
noncomputable def qOf (L : K → Law) (k i : K) : ℝ → ℝ := if i = k then (L i).h else fun w => log (1 - (L i).F w)
noncomputable def q₁Of (L : K → Law) (k i : K) : ℝ → ℝ := if i = k then (L i).h' else s₁ (L i)
noncomputable def q₂Of (L : K → Law) (h₂ : K → ℝ → ℝ) (k i : K) : ℝ → ℝ := if i = k then h₂ i else s₂ (L i)

/-- `g(y; θ)`: the log of the function under the integral of a window of `k`, but for `log b_k`. -/
noncomputable def Setting.g (D : Setting E K m) (i : Fin m) (k : K) (θ : E) (u : ℝ) : ℝ := ∑ j, qOf D.L k j (D.b j θ * u + D.a i j θ)

/-- Its slope in the parameters along `v`, and minus its second derivative along `v` with the other sign. -/
noncomputable def Setting.g₁ (D : Setting E K m) (i : Fin m) (k : K) (v θ : E) (u : ℝ) : ℝ :=
  ∑ j, q₁Of D.L k j (D.b j θ * u + D.a i j θ) * ((D.b j).linear v * u + (D.a i j).linear v)

noncomputable def Setting.g₂ (D : Setting E K m) (h₂ : K → ℝ → ℝ) (i : Fin m) (k : K) (v θ : E) (u : ℝ) : ℝ :=
  ∑ j, q₂Of D.L h₂ k j (D.b j θ * u + D.a i j θ) * ((D.b j).linear v * u + (D.a i j).linear v) ^ 2

lemma pieces_good {L : K → Law} {h₂ : K → ℝ → ℝ} (hL : ∀ i, Tame (L i) (h₂ i)) (k : K) {b : K → ℝ} (hb : ∀ i, 0 < b i) {c : Clock} {l r : EReal} {Y : ℝ}
    (hr : ∀ u ∈ winY c l r, u ≤ Y) : Good (qOf L k) (q₁Of L k) (q₂Of L h₂ k) b k (winY c l r) Y where
  piece i := by
    unfold qOf q₁Of q₂Of
    split_ifs
    exacts [(hL i).piece, survival_piece (hL i)]
  tail := by
    obtain ⟨A, B, C, T⟩ := FirstPageExists.exists_tails (L k)
    exact ⟨C, B, T.B_pos, fun w => by simp only [qOf, ite_true]; exact T.log_dens w⟩
  le i hi w := by
    simp only [qOf, hi, ite_false]
    exact log_nonpos (sub_pos.mpr ((L i).F_lt_one w)).le (by linarith [(L i).F_pos w])
  slope := hb
  meas := (winY_ord c l r).measurableSet
  ends := hr

lemma exp_g (D : Setting E K m) (i : Fin m) (k : K) (θ : E) (u : ℝ) :
    exp (D.g i k θ u) = (D.L k).φ (D.b k θ * u + D.a i k θ) * ∏ j ∈ Finset.univ.erase k, (1 - (D.L j).F (D.b j θ * u + D.a i j θ)) := by
  unfold Setting.g
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k), exp_add, exp_sum]
  congr 1
  · simp [qOf, Law.φ]
  · refine Finset.prod_congr rfl fun j hj => ?_
    simp only [qOf, Finset.ne_of_mem_erase hj, ite_false]
    exact exp_log (sub_pos.mpr ((D.L j).F_lt_one _))

/-- The chance of a window is `b_k` times the integral of `e ^ g` over `y`. -/
lemma chance_g (D : Setting E K m) {θ : E} (hθ : θ ∈ D.Slopes) (i : Fin m) (l r : EReal) (k : K) :
    chance (D.laws i θ) (.within l r k) = D.b k θ * ∫ u in winY D.c l r, exp (D.g i k θ u) := by
  have hb := hθ k
  have hUm := (winY_ord D.c l r).measurableSet
  have himg : (fun u => D.b k θ * u + D.a i k θ) '' winY D.c l r = Between (winY D.c l r) (D.a i k) (D.b k) θ := by
    ext z; constructor
    · rintro ⟨u, hu, rfl⟩
      show (D.b k θ * u + D.a i k θ - D.a i k θ) / D.b k θ ∈ winY D.c l r
      rwa [add_sub_cancel_right, mul_div_cancel_left₀ _ hb.ne']
    · intro hz; exact ⟨_, hz, by simp only; field_simp; ring⟩
  rw [window_chance D hθ, ← himg, integral_image_eq_integral_abs_deriv_smul hUm
    (f := fun u => D.b k θ * u + D.a i k θ) (f' := fun _ => D.b k θ)
    (fun u _ => ((((hasDerivAt_id u).const_mul (D.b k θ)).add_const (D.a i k θ)).congr_deriv (mul_one _)).hasDerivWithinAt)
    (fun u _ u' _ h => mul_left_cancel₀ hb.ne' (add_right_cancel h)), ← integral_const_mul]
  refine setIntegral_congr_fun hUm fun u _ => ?_
  simp only [smul_eq_mul]
  rw [exp_g, abs_of_pos hb, add_sub_cancel_right, mul_div_cancel_left₀ _ hb.ne']
  congr 2
  exact Finset.prod_congr rfl fun j _ => by rw [add_comm]

/-- **Theorem 23** of multistate.rst. The parameters `Q` hold the fit `θ₀`, and the slopes are above 0 in them. For the window `i`, of the cause `k` and with an end, and a
direction `v`: `M` is at least the size of the change of `g` from `θ₀` in `Q`, `e` that of its slope along `v`, and `c` at most minus its second derivative along `v`, and not
below 0. Then at every `θ` in `Q` minus the second derivative, along `v`, of the log of the integral of the window is at least the number `nearBound`, for any `κ > 0` and any `n`; and with the
log of `b_k` that of the log of its chance is at least that and `(v_b / b_k) ^ 2`. (The four integrals of the number are asked to be finite, and the laws to have a second derivative
of their log density: `Tame`.) -/
theorem near_fit_window (D : Setting E K m) {h₂ : K → ℝ → ℝ} (hL : ∀ j, Tame (D.L j) (h₂ j)) {i : Fin m} {l r : EReal} {k : K} (hlr : l < r)
    (hs : start D.c < r) (hr : r < ⊤) {Q : Set E} (hQ : Q ⊆ D.Slopes) {θ₀ : E} {v : E} {M c e : ℝ → ℝ} {κ n : ℝ} (hκ : 0 < κ)
    (hM : ∀ θ ∈ Q, ∀ u ∈ winY D.c l r, |D.g i k θ u - D.g i k θ₀ u| ≤ M u)
    (hc : ∀ θ ∈ Q, ∀ u ∈ winY D.c l r, 0 ≤ c u ∧ c u ≤ -D.g₂ h₂ i k v θ u)
    (he : ∀ θ ∈ Q, ∀ u ∈ winY D.c l r, |D.g₁ i k v θ u - D.g₁ i k v θ₀ u| ≤ e u)
    (iu : IntegrableOn (fun u => exp (D.g i k θ₀ u + M u)) (winY D.c l r)) (il : IntegrableOn (fun u => exp (D.g i k θ₀ u - M u)) (winY D.c l r))
    (ic : IntegrableOn (fun u => c u * exp (D.g i k θ₀ u - M u)) (winY D.c l r))
    (iv : IntegrableOn (fun u => ((1 + κ) * (D.g₁ i k v θ₀ u - n) ^ 2 + (1 + 1 / κ) * e u ^ 2) * exp (D.g i k θ₀ u + M u)) (winY D.c l r)) :
    ∀ θ ∈ Q, Bends (fun θ => log (∫ u in winY D.c l r, exp (D.g i k θ u))) θ v
        (nearBound (volume.restrict (winY D.c l r)) (D.g i k θ₀) (D.g₁ i k v θ₀) M c e κ n) ∧
      Bends (fun θ => log (chance (D.laws i θ) (.within l r k))) θ v
        (((D.b k).linear v / D.b k θ) ^ 2 + nearBound (volume.restrict (winY D.c l r)) (D.g i k θ₀) (D.g₁ i k v θ₀) M c e κ n) := by
  intro θ hθ
  set U := winY D.c l r
  have hU : 0 < volume U := winY_pos hlr hs
  have hUm : MeasurableSet U := (winY_ord D.c l r).measurableSet
  -- the window ends
  have hY : ∀ u ∈ U, u ≤ D.c.at r.toReal := fun u hu => by
    have hrr : ((r.toReal : ℝ) : EReal) = r := EReal.coe_toReal hr.ne (ne_bot_of_gt hs)
    have h1 : back D.c u ≤ r.toReal := EReal.coe_le_coe_iff.mp (by rw [hrr]; exact hu.2)
    rcases h1.eq_or_lt with h | h
    · rw [← h, at_back]
    · have := at_strict (back_start D.c u) h
      rw [at_back] at this; exact this.le
  have hS := hQ hθ
  have good := pieces_good hL k (b := fun j => D.b j θ) hS hY
  -- `g` along the line
  set a : K → ℝ := fun j => D.a i j θ
  set b : K → ℝ := fun j => D.b j θ
  set α : K → ℝ := fun j => (D.a i j).linear v
  set β : K → ℝ := fun j => (D.b j).linear v
  have eg : ∀ t u, D.g i k (θ + t • v) u = gAt (qOf D.L k) a b α β t u := fun t u => by
    unfold Setting.g gAt; simp only [affine_line]; rfl
  have eg0 : D.g i k θ = gAt (qOf D.L k) a b α β 0 := funext fun u => by rw [← eg, zero_smul, add_zero]
  have eg1 : D.g₁ i k v θ = g₁At (q₁Of D.L k) a b α β 0 := funext fun u => by
    unfold Setting.g₁ g₁At; simp only [zero_mul, add_zero]; rfl
  have eg2 : D.g₂ h₂ i k v θ = g₂At (q₂Of D.L h₂ k) a b α β 0 := funext fun u => by
    unfold Setting.g₂ g₂At; simp only [zero_mul, add_zero]; rfl
  obtain ⟨T, h1, h2⟩ := window_bend (a := a) (α := α) (β := β) good hU
  obtain ⟨t₀, ht₀, bd, hbd, hdom⟩ := window_dominated (a := a) (α := α) (β := β) good
  have hdom := hdom 0 (by simpa using ht₀)
  have cont := gAt_continuous (a := a) (b := b) (α := α) (β := β) good.piece 0
  have mem : ∀ᵐ u ∂(volume.restrict U), u ∈ U := ae_restrict_mem hUm
  have hbd' : IntegrableOn bd U := hbd.integrableOn
  have iG : IntegrableOn (fun u => exp (D.g i k θ u)) U := by
    rw [eg0]; exact hbd'.mono' cont.1.rexp.aestronglyMeasurable (by
      filter_upwards [mem] with u hu; rw [Real.norm_eq_abs, abs_of_pos (exp_pos _)]; exact (hdom u hu).1)
  have i1 : IntegrableOn (fun u => D.g₁ i k v θ u * exp (D.g i k θ u)) U := by
    rw [eg0, eg1]; exact hbd'.mono' (cont.2.1.mul cont.1.rexp).aestronglyMeasurable (by filter_upwards [mem] with u hu using (hdom u hu).2.1)
  have i3 : IntegrableOn (fun u => (D.g₂ h₂ i k v θ u + D.g₁ i k v θ u ^ 2) * exp (D.g i k θ u)) U := by
    rw [eg0, eg1, eg2]; exact hbd'.mono' ((cont.2.2.add (cont.2.1.pow 2)).mul cont.1.rexp).aestronglyMeasurable (by
      filter_upwards [mem] with u hu using (hdom u hu).2.2)
  -- the square of the slope: at most what it is at the fit and by how much it changes
  have i11 : IntegrableOn (fun u => D.g₁ i k v θ u ^ 2 * exp (D.g i k θ u)) U := by
    have h5 : IntegrableOn (fun u => 2 * ((1 + κ) * (D.g₁ i k v θ₀ u - n) ^ 2 + (1 + 1 / κ) * e u ^ 2) * exp (D.g i k θ₀ u + M u)
        + 2 * n ^ 2 * exp (D.g i k θ₀ u + M u)) U := by
      refine ((iv.const_mul 2).add (iu.const_mul (2 * n ^ 2))).congr (ae_of_all _ fun u => ?_)
      simp only [Pi.add_apply]; ring
    refine h5.mono' (by rw [eg0, eg1]; exact ((cont.2.1.pow 2).mul cont.1.rexp).aestronglyMeasurable) ?_
    filter_upwards [mem] with u hu
    rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (sq_nonneg _) (exp_pos _).le), ← add_mul]
    have h6 := he θ hθ u hu
    have h7 := hM θ hθ u hu
    have h8 : (D.g₁ i k v θ u - D.g₁ i k v θ₀ u) ^ 2 ≤ e u ^ 2 := sq_le_sq' (by linarith [(abs_le.mp h6).1]) (abs_le.mp h6).2
    refine mul_le_mul ?_ (exp_le_exp.mpr (by linarith [(abs_le.mp h7).2])) (exp_pos _).le (by positivity)
    set x := D.g₁ i k v θ u - D.g₁ i k v θ₀ u
    set y := D.g₁ i k v θ₀ u - n
    have h9 : D.g₁ i k v θ u = x + y + n := by simp only [x, y]; ring
    have h10 : (x + y) ^ 2 ≤ (1 + κ) * y ^ 2 + (1 + 1 / κ) * x ^ 2 := by
      have h11 : (1 + κ) * y ^ 2 + (1 + 1 / κ) * x ^ 2 - (x + y) ^ 2 = (κ * y - x) ^ 2 / κ := by field_simp; ring
      have : 0 ≤ (κ * y - x) ^ 2 / κ := by positivity
      linarith
    have h12 : (1 + 1 / κ) * x ^ 2 ≤ (1 + 1 / κ) * e u ^ 2 := mul_le_mul_of_nonneg_left h8 (by positivity)
    rw [h9]; nlinarith [sq_nonneg (x + y - n)]
  have i2 : IntegrableOn (fun u => D.g₂ h₂ i k v θ u * exp (D.g i k θ u)) U :=
    (i3.sub i11).congr (ae_of_all _ fun u => by simp only [Pi.sub_apply]; ring)
  have ineq := near_fit_inequality (μ := volume.restrict U) (by rw [Ne, Measure.restrict_eq_zero]; exact hU.ne') hκ
    (G := D.g i k θ) (D₁ := D.g₁ i k v θ) (D₂ := D.g₂ h₂ i k v θ) (G₀ := D.g i k θ₀) (D₀ := D.g₁ i k v θ₀) (M := M) (c := c) (e := e) (m := n)
    (by filter_upwards [mem] with u hu using hM θ hθ u hu) (by filter_upwards [mem] with u hu using hc θ hθ u hu)
    (by filter_upwards [mem] with u hu using he θ hθ u hu) iG i1 i11 i2 iu il ic iv
  have first : Bends (fun θ => log (∫ u in U, exp (D.g i k θ u))) θ v
      (nearBound (volume.restrict U) (D.g i k θ₀) (D.g₁ i k v θ₀) M c e κ n) := by
    refine ⟨T, _, ?_, h2, ?_⟩
    · simp only [eg]; exact h1
    · rw [← eg0, ← eg1, ← eg2]; exact ineq
  refine ⟨first, ?_⟩
  have hb := hS k
  have hslope : ∀ᶠ t in 𝓝 (0 : ℝ), θ + t • v ∈ D.Slopes := by
    have : ∀ j, ∀ᶠ t in 𝓝 (0 : ℝ), 0 < D.b j (θ + t • v) := fun j => by
      simp only [affine_line]
      have h3 : Tendsto (fun t : ℝ => D.b j θ + t * (D.b j).linear v) (𝓝 0) (𝓝 (D.b j θ + 0 * (D.b j).linear v)) := (tendsto_id.mul_const _).const_add _
      rw [zero_mul, add_zero] at h3
      exact h3.eventually (lt_mem_nhds (hS j))
    exact eventually_all.mpr this
  have two := (log_bends (D.b k) hb v).add first
  refine two.congr ?_
  filter_upwards [hslope] with t ht
  have hI : 0 < ∫ u in U, exp (D.g i k (θ + t • v) u) := by
    have h3 : 0 < chance (D.laws i (θ + t • v)) (.within l r k) := by
      have h := laws_life D ht i
      exact (mul_pos (sub_pos.mpr ((h k).surv_lt hlr hs)) (others_pos h k hr)).trans_le (within_ge h k hlr.le)
    rw [chance_g D ht] at h3
    exact (mul_pos_iff_of_pos_left (ht k)).mp h3
  rw [chance_g D ht, log_mul (ht k).ne' hI.ne']

end Surpyval.MultistateRatio

#print axioms Surpyval.MultistateRatio.near_fit_window
