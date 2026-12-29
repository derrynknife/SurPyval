import SurpyvalProofs.TruncatedBox
import SurpyvalProofs.TruncatedTiltMembers

/-!
# Beyond the triangles: the Gamma, the Beta and the InverseGaussian

For **Theorem 18** of `docs/proofs/truncated.rst`. `ψ = u A - v C + w`; `mass S ψ` is the integral of `exp ψ` over `S`, so a range adds `log (mass (stretch p q)) - log (mass (stretch l r))` times its weight (`TruncatedTilt.lean`).

* `later_range`, `later_known`: of two laws the one whose density over the other's rises gives a later range the larger share. `tilt_corner_range`, `tilt_corner_known`: so for `v ≥ V`, `u ≤ U` a row is bounded by its value at `(U, V)`; `tilt_mode_range`, `tilt_mode_known`:
  and for `u ≥ U` with the mode at or before `m₂` by its share of the stretch from `c ≥ m₂` on, at `U` and the mode `m₂`;
* `tilt_half_way_range`, `tilt_half_way_known`: at most `log (J / k) - u Δ`;
* `tilt_mode_inside`: a failure that the mode may be at; `tilt_at_the_end`: one at the end of its window.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedTiltCeilings

open TruncatedDefinitions TruncatedTilt TruncatedTiltMembers TruncatedBox

variable {ψ Ψ : ℝ → ℝ} {c p q l r : EReal}

/-- Finite, and above 0. -/
def Fine (S : Set ℝ) (ψ : ℝ → ℝ) : Prop := IntegrableOn (fun y => exp (ψ y)) S

lemma fine_pos {p q : EReal} (h : p < q) (hi : Fine (stretch p q) ψ) : 0 < mass (stretch p q) ψ := by
  have := (isOpen_stretch p q).measure_pos volume (stretch_nonempty h)
  refine (setIntegral_pos_iff_support_of_nonneg_ae (.of_forall fun y => (exp_pos _).le) hi).mpr ?_
  have e : Function.support (fun y => exp (ψ y)) = univ := eq_univ_of_forall fun y => (exp_pos _).ne'
  rwa [e, univ_inter]

lemma fine_mono (h : Fine (stretch l r) ψ) (h1 : l ≤ p) (h2 : q ≤ r) : Fine (stretch p q) ψ := IntegrableOn.mono_set h fun _ hy => ⟨h1.trans_lt hy.1, hy.2.trans_le h2⟩

lemma mass_mono (h : Fine (stretch l r) ψ) (h1 : l ≤ p) (h2 : q ≤ r) : mass (stretch p q) ψ ≤ mass (stretch l r) ψ :=
  setIntegral_mono_set h (.of_forall fun y => (exp_pos _).le) (.of_forall fun y (hy : y ∈ stretch p q) => show y ∈ stretch l r from ⟨h1.trans_lt hy.1, hy.2.trans_le h2⟩)

/-- A bound of the exponent on a stretch is one of the integral. -/
lemma mass_beside {S : Set ℝ} (hS : MeasurableSet S) (h1 : Fine S ψ) (h2 : Fine S Ψ) {K : ℝ} (h : ∀ y ∈ S, ψ y ≤ Ψ y + K) : mass S ψ ≤ exp K * mass S Ψ := by
  unfold mass; rw [← integral_const_mul]
  exact setIntegral_mono_on h1 (h2.const_mul _) hS fun y hy => by rw [← exp_add]; exact exp_le_exp.mpr (by linarith [h y hy])

/-- `Ψ` is the later law from `c` on: its density over the other's rises. -/
def Later (ψ Ψ : ℝ → ℝ) (c q : EReal) : Prop := ∀ x y : ℝ, c < x → x ≤ y → (y : EReal) < q → Ψ x - ψ x ≤ Ψ y - ψ y

/-- **An exact failure** at `p`: at most its density over the chance of the stretch from `c` up to it, under the later law. -/
theorem later_known {p : ℝ} (hc : c < p) (hl : l ≤ c) (hr : (p : EReal) ≤ r) (h1 : Fine (stretch l r) ψ) (h2 : Fine (stretch c p) Ψ) (h : ∀ x : ℝ, c < x → x ≤ p → Ψ x - ψ x ≤ Ψ p - ψ p) :
    rowKnown p (stretch l r) ψ ≤ rowKnown p (stretch c p) Ψ := by
  have f := fine_mono h1 hl hr
  have k := mass_beside (isOpen_stretch _ _).measurableSet h2 f (K := Ψ p - ψ p) fun y hy => by have := h y hy.1 (EReal.coe_lt_coe_iff.mp hy.2).le; linarith
  have P := fine_pos hc h2
  have Q := fine_pos hc f
  have a := log_le_log P k
  rw [log_mul (exp_pos _).ne' Q.ne', log_exp] at a
  have b := log_le_log Q (mass_mono h1 hl hr)
  unfold rowKnown; linarith

/-- **A range** from `p` to `q`: at most its share of the stretch from `c` to `q`, under the later law. -/
theorem later_range {p : ℝ} (hc : c < p) (hpq : (p : EReal) < q) (hl : l ≤ c) (hr : q ≤ r) (h1 : Fine (stretch l r) ψ) (h2 : Fine (stretch c q) Ψ) (h : Later ψ Ψ c q) :
    rowRange (stretch p q) (stretch l r) ψ ≤ rowRange (stretch p q) (stretch c q) Ψ := by
  have hcq := hc.trans hpq
  have f := fine_mono h1 hl hr
  set K := Ψ p - ψ p with hK
  have mS := fun a b => (isOpen_stretch a b).measurableSet
  have fa := fine_mono f hc.le le_rfl
  have ga := fine_mono h2 hc.le le_rfl
  have fb := fine_mono (p := c) (q := p) f le_rfl hpq.le
  have gb := fine_mono (p := c) (q := p) h2 le_rfl hpq.le
  have k1 := mass_beside (mS p q) fa ga (K := -K) fun y hy => by have := h p y hc (EReal.coe_lt_coe_iff.mp hy.1).le hy.2; linarith
  have k2 := mass_beside (mS c p) gb fb (K := K) fun y hy => by have := h y p hy.1 (EReal.coe_lt_coe_iff.mp hy.2).le hpq; linarith
  have split : ∀ {φ : ℝ → ℝ}, Fine (stretch c q) φ → mass (stretch c q) φ = mass (stretch c p) φ + mass (stretch p q) φ := fun {φ} g => by
    have e : (stretch c q : Set ℝ) =ᵐ[volume] (stretch c p ∪ stretch p q : Set ℝ) := but_one p fun y hy => by
      constructor
      · intro k; rcases lt_or_gt_of_ne hy with h' | h'
        · exact .inl ⟨k.1, EReal.coe_lt_coe_iff.mpr h'⟩
        · exact .inr ⟨EReal.coe_lt_coe_iff.mpr h', k.2⟩
      · rintro (k | k)
        · exact ⟨k.1, k.2.trans hpq⟩
        · exact ⟨hc.trans k.1, k.2⟩
    unfold mass
    have dj : Disjoint (stretch c p) (stretch p q) := disjoint_left.mpr fun y (a : y ∈ stretch c p) (b : y ∈ stretch p q) => absurd (a.2.trans b.1) (lt_irrefl _)
    rw [setIntegral_congr_set e, setIntegral_union dj (mS _ _) (fine_mono g le_rfl hpq.le) (fine_mono g hc.le le_rfl)]
  have Pa := fine_pos hpq fa; have Qa := fine_pos hpq ga
  have Pb := fine_pos hc fb; have Qb := fine_pos hc gb
  have big := mass_mono h1 hl hr
  have key : mass (stretch p q) ψ / mass (stretch l r) ψ ≤ mass (stretch p q) Ψ / mass (stretch c q) Ψ := by
    refine (div_le_div_of_nonneg_left Pa.le (fine_pos hcq f) big).trans ?_
    rw [split f, split h2, div_le_div_iff₀ (by linarith) (by linarith)]
    have e : exp (-K) * exp K = 1 := by rw [← exp_add]; simp
    have m := mul_le_mul k1 k2 Qb.le (by positivity)
    have : exp (-K) * mass (stretch p q) Ψ * (exp K * mass (stretch c p) ψ) = mass (stretch p q) Ψ * mass (stretch c p) ψ := by linear_combination (mass (stretch p q) Ψ * mass (stretch c p) ψ) * e
    rw [this] at m; linarith
  have R := fine_pos (hl.trans_lt (hcq.trans_le hr)) h1
  have := log_le_log (div_pos Pa R) key
  rwa [log_div Pa.ne' R.ne', log_div Qa.ne' (fine_pos hcq h2).ne'] at this

/-! ## In `u` and `v` -/

variable {T : Tilt} {θ Θ : ℝ × ℝ}

/-- With a larger `u` and a smaller `v` the law is later. -/
lemma later_corner (h : Slopes T) (hu : θ.1 ≤ Θ.1) (hv : Θ.2 ≤ θ.2) (c q : EReal) : Later (T.psi θ) (T.psi Θ) c q := fun x y _ hxy _ => by
  have a := (strictMono_of_deriv_pos fun y => by rw [(h.derivA y).deriv]; exact h.posA y).monotone hxy
  have b := (strictMono_of_deriv_pos fun y => by rw [(h.derivC y).deriv]; exact h.posC y).monotone hxy
  simp only [Tilt.psi]
  nlinarith [mul_nonneg (sub_nonneg.mpr hu) (sub_nonneg.mpr a), mul_nonneg (sub_nonneg.mpr hv) (sub_nonneg.mpr b)]

/-- **`v ≥ V`, `u ≤ U`, a range that starts inside its window**: at most the chance after `p` in its window, at `(U, V)`. -/
theorem tilt_corner_range (h : Slopes T) (hu : θ.1 ≤ Θ.1) (hv : Θ.2 ≤ θ.2) {p : ℝ} (hl : l < p) (hpq : (p : EReal) < q) (hr : q ≤ r) (h1 : Fine (stretch l r) (T.psi θ)) (h2 : Fine (stretch l r) (T.psi Θ)) :
    rowRange (stretch p q) (stretch l r) (T.psi θ) ≤ rowRange (stretch p r) (stretch l r) (T.psi Θ) := by
  refine le_trans ?_ (later_range hl (hpq.trans_le hr) le_rfl le_rfl h1 h2 (later_corner h hu hv l r))
  exact sub_le_sub_right (log_le_log (fine_pos hpq (fine_mono h1 hl.le hr)) (mass_mono (fine_mono h1 hl.le le_rfl) le_rfl hr)) _

/-- **An exact failure there**: at most its density over the chance of the window up to it, at `(U, V)`. -/
theorem tilt_corner_known (h : Slopes T) (hu : θ.1 ≤ Θ.1) (hv : Θ.2 ≤ θ.2) {p : ℝ} (hl : l < p) (hr : (p : EReal) ≤ r) (h1 : Fine (stretch l r) (T.psi θ)) (h2 : Fine (stretch l p) (T.psi Θ)) :
    rowKnown p (stretch l r) (T.psi θ) ≤ rowKnown p (stretch l p) (T.psi Θ) := by
  refine later_known hl le_rfl hr h1 h2 fun x hx hxp => ?_
  exact later_corner h hu hv l ⊤ x p hx hxp (EReal.coe_lt_top p)

/-- **`u ≥ U`**, the mode of `u A - v C` at or before `m₂`, that of `U A - V C`: from `m₂` on the law of `(U, V)` is the later one. -/
lemma later_mode (h : Slopes T) (hU : 0 < Θ.1) (hV : 0 ≤ Θ.2) (hu : Θ.1 ≤ θ.1) (hm : Θ.2 * θ.1 ≤ θ.2 * Θ.1) {m₂ : ℝ} (h0 : Θ.1 * h.A' m₂ ≤ Θ.2 * h.C' m₂) {c : EReal} (hc : m₂ ≤ c) (q : EReal) : Later (T.psi θ) (T.psi Θ) c q := fun x y hx hxy _ => by
  have hx : m₂ ≤ x := (EReal.coe_lt_coe_iff.mp (hc.trans_lt hx)).le
  have d : ∀ y, HasDerivAt (fun y => T.psi Θ y - T.psi θ y) ((Θ.1 - θ.1) * h.A' y + (θ.2 - Θ.2) * h.C' y) y := fun y => by
    have e : (fun y => T.psi Θ y - T.psi θ y) = fun y => (Θ.1 - θ.1) * T.A y + (θ.2 - Θ.2) * T.C y := by funext y; simp only [Tilt.psi]; ring
    rw [e]; exact ((h.derivA y).const_mul _).add ((h.derivC y).const_mul _)
  have m : MonotoneOn (fun y => T.psi Θ y - T.psi θ y) (Ici m₂) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici m₂) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt) fun y hy => ?_
    have hy : m₂ ≤ y := interior_subset hy
    rw [(d y).deriv]
    -- after the mode `U A' ≤ V C'`
    have a1 := h.fallsA hy; have a2 := h.risesC hy
    have k : Θ.1 * h.A' y ≤ Θ.2 * h.C' y := by nlinarith [mul_le_mul_of_nonneg_left a1 hU.le, mul_le_mul_of_nonneg_left a2 hV]
    have e : Θ.1 * ((Θ.1 - θ.1) * h.A' y + (θ.2 - Θ.2) * h.C' y) = (θ.1 - Θ.1) * (Θ.2 * h.C' y - Θ.1 * h.A' y) + (θ.2 * Θ.1 - Θ.2 * θ.1) * h.C' y := by ring
    have : 0 ≤ Θ.1 * ((Θ.1 - θ.1) * h.A' y + (θ.2 - Θ.2) * h.C' y) := by
      rw [e]; exact add_nonneg (mul_nonneg (sub_nonneg.mpr hu) (sub_nonneg.mpr k)) (mul_nonneg (sub_nonneg.mpr hm) (h.posC y).le)
    exact nonneg_of_mul_nonneg_right this hU
  exact m (mem_Ici.mpr hx) (mem_Ici.mpr (hx.trans hxy)) hxy

theorem tilt_mode_range (h : Slopes T) (hU : 0 < Θ.1) (hV : 0 ≤ Θ.2) (hu : Θ.1 ≤ θ.1) (hm : Θ.2 * θ.1 ≤ θ.2 * Θ.1) {m₂ : ℝ} (h0 : Θ.1 * h.A' m₂ ≤ Θ.2 * h.C' m₂) (hc : m₂ ≤ c) {p : ℝ} (hcp : c < p) (hpq : (p : EReal) < q) (hl : l ≤ c) (hr : q ≤ r)
    (h1 : Fine (stretch l r) (T.psi θ)) (h2 : Fine (stretch c q) (T.psi Θ)) : rowRange (stretch p q) (stretch l r) (T.psi θ) ≤ rowRange (stretch p q) (stretch c q) (T.psi Θ) :=
  later_range hcp hpq hl hr h1 h2 (later_mode h hU hV hu hm h0 hc q)

theorem tilt_mode_known (h : Slopes T) (hU : 0 < Θ.1) (hV : 0 ≤ Θ.2) (hu : Θ.1 ≤ θ.1) (hm : Θ.2 * θ.1 ≤ θ.2 * Θ.1) {m₂ : ℝ} (h0 : Θ.1 * h.A' m₂ ≤ Θ.2 * h.C' m₂) (hc : m₂ ≤ c) {p : ℝ} (hcp : c < p) (hl : l ≤ c) (hr : (p : EReal) ≤ r)
    (h1 : Fine (stretch l r) (T.psi θ)) (h2 : Fine (stretch c p) (T.psi Θ)) : rowKnown p (stretch l r) (T.psi θ) ≤ rowKnown p (stretch c p) (T.psi Θ) :=
  later_known hcp hl hr h1 h2 fun x hx hxp => later_mode h hU hV hu hm h0 hc ⊤ x p hx hxp (EReal.coe_lt_top p)

/-! ## `ψ = u ω + w`, for `u ≥ U` -/

variable {ω w : ℝ → ℝ} {u U : ℝ}

/-- What the window has before half-way, `h`. -/
lemma first_half {h p : ℝ} (hc : c < h) (hl : l ≤ c) (hr : (h : EReal) ≤ r) (hu : 0 ≤ u) (h1 : Fine (stretch l r) fun y => u * ω y + w y) (h2 : Fine (stretch c h) fun y => w y - w p) (hω : ∀ y : ℝ, c < y → y < h → ω h ≤ ω y) :
    u * (ω h - ω p) + log (mass (stretch c h) fun y => w y - w p) + (u * ω p + w p) ≤ log (mass (stretch l r) fun y => u * ω y + w y) := by
  have f := fine_mono (p := c) (q := h) h1 hl hr
  have k := mass_beside (isOpen_stretch _ _).measurableSet h2 f (K := -(u * (ω h - ω p) + (u * ω p + w p))) fun y hy => by
    have := mul_le_mul_of_nonneg_left (hω y hy.1 (EReal.coe_lt_coe_iff.mp hy.2)) hu; linarith
  have P := fine_pos hc h2; have Q := fine_pos hc f
  have a := log_le_log P k
  rw [log_mul (exp_pos _).ne' Q.ne', log_exp] at a
  linarith [log_le_log Q (mass_mono h1 hl hr)]

/-- **An exact failure after `h`**, `h` half-way: at most `log (1 / k) - u Δ`, `Δ = ω h - ω p` and `k` the integral of `exp (w - w p)` over the first half. -/
theorem tilt_half_way_known {h p : ℝ} (hc : c < h) (hl : l ≤ c) (hr : (h : EReal) ≤ r) (hu : 0 ≤ u) (h1 : Fine (stretch l r) fun y => u * ω y + w y) (h2 : Fine (stretch c h) fun y => w y - w p) (hω : ∀ y : ℝ, c < y → y < h → ω h ≤ ω y) :
    rowKnown p (stretch l r) (fun y => u * ω y + w y) ≤ log (1 / mass (stretch c h) fun y => w y - w p) - u * (ω h - ω p) := by
  have := first_half (p := p) hc hl hr hu h1 h2 hω
  rw [one_div, log_inv]; unfold rowKnown; linarith

/-- **A range from `p` on**: at most `log (J / k) - u Δ`, `J` the integral of `exp (ψ - ψ p)` over the range at `U`. -/
theorem tilt_half_way_range {h p : ℝ} (hc : c < h) (hl : l ≤ c) (hr : q ≤ r) (hpq : (p : EReal) < q) (hhp : h ≤ p) (hU : 0 ≤ U) (hu : U ≤ u) (h1 : Fine (stretch l r) fun y => u * ω y + w y) (h2 : Fine (stretch c h) fun y => w y - w p) (hω : ∀ y : ℝ, c < y → y < h → ω h ≤ ω y)
    (h3 : Fine (stretch p q) fun y => U * (ω y - ω p) + (w y - w p)) (hω' : ∀ y : ℝ, p < y → (y : EReal) < q → ω y ≤ ω p) :
    rowRange (stretch p q) (stretch l r) (fun y => u * ω y + w y) ≤ log ((mass (stretch p q) fun y => U * (ω y - ω p) + (w y - w p)) / mass (stretch c h) fun y => w y - w p) - u * (ω h - ω p) := by
  have hhr : (h : EReal) ≤ r := (EReal.coe_le_coe_iff.mpr hhp).trans (hpq.le.trans hr)
  have a := first_half (p := p) hc hl hhr (hU.trans hu) h1 h2 hω
  have lp : l ≤ p := hl.trans (hc.le.trans (EReal.coe_le_coe_iff.mpr hhp))
  have f := fine_mono (p := (p : EReal)) (q := q) h1 lp hr
  have k := mass_beside (isOpen_stretch _ _).measurableSet f h3 (K := u * ω p + w p) fun y hy => by
    have := mul_le_mul_of_nonneg_right hu (sub_nonneg.mpr (hω' y (EReal.coe_lt_coe_iff.mp hy.1) hy.2)); linarith
  have b := log_le_log (fine_pos hpq f) k
  have P3 := fine_pos hpq h3
  rw [log_mul (exp_pos _).ne' P3.ne', log_exp] at b
  rw [log_div P3.ne' (fine_pos hc h2).ne']; unfold rowRange; linarith

/-! ## Failures that the mode may be at, or at the end of the window -/

/-- Lemma 2: where the exponent is at least that at `p` less `K` on a stretch of the length `δ` of the window. -/
lemma beside {p x δ K : ℝ} (hδ : 0 < δ) (hl : l ≤ x) (hr : ((x + δ : ℝ) : EReal) ≤ r) (h1 : Fine (stretch l r) ψ) (h : ∀ y ∈ Ioo x (x + δ), ψ p - K ≤ ψ y) : rowKnown p (stretch l r) ψ ≤ log (1 / δ) + K := by
  have hx : (x : EReal) < ((x + δ : ℝ) : EReal) := EReal.coe_lt_coe_iff.mpr (by linarith)
  have f := fine_mono (p := (x : EReal)) (q := ((x + δ : ℝ) : EReal)) h1 hl hr
  have e : stretch (x : EReal) ((x + δ : ℝ) : EReal) = Ioo x (x + δ) := by ext y; simp only [stretch, mem_ofPred_eq, EReal.coe_lt_coe_iff, mem_Ioo]
  have c : δ * exp (ψ p - K) ≤ mass (stretch (x : EReal) ((x + δ : ℝ) : EReal)) ψ := by
    have : ∫ _ in Ioo x (x + δ), exp (ψ p - K) = δ * exp (ψ p - K) := by
      rw [setIntegral_const, smul_eq_mul, Measure.real, Real.volume_Ioo, ENNReal.toReal_ofReal (by linarith)]; ring
    rw [← this]; unfold mass; rw [e]
    unfold Fine at f; rw [e] at f
    exact setIntegral_mono_on (integrableOn_const (by simp)) f measurableSet_Ioo fun y hy => exp_le_exp.mpr (h y hy)
  have a := log_le_log (by positivity) (c.trans (mass_mono h1 hl hr))
  rw [log_mul hδ.ne' (exp_pos _).ne', log_exp] at a
  rw [one_div, log_inv]; unfold rowKnown; linarith

/-- **An exact failure that the mode may be at**, here with the mode `m` at or after it (else the mirror image): with `room` in the window on that side, `C` a bound of `|ω''|` there and `W` of what `w` falls by, at most
`log max (1 / room, √(u C)) + 1 / 2 + W`. (The page has 3/4 in the place of 1/2.) -/
theorem tilt_mode_inside {p m room C W : ℝ} {ω' : ℝ → ℝ} (hu : 0 < u) (hC : 0 < C) (hroom : 0 < room) (hl : l ≤ p) (hr : ((p + room : ℝ) : EReal) ≤ r) (h1 : Fine (stretch l r) fun y => u * ω y + w y) (hd : ∀ y ∈ Icc p (p + room), HasDerivAt ω (ω' y) y) (hm : p ≤ m)
    (hup : ∀ y ∈ Icc p (p + room), y ≤ m → 0 ≤ ω' y) (hdown : ∀ y ∈ Icc p (p + room), m ≤ y → -(C * (y - m)) ≤ ω' y) (hw : ∀ y ∈ Icc p (p + room), w p - W ≤ w y) :
    rowKnown p (stretch l r) (fun y => u * ω y + w y) ≤ log (max (1 / room) √(u * C)) + 1 / 2 + W := by
  have uC : 0 < u * C := by positivity
  set B := max (1 / room) √(u * C) with hB
  have B0 : 0 < B := lt_max_of_lt_right (sqrt_pos.mpr uC)
  set δ := 1 / B with hδ
  have δ0 : 0 < δ := by positivity
  have δr : δ ≤ room := by rw [hδ, div_le_iff₀ B0]; have := le_max_left (1 / room) √(u * C); rw [div_le_iff₀ hroom] at this; linarith
  have δC : u * C * δ ^ 2 ≤ 1 := by
    have : √(u * C) ≤ B := le_max_right _ _
    have k : u * C ≤ B ^ 2 := by rw [← sq_sqrt uC.le]; gcongr
    rw [hδ, div_pow, one_pow, mul_one_div, div_le_one (by positivity)]; exact k
  have key : ∀ y ∈ Icc p (p + δ), ω p - C * (y - p) ^ 2 / 2 ≤ ω y := by
    -- `ω + C (y - p)² / 2` rises
    have d : ∀ y ∈ Icc p (p + δ), HasDerivAt (fun y => ω y + C * (y - p) ^ 2 / 2) (ω' y + C * (y - p)) y := fun y hy =>
      ((hd y ⟨hy.1, by linarith [hy.2]⟩).fun_add ((((((hasDerivAt_id y).sub_const p).pow 2).const_mul C).div_const 2))).congr_deriv (by simp; ring)
    have mono : MonotoneOn (fun y => ω y + C * (y - p) ^ 2 / 2) (Icc p (p + δ)) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun x hx => (d x hx).continuousAt.continuousWithinAt) (fun x hx => (d x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun y hy => ?_
      have hy := interior_subset hy
      have hy' : y ∈ Icc p (p + room) := ⟨hy.1, by linarith [hy.2]⟩
      rw [(d y hy).deriv]
      rcases le_total y m with h | h
      · have := hup y hy' h; have := mul_nonneg hC.le (sub_nonneg.mpr hy.1); linarith
      · have := hdown y hy' h; nlinarith
    intro y hy
    have := mono (left_mem_Icc.mpr (by linarith)) hy hy.1
    simp only [sub_self] at this; linarith
  have := beside (ψ := fun y => u * ω y + w y) (p := p) (K := 1 / 2 + W) δ0 hl ((EReal.coe_le_coe_iff.mpr (by linarith)).trans hr) h1 fun y hy => by
    have hy : y ∈ Icc p (p + δ) := ⟨hy.1.le, hy.2.le⟩
    have a := mul_le_mul_of_nonneg_left (key y hy) hu.le
    have b := hw y ⟨hy.1, by linarith [hy.2]⟩
    have c : (y - p) ^ 2 ≤ δ ^ 2 := by have := hy.1; have := hy.2; gcongr <;> linarith
    have c' := mul_le_mul_of_nonneg_left c uC.le
    nlinarith
  rw [hδ, one_div_one_div] at this
  linarith

/-- **An exact failure at the end of its window**: the exponent rises by at most `R` a unit up to it, so it has at most `log R - log (1 - exp (-R (p - l)))`. -/
theorem tilt_at_the_end {l p R : ℝ} {ψ' : ℝ → ℝ} (hlp : l < p) (hR : 0 < R) (hr : (p : EReal) ≤ r) (h1 : Fine (stretch l r) ψ) (hd : ∀ y ∈ Icc l p, HasDerivAt ψ (ψ' y) y) (hs : ∀ y ∈ Icc l p, ψ' y ≤ R) :
    rowKnown p (stretch l r) ψ ≤ log R - log (1 - exp (-(R * (p - l)))) := by
  have lo : ∀ y ∈ Icc l p, ψ p - R * (p - y) ≤ ψ y := by
    have d : ∀ y ∈ Icc l p, HasDerivAt (fun y => R * y - ψ y) (R - ψ' y) y := fun y hy => (((hasDerivAt_id y).const_mul R).sub (hd y hy)).congr_deriv (by ring)
    have mono : MonotoneOn (fun y => R * y - ψ y) (Icc l p) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun x hx => (d x hx).continuousAt.continuousWithinAt) (fun x hx => (d x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun y hy => ?_
      rw [(d y (interior_subset hy)).deriv]; linarith [hs y (interior_subset hy)]
    intro y hy
    have := mono hy (right_mem_Icc.mpr hlp.le) hy.2
    simp only at this; linarith
  have f := fine_mono (p := (l : EReal)) (q := (p : EReal)) h1 le_rfl hr
  have e : stretch (l : EReal) (p : EReal) = Ioo l p := by ext y; simp only [stretch, mem_ofPred_eq, EReal.coe_lt_coe_iff, mem_Ioo]
  have int : ∫ y in Ioo l p, exp (ψ p - R * (p - y)) = exp (ψ p) * ((1 - exp (-(R * (p - l)))) / R) := by
    have d : ∀ y, HasDerivAt (fun y => exp (ψ p - R * (p - y)) / R) (exp (ψ p - R * (p - y))) y := fun y => by
      have k : HasDerivAt (fun y => ψ p - R * (p - y)) R y := ((((hasDerivAt_id y).const_sub p).const_mul R).const_sub (ψ p)).congr_deriv (by ring)
      exact (k.exp.div_const R).congr_deriv (by field_simp)
    rw [← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le hlp.le, intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => d y) (Continuous.intervalIntegrable (by fun_prop) _ _), sub_self, mul_zero, sub_zero, sub_eq_add_neg (ψ p), exp_add]
    ring
  have q : 0 < 1 - exp (-(R * (p - l))) := sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos (mul_pos hR (sub_pos.mpr hlp))))
  have c : exp (ψ p) * ((1 - exp (-(R * (p - l)))) / R) ≤ mass (stretch (l : EReal) (p : EReal)) ψ := by
    rw [← int]; unfold mass; rw [e]
    unfold Fine at f; rw [e] at f
    exact setIntegral_mono_on (((by fun_prop : Continuous fun y => exp (ψ p - R * (p - y))).continuousOn.integrableOn_compact isCompact_Icc).mono_set Ioo_subset_Icc_self) f measurableSet_Ioo fun y hy => exp_le_exp.mpr (lo y ⟨hy.1.le, hy.2.le⟩)
  have a := log_le_log (by positivity) (c.trans (mass_mono h1 le_rfl hr))
  rw [log_mul (exp_pos _).ne' (by positivity), log_exp, log_div q.ne' hR.ne'] at a
  unfold rowKnown; linarith

end Surpyval.TruncatedTiltCeilings

#print axioms Surpyval.TruncatedTiltCeilings.tilt_corner_range
#print axioms Surpyval.TruncatedTiltCeilings.tilt_corner_known
#print axioms Surpyval.TruncatedTiltCeilings.tilt_mode_range
#print axioms Surpyval.TruncatedTiltCeilings.tilt_mode_known
#print axioms Surpyval.TruncatedTiltCeilings.tilt_half_way_range
#print axioms Surpyval.TruncatedTiltCeilings.tilt_half_way_known
#print axioms Surpyval.TruncatedTiltCeilings.tilt_mode_inside
#print axioms Surpyval.TruncatedTiltCeilings.tilt_at_the_end
