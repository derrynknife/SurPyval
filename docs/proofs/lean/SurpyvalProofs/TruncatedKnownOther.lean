import SurpyvalProofs.TruncatedTiltKnown

/-!
# Failures at known times only: when there is a highest point

**Theorem 13 (b)** of `docs/proofs/truncated.rst`: `gamma_beta_known_concave`, `gamma_beta_known_best_iff`. **Theorem 14 (c)**: `inverse_known`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedKnownOther

open TruncatedDefinitions TruncatedTilt TruncatedMembers TruncatedTiltMembers TruncatedTiltLaws TruncatedLimits TruncatedLimitsRight TruncatedLimitsCeiling TruncatedTouch TruncatedGoesOut
  TruncatedLimitsWhole TruncatedEnough TruncatedFour TruncatedTiltEdges TruncatedTiltCorner TruncatedTiltLimits TruncatedOther TruncatedTiltKnown

variable {T : TruncatedTilt.Tilt} {ι : Type*} [Fintype ι] {D : ι → LineRow}

omit [Fintype ι] in
lemma known_ends (hk : AllKnown D) (i : ι) : (D i).starts ≠ ⊥ ∧ (D i).stops ≠ ⊤ := by
  obtain ⟨y, e⟩ := hk i
  simp [LineRow.starts, LineRow.stops, e]

omit [Fintype ι] in
lemma fall_known (hk : AllKnown D) : FallAllowed D ↔ ∀ i, (D i).l ≠ ⊥ :=
  ⟨fun h i e => (known_ends hk i).1 (h i e), fun h i e => absurd e (h i)⟩

omit [Fintype ι] in
lemma rise_known (hk : AllKnown D) : RiseAllowed D ↔ ∀ i, (D i).r ≠ ⊤ :=
  ⟨fun h i e => (known_ends hk i).2 (h i e), fun h i e => absurd e (h i)⟩

omit [Fintype ι] in
lemma flat_known (hk : AllKnown D) : FlatAllowed D ↔ (∀ i, (D i).l ≠ ⊥) ∧ ∀ i, (D i).r ≠ ⊤ := by
  refine ⟨fun h => ⟨fun i => ?_, fun i => ?_⟩, fun h i _ _ _ _ => ⟨h.1 i, h.2 i⟩⟩ <;> obtain ⟨y, e⟩ := hk i
  exacts [(h i y y (by simp [LineRow.starts, e]) (by simp [LineRow.stops, e])).1, (h i y y (by simp [LineRow.starts, e]) (by simp [LineRow.stops, e])).2]

lemma fallEdge_known (h : ∀ i, (D i).l ≠ ⊥) (v : ℝ) : fallEdge T D v = T.lik D (0, v) :=
  Finset.sum_congr rfl fun i _ => if_neg (h i)

lemma riseEdge_known (h : ∀ i, (D i).r ≠ ⊤) (u : ℝ) : riseEdge T D u = T.lik D (u, 0) :=
  Finset.sum_congr rfl fun i _ => if_neg (h i)

/-- The flat law is the corner. -/
lemma flat_corner (h : Shape T) (hw : h.w' = 0) (hD : ∀ i, (D i).Legal) (hk : AllKnown D) (hl : ∀ i, (D i).l ≠ ⊥) (hr : ∀ i, (D i).r ≠ ⊤) : flatValue D = T.lik D (0, 0) := by
  classical
  have a : foundWeight D = 0 := Finset.sum_eq_zero fun i _ => if_neg fun c => hl i c.1
  have b : runWeight D = 0 := Finset.sum_eq_zero fun i _ => if_neg fun c => hl i c.1
  have p : ∀ y, T.psi (0, 0) y = 0 := fun y => by have := h.line y; rw [hw] at this; simp only [Tilt.psi]; linarith [this]
  rw [flatValue, a, b]
  have s0 : split 0 0 = 0 := split_zero 0
  rw [s0, add_zero]
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨y, e⟩ := hk i
  have hF := (hD i).fair.window
  have el := EReal.coe_toReal (hF.trans_le le_top).ne (hl i)
  have er := EReal.coe_toReal (hr i) (bot_le.trans_lt hF).ne'
  have lt : (D i).l.toReal < (D i).r.toReal := by rw [← el, ← er] at hF; exact EReal.coe_lt_coe_iff.mp hF
  have m : T.mass (0, 0) (D i).l (D i).r = ((D i).r.toReal - (D i).l.toReal) * exp (0) := by
    rw [← el, ← er]
    have : stretch ((D i).l.toReal : EReal) ((D i).r.toReal : EReal) = Ioo (D i).l.toReal (D i).r.toReal := by
      ext y; exact ⟨fun h => ⟨EReal.coe_lt_coe_iff.mp h.1, EReal.coe_lt_coe_iff.mp h.2⟩, fun h => ⟨EReal.coe_lt_coe_iff.mpr h.1, EReal.coe_lt_coe_iff.mpr h.2⟩⟩
    unfold Tilt.mass; rw [this]; simp only [p, setIntegral_const, smul_eq_mul, EReal.toReal_coe]
    rw [Measure.real, Real.volume_Ioo, ENNReal.toReal_ofReal (by linarith)]
  rw [flatAdd, if_neg (by simp [hl i, hr i]), Tilt.add, e, m]
  simp only [flatLen, Tilt.seen, log_exp, p, log_one]
  rw [log_mul (by linarith) (exp_pos _).ne', log_exp]; ring

/-- The points of the edges that no row rules out. -/
def Open (D : ι → LineRow) (θ : ℝ × ℝ) : Prop := θ ∈ Corner ∧ (0 < θ.1 ∨ ∀ i, (D i).l ≠ ⊥) ∧ (0 < θ.2 ∨ ∀ i, (D i).r ≠ ⊤)

lemma open_where (h : Shape T) (hD : ∀ i, (D i).Legal) {θ : ℝ × ℝ} (hθ : Open D θ) : θ ∈ Where T D := finite_open h hθ.2.1 hθ.2.2 hD

lemma edge_ceiling (h : Shape T) (hw : h.w' = 0) (hD : Data D) (hk : AllKnown D) {α : Type*} {u : Filter α} [u.NeBot] {θ : α → Inside} {θ₀ : ℝ × ℝ} (h0 : θ₀ ∈ Corner) (hn : θ₀ ∉ Inside)
    (hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀)) {M : ℝ} (hM : ∀ᶠ k in u, M ≤ T.lik D (θ k)) : Open D θ₀ ∧ M ≤ T.lik D θ₀ := by
  have hF := fun i => (hD.legal i).fair
  obtain ⟨x, y⟩ := θ₀
  rcases h0.1.eq_or_lt with e1 | e1 <;> rcases h0.2.eq_or_lt with e2 | e2 <;> dsimp only at e1 e2
  · subst e1 e2
    obtain ⟨h1, h2⟩ := corner_ceiling h hw hθ hF hD.speaks hM
    obtain ⟨hl, hr⟩ := (flat_known hk).mp h1
    exact ⟨⟨h0, .inr hl, .inr hr⟩, by rwa [flat_corner h hw hD.legal hk hl hr] at h2⟩
  · subst e1
    obtain ⟨h1, h2⟩ := fall_ceiling h hF h0 rfl (.inl e2) hθ hM
    have hl := (fall_known hk).mp h1
    exact ⟨⟨h0, .inr hl, .inl e2⟩, by rwa [fallEdge_known hl] at h2⟩
  · subst e2
    obtain ⟨h1, h2⟩ := rise_ceiling h hw hF h0 e1 rfl hθ hM
    have hr := (rise_known hk).mp h1
    exact ⟨⟨h0, .inl e1, .inr hr⟩, by rwa [riseEdge_known hr] at h2⟩
  · exact absurd ⟨e1, e2⟩ hn

/-- No point of an edge is above the best limit. -/
lemma edge_le_top (h : Shape T) (hw : h.w' = 0) (hD : ∀ i, (D i).Legal) (hk : AllKnown D) {θ₀ : ℝ × ℝ} (h0 : Open D θ₀) (hn : θ₀ ∉ Inside) : (T.lik D θ₀ : EReal) ≤ levelTop T D := by
  obtain ⟨x, y⟩ := θ₀
  obtain ⟨hc, hl, hr⟩ := h0
  dsimp only at hl hr
  refine le_sSup ?_
  rcases hc.1.eq_or_lt with e1 | e1 <;> rcases hc.2.eq_or_lt with e2 | e2 <;> dsimp only at e1 e2
  · subst e1 e2
    have hl := hl.resolve_left (lt_irrefl _); have hr := hr.resolve_left (lt_irrefl _)
    exact .inl (.inr ⟨(flat_known hk).mpr ⟨hl, hr⟩, by rw [flat_corner h hw hD hk hl hr]⟩)
  · subst e1
    have hl := hl.resolve_left (lt_irrefl _)
    exact .inr (.inl ⟨(fall_known hk).mpr hl, y, e2, by rw [fallEdge_known hl]⟩)
  · subst e2
    have hr := hr.resolve_left (lt_irrefl _)
    exact .inr (.inr ⟨(rise_known hk).mpr hr, x, e1, by rw [riseEdge_known hr]⟩)
  · exact absurd ⟨e1, e2⟩ hn

/-- The best limit is reached at a point of an edge, if it is finite. -/
lemma edge_reached (h : Shape T) (hw : h.w' = 0) (hD : Data D) (hk : AllKnown D) (hN : NoTime D) {B : ℝ} (hB : levelTop T D = B) : ∃ θ₀, Open D θ₀ ∧ θ₀ ∉ Inside ∧ T.lik D θ₀ = B := by
  obtain ⟨-, θ, ho, hl⟩ := ends_sequences (level_ends h hw hD hN)
  rw [hB] at hl
  have hl := EReal.tendsto_coe.mp hl
  let u := Ultrafilter.of (atTop : Filter ℕ)
  have hu : (u : Filter ℕ) ≤ atTop := Ultrafilter.of_le _
  have up : ∀ M < B, ∀ᶠ k in (u : Filter ℕ), M ≤ T.lik D (θ k) := fun M hM => hu ((hl.eventually (lt_mem_nhds hM)).mono fun _ h => h.le)
  rcases ways u θ (ho.mono_left hu) with hW | ⟨θ₀, h0, hn, hθ⟩
  · obtain ⟨c, hc, -⟩ := steep_ceiling h hD hN hW (up (B - 1) (by linarith))
    obtain ⟨i⟩ := hD.nonempty
    exact absurd ⟨i, hk i⟩ hc.2.2
  · have hO := (edge_ceiling h hw hD hk h0 hn hθ (up (B - 1) (by linarith))).1
    refine ⟨θ₀, hO, hn, le_antisymm ?_ (le_of_forall_lt fun M hM => ?_)⟩
    · have := edge_le_top h hw hD.legal hk hO hn; rw [hB] at this; exact EReal.coe_le_coe_iff.mp this
    · obtain ⟨M', h1, h2⟩ := exists_between hM
      exact h1.trans_le (edge_ceiling h hw hD hk h0 hn hθ (up M' h2)).2



/-- With no time that explains every row, the last failure after the start of its window is after the first one before the end of its. -/
lemma known_apart (hD : Data D) (hk : AllKnown D) (h : ¬ ∃ t : ℝ, Explains D t) : firstEnd D < lastStart D := by
  classical
  by_contra hc
  have hc := not_lt.mp hc
  obtain ⟨i⟩ := hD.nonempty
  obtain ⟨y, e⟩ := hk i
  have a : (y : EReal) ≤ lastStart D := by
    have hl : (D i).l < y := by
      have hl := hD.legal i
      revert hl e; generalize D i = row; intro e hl
      obtain ⟨seen, l, r, n⟩ := row
      obtain rfl : seen = .at y := e
      exact hl.2.1
    have : insideStart (D i) = y := by simp [insideStart, LineRow.starts, e, hl]
    rw [← this]; exact le_iSup (fun i => insideStart (D i)) i
  have b : lastStart D ≠ ⊤ := by
    haveI := hD.nonempty
    obtain ⟨j, hj⟩ := exists_eq_ciSup_of_finite (f := fun i => insideStart (D i))
    rw [lastStart, ← hj]
    obtain ⟨z, e'⟩ := hk j
    simp only [insideStart, LineRow.starts, e']; split_ifs <;> simp
  have c := EReal.coe_toReal b ((EReal.bot_lt_coe y).trans_le a).ne'
  exact h ⟨(lastStart D).toReal, c.symm.le, c.le.trans hc⟩

/-- The slope is 0, in `u` and in `v`. -/
def Flat (T : TruncatedTilt.Tilt) (D : ι → LineRow) (θ : ℝ × ℝ) : Prop := HasDerivAt (fun u => T.lik D (u, θ.2)) 0 θ.1 ∧ HasDerivAt (fun v => T.lik D (θ.1, v)) 0 θ.2

lemma inside_open (θ : Inside) : Open D (θ : ℝ × ℝ) := ⟨inner_corner θ.2, .inl θ.2.1, .inl θ.2.2⟩

/-- **The highest members are those with a slope of 0.** -/
lemma flat_iff_best (h : Shape T) (hD : Data D) (hk : AllKnown D) (θ : Inside) : TruncatedOther.IsBest T D θ ↔ Flat T D θ := by
  have hR := room_open h (inside_open (D := D) θ).2.1 (inside_open (D := D) θ).2.2 hD.legal
  have du := slope_u hD.legal hk hR
  have dv := slope_v hD.legal hk hR
  constructor
  · intro hb
    have a := IsLocalMax.hasDerivAt_eq_zero (by
      filter_upwards [lt_mem_nhds θ.2.1] with x hx
      exact hb ⟨(x, (θ : ℝ × ℝ).2), hx, θ.2.2⟩) du
    have b := IsLocalMax.hasDerivAt_eq_zero (by
      filter_upwards [lt_mem_nhds θ.2.2] with x hx
      exact hb ⟨((θ : ℝ × ℝ).1, x), θ.2.1, hx⟩) dv
    rw [a] at du; rw [b] at dv; exact ⟨du, dv⟩
  · rintro ⟨a, b⟩ θ'
    have := hD.nonempty
    have hc := (known_strict h.toSlopes hD.legal hk).concaveOn
    have l := line_slope hD.legal hk hR ((θ' : ℝ × ℝ) - θ)
    rw [du.unique a, dv.unique b, mul_zero, mul_zero, add_zero] at l
    have := GeneralBest.le_tangent hc (open_where h hD.legal (inside_open θ)) (open_where h hD.legal (inside_open θ')) l
    simpa using this

/-- **Strictly concave, with one flat place at most**, which is then the highest. -/
theorem tilt_known_concave (h : Shape T) (hD : Data D) (hk : AllKnown D) :
    StrictConcaveOn ℝ Inside (T.lik D) ∧ ∀ θ θ' : Inside, TruncatedOther.IsBest T D θ → TruncatedOther.IsBest T D θ' → θ = θ' := by
  have := hD.nonempty
  have cv : Convex ℝ Inside := fun x hx y hy s t hs ht hst => by
    simp only [Inside, mem_ofPred_eq, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul] at *
    rcases hs.eq_or_lt with rfl | hs
    · obtain rfl : t = 1 := by linarith
      simpa using hy
    · exact ⟨add_pos_of_pos_of_nonneg (mul_pos hs hx.1) (mul_nonneg ht hy.1.le), add_pos_of_pos_of_nonneg (mul_pos hs hx.2) (mul_nonneg ht hy.2.le)⟩
  have hs := (known_strict h.toSlopes hD.legal hk).subset (show Inside ⊆ Where T D from fun θ hθ => finite_open h (.inl hθ.1) (.inl hθ.2) hD.legal) cv
  refine ⟨hs, fun θ θ' h1 h2 => Subtype.ext ?_⟩
  exact GeneralBest.highest_unique hs (x := (θ : ℝ × ℝ)) ⟨θ.2, fun y hy => h1 ⟨y, hy⟩⟩ ⟨θ'.2, fun y hy => h2 ⟨y, hy⟩⟩

/-- **Theorem 13 (b), the first half**, of truncated.rst, for the Gamma and the Beta: with failures at known times only, in any windows, the log-likelihood is strictly concave; a point is a highest one exactly if the slope is 0
there, in `u` and in `v`, and there is one such point at most. -/
theorem gamma_beta_known_concave (hT : Level T) (hD : Data D) (hk : AllKnown D) :
    StrictConcaveOn ℝ Inside (T.lik D) ∧ (∀ θ : Inside, TruncatedOther.IsBest T D θ ↔ Flat T D θ) ∧ ∀ θ θ' : Inside, Flat T D θ → Flat T D θ' → θ = θ' := by
  obtain ⟨s, -⟩ := hT.shape
  obtain ⟨h1, h2⟩ := tilt_known_concave s hD hk
  exact ⟨h1, flat_iff_best s hD hk, fun θ θ' a b => h2 θ θ' ((flat_iff_best s hD hk θ).mpr a) ((flat_iff_best s hD hk θ').mpr b)⟩

/-- A best member is above every point of the edges, and so the plane through that point rises towards it. -/
lemma rises_to_best (h : Shape T) (hD : Data D) (hk : AllKnown D) {θ : Inside} (hb : TruncatedOther.IsBest T D θ) {θ₀ : ℝ × ℝ} (h0 : Open D θ₀) (hn : θ₀ ∉ Inside) (hle : T.lik D θ₀ ≤ T.lik D θ) :
    0 < ((θ : ℝ × ℝ).1 - θ₀.1) * slopeU T D θ₀ + ((θ : ℝ × ℝ).2 - θ₀.2) * slopeV T D θ₀ := by
  have := hD.nonempty
  have hs := known_strict h.toSlopes hD.legal hk
  have w0 := open_where h hD.legal h0
  have w1 : (θ : ℝ × ℝ) ∈ Where T D := finite_open h (.inl θ.2.1) (.inl θ.2.2) hD.legal
  have ne : θ₀ ≠ θ := fun e => hn (e ▸ θ.2)
  -- the point half way is a member
  have lt : T.lik D θ₀ < T.lik D θ := by
    refine lt_of_le_of_ne hle fun e => ?_
    have := hs.2 w0 w1 ne (show (0 : ℝ) < 1 / 2 by norm_num) (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num)
    have h2 := hb ⟨(1 / 2 : ℝ) • θ₀ + (1 / 2 : ℝ) • (θ : ℝ × ℝ), by
      have := h0.1; have := θ.2
      simp only [Inside, Corner, mem_ofPred_eq, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul] at *
      constructor <;> linarith⟩
    simp only [smul_eq_mul] at this h2
    linarith
  have := GeneralBest.le_tangent hs.concaveOn w0 w1 (line_slope hD.legal hk (room_open h h0.2.1 h0.2.2 hD.legal) ((θ : ℝ × ℝ) - θ₀))
  simp only [Prod.fst_sub, Prod.snd_sub] at this
  linarith

lemma rises_above {f : ℝ → ℝ} {m x : ℝ} (hd : HasDerivAt f m x) (hm : 0 < m) : ∃ y > x, f x < f y := by
  have h := (hasDerivAt_iff_tendsto_slope.mp hd).mono_left (nhdsGT_le_nhdsNE x)
  obtain ⟨y, h1, h2⟩ := ((h.eventually (lt_mem_nhds hm)).and self_mem_nhdsWithin).exists
  refine ⟨y, h2, ?_⟩
  rw [slope_def_field, lt_div_iff₀ (sub_pos.mpr h2)] at h1; linarith

lemma not_rising {f : ℝ → ℝ} {m x : ℝ} (hd : HasDerivAt f m x) (h : ∀ y > x, f y ≤ f x) : m ≤ 0 := by
  by_contra hc
  obtain ⟨y, h1, h2⟩ := rises_above hd (not_le.mp hc)
  exact absurd (h y h1) (not_le.mpr h2)

/-- **The rule**, for any of these families with a level `w`. -/
theorem tilt_known_best_iff (h : Shape T) (hw : h.w' = 0) (hD : Data D) (hk : AllKnown D) (hN : ¬ ∃ t : ℝ, Explains D t) :
    HasBest T D ↔ levelTop T D = ⊥ ∨
      (∃ u : ℝ, 0 < u ∧ RiseAllowed D ∧ levelTop T D = (riseEdge T D u : ℝ) ∧ 0 < deriv (fun v => T.lik D (u, v)) 0) ∨
      ∃ v : ℝ, 0 < v ∧ FallAllowed D ∧ levelTop T D = (fallEdge T D v : ℝ) ∧ 0 < deriv (fun u => T.lik D (u, v)) 0 := by
  have hN : NoTime D := .inl (known_apart hD hk hN)
  have best := ends_best_iff (tilt_lik_cont h hD.legal) (level_ends h hw hD hN)
  have su : ∀ {θ : ℝ × ℝ}, Open D θ → HasDerivAt (fun x => T.lik D (x, θ.2)) (slopeU T D θ) θ.1 := fun h0 => slope_u hD.legal hk (room_open h h0.2.1 h0.2.2 hD.legal)
  have sv : ∀ {θ : ℝ × ℝ}, Open D θ → HasDerivAt (fun x => T.lik D (θ.1, x)) (slopeV T D θ) θ.2 := fun h0 => slope_v hD.legal hk (room_open h h0.2.1 h0.2.2 hD.legal)
  constructor
  · intro hb
    obtain ⟨θ', hge⟩ := best.mp hb
    obtain ⟨θ, hb⟩ := hb
    rcases eq_or_ne (levelTop T D) ⊥ with hB | hB
    · exact .inl hB
    right
    have hB' := EReal.coe_toReal (hge.trans_lt (EReal.coe_lt_top _)).ne hB
    obtain ⟨θ₀, h0, hn, e0⟩ := edge_reached h hw hD hk hN hB'.symm
    have eT : levelTop T D = (T.lik D θ₀ : ℝ) := by rw [e0, hB']
    have le : ∀ θ₁, Open D θ₁ → θ₁ ∉ Inside → T.lik D θ₁ ≤ T.lik D θ₀ := fun θ₁ h1 h2 => by
      have := edge_le_top h hw hD.legal hk h1 h2; rw [eT] at this; exact EReal.coe_le_coe_iff.mp this
    have key := rises_to_best h hD hk hb h0 hn (by rw [eT] at hge; exact (EReal.coe_le_coe_iff.mp hge).trans (hb θ'))
    have du := su h0
    have dv := sv h0
    obtain ⟨x, y⟩ := θ₀
    obtain ⟨hc, hl, hr⟩ := id h0
    have t1 := θ.2.1
    have t2 := θ.2.2
    dsimp only at hl hr du dv key
    rcases hc.1.eq_or_lt with e1 | e1 <;> rcases hc.2.eq_or_lt with e2 | e2 <;> dsimp only at e1 e2
    · subst e1 e2
      have hl := hl.resolve_left (lt_irrefl _); have hr := hr.resolve_left (lt_irrefl _)
      have a := not_rising du fun x hx => le (x, 0) ⟨⟨(show 0 < x from hx).le, le_rfl⟩, .inr hl, .inr hr⟩ fun c => lt_irrefl _ c.2
      have b := not_rising dv fun x hx => le (0, x) ⟨⟨le_rfl, (show 0 < x from hx).le⟩, .inr hl, .inr hr⟩ fun c => lt_irrefl _ c.1
      rw [sub_zero, sub_zero] at key
      nlinarith
    · subst e1
      have hl := hl.resolve_left (lt_irrefl _)
      refine .inr ⟨y, e2, (fall_known hk).mpr hl, by rw [fallEdge_known hl]; exact eT, ?_⟩
      have z : slopeV T D (0, y) = 0 := IsLocalMax.hasDerivAt_eq_zero (by
        filter_upwards [lt_mem_nhds e2] with x hx
        exact le (0, x) ⟨⟨le_rfl, hx.le⟩, .inr hl, .inl hx⟩ fun c => lt_irrefl _ c.1) dv
      rw [z, mul_zero, add_zero, sub_zero] at key
      rw [du.deriv]; exact (mul_pos_iff_of_pos_left t1).mp key
    · subst e2
      have hr := hr.resolve_left (lt_irrefl _)
      refine .inl ⟨x, e1, (rise_known hk).mpr hr, by rw [riseEdge_known hr]; exact eT, ?_⟩
      have z : slopeU T D (x, 0) = 0 := IsLocalMax.hasDerivAt_eq_zero (by
        filter_upwards [lt_mem_nhds e1] with y hy
        exact le (y, 0) ⟨⟨hy.le, le_rfl⟩, .inl hy, .inr hr⟩ fun c => lt_irrefl _ c.2) du
      rw [z, mul_zero, zero_add, sub_zero] at key
      rw [dv.deriv]; exact (mul_pos_iff_of_pos_left t2).mp key
    · exact absurd ⟨e1, e2⟩ hn
  · rintro (hB | ⟨u, hu, hA, hB, hs⟩ | ⟨v, hv, hA, hB, hs⟩)
    · exact best.mpr ⟨⟨(1, 1), one_pos, one_pos⟩, by rw [hB]; exact bot_le⟩
    · have hr := (rise_known hk).mp hA
      obtain ⟨y, h1, h2⟩ := rises_above (differentiableAt_of_deriv_ne_zero hs.ne').hasDerivAt hs
      exact best.mpr ⟨⟨(u, y), hu, h1⟩, by rw [hB, riseEdge_known hr]; exact EReal.coe_le_coe_iff.mpr h2.le⟩
    · have hl := (fall_known hk).mp hA
      obtain ⟨y, h1, h2⟩ := rises_above (differentiableAt_of_deriv_ne_zero hs.ne').hasDerivAt hs
      exact best.mpr ⟨⟨(y, v), h1, hv⟩, by rw [hB, fallEdge_known hl]; exact EReal.coe_le_coe_iff.mpr h2.le⟩

/-- **Theorem 13 (b), the second half**, of truncated.rst, for the Gamma and the Beta: with failures at known times only, and no single time that explains every row, there is a highest point exactly if every limit is ruled out
(`levelTop T D = ⊥`, the page's `B = -∞`), or the best limit is reached at a law with `v = 0 < u` or with `u = 0 < v` and the slope of the log-likelihood there, in the parameter that is 0, is above 0. -/
theorem gamma_beta_known_best_iff (hT : Level T) (hD : Data D) (hk : AllKnown D) (hN : ¬ ∃ t : ℝ, Explains D t) :
    HasBest T D ↔ levelTop T D = ⊥ ∨
      (∃ u : ℝ, 0 < u ∧ RiseAllowed D ∧ levelTop T D = (riseEdge T D u : ℝ) ∧ 0 < deriv (fun v => T.lik D (u, v)) 0) ∨
      ∃ v : ℝ, 0 < v ∧ FallAllowed D ∧ levelTop T D = (fallEdge T D v : ℝ) ∧ 0 < deriv (fun u => T.lik D (u, v)) 0 := by
  obtain ⟨s, hw⟩ := hT.shape
  exact tilt_known_best_iff s hw hD hk hN

/-! ## The InverseGaussian -/

lemma inverse_finite {θ : ℝ × ℝ} (hu : 0 < θ.1) (hv : 0 ≤ θ.2) {l r : EReal} : θ ∈ inverseGaussian.Finite l r :=
  finite_mono (finite_join (q := 0) (inverseShape.finiteL θ hu hv 0) (inverseShape.finiteR' (by norm_num [inverseShape]) θ hu.le hv 0)) bot_le le_top

/-- A little more `v` takes from an integral without an upper end more than any multiple of `v`: the mean age is infinite at `v = 0`. -/
lemma inverse_loses {u : ℝ} (hu : 0 < u) {l : EReal} (hl : l < ⊤) (K : ℝ) : ∃ e, 0 < e ∧ ∀ v, 0 < v → v ≤ e → inverseGaussian.mass (u, v) l ⊤ ≤ inverseGaussian.mass (u, 0) l ⊤ - K * v := by
  obtain ⟨b, hb, -⟩ := EReal.lt_iff_exists_real_btwn.mp hl
  set a := max b 0 with ha
  have a0 : 0 ≤ a := le_max_right _ _
  have la : l < a := hb.trans_le (EReal.coe_le_coe_iff.mpr (le_max_left _ _))
  set c := exp (-u) / 2 with hc
  have c0 : 0 < c := by positivity
  set R := a + |K| / c + 1 with hR
  have aR : a < R := by have : 0 ≤ |K| / c := by positivity
                        linarith
  refine ⟨exp (-R), exp_pos _, fun v hv hvR => ?_⟩
  have i0 : IntegrableOn (fun y => exp (inverseGaussian.psi (u, 0) y)) (stretch l ⊤) := inverse_finite (θ := (u, 0)) hu le_rfl
  have i1 : IntegrableOn (fun y => exp (inverseGaussian.psi (u, v) y)) (stretch l ⊤) := inverse_finite (θ := (u, v)) hu hv.le
  have sub : Ioo a R ⊆ stretch l ⊤ := fun y hy => ⟨la.trans (EReal.coe_lt_coe_iff.mpr hy.1), EReal.coe_lt_top y⟩
  have dn : ∀ y, exp (inverseGaussian.psi (u, v) y) = exp (inverseGaussian.psi (u, 0) y) * exp (-(v * exp y)) := fun y => by
    rw [← exp_add]; congr 1; simp only [Tilt.psi, inverseGaussian]; ring
  have nn : ∀ y, 0 ≤ exp (inverseGaussian.psi (u, 0) y) - exp (inverseGaussian.psi (u, v) y) := fun y => by
    rw [dn]
    have h1 : exp (-(v * exp y)) ≤ 1 := exp_le_one_iff.mpr (by have := mul_pos hv (exp_pos y); linarith)
    have := mul_le_mul_of_nonneg_left h1 (exp_pos (inverseGaussian.psi (u, 0) y)).le
    linarith
  have low : ∀ y ∈ Ioo a R, v * c ≤ exp (inverseGaussian.psi (u, 0) y) - exp (inverseGaussian.psi (u, v) y) := fun y hy => by
    have y0 : 0 ≤ y := a0.trans hy.1.le
    have x0 : 0 < v * exp y := mul_pos hv (exp_pos y)
    have x1 : v * exp y ≤ 1 := by
      calc v * exp y ≤ exp (-R) * exp R := by gcongr; exact hy.2.le
        _ = 1 := by rw [← exp_add]; simp
    -- `1 - exp (-x) ≥ x / 2` up to 1
    have h1 : v * exp y / 2 ≤ 1 - exp (-(v * exp y)) := by
      have := add_one_le_exp (v * exp y)
      have h2 : exp (-(v * exp y)) ≤ 1 / (1 + v * exp y) := by
        rw [exp_neg, ← one_div]; exact one_div_le_one_div_of_le (by linarith) (by linarith)
      have h3 : 1 / (1 + v * exp y) ≤ 1 - v * exp y / 2 := by rw [div_le_iff₀ (by linarith)]; nlinarith
      linarith
    have h4 : exp (-u) ≤ exp y * exp (inverseGaussian.psi (u, 0) y) := by
      rw [← exp_add, exp_le_exp]
      simp only [Tilt.psi, inverseGaussian]
      have : exp (-y) ≤ 1 := exp_le_one_iff.mpr (by linarith)
      nlinarith
    rw [dn]
    have p := exp_pos (inverseGaussian.psi (u, 0) y)
    calc v * c = v / 2 * exp (-u) := by rw [hc]; ring
      _ ≤ v / 2 * (exp y * exp (inverseGaussian.psi (u, 0) y)) := by gcongr
      _ = exp (inverseGaussian.psi (u, 0) y) * (v * exp y / 2) := by ring
      _ ≤ exp (inverseGaussian.psi (u, 0) y) * (1 - exp (-(v * exp y))) := by gcongr
      _ = _ := by ring
  have key : (R - a) * (v * c) ≤ inverseGaussian.mass (u, 0) l ⊤ - inverseGaussian.mass (u, v) l ⊤ := by
    unfold Tilt.mass
    rw [← integral_sub i0 i1]
    calc (R - a) * (v * c) = ∫ _ in Ioo a R, v * c := by
          rw [setIntegral_const, Measure.real, Real.volume_Ioo, ENNReal.toReal_ofReal (by linarith), smul_eq_mul]
      _ ≤ ∫ y in Ioo a R, (exp (inverseGaussian.psi (u, 0) y) - exp (inverseGaussian.psi (u, v) y)) :=
          setIntegral_mono_on (integrableOn_const (by simp)) ((i0.sub i1).mono_set sub) measurableSet_Ioo low
      _ ≤ _ := setIntegral_mono_set (i0.sub i1) (.of_forall nn) (.of_forall sub)
  have : K * v ≤ (R - a) * (v * c) := by
    have h1 : |K| ≤ (R - a) * c := by
      have : (R - a) * c = |K| + c := by rw [hR]; field_simp; ring
      linarith
    calc K * v ≤ |K| * v := by gcongr; exact le_abs_self K
      _ ≤ (R - a) * c * v := by gcongr
      _ = _ := by ring
  linarith

/-- So where some unit had no upper limit the log-likelihood rises from every point with `v = 0`. -/
lemma inverse_rises (hD : ∀ i, (D i).Legal) (hk : AllKnown D) (hr : ∃ i, (D i).r = ⊤) {u : ℝ} (hu : 0 < u) : ∃ v, 0 < v ∧ inverseGaussian.lik D (u, 0) < inverseGaussian.lik D (u, v) := by
  classical
  obtain ⟨y, hy, e⟩ := known_lik (T := inverseGaussian) hk
  obtain ⟨j, hj⟩ := hr
  have hw := fun i => (hD i).fair.window
  have hn := fun i => (hD i).fair.weight
  set m := inverseGaussian.mass (u, 0) (D j).l (D j).r with hm
  have m0 : 0 < m := mass_pos (hw j) (inverse_finite hu le_rfl)
  set S := ∑ i, (D i).n * exp (y i) with hS
  have S0 : 0 ≤ S := Finset.sum_nonneg fun i _ => mul_nonneg (hn i).le (exp_pos _).le
  obtain ⟨v, hv, h⟩ := inverse_loses hu (hj ▸ hw j) (m * (S + 1) / (D j).n)
  have h := h v hv le_rfl
  rw [← hj, ← hm] at h
  refine ⟨v, hv, ?_⟩
  have pv := fun i => mass_pos (hw i) (inverse_finite (θ := (u, v)) hu hv.le)
  have less : ∀ i, inverseGaussian.mass (u, v) (D i).l (D i).r ≤ inverseGaussian.mass (u, 0) (D i).l (D i).r := fun i =>
    setIntegral_mono (inverse_finite (θ := (u, v)) hu hv.le) (inverse_finite (θ := (u, 0)) hu le_rfl) fun z => by
      rw [exp_le_exp]; simp only [Tilt.psi, inverseGaussian]; have := mul_pos hv (exp_pos z); linarith
  -- what each row changes
  have each : ∀ i, (D i).n * (inverseGaussian.psi (u, 0) (y i) - log (inverseGaussian.mass (u, 0) (D i).l (D i).r)) - v * ((D i).n * exp (y i)) + (if i = j then v * (S + 1) else 0) ≤
      (D i).n * (inverseGaussian.psi (u, v) (y i) - log (inverseGaussian.mass (u, v) (D i).l (D i).r)) := fun i => by
    have p : inverseGaussian.psi (u, v) (y i) = inverseGaussian.psi (u, 0) (y i) - v * exp (y i) := by simp only [Tilt.psi, inverseGaussian]; ring
    have lg := log_le_log (pv i) (less i)
    rw [p]
    by_cases hi : i = j
    · subst hi
      rw [if_pos rfl]
      have a := log_le_sub_one_of_pos (div_pos (pv i) m0)
      rw [log_div (pv i).ne' m0.ne'] at a
      have b : inverseGaussian.mass (u, v) (D i).l (D i).r / m ≤ 1 - (S + 1) / (D i).n * v := by
        rw [div_le_iff₀ m0]; refine h.trans (le_of_eq ?_); ring
      have c := mul_le_mul_of_nonneg_left (a.trans (sub_le_sub_right b 1)) (hn i).le
      have d : (D i).n * (1 - (S + 1) / (D i).n * v - 1) = -(v * (S + 1)) := by have := (hn i).ne'; field_simp; ring
      rw [d] at c; rw [hm] at c; linarith
    · rw [if_neg hi]
      have := mul_le_mul_of_nonneg_left lg (hn i).le
      linarith
  have s := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => each i
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← e, ← e, ← Finset.mul_sum, Finset.sum_ite_eq' Finset.univ j, if_pos (Finset.mem_univ j), ← hS] at s
  linarith

/-- **Theorem 14 (c)** of truncated.rst, the InverseGaussian: with failures at known times only, in any windows, the log-likelihood is strictly concave. If moreover no single time explains every row, some unit had no upper limit,
and some unit was watched from the start, there is one highest point, and no other with a slope of 0. -/
theorem inverse_known (hD : Data D) (hk : AllKnown D) :
    StrictConcaveOn ℝ Inside (inverseGaussian.lik D) ∧
      ((¬ ∃ t : ℝ, Explains D t) → (∃ i, (D i).r = ⊤) → (∃ i, (D i).l = ⊥) →
        ∃ θ : Inside, TruncatedOther.IsBest inverseGaussian D θ ∧ Flat inverseGaussian D θ ∧ ∀ θ' : Inside, TruncatedOther.IsBest inverseGaussian D θ' ∨ Flat inverseGaussian D θ' → θ' = θ) := by
  obtain ⟨h1, h2⟩ := tilt_known_concave inverseShape hD hk
  refine ⟨h1, fun hN hr ⟨i₀, hl⟩ => ?_⟩
  have hw : inverseShape.w' < 0 := by norm_num [inverseShape]
  have hF := fun i => (hD.legal i).fair
  have hN : NoTime D := .inl (known_apart hD hk hN)
  have ends := falling_ends inverseShape hw hD hN
  suffices hb : HasBest inverseGaussian D by
    obtain ⟨θ, hb⟩ := hb
    refine ⟨θ, hb, (flat_iff_best inverseShape hD hk θ).mp hb, fun θ' h => h2 _ _ (h.elim id (flat_iff_best inverseShape hD hk θ').mpr) hb⟩
  refine (ends_best_iff (tilt_lik_cont inverseShape hD.legal) ends).mpr ?_
  obtain ⟨-, θ, ho, hlim⟩ := ends_sequences ends
  let u := Ultrafilter.of (atTop : Filter ℕ)
  have hu : (u : Filter ℕ) ≤ atTop := Ultrafilter.of_le _
  have hlim := hlim.mono_left hu
  have big : ((inverseGaussian.lik D (1, 0) : ℝ) : EReal) ≤ fallingTop inverseGaussian D := le_sSup (.inl (.inr ⟨1, one_pos, rfl⟩))
  set M := inverseGaussian.lik D (1, 0) - 1 with hM
  have up : ∀ᶠ k in (u : Filter ℕ), M ≤ inverseGaussian.lik D (θ k) := by
    have : (M : EReal) < fallingTop inverseGaussian D := (EReal.coe_lt_coe_iff.mpr (by linarith)).trans_le big
    filter_upwards [hlim.eventually (lt_mem_nhds this)] with k hk
    exact (EReal.coe_lt_coe_iff.mp hk).le
  rcases ways u θ (ho.mono_left hu) with hW | ⟨θ₀, h0, hn, hθ⟩
  · obtain ⟨c, hc, -⟩ := steep_ceiling inverseShape hD hN hW up
    exact absurd ⟨i₀, hk i₀⟩ hc.2.2
  · rcases h0.1.eq_or_lt with e1 | e1
    · exact absurd hl ((fall_known hk).mp (fall_ceiling inverseShape hF h0 e1.symm (.inr hw) hθ up).1 i₀)
    · have e2 : θ₀.2 = 0 := le_antisymm (not_lt.mp fun h => hn ⟨e1, h⟩) h0.2
      have t := (continuous_coe_real_ereal.tendsto _).comp (proper_tends inverseShape hF h0 e1 (.inr hw) hθ)
      have eB := tendsto_nhds_unique hlim t
      obtain ⟨v, hv, h⟩ := inverse_rises hD.legal hk hr e1
      refine ⟨⟨(θ₀.1, v), e1, hv⟩, ?_⟩
      rw [eB]
      have e : θ₀ = (θ₀.1, 0) := Prod.ext rfl e2
      rw [← e] at h; exact EReal.coe_le_coe_iff.mpr h.le

end Surpyval.TruncatedKnownOther

#print axioms Surpyval.TruncatedKnownOther.gamma_beta_known_concave
#print axioms Surpyval.TruncatedKnownOther.gamma_beta_known_best_iff
#print axioms Surpyval.TruncatedKnownOther.inverse_known
