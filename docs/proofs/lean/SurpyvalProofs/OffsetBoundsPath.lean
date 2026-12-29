import SurpyvalProofs.OffsetBoundsRows

/-!
# Bounds of a model with an offset: a path to the end, and an end that no member reaches (`docs/proofs/offset_bounds.rst`, Theorem 3, Proposition 2)

`Region` is `R` of the page: the members `(γ, (a, b))` with `L ≤ l`. `near q (A, b)` is the member at the offset `x₁ - e ^ (-q)` with `z = A + b (log (x - γ) + q)`, and `far s (A, β)` the
one at `x₁ - 1 / s` with `z = A + β y`, `y = log (1 + s d) / s` for a time that is `d` after the first failure.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetBoundsPath

open FirstPageLaw FirstPageRows OffsetsMixturesNoBest OffsetsMixturesOffsetRows OffsetsMixturesLogNormal OffsetBoundsRows OffsetBoundsFloors

variable (L : Law) (rows : List OffRow) (x₁ l : ℝ)

/-- `R` of the page. -/
def Region : Set (ℝ × (ℝ × ℝ)) := {θ | θ.1 < x₁ ∧ 0 < θ.2.2 ∧ loss L rows θ.1 θ.2 ≤ l}

/-- The member at `q` with the place `(A, b)`. -/
noncomputable def near (q : ℝ) (P : ℝ × ℝ) : ℝ × (ℝ × ℝ) := (x₁ - exp (-q), (-P.1 - P.2 * q, P.2))

variable {L rows x₁ l}

lemma near_std (x q : ℝ) (P : ℝ × ℝ) : OffsetBoundsRows.std x (near x₁ q P).1 (near x₁ q P).2 = P.1 + P.2 * (log (x - (near x₁ q P).1) + q) := by
  simp only [OffsetBoundsRows.std, near]; ring

/-- At one offset the members of `R` are a convex set, so two of them are joined in `R`. -/
lemma slice_joined (hr : ∀ r ∈ rows, r.Fits x₁) {θ θ' : ℝ × (ℝ × ℝ)} (h : θ ∈ Region L rows x₁ l) (h' : θ' ∈ Region L rows x₁ l) (e : θ.1 = θ'.1) :
    JoinedIn (Region L rows x₁ l) θ θ' := by
  obtain ⟨h1, h2, h3⟩ := h
  obtain ⟨h1', h2', h3'⟩ := h'
  have conv : Convex ℝ {p : ℝ × ℝ | p ∈ half ∧ loss L rows θ.1 p ≤ l} := ((total_concave L hr h1).neg).convex_le l
  have hj : JoinedIn {p : ℝ × ℝ | p ∈ half ∧ loss L rows θ.1 p ≤ l} θ.2 θ'.2 := by
    refine JoinedIn.of_segment_subset (conv.segment_subset ⟨h2, h3⟩ ⟨h2', ?_⟩)
    rw [e]; exact h3'
  have := hj.map_continuousOn (f := fun p : ℝ × ℝ => (θ.1, p)) (by fun_prop)
  have e' : ((θ.1, θ'.2) : ℝ × (ℝ × ℝ)) = θ' := by rw [e]
  rw [e'] at this
  refine this.mono ?_
  rintro _ ⟨p, hp, rfl⟩
  exact ⟨h1, hp.1, hp.2⟩

/-- **Theorem 3** of offset_bounds.rst: values `q 0 < ... < q k` (the order is not needed), and on each stretch from `q j` to `q (j + 1)` a straight line of places from `P j` to `P' j` all along which
`L ≤ l`: a member of `R` at the offset of the first is joined in `R` to every member of `R` at the offset of the last. (Read from the other end it is the same.) -/
theorem path_to_end (hr : ∀ r ∈ rows, r.Fits x₁) {k : ℕ} {q : ℕ → ℝ} {P P' : ℕ → ℝ × ℝ}
    (line : ∀ j < k, ∀ τ ∈ Icc (0 : ℝ) 1, near x₁ ((1 - τ) * q j + τ * q (j + 1)) ((1 - τ) • P j + τ • P' j) ∈ Region L rows x₁ l)
    {best end' : ℝ × (ℝ × ℝ)} (hb : best ∈ Region L rows x₁ l) (hb1 : best.1 = x₁ - exp (-q 0)) (he : end' ∈ Region L rows x₁ l)
    (he1 : end'.1 = x₁ - exp (-q k)) : JoinedIn (Region L rows x₁ l) best end' := by
  induction k generalizing end' with
  | zero => exact slice_joined hr hb he (hb1.trans he1.symm)
  | succ k ih =>
    have h0 := line k (Nat.lt_succ_self k) 0 ⟨le_rfl, zero_le_one⟩
    have h1 := line k (Nat.lt_succ_self k) 1 ⟨zero_le_one, le_rfl⟩
    simp only [sub_zero, one_mul, zero_mul, add_zero, one_smul, zero_smul, sub_self, zero_add] at h0 h1
    have a := ih (fun j hj => line j (hj.trans (Nat.lt_succ_self k))) h0 rfl
    have b : JoinedIn (Region L rows x₁ l) (near x₁ (q k) (P k)) (near x₁ (q (k + 1)) (P' k)) := by
      refine JoinedIn.ofLine (f := fun τ => near x₁ ((1 - τ) * q k + τ * q (k + 1)) ((1 - τ) • P k + τ • P' k)) ?_ (by simp) (by simp) ?_
      · unfold near
        refine Continuous.continuousOn ?_
        fun_prop
      · rintro _ ⟨τ, hτ, rfl⟩; exact line k (Nat.lt_succ_self k) τ hτ
    exact (a.trans b).trans (slice_joined hr h1 he he1.symm)

/-- After **Theorem 3** of offset_bounds.rst: with the slope `d` at the middle of a cell of half width `η`, and no second slope above `β`, a function is at most
`f 0 + |d| η + max(β, 0) η² / 2` on it. -/
theorem ceiling_on_cell {f f' f'' : ℝ → ℝ} {η β : ℝ} (d1 : ∀ δ, |δ| ≤ η → HasDerivAt f (f' δ) δ) (d2 : ∀ δ, |δ| ≤ η → HasDerivAt f' (f'' δ) δ)
    (h : ∀ δ, |δ| ≤ η → f'' δ ≤ β) {δ : ℝ} (hδ : |δ| ≤ η) : f δ ≤ f 0 + |f' 0| * η + max β 0 * η ^ 2 / 2 := by
  have key : -f 0 + -f' 0 * δ + -β * δ ^ 2 / 2 ≤ -f δ := by
    rcases le_total 0 δ with h0 | h0
    · have hb : ∀ t ∈ Icc 0 δ, |t| ≤ η := fun t ht => by rw [abs_of_nonneg ht.1]; exact ht.2.trans ((le_abs_self δ).trans hδ)
      exact (above_parabola (ρ := δ) (φ := fun t => -f t) (φ' := fun t => -f' t) (φ'' := fun t => -f'' t) (fun t ht => (d1 t (hb t ht)).neg)
        (fun t ht => (d2 t (hb t ht)).neg) (fun t ht => neg_le_neg (h t (hb t ht))) ⟨h0, le_rfl⟩).2
    · have hb : ∀ t ∈ Icc 0 (-δ), |(-t)| ≤ η := fun t ht => by rw [abs_neg, abs_of_nonneg ht.1]; exact ht.2.trans ((neg_le_abs δ).trans hδ)
      have := (above_parabola (ρ := -δ) (φ := fun t => -f (-t)) (φ' := fun t => f' (-t)) (φ'' := fun t => -f'' (-t))
        (fun t ht => ((d1 (-t) (hb t ht)).comp t (hasDerivAt_neg t)).neg.congr_deriv (by ring))
        (fun t ht => ((d2 (-t) (hb t ht)).comp t (hasDerivAt_neg t)).congr_deriv (by ring)) (fun t ht => neg_le_neg (h (-t) (hb t ht)))
        ⟨by linarith, le_rfl⟩).2
      simp only [neg_zero, neg_neg] at this
      linarith [show (-δ) ^ 2 = δ ^ 2 by ring]
  have h2 := (last_term (a := -f' 0) (β := -β) hδ).1
  rw [abs_neg] at h2
  simp only [neg_neg] at h2
  linarith [show -β * δ ^ 2 / 2 = -(β * δ ^ 2 / 2) by ring]

/-! ## The far chart -/

/-- `y` of the page: `log (1 + s d) / s`, and `d` at `s = 0`. -/
noncomputable def far_y (s d : ℝ) : ℝ := if s = 0 then d else log (1 + s * d) / s

/-- The chance to have failed at a time `d` after the first failure, in the far chart. -/
noncomputable def farBy (L : Law) (s d : ℝ) (P : ℝ × ℝ) : ℝ := if 1 + s * d ≤ 0 then 0 else L.F (P.1 + P.2 * far_y s d)

/-- What a row adds to the log-likelihood in the far chart. -/
noncomputable def farVal (L : Law) (x₁ : ℝ) (r : OffRow) (s : ℝ) (P : ℝ × ℝ) : ℝ :=
  r.n * match r.seen with
    | .failedAt x => log P.2 + L.h (P.1 + P.2 * far_y s (x - x₁)) - log (1 + s * (x - x₁))
    | .running x => log (1 - farBy L s (x - x₁) P)
    | .failedBy x => log (farBy L s (x - x₁) P)
    | .failedBetween u v => log (farBy L s (v - x₁) P - farBy L s (u - x₁) P)

/-- `L` in the far chart, also at `s = 0`, the family's limit. -/
noncomputable def farLoss (L : Law) (rows : List OffRow) (x₁ s : ℝ) (P : ℝ × ℝ) : ℝ := -(rows.map fun r => farVal L x₁ r s P).sum

/-- The member at `s > 0` with the place `(A, β)`. -/
noncomputable def far (x₁ s : ℝ) (P : ℝ × ℝ) : ℝ × (ℝ × ℝ) := (x₁ - 1 / s, (-P.1 - P.2 / s * log s, P.2 / s))

lemma far_age {s : ℝ} (hs : 0 < s) (x : ℝ) : x - (x₁ - 1 / s) = (1 + s * (x - x₁)) / s := by field_simp; ring

lemma far_std {s : ℝ} (hs : 0 < s) {x : ℝ} (hx : 0 < 1 + s * (x - x₁)) (P : ℝ × ℝ) :
    OffsetBoundsRows.std x (far x₁ s P).1 (far x₁ s P).2 = P.1 + P.2 * far_y s (x - x₁) := by
  simp only [OffsetBoundsRows.std, far]
  rw [far_age hs, log_div hx.ne' hs.ne', far_y, ite_eq_right hs.ne']
  ring

lemma farBy_eq {s : ℝ} (hs : 0 < s) (x : ℝ) (P : ℝ × ℝ) : farBy L s (x - x₁) P = byAge L (x - (far x₁ s P).1) (far x₁ s P).2 := by
  have e : x - (far x₁ s P).1 = (1 + s * (x - x₁)) / s := far_age hs x
  rw [farBy, byAge]
  by_cases h : 1 + s * (x - x₁) ≤ 0
  · rw [ite_eq_left h, ite_eq_left (by rw [e]; exact div_nonpos_of_nonpos_of_nonneg h hs.le)]
  · have h' := not_le.1 h
    rw [ite_eq_right h, ite_eq_right (not_le.2 (by rw [e]; positivity)), ← far_std hs h' P]; rfl

/-- "In the far coordinate `L` is a function of `(s, A, β)`": at `s > 0` that of the member. -/
theorem far_is_member (hr : ∀ r ∈ rows, r.Fits x₁) {s : ℝ} (hs : 0 < s) {P : ℝ × ℝ} (hP : 0 < P.2) :
    farLoss L rows x₁ s P = loss L rows (far x₁ s P).1 (far x₁ s P).2 := by
  rw [farLoss, loss, OffsetsMixturesOffsetRows.total]
  congr 2
  refine List.map_congr_left fun r h => ?_
  obtain ⟨-, hf⟩ := hr r h
  obtain ⟨seen, n⟩ := r
  simp only [farVal, rowVal]
  congr 1
  cases seen with
  | failedAt x =>
    have hx : x₁ ≤ x := hf
    have h1 : 0 < 1 + s * (x - x₁) := by have := mul_nonneg hs.le (sub_nonneg.2 hx); linarith
    show log P.2 + L.h _ - _ = log (P.2 / s) + L.h (OffsetBoundsRows.std x (far x₁ s P).1 (far x₁ s P).2) - log (x - (x₁ - 1 / s))
    rw [far_std hs h1, far_age hs, log_div hP.ne' hs.ne', log_div h1.ne' hs.ne']; ring
  | running x => show log (1 - _) = log (1 - _); rw [farBy_eq hs]
  | failedBy x => show log _ = log _; rw [farBy_eq hs]
  | failedBetween u v => show log (_ - _) = log (_ - _); rw [farBy_eq hs, farBy_eq hs]

lemma far_y_continuous (d : ℝ) : ContinuousAt (fun s => far_y s d) 0 := by
  have h2 : HasDerivAt (fun s : ℝ => 1 + s * d) d 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const d).const_add 1
  have h1 : HasDerivAt (fun s : ℝ => log (1 + s * d)) d 0 := by simpa using h2.log (by simp)
  have h3 := hasDerivAt_iff_tendsto_slope.mp h1
  rw [continuousAt_iff_punctured_nhds]
  have e0 : far_y 0 d = d := ite_eq_left rfl
  rw [e0]
  refine h3.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with s hs
  rw [far_y, ite_eq_right (show s ≠ 0 from hs)]; simp [slope_def_field]

/-- "that is continuous at `s = 0` too". -/
theorem far_continuous (hr : ∀ r ∈ rows, r.Fits x₁) {P : ℝ × ℝ} (hP : 0 < P.2) :
    ContinuousAt (fun w : ℝ × (ℝ × ℝ) => farLoss L rows x₁ w.1 w.2) (0, P) := by
  have cy : ∀ d, ContinuousAt (fun w : ℝ × (ℝ × ℝ) => w.2.1 + w.2.2 * far_y w.1 d) (0, P) := fun d => by
    have : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => far_y w.1 d) (0, P) :=
      ContinuousAt.comp (g := fun s => far_y s d) (f := fun w : ℝ × (ℝ × ℝ) => w.1) (far_y_continuous d) (by fun_prop)
    exact (by fun_prop : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => w.2.1) (0, P)).add
      ((by fun_prop : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => w.2.2) (0, P)).mul this)
  have pos : ∀ d : ℝ, ∀ᶠ w : ℝ × (ℝ × ℝ) in 𝓝 (0, P), 0 < 1 + w.1 * d := fun d => by
    have : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => 1 + w.1 * d) (0, P) := by fun_prop
    exact this.eventually (lt_mem_nhds (by simp))
  have cF : ∀ d, ContinuousAt (fun w : ℝ × (ℝ × ℝ) => farBy L w.1 d w.2) (0, P) := fun d => by
    refine (L.continuous_F.continuousAt.comp (f := fun w : ℝ × (ℝ × ℝ) => w.2.1 + w.2.2 * far_y w.1 d) (cy d)).congr ?_
    filter_upwards [pos d] with w hw
    exact (ite_eq_right (not_le.2 hw)).symm
  have at0 : ∀ d, farBy L 0 d P = L.F (P.1 + P.2 * d) := fun d => by
    rw [farBy, ite_eq_right (by simp), far_y, ite_eq_left rfl]
  refine ContinuousAt.neg ?_
  have key : ∀ l : List OffRow, (∀ r ∈ l, r.Fits x₁) → ContinuousAt (fun w : ℝ × (ℝ × ℝ) => (l.map fun r => farVal L x₁ r w.1 w.2).sum) (0, P) := by
    intro l
    induction l with
    | nil => intro _; simpa using continuousAt_const
    | cons r l ih =>
      intro hl
      simp only [List.map_cons, List.sum_cons]
      refine ContinuousAt.add ?_ (ih fun r h => hl r (by simp [h]))
      obtain ⟨-, hf⟩ := hl r (by simp)
      obtain ⟨seen, n⟩ := r
      refine continuousAt_const.mul ?_
      cases seen with
      | failedAt x =>
        exact (((by fun_prop : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => w.2.2) (0, P)).log hP.ne').add
          (L.continuous_h.continuousAt.comp (f := fun w : ℝ × (ℝ × ℝ) => w.2.1 + w.2.2 * far_y w.1 (x - x₁)) (cy _))).sub
            ((by fun_prop : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => 1 + w.1 * (x - x₁)) (0, P)).log (by simp))
      | running x => exact (continuousAt_const.sub (cF _)).log (by show 1 - farBy L 0 _ P ≠ 0; rw [at0]; exact (sub_pos.2 (L.F_lt_one _)).ne')
      | failedBy x => exact (cF _).log (by rw [at0]; exact (L.F_pos _).ne')
      | failedBetween u v =>
        refine ((cF _).sub (cF _)).log ?_
        show farBy L 0 _ P - farBy L 0 _ P ≠ 0
        rw [at0, at0]
        have : u < v := hf.1
        exact (sub_pos.2 (L.F_mono (by have := mul_lt_mul_of_pos_left (show u - x₁ < v - x₁ by linarith) hP; linarith))).ne'
  exact key rows hr

/-! ## Proposition 2 -/

lemma far_mem (hr : ∀ r ∈ rows, r.Fits x₁) {s : ℝ} (hs : 0 < s) {P : ℝ × ℝ} (hP : 0 < P.2) (h : farLoss L rows x₁ s P ≤ l) :
    far x₁ s P ∈ Region L rows x₁ l := by
  refine ⟨?_, div_pos hP hs, by rw [← far_is_member hr hs hP]; exact h⟩
  show x₁ - 1 / s < x₁
  have : 0 < 1 / s := by positivity
  linarith

/-- A path as the proposition has it: from the estimate at `s > 0` to a place with `s = 0`, all along which `L ≤ l` and `β > 0`. -/
structure WayOut (L : Law) (rows : List OffRow) (x₁ l : ℝ) (best : ℝ × (ℝ × ℝ)) (w : ℝ → ℝ × (ℝ × ℝ)) : Prop where
  cont : ContinuousOn w (Icc 0 1)
  start : 0 < (w 0).1 ∧ far x₁ (w 0).1 (w 0).2 = best
  stop : (w 1).1 = 0
  side : ∀ τ ∈ Icc (0 : ℝ) 1, 0 ≤ (w τ).1 ∧ 0 < (w τ).2.2 ∧ farLoss L rows x₁ (w τ).1 (w τ).2 ≤ l

/-- The first time at which `s = 0`: before it every place of the path is a member of `C`, and `s` takes every small value there. -/
lemma before_limit (hr : ∀ r ∈ rows, r.Fits x₁) {best : ℝ × (ℝ × ℝ)} {w : ℝ → ℝ × (ℝ × ℝ)} (h : WayOut L rows x₁ l best w) :
    ∃ τ₀ ∈ Ioc (0 : ℝ) 1, (w τ₀).1 = 0 ∧ (∀ τ ∈ Ico 0 τ₀, 0 < (w τ).1 ∧ JoinedIn (Region L rows x₁ l) best (far x₁ (w τ).1 (w τ).2)) ∧
      ∀ s, 0 < s → s ≤ (w 0).1 → ∃ τ ∈ Ico 0 τ₀, (w τ).1 = s := by
  have c1 : ContinuousOn (fun τ => (w τ).1) (Icc 0 1) := continuous_fst.comp_continuousOn h.cont
  have hZ : IsCompact (Icc (0 : ℝ) 1 ∩ (fun τ => (w τ).1) ⁻¹' {0}) :=
    isCompact_Icc.of_isClosed_subset (c1.preimage_isClosed_of_isClosed isClosed_Icc isClosed_singleton) inter_subset_left
  obtain ⟨τ₀, ⟨h01, hz⟩, hleast⟩ := hZ.exists_isLeast ⟨1, ⟨zero_le_one, le_rfl⟩, h.stop⟩
  have hz : (w τ₀).1 = 0 := hz
  have hτ : 0 < τ₀ := lt_of_le_of_ne h01.1 fun e => by rw [← e] at hz; exact h.start.1.ne' hz
  have pos : ∀ τ ∈ Ico 0 τ₀, 0 < (w τ).1 := fun τ hτ' => lt_of_le_of_ne (h.side τ ⟨hτ'.1, hτ'.2.le.trans h01.2⟩).1 fun e =>
    absurd (hleast ⟨⟨hτ'.1, hτ'.2.le.trans h01.2⟩, e.symm⟩) (not_le.2 hτ'.2)
  refine ⟨τ₀, ⟨hτ, h01.2⟩, hz, fun τ hτ' => ⟨pos τ hτ', ?_⟩, fun s hs hs' => ?_⟩
  · have hin : ∀ u ∈ Icc (0 : ℝ) 1, τ * u ∈ Ico 0 τ₀ := fun u hu => ⟨mul_nonneg hτ'.1 hu.1, (mul_le_of_le_one_right hτ'.1 hu.2).trans_lt hτ'.2⟩
    have hin1 : ∀ u ∈ Icc (0 : ℝ) 1, τ * u ∈ Icc (0 : ℝ) 1 := fun u hu => ⟨(hin u hu).1, (hin u hu).2.le.trans h01.2⟩
    have cw : ContinuousOn (fun u => w (τ * u)) (Icc 0 1) := h.cont.comp (by fun_prop) hin1
    have cs : ContinuousOn (fun u => (w (τ * u)).1) (Icc 0 1) := continuous_fst.comp_continuousOn cw
    have cP : ContinuousOn (fun u => (w (τ * u)).2) (Icc 0 1) := continuous_snd.comp_continuousOn cw
    have ne : ∀ u ∈ Icc (0 : ℝ) 1, (w (τ * u)).1 ≠ 0 := fun u hu => (pos _ (hin u hu)).ne'
    refine JoinedIn.ofLine (f := fun u => far x₁ (w (τ * u)).1 (w (τ * u)).2) ?_ (by simp [h.start.2]) (by simp) ?_
    · unfold far
      have cA := continuous_fst.comp_continuousOn cP
      have cB := continuous_snd.comp_continuousOn cP
      exact (continuousOn_const.sub (continuousOn_const.div cs ne)).prodMk ((cA.neg.sub ((cB.div cs ne).mul (cs.log ne))).prodMk (cB.div cs ne))
    · rintro _ ⟨u, hu, rfl⟩
      exact far_mem hr (pos _ (hin u hu)) (h.side _ (hin1 u hu)).2.1 (h.side _ (hin1 u hu)).2.2
  · obtain ⟨τ, ht, e⟩ := intermediate_value_Icc' h01.1 (c1.mono (Icc_subset_Icc_right h01.2)) (show s ∈ Icc (w τ₀).1 (w 0).1 from ⟨by rw [hz]; exact hs.le, hs'⟩)
    have e : (w τ).1 = s := e
    refine ⟨τ, ⟨ht.1, lt_of_le_of_ne ht.2 fun e' => ?_⟩, e⟩
    rw [e', hz] at e; exact hs.ne e

lemma piece_of_joined {best θ : ℝ × (ℝ × ℝ)} (h : JoinedIn (Region L rows x₁ l) best θ) : θ ∈ connectedComponentIn (Region L rows x₁ l) best := by
  obtain ⟨p, hp⟩ := h
  have : range p ⊆ connectedComponentIn (Region L rows x₁ l) best := by
    refine IsPreconnected.subset_connectedComponentIn (isPreconnected_range p.continuous) ⟨0, p.source⟩ ?_
    rintro _ ⟨t, rfl⟩; exact hp t
  exact this ⟨1, p.target⟩

/-- **Proposition 2 (a)** of offset_bounds.rst: on `C` the offset has no lower bound, and the shape `b` and the location `m = a / b` have no upper bound. -/
theorem far_end_no_bound (hr : ∀ r ∈ rows, r.Fits x₁) {best : ℝ × (ℝ × ℝ)} {w : ℝ → ℝ × (ℝ × ℝ)} (h : WayOut L rows x₁ l best w) (M : ℝ) :
    ∃ θ ∈ connectedComponentIn (Region L rows x₁ l) best, θ.1 < -M ∧ M < θ.2.2 ∧ M < θ.2.1 / θ.2.2 := by
  obtain ⟨τ₀, hτ₀, hz, hin, -⟩ := before_limit hr h
  have c := h.cont τ₀ ⟨hτ₀.1.le, hτ₀.2⟩
  have hβ := (h.side τ₀ ⟨hτ₀.1.le, hτ₀.2⟩).2.1
  have cl : Tendsto w (𝓝[<] τ₀) (𝓝 (w τ₀)) := by
    refine c.tendsto.mono_left ?_
    rw [← nhdsWithin_Ioo_eq_nhdsLT hτ₀.1]
    exact nhdsWithin_mono _ fun τ hτ => ⟨hτ.1.le, hτ.2.le.trans hτ₀.2⟩
  have ts : Tendsto (fun τ => (w τ).1) (𝓝[<] τ₀) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.2 ⟨by have := (continuous_fst.tendsto _).comp cl; rwa [hz] at this, ?_⟩
    filter_upwards [Ioo_mem_nhdsLT hτ₀.1] with τ hτ using (hin τ ⟨hτ.1.le, hτ.2⟩).1
  have tA : Tendsto (fun τ => (w τ).2.1) (𝓝[<] τ₀) (𝓝 (w τ₀).2.1) := ((continuous_fst.comp continuous_snd).tendsto _).comp cl
  have tβ : Tendsto (fun τ => (w τ).2.2) (𝓝[<] τ₀) (𝓝 (w τ₀).2.2) := ((continuous_snd.comp continuous_snd).tendsto _).comp cl
  have inv : Tendsto (fun τ => ((w τ).1)⁻¹) (𝓝[<] τ₀) atTop := tendsto_inv_nhdsGT_zero.comp ts
  have t1 : Tendsto (fun τ => x₁ - 1 / (w τ).1) (𝓝[<] τ₀) atBot := by
    have := tendsto_atBot_add_const_left _ x₁ (tendsto_neg_atTop_atBot.comp inv)
    exact this.congr fun τ => by simp [sub_eq_add_neg]
  have t2 : Tendsto (fun τ => (w τ).2.2 / (w τ).1) (𝓝[<] τ₀) atTop := by
    simpa only [div_eq_mul_inv] using tβ.pos_mul_atTop hβ inv
  have t3 : Tendsto (fun τ => (-(w τ).2.1 - (w τ).2.2 / (w τ).1 * log (w τ).1) / ((w τ).2.2 / (w τ).1)) (𝓝[<] τ₀) atTop := by
    -- `m = log (1 / s) - A s / β`
    have ln : Tendsto (fun τ => -log (w τ).1) (𝓝[<] τ₀) atTop := tendsto_neg_atBot_atTop.comp (tendsto_log_nhdsGT_zero.comp ts)
    have sm : Tendsto (fun τ => -((w τ).2.1 * (w τ).1 / (w τ).2.2)) (𝓝[<] τ₀) (𝓝 (-((w τ₀).2.1 * 0 / (w τ₀).2.2))) :=
      ((tA.mul (tendsto_nhdsWithin_iff.1 ts).1).div tβ hβ.ne').neg
    refine (sm.add_atTop ln).congr' ?_
    filter_upwards [Ioo_mem_nhdsLT hτ₀.1] with τ hτ
    have h1 := (hin τ ⟨hτ.1.le, hτ.2⟩).1
    have h2 := (h.side τ ⟨hτ.1.le, hτ.2.le.trans hτ₀.2⟩).2.1
    field_simp; ring
  obtain ⟨τ, h1, h2, h3, hτ⟩ := ((t1.eventually_lt_atBot (-M)).and ((t2.eventually_gt_atTop M).and ((t3.eventually_gt_atTop M).and (Ioo_mem_nhdsLT hτ₀.1)))).exists
  exact ⟨far x₁ (w τ).1 (w τ).2, piece_of_joined (hin τ ⟨hτ.1.le, hτ.2⟩).2, h1, h2, h3⟩

/-- **Proposition 2 (b)** of offset_bounds.rst: a quantity `ψ` of the members that is a continuous `Ψ` in the far coordinates, also at the limit, comes on `C` as near as one likes to its value at any place
`(A_*, β_*)` of the limit with `β_* > 0` and `L ≤ l`, where `L < l` at one place of the limit. So the bound, the least upper bound of `ψ` on `C`, is no less than that value; and no more than
any `v` that Proposition 1 gives. -/
theorem far_end_value (hr : ∀ r ∈ rows, r.Fits x₁) {best : ℝ × (ℝ × ℝ)} {w : ℝ → ℝ × (ℝ × ℝ)} (h : WayOut L rows x₁ l best w) {P₀ P : ℝ × ℝ} (h0 : 0 < P₀.2)
    (hlt : farLoss L rows x₁ 0 P₀ < l) (hP : 0 < P.2) (hle : farLoss L rows x₁ 0 P ≤ l) {ψ : ℝ × (ℝ × ℝ) → ℝ} {Ψ : ℝ × (ℝ × ℝ) → ℝ}
    (hΨ : ∀ P : ℝ × ℝ, 0 < P.2 → ContinuousAt Ψ (0, P)) (hψ : ∀ P : ℝ × ℝ, 0 < P.2 → ∀ᶠ w : ℝ × (ℝ × ℝ) in 𝓝 (0, P), 0 < w.1 → ψ (far x₁ w.1 w.2) = Ψ w) :
    (∀ ε > 0, ∃ θ ∈ connectedComponentIn (Region L rows x₁ l) best, Ψ (0, P) - ε < ψ θ) ∧
      ∀ v, (∀ θ ∈ connectedComponentIn (Region L rows x₁ l) best, ψ θ ≤ v) → Ψ (0, P) ≤ v := by
  obtain ⟨τ₀, hτ₀, hz, hin, hall⟩ := before_limit hr h
  -- at the limit `L` is convex: it is the limit of convex functions
  have conv : ConvexOn ℝ half (farLoss L rows x₁ 0) := by
    refine ⟨convex_half, fun p hp q hq a b ha hb hab => ?_⟩
    have lim : ∀ p : ℝ × ℝ, 0 < p.2 → Tendsto (fun s => farLoss L rows x₁ s p) (𝓝[>] 0) (𝓝 (farLoss L rows x₁ 0 p)) := fun p hp => by
      have c := far_continuous (L := L) hr hp
      have : ContinuousAt (fun s : ℝ => farLoss L rows x₁ s p) 0 :=
        ContinuousAt.comp (g := fun w : ℝ × (ℝ × ℝ) => farLoss L rows x₁ w.1 w.2) (f := fun s : ℝ => (s, p)) c (by fun_prop)
      exact this.tendsto.mono_left nhdsWithin_le_nhds
    have hpq : 0 < (a • p + b • q).2 := convex_half hp hq ha hb hab
    refine le_of_tendsto_of_tendsto (lim _ hpq) (((lim p hp).const_mul a).add ((lim q hq).const_mul b)) ?_
    filter_upwards [self_mem_nhdsWithin] with s (hs : 0 < s)
    rw [far_is_member hr hs hpq, far_is_member hr hs hp, far_is_member hr hs hq]
    have hγ : x₁ - 1 / s < x₁ := by have : 0 < 1 / s := by positivity
                                    linarith
    have := ((total_concave L hr hγ).neg).2 (x := (far x₁ s p).2) (div_pos hp hs) (y := (far x₁ s q).2) (div_pos hq hs) ha hb hab
    have e : a • (far x₁ s p).2 + b • (far x₁ s q).2 = (far x₁ s (a • p + b • q)).2 := by
      simp only [far, Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd]
      refine Prod.ext ?_ ?_ <;> simp only <;> ring
    rw [e] at this
    exact this
  have reach : ∀ ε > 0, ∃ θ ∈ connectedComponentIn (Region L rows x₁ l) best, Ψ (0, P) - ε < ψ θ := fun ε hε => by
    -- a place of the limit near `P` with `L < l`
    have near : ∀ᶠ t in 𝓝[>] (0 : ℝ), Ψ (0, P) - ε / 2 < Ψ (0, (1 - t) • P + t • P₀) := by
      have c : ContinuousAt (fun t : ℝ => Ψ (0, (1 - t) • P + t • P₀)) 0 := by
        refine ContinuousAt.comp (g := Ψ) (f := fun t : ℝ => ((0 : ℝ), (1 - t) • P + t • P₀)) (by simpa using hΨ P hP) (by fun_prop)
      have := c.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
      refine this.eventually_const_lt ?_
      simp only [sub_zero, one_smul, zero_smul, add_zero]; linarith
    obtain ⟨t, ht, ht1⟩ := (near.and (Ioo_mem_nhdsGT one_pos)).exists
    set Q := (1 - t) • P + t • P₀
    have hQ : 0 < Q.2 := convex_half hP h0 (sub_nonneg.2 ht1.2.le) ht1.1.le (sub_add_cancel 1 t)
    have hQl : farLoss L rows x₁ 0 Q < l := by
      have := conv.2 hP h0 (sub_nonneg.2 ht1.2.le) ht1.1.le (sub_add_cancel 1 t)
      rw [smul_eq_mul, smul_eq_mul] at this
      have h1 := mul_le_mul_of_nonneg_left hle (sub_nonneg.2 ht1.2.le)
      have h2 := mul_lt_mul_of_pos_left hlt ht1.1
      linarith
    -- members near it
    have line : Tendsto (fun s : ℝ => (s, Q)) (𝓝[>] 0) (𝓝 (0, Q)) := ((by fun_prop : Continuous fun s : ℝ => (s, Q)).tendsto 0).mono_left nhdsWithin_le_nhds
    have e1 := line.eventually ((far_continuous (L := L) hr hQ).eventually (gt_mem_nhds hQl))
    have e2 := line.eventually ((hΨ Q hQ).eventually (lt_mem_nhds (show Ψ (0, Q) - ε / 2 < Ψ (0, Q) by linarith)))
    have e3 := line.eventually (hψ Q hQ)
    obtain ⟨s, h1, h2, h3, hs⟩ := (e1.and (e2.and (e3.and (Ioc_mem_nhdsGT h.start.1)))).exists
    have h3 := h3 hs.1
    obtain ⟨τ, hτ, es⟩ := hall s hs.1 hs.2
    have hj := (hin τ hτ).2
    rw [es] at hj
    have hm := far_mem hr hs.1 hQ (le_of_lt h1)
    have hside := h.side τ ⟨hτ.1, hτ.2.le.trans hτ₀.2⟩
    rw [es] at hside
    have hm' := far_mem hr hs.1 hside.2.1 hside.2.2
    refine ⟨far x₁ s Q, piece_of_joined (hj.trans (slice_joined hr hm' hm rfl)), ?_⟩
    rw [h3]; linarith
  refine ⟨reach, fun v hv => ?_⟩
  by_contra hcon
  obtain ⟨θ, h1, h2⟩ := reach (Ψ (0, P) - v) (by linarith)
  linarith [hv θ h1]

/-- **Proposition 2 (b)** of offset_bounds.rst: the two quantities. The standard value at `t` is `A + β y_t`, which at the limit is `A_* + β_* d_t`; ... -/
theorem far_end_std (t : ℝ) : (∀ P : ℝ × ℝ, 0 < P.2 → ContinuousAt (fun w : ℝ × (ℝ × ℝ) => w.2.1 + w.2.2 * far_y w.1 (t - x₁)) (0, P)) ∧
    (∀ P : ℝ × ℝ, 0 < P.2 → ∀ᶠ w : ℝ × (ℝ × ℝ) in 𝓝 (0, P), 0 < w.1 → OffsetBoundsRows.std t (far x₁ w.1 w.2).1 (far x₁ w.1 w.2).2 = w.2.1 + w.2.2 * far_y w.1 (t - x₁)) ∧
      ∀ P : ℝ × ℝ, P.1 + P.2 * far_y 0 (t - x₁) = P.1 + P.2 * (t - x₁) := by
  refine ⟨fun P _ => ?_, fun P _ => ?_, fun P => by rw [far_y, ite_eq_left rfl]⟩
  · have : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => far_y w.1 (t - x₁)) (0, P) :=
      ContinuousAt.comp (g := fun s => far_y s (t - x₁)) (f := fun w : ℝ × (ℝ × ℝ) => w.1) (far_y_continuous _) (by fun_prop)
    exact (by fun_prop : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => w.2.1) (0, P)).add
      ((by fun_prop : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => w.2.2) (0, P)).mul this)
  · have : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => 1 + w.1 * (t - x₁)) (0, P) := by fun_prop
    filter_upwards [this.eventually (lt_mem_nhds (show (0 : ℝ) < 1 + (0, P).1 * (t - x₁) by simp))] with w hw hs
    exact far_std hs hw w.2

/-- `(e ^ (s u) - 1) / s`, and `u` at `s = 0`: the inverse of `far_y`. -/
noncomputable def far_d (s u : ℝ) : ℝ := if s = 0 then u else (exp (s * u) - 1) / s

/-- The time by which the share with the standard value `z` has failed. -/
noncomputable def quantile (z : ℝ) (θ : ℝ × (ℝ × ℝ)) : ℝ := θ.1 + exp ((z + θ.2.1) / θ.2.2)

/-- ... and the time by which the share `F z` has failed is `x₁ + (z - A_*) / β_*` at the limit. -/
theorem far_end_quantile (z : ℝ) : (∀ P : ℝ × ℝ, 0 < P.2 → ContinuousAt (fun w : ℝ × (ℝ × ℝ) => x₁ + far_d w.1 ((z - w.2.1) / w.2.2)) (0, P)) ∧
    (∀ P : ℝ × ℝ, 0 < P.2 → ∀ᶠ w : ℝ × (ℝ × ℝ) in 𝓝 (0, P), 0 < w.1 → quantile z (far x₁ w.1 w.2) = x₁ + far_d w.1 ((z - w.2.1) / w.2.2)) ∧
    (∀ P : ℝ × ℝ, x₁ + far_d 0 ((z - P.1) / P.2) = x₁ + (z - P.1) / P.2) ∧
      ∀ θ : ℝ × (ℝ × ℝ), 0 < θ.2.2 → θ.1 < quantile z θ ∧ OffsetBoundsRows.std (quantile z θ) θ.1 θ.2 = z := by
  refine ⟨fun P hP => ?_, fun P hP => ?_, fun P => by rw [far_d, ite_eq_left rfl], fun θ hθ => ⟨?_, ?_⟩⟩
  · -- `far_d` is continuous at `(0, u)`
    have cu : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => (z - w.2.1) / w.2.2) (0, P) :=
      (by fun_prop : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => z - w.2.1) (0, P)).div (by fun_prop) hP.ne'
    refine continuousAt_const.add ?_
    set u₀ := (z - P.1) / P.2
    have cs : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => w.1 * ((z - w.2.1) / w.2.2)) (0, P) := (by fun_prop : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => w.1) (0, P)).mul cu
    have b1 : ∀ᶠ w : ℝ × (ℝ × ℝ) in 𝓝 (0, P), |w.1 * ((z - w.2.1) / w.2.2)| ≤ 1 := by
      have := cs.abs.eventually (gt_mem_nhds (show |(0, P).1 * ((z - (0, P).2.1) / (0, P).2.2)| < 1 by simp))
      exact this.mono fun w hw => le_of_lt hw
    have small : Tendsto (fun w : ℝ × (ℝ × ℝ) => |w.1| * ((z - w.2.1) / w.2.2) ^ 2) (𝓝 (0, P)) (𝓝 0) := by
      have : Tendsto (fun w : ℝ × (ℝ × ℝ) => |w.1| * ((z - w.2.1) / w.2.2) ^ 2) (𝓝 (0, P)) (𝓝 (|(0 : ℝ)| * u₀ ^ 2)) :=
        ((by fun_prop : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => |w.1|) (0, P)).mul (cu.pow 2)).tendsto
      simpa using this
    have e0 : far_d (0, P).1 ((z - (0, P).2.1) / (0, P).2.2) = u₀ := ite_eq_left rfl
    have diff : Tendsto (fun w : ℝ × (ℝ × ℝ) => far_d w.1 ((z - w.2.1) / w.2.2) - (z - w.2.1) / w.2.2) (𝓝 (0, P)) (𝓝 0) := by
      refine squeeze_zero_norm' ?_ small
      filter_upwards [b1] with w hw
      rw [far_d]
      split_ifs with h0
      · simp [h0]
      · set u := (z - w.2.1) / w.2.2
        have h6 := abs_exp_sub_one_sub_id_le hw
        have e : (exp (w.1 * u) - 1) / w.1 - u = (exp (w.1 * u) - 1 - w.1 * u) / w.1 := by field_simp
        rw [e, norm_div, Real.norm_eq_abs, Real.norm_eq_abs, div_le_iff₀ (abs_pos.2 h0)]
        refine h6.trans (le_of_eq ?_)
        rw [mul_pow, ← sq_abs w.1]; ring
    show Tendsto _ _ (𝓝 (far_d (0, P).1 ((z - (0, P).2.1) / (0, P).2.2)))
    rw [e0]
    have t := diff.add cu.tendsto
    rw [zero_add] at t
    exact t.congr fun w => sub_add_cancel _ _
  · filter_upwards [(by fun_prop : ContinuousAt (fun w : ℝ × (ℝ × ℝ) => w.2.2) (0, P)).eventually (lt_mem_nhds hP)] with w hw hs
    have hw : 0 < w.2.2 := hw
    show x₁ - 1 / w.1 + exp ((z + (-w.2.1 - w.2.2 / w.1 * log w.1)) / (w.2.2 / w.1)) = _
    have e : (z + (-w.2.1 - w.2.2 / w.1 * log w.1)) / (w.2.2 / w.1) = w.1 * ((z - w.2.1) / w.2.2) - log w.1 := by field_simp; ring
    rw [e, exp_sub, exp_log hs, far_d, ite_eq_right hs.ne']; ring
  · have := exp_pos ((z + θ.2.1) / θ.2.2); simp only [quantile]; linarith
  · simp only [OffsetBoundsRows.std, quantile, add_sub_cancel_left, log_exp]; field_simp; ring

#print axioms path_to_end
#print axioms ceiling_on_cell
#print axioms far_is_member
#print axioms far_continuous
#print axioms far_end_no_bound
#print axioms far_end_value
#print axioms far_end_std
#print axioms far_end_quantile

end Surpyval.OffsetBoundsPath
