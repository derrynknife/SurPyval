import SurpyvalProofs.NormalRegression
import SurpyvalProofs.Separation

/-!
# When a normal or LogNormal regression has a best answer at a spread

The second half of Theorem 7 of `docs/proofs/ph_one_curve.rst`: at a spread there is a best constant
with best coefficients if and only if the covariates do not separate the rows (`LineNotSeparated`). The
spread is not in that condition. So there is a best at every spread, or at none, and then the
log-likelihood has no top at all (`no_spread_top_if_separated`). For the LogNormal, `lognormal_best_iff` and
`no_lognormal_top_if_separated` say the same of the ages.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

variable {p : ℕ}

/-- What is known starts later than the window. -/
def LineRow.StartsInside (row : LineRow) : Prop :=
  match row.seen with
  | .at _ => True
  | .within a _ => row.l < a

/-- What is known ends sooner than the window. -/
def LineRow.EndsInside (row : LineRow) : Prop :=
  match row.seen with
  | .at y => (y : EReal) < row.r
  | .within _ b => b < row.r

/-- The covariates do not separate the rows: no mix of the 1 and the covariates, but the empty one, is at
least 0 for each row that starts inside its window and at most 0 for each that ends inside. -/
def LineNotSeparated (rows : List (LineRowZ p)) : Prop :=
  ∀ (c : ℝ) (kappa : Fin p → ℝ),
    (∀ r ∈ rows, (r.row.StartsInside → 0 ≤ c + kappa ⬝ᵥ r.z) ∧
      (r.row.EndsInside → c + kappa ⬝ᵥ r.z ≤ 0)) → c = 0 ∧ kappa = 0

lemma LineRow.says_of_inside {row : LineRow} (h : row.StartsInside ∨ row.EndsInside) : row.Says := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => trivial
  | within a b => exact h

lemma LineNotSeparated.fullRank {rows : List (LineRowZ p)} (h : LineNotSeparated rows) :
    LineFullRank rows := by
  intro c kappa h0
  exact h c kappa fun r hr => ⟨fun hs => (h0 r hr (LineRow.says_of_inside (Or.inl hs))).ge,
    fun he => (h0 r hr (LineRow.says_of_inside (Or.inr he))).le⟩

/-! ## The mean of a cut normal law -/

lemma cutMean_neg (a b : EReal) : cutMean (-b) (-a) = -cutMean a b := by
  unfold cutMean
  rw [areaE_neg, areaE_neg, bellE_neg, bellE_neg]
  have e : allArea - areaE a - (allArea - areaE b) = areaE b - areaE a := by ring
  rw [e, show bellE b - bellE a = -(bellE a - bellE b) by ring, neg_div]

lemma sub_cutMean {a : EReal} {b : ℝ} (hab : a < b) :
    b - cutMean a b = first a b / zeroth a b := by
  have h := (zeroth_pos hab).ne'
  have e : areaE (b : EReal) - areaE a = zeroth a b := rfl
  unfold cutMean
  rw [e, bellE_coe, first]
  field_simp; ring

/-- The mean is below the upper end. -/
lemma cutMean_lt {a : EReal} {b : ℝ} (hab : a < b) : cutMean a b < b := by
  have h := sub_cutMean hab
  have := div_pos (first_pos hab) (zeroth_pos hab)
  linarith

/-- It is above the lower end. -/
lemma lt_cutMean {a : ℝ} {b : EReal} (hab : a < b) : a < cutMean a b := by
  have h : -b < ((-a : ℝ) : EReal) := by
    rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff.mpr hab
  have h1 := cutMean_lt h
  rw [EReal.coe_neg, cutMean_neg] at h1
  linarith

/-- Far down it is close to the upper end. -/
lemma sub_cutMean_le {a : EReal} {b : ℝ} (hab : a < b) (hb : b < 0) : b - cutMean a b ≤ -1 / b := by
  have ha := ends_zero (ne_top_of_lt hab)
  have h0 : Tendsto (fun x => zeroth a x + x * first a x) (toEnd a) (𝓝 0) := by
    have h1 : Tendsto (fun x => x * first a x) (toEnd a) (𝓝 0) := by
      induction a with
      | bot =>
        show Tendsto (fun x => x * first ⊥ x) atBot (𝓝 0)
        have h2 := sq_area.add (id_bell _ sq_atBot)
        rw [add_zero] at h2
        refine h2.congr fun x => ?_
        simp only [first, zeroth, areaE_bot, bellE_bot]; ring
      | top => exact absurd rfl (ne_top_of_lt hab)
      | coe a =>
        have h2 : Tendsto (fun x : ℝ => x) (toEnd (a : EReal)) (𝓝 a) :=
          tendsto_id.mono_left nhdsWithin_le_nhds
        simpa using h2.mul ha.2.1
    simpa using ha.1.add h1
  have h2 : 0 ≤ bellE a := by
    induction a with
    | bot => exact le_rfl
    | top => exact le_rfl
    | coe a => exact (bell_pos a).le
  have h := pos_of_rises hab h0
    (fun x => (hasDeriv_zeroth a x).add ((hasDerivAt_id x).mul (hasDeriv_first a x)))
    fun x hx _ => by
      have h3 := first_pos hx
      have e : bell x + (1 * first a x + id x * zeroth a x) = 2 * first a x + bellE a := by
        simp only [first, id]; ring
      rw [e]; linarith
  rw [sub_cutMean hab, show -1 / b = 1 / -b by rw [div_neg, neg_div],
    div_le_div_iff₀ (zeroth_pos hab) (by linarith)]
  have h' : 0 < zeroth a b + b * first a b := h
  linarith

/-- The mean rises with the lower end. -/
lemma cutMean_mono_lower {l a r : EReal} (hla : l ≤ a) (har : a < r) : cutMean l r ≤ cutMean a r := by
  rcases hla.eq_or_lt with rfl | hla
  · exact le_rfl
  induction a with
  | bot => exact absurd hla not_lt_bot
  | top => exact absurd har not_top_lt
  | coe a =>
    have h1 := cutMean_lt hla
    have h2 := lt_cutMean har
    have p1 : 0 < areaE (a : EReal) - areaE l := sub_pos.mpr (areaE_strictMono hla)
    have p2 : 0 < areaE r - areaE (a : EReal) := sub_pos.mpr (areaE_strictMono har)
    have p3 : 0 < areaE r - areaE l := by linarith
    have e1 : cutMean l a * (areaE (a : EReal) - areaE l) = bellE l - bellE (a : EReal) :=
      div_mul_cancel₀ _ p1.ne'
    have e2 : cutMean a r * (areaE r - areaE (a : EReal)) = bellE (a : EReal) - bellE r :=
      div_mul_cancel₀ _ p2.ne'
    have h3 : cutMean l a * (areaE (a : EReal) - areaE l) ≤
        cutMean a r * (areaE (a : EReal) - areaE l) :=
      mul_le_mul_of_nonneg_right (h1.trans h2).le p1.le
    have h4 : cutMean l r = (bellE l - bellE r) / (areaE r - areaE l) := rfl
    rw [h4, div_le_iff₀ p3]
    nlinarith

/-- And with the upper end. -/
lemma cutMean_mono_upper {l b r : EReal} (hlb : l < b) (hbr : b ≤ r) : cutMean l b ≤ cutMean l r := by
  have h := cutMean_mono_lower (EReal.neg_le_neg_iff.mpr hbr) (EReal.neg_lt_neg_iff.mpr hlb)
  rw [cutMean_neg, cutMean_neg] at h
  linarith

/-! ## A row in a window, as the mean goes up -/

lemma std_neg (m sigma : ℝ) (e : EReal) : std (-m) sigma (-e) = -std m sigma e := by
  induction e with
  | bot => simp
  | top => simp
  | coe x =>
    rw [← EReal.coe_neg, std_coe, std_coe, ← EReal.coe_neg]
    congr 1; ring

lemma ends_down {sigma : ℝ} (hs : 0 < sigma) (x : ℝ) :
    Tendsto (fun m : ℝ => (x - m) / sigma) atTop atBot :=
  (tendsto_atBot_add_const_left atTop x tendsto_neg_atTop_atBot).atBot_div_const hs

/-- In a window with the upper end `r` the mean is at last close to `r`. -/
lemma near_end {sigma : ℝ} (hs : 0 < sigma) {l : EReal} {r : ℝ} (hlr : l < r) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ m in atTop, (r - m) / sigma - cutMean (std m sigma l) (std m sigma r) ≤ ε := by
  filter_upwards [(ends_down hs r).eventually_lt_atBot (-1 / ε), eventually_gt_atTop r] with m h1 h2
  have hb : (r - m) / sigma < 0 := div_neg_of_neg_of_pos (by linarith) hs
  refine (sub_cutMean_le (std_strictMono hs hlr) hb).trans ?_
  rw [div_le_iff_of_neg hb]
  rw [lt_div_iff₀ hε] at h1
  linarith

lemma bellE_nonneg (a : EReal) : 0 ≤ bellE a := by
  induction a with
  | bot => exact le_rfl
  | top => exact le_rfl
  | coe a => exact (bell_pos a).le

/-- What is known has the upper end `u`, a number: so its mean `X` is at most that. -/
lemma pull_up_coe {sigma : ℝ} (hs : 0 < sigma) {l r : EReal} {u : ℝ} (hlr : l < r)
    (hur : (u : EReal) ≤ r) {X : ℝ → ℝ} (hX : ∀ m, X m ≤ (u - m) / sigma) :
    (∀ ε, 0 < ε → ∀ᶠ m in atTop, X m - cutMean (std m sigma l) (std m sigma r) ≤ ε) ∧
      (u < r → ∃ δ, 0 < δ ∧ ∀ᶠ m in atTop,
        X m - cutMean (std m sigma l) (std m sigma r) ≤ -δ) := by
  induction r with
  | bot => exact absurd hlr not_lt_bot
  | coe r =>
    have hur' : u ≤ r := EReal.coe_le_coe_iff.mp hur
    constructor
    · intro ε hε
      filter_upwards [near_end hs hlr hε] with m hm
      have h1 := hX m
      have h2 : (u - m) / sigma ≤ (r - m) / sigma := by gcongr
      linarith
    · intro h
      have h3 : 0 < (r - u) / sigma := div_pos (sub_pos.mpr (EReal.coe_lt_coe_iff.mp h)) hs
      refine ⟨(r - u) / sigma / 2, half_pos h3, ?_⟩
      filter_upwards [near_end hs hlr (half_pos h3)] with m hm
      have h1 := hX m
      have h2 : (u - m) / sigma = (r - m) / sigma - (r - u) / sigma := by ring
      linarith
  | top =>
    have key : ∀ᶠ m in atTop, X m - cutMean (std m sigma l) (std m sigma ⊤) ≤ -1 := by
      filter_upwards [(ends_down hs u).eventually_le_atBot (-1)] with m hm
      have h1 := hX m
      have h2 : 0 ≤ cutMean (std m sigma l) (std m sigma ⊤) := by
        have h3 := areaE_strictMono (std_strictMono (m := m) hs hlr)
        refine div_nonneg ?_ (by linarith)
        rw [std_top, bellE_top, sub_zero]; exact bellE_nonneg _
      linarith
    refine ⟨fun ε hε => ?_, fun _ => ⟨1, one_pos, key⟩⟩
    filter_upwards [key] with m hm
    linarith

/-- What is known has no upper end, as its window: the mean of the one is at last close to that of the
other. -/
lemma pull_up_top {sigma : ℝ} (hs : 0 < sigma) {l a : EReal} (hl : l < ⊤) (ha : a < ⊤) {ε : ℝ}
    (hε : 0 < ε) : ∀ᶠ m in atTop,
      cutMean (std m sigma a) (std m sigma ⊤) - cutMean (std m sigma l) (std m sigma ⊤) ≤ ε := by
  have h0 : ∀ m, 0 ≤ cutMean (std m sigma l) (std m sigma ⊤) := fun m => by
    have h3 := areaE_strictMono (std_strictMono (m := m) hs hl)
    refine div_nonneg ?_ (by linarith)
    rw [std_top, bellE_top, sub_zero]; exact bellE_nonneg _
  have h1 : Tendsto (fun m => cutMean (std m sigma a) (std m sigma ⊤)) atTop (𝓝 0) := by
    induction a with
    | bot => simp [cutMean]
    | top => exact absurd ha (lt_irrefl _)
    | coe a =>
      have e := ends_down hs a
      have h2 := (sq_bell _ sq_atBot).2.comp e
      have h3 := (area_atBot.comp e).const_sub allArea
      rw [sub_zero] at h3
      have h4 := h2.div h3 allArea_pos.ne'
      rw [zero_div] at h4
      refine h4.congr fun m => ?_
      simp only [cutMean, std_coe, std_top, bellE_coe, bellE_top, areaE_coe, areaE_top, sub_zero,
        Pi.div_apply, Function.comp]
  filter_upwards [h1.eventually_lt_const hε] with m hm
  linarith [h0 m]

/-- As the mean goes up a row at last pulls up hardly or not, and well down if what is known ends inside
the window. -/
lemma pull_up {row : LineRow} (h : row.Legal) {sigma : ℝ} (hs : 0 < sigma) :
    (∀ ε, 0 < ε → ∀ᶠ m in atTop, row.pull m sigma ≤ ε) ∧
      (row.EndsInside → ∃ δ, 0 < δ ∧ ∀ᶠ m in atTop, row.pull m sigma ≤ -δ) := by
  have hw := LineRow.window h
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  cases seen with
  | «at» y => exact pull_up_coe hs hw h.2 fun m => le_rfl
  | within a b =>
    obtain ⟨h1, h2, h3⟩ : l ≤ a ∧ a < b ∧ b ≤ r := h
    induction b with
    | bot => exact absurd h2 not_lt_bot
    | coe b => exact pull_up_coe hs hw h3 fun m => (cutMean_lt (std_strictMono hs h2)).le
    | top =>
      obtain rfl : r = ⊤ := top_le_iff.mp h3
      exact ⟨fun ε hε => pull_up_top hs hw h2 hε, fun he => absurd he (lt_irrefl _)⟩

/-- As the mean goes down, the other way round. -/
lemma pull_down {row : LineRow} (h : row.Legal) {sigma : ℝ} (hs : 0 < sigma) :
    (∀ ε, 0 < ε → ∀ᶠ m in atBot, -ε ≤ row.pull m sigma) ∧
      (row.StartsInside → ∃ δ, 0 < δ ∧ ∀ᶠ m in atBot, δ ≤ row.pull m sigma) := by
  have hw := LineRow.window h
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  have hw' : -r < -l := EReal.neg_lt_neg_iff.mpr hw
  -- the mirror image
  have mirror : ∀ X : ℝ → ℝ,
      (∀ ε, 0 < ε → ∀ᶠ m in atTop, -X (-m) - cutMean (std m sigma (-r)) (std m sigma (-l)) ≤ ε) →
      ∀ ε, 0 < ε → ∀ᶠ m in atBot, -ε ≤ X m - cutMean (std m sigma l) (std m sigma r) := by
    intro X hX ε hε
    filter_upwards [tendsto_neg_atBot_atTop.eventually (hX ε hε)] with m hm
    rw [neg_neg, std_neg, std_neg, cutMean_neg] at hm
    linarith
  have mirror' : ∀ X : ℝ → ℝ, (∃ δ, 0 < δ ∧
      ∀ᶠ m in atTop, -X (-m) - cutMean (std m sigma (-r)) (std m sigma (-l)) ≤ -δ) →
      ∃ δ, 0 < δ ∧ ∀ᶠ m in atBot, δ ≤ X m - cutMean (std m sigma l) (std m sigma r) := by
    rintro X ⟨δ, hδ, hX⟩
    refine ⟨δ, hδ, ?_⟩
    filter_upwards [tendsto_neg_atBot_atTop.eventually hX] with m hm
    rw [neg_neg, std_neg, std_neg, cutMean_neg] at hm
    linarith
  cases seen with
  | «at» y =>
    have h1 : ((-y : ℝ) : EReal) < -l := by
      rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff.mpr h.1
    have key := pull_up_coe hs hw' h1.le (X := fun m => -((y - -m) / sigma))
      (fun m => le_of_eq (by ring))
    exact ⟨mirror _ key.1, fun _ => mirror' _ (key.2 h1)⟩
  | within a b =>
    obtain ⟨h1, h2, h3⟩ : l ≤ a ∧ a < b ∧ b ≤ r := h
    have flip : ∀ m, -cutMean (std (-m) sigma a) (std (-m) sigma b) =
        cutMean (std m sigma (-b)) (std m sigma (-a)) := by
      intro m
      have e1 := std_neg (-m) sigma a
      have e2 := std_neg (-m) sigma b
      rw [neg_neg] at e1 e2
      rw [e1, e2, cutMean_neg]
    induction a with
    | top => exact absurd h2 not_top_lt
    | coe a =>
      have h4 : ((-a : ℝ) : EReal) ≤ -l := by
        rw [EReal.coe_neg]; exact EReal.neg_le_neg_iff.mpr h1
      have h5 : -b < ((-a : ℝ) : EReal) := by
        rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff.mpr h2
      have key := pull_up_coe hs hw' h4
        (X := fun m => -cutMean (std (-m) sigma (a : EReal)) (std (-m) sigma b))
        (fun m => by
          rw [flip, ← EReal.coe_neg]
          exact (cutMean_lt (std_strictMono hs h5)).le)
      refine ⟨mirror _ key.1, fun hst => mirror' _ (key.2 ?_)⟩
      rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff.mpr hst
    | bot =>
      obtain rfl : l = ⊥ := le_bot_iff.mp h1
      refine ⟨mirror _ fun ε hε => ?_, fun hst => absurd hst (lt_irrefl _)⟩
      have h4 : -b < ⊤ := by rw [← EReal.neg_bot]; exact EReal.neg_lt_neg_iff.mpr h2
      rw [EReal.neg_bot] at hw'
      filter_upwards [pull_up_top hs hw' h4 hε] with m hm
      rw [flip, EReal.neg_bot]; exact hm

/-- A row does not fall on the way in a direction `v` that it allows. -/
lemma line_not_falls {row : LineRow} (h : row.Legal) {sigma : ℝ} (hs : 0 < sigma) {v : ℝ}
    (h1 : row.StartsInside → 0 ≤ v) (h2 : row.EndsInside → v ≤ 0) (m : ℝ) :
    row.logLik m sigma ≤ row.logLik (m + v) sigma := by
  have d := (hasDeriv_lineRow h hs).1
  have hw := LineRow.window h
  have hn : 0 < row.n := h.1
  have hc : 0 < row.n / sigma := div_pos hn hs
  have diff : Differentiable ℝ (fun m => row.logLik m sigma) := fun m => (d m).differentiableAt
  rcases lt_trichotomy v 0 with hv | rfl | hv
  · -- what is known starts with the window
    have hst : ¬row.StartsInside := fun hc => absurd (h1 hc) (not_le.mpr hv)
    refine antitone_of_deriv_nonpos diff (fun t => ?_) (by linarith)
    rw [(d t).deriv]
    refine mul_nonpos_of_nonneg_of_nonpos hc.le ?_
    obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨-, h⟩ := h
    cases seen with
    | «at» y => exact absurd trivial hst
    | within a b =>
      obtain ⟨h3, h4, h5⟩ : l ≤ a ∧ a < b ∧ b ≤ r := h
      obtain rfl : l = a := le_antisymm h3 (not_lt.mp hst)
      exact sub_nonpos.mpr (cutMean_mono_upper (std_strictMono hs h4) ((std_strictMono hs).monotone h5))
  · simp
  · -- it ends with the window
    have hen : ¬row.EndsInside := fun hc => absurd (h2 hc) (not_le.mpr hv)
    refine monotone_of_deriv_nonneg diff (fun t => ?_) (by linarith)
    rw [(d t).deriv]
    refine mul_nonneg hc.le ?_
    obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨-, h⟩ := h
    cases seen with
    | «at» y =>
      obtain rfl : (y : EReal) = r := le_antisymm h.2 (not_lt.mp hen)
      exact sub_nonneg.mpr (cutMean_lt (std_strictMono hs hw)).le
    | within a b =>
      obtain ⟨h3, h4, h5⟩ : l ≤ a ∧ a < b ∧ b ≤ r := h
      obtain rfl : b = r := le_antisymm h5 (not_lt.mp hen)
      exact sub_nonneg.mpr (cutMean_mono_lower ((std_strictMono hs).monotone h3) (std_strictMono hs h4))

/-! ## The sample -/

/-- The slope of a row on the line `t ↦ t * v`. -/
noncomputable def LineRow.along (sigma v t : ℝ) (row : LineRow) : ℝ :=
  row.n / sigma * row.pull (v * t) sigma * v

/-- Far out on the line no row pulls on by much, and one that is against it pulls back. -/
lemma along_far {row : LineRow} (h : row.Legal) {sigma : ℝ} (hs : 0 < sigma) (v : ℝ) :
    (∀ ε, 0 < ε → ∀ᶠ t in atTop, row.along sigma v t ≤ ε) ∧
      ((row.StartsInside ∧ v < 0 ∨ row.EndsInside ∧ 0 < v) →
        ∃ δ, 0 < δ ∧ ∀ᶠ t in atTop, row.along sigma v t ≤ -δ) := by
  have hc : 0 < row.n / sigma := div_pos h.1 hs
  rcases lt_trichotomy v 0 with hv | rfl | hv
  · have hk : 0 < row.n / sigma * -v := mul_pos hc (by linarith)
    have ht : Tendsto (fun t : ℝ => v * t) atTop atBot := tendsto_id.const_mul_atTop_of_neg hv
    have e : ∀ t, row.along sigma v t = -(row.n / sigma * -v * row.pull (v * t) sigma) := fun t => by
      unfold LineRow.along; ring
    constructor
    · intro ε hε
      filter_upwards [ht.eventually ((pull_down h hs).1 _ (div_pos hε hk))] with t h1
      have h2 := mul_le_mul_of_nonneg_left h1 hk.le
      rw [mul_neg, mul_div_cancel₀ _ hk.ne'] at h2
      rw [e]; linarith
    · intro hbad
      obtain ⟨δ, hδ, h1⟩ := (pull_down h hs).2 (hbad.resolve_right fun h => by linarith [h.2]).1
      refine ⟨row.n / sigma * -v * δ, mul_pos hk hδ, ?_⟩
      filter_upwards [ht.eventually h1] with t h2
      rw [e]; linarith [mul_le_mul_of_nonneg_left h2 hk.le]
  · constructor
    · intro ε hε
      exact Eventually.of_forall fun t => by simp [LineRow.along, hε.le]
    · rintro (h | h) <;> exact absurd h.2 (lt_irrefl _)
  · have hk : 0 < row.n / sigma * v := mul_pos hc hv
    have ht : Tendsto (fun t : ℝ => v * t) atTop atTop := tendsto_id.const_mul_atTop hv
    have e : ∀ t, row.along sigma v t = row.n / sigma * v * row.pull (v * t) sigma := fun t => by
      unfold LineRow.along; ring
    constructor
    · intro ε hε
      filter_upwards [ht.eventually ((pull_up h hs).1 _ (div_pos hε hk))] with t h1
      have h2 := mul_le_mul_of_nonneg_left h1 hk.le
      rw [mul_div_cancel₀ _ hk.ne'] at h2
      rw [e]; linarith
    · intro hbad
      obtain ⟨δ, hδ, h1⟩ := (pull_up h hs).2 (hbad.resolve_left fun h => by linarith [h.2]).1
      refine ⟨row.n / sigma * v * δ, mul_pos hk hδ, ?_⟩
      filter_upwards [ht.eventually h1] with t h2
      rw [e]; linarith [mul_le_mul_of_nonneg_left h2 hk.le]

/-- So does the sum of them. -/
lemma sum_far {rows : List (LineRowZ p)} {F : LineRowZ p → ℝ → ℝ}
    (hg : ∀ r ∈ rows, ∀ ε, 0 < ε → ∀ᶠ t in atTop, F r t ≤ ε)
    (hb : ∃ r ∈ rows, ∃ δ, 0 < δ ∧ ∀ᶠ t in atTop, F r t ≤ -δ) :
    ∃ δ, 0 < δ ∧ ∀ᶠ t in atTop, (rows.map fun r => F r t).sum ≤ -δ := by
  have small : ∀ l : List (LineRowZ p), (∀ r ∈ l, ∀ ε, 0 < ε → ∀ᶠ t in atTop, F r t ≤ ε) →
      ∀ ε, 0 < ε → ∀ᶠ t in atTop, (l.map fun r => F r t).sum ≤ ε := by
    intro l
    induction l with
    | nil => intro _ ε hε; exact Eventually.of_forall fun t => by simp [hε.le]
    | cons r l ih =>
      intro hl ε hε
      filter_upwards [hl r List.mem_cons_self _ (half_pos hε),
        ih (fun r hr => hl r (List.mem_cons_of_mem _ hr)) _ (half_pos hε)] with t h1 h2
      simp only [List.map_cons, List.sum_cons]; linarith
  induction rows with
  | nil => obtain ⟨r, hr, -⟩ := hb; exact absurd hr List.not_mem_nil
  | cons r rows ih =>
    obtain ⟨r', hr', δ, hδ, h1⟩ := hb
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hr' with rfl | hr'
    · refine ⟨δ / 2, half_pos hδ, ?_⟩
      filter_upwards [h1, small rows (fun r hr => hg r (List.mem_cons_of_mem _ hr)) _
        (half_pos hδ)] with t h2 h3
      linarith
    · obtain ⟨δ', hδ', h2⟩ := ih (fun r hr => hg r (List.mem_cons_of_mem _ hr)) ⟨r', hr', δ, hδ, h1⟩
      refine ⟨δ' / 2, half_pos hδ', ?_⟩
      filter_upwards [h2, hg r List.mem_cons_self _ (half_pos hδ')] with t h3 h4
      linarith

lemma lineLik_line {rows : List (LineRowZ p)} (h : ∀ r ∈ rows, r.row.Legal) {sigma : ℝ}
    (hs : 0 < sigma) (d : ℝ × (Fin p → ℝ)) (t : ℝ) :
    HasDerivAt (fun t : ℝ => lineLik rows sigma (t • d))
      (rows.map fun r => r.row.along sigma (d.1 + d.2 ⬝ᵥ r.z) t).sum t := by
  have e : ∀ (t : ℝ) (z : Fin p → ℝ), (t • d).1 + (t • d).2 ⬝ᵥ z = (d.1 + d.2 ⬝ᵥ z) * t := by
    intro t z
    simp only [Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul]; ring
  simp only [lineLik, e]
  induction rows with
  | nil => simpa using hasDerivAt_const t (0:ℝ)
  | cons r rows ih =>
    simp only [List.map_cons, List.sum_cons]
    refine HasDerivAt.add ?_ (ih fun r hr => h r (List.mem_cons_of_mem _ hr))
    have h1 : HasDerivAt (fun t : ℝ => (d.1 + d.2 ⬝ᵥ r.z) * t) (d.1 + d.2 ⬝ᵥ r.z) t := by
      simpa using (hasDerivAt_id t).const_mul (d.1 + d.2 ⬝ᵥ r.z)
    exact ((hasDeriv_lineRow (h r List.mem_cons_self) hs).1 _).comp t h1

/-- **Theorem 7, when there is a best.** Legal rows of any kind in any windows, covariates of full rank.
At a spread there is a best constant with best coefficients if and only if the covariates do not separate
the rows. The spread is not in the condition. -/
theorem normal_best_iff {rows : List (LineRowZ p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hf : LineFullRank rows) {sigma : ℝ} (hs : 0 < sigma) :
    sigma ∈ bestSpreads (lineLik rows) ↔ LineNotSeparated rows := by
  have hc := strictConcave_lineLik h hf hs
  constructor
  · rintro ⟨-, k, hk⟩ c kappa hdir
    by_contra hne
    have h1 : lineLik rows sigma k ≤ lineLik rows sigma (k + (c, kappa)) := by
      refine List.sum_le_sum fun r hrr => ?_
      have e : (k + (c, kappa)).1 + (k + (c, kappa)).2 ⬝ᵥ r.z =
          (k.1 + k.2 ⬝ᵥ r.z) + (c + kappa ⬝ᵥ r.z) := by
        simp only [Prod.fst_add, Prod.snd_add, add_dotProduct]; ring
      rw [e]
      exact line_not_falls (h r hrr) hs (hdir r hrr).1 (hdir r hrr).2 _
    have hk' : Highest (lineLik rows sigma) univ k := ⟨mem_univ _, fun k' _ => hk k'⟩
    have h2 := hk'.lt hc (mem_univ (k + (c, kappa))) (fun he => ?_)
    · exact absurd h1 (not_le.mpr h2)
    · have h3 : (c, kappa) = (0 : ℝ × (Fin p → ℝ)) := by simpa using he
      exact hne ⟨congrArg Prod.fst h3, congrArg Prod.snd h3⟩
  · intro hsep
    have hcont : Continuous (lineLik rows sigma) := by
      rw [continuous_iff_continuousAt]
      intro k
      have h1 := (continuousOn_lineLik h).continuousAt ((isOpen_Ioi.prod isOpen_univ).mem_nhds
        (⟨hs, mem_univ k⟩ : (sigma, k) ∈ Ioi (0:ℝ) ×ˢ univ))
      exact ContinuousAt.comp (g := fun q : ℝ × (ℝ × (Fin p → ℝ)) => lineLik rows q.1 q.2)
        (f := fun k => (sigma, k)) (x := k) h1 (by fun_prop)
    obtain ⟨k, -, hk⟩ := exists_highest_of_lines hc.concaveOn hcont fun d hd => by
      have hex : ∃ r ∈ rows, (r.row.StartsInside ∧ d.1 + d.2 ⬝ᵥ r.z < 0) ∨
          (r.row.EndsInside ∧ 0 < d.1 + d.2 ⬝ᵥ r.z) := by
        by_contra hcon
        push Not at hcon
        obtain ⟨h1, h2⟩ := hsep d.1 d.2 fun r hrr => hcon r hrr
        exact hd (Prod.ext h1 h2)
      obtain ⟨r, hrr, hbad⟩ := hex
      obtain ⟨δ, hδ, hfar⟩ := sum_far
        (F := fun r t => r.row.along sigma (d.1 + d.2 ⬝ᵥ r.z) t)
        (fun r hr => (along_far (h r hr) hs _).1) ⟨r, hrr, (along_far (h r hrr) hs _).2 hbad⟩
      -- from there on it falls at a rate of at least `δ`
      obtain ⟨T, hT⟩ := eventually_atTop.mp hfar
      set S := max T 1 with hS
      have hS0 : 0 < S := lt_of_lt_of_le one_pos (le_max_right _ _)
      have hd' := fun t => lineLik_line h hs d t
      have fall : ∀ t, S < t → lineLik rows sigma (t • d) ≤ lineLik rows sigma (S • d) - δ * (t - S) := by
        intro t ht
        obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => lineLik rows sigma (t • d)) _ ht
          (fun x _ => (hd' x).continuousAt.continuousWithinAt) (fun x _ => hd' x)
        have h1 := hT x ((le_max_left _ _).trans hx.1.le)
        rw [e, div_le_iff₀ (by linarith)] at h1
        linarith
      obtain ⟨t, ht, htS⟩ : ∃ t, lineLik rows sigma (S • d) - δ * (t - S) < lineLik rows sigma 0 ∧
          S < t := by
        refine ⟨S + (|lineLik rows sigma (S • d) - lineLik rows sigma 0| + 1) / δ, ?_, ?_⟩
        · rw [add_sub_cancel_left, mul_div_cancel₀ _ hδ.ne']
          linarith [le_abs_self (lineLik rows sigma (S • d) - lineLik rows sigma 0)]
        · have : 0 < (|lineLik rows sigma (S • d) - lineLik rows sigma 0| + 1) / δ := by positivity
          linarith
      exact ⟨t, hS0.trans htS, (fall t htS).trans_lt ht⟩
    exact ⟨hs, k, fun k' => hk k' (mem_univ _)⟩

/-- If the covariates do not separate the rows there is a best at every spread. -/
theorem normal_best_at_every_spread {rows : List (LineRowZ p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hsep : LineNotSeparated rows) : bestSpreads (lineLik rows) = Ioi 0 := by
  ext sigma
  exact ⟨fun hs => hs.1, fun hs => (normal_best_iff h hsep.fullRank hs).mpr hsep⟩

/-- If they do there is a best at no spread, and no top at all. -/
theorem no_spread_top_if_separated {rows : List (LineRowZ p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hf : LineFullRank rows) (hsep : ¬LineNotSeparated rows) :
    bestSpreads (lineLik rows) = ∅ ∧ ∀ (sigma : ℝ) (k : ℝ × (Fin p → ℝ)), 0 < sigma →
      ¬∀ᶠ q : ℝ × (ℝ × (Fin p → ℝ)) in 𝓝 (sigma, k), lineLik rows q.1 q.2 ≤ lineLik rows sigma k := by
  have none : ∀ sigma, sigma ∉ bestSpreads (lineLik rows) := fun sigma hsig =>
    hsep ((normal_best_iff h hf hsig.1).mp hsig)
  refine ⟨eq_empty_of_forall_notMem none, fun sigma k hs hev => none sigma ⟨hs, k, fun k' => ?_⟩⟩
  refine IsMaxOn.of_isLocalMaxOn_of_concaveOn (mem_univ k) ?_
    (strictConcave_lineLik h hf hs).concaveOn (mem_univ k')
  refine Filter.Eventually.filter_mono nhdsWithin_le_nhds ?_
  have hc : ContinuousAt (fun k : ℝ × (Fin p → ℝ) => (sigma, k)) k := by fun_prop
  exact hc.tendsto.eventually hev

/-! ## The same for the LogNormal -/

/-- A row starts inside its window on the log scale exactly if it does, and ends inside exactly if it does. -/
lemma Row.onLog_inside {row : Row} (h : row.Legal) :
    (row.onLog.StartsInside ↔ row.StartsInside) ∧ (row.onLog.EndsInside ↔ row.EndsInside) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  have iff : ∀ x y : ℝ, 0 ≤ x → x ≤ y → (logEnd x < logEnd y ↔ x < y) := fun x y hx hxy =>
    ⟨fun h => lt_of_le_of_ne hxy fun he => by rw [he] at h; exact lt_irrefl _ h, logEnd_lt hx⟩
  have iff' : ∀ (x : ℝ) (y : WithTop ℝ), 0 ≤ x → (x : WithTop ℝ) ≤ y →
      (logEnd x < logEndTop y ↔ (x : WithTop ℝ) < y) := fun x y hx hxy =>
    ⟨fun h => lt_of_le_of_ne hxy fun he => by rw [← he] at h; exact lt_irrefl _ h, logEndTop_lt hx⟩
  cases seen with
  | failedAt x =>
    refine ⟨⟨fun _ => h.1, fun _ => trivial⟩, ?_⟩
    have hx : 0 < x := lt_of_le_of_lt hl h.1
    show ((log x : ℝ) : EReal) < logEndTop r ↔ (x : WithTop ℝ) < r
    rw [← logEnd_coe hx]; exact iff' x r hx.le h.2
  | running x => exact ⟨iff l x hl h.1, by show logEndTop r < logEndTop r ↔ False; simp⟩
  | failedBy x =>
    exact ⟨by show logEnd l < logEnd l ↔ False; simp, iff' x r (hl.trans h.1.le) h.2⟩
  | failedBetween a b =>
    exact ⟨iff l a hl h.1, iff' b r ((hl.trans h.1).trans h.2.1.le) h.2.2⟩

/-- The condition is that of the Weibull at a held shape (`Separation.lean`), on the ages as they are. -/
lemma onLog_notSeparated {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) :
    LineNotSeparated (rows.map fun r => (⟨r.row.onLog, r.z⟩ : LineRowZ p)) ↔ NotSeparated rows := by
  have neg : ∀ (c : ℝ) (kappa z : Fin p → ℝ), -c + -kappa ⬝ᵥ z = -(c + kappa ⬝ᵥ z) := fun c kappa z => by
    rw [neg_dotProduct]; ring
  constructor
  · intro hs c kappa hd
    have h1 := hs (-c) (-kappa) fun r hr => by
      obtain ⟨r', hr', rfl⟩ := List.mem_map.mp hr
      have hi := Row.onLog_inside (h r' hr')
      have hd' := hd r' hr'
      simp only [neg]
      exact ⟨fun h1 => by linarith [hd'.1 (hi.1.mp h1)], fun h1 => by linarith [hd'.2 (hi.2.mp h1)]⟩
    exact ⟨neg_eq_zero.mp h1.1, neg_eq_zero.mp h1.2⟩
  · intro hs c kappa hd
    have h1 := hs (-c) (-kappa) fun r hr => by
      have hi := Row.onLog_inside (h r hr)
      have hd' := hd ⟨r.row.onLog, r.z⟩ (List.mem_map.mpr ⟨r, hr, rfl⟩)
      rw [neg]
      exact ⟨fun h1 => by linarith [hd'.1 (hi.1.mpr h1)], fun h1 => by linarith [hd'.2 (hi.2.mpr h1)]⟩
    exact ⟨neg_eq_zero.mp h1.1, neg_eq_zero.mp h1.2⟩

lemma lognormal_bestSpreads (rows : List (PHRow p)) : bestSpreads (lognormalLik rows) =
    bestSpreads (lineLik (rows.map fun r => (⟨r.row.onLog, r.z⟩ : LineRowZ p))) := by
  ext sigma
  simp only [bestSpreads, lognormalLik_eq, mem_ofPred_eq, sub_le_sub_iff_right]

/-- **A LogNormal regression has a best constant with best coefficients at a spread** if and only if the
covariates do not separate the rows. -/
theorem lognormal_best_iff {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hf : ∀ (c : ℝ) (kappa : Fin p → ℝ), (∀ r ∈ rows, r.row.Says → c + kappa ⬝ᵥ r.z = 0) →
      c = 0 ∧ kappa = 0) {sigma : ℝ} (hs : 0 < sigma) :
    sigma ∈ bestSpreads (lognormalLik rows) ↔ NotSeparated rows := by
  obtain ⟨hL, hF⟩ := onLog_fullRank h hf
  rw [lognormal_bestSpreads, normal_best_iff hL hF hs, onLog_notSeparated h]

/-- If they do there is a best at no spread, and no top at all. -/
theorem no_lognormal_top_if_separated {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hf : ∀ (c : ℝ) (kappa : Fin p → ℝ), (∀ r ∈ rows, r.row.Says → c + kappa ⬝ᵥ r.z = 0) →
      c = 0 ∧ kappa = 0) (hsep : ¬NotSeparated rows) :
    bestSpreads (lognormalLik rows) = ∅ ∧ ∀ (sigma : ℝ) (k : ℝ × (Fin p → ℝ)), 0 < sigma →
      ¬∀ᶠ q : ℝ × (ℝ × (Fin p → ℝ)) in 𝓝 (sigma, k),
        lognormalLik rows q.1 q.2 ≤ lognormalLik rows sigma k := by
  obtain ⟨hL, hF⟩ := onLog_fullRank h hf
  obtain ⟨h1, h2⟩ := no_spread_top_if_separated hL hF fun hn => hsep ((onLog_notSeparated h).mp hn)
  refine ⟨by rw [lognormal_bestSpreads]; exact h1, fun sigma k hs hev => h2 sigma k hs ?_⟩
  filter_upwards [hev] with q hq
  rw [lognormalLik_eq, lognormalLik_eq] at hq
  linarith

end Surpyval

#print axioms Surpyval.normal_best_iff
#print axioms Surpyval.normal_best_at_every_spread
#print axioms Surpyval.no_spread_top_if_separated
#print axioms Surpyval.lognormal_best_iff
#print axioms Surpyval.no_lognormal_top_if_separated
