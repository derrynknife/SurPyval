import SurpyvalProofs.OffsetRows

/-!
# A Weibull with an offset: what a row adds, by its hazards, and where that tends to

Tools for `OffsetBest.lean` and `OffsetAnyShape.lean`. For rows without the end of a window, `OffsetRow.value g D` is what a row adds
for a law with the log hazard `g` and the hazard `D` summed up since the unit entered (`offset_value`, `exponential_value`,
`gumbel_value`). It moves continuously with both (`value_tendsto`). The Weibull is written by its log hazard at one held age `m`,
`hazAt m`, and its shape over the time from the offset to `m`. If both tend to a limit, the second above 0, the log-likelihood tends to
that of a Weibull with an offset where the offset has a limit before `m` (`inside`), and to that of a Gumbel where the offset runs off
to minus infinity (`gumbel_limit`).
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## What a row adds -/

/-- What `H` is at the start of a window: `0` for one from the start. -/
def entryHaz (H : ℝ → ℝ) : WithBot ℝ → ℝ
  | ⊥ => 0
  | (p : ℝ) => H p

/-- The hazard summed up from the entry `l` to `t`. -/
def since (H : ℝ → ℝ) (l : WithBot ℝ) (t : ℝ) : ℝ := H t - entryHaz H l

/-- What a row without the end of a window adds, for the log hazard `g` and the hazard `D` summed up since the entry. -/
noncomputable def OffsetRow.value (g D : ℝ → ℝ) (row : OffsetRow) : ℝ :=
  row.n * match row.seen with
    | .failedAt x => g x - D x
    | .running x => -D x
    | .failedBy x => log (1 - exp (-D x))
    | .failedBetween a b => log (exp (-D a) - exp (-D b))

lemma logLik_hazard {row : OffsetRow} {L : Lifetime} {g H : ℝ → ℝ} (hr : row.r = ⊤) (hs : ∀ t, L.sf t = exp (-H t))
    (hd : ∀ x, row.seen = .failedAt x → L.df x = exp (g x) * exp (-H x))
    (h1 : ∀ x, row.seen = .failedBy x → 0 < since H row.l x)
    (h2 : ∀ a b, row.seen = .failedBetween a b → H a < H b) : row.logLik L = row.value g (since H row.l) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : r = ⊤ := hr
  have hp : L.past l = exp (-entryHaz H l) := by
    induction l with
    | bot => simp [Lifetime.past, entryHaz]
    | coe l => exact hs l
  have hw : log (OffsetRow.windowChance L ⟨seen, l, ⊤, n⟩) = -entryHaz H l := by
    unfold OffsetRow.windowChance
    simp only [Lifetime.beyond, sub_zero]
    rw [hp, log_exp]
  unfold OffsetRow.logLik OffsetRow.value
  rw [hw]
  congr 1
  cases seen with
  | failedAt x =>
    simp only [OffsetRow.seenChance, since]
    rw [hd x rfl, ← exp_add, log_exp]; ring
  | running x =>
    simp only [OffsetRow.seenChance, since, Lifetime.beyond, sub_zero]
    rw [hs, log_exp]; ring
  | failedBy x =>
    have h1 : 0 < since H l x := h1 x rfl
    have hpos : 0 < 1 - exp (-since H l x) := by
      have : exp (-since H l x) < 1 := by rw [exp_lt_one_iff]; linarith
      linarith
    have e : exp (-entryHaz H l) - exp (-H x) = exp (-entryHaz H l) * (1 - exp (-since H l x)) := by
      rw [mul_sub, mul_one, ← exp_add, since]; ring_nf
    simp only [OffsetRow.seenChance]
    rw [hp, hs, e, log_mul (exp_ne_zero _) hpos.ne', log_exp]; ring
  | failedBetween a b =>
    have h2 : H a < H b := h2 a b rfl
    have hpos : 0 < exp (-since H l a) - exp (-since H l b) := by
      have : exp (-since H l b) < exp (-since H l a) := exp_lt_exp.mpr (by unfold since; linarith)
      linarith
    have e : exp (-H a) - exp (-H b) = exp (-entryHaz H l) * (exp (-since H l a) - exp (-since H l b)) := by
      rw [mul_sub, ← exp_add, ← exp_add, since, since]; ring_nf
    simp only [OffsetRow.seenChance]
    rw [hs, hs, e, log_mul (exp_ne_zero _) hpos.ne', log_exp]; ring

/-- What a row adds moves continuously with the hazards. -/
lemma value_tendsto {X : Type*} {F : Filter X} {row : OffsetRow} {g D : X → ℝ → ℝ} {g0 D0 : ℝ → ℝ}
    (hg : ∀ x, row.seen = .failedAt x → Tendsto (fun p => g p x) F (𝓝 (g0 x)))
    (hD : ∀ t, Tendsto (fun p => D p t) F (𝓝 (D0 t)))
    (h1 : ∀ x, row.seen = .failedBy x → 0 < D0 x)
    (h2 : ∀ a b, row.seen = .failedBetween a b → D0 a < D0 b) :
    Tendsto (fun p => row.value (g p) (D p)) F (𝓝 (row.value g0 D0)) := by
  obtain ⟨seen, l, r, n⟩ := row
  unfold OffsetRow.value
  refine Tendsto.const_mul n ?_
  cases seen with
  | failedAt x => exact (hg x rfl).sub (hD x)
  | running x => exact (hD x).neg
  | failedBy x =>
    refine Tendsto.log (tendsto_const_nhds.sub (hD x).neg.rexp) ?_
    have : exp (-D0 x) < 1 := by rw [exp_lt_one_iff]; linarith [h1 x rfl]
    linarith
  | failedBetween a b =>
    refine Tendsto.log ((hD a).neg.rexp.sub (hD b).neg.rexp) ?_
    have : exp (-D0 b) < exp (-D0 a) := exp_lt_exp.mpr (by linarith [h2 a b rfl])
    linarith

lemma since_tendsto {X : Type*} {F : Filter X} {H : X → ℝ → ℝ} {H0 : ℝ → ℝ} (h : ∀ t, Tendsto (fun p => H p t) F (𝓝 (H0 t)))
    (l : WithBot ℝ) (t : ℝ) : Tendsto (fun p => since (H p) l t) F (𝓝 (since H0 l t)) := by
  unfold since
  refine (h t).sub ?_
  induction l with
  | bot => exact tendsto_const_nhds
  | coe l => exact h l

/-! ## The three laws -/

/-- The hazard of the Weibull with an offset, summed up to the age `t`. -/
noncomputable def offsetCum (gamma alpha beta t : ℝ) : ℝ := (max (t - gamma) 0 / alpha) ^ beta

/-- The log of its hazard at the age `t`. -/
noncomputable def hazAt (t gamma alpha beta : ℝ) : ℝ := log (beta / alpha * ((t - gamma) / alpha) ^ (beta - 1))

lemma offsetCum_nonneg {gamma alpha beta : ℝ} (ha : 0 < alpha) (t : ℝ) : 0 ≤ offsetCum gamma alpha beta t :=
  rpow_nonneg (div_nonneg (le_max_right _ _) ha.le) _

lemma offsetCum_before {gamma alpha beta t : ℝ} (hb : 0 < beta) (h : t ≤ gamma) : offsetCum gamma alpha beta t = 0 := by
  unfold offsetCum; rw [max_eq_right (by linarith), zero_div, zero_rpow hb.ne']

lemma offsetCum_lt {gamma alpha beta s t : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hst : s < t) (ht : gamma < t) :
    offsetCum gamma alpha beta s < offsetCum gamma alpha beta t := by
  unfold offsetCum
  apply rpow_lt_rpow (div_nonneg (le_max_right _ _) ha.le) _ hb
  gcongr
  exact lt_max_of_lt_left (max_lt (by linarith) (by linarith))

lemma offsetCum_le {gamma alpha beta s t : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hst : s ≤ t) :
    offsetCum gamma alpha beta s ≤ offsetCum gamma alpha beta t := by
  unfold offsetCum
  have := le_max_right (s - gamma) 0
  gcongr

lemma since_pos {gamma alpha beta t : ℝ} {l : WithBot ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hl : l < t) (ht : gamma < t) :
    0 < since (offsetCum gamma alpha beta) l t := by
  unfold since
  induction l with
  | bot =>
    simp only [entryHaz, sub_zero]
    have := offsetCum_lt ha hb ht ht (beta := beta)
    rwa [offsetCum_before hb le_rfl] at this
  | coe l => exact sub_pos.mpr (offsetCum_lt ha hb (WithBot.coe_lt_coe.mp hl) ht)

lemma since_nonneg {gamma alpha beta t : ℝ} {l : WithBot ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hl : l ≤ t) :
    0 ≤ since (offsetCum gamma alpha beta) l t := by
  unfold since
  induction l with
  | bot => simpa [entryHaz] using offsetCum_nonneg ha t
  | coe l => exact sub_nonneg.mpr (offsetCum_le ha hb (WithBot.coe_le_coe.mp hl))

section Laws

variable {row : OffsetRow} (h : row.Legal) (hr : row.r = ⊤)
include h hr

/-- What a row adds for a Weibull with an offset below the age at which its unit is known to have failed. -/
lemma offset_value {gamma alpha beta : ℝ} (hg : row.After gamma) (ha : 0 < alpha) (hb : 0 < beta) :
    row.logLik (offsetWeibull gamma alpha beta) =
      row.value (fun t => hazAt t gamma alpha beta) (since (offsetCum gamma alpha beta) row.l) := by
  obtain ⟨seen, l, r, n⟩ := row
  refine logLik_hazard hr (fun t => ?_) ?_ ?_ ?_
  · rw [sf_less hb]; rfl
  · rintro x hx
    obtain rfl : seen = .failedAt x := hx
    have hx : gamma < x := WithTop.coe_lt_coe.mp hg
    have hp : 0 < (x - gamma) / alpha := div_pos (by linarith) ha
    simp only [offsetWeibull, not_le.mpr hx, ite_false, dens, hazAt, offsetCum]
    rw [exp_log (by positivity), max_eq_left (by linarith)]
  · rintro x hx
    obtain rfl : seen = .failedBy x := hx
    exact since_pos ha hb h.2.1 (WithTop.coe_lt_coe.mp hg)
  · rintro a b hx
    obtain rfl : seen = .failedBetween a b := hx
    exact offsetCum_lt ha hb h.2.2.1 (WithTop.coe_lt_coe.mp hg)

/-- The same for an Exponential. -/
lemma exponential_value {gamma rate : ℝ} (hg : row.After gamma) (hρ : 0 < rate) :
    row.logLik (offsetExponential gamma rate) =
      row.value (fun _ => log rate) (since (fun t => rate * max (t - gamma) 0) row.l) := by
  obtain ⟨seen, l, r, n⟩ := row
  have up : ∀ {s t : ℝ}, s < t → gamma < t → max (s - gamma) 0 < max (t - gamma) 0 := fun hs ht =>
    lt_max_of_lt_left (max_lt (by linarith) (by linarith))
  refine logLik_hazard hr (fun t => ?_) ?_ ?_ ?_
  · simp only [offsetExponential]
    split_ifs with ht
    · rw [max_eq_right (by linarith)]; simp
    · rw [max_eq_left (by linarith)]
  · rintro x hx
    obtain rfl : seen = .failedAt x := hx
    have hx : gamma < x := WithTop.coe_lt_coe.mp hg
    simp only [offsetExponential, not_lt.mpr hx.le, ite_false]
    rw [exp_log hρ, max_eq_left (by linarith)]
  · rintro x hx
    obtain rfl : seen = .failedBy x := hx
    have hx : gamma < x := WithTop.coe_lt_coe.mp hg
    simp only [since]
    induction l with
    | bot =>
      simp only [entryHaz, sub_zero]
      exact mul_pos hρ (lt_max_of_lt_left (by linarith))
    | coe l => exact sub_pos.mpr (mul_lt_mul_of_pos_left (up (WithBot.coe_lt_coe.mp h.2.1) hx) hρ)
  · rintro a b hx
    obtain rfl : seen = .failedBetween a b := hx
    exact mul_lt_mul_of_pos_left (up h.2.2.1 (WithTop.coe_lt_coe.mp hg)) hρ

/-- The same for a Gumbel. -/
lemma gumbel_value {mu sigma : ℝ} (hs : 0 < sigma) :
    row.logLik (gumbel mu sigma) =
      row.value (fun t => (t - mu) / sigma - log sigma) (since (fun t => exp ((t - mu) / sigma)) row.l) := by
  obtain ⟨seen, l, r, n⟩ := row
  refine logLik_hazard hr (fun t => rfl) ?_ ?_ ?_
  · rintro x hx
    simp only [gumbel]
    rw [exp_sub, exp_log hs]; ring
  · rintro x hx
    obtain rfl : seen = .failedBy x := hx
    simp only [since]
    induction l with
    | bot => simpa [entryHaz] using exp_pos _
    | coe l =>
      refine sub_pos.mpr (exp_lt_exp.mpr ?_)
      have := WithBot.coe_lt_coe.mp h.2.1
      gcongr
  · rintro a b hx
    obtain rfl : seen = .failedBetween a b := hx
    have := h.2.2.1
    refine exp_lt_exp.mpr ?_
    gcongr

/-- With the shape 1 the Weibull is the Exponential. -/
lemma exponential_is_weibull {gamma rate : ℝ} (hg : row.After gamma) (hρ : 0 < rate) :
    row.logLik (offsetExponential gamma rate) = row.logLik (offsetWeibull gamma (1 / rate) 1) := by
  rw [exponential_value h hr hg hρ, offset_value h hr hg (by positivity) one_pos]
  congr 1
  · funext t; simp [hazAt]
  · congr 1; funext t; simp [offsetCum]; ring

end Laws

/-! ## The Weibull by its hazard at one age -/

section Pivot

variable {m gamma alpha beta : ℝ} (hm : gamma < m) (ha : 0 < alpha) (hb : 0 < beta)
include hm ha hb

lemma offsetCum_pivot (t : ℝ) : offsetCum gamma alpha beta t =
    exp (hazAt m gamma alpha beta) * ((m - gamma) / beta) * (max (t - gamma) 0 / (m - gamma)) ^ beta := by
  have hw : 0 < m - gamma := by linarith
  have hq : 0 ≤ max (t - gamma) 0 / (m - gamma) := div_nonneg (le_max_right _ _) hw.le
  have hp : 0 < (m - gamma) / alpha := by positivity
  have e : max (t - gamma) 0 / alpha = max (t - gamma) 0 / (m - gamma) * ((m - gamma) / alpha) := by field_simp
  unfold offsetCum hazAt
  rw [exp_log (by positivity), e, mul_rpow hq hp.le,
    show ((m - gamma) / alpha) ^ beta = ((m - gamma) / alpha) ^ (beta - 1) * ((m - gamma) / alpha) by
      rw [← rpow_add_one hp.ne']; ring_nf]
  field_simp

lemma haz_pivot {t : ℝ} (ht : gamma < t) : hazAt t gamma alpha beta =
    hazAt m gamma alpha beta + (beta - 1) * log ((t - gamma) / (m - gamma)) := by
  have hw : 0 < m - gamma := by linarith
  have hw' : 0 < t - gamma := by linarith
  have hp : 0 < (m - gamma) / alpha := by positivity
  have hp' : 0 < (t - gamma) / alpha := by positivity
  unfold hazAt
  rw [log_mul (by positivity) (by positivity), log_mul (by positivity) (by positivity), log_rpow hp, log_rpow hp',
    log_div hw'.ne' ha.ne', log_div hw.ne' ha.ne', log_div hw'.ne' hw.ne']
  ring

lemma scale_pivot : alpha = (beta * (m - gamma) ^ (beta - 1) * exp (-hazAt m gamma alpha beta)) ^ (1 / beta) := by
  have hw : 0 < m - gamma := by linarith
  have hp : 0 < (m - gamma) / alpha := by positivity
  have hq : 0 < (m - gamma) ^ (beta - 1) := rpow_pos_of_pos hw _
  have e : beta * (m - gamma) ^ (beta - 1) * exp (-hazAt m gamma alpha beta) = alpha ^ beta := by
    unfold hazAt
    rw [exp_neg, exp_log (by positivity), div_rpow hw.le ha.le,
      show alpha ^ beta = alpha ^ (beta - 1) * alpha by rw [← rpow_add_one ha.ne']; ring_nf]
    have : 0 < alpha ^ (beta - 1) := rpow_pos_of_pos ha _
    field_simp
  rw [e, ← rpow_mul ha.le, mul_one_div_cancel hb.ne', rpow_one]

end Pivot

/-! ## Limits -/

/-- The rows make sense, no window has an end, and no unit is known to have failed before `x1`. -/
structure OffsetData (rows : List OffsetRow) (x1 : ℝ) : Prop where
  legal : ∀ row ∈ rows, row.Legal
  noEnd : ∀ row ∈ rows, row.r = ⊤
  first : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy

lemma OffsetData.after {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1) {gamma : ℝ} (hg : gamma < x1) :
    ∀ row ∈ rows, row.After gamma := fun row hrow => lt_of_lt_of_le (WithTop.coe_lt_coe.mpr hg) (H.first row hrow)

lemma sum_tendsto {X ι : Type*} {F : Filter X} {l : List ι} {f : ι → X → ℝ} {y : ι → ℝ}
    (h : ∀ i ∈ l, Tendsto (f i) F (𝓝 (y i))) : Tendsto (fun p => (l.map fun i => f i p).sum) F (𝓝 (l.map y).sum) :=
  tendsto_list_sum l h

/-- The offsets, scales and shapes with the offset below `x1`. -/
def Weibulls (x1 : ℝ) : Set (ℝ × ℝ × ℝ) := {p | p.1 < x1 ∧ 0 < p.2.1 ∧ 0 < p.2.2}

lemma isOpen_Weibulls (x1 : ℝ) : IsOpen (Weibulls x1) :=
  (isOpen_lt (f := fun p : ℝ × ℝ × ℝ => p.1) (g := fun _ => x1) (by fun_prop) (by fun_prop)).and
    ((isOpen_lt (f := fun _ => (0:ℝ)) (g := fun p : ℝ × ℝ × ℝ => p.2.1) (by fun_prop) (by fun_prop)).and
      (isOpen_lt (f := fun _ => (0:ℝ)) (g := fun p : ℝ × ℝ × ℝ => p.2.2) (by fun_prop) (by fun_prop)))

/-- The log-likelihood is continuous in the offset, the scale and the shape, also where the offset passes the age of a unit. -/
lemma offset_continuous {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1) {p : ℝ × ℝ × ℝ} (hp : p ∈ Weibulls x1) :
    ContinuousAt (fun p : ℝ × ℝ × ℝ => offsetLogLik rows p.1 p.2.1 p.2.2) p := by
  obtain ⟨hg, ha, hb⟩ := hp
  have near : ∀ᶠ q in 𝓝 p, q ∈ Weibulls x1 := (isOpen_Weibulls x1).mem_nhds ⟨hg, ha, hb⟩
  have e : ∀ q ∈ Weibulls x1, offsetLogLik rows q.1 q.2.1 q.2.2 =
      (rows.map fun row => row.value (fun t => hazAt t q.1 q.2.1 q.2.2) (since (offsetCum q.1 q.2.1 q.2.2) row.l)).sum := fun q hq => by
    unfold offsetLogLik lawLogLik
    congr 1
    exact List.map_congr_left fun row hrow =>
      offset_value (H.legal row hrow) (H.noEnd row hrow) (H.after hq.1 row hrow) hq.2.1 hq.2.2
  have c1 : Tendsto (fun q : ℝ × ℝ × ℝ => q.1) (𝓝 p) (𝓝 p.1) := continuousAt_fst
  have c2 : Tendsto (fun q : ℝ × ℝ × ℝ => q.2.1) (𝓝 p) (𝓝 p.2.1) := (continuous_fst.comp continuous_snd).continuousAt
  have c3 : Tendsto (fun q : ℝ × ℝ × ℝ => q.2.2) (𝓝 p) (𝓝 p.2.2) := (continuous_snd.comp continuous_snd).continuousAt
  have cc : ∀ t, Tendsto (fun q : ℝ × ℝ × ℝ => offsetCum q.1 q.2.1 q.2.2 t) (𝓝 p) (𝓝 (offsetCum p.1 p.2.1 p.2.2 t)) := fun t =>
    (((tendsto_const_nhds.sub c1).max tendsto_const_nhds).div c2 ha.ne').rpow c3 (Or.inr hb)
  have : Tendsto (fun q : ℝ × ℝ × ℝ => (rows.map fun row =>
      row.value (fun t => hazAt t q.1 q.2.1 q.2.2) (since (offsetCum q.1 q.2.1 q.2.2) row.l)).sum) (𝓝 p)
      (𝓝 (offsetLogLik rows p.1 p.2.1 p.2.2)) := by
    rw [e p ⟨hg, ha, hb⟩]
    refine sum_tendsto fun row hrow => value_tendsto ?_ (since_tendsto cc row.l) ?_ ?_
    · intro x hx
      have hgx : p.1 < x := by
        have := H.after hg row hrow
        unfold OffsetRow.After OffsetRow.knownBy at this
        rw [hx] at this; exact WithTop.coe_lt_coe.mp this
      have h1 : 0 < (x - p.1) / p.2.1 := div_pos (by linarith) ha
      exact ((c3.div c2 ha.ne').mul (((tendsto_const_nhds.sub c1).div c2 ha.ne').rpow (c3.sub_const 1) (Or.inl h1.ne'))).log
        (mul_pos (div_pos hb ha) (rpow_pos_of_pos h1 _)).ne'
    · intro x hx
      have := H.after hg row hrow
      have hl := (H.legal row hrow).2
      unfold OffsetRow.After OffsetRow.knownBy at this
      rw [hx] at this hl; exact since_pos ha hb hl.1 (WithTop.coe_lt_coe.mp this)
    · intro a b hx
      have := H.after hg row hrow
      have hl := (H.legal row hrow).2
      unfold OffsetRow.After OffsetRow.knownBy at this
      rw [hx] at this hl
      exact sub_lt_sub_right (offsetCum_lt ha hb hl.2.1 (WithTop.coe_lt_coe.mp this)) _
  exact this.congr' (near.mono fun q hq => (e q hq).symm)

section Far

variable {F : Filter (ℝ × ℝ × ℝ)} {m y0 U0 : ℝ} (ev : ∀ᶠ p in F, 0 < p.2.1 ∧ 0 < p.2.2) (hg : Tendsto (fun p => p.1) F atBot)
  (hy : Tendsto (fun p => p.2.2 / (m - p.1)) F (𝓝 y0)) (hU : Tendsto (fun p => hazAt m p.1 p.2.1 p.2.2) F (𝓝 U0))

include hg in
lemma far_time (m : ℝ) : Tendsto (fun p => m - p.1) F atTop := tendsto_atTop_add_const_left F m (tendsto_neg_atBot_atTop.comp hg)

include hg in
lemma far_log (t : ℝ) : Tendsto (fun p => (m - p.1) * log ((t - p.1) / (m - p.1))) F (𝓝 (t - m)) := by
  refine ((tendsto_mul_log_one_add_div_atTop (t - m)).comp (far_time hg m)).congr' ?_
  filter_upwards [(far_time hg m).eventually_gt_atTop 0] with p hp
  simp only [Function.comp]
  congr 2
  field_simp; ring

include hg in
lemma far_log_zero (t : ℝ) : Tendsto (fun p => log ((t - p.1) / (m - p.1))) F (𝓝 0) := by
  have := (tendsto_inv_atTop_zero.comp (far_time hg m)).mul (far_log (m := m) hg t)
  rw [zero_mul] at this
  refine this.congr' ?_
  filter_upwards [(far_time hg m).eventually_gt_atTop 0] with p hp
  simp only [Function.comp]; field_simp

include hg hy in
lemma far_power (t : ℝ) : Tendsto (fun p => p.2.2 * log ((t - p.1) / (m - p.1))) F (𝓝 (y0 * (t - m))) := by
  refine (hy.mul (far_log (m := m) hg t)).congr' ?_
  filter_upwards [(far_time hg m).eventually_gt_atTop 0] with p hp
  field_simp

include ev hg hy hU in
/-- The log hazard at any age, far out. -/
lemma far_haz (t : ℝ) : Tendsto (fun p => hazAt t p.1 p.2.1 p.2.2) F (𝓝 (U0 + y0 * (t - m))) := by
  have := hU.add ((far_power hg hy t).sub (far_log_zero (m := m) hg t))
  rw [sub_zero] at this
  refine this.congr' ?_
  filter_upwards [ev, hg.eventually_lt_atBot m, hg.eventually_lt_atBot t] with p hp h1 h2
  rw [haz_pivot h1 hp.1 hp.2 h2]; ring

include ev hg in
/-- The hazard summed up to any age, far out. -/
lemma far_cum (t : ℝ) : ∀ᶠ p in F, offsetCum p.1 p.2.1 p.2.2 t =
    exp (hazAt m p.1 p.2.1 p.2.2) * (p.2.2 / (m - p.1))⁻¹ * exp (p.2.2 * log ((t - p.1) / (m - p.1))) := by
  filter_upwards [ev, hg.eventually_lt_atBot m, hg.eventually_lt_atBot t] with p hp h1 h2
  rw [offsetCum_pivot h1 hp.1 hp.2, max_eq_left (by linarith), inv_div, rpow_def_of_pos (div_pos (by linarith) (by linarith)),
    mul_comm (log _)]

include ev hg hy hU in
/-- **Far out a Weibull is a Gumbel.** Let the offset run off to minus infinity, while the log hazard at one age `m` and the shape
over the time from the offset to `m` have limits, the second above 0. Then the log-likelihood tends to that of a Gumbel. -/
theorem gumbel_limit (hy0 : 0 < y0) {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1) :
    Tendsto (fun p => offsetLogLik rows p.1 p.2.1 p.2.2) F (𝓝 (lawLogLik rows (gumbel (m - (U0 - log y0) / y0) (1 / y0)))) := by
  have hs : 0 < 1 / y0 := by positivity
  have k : ∀ t, (t - (m - (U0 - log y0) / y0)) / (1 / y0) = U0 + y0 * (t - m) - log y0 := fun t => by field_simp; ring
  have lim : Tendsto (fun p : ℝ × ℝ × ℝ => (rows.map fun row =>
      row.value (fun t => hazAt t p.1 p.2.1 p.2.2) (since (offsetCum p.1 p.2.1 p.2.2) row.l)).sum) F
      (𝓝 (lawLogLik rows (gumbel (m - (U0 - log y0) / y0) (1 / y0)))) := by
    unfold lawLogLik
    refine sum_tendsto fun row hrow => ?_
    rw [gumbel_value (H.legal row hrow) (H.noEnd row hrow) hs]
    refine value_tendsto (fun t _ => ?_) (since_tendsto (fun t => ?_) row.l) ?_ ?_
    · rw [k t, one_div, log_inv, show U0 + y0 * (t - m) - log y0 - -log y0 = U0 + y0 * (t - m) by ring]
      exact far_haz ev hg hy hU t
    · rw [k t]
      have := (hU.rexp.mul (hy.inv₀ hy0.ne')).mul (far_power hg hy t).rexp
      refine (this.congr' ((far_cum ev hg t).mono fun p hp => hp.symm)).trans (le_of_eq ?_)
      congr 1
      rw [exp_sub, exp_add, exp_log hy0]; ring
    · intro x hx
      have hl := (H.legal row hrow).2
      rw [hx] at hl
      revert hl
      generalize row.l = l
      intro hl
      simp only [since]
      induction l with
      | bot => simpa [entryHaz] using exp_pos _
      | coe l =>
        refine sub_pos.mpr (exp_lt_exp.mpr ?_)
        have := WithBot.coe_lt_coe.mp hl.1
        gcongr
    · intro a b hx
      have hl := (H.legal row hrow).2
      rw [hx] at hl
      have := hl.2.1
      refine sub_lt_sub_right (exp_lt_exp.mpr ?_) _
      gcongr
  refine lim.congr' ?_
  filter_upwards [ev, hg.eventually_lt_atBot x1] with p hp h1
  unfold offsetLogLik lawLogLik
  congr 1
  exact List.map_congr_left fun row hrow =>
    (offset_value (H.legal row hrow) (H.noEnd row hrow) (H.after h1 row hrow) hp.1 hp.2).symm

end Far

/-- With a limit of the offset before `m`, and of the other two as above, the point itself has a limit among the Weibulls. -/
lemma inside {F : Filter (ℝ × ℝ × ℝ)} {m y0 U0 g0 : ℝ} (ev : ∀ᶠ p in F, 0 < p.2.1 ∧ 0 < p.2.2)
    (hg : Tendsto (fun p => p.1) F (𝓝 g0)) (hm : g0 < m) (hy : Tendsto (fun p => p.2.2 / (m - p.1)) F (𝓝 y0)) (hy0 : 0 < y0)
    (hU : Tendsto (fun p => hazAt m p.1 p.2.1 p.2.2) F (𝓝 U0)) :
    ∃ a0, 0 < a0 ∧ F ≤ 𝓝 (g0, a0, y0 * (m - g0)) := by
  have hw : 0 < m - g0 := by linarith
  have hW : Tendsto (fun p => m - p.1) F (𝓝 (m - g0)) := tendsto_const_nhds.sub hg
  have hb0 : 0 < y0 * (m - g0) := by positivity
  have hb : Tendsto (fun p => p.2.2) F (𝓝 (y0 * (m - g0))) := by
    refine (hy.mul hW).congr' ?_
    filter_upwards [hW.eventually_const_lt hw] with p hp
    field_simp
  have hq : 0 < y0 * (m - g0) * (m - g0) ^ (y0 * (m - g0) - 1) * exp (-U0) := by positivity
  have ha : Tendsto (fun p => p.2.1) F
      (𝓝 ((y0 * (m - g0) * (m - g0) ^ (y0 * (m - g0) - 1) * exp (-U0)) ^ (1 / (y0 * (m - g0))))) := by
    have := (((hb.mul (hW.rpow (hb.sub_const 1) (Or.inl hw.ne'))).mul hU.neg.rexp).rpow ((tendsto_const_nhds (x := (1:ℝ))).div hb hb0.ne')
      (Or.inl hq.ne'))
    refine this.congr' ?_
    filter_upwards [ev, hg.eventually_lt_const hm] with p hp h1
    exact (scale_pivot h1 hp.1 hp.2).symm
  exact ⟨_, rpow_pos_of_pos hq _, tendsto_id'.mp (hg.prodMk_nhds (ha.prodMk_nhds hb))⟩

end Surpyval

#print axioms Surpyval.offset_continuous
#print axioms Surpyval.gumbel_limit
#print axioms Surpyval.exponential_is_weibull
