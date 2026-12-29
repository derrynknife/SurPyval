import SurpyvalProofs.SolvedManyPeaksCeiling
import SurpyvalProofs.GompertzStrip

/-!
# The curve of a Gompertz, over all shapes

Lemma 1 (a) and (b) of `docs/proofs/solved_gompertz.rst`, for rows of every kind in every window that starts at the age 0 or later, with (D) (`Apart`). The hazard is `k e ^ (b y)` at the age `y`,
and the shape `b` is any number. `gHighest rows b` is `ℓ*(b)`, the least upper bound of the log-likelihood (`gompLogLik`, `GompertzStrip.lean`) over all rates `k > 0`.

* `gomp_strict`: (a), at every shape the log-likelihood is strictly concave in the rate, and one rate at most is best.
* `gomp_near_tangent`, `gomp_ceiling`: (b), on every stretch of shapes, 0 on it or not, `ℓ*` is within `C (b - m) ^ 2 / 2` of its tangents, and each piece has a ceiling too high by `C h ^ 2` at most.

At a held shape the rows are those of a Weibull with the shape 1 on other ages (`flat`): the cumulative hazards are the ages. So what is proven for a Weibull at one shape is taken from there.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzCurve

open SolvedManyPeaksRows SolvedManyPeaksBend SolvedManyPeaksBest SolvedManyPeaksCeiling

variable {rows : List Row}

/-- `ℓ*(b)`: the least upper bound of the log-likelihood over all rates, at the shape `b`. -/
noncomputable def gHighest (rows : List Row) (b : ℝ) : ℝ := sSup ((fun k => gompLogLik rows b k) '' Ioi 0)

/-! ## The hazard of a stretch has all derivatives in the shape, at 0 too -/

/-- The hazard over a stretch, over the rate, by a function that is smooth at every shape. -/
lemma ageSize_share {p q : ℝ} (hpq : p ≤ q) (b : ℝ) : ageSize p q b = (q - p) * exp (b * p) * (exp (b * (q - p)) * share (b * (q - p))) := by
  have h := gompHaz_integral b 1 hpq
  rw [← ageSize_is, one_mul] at h
  rw [← h]
  unfold gompHaz
  by_cases hb : b = 0
  · subst hb; simp [share_zero]
  · rcases hpq.eq_or_lt with e | lt
    · subst e; simp
    · have hd : q - p ≠ 0 := (sub_pos.mpr lt).ne'
      have hx : b * (q - p) ≠ 0 := mul_ne_zero hb hd
      rw [ite_eq_right hb, ite_eq_right hb, share_eq hx, exp_neg]
      have e1 : exp (b * q) = exp (b * p) * exp (b * (q - p)) := by rw [← exp_add]; congr 1; ring
      rw [e1]
      have := (exp_pos (b * (q - p))).ne'
      field_simp; ring

lemma ageSize_smooth {p q : ℝ} (hpq : p ≤ q) : ContDiff ℝ 2 fun z : ℝ × ℝ => ageSize p q z.1 := by
  have : (fun z : ℝ × ℝ => ageSize p q z.1) = fun z => (q - p) * exp (z.1 * p) * (exp (z.1 * (q - p)) * share (z.1 * (q - p))) := by
    funext z; exact ageSize_share hpq z.1
  rw [this]
  exact (contDiff_const.mul (contDiff_exp.comp (contDiff_fst.mul contDiff_const))).mul
    ((contDiff_exp.comp (contDiff_fst.mul contDiff_const)).mul (share_smooth.comp (contDiff_fst.mul contDiff_const)))

/-! ## The log-likelihood in two parts -/

/-- What the row adds, but for `openFound * log k`. -/
noncomputable def Row.gSmooth (row : Row) (z : ℝ × ℝ) : ℝ :=
  row.n * (row.exact * (z.1 * row.aliveAt) - z.2 * ageSize row.l row.aliveAt z.1 +
    onEnd (fun q => log (ageSize row.aliveAt q z.1) + logShare (z.2 * ageSize row.aliveAt q z.1)) row.goneBy -
    onEnd (fun r => log (ageSize row.l r z.1) + logShare (z.2 * ageSize row.l r z.1)) row.r)

/-- The log-likelihood but for `openFound rows * log k`. -/
noncomputable def gSmooth (rows : List Row) (z : ℝ × ℝ) : ℝ := sumRows rows fun row => Row.gSmooth row z

/-- The log-likelihood in the shape and the rate, at a rate of 0 too where no unit is known to have failed in a window without an end. -/
noncomputable def gTwo (rows : List Row) (z : ℝ × ℝ) : ℝ := SolvedManyPeaksRows.openFound rows * log z.2 + gSmooth rows z

/-- Where it has two derivatives. -/
def gDomain (rows : List Row) : Set (ℝ × ℝ) := {z | SolvedManyPeaksRows.openFound rows = 0 ∨ 0 < z.2}

lemma isOpen_gDomain (rows : List Row) : IsOpen (gDomain rows) := by
  by_cases h : SolvedManyPeaksRows.openFound rows = 0
  · have : gDomain rows = univ := by ext z; simp [gDomain, h]
    rw [this]; exact isOpen_univ
  · have : gDomain rows = {z : ℝ × ℝ | 0 < z.2} := by ext z; simp [gDomain, h]
    rw [this]; exact isOpen_lt continuous_const continuous_snd

lemma mem_gDomain {b k : ℝ} (hk : 0 < k) : (b, k) ∈ gDomain rows := Or.inr hk

lemma gSplit {row : Row} (h : row.Legal) (b : ℝ) {k : ℝ} (hk : 0 < k) : row.gValue b k = Row.openFound row * log k + Row.gSmooth row (b, k) := by
  obtain ⟨-, -, -, hag, hlr, -⟩ := row.parts h
  have e : ∀ {p : ℝ} {q : WithTop ℝ}, (p : WithTop ℝ) < q → onEnd (fun q => log (1 - exp (-(k * ageSize p q b)))) q =
        log k * onEnd (fun _ => 1) q + onEnd (fun q => log (ageSize p q b) + logShare (k * ageSize p q b)) q := by
    intro p q hpq
    rw [← onEnd_scaled, ← onEnd_add]
    refine onEnd_same fun x hx => ?_
    subst hx
    have hz := ageSize_pos (WithTop.coe_lt_coe.mp hpq) b
    rw [logShare_eq (mul_pos hk hz), log_mul hk.ne' hz.ne']; ring
  rw [Row.gValue, e hag, e hlr, Row.openFound, Row.gSmooth]
  ring

lemma gTwo_eq (h : ∀ row ∈ rows, row.Legal) (b : ℝ) {k : ℝ} (hk : 0 < k) : gompLogLik rows b k = gTwo rows (b, k) := by
  rw [gompLogLik_eq h b hk, gTwo, SolvedManyPeaksRows.openFound, gSmooth]
  induction rows with
  | nil => simp [sumRows]
  | cons row rows ih =>
    have := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    simp only [sumRows, List.map_cons, List.sum_cons] at this ⊢
    rw [this, gSplit (h row List.mem_cons_self) b hk]; ring

lemma onEnd_gSmooth {F : ℝ → ℝ × ℝ → ℝ} {q : WithTop ℝ} (h : ∀ x : ℝ, q = x → ContDiff ℝ 2 (F x)) : ContDiff ℝ 2 fun z => onEnd (fun x => F x z) q := by
  induction q with
  | top => exact contDiff_const
  | coe q => exact h q rfl

lemma gSmooth_row {row : Row} (h : row.Legal) : ContDiff ℝ 2 (Row.gSmooth row) := by
  obtain ⟨-, -, hla, hag, hlr, -⟩ := row.parts h
  have part : ∀ {p q : ℝ}, p < q → ContDiff ℝ 2 fun z : ℝ × ℝ => log (ageSize p q z.1) + logShare (z.2 * ageSize p q z.1) := fun {p q} hpq =>
    ((ageSize_smooth hpq.le).log fun z => (ageSize_pos hpq z.1).ne').add (logShare_smooth.comp (contDiff_snd.mul (ageSize_smooth hpq.le)))
  refine contDiff_const.mul ((((contDiff_const.mul (contDiff_fst.mul contDiff_const)).sub (contDiff_snd.mul (ageSize_smooth hla))).add ?_).sub ?_)
  · exact onEnd_gSmooth fun x hx => part (WithTop.coe_lt_coe.mp (hx ▸ hag))
  · exact onEnd_gSmooth fun x hx => part (WithTop.coe_lt_coe.mp (hx ▸ hlr))

lemma gSmooth_rows (h : ∀ row ∈ rows, row.Legal) : ContDiff ℝ 2 (gSmooth rows) := by
  induction rows with
  | nil => exact contDiff_const (c := (0:ℝ))
  | cons row rows ih =>
    have : gSmooth (row :: rows) = fun z => Row.gSmooth row z + gSmooth rows z := by funext z; simp [gSmooth, sumRows]
    rw [this]
    exact (gSmooth_row (h row List.mem_cons_self)).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))

lemma gTwo_smooth (h : ∀ row ∈ rows, row.Legal) : ContDiffOn ℝ 2 (gTwo rows) (gDomain rows) := by
  have hs : ContDiffOn ℝ 2 (gSmooth rows) (gDomain rows) := (gSmooth_rows h).contDiffOn
  by_cases h0 : SolvedManyPeaksRows.openFound rows = 0
  · refine hs.congr fun z _ => ?_
    simp [gTwo, h0]
  · refine ContDiffOn.add (contDiffOn_const.mul (contDiff_snd.contDiffOn.log fun z hz => ?_)) hs
    exact (hz.resolve_left h0).ne'

lemma gTwo_deriv (h : ∀ row ∈ rows, row.Legal) {b k : ℝ} (hz : (b, k) ∈ gDomain rows) :
    HasDerivAt (fun k => gTwo rows (b, k)) (inRate (gTwo rows) (b, k)) k ∧ HasDerivAt (fun k => inRate (gTwo rows) (b, k)) (inRate (inRate (gTwo rows)) (b, k)) k := by
  have h2 := gTwo_smooth h
  have h2' : ContDiffOn ℝ ((1:ℕ) + 1) (gTwo rows) (gDomain rows) := by simpa [one_add_one_eq_two] using h2
  have h1 : ContDiffOn ℝ 1 (inRate (gTwo rows)) (gDomain rows) := by simpa using inRate_smooth (isOpen_gDomain rows) h2'
  exact ⟨hasDeriv_inRate (isOpen_gDomain rows) (h2.of_le one_le_two) hz, hasDeriv_inRate (isOpen_gDomain rows) h1 hz⟩

/-! ## At one shape: a Weibull with the shape 1 -/

/-- The row of ages that are the hazards from the entry on, over the rate: those of a Weibull with the shape 1 that is as likely. -/
noncomputable def flat (b : ℝ) (row : Row) : Row where
  seen := match row.seen with
    | .failedAt x => .failedAt (ageSize row.l x b)
    | .running x => .running (ageSize row.l x b)
    | .failedBy x => .failedBy (ageSize row.l x b)
    | .failedBetween x y => .failedBetween (ageSize row.l x b) (ageSize row.l y b)
  l := 0
  r := row.r.map fun r => ageSize row.l r b
  n := row.n

lemma ageSize_add {p q r : ℝ} (hpq : p ≤ q) (hqr : q ≤ r) (b : ℝ) : ageSize p r b = ageSize p q b + ageSize q r b := by
  have h₁ := gompHaz_integral b 1 hpq
  have h₂ := gompHaz_integral b 1 hqr
  have h₃ := gompHaz_integral b 1 (hpq.trans hqr)
  rw [← ageSize_is, one_mul] at h₁ h₂ h₃
  linarith

lemma ageSize_nonneg {p q : ℝ} (hpq : p ≤ q) (b : ℝ) : 0 ≤ ageSize p q b := by
  rcases hpq.eq_or_lt with e | lt
  · rw [e, ageSize_self]
  · exact (ageSize_pos lt b).le

lemma ageSize_less {p q r : ℝ} (hpq : p ≤ q) (hqr : q < r) (b : ℝ) : ageSize p q b < ageSize p r b := by
  rw [ageSize_add hpq hqr.le]; linarith [ageSize_pos hqr b]

lemma flat_legal {row : Row} (h : row.Legal) (b : ℝ) : (flat b row).Legal := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, -, h⟩ := h
  have less : ∀ {x : ℝ}, l ≤ x → (x : WithTop ℝ) < r → ((ageSize l x b : ℝ) : WithTop ℝ) < r.map fun r => ageSize l r b := fun {x} hx hr => by
    induction r with
    | top => exact WithTop.coe_lt_top _
    | coe r => exact WithTop.coe_lt_coe.mpr (ageSize_less hx (WithTop.coe_lt_coe.mp hr) b)
  have le : ∀ {x : ℝ}, l ≤ x → (x : WithTop ℝ) ≤ r → ((ageSize l x b : ℝ) : WithTop ℝ) ≤ r.map fun r => ageSize l r b := fun {x} hx hr => by
    rcases hr.eq_or_lt with e | lt
    · subst e; exact le_rfl
    · exact (less hx lt).le
  cases seen with
  | failedAt x => exact ⟨hn, le_rfl, ageSize_pos h.1 b, le h.1.le h.2⟩
  | running x => exact ⟨hn, le_rfl, ageSize_nonneg h.1 b, less h.1 h.2⟩
  | failedBy x => exact ⟨hn, le_rfl, ageSize_pos h.1 b, le h.1.le h.2⟩
  | failedBetween x y => exact ⟨hn, le_rfl, ageSize_nonneg h.1 b, ageSize_less h.1 h.2.1 b, le (h.1.trans h.2.1.le) h.2.2⟩

lemma hazSize_one (p q : ℝ) : hazSize p q 1 = q - p := by simp [hazSize]

/-- The hazards of the row are those of `flat`. -/
lemma flat_parts {row : Row} (h : row.Legal) (b : ℝ) : (flat b row).n = row.n ∧ (flat b row).exact = row.exact ∧ (flat b row).l = 0 ∧ (flat b row).aliveAt = ageSize row.l row.aliveAt b ∧
    (flat b row).r = row.r.map (fun r => ageSize row.l r b) ∧ (flat b row).goneBy = row.goneBy.map (fun q => ageSize row.l q b) := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  | running x => exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  | failedBy x => exact ⟨rfl, rfl, rfl, (ageSize_self l b).symm, rfl, rfl⟩
  | failedBetween x y => exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

lemma onEnd_map (F : ℝ → ℝ) (g : ℝ → ℝ) (q : WithTop ℝ) : onEnd F (q.map g) = onEnd (fun x => F (g x)) q := by
  induction q with
  | top => rfl
  | coe q => rfl

lemma flat_smooth {row : Row} (h : row.Legal) (b k : ℝ) : Row.gSmooth row (b, k) = Row.smoothPart (flat b row) (1, k) + row.n * (row.exact * (b * row.aliveAt)) := by
  obtain ⟨-, -, hla, hag, hlr, -⟩ := row.parts h
  obtain ⟨e₁, e₂, e₃, e₄, e₅, e₆⟩ := flat_parts h b
  unfold Row.gSmooth Row.smoothPart
  rw [e₁, e₂, e₃, e₄, e₅, e₆, onEnd_map, onEnd_map]
  simp only [hazSize_one, sub_zero, one_mul]
  have : onEnd (fun q => log (ageSize row.l q b - ageSize row.l row.aliveAt b) + logShare (k * (ageSize row.l q b - ageSize row.l row.aliveAt b))) row.goneBy =
      onEnd (fun q => log (ageSize row.aliveAt q b) + logShare (k * ageSize row.aliveAt q b)) row.goneBy := onEnd_same fun q hq => by
    rw [ageSize_add hla (WithTop.coe_lt_coe.mp (hq ▸ hag)).le, add_sub_cancel_left]
  rw [this]; ring

lemma flat_open {row : Row} (h : row.Legal) (b : ℝ) : Row.openFound (flat b row) = Row.openFound row := by
  obtain ⟨e₁, e₂, -, -, e₅, e₆⟩ := flat_parts h b
  unfold Row.openFound
  rw [e₁, e₂, e₅, e₆, onEnd_map, onEnd_map]

lemma flat_rows_open (h : ∀ row ∈ rows, row.Legal) (b : ℝ) : SolvedManyPeaksRows.openFound (rows.map (flat b)) = SolvedManyPeaksRows.openFound rows := by
  unfold SolvedManyPeaksRows.openFound sumRows
  rw [List.map_map]
  exact congrArg List.sum (List.map_congr_left fun row hr => flat_open (h row hr) b)

lemma flat_rows_legal (h : ∀ row ∈ rows, row.Legal) (b : ℝ) : ∀ row ∈ rows.map (flat b), row.Legal := fun row hr => by
  obtain ⟨row', hr', rfl⟩ := List.mem_map.mp hr; exact flat_legal (h row' hr') b

/-- **At one shape a Gompertz is a Weibull with the shape 1**, on the ages `flat b`, but for a number that no rate changes. -/
lemma gTwo_flat (h : ∀ row ∈ rows, row.Legal) (b k : ℝ) : gTwo rows (b, k) = inTwo (rows.map (flat b)) (1, k) + sumRows rows fun row => row.n * (row.exact * (b * row.aliveAt)) := by
  unfold gTwo inTwo
  rw [flat_rows_open h b, add_assoc]
  congr 1
  unfold gSmooth smoothPart sumRows
  rw [List.map_map, ← List.sum_map_add]
  exact congrArg List.sum (List.map_congr_left fun row hr => flat_smooth (h row hr) b k)

/-- One row that ends before its window does is enough for the likelihood to bend down in the rate. -/
theorem gomp_bends_down_early (h : ∀ row ∈ rows, row.Legal) (hE : ∃ row ∈ rows, ∃ e, Row.EarlyAt e row) {b k : ℝ} (hk : 0 ≤ k) (hz : (b, k) ∈ gDomain rows) : inRate (inRate (gTwo rows)) (b, k) < 0 := by
  obtain ⟨row, hr, e, he⟩ := hE
  have hL := flat_rows_legal h b
  have dom : ∀ k, (b, k) ∈ gDomain rows → (1, k) ∈ domain (rows.map (flat b)) := fun k hk => ⟨one_pos, hk.imp (fun c => (flat_rows_open h b).trans c) id⟩
  have near : ∀ᶠ k' in 𝓝 k, (b, k') ∈ gDomain rows := (isOpen_gDomain rows).preimage (Continuous.prodMk_right b) |>.mem_nhds hz
  have first : ∀ k', (b, k') ∈ gDomain rows → inRate (gTwo rows) (b, k') = inRate (inTwo (rows.map (flat b))) (1, k') := fun k' hk' => by
    refine (gTwo_deriv h hk').1.unique ?_
    have := (inTwo_deriv hL (dom k' hk')).1.add_const (sumRows rows fun row => row.n * (row.exact * (b * row.aliveAt)))
    exact this.congr_of_eventuallyEq (Eventually.of_forall fun x => gTwo_flat h b x)
  have second : inRate (inRate (gTwo rows)) (b, k) = inRate (inRate (inTwo (rows.map (flat b)))) (1, k) :=
    (gTwo_deriv h hz).2.unique ((inTwo_deriv hL (dom k hz)).2.congr_of_eventuallyEq (near.mono first))
  rw [second]
  refine bends_down_early hL ⟨_, List.mem_map.mpr ⟨row, hr, rfl⟩, ageSize row.l e b, ?_⟩ one_pos hk (dom k hz)
  -- the range ends before the window on these ages too
  obtain ⟨-, -, hla, hag, hlr, hk⟩ := row.parts (h row hr)
  obtain ⟨h₁, h₂⟩ := he
  have hle : row.l ≤ e := by
    have : (row.aliveAt : WithTop ℝ) ≤ e := by
      rw [← h₁]
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | failedAt x => exact le_rfl
      | running x => exact hag.le
      | failedBy x => exact hag.le
      | failedBetween a c => exact hag.le
    exact hla.trans (WithTop.coe_le_coe.mp this)
  constructor
  · obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x => simp only [Row.stop, WithTop.coe_inj] at h₁; subst h₁; rfl
    | running x => simp only [Row.stop] at h₁; subst h₁; rfl
    | failedBy x => simp only [Row.stop, WithTop.coe_inj] at h₁; subst h₁; rfl
    | failedBetween a c => simp only [Row.stop, WithTop.coe_inj] at h₁; subst h₁; rfl
  · change ((ageSize row.l e b : ℝ) : WithTop ℝ) < row.r.map fun r => ageSize row.l r b
    generalize row.r = r at h₂
    induction r with
    | top => exact WithTop.coe_lt_top _
    | coe r => exact WithTop.coe_lt_coe.mpr (ageSize_less hle (WithTop.coe_lt_coe.mp h₂) b)

/-- **The likelihood bends down in the rate**, at every shape and every rate above 0, and at a rate of 0 where that is in the domain. -/
theorem gomp_bends_down (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b k : ℝ} (hk : 0 ≤ k) (hz : (b, k) ∈ gDomain rows) : inRate (inRate (gTwo rows)) (b, k) < 0 := by
  obtain ⟨-, e, -, ⟨row, hr, he⟩, -⟩ := hD
  exact gomp_bends_down_early h ⟨row, hr, e, he⟩ hk hz

/-! ## The best rates -/

/-- The hazards before what is known, over the rate. -/
noncomputable def gBefore (rows : List Row) (b : ℝ) : ℝ := sumRows rows fun row => row.n * ageSize row.l row.aliveAt b

/-- The slope in the rate, from the rows: `k` times it is the slope in `log k`. -/
lemma gRate_rows (h : ∀ row ∈ rows, row.Legal) (b : ℝ) {k : ℝ} (hk : 0 < k) : inRate (gTwo rows) (b, k) * k = sumRows rows fun row => row.gRate b k := by
  have h₁ : HasDerivAt (fun x => sumRows rows fun row => row.gValue b (x * k)) (sumRows rows fun row => row.gRate b (1 * k) / 1) 1 :=
    hasDeriv_sumRows (F := fun row x => row.gValue b (x * k)) (F' := fun row x => row.gRate b (x * k) / x) fun row hr => (Row.hasDeriv_gRateIn (h row hr) hk one_pos).1
  have h₂ : HasDerivAt (fun x => gTwo rows (b, x * k)) (inRate (gTwo rows) (b, k) * k) 1 := by
    have h₃ := (gTwo_deriv h (mem_gDomain (b := b) hk)).1
    rw [← one_mul k] at h₃
    have := h₃.comp (1:ℝ) ((hasDerivAt_id (1:ℝ)).mul_const k)
    rw [one_mul] at this
    exact this.congr_deriv (by ring)
  have e : (fun x => sumRows rows fun row => row.gValue b (x * k)) =ᶠ[𝓝 1] fun x => gTwo rows (b, x * k) := by
    filter_upwards [Ioi_mem_nhds one_pos] with x hx
    have hx' : 0 < x * k := mul_pos hx hk
    rw [← gTwo_eq h b hx', ← gompLogLik_eq h b hx']
  have := (h₂.congr_of_eventuallyEq e).unique h₁
  simpa using this

lemma gSlope_le (h : ∀ row ∈ rows, row.Legal) (b : ℝ) {k : ℝ} (hk : 0 < k) : inRate (gTwo rows) (b, k) * k ≤ allFound rows - k * gBefore rows b := by
  rw [gRate_rows h b hk, allFound, gBefore, ← sumRows_sub_mul]
  refine sumRows_le fun row hr => ?_
  obtain ⟨hn, -, -, hag, hlr, -⟩ := row.parts (h row hr)
  have h₁ : onEnd (fun q => etaOf (k * ageSize row.aliveAt q b)) row.goneBy ≤ onEnd (fun _ => 1) row.goneBy :=
    onEnd_mono fun x hx => (etaOf_lt_one (mul_pos hk (ageSize_pos (WithTop.coe_lt_coe.mp (hx ▸ hag)) b))).le
  have h₂ : 0 ≤ onEnd (fun r => etaOf (k * ageSize row.l r b)) row.r :=
    onEnd_nonneg fun x hx => (etaOf_pos (mul_pos hk (ageSize_pos (WithTop.coe_lt_coe.mp (hx ▸ hlr)) b))).le
  have := mul_le_mul_of_nonneg_left (add_le_add (add_le_add (le_refl row.exact) h₁) (neg_nonpos.mpr h₂)) hn.le
  rw [Row.gRate]
  linarith

lemma gBefore_pos (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (b : ℝ) : 0 < gBefore rows b := by
  obtain ⟨s, -, ⟨row, hr, hs⟩, -⟩ := hD
  refine sum_pos (fun row hr => ?_) ⟨row, hr, ?_⟩
  · obtain ⟨hn, -, hla, -⟩ := row.parts (h row hr)
    exact mul_nonneg hn.le (ageSize_nonneg hla b)
  · exact mul_pos (row.parts (h row hr)).1 (ageSize_pos (by rw [← start_eq, hs.1]; exact hs.2) b)

lemma gBefore_continuous (h : ∀ row ∈ rows, row.Legal) : Continuous (gBefore rows) := by
  induction rows with
  | nil => exact continuous_const (y := (0:ℝ))
  | cons r rows ih =>
    have e : gBefore (r :: rows) = fun b => r.n * ageSize r.l r.aliveAt b + gBefore rows b := by funext b; simp [gBefore, sumRows]
    rw [e]
    obtain ⟨-, -, hla, -⟩ := r.parts (h r List.mem_cons_self)
    refine Continuous.add (continuous_const.mul ?_) (ih fun row hr => h row (List.mem_cons_of_mem _ hr))
    exact (ageSize_smooth hla).continuous.comp (f := fun b : ℝ => (b, (0:ℝ))) (by fun_prop)

/-- **The best rates over a closed stretch of shapes** are between two numbers, the lower one above 0 if some unit is known to
have failed in a window without an end; and the highest value, or limit, at a shape is that of the best rate, 0 being
the rate of the limit. -/
theorem gomp_rate_between (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b₀ B : ℝ} :
    ∃ lo hi, Icc b₀ B ×ˢ Icc lo hi ⊆ gDomain rows ∧ 0 ≤ lo ∧ ∀ b ∈ Icc b₀ B, ∃ t ∈ Icc lo hi,
      (∀ θ ∈ Icc lo hi, gTwo rows (b, θ) ≤ gTwo rows (b, t)) ∧ (∀ k, 0 < k → gTwo rows (b, k) ≤ gTwo rows (b, t)) ∧
      gHighest rows b = gTwo rows (b, t) := by
  rcases (Icc b₀ B).eq_empty_or_nonempty with hE | hne
  · exact ⟨0, 0, by simp [hE], le_rfl, by simp [hE]⟩
  have hN := openFound_nonneg h
  -- the upper number
  obtain ⟨bA, hbA, least⟩ := isCompact_Icc.exists_isMinOn hne (gBefore_continuous h).continuousOn
  have hA : 0 < gBefore rows bA := gBefore_pos h hD bA
  have hF : 0 ≤ allFound rows := List.sum_nonneg fun x hx => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
    have hn := (row.parts (h row hr)).1
    refine mul_nonneg hn.le (add_nonneg ?_ (onEnd_nonneg fun _ _ => zero_le_one))
    unfold Row.exact; split <;> norm_num
  set hi := (allFound rows + 1) / gBefore rows bA with hhi
  have hhi0 : 0 < hi := by positivity
  have down : ∀ b ∈ Icc b₀ B, ∀ k, hi ≤ k → inRate (gTwo rows) (b, k) < 0 := by
    intro b hb k hk
    have hk0 := hhi0.trans_le hk
    have h₁ := gSlope_le h b hk0
    have h₂ : gBefore rows bA ≤ gBefore rows b := least hb
    have h₃ : allFound rows + 1 ≤ k * gBefore rows b := by
      calc allFound rows + 1 = hi * gBefore rows bA := by rw [hhi, div_mul_cancel₀ _ hA.ne']
        _ ≤ k * gBefore rows b := by gcongr
    have : inRate (gTwo rows) (b, k) * k < 0 := by linarith
    exact neg_of_mul_neg_left this hk0.le
  -- the lower one
  obtain ⟨lo, hlo0, hlohi, hdom, up⟩ : ∃ lo, 0 ≤ lo ∧ lo ≤ hi ∧ Icc b₀ B ×ˢ Icc lo hi ⊆ gDomain rows ∧
      ∀ b ∈ Icc b₀ B, ∀ k, 0 < k → k < lo → 0 < inRate (gTwo rows) (b, k) := by
    rcases hN.eq_or_lt with h0 | h0
    · exact ⟨0, le_rfl, hhi0.le, fun z hz => Or.inl h0.symm, fun b _ k hk hk' => absurd hk hk'.not_gt⟩
    · have hs : ContDiffOn ℝ ((1:ℕ) + 1) (gSmooth rows) univ := by
        simpa [one_add_one_eq_two] using (gSmooth_rows h).contDiffOn
      have hc : ContinuousOn (inRate (gSmooth rows)) univ := (inRate_smooth isOpen_univ hs).continuousOn
      obtain ⟨M, hM⟩ := (isCompact_Icc.prod (isCompact_Icc (a := (0:ℝ)) (b := hi))).exists_bound_of_continuousOn
        (hc.mono (subset_univ _))
      have hM0 : 0 ≤ M := (norm_nonneg _).trans (hM (bA, 0) ⟨hbA, le_rfl, hhi0.le⟩)
      set lo := min hi (SolvedManyPeaksRows.openFound rows / (M + 1))
      have hlo : 0 < lo := lt_min hhi0 (by positivity)
      refine ⟨lo, hlo.le, min_le_left _ _, fun z hz => Or.inr (hlo.trans_le hz.2.1), fun b hb k hk hk' => ?_⟩
      have h₁ : HasDerivAt (fun k => gTwo rows (b, k)) (SolvedManyPeaksRows.openFound rows * k⁻¹ + inRate (gSmooth rows) (b, k)) k :=
        ((hasDerivAt_log hk.ne').const_mul _).add
          (hasDeriv_inRate isOpen_univ ((gSmooth_rows h).contDiffOn.of_le one_le_two) (mem_univ _))
      rw [(gTwo_deriv h (mem_gDomain hk)).1.unique h₁]
      have h₂ := (abs_le.mp (hM (b, k) ⟨hb, hk.le, hk'.le.trans (min_le_left _ _)⟩)).1
      have h₃ : M + 1 < SolvedManyPeaksRows.openFound rows * k⁻¹ := by
        rw [← div_eq_mul_inv, lt_div_iff₀ hk]
        have := hk'.trans_le (min_le_right _ _)
        rw [lt_div_iff₀ (by positivity)] at this
        linarith
      linarith
  refine ⟨lo, hi, hdom, hlo0, fun b hb => ?_⟩
  have cont : ContinuousOn (fun k => gTwo rows (b, k)) (Icc lo hi) :=
    (gTwo_smooth h).continuousOn.comp (by fun_prop) fun k hk => hdom ⟨hb, hk⟩
  obtain ⟨t, ht, top⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hlohi) cont
  have all : ∀ k, 0 < k → gTwo rows (b, k) ≤ gTwo rows (b, t) := by
    intro k hk
    have der : ∀ x, 0 < x → HasDerivAt (fun k => gTwo rows (b, k)) (inRate (gTwo rows) (b, x)) x := fun x hx =>
      (gTwo_deriv h (mem_gDomain hx)).1
    rcases lt_or_ge k lo with h₁ | h₁
    · have := falls_to (g := fun k => -gTwo rows (b, k)) h₁.le
        (fun x hx => (der x (hk.trans_le hx.1)).neg.continuousAt.continuousWithinAt)
        (fun x hx => (der x (hk.trans hx.1)).neg)
        (fun x hx => by linarith [up b hb x (hk.trans hx.1) hx.2])
      exact (neg_le_neg_iff.mp this).trans (top (left_mem_Icc.mpr hlohi))
    · rcases le_or_gt k hi with h₂ | h₂
      · exact top ⟨h₁, h₂⟩
      · have := falls_to h₂.le (fun x hx => (der x (hhi0.trans_le hx.1)).continuousAt.continuousWithinAt)
          (fun x hx => der x (hhi0.trans hx.1)) (fun x hx => (down b hb x hx.1.le).le)
        exact this.trans (top (right_mem_Icc.mpr hlohi))
  refine ⟨t, ht, fun θ hθ => top hθ, all, ?_⟩
  -- the least upper bound over the scales
  have scale : ∀ k, 0 < k → gTwo rows (b, k) ∈ (fun k => gompLogLik rows b k) '' Ioi 0 := fun k hk =>
    ⟨k, hk, gTwo_eq h b hk⟩
  refine IsLUB.sSup_eq ⟨?_, fun M hM => ?_⟩
  · rintro _ ⟨k, hk, rfl⟩
    change gompLogLik rows b k ≤ _
    rw [gTwo_eq h b hk]
    exact all _ hk
  · rcases (hlo0.trans ht.1).eq_or_lt with h0 | h0
    · -- a rate of 0: the limit
      have hc : ContinuousAt (fun k => gTwo rows (b, k)) t := (gTwo_deriv h (hdom ⟨hb, ht⟩)).1.continuousAt
      refine le_of_tendsto (hc.continuousWithinAt (s := Ioi t)) ?_
      filter_upwards [self_mem_nhdsWithin] with k hk
      exact hM (scale k (h0 ▸ hk))
    · exact hM (scale t h0)

/-- **Lemma 1 (b)** of solved_gompertz.rst, what the ceiling rests on: on a closed stretch of shapes, 0 on it or not, there is
one number `C`, and at each shape `m` a rate `t m`, at which the highest value of `m` is had, the rate 0 standing for the
limit, such that `ℓ*` is within `C (b - m) ^ 2 / 2` of the tangent with the slope of the likelihood in the shape
there, for all shapes of the stretch. -/
theorem gomp_near_tangent (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b₀ B : ℝ} :
    ∃ C, 0 ≤ C ∧ ∃ t : ℝ → ℝ, (∀ m ∈ Icc b₀ B, 0 ≤ t m ∧ (m, t m) ∈ gDomain rows ∧ gHighest rows m = gTwo rows (m, t m)) ∧
      ∀ m ∈ Icc b₀ B, ∀ b ∈ Icc b₀ B,
        |gHighest rows b - (gHighest rows m + inShape (gTwo rows) (m, t m) * (b - m))| ≤ C / 2 * (b - m) ^ 2 := by
  obtain ⟨lo, hi, hdom, hlo, hbest⟩ := gomp_rate_between h hD (B := B)
  choose! t ht top _ hh using hbest
  obtain ⟨C, hC, hcurve⟩ := curve_near_tangent (isOpen_gDomain rows) (gTwo_smooth h) hdom
    (fun z hz => gomp_bends_down h hD (hlo.trans hz.2.1) (hdom hz)) ht top
  refine ⟨C, hC, t, fun m hm => ⟨hlo.trans (ht m hm).1, hdom ⟨hm, ht m hm⟩, hh m hm⟩, fun m hm b hb => ?_⟩
  rw [hh m hm, hh b hb]
  exact hcurve m hm b hb


/-- **Lemma 1 (b)** of solved_gompertz.rst: a ceiling of the second order for every piece of a closed stretch of shapes, with one number `C` for all of them. (No `h₀` is needed.) -/
theorem gomp_ceiling (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (b₀ B : ℝ) : ∃ C, 0 ≤ C ∧ ∃ d : ℝ → ℝ,
    (∀ m ∈ Icc b₀ B, ∀ b ∈ Icc b₀ B, |gHighest rows b - (gHighest rows m + d m * (b - m))| ≤ C / 2 * (b - m) ^ 2) ∧
      ∀ x y, b₀ ≤ x → x < y → y ≤ B → (∀ b ∈ Icc x y, gHighest rows b ≤ ceiling (gHighest rows) d C x y) ∧
        ∀ M, (∀ b ∈ Icc x y, gHighest rows b ≤ M) → ceiling (gHighest rows) d C x y ≤ M + C * ((y - x) / 2) ^ 2 := by
  obtain ⟨C, hC, t, -, hf⟩ := gomp_near_tangent h hD (b₀ := b₀) (B := B)
  exact ⟨C, hC, _, hf, fun x y hx hxy hy => ceiling_is (d := fun m => inShape (gTwo rows) (m, t m)) hf hC hx hxy hy⟩

/-- **Lemma 1 (a)** of solved_gompertz.rst: at every shape the log-likelihood is strictly concave in the rate, so that one rate at most is best. -/
theorem gomp_strict (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (b : ℝ) : StrictConcaveOn ℝ (Ioi 0) (fun k => gompLogLik rows b k) ∧
    ∀ k k', 0 < k → 0 < k' → (∀ x, 0 < x → gompLogLik rows b x ≤ gompLogLik rows b k) → (∀ x, 0 < x → gompLogLik rows b x ≤ gompLogLik rows b k') → k = k' := by
  have sc : StrictConcaveOn ℝ (Ioi 0) (fun k => gompLogLik rows b k) := by
    have s' : StrictConcaveOn ℝ (Ioi 0) (fun k => gTwo rows (b, k)) := by
      refine strictConcaveOn_of_deriv2_neg' (convex_Ioi 0) (fun k hk => (gTwo_deriv h (mem_gDomain hk)).1.continuousAt.continuousWithinAt) fun k hk => ?_
      have hk : 0 < k := hk
      have e : deriv (fun k => gTwo rows (b, k)) =ᶠ[𝓝 k] fun k => inRate (gTwo rows) (b, k) := by
        filter_upwards [lt_mem_nhds hk] with x hx using (gTwo_deriv h (mem_gDomain hx)).1.deriv
      simp only [Function.iterate_succ, Function.iterate_zero, Function.comp, id]
      rw [e.deriv_eq, (gTwo_deriv h (mem_gDomain hk)).2.deriv]
      exact gomp_bends_down h hD hk.le (mem_gDomain hk)
    refine ⟨s'.1, fun x hx y hy hxy a b' ha hb' hab => ?_⟩
    have := s'.2 hx hy hxy ha hb' hab
    simp only [smul_eq_mul] at this ⊢
    have hx : 0 < x := hx
    have hy : 0 < y := hy
    rwa [gTwo_eq h b hx, gTwo_eq h b hy, gTwo_eq h b (show 0 < a * x + b' * y by positivity)]
  refine ⟨sc, fun k k' hk hk' t t' => ?_⟩
  by_contra hne
  have := sc.2 (mem_Ioi.mpr hk) (mem_Ioi.mpr hk') hne (show (0:ℝ) < 1 / 2 by norm_num) (show (0:ℝ) < 1 / 2 by norm_num) (by norm_num)
  simp only [smul_eq_mul] at this
  have h₁ := t (1 / 2 * k + 1 / 2 * k') (by positivity)
  have h₂ := t' (1 / 2 * k + 1 / 2 * k') (by positivity)
  linarith

end Surpyval.SolvedGompertzCurve

#print axioms Surpyval.SolvedGompertzCurve.gomp_strict
#print axioms Surpyval.SolvedGompertzCurve.gomp_near_tangent
#print axioms Surpyval.SolvedGompertzCurve.gomp_ceiling
