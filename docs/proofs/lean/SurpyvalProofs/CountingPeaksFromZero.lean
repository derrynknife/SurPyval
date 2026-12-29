import SurpyvalProofs.SolvedGompertzKinds
import SurpyvalProofs.LargeShapes
import SurpyvalProofs.GeneralBest
import SurpyvalProofs.CountingPeaksSteps

/-!
# A count that begins at the shape 0

**Theorem 18 (c)** of `docs/proofs/counting_peaks.rst` where every window starts after the age 0 (`l > -∞` in every row): *all is smooth at `b = 0`, and the count begins there*. On the log of the age the hazard is `k e ^ (b y)`, which has a sense for every `b`, 0 and below 0 too: it is the
likelihood of a Gompertz on the logs of the ages, whose strips are in `SolvedGompertzStrips.lean` and `SolvedGompertzKinds.lean`.

* `Row.toLine s`: the row on the logs of its ages, less a number `s` not above any of them, as the ages there are not below 0. The numbers that the page asks for do not depend on `s`: the mean of the log of the age and the slope of the line move by it, one against the other.
* `peaks_from_zero`: the shapes from 0 to `e n` are cut into strips, each of one of the page's three kinds, the first strip with the shape 0 as its end; from `e n` on Theorem 16 holds. Then the Weibull has exactly as many peaks as there are strips of the third kind with a slope above 0
  at the left end and below 0 at the right.
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksFromZero

open SolvedGompertzStrips SolvedGompertzKinds SolvedGompertzPieces SolvedManyPeaksBest CountingPeaksSteps

/-- The row on the logs of its ages, less `s`. -/
noncomputable def _root_.Surpyval.Row.toLine (s : ℝ) (row : Row) : Row where
  seen := match row.seen with
    | .failedAt x => .failedAt (log x - s)
    | .running x => .running (log x - s)
    | .failedBy x => .failedBy (log x - s)
    | .failedBetween a b => .failedBetween (log a - s) (log b - s)
  l := log row.l - s
  r := row.r.map fun x => log x - s
  n := row.n

variable {row : Row} {s : ℝ}

lemma toLine_legal (h : row.Legal) (l0 : 0 < row.l) (hs : s ≤ log row.l) : (row.toLine s).Legal := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, hk⟩ := h
  have l0 : 0 < l := l0
  have le : ∀ {x y : ℝ}, 0 < x → x ≤ y → log x - s ≤ log y - s := fun h1 h2 => sub_le_sub_right (log_le_log h1 h2) s
  have lt : ∀ {x y : ℝ}, 0 < x → x < y → log x - s < log y - s := fun h1 h2 => sub_lt_sub_right (log_lt_log h1 h2) s
  have le' : ∀ {x : ℝ}, 0 < x → (x : WithTop ℝ) ≤ r → ((log x - s : ℝ) : WithTop ℝ) ≤ r.map fun x => log x - s := fun {x} h1 h2 => by
    induction r with
    | top => exact le_top
    | coe r => exact WithTop.coe_le_coe.mpr (le h1 (WithTop.coe_le_coe.mp h2))
  have lt' : ∀ {x : ℝ}, 0 < x → (x : WithTop ℝ) < r → ((log x - s : ℝ) : WithTop ℝ) < r.map fun x => log x - s := fun {x} h1 h2 => by
    induction r with
    | top => exact WithTop.coe_lt_top _
    | coe r => exact WithTop.coe_lt_coe.mpr (lt h1 (WithTop.coe_lt_coe.mp h2))
  refine ⟨hn, sub_nonneg.mpr hs, ?_⟩
  cases seen with
  | failedAt x => exact ⟨lt l0 hk.1, le' (l0.trans hk.1) hk.2⟩
  | running x => exact ⟨le l0 hk.1, lt' (l0.trans_le hk.1) hk.2⟩
  | failedBy x => exact ⟨lt l0 hk.1, le' (l0.trans hk.1) hk.2⟩
  | failedBetween a b => exact ⟨le l0 hk.1, lt (l0.trans_le hk.1) hk.2.1, le' ((l0.trans_le hk.1).trans hk.2.1) hk.2.2⟩

lemma size_line {p q b : ℝ} (hp : 0 < p) (hpq : p ≤ q) (hb : 0 < b) : exp (b * s) * ageSize (log p - s) (log q - s) b = hazSize p q b := by
  rcases hpq.eq_or_lt with e | h
  · subst e; simp [hazSize, ageSize, tiltInt]
  · rw [ageSize_haz (sub_lt_sub_right (log_lt_log hp h) s) hb]
    unfold hazSize
    have e : ∀ {x : ℝ}, 0 < x → exp (b * s) * exp (log x - s) ^ b = x ^ b := fun {x} hx => by
      rw [← exp_mul, ← exp_add, rpow_def_of_pos hx]; congr 1; ring
    rw [mul_div_assoc', mul_sub, e (hp.trans h), e hp]

lemma line_alive (row : Row) : (row.toLine s).aliveAt = log row.aliveAt - s := by obtain ⟨seen, l, r, n⟩ := row; cases seen <;> rfl
lemma line_gone (row : Row) : (row.toLine s).goneBy = row.goneBy.map fun x => log x - s := by obtain ⟨seen, l, r, n⟩ := row; cases seen <;> rfl
lemma line_exact (row : Row) : (row.toLine s).exact = row.exact := by obtain ⟨seen, l, r, n⟩ := row; cases seen <;> rfl
lemma line_l (row : Row) : (row.toLine s).l = log row.l - s := rfl
lemma line_r (row : Row) : (row.toLine s).r = row.r.map fun x => log x - s := rfl
lemma line_n (row : Row) : (row.toLine s).n = row.n := rfl

/-- The part of a row with an end that may be infinite. -/
lemma end_line {p b k : ℝ} {q : WithTop ℝ} (hp : 0 < p) (hpq : (p : WithTop ℝ) < q) (hb : 0 < b) :
    onEnd (fun q => log (1 - exp (-(k * exp (b * s) * ageSize (log p - s) q b)))) (q.map fun x => log x - s) = onEnd (fun q => log (1 - exp (-(k * hazSize p q b)))) q := by
  induction q with
  | top => exact (gEnd_top _).trans (gEnd_top _).symm
  | coe q =>
    have e : k * exp (b * s) * ageSize (log p - s) (log q - s) b = k * hazSize p q b := by rw [mul_assoc, size_line hp (WithTop.coe_lt_coe.mp hpq).le hb]
    rw [WithTop.map_coe, gEnd_coe, gEnd_coe, e]

lemma known_line {a b k : ℝ} (hk : 0 < k) : log (k * exp (b * s)) + b * (log a - s) = log k + b * log a := by
  rw [log_mul hk.ne' (exp_pos _).ne', log_exp]; ring

/-- What a row adds is the same on the line, but for the log of an exact age. -/
lemma value_line (h : row.Legal) (l0 : 0 < row.l) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) : row.valueAt b k = (row.toLine s).gValue b (k * exp (b * s)) - row.n * (row.exact * log row.aliveAt) := by
  obtain ⟨hn, -, hla, hag, hlr, -⟩ := row.parts h
  have a0 := l0.trans_le hla
  have z : k * exp (b * s) * ageSize (log row.l - s) (log row.aliveAt - s) b = k * hazSize row.l row.aliveAt b := by rw [mul_assoc, size_line l0 hla hb]
  have v : (row.toLine s).gValue b (k * exp (b * s)) = row.n * (row.exact * (log k + b * log row.aliveAt) - k * hazSize row.l row.aliveAt b + onEnd (fun q => log (1 - exp (-(k * hazSize row.aliveAt q b)))) row.goneBy -
      onEnd (fun r => log (1 - exp (-(k * hazSize row.l r b)))) row.r) := by
    unfold Row.gValue
    rw [line_alive, line_gone, line_exact, line_l, line_r, line_n, end_line a0 hag hb, end_line l0 hlr hb, known_line hk, z]
  rw [v]; unfold Row.valueAt; ring

variable {rows : List Row}

/-- (D) of the rows is (D) of the rows on the line. -/
lemma apart_line (l0 : ∀ row ∈ rows, 0 < row.l) (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (s : ℝ) : Apart (rows.map (Row.toLine s)) := by
  obtain ⟨a, e, ⟨r1, m1, h1, h2⟩, ⟨r2, m2, h3, h4⟩, hh⟩ := hD
  have a0 : 0 < a := (l0 r1 m1).trans h2
  have e0 : 0 < e := by
    have hl := h r2 m2
    have l1 := l0 r2 m2
    obtain ⟨seen, l, r, n⟩ := r2
    obtain ⟨-, -, hk⟩ := hl
    have l1 : 0 < l := l1
    cases seen with
    | failedAt x => obtain rfl : x = e := WithTop.coe_injective h3; exact l1.trans hk.1
    | running x =>
      change r = (e : WithTop ℝ) at h3
      change (e : WithTop ℝ) < r at h4
      rw [h3] at h4; exact absurd h4 (lt_irrefl _)
    | failedBy x => obtain rfl : x = e := WithTop.coe_injective h3; exact l1.trans hk.1
    | failedBetween a x => obtain rfl : x = e := WithTop.coe_injective h3; exact (l1.trans_le hk.1).trans hk.2.1
  refine ⟨log a - s, log e - s, ⟨_, List.mem_map_of_mem m1, ?_, sub_lt_sub_right (log_lt_log (l0 r1 m1) h2) s⟩, ⟨_, List.mem_map_of_mem m2, ?_, ?_⟩, ?_⟩
  · rw [start_eq, line_alive, ← start_eq, h1]
  · have : (r2.toLine s).stop = r2.stop.map fun x => log x - s := by obtain ⟨seen, l, r, n⟩ := r2; cases seen <;> rfl
    rw [this, h3]; rfl
  · rw [line_r]
    generalize r2.r = r at *
    induction r with
    | top => exact WithTop.coe_lt_top _
    | coe r => exact WithTop.coe_lt_coe.mpr (sub_lt_sub_right (log_lt_log e0 (WithTop.coe_lt_coe.mp h4)) s)
  · refine hh.imp (fun c => sub_lt_sub_right (log_lt_log e0 c) s) fun ⟨c, k⟩ => ⟨by rw [c], fun row hr => ?_⟩
    obtain ⟨r, hm, rfl⟩ := List.mem_map.mp hr
    rw [line_exact]; exact k r hm

/-- The scale and the shape against the shape and the factor of the hazard on the line. -/
noncomputable def toFactor (s : ℝ) : OpenPartialHomeomorph (ℝ × ℝ) (ℝ × ℝ) where
  toFun q := (q.2, q.2 * q.1 ^ (-q.2) * exp (q.2 * s))
  invFun p := (scaleAt p.1 (p.2 * exp (-(p.1 * s)) / p.1), p.1)
  source := Ioi 0 ×ˢ Ioi 0
  target := Ioi 0 ×ˢ Ioi 0
  map_source' := fun q hq => ⟨hq.2, mul_pos (mul_pos hq.2 (rpow_pos_of_pos hq.1 _)) (exp_pos _)⟩
  map_target' := fun p hp => ⟨rpow_pos_of_pos (div_pos (mul_pos hp.2 (exp_pos _)) hp.1) _, hp.1⟩
  left_inv' := fun q hq => by
    have h2 : q.2 ≠ 0 := ne_of_gt hq.2
    refine Prod.ext ?_ rfl
    show scaleAt q.2 (q.2 * q.1 ^ (-q.2) * exp (q.2 * s) * exp (-(q.2 * s)) / q.2) = q.1
    rw [mul_assoc _ (exp _), ← exp_add, add_neg_cancel, exp_zero, mul_one, mul_div_cancel_left₀ _ h2]; exact scaleAt_rate hq.1 hq.2
  right_inv' := fun p hp => by
    have h1 : p.1 ≠ 0 := ne_of_gt hp.1
    refine Prod.ext rfl ?_
    show p.1 * scaleAt p.1 (p.2 * exp (-(p.1 * s)) / p.1) ^ (-p.1) * exp (p.1 * s) = p.2
    rw [rate_scaleAt hp.1 (div_pos (mul_pos hp.2 (exp_pos _)) hp.1), mul_div_cancel₀ _ h1, mul_assoc, ← exp_add, neg_add_cancel, exp_zero, mul_one]
  open_source := isOpen_Ioi.prod isOpen_Ioi
  open_target := isOpen_Ioi.prod isOpen_Ioi
  continuousOn_toFun := fun q hq => by
    have c1 : ContinuousAt (fun q : ℝ × ℝ => q.2 * q.1 ^ (-q.2)) q := continuousAt_snd.mul (continuousAt_fst.rpow continuousAt_snd.neg (Or.inl (ne_of_gt hq.1)))
    have c2 : ContinuousAt (fun q : ℝ × ℝ => exp (q.2 * s)) q := by fun_prop
    exact (continuousAt_snd.prodMk (c1.mul c2)).continuousWithinAt
  continuousOn_invFun := fun p hp => by
    have h1 : p.1 ≠ 0 := ne_of_gt hp.1
    have h2 : p.2 * exp (-(p.1 * s)) / p.1 ≠ 0 := (div_pos (mul_pos hp.2 (exp_pos _)) hp.1).ne'
    have c1 : ContinuousAt (fun p : ℝ × ℝ => p.2 * exp (-(p.1 * s)) / p.1) p := ContinuousAt.div (continuousAt_snd.mul (Real.continuous_exp.comp ((continuous_fst.mul continuous_const).neg)).continuousAt) continuousAt_fst h1
    exact ((c1.rpow (continuousAt_const.div continuousAt_fst h1) (Or.inl h2)).prodMk continuousAt_fst).continuousWithinAt

/-- A peak of the Weibull is one of the curve on the line, at the same shape. -/
lemma peak_line (h : ∀ row ∈ rows, row.Legal) (l0 : ∀ row ∈ rows, 0 < row.l) (hs : ∀ row ∈ rows, s ≤ log row.l) {q : ℝ × ℝ} (hq : q ∈ Ioi (0:ℝ) ×ˢ Ioi (0:ℝ)) :
    IsPeak rows q.1 q.2 ↔ GPeak (rows.map (Row.toLine s)) q.2 (q.2 * q.1 ^ (-q.2) * exp (q.2 * s)) := by
  have h' : ∀ row ∈ rows.map (Row.toLine s), row.Legal := fun row hr => by obtain ⟨r, hm, rfl⟩ := List.mem_map.mp hr; exact toLine_legal (h r hm) (l0 r hm) (hs r hm)
  set f : ℝ × ℝ → ℝ := fun z => gompLogLik (rows.map (Row.toLine s)) z.1 z.2 with hf
  set C := sumRows rows fun row => row.n * (row.exact * log row.aliveAt)
  have e : ∀ q : ℝ × ℝ, q ∈ Ioi (0:ℝ) ×ˢ Ioi (0:ℝ) → f (toFactor s q) = logLik rows q.1 q.2 + C := fun q hq => by
    have k0 : 0 < q.2 * q.1 ^ (-q.2) := mul_pos hq.2 (rpow_pos_of_pos hq.1 _)
    have a := logLik_sumRows h hq.2 k0
    rw [rateLik, mul_div_cancel_left₀ _ (ne_of_gt hq.2), scaleAt_rate hq.1 hq.2] at a
    show gompLogLik (rows.map (Row.toLine s)) q.2 (q.2 * q.1 ^ (-q.2) * exp (q.2 * s)) = _
    rw [gompLogLik_eq h' q.2 (mul_pos k0 (exp_pos _)), a, ← sub_eq_iff_eq_add]
    unfold sumRows
    rw [List.map_map, ← sumRows, ← sumRows, ← sumRows_sub]
    exact (sumRows_congr fun row hr => value_line (s := s) (h row hr) (l0 row hr) hq.2 k0).symm
  have o : ∀ᶠ y in 𝓝 q, y ∈ Ioi (0:ℝ) ×ˢ Ioi (0:ℝ) := (isOpen_Ioi.prod isOpen_Ioi).mem_nhds hq
  have one : IsPeak rows q.1 q.2 ↔ IsPeakOf (f ∘ toFactor s) (toFactor s).source q := by
    constructor
    · rintro ⟨-, -, ev⟩
      refine ⟨hq, ev.mono fun y hy my hne => ?_⟩
      show f (toFactor s y) < f (toFactor s q)
      rw [e y my, e q hq]; linarith [hy hne]
    · rintro ⟨-, ev⟩
      refine ⟨hq.1, hq.2, ?_⟩
      filter_upwards [ev, o] with y hy my hne
      have h1 : f (toFactor s y) < f (toFactor s q) := hy my hne
      rw [e y my, e q hq] at h1; linarith
  rw [one, GeneralBest.isPeakOf_comp (toFactor s) hq]
  have m : toFactor s q ∈ Ioi (0:ℝ) ×ˢ Ioi (0:ℝ) := (toFactor s).map_source hq
  constructor
  · rintro ⟨-, ev⟩
    refine ⟨m.2, ?_⟩
    filter_upwards [ev, (isOpen_Ioi.prod isOpen_Ioi).mem_nhds m] with y hy my _ hne using hy my hne
  · rintro ⟨-, ev⟩
    exact ⟨m, ev.mono fun y hy my hne => hy my.2 hne⟩

/-- **The first kind** of the page on the line: no point of the strip with a shape above 0 has both slopes 0. -/
def GFirstKind (rows : List Row) (u v : ℝ) : Prop := ∀ b ∈ Icc u v, 0 < b → ∀ k, 0 < k → gRateSum rows b k = 0 → ¬∀ φ, gLineSum rows φ b k = 0

/-- **Theorem 18 (c)** of counting_peaks.rst, with the count begun at the shape 0. Every window starts after the age 0, and (D) holds of the rows. `s` is a number not above the log of any start of a window. The shapes from 0 to `e n` are cut into strips, each of the first, second or third kind, by the
slopes on the log of the age, which have a sense at the shape 0; from `e n` on the hypothesis of Theorem 16 holds. Then there are as many peaks as there are strips of the third kind with a slope above 0 at the left end and below 0 at the right. -/
theorem peaks_from_zero (h : ∀ row ∈ rows, row.Legal) (l0 : ∀ row ∈ rows, 0 < row.l) (hs : ∀ row ∈ rows, s ≤ log row.l) (hA : Apart rows) {P T g : ℝ} (e φ L R : ℕ → ℝ) {n : ℕ} (hn : 0 < n) (order : ∀ i < n, e i < e (i + 1)) (e0 : e 0 = 0)
    (hE : EndsAt rows P T g) (large : SteepEnough rows P T g (e n))
    (strips : ∀ i < n, GFirstKind (rows.map (Row.toLine s)) (e i) (e (i + 1)) ∨ GSecondKind (rows.map (Row.toLine s)) (e i) (e (i + 1)) ∨ GThirdKind (rows.map (Row.toLine s)) (φ i) (e i) (e (i + 1)) (L i) (R i)) :
    {p : ℝ × ℝ | IsPeak rows p.1 p.2}.encard = {i | i < n ∧ GThirdKind (rows.map (Row.toLine s)) (φ i) (e i) (e (i + 1)) (L i) (R i) ∧ 0 < L i ∧ R i < 0}.encard := by
  have hD := apart_line l0 h hA s
  set rows' := rows.map (Row.toLine s) with hr'
  have h' : ∀ row ∈ rows', row.Legal := fun row hr => by obtain ⟨r, hm, rfl⟩ := List.mem_map.mp hr; exact toLine_legal (h r hm) (l0 r hm) (hs r hm)
  set Z : Set ℝ := {b | 0 < b ∧ ∃ k, GPeak rows' b k} with hZ
  have pos : ∀ i ≤ n, 0 ≤ e i := fun i => by
    induction i with
    | zero => exact fun _ => e0.ge
    | succ i ih => exact fun hi => (ih (by omega)).trans (order i (by omega)).le
  -- from a peak on the line to one of the Weibull
  have back : ∀ b k, 0 < b → GPeak rows' b k → ∃ alpha, IsPeak rows alpha b ∧ b * alpha ^ (-b) * exp (b * s) = k := fun b k hb hp => by
    have m : (b, k) ∈ (toFactor s).target := ⟨hb, hp.1⟩
    have r := (toFactor s).right_inv m
    have src := (toFactor s).map_target m
    set q := (toFactor s).symm (b, k) with hq
    have r1 : q.2 = b := congrArg Prod.fst r
    have r2 : q.2 * q.1 ^ (-q.2) * exp (q.2 * s) = k := congrArg Prod.snd r
    refine ⟨q.1, ?_, by rw [← r1]; exact r2⟩
    have := (peak_line h l0 hs src).mpr (by rw [r2, r1]; exact hp)
    rwa [r1] at this
  have flat : ∀ b k, GPeak rows' b k → 0 < k ∧ gRateSum rows' b k = 0 ∧ ∀ φ, gLineSum rows' φ b k = 0 := fun b k hp =>
    ⟨(g_peak_on_curve h' hp 0).1, (g_peak_on_curve h' hp 0).2.1, fun φ => (g_peak_on_curve h' hp φ).2.2⟩
  -- the peaks are one to one with their shapes
  have shapes : {p : ℝ × ℝ | IsPeak rows p.1 p.2}.encard = Z.encard := by
    have inj : InjOn Prod.snd {p : ℝ × ℝ | IsPeak rows p.1 p.2} := fun p hp q hq hpq => by
      have mp : p ∈ Ioi (0:ℝ) ×ˢ Ioi (0:ℝ) := ⟨hp.1, hp.2.1⟩
      have mq : q ∈ Ioi (0:ℝ) ×ˢ Ioi (0:ℝ) := ⟨hq.1, hq.2.1⟩
      have a := flat _ _ ((peak_line h l0 hs mp).mp hp)
      have b := flat _ _ ((peak_line h l0 hs mq).mp hq)
      have hpq : p.2 = q.2 := hpq
      refine (toFactor s).injOn mp mq (Prod.ext hpq ?_)
      show p.2 * p.1 ^ (-p.2) * exp (p.2 * s) = q.2 * q.1 ^ (-q.2) * exp (q.2 * s)
      set k := p.2 * p.1 ^ (-p.2) * exp (p.2 * s)
      set k' := q.2 * q.1 ^ (-q.2) * exp (q.2 * s)
      rw [hpq] at a
      have u := g_best_rate h' hD (b := q.2) (c₀ := log k) (by rw [exp_log a.1]; exact a.2.1)
      rcases lt_trichotomy (log k') (log k) with c | c | c
      · have := u.2.1 _ c; rw [exp_log b.1, b.2.1] at this; exact absurd this (lt_irrefl _)
      · exact (log_injOn_pos b.1 a.1 c).symm
      · have := u.2.2 _ c; rw [exp_log b.1, b.2.1] at this; exact absurd this (lt_irrefl _)
    rw [← inj.encard_image]
    congr 1; ext b; constructor
    · rintro ⟨p, hp, rfl⟩
      exact ⟨hp.2.1, _, (peak_line h l0 hs ⟨hp.1, hp.2.1⟩).mp hp⟩
    · rintro ⟨hb, k, hk⟩
      obtain ⟨alpha, ha, -⟩ := back b k hb hk
      exact ⟨(alpha, b), ha, rfl⟩
  rw [shapes]
  refine count_steps hn order (fun b hb => ?_) (fun i hi hP => ?_) fun i hi hP b hb hin => ?_
  · obtain ⟨b0, k, hk⟩ := hb
    refine ⟨by rw [e0]; exact b0.le, ?_⟩
    by_contra hc
    obtain ⟨alpha, ha, -⟩ := back b k b0 hk
    exact no_flat_large h hE large (not_le.mp hc).le (mul_pos b0 (rpow_pos_of_pos ha.1 _)) (peak_flatAt h ha)
  · obtain ⟨third, sg⟩ := hP
    obtain ⟨cv, ov⟩ := g_third_is_curved h' hD (order i hi) third
    obtain ⟨beta, κ, hp, hin, only⟩ := (g_peaks_on_strip h' hD cv).1 (ov.mpr sg)
    exact ⟨beta, hin, ⟨(pos i hi.le).trans_lt hin.1, κ, hp⟩, fun y ⟨_, k, hk⟩ hy => (only y k hk hy).1⟩
  · obtain ⟨b0, k, hk⟩ := hb
    obtain ⟨k0, f1, f2⟩ := flat b k hk
    rcases strips i hi with c | ⟨ψ, m, c₀, σ, μ, f, q₁, q₂, r₁, r₂, data, no⟩ | c
    · exact c b hin b0 k k0 f1 f2
    · obtain ⟨x, hx, -, hkx⟩ := g_best_near h' data hD hin k0 f1
      have := g_slope_in_range h' data hin hx
      rw [← hkx, f2 ψ] at this; exact no this
    · obtain ⟨cv, ov⟩ := g_third_is_curved h' hD (order i hi) c
      exact (g_peaks_on_strip h' hD cv).2 (fun o => hP ⟨c, ov.mp o⟩) b k hk hin

end Surpyval.CountingPeaksFromZero

#print axioms Surpyval.CountingPeaksFromZero.peaks_from_zero
