import SurpyvalProofs.LateEntryPH

/-!
# Late entry, with units found failed and ranges

`WeibullPH` with rows of any kind, each unit under watch from an age of its own, any number of covariates of full rank, and no window with
an end. Some failure has a known age.

* If one unit that was watched from the start failed at a known age, there is a best answer exactly if no rule explains every row and the
  covariates do not separate the rows (`ph_best_iff_one_from_start`).
* If every unit came late and those two conditions hold, there is a best answer exactly if some regression is as high as every law whose hazard is
  constant in the log of the age (`ph_best_iff_reaches_edge`). It is enough that the likelihood rises from the best of these
  (`ph_best_of_rises`).

These are Corollary 4 and Theorem 15 (a) and (b) of `docs/proofs/truncated_regressions.rst` for the Weibull. How many peaks there are is not said: with
units found failed or ranges the log-likelihood is not concave in the parameters used here.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

variable {p : ℕ}

/-! ## A row in one formula -/

/-- The age up to which the unit is known to have lived. -/
def Row.lived (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => x
  | .running x => x
  | .failedBy _ => row.l
  | .failedBetween a _ => a

/-- The cumulative hazard from the age `x` to `y` at the shape `b`, for `b * alpha ^ (-b) = 1`. At the shape 0 it is its limit. -/
noncomputable def cum (x y b : ℝ) : ℝ := if b = 0 then log y - log x else (y ^ b - x ^ b) / b

/-- What a row adds, at the shape `e.1`: a failure at a known age its log hazard; each unit the hazard it lived through; one that failed in a range the log
of the chance to fail there. -/
noncomputable def anyRow (r : PHRow p) (e : ℝ × ℝ × (Fin p → ℝ)) : ℝ :=
  r.row.failed * (place r e + e.1 * log r.row.last - log r.row.last) -
    r.row.n * (exp (place r e) * cum r.row.l r.row.lived e.1) +
    r.row.found * log (1 - exp (-(exp (place r e) * cum r.row.lived r.row.last e.1)))

noncomputable def anyLik (rows : List (PHRow p)) (e : ℝ × ℝ × (Fin p → ℝ)) : ℝ :=
  (rows.map fun r => anyRow r e).sum

lemma cum_pos {x y b : ℝ} (hx : 0 ≤ x) (hxy : x < y) (hb : 0 < b) : 0 < cum x y b := by
  unfold cum; rw [ite_eq_right hb.ne']
  exact div_pos (sub_pos.mpr (rpow_lt_rpow hx hxy hb)) hb

lemma cum_self (x b : ℝ) : cum x x b = 0 := by unfold cum; split_ifs <;> simp

/-- the facts on a legal row that are used below -/
lemma any_ages {row : Row} (h : row.Legal) (hr : row.r = ⊤) :
    0 < row.n ∧ 0 ≤ row.l ∧ row.l ≤ row.lived ∧ row.lived ≤ row.last ∧
    (0 < row.found → row.lived < row.last) ∧ (0 < row.failed → row.l < row.lived ∧ row.lived = row.last) ∧
    (row.found = 0 ∨ row.found = row.n) ∧ (row.failed = 0 ∨ row.failed = row.n) ∧
    (row.StartsInside ↔ row.l < row.lived) ∧ (row.EndsInside ↔ 0 < row.found + row.failed) := by
  obtain ⟨seen, l, r, n⟩ := row
  subst hr
  obtain ⟨hn, hl, h⟩ := h
  have hn : 0 < n := hn
  cases seen with
  | failedAt x =>
    have h1 : l < x := h.1
    refine ⟨hn, hl, h1.le, le_rfl, fun h => absurd h (lt_irrefl _), fun _ => ⟨h1, rfl⟩, Or.inl rfl, Or.inr rfl,
      Iff.rfl, ?_⟩
    simp [Row.EndsInside, Row.found, Row.failed, hn]
  | running x =>
    refine ⟨hn, hl, h.1, le_rfl, fun h => absurd h (lt_irrefl _), fun h => absurd h (lt_irrefl _), Or.inl rfl,
      Or.inl rfl, Iff.rfl, ?_⟩
    simp [Row.EndsInside, Row.found, Row.failed]
  | failedBy x =>
    have h1 : l < x := h.1
    refine ⟨hn, hl, le_rfl, h1.le, fun _ => h1, fun h => absurd h (lt_irrefl _), Or.inr rfl, Or.inl rfl, ?_, ?_⟩
    · simp [Row.StartsInside, Row.lived]
    · simp [Row.EndsInside, Row.found, Row.failed, hn]
  | failedBetween a b =>
    refine ⟨hn, hl, h.1, h.2.1.le, fun _ => h.2.1, fun h => absurd h (lt_irrefl _), Or.inr rfl, Or.inl rfl, Iff.rfl, ?_⟩
    simp [Row.EndsInside, Row.found, Row.failed, hn]

lemma row_any {r : PHRow p} (h : r.row.Legal) (hr : r.row.r = ⊤) {e : ℝ × ℝ × (Fin p → ℝ)} (hb : 0 < e.1) :
    r.row.logLik (scaleOf (e.1, place r e)) e.1 = anyRow r e := by
  obtain ⟨⟨seen, l, r', n⟩, z⟩ := r
  have hr : r' = ⊤ := hr
  subst hr
  obtain ⟨hn, hl, h⟩ := h
  have hl : 0 ≤ l := hl
  generalize hw : place _ e = w
  unfold anyRow
  rw [hw]
  generalize e.1 = b at hb ⊢
  have hlam : 0 < exp w / b := by positivity
  have mass : ∀ x y : ℝ, logMass ((y ^ b - x ^ b : ℝ) : WithTop ℝ) (exp w / b) =
      log (1 - exp (-(exp w * cum x y b))) := by
    intro x y
    show log (1 - exp (-((y ^ b - x ^ b) * (exp w / b)))) = _
    unfold cum; rw [ite_eq_right hb.ne']; congr 4; ring
  cases seen with
  | failedAt x =>
    have hx : 0 < x := lt_of_le_of_lt hl h.1
    simp only [Row.logLik, Row.seenChance, Row.windowChance, Row.failed, Row.found, Row.last, Row.lived, scaleOf]
    rw [log_dens_scaleAt hb hlam hx, log_between_scaleAt hb hlam hl (WithTop.coe_lt_top l),
      log_div (exp_ne_zero _) hb.ne', log_exp, log_div (by positivity) hx.ne',
      log_mul hb.ne' (by positivity), log_rpow hx]
    simp only [gap, logMass, cum, ite_eq_right hb.ne']
    field_simp; ring
  | running x =>
    have hx : 0 ≤ x := hl.trans h.1
    simp only [Row.logLik, Row.seenChance, Row.windowChance, Row.failed, Row.found, Row.last, Row.lived, scaleOf]
    rw [log_between_scaleAt hb hlam hx (WithTop.coe_lt_top x),
      log_between_scaleAt hb hlam hl (WithTop.coe_lt_top l)]
    simp only [gap, logMass, cum, ite_eq_right hb.ne']
    field_simp; ring
  | failedBy x =>
    simp only [Row.logLik, Row.seenChance, Row.windowChance, Row.failed, Row.found, Row.last, Row.lived, scaleOf]
    rw [log_between_scaleAt hb hlam hl (WithTop.coe_lt_coe.mpr h.1),
      log_between_scaleAt hb hlam hl (WithTop.coe_lt_top l)]
    simp only [gap]
    rw [mass, cum_self]
    simp only [logMass]; ring
  | failedBetween a c =>
    have ha : 0 ≤ a := hl.trans h.1
    simp only [Row.logLik, Row.seenChance, Row.windowChance, Row.failed, Row.found, Row.last, Row.lived, scaleOf]
    rw [log_between_scaleAt hb hlam ha (WithTop.coe_lt_coe.mpr h.2.1),
      log_between_scaleAt hb hlam hl (WithTop.coe_lt_top l)]
    simp only [gap]
    rw [mass]
    have e1 : exp w * cum l a b = a ^ b * (exp w / b) - l ^ b * (exp w / b) := by
      unfold cum; rw [ite_eq_right hb.ne']; ring
    rw [e1]
    simp only [logMass]; ring

section
variable {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤)
include h ht

lemma phLogLik_eq_any {e : ℝ × ℝ × (Fin p → ℝ)} (he : 0 < e.1) :
    phLogLik rows (scaleOf (e.1, e.2.1)) e.1 e.2.2 = anyLik rows e := by
  unfold phLogLik anyLik
  refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
  rw [phScale_followed he, ← row_any (h r hr) (ht r hr) he]
  rfl

lemma phLogLik_eq_any' {a b : ℝ} (g : Fin p → ℝ) (ha : 0 < a) (hb : 0 < b) :
    phLogLik rows a b g = anyLik rows (b, log (b * a ^ (-b)), g) := by
  rw [← phLogLik_eq_any h ht (e := (b, log (b * a ^ (-b)), g)) hb]
  simp only
  rw [scaleOf_chart a b ha hb]

lemma phBest_of_any {e : ℝ × ℝ × (Fin p → ℝ)} (he : 0 < e.1)
    (hmax : ∀ e' : ℝ × ℝ × (Fin p → ℝ), 0 < e'.1 → anyLik rows e' ≤ anyLik rows e) :
    IsPHBest rows (scaleOf (e.1, e.2.1)) e.1 e.2.2 := by
  refine ⟨scaleOf_pos he, he, fun a b g ha hb => ?_⟩
  rw [phLogLik_eq_any h ht he, phLogLik_eq_any' h ht g ha hb]
  exact hmax (b, log (b * a ^ (-b)), g) hb

lemma any_of_phBest {a b : ℝ} {g : Fin p → ℝ} (hbest : IsPHBest rows a b g)
    {e : ℝ × ℝ × (Fin p → ℝ)} (he : 0 < e.1) : anyLik rows e ≤ anyLik rows (b, log (b * a ^ (-b)), g) := by
  rw [← phLogLik_eq_any h ht he, ← phLogLik_eq_any' h ht g hbest.1 hbest.2.1]
  exact hbest.2.2 _ _ _ (scaleOf_pos (p := (e.1, e.2.1)) he) he

/-! ## If a rule explains every row, or some mix is one-sided -/

omit h ht in
/-- along a rule the hazards from `x` to `y` -/
lemma cum_rule {x y s t : ℝ} (hx : 0 ≤ x) (hy : 0 < y) (hs : 0 < s) :
    exp (log s - s * t) * cum x y s = exp (s * (log y - t)) * (1 - (x / y) ^ s) := by
  unfold cum
  rw [ite_eq_right hs.ne', exp_sub, exp_log hs, div_rpow hx hy.le,
    show s * (log y - t) = log y * s + -(s * t) by ring, exp_add, ← rpow_def_of_pos hy, exp_neg]
  have := (rpow_pos_of_pos hy s).ne'
  field_simp

/-- With a failure at a known age and a rule that explains every row the log-likelihood has no upper limit. -/
lemma none_if_rule_any (hd : ∃ r ∈ rows, ∃ x, r.row.seen = .failedAt x) (hr : RuleExplains rows) :
    ¬∃ a b g, IsPHBest rows a b g := by
  rintro ⟨a, b, g, hbest⟩
  obtain ⟨c, kappa, hr⟩ := hr
  set K := anyLik rows (b, log (b * a ^ (-b)), g) with hK
  -- the law closes in on the rule
  set e := fun s : ℝ => ((s, log s - s * c, -s • kappa) : ℝ × ℝ × (Fin p → ℝ)) with he
  have pl : ∀ (r : PHRow p) (s : ℝ), place r (e s) = log s - s * (c + kappa ⬝ᵥ r.z) := by
    intro r s; simp only [he, place, smul_dotProduct, smul_eq_mul]; ring
  have low : ∀ r ∈ rows, ∃ C, ∀ s, 1 ≤ s → r.row.failed * log s - C ≤ anyRow r (e s) := by
    intro r hrow
    obtain ⟨hn, hl, h1, h2, h3, h4, h5, h6, h7, h8⟩ := any_ages (h r hrow) (ht r hrow)
    have hex := hr r hrow
    set t := c + kappa ⬝ᵥ r.z with htt
    -- the unit lived to an age not beyond the rule's, and failed not before it
    have lt : r.row.l < r.row.lived → log r.row.lived ≤ t := by
      intro hlt
      have : r.row.lived ≤ exp t := by
        obtain ⟨⟨seen, l, r', n⟩, z⟩ := r
        cases seen with
        | failedAt x => exact hex.1
        | running x => exact hex hlt
        | failedBy x => exact absurd hlt (lt_irrefl _)
        | failedBetween u v => exact hex.1 hlt
      rw [log_le_iff_le_exp (lt_of_le_of_lt hl hlt)]; exact this
    have ge : 0 < r.row.found + r.row.failed → t ≤ log r.row.last := by
      intro hpos
      have hx : 0 < r.row.last := by
        rcases h5 with h5 | h5
        · exact lt_of_le_of_lt hl ((h4 (by linarith)).2 ▸ (h4 (by linarith)).1)
        · exact lt_of_le_of_lt (hl.trans h1) (h3 (by linarith))
      rw [le_log_iff_exp_le hx]
      have hrt := ht r hrow
      obtain ⟨⟨seen, l, r', n⟩, z⟩ := r
      have hrt : r' = ⊤ := hrt
      subst hrt
      cases seen with
      | failedAt x => exact hex.2 (WithTop.coe_lt_top x)
      | running x => simp [Row.found, Row.failed] at hpos
      | failedBy x => exact hex (WithTop.coe_lt_top x)
      | failedBetween u v => exact hex.2 (WithTop.coe_lt_top v)
    set q := 1 - r.row.lived / r.row.last
    refine ⟨r.row.failed * log r.row.last + r.row.n + r.row.found * -log (1 - exp (-q)), fun s hs => ?_⟩
    have hs0 : 0 < s := by linarith
    unfold anyRow
    rw [pl]
    have e1 : (e s).1 = s := rfl
    rw [e1]
    -- the hazard lived through is at most 1
    have b1 : exp (log s - s * t) * cum r.row.l r.row.lived s ≤ 1 := by
      rcases h1.eq_or_lt with h' | h'
      · rw [← h', cum_self]; simp
      · have hx := lt_of_le_of_lt hl h'
        rw [cum_rule hl hx hs0]
        have k1 : exp (s * (log r.row.lived - t)) ≤ 1 := by
          rw [exp_le_one_iff]; exact mul_nonpos_of_nonneg_of_nonpos hs0.le (by linarith [lt h'])
        have k2 : 0 ≤ (r.row.l / r.row.lived) ^ s := rpow_nonneg (div_nonneg hl hx.le) _
        nlinarith [exp_pos (s * (log r.row.lived - t))]
    -- the failure at a known age is at the rule
    have b2 : r.row.failed * (log s - s * t + s * log r.row.last - log r.row.last) =
        r.row.failed * (log s - log r.row.last) := by
      rcases h6 with h6 | h6
      · rw [h6]; ring
      · have hpos : 0 < r.row.failed := by rw [h6]; exact hn
        have hf0 : 0 ≤ r.row.found := by rcases h5 with h5 | h5 <;> linarith
        have k := h4 hpos
        have k1 := lt k.1
        have k2 := ge (by linarith)
        rw [k.2] at k1
        rw [le_antisymm k2 k1]; ring
    -- the chance to fail in the range stays away from 0
    have b3 : r.row.found * log (1 - exp (-q)) ≤
        r.row.found * log (1 - exp (-(exp (log s - s * t) * cum r.row.lived r.row.last s))) := by
      rcases h5 with h5 | h5
      · rw [h5]; simp
      · have hpos : 0 < r.row.found := by rw [h5]; exact hn
        have hlt := h3 hpos
        have hlv := hl.trans h1
        have hx := lt_of_le_of_lt hlv hlt
        have hq : 0 < q := by simp only [q]; rw [sub_pos, div_lt_one hx]; exact hlt
        have hf0 : 0 ≤ r.row.failed := by rcases h6 with h6 | h6 <;> linarith
        have k1 : 1 ≤ exp (s * (log r.row.last - t)) :=
          one_le_exp (mul_nonneg hs0.le (by linarith [ge (by linarith)]))
        have k2 : (r.row.lived / r.row.last) ^ s ≤ r.row.lived / r.row.last := by
          have := rpow_le_rpow_of_exponent_ge' (div_nonneg hlv hx.le) ((div_le_one hx).mpr hlt.le) zero_le_one hs
          rwa [rpow_one] at this
        have k3 : q ≤ exp (log s - s * t) * cum r.row.lived r.row.last s := by
          rw [cum_rule hlv hx hs0]; simp only [q] at hq ⊢; nlinarith
        refine mul_le_mul_of_nonneg_left (log_le_log ?_ ?_) hpos.le
        · have : exp (-q) < 1 := by rw [exp_lt_one_iff]; linarith
          linarith
        · linarith [exp_le_exp.mpr (neg_le_neg k3)]
    rw [b2]
    linarith [mul_le_mul_of_nonneg_left b1 hn.le]
  -- all rows together
  have all : ∃ C, ∀ s, 1 ≤ s → (rows.map fun r => r.row.failed).sum * log s - C ≤ anyLik rows (e s) := by
    unfold anyLik
    clear hK hbest hd h ht hr
    induction rows with
    | nil => exact ⟨0, fun s _ => by simp⟩
    | cons r rows ih =>
      obtain ⟨C1, k1⟩ := low r List.mem_cons_self
      obtain ⟨C2, k2⟩ := ih fun r hr => low r (List.mem_cons_of_mem _ hr)
      refine ⟨C1 + C2, fun s hs => ?_⟩
      simp only [List.map_cons, List.sum_cons]
      linarith [k1 s hs, k2 s hs]
  obtain ⟨C, all⟩ := all
  have hD : 0 < (rows.map fun r => r.row.failed).sum := by
    obtain ⟨r, hrow, x, hx⟩ := hd
    have := List.sum_lt_sum (l := rows) (fun _ => (0:ℝ)) (fun r => r.row.failed)
      (fun r hrow => by
        rcases (any_ages (h r hrow) (ht r hrow)).2.2.2.2.2.2.2.1 with k | k <;> rw [k]
        exact (h r hrow).1.le)
      ⟨r, hrow, by simp only [Row.failed, hx]; exact (h r hrow).1⟩
    simpa using this
  set D := (rows.map fun r => r.row.failed).sum
  set s := exp (|K + C + 1| / D) with hs
  have hs1 : 1 ≤ s := one_le_exp (by positivity)
  have k1 := all s hs1
  rw [hs, log_exp, mul_div_cancel₀ _ hD.ne'] at k1
  have k2 := any_of_phBest h ht hbest (e := e s) (show 0 < s by linarith)
  linarith [le_abs_self (K + C + 1)]

lemma none_if_oneSided_any (ho : OneSided rows) : ¬∃ a b g, IsPHBest rows a b g := by
  rintro ⟨a, b, g, hbest⟩
  obtain ⟨c, kappa, h1, h2, r, hrow, hs, hne⟩ := ho
  have hb := hbest.2.1
  set c1 := log (b * a ^ (-b))
  have k := any_of_phBest h ht hbest (e := (b, c1 + c, g + kappa)) hb
  refine absurd k (not_le.mpr ?_)
  have move : ∀ r : PHRow p, place r (b, c1 + c, g + kappa) =
      place r (b, c1, g) + (c + kappa ⬝ᵥ r.z) := fun r => by
    simp only [place, add_dotProduct]; ring
  have gain : ∀ r ∈ rows, anyRow r (b, c1, g) ≤ anyRow r (b, c1 + c, g + kappa) ∧
      (r.row.Says → c + kappa ⬝ᵥ r.z ≠ 0 → anyRow r (b, c1, g) < anyRow r (b, c1 + c, g + kappa)) := by
    intro r hrow
    obtain ⟨hn, hl, m1, m2, m3, m4, m5, m6, m7, m8⟩ := any_ages (h r hrow) (ht r hrow)
    have d1 := h1 r hrow
    have d2 := h2 r hrow
    rw [m7] at d1; rw [m8] at d2
    unfold anyRow
    simp only
    rw [move]
    generalize c + kappa ⬝ᵥ r.z = d at d1 d2 ⊢
    generalize place r (b, c1, g) = w
    by_cases hd0 : d = 0
    · rw [hd0, add_zero]; exact ⟨le_rfl, fun _ h => absurd rfl h⟩
    -- either the unit lived, or it failed, and not both
    by_cases hlt : r.row.l < r.row.lived
    · have hd : d < 0 := lt_of_le_of_ne (d1 hlt) hd0
      have hz : r.row.found = 0 ∧ r.row.failed = 0 := by
        by_contra hc
        have : 0 < r.row.found + r.row.failed := by
          rcases m5 with m5 | m5 <;> rcases m6 with m6 | m6 <;> rw [m5, m6] <;> first | linarith | exact absurd ⟨m5, m6⟩ hc
        linarith [d2 this]
      rw [hz.1, hz.2]
      have k := mul_lt_mul_of_pos_left (mul_lt_mul_of_pos_right
        (exp_lt_exp.mpr (show w + d < w by linarith)) (cum_pos hl hlt hb)) hn
      exact ⟨by linarith, fun _ _ => by linarith⟩
    · have e1 : r.row.l = r.row.lived := le_antisymm m1 (not_lt.mp hlt)
      have hz : r.row.failed = 0 := by
        rcases m6 with m6 | m6
        · exact m6
        · exact absurd (m4 (by rw [m6]; exact hn)).1 hlt
      rw [← e1, cum_self, hz]
      rcases m5 with m5 | m5
      · rw [m5]
        refine ⟨by simp, fun hs _ => ?_⟩
        exfalso
        have hrt := ht r hrow
        obtain ⟨⟨seen, l, r', n⟩, z⟩ := r
        cases seen with
        | failedAt x => exact hlt (h _ hrow).2.2.1
        | running x => exact hlt hs
        | failedBy x => exact hn.ne' m5
        | failedBetween u v => exact hn.ne' m5
      · have hpos : 0 < r.row.found := by rw [m5]; exact hn
        have hd : 0 < d := lt_of_le_of_ne (d2 (by linarith)) (Ne.symm hd0)
        have hc : 0 < cum r.row.l r.row.last b := cum_pos hl (e1 ▸ m3 hpos) hb
        have k : log (1 - exp (-(exp w * cum r.row.l r.row.last b))) <
            log (1 - exp (-(exp (w + d) * cum r.row.l r.row.last b))) := by
          have j0 : 0 < exp w * cum r.row.l r.row.last b := by positivity
          have j1 : exp (-(exp w * cum r.row.l r.row.last b)) < 1 := by rw [exp_lt_one_iff]; linarith
          have j2 := mul_lt_mul_of_pos_right (exp_lt_exp.mpr (show w < w + d by linarith)) hc
          apply log_lt_log (by linarith)
          linarith [exp_lt_exp.mpr (neg_lt_neg j2)]
        have k2 := mul_lt_mul_of_pos_left k hpos
        exact ⟨by linarith, fun _ _ => by linarith⟩
  unfold anyLik
  exact List.sum_lt_sum _ _ (fun r hrow => (gain r hrow).1) ⟨r, hrow, (gain r hrow).2 hs hne⟩

end

/-! ## Bounds from above -/

/-- the same unit with only "alive at that age" known of it -/
def Row.alone (row : Row) : Row := ⟨.running row.lived, row.l, ⊤, row.n⟩

/-- how far a row is from being explained, along the direction `(b, w)` -/
noncomputable def offA (row : Row) (b w : ℝ) : ℝ :=
  (if row.l < row.lived then max (b * log row.lived + w) 0 else 0) +
    if 0 < row.found + row.failed then max (-(b * log row.last + w)) 0 else 0

lemma ite_max_nonneg (P : Prop) [Decidable P] (y : ℝ) : 0 ≤ if P then max y 0 else 0 := by
  split_ifs
  · exact le_max_right _ _
  · exact le_rfl

lemma offA_nonneg (row : Row) (b w : ℝ) : 0 ≤ offA row b w :=
  add_nonneg (ite_max_nonneg _ _) (ite_max_nonneg _ _)

lemma offA_scale (row : Row) (b w : ℝ) {t : ℝ} (ht : 0 ≤ t) : offA row (t * b) (t * w) = t * offA row b w := by
  have k : ∀ y : ℝ, max (t * y) 0 = t * max y 0 := fun y => by
    rw [mul_max_of_nonneg _ _ ht, mul_zero]
  have e : ∀ y : ℝ, t * b * y + t * w = t * (b * y + w) := fun y => by ring
  have e' : ∀ y : ℝ, -(t * (b * y + w)) = t * -(b * y + w) := fun y => by ring
  unfold offA
  rw [e, e, e', k, k]
  split_ifs <;> ring

lemma offA_continuous (row : Row) : Continuous fun q : ℝ × ℝ => offA row q.1 q.2 := by
  unfold offA
  split_ifs <;> fun_prop

/-- the part of the bound that does not depend on the point; `M` is the unit's in `Bounded` -/
noncomputable def spareA (row : Row) (M : ℝ) : ℝ := |spare row| + |spare row.alone| + row.n * |M|

/-- what the bounds ask of the hazards at the shape `b` -/
def Bounded (row : Row) (M b : ℝ) : Prop :=
  0 ≤ cum row.l row.lived b ∧
  (row.l < row.lived → reach row.alone * exp (b * log row.lived) / (1 + b) ≤ cum row.l row.lived b) ∧
  (0 < row.found → 0 < cum row.lived row.last b ∧ cum row.lived row.last b ≤ exp (b * log row.last + M))

lemma log_one_sub_exp_le {x : ℝ} (hx : 0 < x) : log (1 - exp (-x)) ≤ log x ∧ log (1 - exp (-x)) ≤ 0 := by
  have h1 : 0 < 1 - exp (-x) := by
    have : exp (-x) < 1 := by rw [exp_lt_one_iff]; linarith
    linarith
  refine ⟨log_le_log h1 (by linarith [add_one_le_exp (-x)]), log_nonpos h1.le (by linarith [exp_pos (-x)])⟩

/-- a row that did not only fail in a range is one of `LateEntryPH.lean` -/
lemma followed_of_found {row : Row} (h : row.Legal) (hr : row.r = ⊤) (h0 : row.found = 0) :
    row.Followed ∧ row.lived = row.last := by
  obtain ⟨seen, l, r, n⟩ := row
  have hn : 0 < n := h.1
  cases seen with
  | failedAt x => exact ⟨⟨hr, x, Or.inl rfl⟩, rfl⟩
  | running x => exact ⟨⟨hr, x, Or.inr rfl⟩, rfl⟩
  | failedBy x => exact absurd h0 hn.ne'
  | failedBetween u v => exact absurd h0 hn.ne'

lemma anyRow_le {r : PHRow p} (h : r.row.Legal) (ht : r.row.r = ⊤) {e : ℝ × ℝ × (Fin p → ℝ)} (hb : 0 ≤ e.1)
    {M : ℝ} (hB : Bounded r.row M e.1) :
    anyRow r e ≤ spareA r.row M + 2 * r.row.n * log (1 + e.1) - r.row.n * offA r.row e.1 (place r e) := by
  obtain ⟨b1, b2, b3⟩ := hB
  obtain ⟨hn, hl, m1, m2, m3, m4, m5, m6, -⟩ := any_ages h ht
  have hw := exp_pos (place r e)
  have H0 : 0 ≤ exp (place r e) * cum r.row.l r.row.lived e.1 := mul_nonneg hw.le b1
  have H1 : r.row.l < r.row.lived → reach r.row.alone * exp (place r e + e.1 * log r.row.lived) / (1 + e.1) ≤
      exp (place r e) * cum r.row.l r.row.lived e.1 := by
    intro hlt
    calc _ = exp (place r e) * (reach r.row.alone * exp (e.1 * log r.row.lived) / (1 + e.1)) := by
          rw [exp_add]; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (b2 hlt) hw.le
  have nM := mul_nonneg hn.le (abs_nonneg M)
  have a1 := abs_nonneg (spare r.row)
  have a2 := abs_nonneg (spare r.row.alone)
  unfold spareA
  by_cases hf : r.row.found = 0
  · obtain ⟨hfol, hll⟩ := followed_of_found h ht hf
    have hre : reach r.row.alone = reach r.row := by
      have e1 : r.row.alone.last = r.row.last := hll
      have e2 : r.row.alone.l = r.row.l := rfl
      unfold reach; rw [e1, e2]
    have k := rowAt_le h hfol hb H0 (by rw [← hre, ← hll]; exact H1)
    have e1 : anyRow r e = rowAt r e (exp (place r e) * cum r.row.l r.row.lived e.1) := by
      unfold anyRow rowAt; rw [hf, zero_mul, add_zero]
    have e2 : offA r.row e.1 (place r e) = offF r.row e.1 (place r e) := by
      unfold offA offF; rw [hf, zero_add, hll]
    rw [e1, e2]
    linarith
  · have hf1 : r.row.found = r.row.n := m5.resolve_left hf
    have hf' : 0 < r.row.found := hf1 ▸ hn
    have hfail : r.row.failed = 0 := by
      rcases m6 with m6 | m6
      · exact m6
      · have := (m4 (by rw [m6]; exact hn)).2
        exact absurd (m3 hf') (by rw [this]; exact lt_irrefl _)
    have h' : r.row.alone.Legal := ⟨hn, hl, m1, WithTop.coe_lt_top _⟩
    have k := rowAt_le (r := ⟨r.row.alone, r.z⟩) (e := e) h' ⟨rfl, _, Or.inr rfl⟩ hb H0 H1
    have e1 : rowAt ⟨r.row.alone, r.z⟩ e (exp (place r e) * cum r.row.l r.row.lived e.1) =
        -(r.row.n * (exp (place r e) * cum r.row.l r.row.lived e.1)) := by
      have : (⟨r.row.alone, r.z⟩ : PHRow p).row.failed = 0 := rfl
      have e3 : (⟨r.row.alone, r.z⟩ : PHRow p).row.n = r.row.n := rfl
      unfold rowAt; rw [this, zero_mul, zero_sub, e3]
    have e2 : offF (⟨r.row.alone, r.z⟩ : PHRow p).row e.1 (place ⟨r.row.alone, r.z⟩ e) =
        if r.row.l < r.row.lived then max (e.1 * log r.row.lived + place r e) 0 else 0 := by
      have : (⟨r.row.alone, r.z⟩ : PHRow p).row.failed = 0 := rfl
      unfold offF
      rw [this, ite_eq_right (lt_irrefl _), add_zero]; rfl
    have e3 : (⟨r.row.alone, r.z⟩ : PHRow p).row.n = r.row.n := rfl
    rw [e1, e2, e3] at k
    have k' : -(r.row.n * (exp (place r e) * cum r.row.l r.row.lived e.1)) ≤ |spare r.row.alone| +
      2 * r.row.n * log (1 + e.1) -
        r.row.n * if r.row.l < r.row.lived then max (e.1 * log r.row.lived + place r e) 0 else 0 := k
    obtain ⟨c1, c2⟩ := b3 hf'
    obtain ⟨d1, d2⟩ := log_one_sub_exp_le (mul_pos hw c1)
    rw [log_mul hw.ne' c1.ne', log_exp] at d1
    have d3 := (log_le_iff_le_exp c1).mpr c2
    have d4 : log (1 - exp (-(exp (place r e) * cum r.row.lived r.row.last e.1))) ≤
        |M| - max (-(e.1 * log r.row.last + place r e)) 0 := by
      rcases le_total (-(e.1 * log r.row.last + place r e)) 0 with g | g
      · rw [max_eq_right g]; linarith [abs_nonneg M]
      · rw [max_eq_left g]; linarith [le_abs_self M]
    have d5 := mul_le_mul_of_nonneg_left d4 hn.le
    unfold anyRow offA
    rw [hfail, hf1, add_zero, ite_eq_left hn]
    linarith

/-- The bounds hold at every shape above 0, with a number that depends on how near to 0 it may be. -/
lemma bounded_pos {row : Row} (h : row.Legal) (hr : row.r = ⊤) {b0 b : ℝ} (hb0 : 0 < b0) (hb : b0 ≤ b) :
    Bounded row (-log b0) b := by
  obtain ⟨hn, hl, h1, h2, h3, -⟩ := any_ages h hr
  have hb' : 0 < b := lt_of_lt_of_le hb0 hb
  refine ⟨?_, fun hlt => ?_, fun hf => ⟨cum_pos (hl.trans h1) (h3 hf) hb', ?_⟩⟩
  · rcases h1.eq_or_lt with h' | h'
    · rw [← h', cum_self]
    · exact (cum_pos hl h' hb').le
  · have k := watch_ge (row := row.alone) hl hlt hb'
    unfold cum; rw [ite_eq_right hb'.ne']; exact k
  · have hv := hl.trans h1
    have hx := lt_of_le_of_lt hv (h3 hf)
    unfold cum
    rw [ite_eq_right hb'.ne', exp_add, exp_neg, exp_log hb0, mul_comm b, ← rpow_def_of_pos hx, ← div_eq_mul_inv]
    have k1 := rpow_nonneg hv b
    have k2 := rpow_nonneg hx.le b
    calc (row.last ^ b - row.lived ^ b) / b ≤ row.last ^ b / b := by gcongr; linarith
      _ ≤ row.last ^ b / b0 := by gcongr

/-- For a unit that came late they hold down to the shape 0. -/
lemma bounded_late {row : Row} (h : row.Legal) (hr : row.r = ⊤) (hlate : row.Says → 0 < row.l) {b : ℝ} (hb : 0 ≤ b) :
    Bounded row (log (log row.last - log row.lived)) b := by
  obtain ⟨hn, hl, h1, h2, h3, -, -, -, h7, h8⟩ := any_ages h hr
  have says1 : row.l < row.lived → 0 < row.l := fun hlt => hlate (Row.says_of_inside (Or.inl (h7.mpr hlt)))
  rcases hb.eq_or_lt with hb | hb
  · subst hb
    have e : ∀ x y : ℝ, cum x y 0 = log y - log x := fun x y => ite_eq_left rfl
    refine ⟨?_, fun hlt => ?_, fun hf => ?_⟩
    · rw [e]
      rcases h1.eq_or_lt with h' | h'
      · rw [← h', sub_self]
      · linarith [log_lt_log (says1 h') h']
    · rw [e, zero_mul, exp_zero, mul_one, add_zero, div_one]
      unfold reach
      rw [ite_eq_right (show ¬row.alone.l = 0 from (says1 hlt).ne')]
      exact min_le_right _ _
    · have h0 : 0 < row.l := by
        by_contra hc
        rcases h1.eq_or_lt with h' | h'
        · have hs : row.Says := Row.says_of_inside (Or.inr (h8.mpr (by
            rcases (any_ages h hr).2.2.2.2.2.2.2.1 with k | k <;> rw [k] <;> linarith)))
          exact hc (hlate hs)
        · exact hc (says1 h')
      have hL : 0 < log row.last - log row.lived := sub_pos.mpr (log_lt_log (lt_of_lt_of_le h0 h1) (h3 hf))
      rw [e, zero_mul, zero_add, exp_log hL]
      exact ⟨hL, le_rfl⟩
  · obtain ⟨k1, k2, k3⟩ := bounded_pos h hr hb le_rfl
    refine ⟨k1, k2, fun hf => ⟨(k3 hf).1, ?_⟩⟩
    have h0 : 0 < row.l := by
      have hs : row.Says := Row.says_of_inside (Or.inr (h8.mpr (by
        rcases (any_ages h hr).2.2.2.2.2.2.2.1 with k | k <;> rw [k] <;> linarith)))
      exact hlate hs
    have hv := lt_of_lt_of_le h0 h1
    have hx := hv.trans (h3 hf)
    have hL : 0 < log row.last - log row.lived := sub_pos.mpr (log_lt_log hv (h3 hf))
    unfold cum
    rw [ite_eq_right hb.ne', exp_add, exp_log hL, rpow_def_of_pos hx, rpow_def_of_pos hv, div_le_iff₀ hb,
      mul_comm (log row.last) b, mul_comm (log row.lived) b]
    have e1 : exp (b * log row.lived) = exp (b * log row.last) * exp (-(b * (log row.last - log row.lived))) := by
      rw [← exp_add]; ring_nf
    rw [e1]
    have := add_one_le_exp (-(b * (log row.last - log row.lived)))
    nlinarith [mul_le_mul_of_nonneg_left this (exp_pos (b * log row.last)).le]

section
variable {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤)
include h ht

section
variable (hk : FullRank rows) (hr : ¬RuleExplains rows) (ho : ¬OneSided rows)
include hk hr ho

/-- Every direction leaves some row unexplained. -/
lemma direction_offA {e : ℝ × ℝ × (Fin p → ℝ)} (hb : 0 ≤ e.1)
    (h0 : ∀ r ∈ rows, offA r.row e.1 (place r e) = 0) : e = 0 := by
  have m2 : ∀ y : ℝ, max y 0 = 0 → y ≤ 0 := fun y hy => hy ▸ le_max_left y 0
  have k : ∀ r ∈ rows, (r.row.StartsInside → e.1 * log r.row.lived + place r e ≤ 0) ∧
      (r.row.EndsInside → 0 ≤ e.1 * log r.row.last + place r e) := by
    intro r hrow
    obtain ⟨-, -, -, -, -, -, -, -, h7, h8⟩ := any_ages (h r hrow) (ht r hrow)
    have h1 := h0 r hrow
    unfold offA at h1
    have p1 := ite_max_nonneg (r.row.l < r.row.lived) (e.1 * log r.row.lived + place r e)
    have p2 := ite_max_nonneg (0 < r.row.found + r.row.failed) (-(e.1 * log r.row.last + place r e))
    rw [h7, h8]
    constructor
    · intro hlt
      rw [ite_eq_left hlt] at h1 p1
      exact m2 _ (le_antisymm (by linarith) p1)
    · intro hf
      rw [ite_eq_left hf] at h1 p2
      linarith [m2 _ (le_antisymm (by linarith) p2)]
  rcases hb.eq_or_lt with hb | hb
  · rw [← hb] at k
    simp only [zero_mul, zero_add] at k
    have all : ∀ r ∈ rows, r.row.Says → e.2.1 + e.2.2 ⬝ᵥ r.z = 0 := by
      intro r hrow hs
      by_contra hne
      exact ho ⟨e.2.1, e.2.2, fun r hrow => (k r hrow).1, fun r hrow => (k r hrow).2, r, hrow, hs, hne⟩
    have := hk _ _ all
    exact Prod.ext hb.symm (Prod.ext this.1 this.2)
  · exfalso
    apply hr
    refine ⟨-e.2.1 / e.1, (-1 / e.1) • e.2.2, fun r hrow => ?_⟩
    have hte : -e.2.1 / e.1 + ((-1 / e.1) • e.2.2) ⬝ᵥ r.z = -place r e / e.1 := by
      rw [smul_dotProduct, smul_eq_mul, place]; ring
    rw [hte]
    obtain ⟨hn, hl, h1, h2, h3, h4, -, -, h7, h8⟩ := any_ages (h r hrow) (ht r hrow)
    obtain ⟨k1, k2⟩ := k r hrow
    have le_t : r.row.StartsInside → r.row.lived ≤ exp (-place r e / e.1) := fun hs => by
      rw [← log_le_iff_le_exp (lt_of_le_of_lt hl (h7.mp hs)), le_div_iff₀ hb]; linarith [k1 hs]
    have ge_t : r.row.EndsInside → exp (-place r e / e.1) ≤ r.row.last := fun hs => by
      have hx : 0 < r.row.last := by
        by_cases hf : 0 < r.row.found
        · exact lt_of_le_of_lt (hl.trans h1) (h3 hf)
        · have := h4 (by linarith [h8.mp hs, not_lt.mp hf])
          exact lt_of_le_of_lt hl (this.2 ▸ this.1)
      rw [← le_log_iff_exp_le hx, div_le_iff₀ hb]; linarith [k2 hs]
    have hrt := ht r hrow
    have hl' := h r hrow
    generalize exp (-place r e / e.1) = t at le_t ge_t
    obtain ⟨⟨seen, l, r', n⟩, z⟩ := r
    have hrt : r' = ⊤ := hrt
    subst hrt
    cases seen with
    | failedAt x => exact ⟨le_t hl'.2.2.1, fun h => ge_t h⟩
    | running x => exact fun h => le_t h
    | failedBy x => exact fun h => ge_t h
    | failedBetween u v => exact ⟨fun h => le_t h, fun h => ge_t h⟩

/-- The log-likelihood falls at least as fast as a line in every direction. -/
lemma falls_any (M : Row → ℝ) : ∃ C d, 0 < d ∧ ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 ≤ e.1 →
    (∀ r ∈ rows, Bounded r.row (M r.row) e.1) → anyLik rows e ≤ C - d * ‖e‖ := by
  set F := fun e : ℝ × ℝ × (Fin p → ℝ) =>
    (rows.map fun r => r.row.n * offA r.row e.1 (place r e)).sum with hF
  have hnn : ∀ e, ∀ r ∈ rows, 0 ≤ r.row.n * offA r.row e.1 (place r e) := fun e r hrow =>
    mul_nonneg (h r hrow).1.le (offA_nonneg _ _ _)
  have hcont : Continuous F := by
    apply continuous_list_sum
    intro r _
    have hp : Continuous fun e : ℝ × ℝ × (Fin p → ℝ) => (e.1, place r e) := by
      have := place_continuous r
      fun_prop
    exact continuous_const.mul ((offA_continuous r.row).comp hp)
  have hscale : ∀ (t : ℝ) (e : ℝ × ℝ × (Fin p → ℝ)), 0 ≤ t → F (t • e) = t * F e := by
    intro t e ht'
    rw [hF]
    simp only
    rw [← List.sum_map_mul_left]
    refine congrArg List.sum (List.map_congr_left fun r _ => ?_)
    have e1 : place r (t • e) = t * place r e := by
      show t * e.2.1 + (t • e.2.2) ⬝ᵥ r.z = _
      rw [smul_dotProduct, smul_eq_mul, place]; ring
    rw [e1]
    show r.row.n * offA r.row (t * e.1) (t * place r e) = _
    rw [offA_scale _ _ _ ht']; ring
  have hzero : ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 ≤ e.1 → F e = 0 → e = 0 := by
    intro e he hz
    refine direction_offA h ht hk hr ho he fun r hrow => ?_
    by_contra hne
    have hlt : 0 < r.row.n * offA r.row e.1 (place r e) :=
      mul_pos (h r hrow).1 (lt_of_le_of_ne (offA_nonneg _ _ _) (Ne.symm hne))
    have := List.sum_lt_sum (l := rows) (fun _ => (0:ℝ)) _ (hnn e) ⟨r, hrow, hlt⟩
    simp only [List.map_const', List.sum_replicate, smul_zero] at this
    exact absurd hz.symm (ne_of_lt this)
  obtain ⟨d, hd, fall⟩ := least_fall hcont hscale (fun e => List.sum_nonneg fun y hy => by
    obtain ⟨r, hrow, rfl⟩ := List.mem_map.mp hy; exact hnn e r hrow) hzero
  set N := (rows.map fun r => 2 * r.row.n).sum with hN'
  have hN : 0 ≤ N := List.sum_nonneg fun y hy => by
    obtain ⟨r, hrow, rfl⟩ := List.mem_map.mp hy; linarith [(h r hrow).1]
  set C := (rows.map fun r => spareA r.row (M r.row)).sum
  obtain ⟨C2, -, hlog⟩ := log_le_line hN (half_pos hd)
  refine ⟨C + C2 + d / 2, d / 2, half_pos hd, fun e he hB => ?_⟩
  have k : anyLik rows e ≤ C + N * log (1 + e.1) - F e := by
    rw [le_sub_iff_add_le, hF, ← List.sum_map_mul_right, ← List.sum_map_add]
    unfold anyLik
    rw [← List.sum_map_add]
    exact List.sum_le_sum fun r hrow => by
      linarith [anyRow_le (h r hrow) (ht r hrow) he (hB r hrow)]
  have h2 := hlog (1 + e.1) (by linarith)
  have h3 := fall e he
  have h4 : e.1 ≤ ‖e‖ := (le_abs_self _).trans (norm_fst_le e)
  have h5 := mul_le_mul_of_nonneg_left h4 (half_pos hd).le
  linarith

end

/-! ## Continuity -/

omit h ht in
lemma cum_continuousOn (x y : ℝ) : ContinuousOn (cum x y) (Ioi 0) := by
  have k : ContinuousOn (fun b : ℝ => (y ^ b - x ^ b) / b) (Ioi 0) := by
    intro b hb
    have hb : 0 < b := hb
    exact (((continuousAt_const.rpow continuousAt_id (Or.inr hb)).sub
      (continuousAt_const.rpow continuousAt_id (Or.inr hb))).div continuousAt_id hb.ne').continuousWithinAt
  exact k.congr fun b hb => ite_eq_right (ne_of_gt hb)

omit h ht in
lemma cum_continuous {x y : ℝ} (hx : 0 < x) (hy : 0 < y) : Continuous (cum x y) := by
  have hd : ∀ b : ℝ, HasDerivAt (fun b : ℝ => y ^ b - x ^ b) (y ^ b * log y - x ^ b * log x) b := fun b =>
    (hasStrictDerivAt_const_rpow hy b).hasDerivAt.sub (hasStrictDerivAt_const_rpow hx b).hasDerivAt
  have e : cum x y = dslope (fun b : ℝ => y ^ b - x ^ b) 0 := by
    funext b
    unfold cum
    split_ifs with hb
    · rw [hb, dslope_same, (hd 0).deriv]; simp
    · rw [dslope_of_ne _ hb, slope_def_field]; simp
  rw [e, continuous_iff_continuousAt]
  intro b
  by_cases hb : b = 0
  · rw [hb]; exact continuousAt_dslope_same.mpr (hd 0).differentiableAt
  · exact (continuousAt_dslope_of_ne hb).mpr (hd b).continuousAt

omit h ht in
lemma anyRow_continuousOn {r : PHRow p} {S : Set (ℝ × ℝ × (Fin p → ℝ))}
    (h1 : ContinuousOn (fun e : ℝ × ℝ × (Fin p → ℝ) => cum r.row.l r.row.lived e.1) S)
    (h2 : ContinuousOn (fun e : ℝ × ℝ × (Fin p → ℝ) => cum r.row.lived r.row.last e.1) S)
    (h3 : r.row.found ≠ 0 → ∀ e ∈ S, 0 < cum r.row.lived r.row.last e.1) : ContinuousOn (anyRow r) S := by
  have hp : ContinuousOn (fun e : ℝ × ℝ × (Fin p → ℝ) => place r e) S := (place_continuous r).continuousOn
  have hf : ContinuousOn (fun e : ℝ × ℝ × (Fin p → ℝ) => e.1) S := continuousOn_fst
  have a1 : ContinuousOn (fun e => r.row.failed * (place r e + e.1 * log r.row.last - log r.row.last)) S :=
    continuousOn_const.mul ((hp.add (hf.mul continuousOn_const)).sub continuousOn_const)
  have a2 : ContinuousOn (fun e => r.row.n * (exp (place r e) * cum r.row.l r.row.lived e.1)) S :=
    continuousOn_const.mul (hp.rexp.mul h1)
  have a3 : ContinuousOn (fun e => r.row.found * log (1 - exp (-(exp (place r e) *
      cum r.row.lived r.row.last e.1)))) S := by
    by_cases h0 : r.row.found = 0
    · simp only [h0, zero_mul]; exact continuousOn_const
    · refine continuousOn_const.mul (ContinuousOn.log (continuousOn_const.sub (hp.rexp.mul h2).neg.rexp) ?_)
      intro e he
      have := mul_pos (exp_pos (place r e)) (h3 h0 e he)
      have : exp (-(exp (place r e) * cum r.row.lived r.row.last e.1)) < 1 := by
        rw [exp_lt_one_iff]; linarith
      exact (sub_pos.mpr this).ne'
  exact (a1.sub a2).add a3

lemma anyLik_continuousOn : ContinuousOn (anyLik rows) {e | 0 < e.1} := by
  unfold anyLik
  apply continuousOn_list_sum
  intro r hrow
  obtain ⟨hn, hl, h1, h2, h3, -, h5, -⟩ := any_ages (h r hrow) (ht r hrow)
  have hm : MapsTo (fun e : ℝ × ℝ × (Fin p → ℝ) => e.1) {e | 0 < e.1} (Ioi 0) := fun e he => he
  refine anyRow_continuousOn ((cum_continuousOn _ _).comp continuousOn_fst hm)
    ((cum_continuousOn _ _).comp continuousOn_fst hm) fun h0 e he => ?_
  exact cum_pos (hl.trans h1) (h3 (by rcases h5 with h5 | h5; exacts [absurd h5 h0, h5 ▸ hn])) he

/-! ## One unit from the start with a known age at failure -/

omit h ht in
lemma sum_le_one_of {α : Type*} {l : List α} {f g : α → ℝ} (hfg : ∀ a ∈ l, f a ≤ g a) {a : α} (ha : a ∈ l) {A : ℝ}
    (hA : f a ≤ g a + A) : (l.map f).sum ≤ (l.map g).sum + A := by
  induction l with
  | nil => exact absurd ha List.not_mem_nil
  | cons b l ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp ha with rfl | h'
    · linarith [List.sum_le_sum fun a ha => hfg a (List.mem_cons_of_mem _ ha)]
    · linarith [ih (fun a ha => hfg a (List.mem_cons_of_mem _ ha)) h', hfg b List.mem_cons_self]

/-- **One unit from the start is enough.** No window has an end, the covariates have full rank, the rows are of any kind, and some
unit that was watched from the start failed at a known age. There is a best answer exactly if no rule explains every row and the covariates
do not separate the rows. -/
theorem ph_best_iff_one_from_start (hk : FullRank rows)
    (hs : ∃ r ∈ rows, r.row.l = 0 ∧ ∃ x, r.row.seen = .failedAt x) :
    (∃ a b g, IsPHBest rows a b g) ↔ ¬RuleExplains rows ∧ NotSeparated rows := by
  rw [notSeparated_iff hk]
  obtain ⟨r0, hrow0, hl0, x, hx⟩ := hs
  refine ⟨fun hb => ⟨fun hr => none_if_rule_any h ht ⟨r0, hrow0, x, hx⟩ hr hb,
    fun ho => none_if_oneSided_any h ht ho hb⟩, fun ⟨hr, ho⟩ => ?_⟩
  set e1 : ℝ × ℝ × (Fin p → ℝ) := (1, 0, 0) with he1
  set K := anyLik rows e1 with hK
  have hn0 : 0 < r0.row.n := (h r0 hrow0).1
  have hx0 : 0 < x := by have := (h r0 hrow0).2.2; simp only [hx, hl0] at this; exact this.1
  -- a small shape is ruled out by that unit
  obtain ⟨b0, hb0, low⟩ : ∃ b0, 0 < b0 ∧ ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 < e.1 → K ≤ anyLik rows e → b0 ≤ e.1 := by
    set G := fun r : PHRow p => |spare r.row| + |spare r.row.alone| + 2 * r.row.n * log 2 with hG
    have hG0 : ∀ r ∈ rows, 0 ≤ G r := fun r hrow => by
      have := (h r hrow).1
      have := log_pos one_lt_two
      simp only [hG]; positivity
    set D := (rows.map G).sum
    refine ⟨min 1 (exp ((K - D) / r0.row.n + log x)), lt_min one_pos (exp_pos _), fun e he hge => ?_⟩
    by_cases h1 : 1 ≤ e.1
    · exact (min_le_left _ _).trans h1
    have h1 : e.1 < 1 := not_le.mp h1
    refine (min_le_right _ _).trans ?_
    rw [← le_log_iff_exp_le he]
    have hlog : log (1 + e.1) ≤ log 2 := log_le_log (by linarith) (by linarith)
    have hlog0 : 0 ≤ log (1 + e.1) := log_nonneg (by linarith)
    have one : ∀ r ∈ rows, anyRow r e ≤ G r := by
      intro r hrow
      have hn := (h r hrow).1
      obtain ⟨-, hl, m1, m2, m3, m4, m5, m6, -⟩ := any_ages (h r hrow) (ht r hrow)
      obtain ⟨c1, c2, c3⟩ := bounded_pos (h r hrow) (ht r hrow) he le_rfl
      -- as the bound on the rows, without the part on the end of the range
      have hw := exp_pos (place r e)
      have H0 := mul_nonneg hw.le c1
      have a1 := abs_nonneg (spare r.row)
      have a2 := abs_nonneg (spare r.row.alone)
      have t1 := mul_le_mul_of_nonneg_left hlog (show 0 ≤ 2 * r.row.n by linarith)
      have t2 := mul_nonneg (show 0 ≤ 2 * r.row.n by linarith) (log_pos one_lt_two).le
      simp only [hG]
      by_cases hf : r.row.found = 0
      · have k := anyRow_le (h r hrow) (ht r hrow) he.le (M := 0)
          ⟨c1, c2, fun hf' => absurd hf hf'.ne'⟩
        have := mul_nonneg hn.le (offA_nonneg r.row e.1 (place r e))
        simp only [spareA, abs_zero, mul_zero, add_zero] at k
        linarith
      · have hf' : 0 < r.row.found := by rcases m5 with m5 | m5; exacts [absurd m5 hf, m5 ▸ hn]
        have hfail : r.row.failed = 0 := by
          rcases m6 with m6 | m6
          · exact m6
          · exfalso
            have := (m4 (by rw [m6]; exact hn)).2
            linarith [m3 hf']
        obtain ⟨-, d2⟩ := log_one_sub_exp_le (mul_pos hw (c3 hf').1)
        unfold anyRow
        rw [hfail]
        have t3 := mul_nonneg hn.le H0
        have t4 := mul_nonpos_of_nonneg_of_nonpos hf'.le d2
        linarith
    have special : anyRow r0 e ≤ G r0 + r0.row.n * (log e.1 - log x) := by
      have e2 : anyRow r0 e = r0.row.n * ((e.1 * log x + place r0 e) - log x -
          1 / e.1 * exp (e.1 * log x + place r0 e)) := by
        unfold anyRow
        simp only [Row.failed, Row.found, Row.lived, Row.last, hx, hl0, cum, ite_eq_right he.ne']
        rw [zero_rpow he.ne', rpow_def_of_pos hx0, exp_add, mul_comm (log x) e.1]; ring
      have k := linear_exp_le (p := 1) (q := 1 / e.1) one_pos (by positivity) (e.1 * log x + place r0 e)
      rw [one_mul, one_mul, one_div_one_div] at k
      rw [e2]
      have := mul_le_mul_of_nonneg_left k hn0.le
      linarith [hG0 r0 hrow0]
    have k := sum_le_one_of one hrow0 special
    have k2 : K ≤ D + r0.row.n * (log e.1 - log x) := hge.trans k
    have k3 : (K - D) / r0.row.n ≤ log e.1 - log x := by rw [div_le_iff₀ hn0]; linarith
    linarith
  obtain ⟨C, d, hd, fall⟩ := falls_any h ht hk hr ho fun _ => -log b0
  set S := Metric.closedBall (0 : ℝ × ℝ × (Fin p → ℝ)) ((C - K) / d) ∩ {e | b0 ≤ e.1} with hS
  have hcomp : IsCompact S :=
    (isCompact_closedBall _ _).inter_right (isClosed_le continuous_const continuous_fst)
  have hin : ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 < e.1 → K ≤ anyLik rows e → e ∈ S := fun e he hge => by
    have hb := low e he hge
    refine ⟨mem_closedBall_zero_iff.mpr ?_, hb⟩
    rw [le_div_iff₀ hd]
    linarith [fall e he.le fun r hrow => bounded_pos (h r hrow) (ht r hrow) hb0 hb]
  have hmem : e1 ∈ S := hin e1 one_pos le_rfl
  have hsub : S ⊆ {e | 0 < e.1} := fun e he => lt_of_lt_of_le hb0 he.2
  have hne : S.Nonempty := ⟨e1, hmem⟩
  obtain ⟨e, he, hmax⟩ := hcomp.exists_isMaxOn hne ((anyLik_continuousOn h ht).mono hsub)
  have hK1 : K ≤ anyLik rows e := hmax hmem
  refine ⟨_, _, _, phBest_of_any h ht (hsub he) fun e' he' => ?_⟩
  by_cases hlt : K ≤ anyLik rows e'
  · exact hmax (hin e' he' hlt)
  · exact (not_le.mp hlt).le.trans hK1

end

/-! ## Every unit came late: the edge -/

/-- The log-likelihood of the laws with a hazard constant in the log of the age, `exp (c + kappa ⬝ᵥ z)`. As `edgeLik`, for rows of any
kind: a unit lived from `log l` to `log lived`, and one that failed in a range did so between `log lived` and `log last`. -/
noncomputable def edgeAny (rows : List (PHRow p)) (c : ℝ) (kappa : Fin p → ℝ) : ℝ :=
  (rows.map fun r => r.row.failed * (c + kappa ⬝ᵥ r.z - log r.row.last) -
    r.row.n * (exp (c + kappa ⬝ᵥ r.z) * (log r.row.lived - log r.row.l)) +
    r.row.found * log (1 - exp (-(exp (c + kappa ⬝ᵥ r.z) * (log r.row.last - log r.row.lived))))).sum

/-- The slope with which the log-likelihood changes as the shape leaves 0. A unit that failed in a range counts as `H / (exp H - 1)` failures in
its middle, `H` being the hazard there. -/
noncomputable def slopeAny (rows : List (PHRow p)) (c : ℝ) (kappa : Fin p → ℝ) : ℝ :=
  (rows.map fun r =>
    let w := exp (c + kappa ⬝ᵥ r.z)
    let H := w * (log r.row.last - log r.row.lived)
    r.row.failed * log r.row.last - r.row.n * (w * ((log r.row.lived ^ 2 - log r.row.l ^ 2) / 2)) +
      r.row.found * (H / (exp H - 1) * ((log r.row.lived + log r.row.last) / 2))).sum

lemma edgeAny_eq (rows : List (PHRow p)) (c : ℝ) (kappa : Fin p → ℝ) :
    anyLik rows (0, c, kappa) = edgeAny rows c kappa := by
  unfold anyLik edgeAny
  refine congrArg List.sum (List.map_congr_left fun r _ => ?_)
  have e : ∀ x y : ℝ, cum x y 0 = log y - log x := fun x y => ite_eq_left rfl
  simp only [anyRow, place, e, zero_mul, add_zero]

section
variable {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤)
  (hlate : ∀ r ∈ rows, r.row.Says → 0 < r.row.l)
include h ht hlate

/-- the ages of a unit that came late are above 0, or it says nothing -/
lemma late_ages {r : PHRow p} (hrow : r ∈ rows) :
    (0 < r.row.l ∧ 0 < r.row.lived ∧ 0 < r.row.last) ∨
      (r.row.l = r.row.lived ∧ r.row.lived = r.row.last ∧ r.row.found = 0 ∧ r.row.failed = 0) := by
  obtain ⟨hn, hl, h1, h2, h3, h4, h5, h6, h7, h8⟩ := any_ages (h r hrow) (ht r hrow)
  by_cases hs : r.row.Says
  · have h0 := hlate r hrow hs
    exact Or.inl ⟨h0, lt_of_lt_of_le h0 h1, lt_of_lt_of_le (lt_of_lt_of_le h0 h1) h2⟩
  · right
    have a1 : ¬r.row.StartsInside := fun h => hs (Row.says_of_inside (Or.inl h))
    have a2 : ¬r.row.EndsInside := fun h => hs (Row.says_of_inside (Or.inr h))
    rw [h7] at a1; rw [h8] at a2
    have f1 : r.row.found = 0 := by
      rcases h5 with k | k
      · exact k
      · exfalso; apply a2; rcases h6 with k' | k' <;> rw [k, k'] <;> linarith
    have f2 : r.row.failed = 0 := by
      rcases h6 with k | k
      · exact k
      · exfalso; apply a2; rw [f1, k]; linarith
    exact ⟨le_antisymm h1 (not_lt.mp a1), (followed_of_found (h r hrow) (ht r hrow) f1).2, f1, f2⟩

lemma anyLik_continuous_late : ContinuousOn (anyLik rows) {e | 0 ≤ e.1} := by
  unfold anyLik
  apply continuousOn_list_sum
  intro r hrow
  obtain ⟨hn, -, -, -, h3, -, h5, -⟩ := any_ages (h r hrow) (ht r hrow)
  rcases late_ages h ht hlate hrow with ⟨a, b, c⟩ | ⟨a, b, c, -⟩
  · refine anyRow_continuousOn ((cum_continuous a b).comp continuous_fst).continuousOn
      ((cum_continuous b c).comp continuous_fst).continuousOn fun h0 e he => ?_
    exact ((bounded_late (h r hrow) (ht r hrow) (hlate r hrow) he).2.2
      (by rcases h5 with h5 | h5; exacts [absurd h5 h0, h5 ▸ hn])).1
  · have e0 : ∀ x : ℝ, (fun e : ℝ × ℝ × (Fin p → ℝ) => cum x x e.1) = fun _ => 0 := fun x => by
      funext e; exact cum_self x _
    refine anyRow_continuousOn ?_ ?_ fun h0 => absurd c h0
    · rw [← a, e0]; exact continuousOn_const
    · rw [b, e0]; exact continuousOn_const

lemma any_to_edge (c : ℝ) (kappa : Fin p → ℝ) :
    Tendsto (fun b => anyLik rows (b, c, kappa)) (𝓝[>] 0) (𝓝 (edgeAny rows c kappa)) := by
  have k : ContinuousOn (fun b : ℝ => anyLik rows (b, c, kappa)) (Ici 0) :=
    (anyLik_continuous_late h ht hlate).comp (by fun_prop) fun b hb => hb
  have k2 := (k 0 (mem_Ici.mpr le_rfl)).tendsto
  rw [edgeAny_eq] at k2
  exact k2.mono_left (nhdsWithin_mono _ Ioi_subset_Ici_self)

/-- **A check of `edgeAny`.** It is the limit of the log-likelihood of `WeibullPH` as the shape goes to 0 while
`beta * alpha ^ (-beta) = exp c`. -/
theorem edgeAny_is_limit (c : ℝ) (kappa : Fin p → ℝ) :
    Tendsto (fun b => phLogLik rows (scaleOf (b, c)) b kappa) (𝓝[>] 0) (𝓝 (edgeAny rows c kappa)) := by
  refine (any_to_edge h ht hlate c kappa).congr' ?_
  filter_upwards [self_mem_nhdsWithin] with b hb
  exact (phLogLik_eq_any h ht (e := (b, c, kappa)) hb).symm

/-- **Every unit came late.** No window has an end, the covariates have full rank, no rule explains every row and the covariates do not
separate the rows. There is a best answer exactly if some regression is as high as every law whose hazard is constant in the log of the
age. -/
theorem ph_best_iff_reaches_edge (hr : ¬RuleExplains rows) (hs : NotSeparated rows) :
    (∃ a b g, IsPHBest rows a b g) ↔
      ∃ a b g, 0 < a ∧ 0 < b ∧ ∀ c kappa, edgeAny rows c kappa ≤ phLogLik rows a b g := by
  constructor
  · rintro ⟨a, b, g, hbest⟩
    refine ⟨a, b, g, hbest.1, hbest.2.1, fun c kappa => ?_⟩
    refine le_of_tendsto (any_to_edge h ht hlate c kappa) ?_
    filter_upwards [self_mem_nhdsWithin] with b' hb'
    rw [phLogLik_eq_any' h ht g hbest.1 hbest.2.1]
    exact any_of_phBest h ht hbest (e := (b', c, kappa)) hb'
  · rintro ⟨a, b, g, ha, hb, hedge⟩
    set e1 : ℝ × ℝ × (Fin p → ℝ) := (b, log (b * a ^ (-b)), g) with he1
    rw [phLogLik_eq_any' h ht g ha hb] at hedge
    set K := anyLik rows e1 with hK
    obtain ⟨C, d, hd, fall⟩ := falls_any h ht hs.fullRank hr ((notSeparated_iff hs.fullRank).mp hs)
      fun row => log (log row.last - log row.lived)
    set S := Metric.closedBall (0 : ℝ × ℝ × (Fin p → ℝ)) ((C - K) / d) ∩ {e | 0 ≤ e.1} with hS
    have hcomp : IsCompact S :=
      (isCompact_closedBall _ _).inter_right (isClosed_le continuous_const continuous_fst)
    have hin : ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 ≤ e.1 → K ≤ anyLik rows e → e ∈ S := fun e he hge => by
      refine ⟨mem_closedBall_zero_iff.mpr ?_, he⟩
      rw [le_div_iff₀ hd]
      linarith [fall e he fun r hrow => bounded_late (h r hrow) (ht r hrow) (hlate r hrow) he]
    have hsub : S ⊆ {e | 0 ≤ e.1} := fun e he => he.2
    have hne : S.Nonempty := ⟨e1, hin e1 hb.le le_rfl⟩
    obtain ⟨e, he, hmax⟩ := hcomp.exists_isMaxOn hne ((anyLik_continuous_late h ht hlate).mono hsub)
    have hall : ∀ e' : ℝ × ℝ × (Fin p → ℝ), 0 ≤ e'.1 → anyLik rows e' ≤ anyLik rows e := by
      intro e' he'
      by_cases hlt : K ≤ anyLik rows e'
      · exact hmax (hin e' he' hlt)
      · exact (not_le.mp hlt).le.trans (hmax (hin e1 hb.le le_rfl))
    rcases (show 0 ≤ e.1 from he.2).eq_or_lt with h0 | h0
    · -- the highest is at the edge, and the given regression is as high
      have e2 : anyLik rows e ≤ K := by
        have : e = (0, e.2.1, e.2.2) := Prod.ext h0.symm rfl
        rw [this, edgeAny_eq]; exact hedge _ _
      exact ⟨_, _, _, phBest_of_any h ht (e := e1) hb fun e' he' => (hall e' he'.le).trans e2⟩
    · exact ⟨_, _, _, phBest_of_any h ht h0 fun e' he' => hall e' he'.le⟩

omit h ht hlate in
/-- the slope of the hazard at the shape 0 -/
lemma cum_slope {x y : ℝ} (hx : 0 < x) (hxy : x ≤ y) :
    HasDerivWithinAt (cum x y) ((log y ^ 2 - log x ^ 2) / 2) (Ioi 0) 0 := by
  rcases hxy.eq_or_lt with h | hxy
  · rw [← h, sub_self, zero_div]
    have : cum x x = fun _ => 0 := funext (cum_self x)
    rw [this]; exact hasDerivWithinAt_const _ _ _
  set l := log y - log x with hl
  set m := (log y + log x) / 2 with hm
  have hl0 : 0 < l := sub_pos.mpr (log_lt_log hx hxy)
  have e0 : cum x y 0 = l := ite_eq_left rfl
  have ed : (log y ^ 2 - log x ^ 2) / 2 = l * m := by rw [hl, hm]; ring
  -- between two smooth functions
  have two : ∀ b : ℝ, 0 < b → l * exp (b * m) ≤ cum x y b ∧
      cum x y b ≤ l * (exp (b * m) * cosh (b * l / 2)) := by
    intro b hb
    have e : cum x y b = 2 * exp (b * m) * sinh (b * l / 2) / b := by
      have k := watch_late (row := ⟨.running y, x, ⊤, 1⟩) hx hxy (b := b) 0
      rw [mul_zero, neg_zero, exp_zero, mul_one, sub_zero] at k
      unfold cum; rw [ite_eq_right hb.ne']; exact k
    rw [e]
    have hz : 0 < b * l / 2 := by positivity
    have hE := exp_pos (b * m)
    have k1 : b * l / 2 < sinh (b * l / 2) := self_lt_sinh_iff.mpr hz
    have k2 := sinh_le_mul_cosh hz.le
    constructor
    · rw [le_div_iff₀ hb]; nlinarith [mul_lt_mul_of_pos_left k1 hE]
    · rw [div_le_iff₀ hb]; nlinarith [mul_le_mul_of_nonneg_left k2 hE.le]
  have g1 : HasDerivAt (fun b : ℝ => exp (b * m)) m 0 := by
    have : HasDerivAt (fun b : ℝ => b * m) m 0 := by simpa using (hasDerivAt_id (0:ℝ)).mul_const m
    simpa using this.exp
  have g2 : HasDerivAt (fun b : ℝ => cosh (b * l / 2)) 0 0 := by
    have : HasDerivAt (fun b : ℝ => b * l / 2) (l / 2) 0 := by
      simpa using ((hasDerivAt_id (0:ℝ)).mul_const l).div_const 2
    simpa using this.cosh
  have low : HasDerivAt (fun b : ℝ => l * exp (b * m)) (l * m) 0 := g1.const_mul l
  have high : HasDerivAt (fun b : ℝ => l * (exp (b * m) * cosh (b * l / 2))) (l * m) 0 :=
    ((g1.mul g2).const_mul l).congr_deriv (by simp)
  rw [ed, hasDerivWithinAt_iff_tendsto_slope' (fun h => lt_irrefl (0:ℝ) h)]
  have t1 := (hasDerivWithinAt_iff_tendsto_slope' (fun h => lt_irrefl (0:ℝ) h)).mp (low.hasDerivWithinAt (s := Ioi 0))
  have t2 := (hasDerivWithinAt_iff_tendsto_slope' (fun h => lt_irrefl (0:ℝ) h)).mp (high.hasDerivWithinAt (s := Ioi 0))
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' t1 t2 ?_ ?_
  · filter_upwards [self_mem_nhdsWithin] with b hb
    have hb : 0 < b := hb
    simp only [slope_def_field, e0, zero_mul, exp_zero, mul_one, sub_zero]
    have := (two b hb).1
    gcongr
  · filter_upwards [self_mem_nhdsWithin] with b hb
    have hb : 0 < b := hb
    simp only [slope_def_field, e0, zero_mul, exp_zero, mul_one, sub_zero, zero_div, cosh_zero]
    have := (two b hb).2
    gcongr

lemma any_slope (c : ℝ) (kappa : Fin p → ℝ) :
    HasDerivWithinAt (fun b => anyLik rows (b, c, kappa)) (slopeAny rows c kappa) (Ioi 0) 0 := by
  have one : ∀ r ∈ rows, HasDerivWithinAt (fun b => anyRow r (b, c, kappa))
      (let w := exp (c + kappa ⬝ᵥ r.z)
       let H := w * (log r.row.last - log r.row.lived)
       r.row.failed * log r.row.last - r.row.n * (w * ((log r.row.lived ^ 2 - log r.row.l ^ 2) / 2)) +
         r.row.found * (H / (exp H - 1) * ((log r.row.lived + log r.row.last) / 2))) (Ioi 0) 0 := by
    intro r hrow
    simp only
    obtain ⟨hn, -, m1, m2, m3, -, m5, -⟩ := any_ages (h r hrow) (ht r hrow)
    have s1 : HasDerivWithinAt (cum r.row.l r.row.lived) ((log r.row.lived ^ 2 - log r.row.l ^ 2) / 2) (Ioi 0) 0 := by
      rcases late_ages h ht hlate hrow with ⟨a, -⟩ | ⟨a, -⟩
      · exact cum_slope a m1
      · rw [← a, sub_self, zero_div]
        have : cum r.row.l r.row.l = fun _ => 0 := funext (cum_self _)
        rw [this]; exact hasDerivWithinAt_const _ _ _
    have pl : ∀ b : ℝ, place r (b, c, kappa) = c + kappa ⬝ᵥ r.z := fun b => rfl
    unfold anyRow
    simp only [pl]
    set w := exp (c + kappa ⬝ᵥ r.z) with hw
    have hw0 : 0 < w := exp_pos _
    have d1 : HasDerivWithinAt (fun b : ℝ => r.row.failed * (c + kappa ⬝ᵥ r.z + b * log r.row.last - log r.row.last))
        (r.row.failed * log r.row.last) (Ioi 0) 0 := by
      have : HasDerivAt (fun b : ℝ => b * log r.row.last) (log r.row.last) 0 := by
        simpa using (hasDerivAt_id (0:ℝ)).mul_const (log r.row.last)
      exact (((this.const_add _).sub_const _).const_mul _).hasDerivWithinAt
    have d2 := (s1.const_mul w).const_mul r.row.n
    have d3 : HasDerivWithinAt (fun b : ℝ => r.row.found * log (1 - exp (-(w * cum r.row.lived r.row.last b))))
        (r.row.found * (w * (log r.row.last - log r.row.lived) / (exp (w * (log r.row.last - log r.row.lived)) - 1) *
          ((log r.row.lived + log r.row.last) / 2))) (Ioi 0) 0 := by
      by_cases h0 : r.row.found = 0
      · simp only [h0, zero_mul]; exact hasDerivWithinAt_const _ _ _
      · have hf : 0 < r.row.found := by rcases m5 with m5 | m5; exacts [absurd m5 h0, m5 ▸ hn]
        have hv : 0 < r.row.lived := by
          rcases late_ages h ht hlate hrow with ⟨-, a, -⟩ | ⟨-, -, a, -⟩
          · exact a
          · exact absurd a h0
        have s2 := (cum_slope hv m2).const_mul w
        have e0 : cum r.row.lived r.row.last 0 = log r.row.last - log r.row.lived := ite_eq_left rfl
        set H := w * (log r.row.last - log r.row.lived) with hH
        have hH0 : 0 < H := mul_pos hw0 (sub_pos.mpr (log_lt_log hv (m3 hf)))
        have q1 : 0 < exp H - 1 := by linarith [add_one_lt_exp hH0.ne']
        have q2 : exp (-H) * exp H = 1 := by rw [← exp_add]; simp
        have q3 : 0 < 1 - exp (-H) := by
          have : exp (-H) < 1 := by rw [exp_lt_one_iff]; linarith
          linarith
        have s3 := (s2.fun_neg.exp.const_sub 1).log (by rw [e0]; exact q3.ne')
        rw [e0] at s3
        refine (s3.const_mul r.row.found).congr_deriv ?_
        congr 1
        have q4 : exp (-(w * (log r.row.last - log r.row.lived))) = exp (-H) := rfl
        rw [q4]
        have q5 : w * ((log r.row.last ^ 2 - log r.row.lived ^ 2) / 2) =
            H * ((log r.row.lived + log r.row.last) / 2) := by rw [hH]; ring
        rw [q5, div_mul_eq_mul_div, div_eq_div_iff q3.ne' q1.ne']
        linear_combination (H * ((log r.row.lived + log r.row.last) / 2)) * q2
    exact (d1.sub d2).add d3
  unfold anyLik slopeAny
  clear h ht hlate
  induction rows with
  | nil => simpa using hasDerivWithinAt_const (0:ℝ) (Ioi 0) (0:ℝ)
  | cons r rows ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (one r List.mem_cons_self).add (ih fun r hr => one r (List.mem_cons_of_mem _ hr))

/-- **A check of `slopeAny`.** It is the slope of the log-likelihood of `WeibullPH` in the shape at the edge. -/
theorem slopeAny_is_slope (c : ℝ) (kappa : Fin p → ℝ) :
    Tendsto (fun b => (phLogLik rows (scaleOf (b, c)) b kappa - edgeAny rows c kappa) / b) (𝓝[>] 0)
      (𝓝 (slopeAny rows c kappa)) := by
  have k := (hasDerivWithinAt_iff_tendsto_slope' (fun h => lt_irrefl (0:ℝ) h)).mp (any_slope h ht hlate c kappa)
  refine k.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with b hb
  rw [slope_def_field, sub_zero, edgeAny_eq, phLogLik_eq_any h ht (e := (b, c, kappa)) hb]

/-- **Enough:** the log-likelihood rises from the best law whose hazard is constant in the log of the age. -/
theorem ph_best_of_rises (hr : ¬RuleExplains rows) (hs : NotSeparated rows) {c : ℝ} {kappa : Fin p → ℝ}
    (hbest : ∀ c' kappa', edgeAny rows c' kappa' ≤ edgeAny rows c kappa) (hrise : 0 < slopeAny rows c kappa) :
    ∃ a b g, IsPHBest rows a b g := by
  refine (ph_best_iff_reaches_edge h ht hlate hr hs).mpr ?_
  have k := (slopeAny_is_slope h ht hlate c kappa).eventually_const_lt hrise
  obtain ⟨b, h1, hb⟩ := (k.and (self_mem_nhdsWithin (s := Ioi (0:ℝ)))).exists
  have hb : 0 < b := hb
  have h2 := (div_pos_iff_of_pos_right hb).mp h1
  exact ⟨_, b, kappa, scaleOf_pos (p := (b, c)) hb, hb, fun c' k' => (hbest c' k').trans (by linarith)⟩

end

end Surpyval

#print axioms Surpyval.ph_best_iff_one_from_start
#print axioms Surpyval.edgeAny_is_limit
#print axioms Surpyval.slopeAny_is_slope
#print axioms Surpyval.ph_best_iff_reaches_edge
#print axioms Surpyval.ph_best_of_rises
