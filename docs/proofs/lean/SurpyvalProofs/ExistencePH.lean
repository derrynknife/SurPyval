import SurpyvalProofs.Existence
import SurpyvalProofs.OnePeakPH
import SurpyvalProofs.Separation

/-!
# When a Weibull regression without truncation has a best answer

`WeibullPH` on units without windows, in any mix of the four kinds of row, with any number of covariates of full rank. Some failure
has a known age, or some range starts after the age `0`. Then there is a best answer exactly if

* no *rule* explains every row (`RuleExplains`): a rule gives each unit an age whose log is linear in its covariates; and
* the covariates do not *separate* the rows (`NotSeparated`, in `Separation.lean`): no mix of them is at most 0 for each unit
  known to have lived to some age and at least 0 for each known to have failed by some age, but the empty one.

(`ph_best_iff_no_windows`; there is only one, `ph_one_best_no_windows`.) This is Corollary 3 of
`docs/proofs/truncated_regressions.rst` for the Weibull, and a little more: there some failure has a known age.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

variable {p : ℕ}

/-! ## The conditions -/

/-- `(alpha, beta, gamma)` is a *best answer*: no regression is higher. -/
def IsPHBest (rows : List (PHRow p)) (alpha beta : ℝ) (gamma : Fin p → ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ ∀ a b g, 0 < a → 0 < b → phLogLik rows a b g ≤ phLogLik rows alpha beta gamma

/-- Some rule explains every row: an age for each unit whose log is linear in its covariates. -/
def RuleExplains (rows : List (PHRow p)) : Prop :=
  ∃ (c : ℝ) (kappa : Fin p → ℝ), ∀ r ∈ rows, r.row.ExplainedBy (exp (c + kappa ⬝ᵥ r.z))

/-- Some mix of the covariates, with a 1 in front, is not above 0 for each row that starts inside its window, not
below 0 for each that ends inside, and not 0 for some row that says something. With covariates of full rank that is the
opposite of `NotSeparated` (`notSeparated_iff`). -/
def OneSided (rows : List (PHRow p)) : Prop :=
  ∃ (c : ℝ) (kappa : Fin p → ℝ),
    (∀ r ∈ rows, r.row.StartsInside → c + kappa ⬝ᵥ r.z ≤ 0) ∧
    (∀ r ∈ rows, r.row.EndsInside → 0 ≤ c + kappa ⬝ᵥ r.z) ∧
    ∃ r ∈ rows, r.row.Says ∧ c + kappa ⬝ᵥ r.z ≠ 0

lemma notSeparated_iff {rows : List (PHRow p)} (hf : FullRank rows) :
    NotSeparated rows ↔ ¬OneSided rows := by
  constructor
  · rintro hn ⟨c, kappa, h1, h2, r, -, -, hne⟩
    obtain ⟨rfl, rfl⟩ := hn c kappa fun r hr => ⟨h1 r hr, h2 r hr⟩
    exact hne (by rw [zero_dotProduct, add_zero])
  · intro ho c kappa hk
    refine hf c kappa fun r hr hs => ?_
    by_contra hne
    exact ho ⟨c, kappa, fun r hr => (hk r hr).1, fun r hr => (hk r hr).2, r, hr, hs, hne⟩

/-! ## The log-likelihood in the chart -/

/-- the second number of a row: `c + gamma ⬝ᵥ z` -/
def place (r : PHRow p) (e : ℝ × ℝ × (Fin p → ℝ)) : ℝ := e.2.1 + e.2.2 ⬝ᵥ r.z

noncomputable def pvals (rows : List (PHRow p)) (e : ℝ × ℝ × (Fin p → ℝ)) : ℝ :=
  (rows.map fun r => val r.row e.1 (place r e)).sum

section
variable {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.NoWindow)
include h hw

lemma phLogLik_eq_pvals {e : ℝ × ℝ × (Fin p → ℝ)} (he : 0 < e.1) :
    phLogLik rows (exp (-e.2.1 / e.1)) e.1 e.2.2 = pvals rows e := by
  unfold phLogLik pvals
  refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
  rw [phScale_no_windows, ← lineRow_eq_val (h r hr) (hw r hr) he]
  rfl

lemma phLogLik_eq_pvals' {a b : ℝ} (g : Fin p → ℝ) (ha : 0 < a) (hb : 0 < b) :
    phLogLik rows a b g = pvals rows (b, -(b * log a), g) := by
  rw [← phLogLik_eq_pvals h hw (e := (b, -(b * log a), g)) hb]
  simp only
  rw [line_of_scale ha hb]

lemma phBest_of_pvals {e : ℝ × ℝ × (Fin p → ℝ)} (he : 0 < e.1)
    (hmax : ∀ e' : ℝ × ℝ × (Fin p → ℝ), 0 < e'.1 → pvals rows e' ≤ pvals rows e) :
    IsPHBest rows (exp (-e.2.1 / e.1)) e.1 e.2.2 := by
  refine ⟨exp_pos _, he, fun a b g ha hb => ?_⟩
  rw [phLogLik_eq_pvals h hw he, phLogLik_eq_pvals' h hw g ha hb]
  exact hmax (b, -(b * log a), g) hb

lemma pvals_of_phBest {a b : ℝ} {g : Fin p → ℝ} (hbest : IsPHBest rows a b g)
    {e : ℝ × ℝ × (Fin p → ℝ)} (he : 0 < e.1) : pvals rows e ≤ pvals rows (b, -(b * log a), g) := by
  rw [← phLogLik_eq_pvals h hw he, ← phLogLik_eq_pvals' h hw g hbest.1 hbest.2.1]
  exact hbest.2.2 _ _ _ (exp_pos _) he

/-! ## If a rule explains every row, or some mix is one-sided -/

lemma none_if_rule (h2 : ∃ r ∈ rows, r.row.TwoEnds) (hr : RuleExplains rows) :
    ¬∃ a b g, IsPHBest rows a b g := by
  rintro ⟨a, b, g, hbest⟩
  obtain ⟨c, kappa, hr⟩ := hr
  have hb := hbest.2.1
  have k := pvals_of_phBest h hw hbest (e := (b + 1, -(b * log a) - c, g - kappa))
    (show 0 < b + 1 by linarith)
  refine absurd k (not_le.mpr ?_)
  have move : ∀ r : PHRow p, place r (b + 1, -(b * log a) - c, g - kappa) =
      place r (b, -(b * log a), g) - 1 * log (exp (c + kappa ⬝ᵥ r.z)) := fun r => by
    simp only [place, sub_dotProduct, log_exp]; ring
  obtain ⟨r, hrow, hr2⟩ := h2
  unfold pvals
  refine List.sum_lt_sum _ _ (fun r hrow => ?_) ⟨r, hrow, ?_⟩
  · rw [move]; exact (gather (h r hrow) (hw r hrow) (exp_pos _) (hr r hrow) hb one_pos).1
  · rw [move]; exact (gather (h r hrow) (hw r hrow) (exp_pos _) (hr r hrow) hb one_pos).2 hr2

end

lemma logF_strict {y z : ℝ} (h : y < z) : logF y < logF z := by
  unfold logF
  apply log_lt_log (one_sub_pos y)
  linarith [exp_lt_exp.mpr (neg_lt_neg (exp_lt_exp.mpr h))]

/-- A push of the law away from what is known of the unit is a gain. -/
lemma push_away {row : Row} (h : row.Legal) (hw : row.NoWindow) (b c : ℝ) {d : ℝ}
    (h1 : row.StartsInside → d ≤ 0) (h2 : row.EndsInside → 0 ≤ d) :
    val row b c ≤ val row b (c + d) ∧ (row.Says → d ≠ 0 → val row b c < val row b (c + d)) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, rfl⟩ : l = 0 ∧ r = ⊤ := hw
  obtain ⟨hn, -, h⟩ := h
  have hn : 0 < n := hn
  have zero : d = 0 → val ⟨seen, 0, ⊤, n⟩ b c ≤ val ⟨seen, 0, ⊤, n⟩ b (c + d) ∧
      (Row.Says ⟨seen, 0, ⊤, n⟩ → d ≠ 0 →
        val ⟨seen, 0, ⊤, n⟩ b c < val ⟨seen, 0, ⊤, n⟩ b (c + d)) := by
    intro h0
    rw [h0, add_zero]
    exact ⟨le_rfl, fun _ h' => absurd rfl h'⟩
  cases seen with
  | failedAt x => exact zero (le_antisymm (h1 h.1) (h2 (WithTop.coe_lt_top x)))
  | running x =>
    by_cases hx : 0 < x
    · have hd : d ≤ 0 := h1 hx
      simp only [val, ite_eq_left hx]
      refine ⟨mul_le_mul_of_nonneg_left (neg_le_neg (exp_le_exp.mpr (by linarith))) hn.le,
        fun _ hne => mul_lt_mul_of_pos_left (neg_lt_neg (exp_lt_exp.mpr ?_)) hn⟩
      have := lt_of_le_of_ne hd hne
      linarith
    · simp only [val, ite_eq_right hx]
      exact ⟨le_rfl, fun hs => absurd hs hx⟩
  | failedBy x =>
    have hd : 0 ≤ d := h2 (WithTop.coe_lt_top x)
    simp only [val]
    refine ⟨mul_le_mul_of_nonneg_left (logF_mono (by linarith)) hn.le,
      fun _ hne => mul_lt_mul_of_pos_left (logF_strict ?_) hn⟩
    have := lt_of_le_of_ne hd hne.symm
    linarith
  | failedBetween u v =>
    have hd : 0 ≤ d := h2 (WithTop.coe_lt_top v)
    by_cases hu : 0 < u
    · exact zero (le_antisymm (h1 hu) hd)
    · simp only [val, ite_eq_right hu]
      refine ⟨mul_le_mul_of_nonneg_left (logF_mono (by linarith)) hn.le,
        fun _ hne => mul_lt_mul_of_pos_left (logF_strict ?_) hn⟩
      have := lt_of_le_of_ne hd hne.symm
      linarith

lemma none_if_oneSided {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hw : ∀ r ∈ rows, r.row.NoWindow) (ho : OneSided rows) : ¬∃ a b g, IsPHBest rows a b g := by
  rintro ⟨a, b, g, hbest⟩
  obtain ⟨c, kappa, h1, h2, r, hrow, hs, hne⟩ := ho
  have k := pvals_of_phBest h hw hbest (e := (b, -(b * log a) + c, g + kappa)) hbest.2.1
  refine absurd k (not_le.mpr ?_)
  have move : ∀ r : PHRow p, place r (b, -(b * log a) + c, g + kappa) =
      place r (b, -(b * log a), g) + (c + kappa ⬝ᵥ r.z) := fun r => by
    simp only [place, add_dotProduct]; ring
  unfold pvals
  refine List.sum_lt_sum _ _ (fun r hrow => ?_) ⟨r, hrow, ?_⟩
  · rw [move]; exact (push_away (h r hrow) (hw r hrow) _ _ (h1 r hrow) (h2 r hrow)).1
  · rw [move]; exact (push_away (h r hrow) (hw r hrow) _ _ (h1 r hrow) (h2 r hrow)).2 hs hne

/-! ## If neither -/

/-- how far a row is from being explained, along the direction `(b, w)` -/
noncomputable def off (row : Row) (b w : ℝ) : ℝ :=
  match row.seen with
  | .failedAt x => max (b * log x + w) 0 + max (-(b * log x + w)) 0
  | .running x => if 0 < x then max (b * log x + w) 0 else 0
  | .failedBy x => max (-(b * log x + w)) 0
  | .failedBetween u v => (if 0 < u then max (b * log u + w) 0 else 0) + max (-(b * log v + w)) 0

lemma off_nonneg (row : Row) (b w : ℝ) : 0 ≤ off row b w := by
  have h1 : ∀ y : ℝ, 0 ≤ max y 0 := fun y => le_max_right _ _
  unfold off
  split
  · exact add_nonneg (h1 _) (h1 _)
  · split_ifs
    · exact h1 _
    · exact le_rfl
  · exact h1 _
  · split_ifs
    · exact add_nonneg (h1 _) (h1 _)
    · exact add_nonneg le_rfl (h1 _)

lemma off_scale (row : Row) (b w : ℝ) {t : ℝ} (ht : 0 ≤ t) : off row (t * b) (t * w) = t * off row b w := by
  have k : ∀ y : ℝ, max (t * y) 0 = t * max y 0 := fun y => by
    rw [mul_max_of_nonneg _ _ ht, mul_zero]
  have e : ∀ x : ℝ, t * b * log x + t * w = t * (b * log x + w) := fun x => by ring
  have e' : ∀ x : ℝ, -(t * (b * log x + w)) = t * -(b * log x + w) := fun x => by ring
  unfold off
  split
  · rw [e, e', k, k]; ring
  · split_ifs
    · rw [e, k]
    · simp
  · rw [e, e', k]
  · split_ifs
    · rw [e, e, e', k, k]; ring
    · rw [e, e', k]; ring

lemma off_continuous (row : Row) : Continuous fun q : ℝ × ℝ => off row q.1 q.2 := by
  unfold off
  split
  · fun_prop
  · split_ifs <;> fun_prop
  · fun_prop
  · split_ifs <;> fun_prop

/-- A row falls at least as fast as a line in every direction that does not explain it. -/
lemma val_le_off {row : Row} (h : row.Legal) (hw : row.NoWindow) {b : ℝ} (hb : Fine row b) (w : ℝ) :
    val row b w ≤ base row b - row.n / 4 * off row b w := by
  have hn : 0 < row.n := h.1
  obtain ⟨k0, k1, k2⟩ := val_bounds h hw hb w
  have up : ∀ s, row.LivedTo s → val row b w ≤ base row b - row.n / 2 * max (b * log s + w) 0 := by
    intro s hs
    have h1 := k1 s hs
    have h2 : max (b * log s + w) 0 ≤ exp (b * log s + w) :=
      max_le (by linarith [add_one_le_exp (b * log s + w)]) (exp_pos _).le
    have := mul_le_mul_of_nonneg_left h2 (by linarith : 0 ≤ row.n / 2)
    linarith
  have down : ∀ e, row.DeadBy e → val row b w ≤ base row b - row.n / 2 * max (-(b * log e + w)) 0 := by
    intro e he
    have h1 := k2 e he
    rcases le_total (-(b * log e + w)) 0 with h' | h'
    · rw [max_eq_right h']; linarith
    · rw [max_eq_left h']; nlinarith
  have m1 : ∀ y : ℝ, 0 ≤ row.n / 4 * max y 0 := fun y =>
    mul_nonneg (by linarith) (le_max_right _ _)
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, rfl⟩ : l = 0 ∧ r = ⊤ := hw
  obtain ⟨-, -, h⟩ := h
  simp only [off] at *
  cases seen with
  | failedAt x =>
    have h1 := up x ⟨h.1, rfl⟩
    have h2 := down x ⟨h.1, rfl⟩
    simp only
    linarith
  | running x =>
    simp only
    split_ifs with hx
    · linarith [up x ⟨hx, rfl⟩, m1 (b * log x + w)]
    · linarith
  | failedBy x =>
    simp only
    linarith [down x ⟨h.1, rfl⟩, m1 (-(b * log x + w))]
  | failedBetween u v =>
    have h2 := down v ⟨lt_of_le_of_lt h.1 h.2.1, rfl⟩
    simp only
    split_ifs with hu
    · linarith [up u ⟨hu, rfl⟩]
    · linarith [m1 (-(b * log v + w))]

/-- A direction from which a row is not off. -/
lemma of_off_zero {row : Row} (h : row.Legal) (hw : row.NoWindow) {b w : ℝ} (h0 : off row b w = 0) :
    (∀ s, row.LivedTo s → b * log s + w ≤ 0) ∧ ∀ e, row.DeadBy e → 0 ≤ b * log e + w := by
  have m1 : ∀ y : ℝ, 0 ≤ max y 0 := fun y => le_max_right _ _
  have m2 : ∀ y : ℝ, max y 0 = 0 → y ≤ 0 := fun y hy => hy ▸ le_max_left y 0
  obtain ⟨seen, l, r, n⟩ := row
  unfold off at h0
  cases seen with
  | failedAt x =>
    simp only at h0
    have h1 := m2 _ (le_antisymm (by linarith [m1 (-(b * log x + w))]) (m1 (b * log x + w)))
    have h2 := m2 _ (le_antisymm (by linarith [m1 (b * log x + w)]) (m1 (-(b * log x + w))))
    exact ⟨fun s hs => by obtain ⟨-, rfl⟩ := hs; exact h1,
      fun e he => by obtain ⟨-, rfl⟩ := he; linarith⟩
  | running x =>
    simp only at h0
    refine ⟨fun s hs => ?_, fun e he => absurd he.2 id⟩
    obtain ⟨hs, rfl⟩ := hs
    rw [ite_eq_left hs] at h0
    exact m2 _ h0
  | failedBy x =>
    simp only at h0
    refine ⟨fun s hs => absurd hs.2 id, fun e he => ?_⟩
    obtain ⟨-, rfl⟩ := he
    linarith [m2 _ h0]
  | failedBetween u v =>
    simp only at h0
    have a0 : 0 ≤ if 0 < u then max (b * log u + w) 0 else 0 := by
      split_ifs
      · exact m1 _
      · exact le_rfl
    refine ⟨fun s hs => ?_, fun e he => ?_⟩
    · obtain ⟨hs, rfl⟩ := hs
      rw [ite_eq_left hs] at h0 a0
      exact m2 _ (le_antisymm (by linarith [m1 (-(b * log v + w))]) a0)
    · obtain ⟨-, rfl⟩ := he
      linarith [m2 _ (le_antisymm (by linarith) (m1 (-(b * log v + w))))]

lemma livedTo_of_starts {row : Row} (hw : row.NoWindow) (h : row.StartsInside) : ∃ s, row.LivedTo s := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, rfl⟩ : l = 0 ∧ r = ⊤ := hw
  cases seen with
  | failedAt x => exact ⟨x, h, rfl⟩
  | running x => exact ⟨x, h, rfl⟩
  | failedBy x => exact absurd h id
  | failedBetween u v => exact ⟨u, h, rfl⟩

lemma deadBy_of_ends {row : Row} (hl : row.Legal) (hw : row.NoWindow) (h : row.EndsInside) :
    ∃ e, row.DeadBy e := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, rfl⟩ : l = 0 ∧ r = ⊤ := hw
  obtain ⟨-, -, hl⟩ := hl
  cases seen with
  | failedAt x => exact ⟨x, hl.1, rfl⟩
  | running x => exact absurd h id
  | failedBy x => exact ⟨x, hl.1, rfl⟩
  | failedBetween u v => exact ⟨v, lt_of_le_of_lt hl.1 hl.2.1, rfl⟩

/-- A fall in proportion to the way gone, above 0 in every direction, is at least some fixed rate. -/
lemma least_fall {H : ℝ × ℝ × (Fin p → ℝ) → ℝ} (hcont : Continuous H)
    (hscale : ∀ (t : ℝ) (e : ℝ × ℝ × (Fin p → ℝ)), 0 ≤ t → H (t • e) = t * H e) (hH0 : ∀ e, 0 ≤ H e)
    (hzero : ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 ≤ e.1 → H e = 0 → e = 0) :
    ∃ d, 0 < d ∧ ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 ≤ e.1 → d * ‖e‖ ≤ H e := by
  set S := Metric.sphere (0 : ℝ × ℝ × (Fin p → ℝ)) 1 ∩ {e | 0 ≤ e.1} with hS
  have hcomp : IsCompact S :=
    (isCompact_sphere _ _).inter_right (isClosed_le continuous_const continuous_fst)
  have hne : S.Nonempty := by
    refine ⟨(1, 0, 0), ?_, show (0:ℝ) ≤ 1 from zero_le_one⟩
    rw [mem_sphere_zero_iff_norm]
    simp [Prod.norm_def]
  obtain ⟨e0, he0, hmin⟩ := hcomp.exists_isMinOn hne hcont.continuousOn
  have hpos : 0 < H e0 := by
    refine lt_of_le_of_ne (hH0 e0) fun hz => ?_
    have n1 := mem_sphere_zero_iff_norm.mp he0.1
    rw [hzero e0 he0.2 hz.symm, norm_zero] at n1
    exact zero_ne_one n1
  refine ⟨H e0, hpos, fun e he => ?_⟩
  rcases (norm_nonneg e).eq_or_lt with hz | hz
  · rw [← hz, mul_zero]; exact hH0 e
  · have hm : ‖e‖⁻¹ • e ∈ S := by
      refine ⟨?_, mul_nonneg (inv_pos.mpr hz).le he⟩
      rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hz.ne']
    have k : H e0 ≤ H (‖e‖⁻¹ • e) := hmin hm
    rw [hscale _ _ (inv_pos.mpr hz).le, inv_mul_eq_div, le_div_iff₀ hz] at k
    exact k

section
variable {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.NoWindow)
  (hf : FullRank rows) (hr : ¬RuleExplains rows) (ho : ¬OneSided rows)
include h hw hf hr ho

/-- Every direction leaves some row unexplained. -/
lemma direction_off {e : ℝ × ℝ × (Fin p → ℝ)} (hb : 0 ≤ e.1)
    (h0 : ∀ r ∈ rows, off r.row e.1 (place r e) = 0) : e = 0 := by
  have k := fun r hrow => of_off_zero (h r hrow) (hw r hrow) (h0 r hrow)
  rcases hb.eq_or_lt with hb | hb
  · -- the shape stays: a mix of the covariates
    rw [← hb] at k
    simp only [zero_mul, zero_add] at k
    have all : ∀ r ∈ rows, r.row.Says → e.2.1 + e.2.2 ⬝ᵥ r.z = 0 := by
      intro r hrow hs
      by_contra hne
      exact ho ⟨e.2.1, e.2.2, fun r hrow hs => by
          obtain ⟨s, hs⟩ := livedTo_of_starts (hw r hrow) hs
          exact (k r hrow).1 s hs,
        fun r hrow hs => by
          obtain ⟨s, hs⟩ := deadBy_of_ends (h r hrow) (hw r hrow) hs
          exact (k r hrow).2 s hs, r, hrow, hs, hne⟩
    have := hf _ _ all
    exact Prod.ext hb.symm (Prod.ext this.1 this.2)
  · -- the law gathers at a rule
    exfalso
    apply hr
    refine ⟨-e.2.1 / e.1, (-1 / e.1) • e.2.2, fun r hrow => ?_⟩
    have ht : -e.2.1 / e.1 + ((-1 / e.1) • e.2.2) ⬝ᵥ r.z = -place r e / e.1 := by
      rw [smul_dotProduct, smul_eq_mul, place]; ring
    rw [ht]
    refine explained_of (h r hrow) (hw r hrow) (fun s hs => ?_) fun v hv => ?_
    · have k1 := (k r hrow).1 s hs
      rw [← log_le_iff_le_exp hs.1, le_div_iff₀ hb]; linarith
    · have k1 := (k r hrow).2 v hv
      rw [← le_log_iff_exp_le hv.1, div_le_iff₀ hb]; linarith

/-- The log-likelihood falls at least as fast as a line in every direction. -/
lemma pvals_falls : (∃ C, ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 < e.1 →
      pvals rows e ≤ failedWeight (rows.map PHRow.row) * log e.1 + C) ∧
    ∃ C d, 0 < d ∧ ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 ≤ e.1 → (∀ r ∈ rows, Fine r.row e.1) →
      pvals rows e ≤ C - d * ‖e‖ := by
  set N := failedWeight (rows.map PHRow.row) with hN'
  have hN : 0 ≤ N := failedWeight_nonneg fun row hrow => by
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hrow; exact h r hr
  set C := ((rows.map PHRow.row).map fun row => row.failed * -log row.last).sum with hC
  set H := fun e : ℝ × ℝ × (Fin p → ℝ) =>
    (rows.map fun r => r.row.n / 4 * off r.row e.1 (place r e)).sum with hH
  have hnn : ∀ e, ∀ r ∈ rows, 0 ≤ r.row.n / 4 * off r.row e.1 (place r e) := fun e r hrow =>
    mul_nonneg (by linarith [(h r hrow).1]) (off_nonneg _ _ _)
  have hH0 : ∀ e, 0 ≤ H e := fun e => List.sum_nonneg fun y hy => by
    obtain ⟨r, hrow, rfl⟩ := List.mem_map.mp hy; exact hnn e r hrow
  have main : ∀ e : ℝ × ℝ × (Fin p → ℝ), (∀ r ∈ rows, Fine r.row e.1) →
      pvals rows e ≤ N * log e.1 + C - H e := by
    intro e he
    have b1 : (rows.map fun r => base r.row e.1).sum = N * log e.1 + C := by
      rw [← base_sum, List.map_map]; rfl
    rw [← b1, le_sub_iff_add_le, hH, pvals, ← List.sum_map_add]
    exact List.sum_le_sum fun r hrow => by
      linarith [val_le_off (h r hrow) (hw r hrow) (he r hrow) (place r e)]
  have hcont : Continuous H := by
    apply continuous_list_sum
    intro r _
    have hp : Continuous fun e : ℝ × ℝ × (Fin p → ℝ) => (e.1, place r e) := by
      unfold place
      have : Continuous fun e : ℝ × ℝ × (Fin p → ℝ) => e.2.2 ⬝ᵥ r.z := by
        unfold dotProduct; fun_prop
      fun_prop
    exact continuous_const.mul ((off_continuous r.row).comp hp)
  have hscale : ∀ (t : ℝ) (e : ℝ × ℝ × (Fin p → ℝ)), 0 ≤ t → H (t • e) = t * H e := by
    intro t e ht
    rw [hH]
    simp only
    rw [← List.sum_map_mul_left]
    refine congrArg List.sum (List.map_congr_left fun r _ => ?_)
    have e1 : place r (t • e) = t * place r e := by
      show t * e.2.1 + (t • e.2.2) ⬝ᵥ r.z = _
      rw [smul_dotProduct, smul_eq_mul, place]; ring
    rw [e1]
    show r.row.n / 4 * off r.row (t * e.1) (t * place r e) = _
    rw [off_scale _ _ _ ht]; ring
  have hzero : ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 ≤ e.1 → H e = 0 → e = 0 := by
    intro e he hz
    refine direction_off h hw hf hr ho he fun r hrow => ?_
    by_contra hne
    have hlt : 0 < r.row.n / 4 * off r.row e.1 (place r e) :=
      mul_pos (by linarith [(h r hrow).1]) (lt_of_le_of_ne (off_nonneg _ _ _) (Ne.symm hne))
    have := List.sum_lt_sum (l := rows) (fun _ => (0:ℝ)) _ (hnn e) ⟨r, hrow, hlt⟩
    simp only [List.map_const', List.sum_replicate, smul_zero] at this
    exact absurd hz.symm (ne_of_lt this)
  obtain ⟨d, hd, fall⟩ := least_fall hcont hscale hH0 hzero
  refine ⟨⟨C, fun e he => by linarith [main e fun _ _ => Or.inl he, hH0 e]⟩, ?_⟩
  obtain ⟨L, -, hlog⟩ := log_le_line hN (half_pos hd)
  refine ⟨L + C, d / 2, half_pos hd, fun e he hfine => ?_⟩
  have h1 := main e hfine
  have h2 := hlog e.1 he
  have h3 := fall e he
  have h4 : e.1 ≤ ‖e‖ := (le_abs_self _).trans (norm_fst_le e)
  have h5 := mul_le_mul_of_nonneg_left h4 (half_pos hd).le
  linarith

/-- The points above any level are bounded. -/
lemma pvals_bounded : (∃ C, ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 < e.1 →
      pvals rows e ≤ failedWeight (rows.map PHRow.row) * log e.1 + C) ∧
    ∀ K, ∃ R, ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 < e.1 → K ≤ pvals rows e → ‖e‖ ≤ R := by
  obtain ⟨h1, C, d, hd, k⟩ := pvals_falls h hw hf hr ho
  refine ⟨h1, fun K => ⟨(C - K) / d, fun e he hK => ?_⟩⟩
  rw [le_div_iff₀ hd]
  linarith [k e he.le fun _ _ => Or.inl he]

/-- They have a shape that stays away from 0. -/
lemma pvals_shape (h2 : ∃ r ∈ rows, r.row.TwoEnds) (K : ℝ) :
    ∃ b0, 0 < b0 ∧ ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 < e.1 → K ≤ pvals rows e → b0 ≤ e.1 := by
  obtain ⟨⟨C, hC⟩, -⟩ := pvals_bounded h hw hf hr ho
  have hl : ∀ row ∈ rows.map PHRow.row, row.Legal := fun row hrow => by
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hrow; exact h r hr
  rcases (failedWeight_nonneg hl).eq_or_lt with hN | hN
  · obtain ⟨r, hrow, hrow2⟩ := h2
    have hn0 : 0 < r.row.n := (h r hrow).1
    have hrl := (h r hrow).2.2
    obtain ⟨u, v, hseen, hu⟩ : ∃ u v, r.row.seen = .failedBetween u v ∧ 0 < u := by
      rcases hrow2 with ⟨x, hx⟩ | h'
      · exfalso
        have k : ((rows.map PHRow.row).map fun _ => (0:ℝ)).sum <
            ((rows.map PHRow.row).map Row.failed).sum := by
          refine List.sum_lt_sum _ _ (fun row hrow => ?_)
            ⟨r.row, List.mem_map_of_mem hrow, ?_⟩
          · unfold Row.failed; split
            · exact (hl row hrow).1.le
            · exact le_rfl
          · simpa [Row.failed, hx] using hn0
        rw [show ((rows.map PHRow.row).map Row.failed).sum = 0 from hN.symm,
          show ((rows.map PHRow.row).map fun _ => (0:ℝ)).sum = 0 by
            generalize rows.map PHRow.row = l
            simp] at k
        exact lt_irrefl _ k
      · exact h'
    have huv : u < v := by simp only [hseen] at hrl; exact hrl.2.1
    have hD0 : 0 < log v - log u := sub_pos.mpr (log_lt_log hu huv)
    set C1 := ((rows.map PHRow.row).map fun row => row.failed * -log row.last).sum with hC1
    have hE := exp_pos ((K - C1) / r.row.n)
    refine ⟨log (1 + exp ((K - C1) / r.row.n)) / (log v - log u),
      div_pos (log_pos (by linarith)) hD0, fun e hb hge => ?_⟩
    obtain ⟨hw1, hsmall⟩ := range_small hu huv hb (place r e)
    have hval : val r.row e.1 (place r e) ≤
        base r.row e.1 + r.row.n * log (exp (e.1 * (log v - log u)) - 1) := by
      have hbase : base r.row e.1 = 0 := by simp [base, Row.failed, hseen]
      rw [hbase, zero_add]
      simp only [val, hseen, ite_eq_left hu]
      exact mul_le_mul_of_nonneg_left hsmall hn0.le
    -- the other rows add no more than their bounds
    have k : pvals rows e ≤ (rows.map fun r => base r.row e.1).sum +
        r.row.n * log (exp (e.1 * (log v - log u)) - 1) := by
      have aux : ∀ l : List (PHRow p), (∀ r ∈ l, r ∈ rows) → r ∈ l →
          (l.map fun r => val r.row e.1 (place r e)).sum ≤ (l.map fun r => base r.row e.1).sum +
            r.row.n * log (exp (e.1 * (log v - log u)) - 1) := by
        intro l
        induction l with
        | nil => intro _ h'; exact absurd h' List.not_mem_nil
        | cons r' l ih =>
          intro hsub hmem
          have one : ∀ r ∈ rows, val r.row e.1 (place r e) ≤ base r.row e.1 := fun r hrow =>
            (val_bounds (h r hrow) (hw r hrow) (Or.inl hb : Fine r.row e.1) _).1
          simp only [List.map_cons, List.sum_cons]
          rcases List.mem_cons.mp hmem with h' | h'
          · rw [← h']
            have := List.sum_le_sum (l := l) fun r hr => one r (hsub r (List.mem_cons_of_mem _ hr))
            linarith
          · have := ih (fun r hr => hsub r (List.mem_cons_of_mem _ hr)) h'
            linarith [one r' (hsub r' List.mem_cons_self)]
      exact aux rows (fun _ h => h) hrow
    have b1 : (rows.map fun r => base r.row e.1).sum = C1 := by
      have : (rows.map fun r => base r.row e.1).sum =
          failedWeight (rows.map PHRow.row) * log e.1 + C1 := by
        rw [← base_sum, List.map_map]; rfl
      rw [this, ← hN, zero_mul, zero_add]
    rw [b1] at k
    have k5 : (K - C1) / r.row.n ≤ log (exp (e.1 * (log v - log u)) - 1) := by
      rw [div_le_iff₀ hn0]; linarith
    rw [div_le_iff₀ hD0, log_le_iff_le_exp (by linarith)]
    have := (le_log_iff_exp_le hw1).mp k5
    linarith
  · refine ⟨exp ((K - C) / failedWeight (rows.map PHRow.row)), exp_pos _, fun e hb hge => ?_⟩
    rw [← le_log_iff_exp_le hb, div_le_iff₀ hN]
    linarith [hC e hb]

/-- The ends of the ranges then tell all parameters apart. -/
lemma rankOfEnds_of : RankOfEnds rows := by
  intro c kappa d hk
  have key : ∀ (s : ℝ), 0 ≤ s * d → (s * d, s * c, s • kappa) = (0 : ℝ × ℝ × (Fin p → ℝ)) := by
    intro s hs
    refine direction_off h hw hf hr ho hs fun r hrow => ?_
    have z : ∀ e, r.row.HasEnd e → s * d * log e + place r (s * d, s * c, s • kappa) = 0 := by
      intro e he
      have := hk r hrow e he
      simp only [place, smul_dotProduct, smul_eq_mul]
      linear_combination s * this
    have hl := h r hrow
    have hw' := hw r hrow
    generalize place r (s * d, s * c, s • kappa) = w at z ⊢
    generalize r.row = row at z hl hw' ⊢
    obtain ⟨seen, l, r', n⟩ := row
    obtain ⟨rfl, rfl⟩ : l = 0 ∧ r' = ⊤ := hw'
    obtain ⟨-, -, hl⟩ := hl
    unfold off
    cases seen with
    | failedAt x => simp only; rw [z x ⟨hl.1, rfl⟩]; simp
    | running x =>
      simp only
      split_ifs with hx
      · rw [z x ⟨hx, rfl⟩]; simp
      · rfl
    | failedBy x => simp only; rw [z x ⟨hl.1, rfl⟩]; simp
    | failedBetween u v =>
      simp only
      rw [z v ⟨lt_of_le_of_lt hl.1 hl.2.1, Or.inr rfl⟩]
      split_ifs with hu
      · rw [z u ⟨hu, Or.inl rfl⟩]; simp
      · simp
  rcases le_total 0 d with hd | hd
  · have k := key 1 (by linarith)
    simp only [one_mul, one_smul] at k
    exact ⟨congrArg (fun e => e.2.1) k, congrArg (fun e => e.2.2) k, congrArg Prod.fst k⟩
  · have k := key (-1) (by linarith)
    have k1 : -1 * d = 0 := congrArg Prod.fst k
    have k2 : -1 * c = 0 := congrArg (fun e => e.2.1) k
    have k3 : (-1 : ℝ) • kappa = 0 := congrArg (fun e => e.2.2) k
    exact ⟨by linarith, (smul_eq_zero.mp k3).resolve_left (by norm_num), by linarith⟩

lemma ph_best_exists (h2 : ∃ r ∈ rows, r.row.TwoEnds) : ∃ a b g, IsPHBest rows a b g := by
  set e1 : ℝ × ℝ × (Fin p → ℝ) := (1, 0, 0) with he1
  set K := pvals rows e1 with hK
  obtain ⟨R, hR⟩ := (pvals_bounded h hw hf hr ho).2 K
  obtain ⟨b0, hb0, low⟩ := pvals_shape h hw hf hr ho h2 K
  set S := Metric.closedBall (0 : ℝ × ℝ × (Fin p → ℝ)) R ∩ {e | b0 ≤ e.1} with hS
  have hcomp : IsCompact S :=
    (isCompact_closedBall _ _).inter_right (isClosed_le continuous_const continuous_fst)
  have hin : ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 < e.1 → K ≤ pvals rows e → e ∈ S := fun e he hge =>
    ⟨mem_closedBall_zero_iff.mpr (hR e he hge), low e he hge⟩
  have hmem : e1 ∈ S := hin e1 one_pos le_rfl
  have hsub : ∀ e ∈ S, 0 < e.1 := fun e he => lt_of_lt_of_le hb0 he.2
  have hcont : ContinuousOn (pvals rows) S := by
    have hc := (ph_strict_no_windows h hw (Or.inr (rankOfEnds_of h hw hf hr ho))).concaveOn.continuousOn
      (isOpen_lt continuous_const continuous_fst)
    exact (hc.mono hsub).congr fun e he => (phLogLik_eq_pvals h hw (hsub e he)).symm
  obtain ⟨e, he, hmax⟩ := hcomp.exists_isMaxOn ⟨e1, hmem⟩ hcont
  have hK1 : K ≤ pvals rows e := hmax hmem
  refine ⟨_, _, _, phBest_of_pvals h hw (hsub e he) fun e' he' => ?_⟩
  by_cases hlt : K ≤ pvals rows e'
  · exact hmax (hin e' he' hlt)
  · exact (not_le.mp hlt).le.trans hK1

end

/-! ## The theorems -/

/-- **When there is a best answer.** No windows, covariates of full rank, and a failure at a known age or a range that starts
after the age 0. -/
theorem ph_best_iff_no_windows {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hw : ∀ r ∈ rows, r.row.NoWindow) (hf : FullRank rows) (h2 : ∃ r ∈ rows, r.row.TwoEnds) :
    (∃ a b g, IsPHBest rows a b g) ↔ ¬RuleExplains rows ∧ NotSeparated rows := by
  rw [notSeparated_iff hf]
  exact ⟨fun hb => ⟨fun hr => none_if_rule h hw h2 hr hb, fun ho => none_if_oneSided h hw ho hb⟩,
    fun hc => ph_best_exists h hw hf hc.1 hc.2 h2⟩

lemma IsPHBest.isPHTop {rows : List (PHRow p)} {a b : ℝ} {g : Fin p → ℝ} (h : IsPHBest rows a b g) :
    IsPHTop rows a b g := by
  refine ⟨h.1, h.2.1, ?_⟩
  have h1 : ∀ᶠ q : ℝ × ℝ × (Fin p → ℝ) in 𝓝 (a, b, g), 0 < q.1 :=
    continuousAt_fst.eventually (lt_mem_nhds h.1)
  have h2 : ∀ᶠ q : ℝ × ℝ × (Fin p → ℝ) in 𝓝 (a, b, g), 0 < q.2.1 :=
    (continuousAt_snd.fst).eventually (lt_mem_nhds h.2.1)
  filter_upwards [h1, h2] with q h1 h2 using h.2.2 _ _ _ h1 h2

/-- **There is only one.** Two best answers of such data are the same. -/
theorem ph_one_best_no_windows {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hw : ∀ r ∈ rows, r.row.NoWindow) (hf : FullRank rows) (h2 : ∃ r ∈ rows, r.row.TwoEnds)
    {a b a' b' : ℝ} {g g' : Fin p → ℝ} (hb : IsPHBest rows a b g) (hb' : IsPHBest rows a' b' g') :
    (a, b, g) = (a', b', g') := by
  have hc := (ph_best_iff_no_windows h hw hf h2).mp ⟨a, b, g, hb⟩
  exact ph_one_top_no_windows h hw (Or.inr (rankOfEnds_of h hw hf hc.1 ((notSeparated_iff hf).mp hc.2))) hb.isPHTop hb'.isPHTop

end Surpyval

#print axioms Surpyval.ph_best_iff_no_windows
#print axioms Surpyval.ph_one_best_no_windows
