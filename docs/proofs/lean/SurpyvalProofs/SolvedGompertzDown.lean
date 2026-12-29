import SurpyvalProofs.SolvedGompertzCurve
import SurpyvalProofs.SolvedManyPeaksStart
import SurpyvalProofs.SolvedManyPeaksRight
import SurpyvalProofs.TruncatedLimitsCeiling

/-!
# The ceiling for shapes far below 0

Lemma 2 of `docs/proofs/solved_gompertz.rst`: a number that no Gompertz with a shape from `-B` down passes (`down_above`, `shown_above`), with an age `c` left free; and with the page's `c` (`LastEntry`) it tends to the limit `R`, *failure at entry or
never* (`entryLimit`), or to minus infinity where the rows rule that out (`down_tends`). `EndCeiling` is what Theorem 1 needs of a ceiling here; the least over a few ages, the page's among them, is one (`few_serve`).
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzDown

open SolvedGompertzCurve SolvedManyPeaksBest SolvedManyPeaksCeiling SolvedManyPeaksStart TruncatedTouch TruncatedLimitsCeiling

variable {rows : List Row}

/-- The rows of `I`: the unit started late in its window, and is known to have failed. -/
def Row.LateGone (row : Row) : Prop := row.l < row.aliveAt ∧ (row.exact = 1 ∨ row.goneBy ≠ ⊤)

/-- The rows of `F`, but for `c`: found failed by an age, not known to have lived past its entry, in a window without an end. -/
def Row.EntryGone (row : Row) : Prop := row.aliveAt = row.l ∧ row.r = ⊤ ∧ row.goneBy ≠ ⊤

/-- The rows of `H`, but for `c`: still running after its entry, in a window without an end. -/
def Row.StillThere (row : Row) : Prop := row.l < row.aliveAt ∧ row.exact = 0 ∧ row.goneBy = ⊤

open Classical in
/-- What a unit of the row adds at most at all shapes from `-B` down, with `lam` the hazard that is to come from the age `c` on. -/
noncomputable def Row.downCost (B c lam : ℝ) (row : Row) : ℝ :=
  if Row.LateGone row then -(B * (row.aliveAt - row.l)) - log (1 - exp (-(B * (row.aliveAt - row.l)))) + row.exact * log B
  else if Row.EntryGone row ∧ c ≤ row.l then log (1 - exp (-(lam * exp (-(B * (row.l - c))))))
  else if Row.StillThere row ∧ row.l ≤ c then -(lam * exp (B * (c - row.l)) * (1 - exp (-(B * (row.aliveAt - row.l)))))
  else 0

/-- What Lemma 2 shows at `B` with the age `c`: a number `V` that is at least its `E₂(B)`. -/
def DownBoundAt (rows : List Row) (B c V : ℝ) : Prop :=
  0 < B ∧ (∀ row ∈ rows, row.exact = 1 → 1 ≤ B * (row.aliveAt - row.l)) ∧ ∀ lam, 0 < lam → (sumRows rows fun row => row.n * Row.downCost B c lam row) ≤ V

/-- The same for some age `c`. -/
def DownBound (rows : List Row) (B V : ℝ) : Prop := ∃ c, DownBoundAt rows B c V

/-- The page's `E₂(B)` with the age `c`: the highest value over all `lam`. -/
noncomputable def downAt (rows : List Row) (c B : ℝ) : EReal := ⨆ lam : Ioi (0:ℝ), ((sumRows rows fun row => row.n * Row.downCost B c lam row : ℝ) : EReal)

/-- The page's `c`: the last start of all rows found failed that are not known to have lived past their entry, in a window without an end; any age if there are none. -/
def LastEntry (rows : List Row) (c : ℝ) : Prop := (∀ row ∈ rows, Row.EntryGone row → row.l ≤ c) ∧ ((∃ row ∈ rows, Row.EntryGone row) → ∃ row ∈ rows, Row.EntryGone row ∧ row.l = c)

lemma downAt_le {rows : List Row} {B c V : ℝ} (hV : DownBoundAt rows B c V) : downAt rows c B ≤ (V : EReal) := iSup_le fun lam => EReal.coe_le_coe_iff.mpr (hV.2.2 lam lam.2)

lemma last_entry_there (rows : List Row) : ∃ c, LastEntry rows c := by
  by_cases hF : ∃ row ∈ rows, Row.EntryGone row
  · obtain ⟨row, hr, hg⟩ := hF
    obtain ⟨rc, hrc, last⟩ := Set.exists_max_image {row | row ∈ rows ∧ Row.EntryGone row} (fun row => row.l) ((List.finite_toSet rows).subset fun row hr => hr.1) ⟨row, hr, hg⟩
    exact ⟨rc.l, fun row hr hg => last row ⟨hr, hg⟩, fun _ => ⟨rc, hrc.1, hrc.2, rfl⟩⟩
  · exact ⟨0, fun row hr hg => absurd ⟨row, hr, hg⟩ hF, fun hc => absurd hc hF⟩

/-- A ceiling for the shapes from `-B` down as the package may take it: not below the curve, and in the end not above `E₂(B)` with the page's `c`. -/
structure EndCeiling (rows : List Row) (E : ℝ → EReal) : Prop where
  above : ∀ B b, 0 < B → b ≤ -B → (gHighest rows b : EReal) ≤ E B
  near : ∃ c, LastEntry rows c ∧ ∀ᶠ B in atTop, E B ≤ downAt rows c B

/-- The ceiling for the shapes from `-B` down: the least of these numbers, over all ages `c`, and infinite where there is none. -/
noncomputable def downCeiling (rows : List Row) (B : ℝ) : EReal := sInf {V | ∃ V' : ℝ, DownBound rows B V' ∧ V = V'}

lemma row_down {row : Row} (h : row.Legal) {B c beta k : ℝ} (hB : 0 < B) (hBb : B ≤ beta) (hk : 0 < k) (hex : row.exact = 1 → 1 ≤ B * (row.aliveAt - row.l)) :
    row.gValue (-beta) k ≤ row.n * Row.downCost B c (k * (exp (-(beta * c)) / beta)) row := by
  classical
  obtain ⟨hn, -, hls, -, -, hkind⟩ := Row.parts h
  have hb := hB.trans_le hBb
  have own := row_steep h hB hBb hk le_rfl hex
  unfold Row.downCost
  split_ifs with c1 c2 c3
  · refine own.trans (le_of_eq ?_)
    unfold Row.steepDown
    rw [ite_eq_left (show row.l < row.aliveAt ∧ (row.exact = 1 ∨ row.goneBy ≠ ⊤) from c1)]
  · refine (row_steep h hB hBb hk c2.2 hex).trans (le_of_eq ?_)
    unfold Row.steepDown
    have n1 : ¬(row.l < row.aliveAt ∧ (row.exact = 1 ∨ row.goneBy ≠ ⊤)) := fun hc => by have := c2.1.1; linarith [hc.1]
    rw [ite_eq_right n1, ite_eq_left (show row.aliveAt = row.l ∧ row.r = ⊤ ∧ row.goneBy ≠ ⊤ from c2.1)]
  · refine own.trans (mul_le_mul_of_nonneg_left ?_ hn.le)
    obtain ⟨⟨a₁, a₂, a₃⟩, a₄⟩ := c3
    unfold Row.steepDown
    have n1 : ¬(row.l < row.aliveAt ∧ (row.exact = 1 ∨ row.goneBy ≠ ⊤)) := fun hc => c1 hc
    have n2 : ¬(row.aliveAt = row.l ∧ row.r = ⊤ ∧ row.goneBy ≠ ⊤) := fun hc => hc.2.2 a₃
    rw [ite_eq_right n1, ite_eq_right n2, ite_eq_left ⟨rfl, a₃⟩]
    have share : 0 ≤ 1 - exp (-(B * (row.aliveAt - row.l))) := (fail_pos (mul_pos hB (sub_pos.mpr a₁))).le
    have e : k * (exp (-(beta * row.l)) / beta) = k * (exp (-(beta * c)) / beta) * exp (beta * (c - row.l)) := by
      have : exp (-(beta * row.l)) = exp (-(beta * c)) * exp (beta * (c - row.l)) := by rw [← exp_add]; congr 1; ring
      rw [this]; ring
    have m : exp (B * (c - row.l)) ≤ exp (beta * (c - row.l)) := exp_le_exp.mpr (mul_le_mul_of_nonneg_right hBb (by linarith))
    rw [e]
    have : 0 < k * (exp (-(beta * c)) / beta) := by positivity
    exact neg_le_neg (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left m this.le) share)
  · refine own.trans (mul_le_mul_of_nonneg_left ?_ hn.le)
    unfold Row.steepDown
    rw [ite_eq_right (show ¬(row.l < row.aliveAt ∧ (row.exact = 1 ∨ row.goneBy ≠ ⊤)) from c1)]
    have pos : 0 < k * (exp (-(beta * row.l)) / beta) := by positivity
    split_ifs with d1 d2
    · have z : 0 < k * (exp (-(beta * row.l)) / beta) * exp (-(B * (row.l - row.l))) := by positivity
      exact log_nonpos (fail_pos z).le (by linarith [exp_pos (-(k * (exp (-(beta * row.l)) / beta) * exp (-(B * (row.l - row.l)))))])
    · refine neg_nonpos.mpr (mul_nonneg pos.le ?_)
      have : exp (-(B * (row.aliveAt - row.l))) ≤ 1 := exp_le_one_iff.mpr (neg_nonpos.mpr (mul_nonneg hB.le (by linarith)))
      linarith
    · exact le_rfl

lemma gHighest_le {b V : ℝ} (hV : ∀ k, 0 < k → gompLogLik rows b k ≤ V) : gHighest rows b ≤ V := by
  refine csSup_le ⟨_, 1, mem_Ioi.mpr one_pos, rfl⟩ ?_
  rintro _ ⟨k, hk, rfl⟩
  exact hV k hk

/-- **Lemma 2** of solved_gompertz.rst: no Gompertz with a shape from `-B` down is above the ceiling. -/
theorem down_above (h : ∀ row ∈ rows, row.Legal) {B b : ℝ} (hb : b ≤ -B) : (gHighest rows b : EReal) ≤ downCeiling rows B := by
  refine le_sInf ?_
  rintro _ ⟨V, ⟨c, hB, hex, hV⟩, rfl⟩
  refine EReal.coe_le_coe_iff.mpr (gHighest_le fun k hk => ?_)
  have hBb : B ≤ -b := by linarith
  have pos : 0 < k * (exp (-(-b * c)) / -b) := by have := hB.trans_le hBb; positivity
  rw [gompLogLik_eq h b hk]
  refine le_trans (sumRows_le fun row hr => ?_) (hV _ pos)
  have := row_down (h row hr) hB hBb hk (c := c) (hex row hr)
  rwa [neg_neg] at this

/-! ## The limit -/

open Classical in
/-- The weight of the units found failed that entered at the age `c`. -/
noncomputable def goneAt (rows : List Row) (c : ℝ) : ℝ := sumRows rows fun row => if Row.EntryGone row ∧ row.l = c then row.n else 0

open Classical in
/-- The weight of the units still running that entered at the age `c`. -/
noncomputable def thereAt (rows : List Row) (c : ℝ) : ℝ := sumRows rows fun row => if Row.StillThere row ∧ row.l = c then row.n else 0

/-- What rules out *failure at entry or never*: a unit that lived for some time after its entry and is known to have failed, or one still running that entered before one found failed. -/
def EntryRuledOut (rows : List Row) : Prop :=
  (∃ row ∈ rows, Row.LateGone row) ∨ ∃ row ∈ rows, Row.StillThere row ∧ ∃ row' ∈ rows, Row.EntryGone row' ∧ row.l < row'.l

/-- `R` of the page: the best limit where all that fail do so at their entry, and the others never. Minus infinity where the rows rule it out. Else, if the last entry `c` of those found failed is the first
of those running, `u log (u / (u + v)) + v log (v / (u + v))` with the weights of the two at `c`; and else 0. -/
noncomputable def entryLimit (rows : List Row) : EReal := by
  classical exact if EntryRuledOut rows then ⊥
    else if hc : ∃ c, (∃ row ∈ rows, Row.EntryGone row ∧ row.l = c) ∧ ∃ row ∈ rows, Row.StillThere row ∧ row.l = c then ((split (goneAt rows hc.choose) (thereAt rows hc.choose) : ℝ) : EReal) else 0

lemma still_only {row row' : Row} (hr : row ∈ rows) (hr' : row' ∈ rows) (h : ¬EntryRuledOut rows) (h1 : Row.StillThere row) (h2 : Row.EntryGone row') : row'.l ≤ row.l := by
  by_contra hc
  exact h (Or.inr ⟨row, hr, h1, row', hr', h2, not_le.mp hc⟩)

/-- The age `c` in the definition is one of a kind. -/
lemma entry_age {c c' : ℝ} (h : ¬EntryRuledOut rows) (h1 : (∃ row ∈ rows, Row.EntryGone row ∧ row.l = c) ∧ ∃ row ∈ rows, Row.StillThere row ∧ row.l = c)
    (h2 : (∃ row ∈ rows, Row.EntryGone row ∧ row.l = c') ∧ ∃ row ∈ rows, Row.StillThere row ∧ row.l = c') : c = c' := by
  obtain ⟨⟨r1, m1, g1, e1⟩, r2, m2, s2, e2⟩ := h1
  obtain ⟨⟨r3, m3, g3, e3⟩, r4, m4, s4, e4⟩ := h2
  have a := still_only m4 m1 h s4 g1
  have b := still_only m2 m3 h s2 g3
  rw [e4, e1] at a; rw [e2, e3] at b
  exact le_antisymm a b

lemma late_cost_falls {d ex : ℝ} (hd : 0 < d) : Tendsto (fun B => -(B * d) - log (1 - exp (-(B * d))) + ex * log B) atTop atBot := by
  have a := SolvedManyPeaksFar.line_falls ex hd
  have e : Tendsto (fun B : ℝ => 1 - exp (-(B * d))) atTop (𝓝 1) := by
    simpa using (tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const hd)).const_sub 1
  have l := (e.log one_ne_zero).neg
  refine (a.atBot_add l).congr fun B => ?_
  ring

lemma down_cost_nonpos {row : Row} (hno : ¬Row.LateGone row) {B c lam : ℝ} (hB : 0 < B) (hl : 0 < lam) : Row.downCost B c lam row ≤ 0 := by
  classical
  unfold Row.downCost
  rw [ite_eq_right hno]
  split_ifs with c1 c2
  · have z : 0 < lam * exp (-(B * (row.l - c))) := by positivity
    exact log_nonpos (fail_pos z).le (by linarith [exp_pos (-(lam * exp (-(B * (row.l - c)))))])
  · refine neg_nonpos.mpr (mul_nonneg (by positivity) ?_)
    exact (fail_pos (mul_pos hB (sub_pos.mpr c2.1.1))).le
  · exact le_rfl

/-- The conditions of an exact failure hold from some `B` on. -/
lemma exact_in_the_end (h : ∀ row ∈ rows, row.Legal) : ∀ᶠ B in atTop, ∀ row ∈ rows, row.exact = 1 → 1 ≤ B * (row.aliveAt - row.l) := by
  refine rows_eventually (p := fun row B => row.exact = 1 → 1 ≤ B * (row.aliveAt - row.l)) rows fun row hr => ?_
  obtain ⟨-, -, -, -, -, hk⟩ := Row.parts (h row hr)
  rcases hk with ⟨-, -, hd⟩ | ⟨h0, -⟩
  · filter_upwards [(tendsto_id.atTop_mul_const (sub_pos.mpr hd)).eventually_ge_atTop 1] with B hB _ using hB
  · exact Eventually.of_forall fun B h1 => by rw [h0] at h1; exact absurd h1 zero_ne_one

/-- **Lemma 2** of solved_gompertz.rst, the limit, one half: with the page's `c`, `E₂(B)` is in the end at most as little above `R` as one likes, or below any number where `R` is ruled out. -/
theorem down_at_most (h : ∀ row ∈ rows, row.Legal) {c : ℝ} (hL : LastEntry rows c) : ∀ M : ℝ, entryLimit rows ≤ M → ∀ η > 0, ∀ᶠ B in atTop, DownBoundAt rows B c (M + η) := by
  classical
  intro M hM η hη
  by_cases hI : ∃ row ∈ rows, Row.LateGone row
  · -- some unit lived for some time after its entry and failed
    obtain ⟨row, hr, hg⟩ := hI
    have each : ∀ᶠ B in atTop, ∀ row ∈ rows, Row.LateGone row → row.n * (-(B * (row.aliveAt - row.l)) - log (1 - exp (-(B * (row.aliveAt - row.l)))) + row.exact * log B) ≤ min M 0 := by
      refine rows_eventually (p := fun row B => Row.LateGone row → row.n * (-(B * (row.aliveAt - row.l)) - log (1 - exp (-(B * (row.aliveAt - row.l)))) + row.exact * log B) ≤ min M 0) rows fun row hr => ?_
      by_cases hg : Row.LateGone row
      · have := Tendsto.const_mul_atBot (Row.parts (h row hr)).1 (late_cost_falls (ex := row.exact) (sub_pos.mpr hg.1))
        filter_upwards [this.eventually_le_atBot (min M 0)] with B hB _ using hB
      · exact Eventually.of_forall fun B hc => absurd hc hg
    filter_upwards [each, exact_in_the_end h, eventually_gt_atTop 0] with B hB hex hB0
    refine ⟨hB0, hex, fun lam hl => ?_⟩
    have cost : ∀ row ∈ rows, row.n * Row.downCost B c lam row ≤ 0 := fun row hr => by
      by_cases hg : Row.LateGone row
      · have := hB row hr hg
        unfold Row.downCost; rw [ite_eq_left hg]; exact this.trans (min_le_right _ _)
      · exact mul_nonpos_of_nonneg_of_nonpos (Row.parts (h row hr)).1.le (down_cost_nonpos hg hB0 hl)
    refine (SolvedManyPeaksFar.sumRows_le_one cost hr).trans ?_
    have := hB row hr hg
    unfold Row.downCost; rw [ite_eq_left hg]
    linarith [min_le_left M 0]
  · -- no failure is known at an age after the entry, so nothing is asked of `B`
    have none_late : ∀ row ∈ rows, ¬Row.LateGone row := fun row hr hg => hI ⟨row, hr, hg⟩
    have hex : ∀ B : ℝ, ∀ row ∈ rows, row.exact = 1 → 1 ≤ B * (row.aliveAt - row.l) := fun B row hr h1 => by
      obtain ⟨-, -, -, -, -, hk⟩ := Row.parts (h row hr)
      rcases hk with ⟨-, -, hd⟩ | ⟨h0, -⟩
      · exact absurd ⟨hd, Or.inl h1⟩ (none_late row hr)
      · rw [h0] at h1; exact absurd h1 zero_ne_one
    by_cases hF : ∃ row ∈ rows, Row.EntryGone row
    swap
    · -- nobody failed at entry
      have h0 : (0:ℝ) ≤ M := by
        unfold entryLimit at hM
        rw [ite_eq_right (by rintro (hc | ⟨-, -, -, row, hr, hg, -⟩); exacts [hI hc, hF ⟨row, hr, hg⟩]), dite_eq_right (by rintro ⟨c, ⟨row, hr, hg, -⟩, -⟩; exact hF ⟨row, hr, hg⟩)] at hM
        exact_mod_cast hM
      filter_upwards [eventually_gt_atTop 0] with B hB
      refine ⟨hB, hex B, fun lam hl => ?_⟩
      have := SolvedManyPeaksFar.sumRows_nonpos (F := fun row => row.n * Row.downCost B c lam row) fun row hr =>
        mul_nonpos_of_nonneg_of_nonpos (Row.parts (h row hr)).1.le (down_cost_nonpos (none_late row hr) hB hl)
      linarith
    have last := hL.1
    obtain ⟨rc, hrc, hrg, hrl⟩ := hL.2 hF
    set u := goneAt rows c with hu
    have hn : ∀ row ∈ rows, 0 < row.n := fun row hr => (Row.parts (h row hr)).1
    have u0 : 0 < u := sum_pos (fun row hr => by split_ifs; exacts [(hn row hr).le, le_rfl]) ⟨rc, hrc, by rw [ite_eq_left ⟨hrg, hrl⟩]; exact hn rc hrc⟩
    have not_both : ∀ row : Row, Row.StillThere row → ¬Row.EntryGone row := fun row h1 h2 => h2.2.2 h1.2.2
    by_cases hH : ∃ row ∈ rows, Row.StillThere row ∧ row.l < c
    · -- one still running entered before that
      obtain ⟨rh, hrh, hs, hlt⟩ := hH
      let K : ℝ → ℝ := fun B => sumRows rows fun row => if Row.StillThere row ∧ row.l < c then row.n * (exp (B * (c - row.l)) * (1 - exp (-(B * (row.aliveAt - row.l))))) else 0
      have Kterm : ∀ B, 0 < B → ∀ row ∈ rows, 0 ≤ if Row.StillThere row ∧ row.l < c then row.n * (exp (B * (c - row.l)) * (1 - exp (-(B * (row.aliveAt - row.l))))) else 0 := fun B hB row hr => by
        split_ifs with hh
        · exact mul_nonneg (hn row hr).le (mul_nonneg (exp_pos _).le (fail_pos (mul_pos hB (sub_pos.mpr hh.1.1))).le)
        · exact le_rfl
      have Kbig : Tendsto K atTop atTop := by
        have one : Tendsto (fun B => rh.n * (exp (B * (c - rh.l)) * (1 - exp (-(B * (rh.aliveAt - rh.l)))))) atTop atTop := by
          refine Tendsto.const_mul_atTop (hn rh hrh) (Tendsto.atTop_mul_pos one_pos (tendsto_exp_atTop.comp (tendsto_id.atTop_mul_const (sub_pos.mpr hlt))) ?_)
          simpa using (tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (sub_pos.mpr hs.1))).const_sub 1
        refine tendsto_atTop_mono' _ ?_ one
        filter_upwards [eventually_gt_atTop 0] with B hB
        have := SolvedManyPeaksFar.sumRows_le_one (F := fun row => -(if Row.StillThere row ∧ row.l < c then row.n * (exp (B * (c - row.l)) * (1 - exp (-(B * (row.aliveAt - row.l))))) else 0))
          (fun row hr => neg_nonpos.mpr (Kterm B hB row hr)) hrh
        rw [sumRows_neg, ite_eq_left ⟨hs, hlt⟩] at this
        simp only [K]; linarith
      have down : Tendsto (fun B => u * log (u / K B)) atTop atBot := by
        have z : Tendsto (fun B => u / K B) atTop (𝓝[>] 0) := tendsto_nhdsWithin_iff.mpr ⟨tendsto_const_nhds.div_atTop Kbig, (Kbig.eventually_gt_atTop 0).mono fun B hB => div_pos u0 hB⟩
        exact Tendsto.const_mul_atBot u0 (tendsto_log_nhdsGT_zero.comp z)
      filter_upwards [down.eventually_le_atBot (M + η), Kbig.eventually_gt_atTop 0, eventually_gt_atTop 0] with B h₁ h₂ hB
      refine ⟨hB, hex B, fun lam hl => ?_⟩
      have bound : (sumRows rows fun row => row.n * Row.downCost B c lam row) ≤ log (1 - exp (-lam)) * u - lam * K B := by
        rw [hu, goneAt, ← SolvedManyPeaksFar.sumRows_const_mul, ← SolvedManyPeaksFar.sumRows_const_mul, ← sumRows_sub]
        refine sumRows_le fun row hr => ?_
        have np := mul_nonpos_of_nonneg_of_nonpos (hn row hr).le (down_cost_nonpos (c := c) (none_late row hr) hB hl)
        by_cases h1 : Row.StillThere row ∧ row.l < c
        · rw [ite_eq_left h1, ite_eq_right (fun hh => not_both row h1.1 hh.1)]
          unfold Row.downCost
          rw [ite_eq_right (none_late row hr), ite_eq_right (fun hh => not_both row h1.1 hh.1), ite_eq_left ⟨h1.1, h1.2.le⟩]
          exact le_of_eq (by ring)
        · rw [ite_eq_right h1]
          by_cases h2 : Row.EntryGone row ∧ row.l = c
          · rw [ite_eq_left h2]
            unfold Row.downCost
            rw [ite_eq_right (none_late row hr), ite_eq_left ⟨h2.1, h2.2.ge⟩, h2.2]
            exact le_of_eq (by simp; ring)
          · rw [ite_eq_right h2]; simpa using np
      have g₁ : log (1 - exp (-lam)) ≤ log lam := log_le_log (fail_pos hl) (by linarith [add_one_le_exp (-lam)])
      have g₂ := log_le_sub_one_of_pos (show 0 < lam * K B / u by positivity)
      rw [log_div (by positivity) u0.ne', log_mul hl.ne' h₂.ne'] at g₂
      have g₃ : log (u / K B) = log u - log (K B) := log_div u0.ne' h₂.ne'
      have g₄ := mul_le_mul_of_nonneg_right g₁ u0.le
      have g₅ := mul_le_mul_of_nonneg_left g₂ u0.le
      have g₆ : u * (lam * K B / u - 1) = lam * K B - u := by field_simp
      rw [g₆] at g₅
      rw [g₃] at h₁
      nlinarith
    · -- all that are still running entered then or later
      set v := thereAt rows c with hv
      have v0 : 0 ≤ v := List.sum_nonneg fun x hx => by
        obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
        split_ifs; exacts [(hn row hr).le, le_rfl]
      have nr : ¬EntryRuledOut rows := by
        rintro (hc' | ⟨row, hr, hs, row', hr', hg, hlt⟩)
        · exact hI hc'
        · exact hH ⟨row, hr, hs, hlt.trans_le (last row' hr' hg)⟩
      have lim : split u v ≤ M := by
        unfold entryLimit at hM
        rw [ite_eq_right nr] at hM
        by_cases hex' : ∃ c, (∃ row ∈ rows, Row.EntryGone row ∧ row.l = c) ∧ ∃ row ∈ rows, Row.StillThere row ∧ row.l = c
        · rw [dite_eq_left hex'] at hM
          have at_c : hex'.choose = c := by
            obtain ⟨⟨r1, m1, g1, e1⟩, r2, m2, s2, e2⟩ := hex'.choose_spec
            refine le_antisymm (e1 ▸ last r1 m1 g1) ?_
            by_contra hlt
            exact hH ⟨r2, m2, s2, by rw [e2]; exact not_le.mp hlt⟩
          rw [at_c] at hM
          exact EReal.coe_le_coe_iff.mp hM
        · rw [dite_eq_right hex'] at hM
          have : v = 0 := by
            rw [hv, thereAt]
            have e : (sumRows rows fun row => if Row.StillThere row ∧ row.l = c then row.n else 0) = sumRows rows fun _ => 0 := sumRows_congr fun row hr => by
              rw [ite_eq_right fun hh => hex' ⟨c, ⟨rc, hrc, hrg, hrl⟩, row, hr, hh.1, hh.2⟩]
            rw [e]; simp [sumRows]
          rw [this, split_zero]; exact_mod_cast hM
      let W : ℝ → ℝ := fun B => sumRows rows fun row => if Row.StillThere row ∧ row.l = c then row.n * (1 - exp (-(B * (row.aliveAt - row.l)))) else 0
      have Wlim : Tendsto W atTop (𝓝 v) := by
        refine tendsto_sumRows (F := fun row B => if Row.StillThere row ∧ row.l = c then row.n * (1 - exp (-(B * (row.aliveAt - row.l)))) else 0) fun row hr => ?_
        by_cases hh : Row.StillThere row ∧ row.l = c
        · simp only [ite_eq_left hh]
          simpa using ((tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (sub_pos.mpr hh.1.1))).const_sub 1).const_mul row.n
        · simp only [ite_eq_right hh]; exact tendsto_const_nhds
      have W0 : ∀ B, 0 < B → 0 ≤ W B := fun B hB => List.sum_nonneg fun x hx => by
        obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
        split_ifs with hh
        · exact mul_nonneg (hn row hr).le (fail_pos (mul_pos hB (sub_pos.mpr hh.1.1))).le
        · exact le_rfl
      -- the best split does not jump
      have form : ∀ w, 0 ≤ w → split u w = u * log u + w * log w - (u + w) * log (u + w) := fun w hw => by
        unfold split
        rcases hw.eq_or_lt with e | hw
        · subst e; simp [u0.ne']
        · rw [log_div u0.ne' (by positivity), log_div hw.ne' (by positivity)]; ring
      have slim : Tendsto (fun B => split u (W B)) atTop (𝓝 (split u v)) := by
        rw [form v v0]
        have c1 : Continuous fun w : ℝ => u * log u + w * log w - (u + w) * log (u + w) :=
          (continuous_const.add Real.continuous_mul_log).sub (Real.continuous_mul_log.comp (continuous_const.add continuous_id))
        refine ((c1.tendsto v).comp Wlim).congr' ?_
        filter_upwards [eventually_gt_atTop 0] with B hB
        simp only [Function.comp]; rw [form _ (W0 B hB)]
      filter_upwards [slim.eventually (gt_mem_nhds (show split u v < M + η by linarith)), eventually_gt_atTop 0] with B h₁ hB
      refine ⟨hB, hex B, fun lam hl => ?_⟩
      have bound : (sumRows rows fun row => row.n * Row.downCost B c lam row) ≤ log (1 - exp (-lam)) * u - lam * W B := by
        rw [hu, goneAt, ← SolvedManyPeaksFar.sumRows_const_mul, ← SolvedManyPeaksFar.sumRows_const_mul, ← sumRows_sub]
        refine sumRows_le fun row hr => ?_
        have np := mul_nonpos_of_nonneg_of_nonpos (hn row hr).le (down_cost_nonpos (c := c) (none_late row hr) hB hl)
        by_cases h1 : Row.StillThere row ∧ row.l = c
        · rw [ite_eq_left h1, ite_eq_right (fun hh => not_both row h1.1 hh.1)]
          unfold Row.downCost
          rw [ite_eq_right (none_late row hr), ite_eq_right (fun hh => not_both row h1.1 hh.1), ite_eq_left ⟨h1.1, h1.2.le⟩, h1.2]
          exact le_of_eq (by simp; ring)
        · rw [ite_eq_right h1]
          by_cases h2 : Row.EntryGone row ∧ row.l = c
          · rw [ite_eq_left h2]
            unfold Row.downCost
            rw [ite_eq_right (none_late row hr), ite_eq_left ⟨h2.1, h2.2.ge⟩, h2.2]
            exact le_of_eq (by simp; ring)
          · rw [ite_eq_right h2]; simpa using np
      have best := split_best_zero u0.le (W0 B hB) (fail_pos hl) (show 1 - exp (-lam) < 1 by linarith [exp_pos (-lam)])
      rw [show 1 - (1 - exp (-lam)) = exp (-lam) by ring, log_exp] at best
      linarith

/-- The other half: `E₂(B)` with the page's `c` is never below `R`. -/
theorem down_at_least (h : ∀ row ∈ rows, row.Legal) {c : ℝ} (hL : LastEntry rows c) {B : ℝ} (hB : 0 < B) : entryLimit rows ≤ downAt rows c B := by
  classical
  by_cases nr : EntryRuledOut rows
  · unfold entryLimit; rw [ite_eq_left nr]; exact bot_le
  have hn : ∀ row ∈ rows, 0 < row.n := fun row hr => (Row.parts (h row hr)).1
  have none_late : ∀ row ∈ rows, ¬Row.LateGone row := fun row hr hg => nr (Or.inl ⟨row, hr, hg⟩)
  have not_both : ∀ row : Row, Row.StillThere row → ¬Row.EntryGone row := fun row h1 h2 => h2.2.2 h1.2.2
  have sum_nn : ∀ (P : Row → Prop) [DecidablePred P], 0 ≤ sumRows rows fun row => if P row then row.n else 0 := fun P _ => List.sum_nonneg fun x hx => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
    split_ifs; exacts [(hn row hr).le, le_rfl]
  have le_at : ∀ {x : ℝ}, (∀ e > 0, ∃ lam, 0 < lam ∧ x - e ≤ sumRows rows fun row => row.n * Row.downCost B c lam row) → (x : EReal) ≤ downAt rows c B := fun {x} H => by
    by_contra hc
    obtain ⟨r, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (not_le.mp hc)
    have h2 := EReal.coe_lt_coe_iff.mp h2
    obtain ⟨lam, hl, hle⟩ := H (x - r) (by linarith)
    exact absurd ((EReal.coe_le_coe_iff.mpr (by linarith)).trans (le_iSup (fun lam : Ioi (0:ℝ) => ((sumRows rows fun row => row.n * Row.downCost B c lam row : ℝ) : EReal)) ⟨lam, hl⟩)) (not_le.mpr h1)
  by_cases hF : ∃ row ∈ rows, Row.EntryGone row
  swap
  · -- nobody failed at entry: `lam` small
    unfold entryLimit
    rw [ite_eq_right nr, dite_eq_right (by rintro ⟨c, ⟨row, hr, hg, -⟩, -⟩; exact hF ⟨row, hr, hg⟩)]
    refine le_at (x := 0) fun e he => ?_
    set K := sumRows rows fun row => if Row.StillThere row ∧ row.l ≤ c then row.n * (exp (B * (c - row.l)) * (1 - exp (-(B * (row.aliveAt - row.l))))) else 0
    have K0 : 0 ≤ K := List.sum_nonneg fun x hx => by
      obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
      split_ifs with hh
      · exact mul_nonneg (hn row hr).le (mul_nonneg (exp_pos _).le (fail_pos (mul_pos hB (sub_pos.mpr hh.1.1))).le)
      · exact le_rfl
    refine ⟨e / (K + 1), by positivity, ?_⟩
    have eq : (sumRows rows fun row => row.n * Row.downCost B c (e / (K + 1)) row) = -(e / (K + 1)) * K := by
      rw [← SolvedManyPeaksFar.sumRows_const_mul]
      refine sumRows_congr fun row hr => ?_
      unfold Row.downCost
      rw [ite_eq_right (none_late row hr), ite_eq_right (fun hh => hF ⟨row, hr, hh.1⟩)]
      split_ifs <;> ring
    rw [eq]
    have : e / (K + 1) * K ≤ e := by rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]; nlinarith
    linarith
  · obtain ⟨rc, hrc, hrg, hrl⟩ := hL.2 hF
    set u := goneAt rows c with hu
    set v := thereAt rows c with hv
    have u0 : 0 < u := sum_pos (fun row hr => by split_ifs; exacts [(hn row hr).le, le_rfl]) ⟨rc, hrc, by rw [ite_eq_left ⟨hrg, hrl⟩]; exact hn rc hrc⟩
    have v0 : 0 ≤ v := sum_nn _
    have later : ∀ row ∈ rows, Row.StillThere row → c ≤ row.l := fun row hr hs => by
      by_contra hc
      exact nr (Or.inr ⟨row, hr, hs, rc, hrc, hrg, by rw [hrl]; exact not_le.mp hc⟩)
    have lim : entryLimit rows = ((split u v : ℝ) : EReal) := by
      unfold entryLimit
      rw [ite_eq_right nr]
      by_cases hex' : ∃ c, (∃ row ∈ rows, Row.EntryGone row ∧ row.l = c) ∧ ∃ row ∈ rows, Row.StillThere row ∧ row.l = c
      · rw [dite_eq_left hex']
        have at_c : hex'.choose = c := by
          obtain ⟨⟨r1, m1, g1, e1⟩, r2, m2, s2, e2⟩ := hex'.choose_spec
          exact le_antisymm (e1 ▸ hL.1 r1 m1 g1) (e2 ▸ later r2 m2 s2)
        rw [at_c]
      · rw [dite_eq_right hex']
        have : v = 0 := by
          rw [hv, thereAt]
          have e : (sumRows rows fun row => if Row.StillThere row ∧ row.l = c then row.n else 0) = sumRows rows fun _ => 0 := sumRows_congr fun row hr => by
            rw [ite_eq_right fun hh => hex' ⟨c, ⟨rc, hrc, hrg, hrl⟩, row, hr, hh.1, hh.2⟩]
          rw [e]; simp [sumRows]
        rw [this, split_zero]; rfl
    have bound : ∀ lam, 0 < lam → u * log (1 - exp (-lam)) - lam * v ≤ sumRows rows fun row => row.n * Row.downCost B c lam row := fun lam hl => by
      rw [hu, hv, goneAt, thereAt, mul_comm _ (log _), ← SolvedManyPeaksFar.sumRows_const_mul, ← SolvedManyPeaksFar.sumRows_const_mul, ← sumRows_sub]
      refine sumRows_le fun row hr => ?_
      unfold Row.downCost
      rw [ite_eq_right (none_late row hr)]
      by_cases h2 : Row.EntryGone row
      · have ns : ¬(Row.StillThere row ∧ row.l = c) := fun hh => not_both row hh.1 h2
        have ns' : ¬(Row.StillThere row ∧ row.l ≤ c) := fun hh => not_both row hh.1 h2
        by_cases e : row.l = c
        · rw [ite_eq_left ⟨h2, e⟩, ite_eq_right ns, ite_eq_left ⟨h2, e.ge⟩, e]; exact le_of_eq (by simp; ring)
        · rw [ite_eq_right (fun hh => e hh.2), ite_eq_right ns, ite_eq_right (fun hh => e (le_antisymm (hL.1 row hr h2) hh.2)), ite_eq_right ns']; simp
      · have nf : ¬(Row.EntryGone row ∧ row.l = c) := fun hh => h2 hh.1
        have nf' : ¬(Row.EntryGone row ∧ c ≤ row.l) := fun hh => h2 hh.1
        rw [ite_eq_right nf, ite_eq_right nf']
        by_cases h1 : Row.StillThere row ∧ row.l = c
        · rw [ite_eq_left h1, ite_eq_left ⟨h1.1, h1.2.le⟩, h1.2]
          have q0 : 0 ≤ lam * row.n * exp (-(B * (row.aliveAt - c))) := by have := hn row hr; positivity
          simp only [sub_self, mul_zero, exp_zero, mul_one, zero_sub]
          linarith
        · rw [ite_eq_right h1, ite_eq_right (fun hh => h1 ⟨hh.1, le_antisymm hh.2 (later row hr hh.1)⟩)]; simp
    rw [lim]
    refine le_at fun e he => ?_
    rcases v0.eq_or_lt with hv0 | hv0
    · -- none to run on: `lam` large
      have t : Tendsto (fun lam : ℝ => u * log (1 - exp (-lam))) atTop (𝓝 (u * log (1 - 0))) :=
        (((tendsto_exp_neg_atTop_nhds_zero.const_sub 1).log (by norm_num))).const_mul u
      rw [sub_zero, log_one, mul_zero] at t
      obtain ⟨lam, h1, h2⟩ := ((t.eventually (lt_mem_nhds (show -e < 0 by linarith))).and (eventually_gt_atTop 0)).exists
      refine ⟨lam, h2, ?_⟩
      have := bound lam h2
      rw [← hv0, split_zero]; rw [← hv0, mul_zero] at this; linarith
    · -- the best split
      have uv : 0 < u + v := by positivity
      refine ⟨-log (v / (u + v)), neg_pos.mpr (log_neg (by positivity) ((div_lt_one uv).mpr (by linarith))), ?_⟩
      have := bound (-log (v / (u + v))) (neg_pos.mpr (log_neg (by positivity) ((div_lt_one uv).mpr (by linarith))))
      rw [neg_neg, exp_log (by positivity), show 1 - v / (u + v) = u / (u + v) by field_simp; ring] at this
      refine le_trans ?_ this
      unfold split; linarith

/-- **Lemma 2** of solved_gompertz.rst, the limit: if `c` is the last start of the rows found failed, with `p = l` and `q < r = ∞` (any age if there are none), then `E₂(B)` tends to `R` as `B` grows, or to minus infinity where `R` is ruled out
(`entryLimit`). -/
theorem down_tends (h : ∀ row ∈ rows, row.Legal) {c : ℝ} (hL : LastEntry rows c) : Tendsto (downAt rows c) atTop (𝓝 (entryLimit rows)) := by
  refine tendsto_order.mpr ⟨fun a ha => ?_, fun a ha => ?_⟩
  · filter_upwards [eventually_gt_atTop 0] with B hB using ha.trans_le (down_at_least h hL hB)
  · obtain ⟨M, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp ha
    obtain ⟨M', h3, h4⟩ := EReal.lt_iff_exists_real_btwn.mp h2
    have h3 := EReal.coe_lt_coe_iff.mp h3
    filter_upwards [down_at_most h hL M h1.le (M' - M) (by linarith)] with B hB
    refine lt_of_le_of_lt (iSup_le fun lam => ?_) h4
    exact EReal.coe_le_coe_iff.mpr (by have := hB.2.2 lam lam.2; linarith)

/-! ## The ceilings that serve -/

/-- From some `B` on Lemma 2 shows `E₂(B)` itself. -/
lemma down_shown (h : ∀ row ∈ rows, row.Legal) {c : ℝ} (hL : LastEntry rows c) : ∀ᶠ B in atTop, 0 < B ∧ (∀ row ∈ rows, row.exact = 1 → 1 ≤ B * (row.aliveAt - row.l)) ∧ downAt rows c B ≠ ⊤ := by
  obtain ⟨M, hM⟩ : ∃ M : ℝ, entryLimit rows ≤ M := by
    classical
    by_cases ht : entryLimit rows = ⊤
    · unfold entryLimit at ht
      split_ifs at ht
      · exact absurd ht bot_ne_top
      · exact absurd ht (EReal.coe_ne_top _)
      · exact absurd ht EReal.zero_ne_top
    · exact ⟨(entryLimit rows).toReal, EReal.le_coe_toReal ht⟩
  filter_upwards [down_at_most h hL M hM 1 one_pos] with B hB
  exact ⟨hB.1, hB.2.1, ne_top_of_le_ne_top (EReal.coe_ne_top (M + 1)) (iSup_le fun lam => EReal.coe_le_coe_iff.mpr (hB.2.2 lam lam.2))⟩

/-- A ceiling with one age: `E₂(B)`, or infinite as long as `B d < 1` for some exact failure. -/
noncomputable def shownAt (rows : List Row) (c B : ℝ) : EReal := by
  classical exact if 0 < B ∧ ∀ row ∈ rows, row.exact = 1 → 1 ≤ B * (row.aliveAt - row.l) then downAt rows c B else ⊤

lemma shown_above (h : ∀ row ∈ rows, row.Legal) (c : ℝ) {B b : ℝ} (hb : b ≤ -B) : (gHighest rows b : EReal) ≤ shownAt rows c B := by
  classical
  unfold shownAt
  split_ifs with hB
  · by_contra hc
    obtain ⟨V, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (not_le.mp hc)
    have := (down_above h hb).trans (sInf_le (show (V : EReal) ∈ {V : EReal | ∃ V' : ℝ, DownBound rows B V' ∧ V = V'} from
      ⟨V, ⟨c, hB.1, hB.2, fun lam hl => EReal.coe_le_coe_iff.mp ((le_iSup (fun lam : Ioi (0:ℝ) => ((sumRows rows fun row => row.n * Row.downCost B c lam row : ℝ) : EReal)) ⟨lam, hl⟩).trans h1.le)⟩, rfl⟩))
    exact absurd this (not_le.mpr h2)
  · exact le_top

/-- **What the package takes**: the least over a few ages `c`, if the page's is one of them. -/
theorem few_serve (h : ∀ row ∈ rows, row.Legal) (S : Finset ℝ) (hS : ∃ c ∈ S, LastEntry rows c) : EndCeiling rows fun B => ⨅ c ∈ S, shownAt rows c B where
  above B b _ hb := le_iInf₂ fun c _ => shown_above h c hb
  near := by
    obtain ⟨c, hc, hL⟩ := hS
    refine ⟨c, hL, ?_⟩
    filter_upwards [down_shown h hL] with B hB
    refine (iInf₂_le c hc).trans (le_of_eq ?_)
    classical
    unfold shownAt; rw [ite_eq_left ⟨hB.1, hB.2.1⟩]

/-- So does the least over all ages. -/
theorem least_serves (h : ∀ row ∈ rows, row.Legal) : EndCeiling rows (downCeiling rows) where
  above _ _ _ hb := down_above h hb
  near := by
    obtain ⟨c, hL⟩ := last_entry_there rows
    refine ⟨c, hL, ?_⟩
    filter_upwards [down_shown h hL] with B hB
    refine EReal.le_of_forall_lt_iff_le.mp fun V hV => ?_
    exact sInf_le ⟨V, ⟨c, hB.1, hB.2.1, fun lam hl => EReal.coe_le_coe_iff.mp ((le_iSup (fun lam : Ioi (0:ℝ) => ((sumRows rows fun row => row.n * Row.downCost B c lam row : ℝ) : EReal)) ⟨lam, hl⟩).trans hV.le)⟩, rfl⟩

end Surpyval.SolvedGompertzDown

#print axioms Surpyval.SolvedGompertzDown.down_above
#print axioms Surpyval.SolvedGompertzDown.down_tends
#print axioms Surpyval.SolvedGompertzDown.few_serve
