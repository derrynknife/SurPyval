import SurpyvalProofs.SolvedManyPeaksStart
import SurpyvalProofs.LargeShapes

/-!
# The ceiling beyond the upper end

The large shapes of Lemma 5 of `docs/proofs/solved_many_peaks.rst`, for the rows of a Weibull with (D). `upperCeiling rows B` is the least that
Theorem 11 (b) and (c) of the counting page show for the shapes from `B` on (`UpperBound`), and infinite where they show nothing.

* `upper_above`: no value from `B` on is above it.
* `upper_tends`: as `B` grows its upper limit is not above that of `ℓ*`.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksFar

open SolvedManyPeaksBest SolvedManyPeaksCeiling SolvedManyPeaksRate SolvedManyPeaksStart

variable {rows : List Row} {row : Row}

/-- The two closed bounds of Theorem 11 (c), with their conditions at `B`: `E` are rows that end at `q` before their windows do, and `F` rows that start at
`p > q` and later than theirs. -/
def ClosedBound (rows : List Row) (B V : ℝ) : Prop :=
  ∃ (E F : Row → Prop) (_ : DecidablePred E) (_ : DecidablePred F) (q p G g κ : ℝ), 0 < q ∧ q < p ∧ G = (log p - log q) / 2 ∧
    (∀ row ∈ rows, E row → row.stop = q ∧ (q : WithTop ℝ) < row.r) ∧ (∀ row ∈ rows, F row → row.start = p ∧ row.l < p) ∧
    g ≤ G / 2 ∧ (∀ row ∈ rows, E row → ∀ r : ℝ, row.r = r → g ≤ log r - log q) ∧ (∀ row ∈ rows, F row → κ ≤ shareAfter row.l B p) ∧
    (sumRows rows fun row => row.n * row.exact) < B * g * (sumRows rows fun row => if E row then row.n else 0) ∧
    2 ≤ κ * exp (3 / 2 * B * G) ∧
    (sumRows rows fun row => row.n * row.exact) < 3 / 2 * B * G * (κ * exp (3 / 2 * B * G) - 1) * (sumRows rows fun row => if F row then row.n else 0) ∧
    V = max
      ((sumRows rows fun row => row.n * row.exact) * log B - (sumRows rows fun row => row.n * row.exact * (log (shareAfter row.l B row.aliveAt) + log row.aliveAt)) +
        sumRows rows fun row => if E row then row.n * (log (8 / 5) - B * g - log (shareAfter row.l B row.r)) else 0)
      ((sumRows rows fun row => row.n * row.exact) * log B - (sumRows rows fun row => row.n * row.exact * (log (shareAfter row.l B row.aliveAt) + log row.aliveAt)) -
        (sumRows rows fun row => if F row then row.n else 0) * (κ * exp (3 / 2 * B * G) - log (κ * exp (3 / 2 * B * G)) - 46 / 100))

/-- What Theorem 11 (b) or (c) of the counting page shows for the shapes from `B` on, a number `V`: without a failure at a known age a bound at `B` of the
rows that are at least as likely there (`Row.worse`), or the two closed bounds. -/
def UpperBound (rows : List Row) (B V : ℝ) : Prop :=
  (∃ tau, 0 < tau ∧ (∀ row ∈ rows, row.exact = 0) ∧ ∀ alpha, 0 < alpha → logLik (rows.filterMap (Row.worse tau)) alpha B ≤ V) ∨ ClosedBound rows B V

/-- The ceiling beyond the upper end: the least of these numbers, and none (infinite) where there is none. -/
noncomputable def upperCeiling (rows : List Row) (B : ℝ) : EReal := sInf {V | ∃ V' : ℝ, UpperBound rows B V' ∧ V = V'}

lemma highest_le' {b V : ℝ} (hV : ∀ alpha, 0 < alpha → logLik rows alpha b ≤ V) : highest rows b ≤ V := by
  refine csSup_le ⟨_, 1, mem_Ioi.mpr one_pos, rfl⟩ ?_
  rintro _ ⟨alpha, ha, rfl⟩
  exact hV alpha ha

/-- **Lemma 5** of solved_many_peaks.rst, the upper end: `E₁(B)` is not below `ℓ*` from `B` on. -/
theorem upper_above (h : ∀ row ∈ rows, row.Legal) {B b : ℝ} (hB : 0 < B) (hBb : B ≤ b) : (highest rows b : EReal) ≤ upperCeiling rows B := by
  refine le_sInf ?_
  rintro _ ⟨V, hV, rfl⟩
  refine EReal.coe_le_coe_iff.mpr (highest_le' fun alpha ha => ?_)
  rcases hV with ⟨tau, ht, h0, hV⟩ | ⟨E, F, dE, dF, q, p, G, g, κ, hq, hqp, hG, hE, hF, hg, hgE, hκ, c1, c2, c3, rfl⟩
  · exact ceiling_from_worse_rows h h0 ht hB hV b hBb alpha ha
  · obtain rfl : dE = fun r => Classical.propDecidable (E r) := Subsingleton.elim _ _
    obtain rfl : dF = fun r => Classical.propDecidable (F r) := Subsingleton.elim _ _
    have := ceiling_large_shapes h hB hq hqp hG hE hF hg hgE hκ rfl rfl rfl rfl rfl c1 c2 c3 b hBb alpha ha
    convert this

/-! ## Some row ends before another starts -/

lemma line_falls (N : ℝ) {a : ℝ} (ha : 0 < a) : Tendsto (fun B => N * log B - a * B) atTop atBot := by
  have h₁ : Tendsto (fun B : ℝ => N * (log B / B) - a) atTop (𝓝 (N * 0 - a)) :=
    ((by simpa using Real.isLittleO_log_id_atTop.tendsto_div_nhds_zero : Tendsto (fun B : ℝ => log B / B) atTop (𝓝 0)).const_mul N).sub_const a
  have h₂ := tendsto_id.atTop_mul_neg (by linarith : N * 0 - a < 0) h₁
  refine h₂.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with B hB
  simp only [id]; field_simp

lemma share_lim {l : ℝ} {x : WithTop ℝ} (hl : 0 ≤ l) (h : (l : WithTop ℝ) < x) : Tendsto (fun B => shareAfter l B x) atTop (𝓝 1) := by
  induction x with
  | top => exact tendsto_const_nhds
  | coe x => exact share_one tendsto_id hl (WithTop.coe_lt_coe.mp h)

lemma least_gap (rows : List Row) {q G : ℝ} (hq : 0 < q) (hG : 0 < G) :
    ∃ g, 0 < g ∧ g ≤ G ∧ ∀ row ∈ rows, (row.stop = q ∧ (q : WithTop ℝ) < row.r) → ∀ r : ℝ, row.r = r → g ≤ log r - log q := by
  induction rows with
  | nil => exact ⟨G, hG, le_rfl, by simp⟩
  | cons row rows ih =>
    obtain ⟨g, hg, hgG, hall⟩ := ih
    by_cases hr : ∃ r : ℝ, row.r = r ∧ q < r
    · obtain ⟨r, hr, hqr⟩ := hr
      refine ⟨min g (log r - log q), lt_min hg (sub_pos.mpr (log_lt_log hq hqr)), (min_le_left _ _).trans hgG, fun row' hr' hE r' e => ?_⟩
      rcases List.mem_cons.mp hr' with rfl | hr'
      · rw [hr, WithTop.coe_inj] at e; subst e; exact min_le_right _ _
      · exact (min_le_left _ _).trans (hall row' hr' hE r' e)
    · refine ⟨g, hg, hgG, fun row' hr' hE r' e => ?_⟩
      rcases List.mem_cons.mp hr' with rfl | hr'
      · exact absurd ⟨r', e, WithTop.coe_lt_coe.mp (e ▸ hE.2)⟩ hr
      · exact hall row' hr' hE r' e

lemma sumRows_const_mul (rows : List Row) (F : Row → ℝ) (c : ℝ) : (sumRows rows fun row => c * F row) = c * sumRows rows F := by
  induction rows with
  | nil => simp [sumRows]
  | cons r rows ih => simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢; rw [ih]; ring

/-- If some range ends before its window at an age before that at which another starts after its window, there is a closed bound from some shape on, and it goes
to minus infinity. -/
lemma closed_falls (h : ∀ row ∈ rows, row.Legal) {s e : ℝ} (hs : ∃ row ∈ rows, Row.LateAt s row) (he : ∃ row ∈ rows, Row.EarlyAt e row) (hes : e < s) (M : ℝ) :
    ∀ᶠ B in atTop, ∃ V, UpperBound rows B V ∧ V ≤ M := by
  classical
  obtain ⟨rs, hrs, hs⟩ := hs
  obtain ⟨re, hre, he⟩ := he
  have he0 : 0 < e := by
    obtain ⟨hn, hl, hla, hag, hlr, hk⟩ := re.parts (h re hre)
    have : (re.aliveAt : WithTop ℝ) ≤ e ∧ (0 < re.aliveAt ∨ (re.aliveAt : WithTop ℝ) < e) := by
      rw [← he.1]
      rcases hk with ⟨h₁, h₂, h₃⟩ | ⟨h₁, h₂⟩
      · have : re.stop = re.aliveAt := by
          obtain ⟨seen, l, r, n⟩ := re
          cases seen <;> simp [Row.exact] at h₁ <;> rfl
        rw [this]; exact ⟨le_rfl, Or.inl (hl.trans_lt h₃)⟩
      · rw [stop_of h₁]; exact ⟨hag.le, Or.inr hag⟩
    rcases this.2 with h₁ | h₁
    · exact h₁.trans_le (WithTop.coe_le_coe.mp this.1)
    · exact (hl.trans hla).trans_lt (WithTop.coe_lt_coe.mp h₁)
  set G := (log s - log e) / 2 with hG
  have hG0 : 0 < G := by have := log_lt_log he0 hes; rw [hG]; linarith
  obtain ⟨g, hg, hgG, hgap⟩ := least_gap rows he0 (half_pos hG0)
  let E : Row → Prop := fun row => row.stop = e ∧ (e : WithTop ℝ) < row.r
  let F : Row → Prop := fun row => row.start = s ∧ row.l < s
  set N := sumRows rows fun row => row.n * row.exact
  set nE := sumRows rows fun row => if E row then row.n else 0
  set nF := sumRows rows fun row => if F row then row.n else 0
  have hN : 0 ≤ N := List.sum_nonneg fun x hx => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
    refine mul_nonneg (row.parts (h row hr)).1.le ?_
    unfold Row.exact; split <;> norm_num
  have hnE : 0 < nE := sum_pos (fun row hr => by split_ifs; exacts [(row.parts (h row hr)).1.le, le_rfl])
    ⟨re, hre, by rw [ite_eq_left (show E re from he)]; exact (re.parts (h re hre)).1⟩
  have hnF : 0 < nF := sum_pos (fun row hr => by split_ifs; exacts [(row.parts (h row hr)).1.le, le_rfl])
    ⟨rs, hrs, by rw [ite_eq_left (show F rs from hs)]; exact (rs.parts (h rs hrs)).1⟩
  let T : ℝ → ℝ := fun B => sumRows rows fun row => row.n * row.exact * (log (shareAfter row.l B row.aliveAt) + log row.aliveAt)
  have hT : ∃ L, Tendsto T atTop (𝓝 L) := by
    refine ⟨sumRows rows fun row => row.n * row.exact * (log 1 + log row.aliveAt),
      tendsto_sumRows (F := fun row B => row.n * row.exact * (log (shareAfter row.l B row.aliveAt) + log row.aliveAt)) fun row hr => ?_⟩
    obtain ⟨hn, hl, hla, hag, hlr, hk⟩ := row.parts (h row hr)
    rcases hk with ⟨h₁, h₂, h₃⟩ | ⟨h₁, -⟩
    · refine Tendsto.const_mul _ (Tendsto.add_const _ ?_)
      exact ((continuousAt_log one_ne_zero).tendsto).comp (share_lim hl (WithTop.coe_lt_coe.mpr h₃))
    · simp only [h₁, mul_zero, zero_mul]; exact tendsto_const_nhds
  let K : ℝ → ℝ := fun B => sumRows rows fun row => if E row then row.n * (log (8 / 5) - log (shareAfter row.l B row.r)) else 0
  have hK : ∃ L, Tendsto K atTop (𝓝 L) := by
    refine ⟨sumRows rows fun row => if E row then row.n * (log (8 / 5) - log 1) else 0,
      tendsto_sumRows (F := fun row B => if E row then row.n * (log (8 / 5) - log (shareAfter row.l B row.r)) else 0) fun row hr => ?_⟩
    obtain ⟨hn, hl, hla, hag, hlr, hk⟩ := row.parts (h row hr)
    split_ifs
    · refine Tendsto.const_mul _ (Tendsto.const_sub _ ?_)
      exact ((continuousAt_log one_ne_zero).tendsto).comp (share_lim hl hlr)
    · exact tendsto_const_nhds
  obtain ⟨LT, hT⟩ := hT
  obtain ⟨LK, hK⟩ := hK
  -- the two bounds
  have b₁ : Tendsto (fun B => N * log B - T B + (sumRows rows fun row => if E row then row.n * (log (8 / 5) - B * g - log (shareAfter row.l B row.r)) else 0)) atTop atBot := by
    have := (line_falls N (mul_pos hg hnE)).atBot_add (hK.sub hT)
    refine this.congr fun B => ?_
    have e₁ : (sumRows rows fun row => if E row then row.n * (log (8 / 5) - B * g - log (shareAfter row.l B row.r)) else 0) = K B - B * g * nE := by
      rw [← sumRows_sub_mul]
      refine sumRows_congr fun row _ => ?_
      split_ifs <;> ring
    rw [e₁]; ring
  have grow : ∀ B, 0 ≤ B → B * G / 2 ≤ 1 / 2 * exp (3 / 2 * B * G) := fun B hB => by
    have := add_one_le_exp (3 / 2 * B * G)
    have : 0 ≤ B * G := by positivity
    linarith
  have b₂ : Tendsto (fun B => N * log B - T B - nF * (1 / 2 * exp (3 / 2 * B * G) - log (1 / 2 * exp (3 / 2 * B * G)) - 46 / 100)) atTop atBot := by
    have := (line_falls N (show 0 < nF * G / 4 by positivity)).atBot_add ((tendsto_const_nhds (x := nF * (46 / 100))).sub hT)
    refine tendsto_atBot_mono' _ ?_ this
    filter_upwards [eventually_ge_atTop 0] with B hB
    have hz : 0 < 1 / 2 * exp (3 / 2 * B * G) := by positivity
    have h₁ : log (1 / 2 * exp (3 / 2 * B * G)) ≤ 1 / 2 * exp (3 / 2 * B * G) / 2 := by
      have := log_le_sub_one_of_pos (half_pos hz)
      rw [log_div hz.ne' two_ne_zero] at this
      have h2 : log 2 ≤ 1 := by have := log_le_sub_one_of_pos (two_pos (α := ℝ)); linarith
      linarith
    have h₂ : nF * (B * G / 4) ≤ nF * (1 / 2 * exp (3 / 2 * B * G) - log (1 / 2 * exp (3 / 2 * B * G))) :=
      mul_le_mul_of_nonneg_left (by linarith [grow B hB]) hnF.le
    linarith
  -- the conditions hold from some shape on
  have large : ∀ c : ℝ, ∀ {a : ℝ}, 0 < a → ∀ᶠ B in atTop, c < a * B := fun c {a} ha =>
    (tendsto_id.const_mul_atTop ha).eventually_gt_atTop c
  have hκ : ∀ᶠ B in atTop, ∀ row ∈ rows, F row → 1 / 2 ≤ shareAfter row.l B s := by
    refine rows_eventually (p := fun row B => F row → 1 / 2 ≤ shareAfter row.l B s) rows fun row hr => ?_
    by_cases hF : F row
    · have := share_lim (row.parts (h row hr)).2.1 (WithTop.coe_lt_coe.mpr hF.2)
      filter_upwards [this.eventually (lt_mem_nhds (by norm_num : (1:ℝ) / 2 < 1))] with B hB _ using hB.le
    · exact Eventually.of_forall fun B hF' => absurd hF' hF
  filter_upwards [hκ, large N (mul_pos hg hnE), large 4 hG0, large N (show 0 < 3 / 2 * G * nF by positivity), eventually_ge_atTop 0,
    b₁.eventually_le_atBot M, b₂.eventually_le_atBot M] with B k₁ k₂ k₃ k₄ k₅ k₆ k₇
  have hz : 2 ≤ 1 / 2 * exp (3 / 2 * B * G) := by linarith [grow B k₅]
  refine ⟨_, Or.inr ⟨E, F, inferInstance, inferInstance, e, s, G, g, 1 / 2, he0, hes, hG, fun _ _ h => h, fun _ _ h => h, hgG, hgap, k₁, by linarith, hz, ?_, rfl⟩, max_le k₆ k₇⟩
  have h₁ : 3 / 2 * B * G * 1 * nF ≤ 3 / 2 * B * G * (1 / 2 * exp (3 / 2 * B * G) - 1) * nF := by
    have : (1:ℝ) ≤ 1 / 2 * exp (3 / 2 * B * G) - 1 := by linarith
    gcongr
  linarith

/-! ## All that ends before its window ends at one age, and all that starts after it starts there -/

/-- What the row left of Theorem 11 (b) adds in the limit of large shapes, where the hazard up to the age `tau` is held at `e^a`. -/
noncomputable def Row.inTheEnd (a : ℝ) (w : Row) : ℝ :=
  match w.seen with
  | .running _ => -(w.n * exp a)
  | _ => w.n * log (1 - exp (-exp a))

lemma worse_is {row : Row} {c : ℝ} (hc : ∀ q : ℝ, row.goneBy = q → (q : WithTop ℝ) < row.r → c ≤ q) (hp : row.l < row.aliveAt → row.aliveAt ≤ c) {w : Row}
    (h : row.worse c = some w) :
    (w = ⟨.running c, row.l, ⊤, row.n⟩ ∧ row.l < c ∧ row.aliveAt = c ∧ ¬(row.goneBy = c ∧ (c : WithTop ℝ) < row.r)) ∨
      (w = ⟨.failedBy c, 0, row.r, row.n⟩ ∧ row.goneBy = c ∧ (c : WithTop ℝ) < row.r) := by
  have late : row.lateFrom c = some w → w = ⟨.running c, row.l, ⊤, row.n⟩ ∧ row.l < c ∧ row.aliveAt = c := by
    intro h
    unfold Row.lateFrom at h
    split_ifs at h with hh
    have e : row.aliveAt = c := le_antisymm (hp hh.1) hh.2
    rw [e] at h
    exact ⟨(Option.some_injective _ h).symm, e ▸ hh.1, e⟩
  unfold Row.worse at h
  split at h
  · next hg => exact Or.inl ⟨(late h).1, (late h).2.1, (late h).2.2, fun hh => WithTop.top_ne_coe (hg.symm.trans hh.1)⟩
  · next q hg =>
    split_ifs at h with hh
    · have e : q = c := le_antisymm hh.2 (hc q hg hh.1)
      subst e
      exact Or.inr ⟨(Option.some_injective _ h).symm, hg, hh.1⟩
    · refine Or.inl ⟨(late h).1, (late h).2.1, (late h).2.2, fun hhh => ?_⟩
      have e : q = c := WithTop.coe_injective (hg.symm.trans hhh.1)
      exact hh ⟨e ▸ hhh.2, e.le⟩

lemma worse_none {row : Row} {c : ℝ} (h : row.worse c = none) :
    ¬(row.l < row.aliveAt ∧ row.aliveAt = c) ∧ ¬(row.goneBy = c ∧ (c : WithTop ℝ) < row.r) := by
  have late : row.lateFrom c = none → ¬(row.l < row.aliveAt ∧ row.aliveAt = c) := by
    intro h hh
    unfold Row.lateFrom at h
    rw [ite_eq_left ⟨hh.1, hh.2.ge⟩] at h
    exact absurd h (by simp)
  unfold Row.worse at h
  split at h
  · next hg => exact ⟨late h, fun hh => WithTop.top_ne_coe (hg.symm.trans hh.1)⟩
  · next q hg =>
    split_ifs at h with hh
    refine ⟨late h, fun hhh => ?_⟩
    have e : q = c := WithTop.coe_injective (hg.symm.trans hhh.1)
    exact hh ⟨e ▸ hhh.2, e.le⟩

lemma sum_filterMap (g : Row → Option Row) (F : Row → ℝ) : sumRows (rows.filterMap g) F = sumRows rows fun row => ((g row).map F).getD 0 := by
  induction rows with
  | nil => simp [sumRows]
  | cons r rows ih =>
    simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢
    cases hg : g r with
    | none => rw [List.filterMap_cons_none hg, ih]; simp
    | some w => rw [List.filterMap_cons_some hg, List.map_cons, List.sum_cons, ih]; simp

lemma adds_of (h : ∀ row ∈ rows, row.Legal) {alpha b : ℝ} (ha : 0 < alpha) (hb : 0 < b) :
    logLik rows alpha b = sumRows rows fun row => row.adds b (exp (log (alpha ^ (-b)) + log b)) := by
  have hp : 0 < alpha ^ (-b) := rpow_pos_of_pos ha _
  have e := logLik_sumRows h hb (mul_pos hb hp)
  rw [rateLik, mul_div_cancel_left₀ _ hb.ne', scaleAt_rate ha hb] at e
  rw [e, exp_add, exp_log hp, exp_log hb, mul_comm]
  refine sumRows_congr fun row _ => ?_
  simp only [Row.valueAt, Row.adds, cum_eq_hazSize hb]

/-- The limit of `a + b (y - x)` as `b` grows. -/
lemma line_end (a x y : ℝ) : ∃ L : EReal, Tendsto (fun b : ℝ => (((a - b * x) + b * y : ℝ) : EReal)) atTop (𝓝 L) ∧ (y = x → L = a) ∧ (y < x → L = ⊥) ∧ (x < y → L = ⊤) := by
  have e : ∀ b : ℝ, (a - b * x) + b * y = a + b * (y - x) := fun b => by ring
  simp only [e]
  rcases lt_trichotomy y x with h | h | h
  · refine ⟨⊥, ?_, fun e => absurd e h.ne, fun _ => rfl, fun h' => absurd h h'.not_gt⟩
    rw [EReal.tendsto_coe_nhds_bot_iff]
    exact tendsto_atBot_add_const_left _ _ (tendsto_id.atTop_mul_const_of_neg (sub_neg.mpr h))
  · subst h
    refine ⟨a, ?_, fun _ => rfl, fun h => absurd h (lt_irrefl _), fun h => absurd h (lt_irrefl _)⟩
    simp
  · refine ⟨⊤, ?_, fun e => absurd e h.ne', fun h' => absurd h h'.not_gt, fun _ => rfl⟩
    rw [EReal.tendsto_coe_nhds_top_iff]
    exact tendsto_atTop_add_const_left _ _ (tendsto_id.atTop_mul_const (sub_pos.mpr h))

/-- **What members reach there**: with the hazard up to `c` held at `e^a`, the log-likelihood of the rows tends to that of the rows left. -/
lemma reached_in_the_end (h : ∀ row ∈ rows, row.Legal) (h0 : ∀ row ∈ rows, row.exact = 0) {c : ℝ} (hc : 0 < c)
    (late : ∀ row ∈ rows, row.l < row.aliveAt → row.aliveAt ≤ c) (early : ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → (q : WithTop ℝ) < row.r → c ≤ q) (a : ℝ) :
    Tendsto (fun b => sumRows rows fun row => row.adds b (exp ((a - b * log c) + log b))) atTop (𝓝 (sumRows (rows.filterMap (Row.worse c)) (Row.inTheEnd a))) := by
  classical
  rw [sum_filterMap]
  refine tendsto_sumRows (F := fun row b => row.adds b (exp ((a - b * log c) + log b))) fun row hr => ?_
  obtain ⟨hn, hl, hla, hag, hlr, -⟩ := row.parts (h row hr)
  obtain ⟨A, hA, a₁, a₂, a₃⟩ := line_end a (log c) (log row.aliveAt)
  obtain ⟨Z, hZ, z₁, z₂, z₃⟩ := line_end a (log c) (log row.endAge)
  have hS : row.StartsInside → row.l < row.aliveAt := fun hs => startsInside_lt hs
  have hS' : row.l < row.aliveAt → row.StartsInside := fun hlt => by
    by_contra hno
    exact absurd (not_startsInside (h row hr) hno).1 hlt.ne'
  obtain ⟨hE, hgr⟩ := ends_iff (h row hr) (h0 row hr)
  have hend : row.EndsInside → ∃ q : ℝ, row.goneBy = q ∧ row.endAge = q ∧ (q : WithTop ℝ) < row.r ∧ c ≤ q := fun hi => by
    have hi' := hE.mp hi
    obtain ⟨q, hq⟩ := WithTop.ne_top_iff_exists.mp (ne_top_of_lt hi')
    refine ⟨q, hq.symm, ?_, hq ▸ hi', early row hr q hq.symm (hq ▸ hi')⟩
    rw [Row.endAge, stop_of (h0 row hr), ← hq]; rfl
  have lim := Row.steep_limit (h row hr) (h0 row hr) tendsto_id hA hZ
    (fun hs => by
      have hlt := hS hs
      have hle := late row hr hlt
      rcases hle.eq_or_lt with e | hlt'
      · rw [a₁ (by rw [e])]; exact EReal.coe_ne_top _
      · rw [a₂ (log_lt_log (hl.trans_lt hlt) hlt')]; exact bot_ne_top)
    (fun hi => by
      obtain ⟨q, -, e, -, hcq⟩ := hend hi
      rcases hcq.eq_or_lt with e' | hlt'
      · rw [z₁ (by rw [e, ← e'])]; exact EReal.coe_ne_bot _
      · rw [z₃ (by rw [e]; exact log_lt_log hc hlt')]; exact top_ne_bot)
  rw [show ((Row.worse c row).map (Row.inTheEnd a)).getD 0 = row.steepValue A Z from ?_]
  · exact lim
  symm
  have hlt : row.l < row.aliveAt → row.StartsInside → row.aliveAt < c → A = ⊥ := fun h₁ _ h₂ => a₂ (log_lt_log (hl.trans_lt h₁) h₂)
  -- nothing is added at the start, or at the end, unless it is at `c`
  have noA : row.aliveAt ≠ c → ¬(row.StartsInside ∧ A ≠ ⊥ ∧ A ≠ ⊤) := fun hne ⟨hs, hb, _⟩ =>
    hb (hlt (hS hs) hs (lt_of_le_of_ne (late row hr (hS hs)) hne))
  have noZ : ¬(row.goneBy = c ∧ (c : WithTop ℝ) < row.r) → ¬(row.EndsInside ∧ Z ≠ ⊥ ∧ Z ≠ ⊤) := fun hno ⟨hi, _, ht⟩ => by
    obtain ⟨q, e₁, e₂, e₃, e₄⟩ := hend hi
    rcases e₄.eq_or_lt with e | e
    · subst e; exact hno ⟨e₁, e₃⟩
    · exact ht (z₃ (by rw [e₂]; exact log_lt_log hc e))
  unfold Row.steepValue
  cases hw : row.worse c with
  | none =>
    obtain ⟨n₁, n₂⟩ := worse_none hw
    rw [ite_eq_right (noZ n₂), ite_eq_right fun hh => ?_]
    · simp
    · by_cases e : row.aliveAt = c
      · exact n₁ ⟨hS hh.1, e⟩
      · exact noA e hh
  | some w =>
    rcases worse_is (early row hr) (late row hr) hw with ⟨rfl, w₁, w₂, w₃⟩ | ⟨rfl, w₁, w₂⟩
    · have eA := a₁ (by rw [w₂])
      rw [ite_eq_right (noZ w₃), ite_eq_left ⟨hS' (w₂ ▸ w₁), by rw [eA]; exact ⟨EReal.coe_ne_bot _, EReal.coe_ne_top _⟩⟩, eA]
      simp [Row.inTheEnd]
    · have hi : row.EndsInside := hE.mpr (w₁ ▸ w₂)
      have e : row.endAge = c := by rw [Row.endAge, stop_of (h0 row hr), w₁]; rfl
      have eZ := z₁ (by rw [e])
      have hne : row.aliveAt ≠ c := fun e' => by
        rw [w₁, e'] at hag; exact lt_irrefl _ hag
      rw [ite_eq_right (noA hne), ite_eq_left ⟨hi, by rw [eZ]; exact ⟨EReal.coe_ne_bot _, EReal.coe_ne_top _⟩⟩, eZ]
      simp [Row.inTheEnd]

/-- Any bound of `ℓ*` for the shapes from some on is one of the rows left, in the limit. -/
lemma left_below (h : ∀ row ∈ rows, row.Legal) (h0 : ∀ row ∈ rows, row.exact = 0) {c : ℝ} (hc : 0 < c)
    (late : ∀ row ∈ rows, row.l < row.aliveAt → row.aliveAt ≤ c) (early : ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → (q : WithTop ℝ) < row.r → c ≤ q)
    {M : ℝ} (hM : ∀ᶠ b in atTop, ∀ alpha, 0 < alpha → logLik rows alpha b ≤ M) (a : ℝ) : sumRows (rows.filterMap (Row.worse c)) (Row.inTheEnd a) ≤ M := by
  refine le_of_tendsto (reached_in_the_end h h0 hc late early a) ?_
  filter_upwards [hM, eventually_gt_atTop 0] with b hb b0
  have ha : 0 < exp (-(a - b * log c) / b) := exp_pos _
  have := hb _ ha
  rw [adds_of h ha b0] at this
  have e : log (exp (-(a - b * log c) / b) ^ (-b)) = a - b * log c := by
    rw [log_rpow ha, log_exp]; field_simp
  rwa [e] at this

lemma adds_nonpos (hr : row.Legal) (h0 : row.exact = 0) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) : row.adds b k ≤ 0 := by
  obtain ⟨hn, hl, hla, -⟩ := row.parts hr
  refine (Row.adds_le_alive hr h0 hb hk).trans (mul_nonpos_of_nonneg_of_nonpos hn.le (neg_nonpos.mpr (mul_nonneg hk.le ?_)))
  rcases hla.eq_or_lt with e | e
  · rw [← e, cum_self]
  · exact (cum_pos hl e hb).le

lemma sumRows_nonpos {F : Row → ℝ} (h : ∀ row ∈ rows, F row ≤ 0) : sumRows rows F ≤ 0 := by
  induction rows with
  | nil => simp [sumRows]
  | cons r rows ih =>
    have := ih fun row hr => h row (List.mem_cons_of_mem _ hr)
    simp only [sumRows, List.map_cons, List.sum_cons] at this ⊢
    linarith [h r List.mem_cons_self]

lemma sumRows_le_one {F : Row → ℝ} (h : ∀ row ∈ rows, F row ≤ 0) (hr : row ∈ rows) : sumRows rows F ≤ F row := by
  induction rows with
  | nil => simp at hr
  | cons r rows ih =>
    have tail : ∀ row ∈ rows, F row ≤ 0 := fun row hr => h row (List.mem_cons_of_mem _ hr)
    have ht := sumRows_nonpos tail
    simp only [sumRows, List.map_cons, List.sum_cons] at ih ht ⊢
    rcases List.mem_cons.mp hr with rfl | hr
    · linarith
    · linarith [ih tail hr, h r List.mem_cons_self]

/-- What a row left adds in the end goes to nothing where the hazard vanishes and a unit lived, or where it grows without limit and one failed. -/
lemma inTheEnd_dies {c l n : ℝ} {r : WithTop ℝ} : Tendsto (fun a => Row.inTheEnd a ⟨.running c, l, r, n⟩) atBot (𝓝 0) ∧
    Tendsto (fun a => Row.inTheEnd a ⟨.failedBy c, l, r, n⟩) atTop (𝓝 0) := by
  constructor
  · simpa [Row.inTheEnd] using (tendsto_exp_atBot.const_mul n).neg
  · have := (logFail_atTop (U := atTop) tendsto_exp_atTop).const_mul n
    simpa [Row.inTheEnd] using this

/-- **In the limit the bound of Theorem 11 (b) is not above that of the rows**, where all that ends before its window ends at `c`, and all that starts after it
starts there. -/
theorem equal_tends (h : ∀ row ∈ rows, row.Legal) (h0 : ∀ row ∈ rows, row.exact = 0) {c : ℝ} (hc : 0 < c)
    (late : ∀ row ∈ rows, row.l < row.aliveAt → row.aliveAt ≤ c) (early : ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → (q : WithTop ℝ) < row.r → c ≤ q)
    {M : ℝ} (hM : ∀ᶠ b in atTop, ∀ alpha, 0 < alpha → logLik rows alpha b ≤ M) {η : ℝ} (hη : 0 < η) :
    ∀ᶠ B in atTop, ∀ alpha, 0 < alpha → logLik (rows.filterMap (Row.worse c)) alpha B ≤ M + η := by
  classical
  set left := rows.filterMap (Row.worse c) with hleft
  have hL : ∀ w ∈ left, w.Legal := worse_legal h h0 hc
  have kinds : ∀ w ∈ left, (∃ l n, w = ⟨.running c, l, ⊤, n⟩ ∧ l < c) ∨ ∃ r n, w = ⟨.failedBy c, 0, r, n⟩ ∧ (c : WithTop ℝ) < r := fun w hw => by
    obtain ⟨row, hr, e⟩ := List.mem_filterMap.mp hw
    rcases worse_is (early row hr) (late row hr) e with ⟨rfl, w₁, -, -⟩ | ⟨rfl, -, w₂⟩
    · exact Or.inl ⟨_, _, rfl, w₁⟩
    · exact Or.inr ⟨_, _, rfl, w₂⟩
  have hL0 : ∀ w ∈ left, w.exact = 0 := fun w hw => by
    rcases kinds w hw with ⟨l, n, rfl, -⟩ | ⟨r, n, rfl, -⟩ <;> rfl
  have below := left_below h h0 hc late early hM
  rw [← hleft] at below
  by_contra hno
  have hfr : ∃ᶠ B in atTop, ∃ alpha, 0 < alpha ∧ M + η < logLik left alpha B := by
    refine (not_eventually.mp hno).mono fun B hB => ?_
    push Not at hB
    exact hB
  obtain ⟨al, hal⟩ : ∃ al : ℝ → ℝ, ∀ B, (∃ alpha, 0 < alpha ∧ M + η < logLik left alpha B) → 0 < al B ∧ M + η < logLik left (al B) B :=
    ⟨fun B => if hB : ∃ alpha, 0 < alpha ∧ M + η < logLik left alpha B then hB.choose else 1, fun B hB => by simp only [dite_eq_left hB]; exact hB.choose_spec⟩
  have : NeBot (atTop ⊓ 𝓟 {B | ∃ alpha, 0 < alpha ∧ M + η < logLik left alpha B}) := frequently_mem_iff_neBot.mp hfr
  let U := Ultrafilter.of (atTop ⊓ 𝓟 {B | ∃ alpha, 0 < alpha ∧ M + η < logLik left alpha B})
  have hU : (U : Filter ℝ) ≤ atTop ⊓ 𝓟 {B | ∃ alpha, 0 < alpha ∧ M + η < logLik left alpha B} := Ultrafilter.of_le _
  have hb : Tendsto (fun B : ℝ => B) U atTop := hU.trans inf_le_left
  have hin : ∀ᶠ B in (U : Filter ℝ), ∃ alpha, 0 < alpha ∧ M + η < logLik left alpha B := (hU.trans inf_le_right) (mem_principal_self _)
  let v : ℝ → ℝ := fun B => log (al B ^ (-B))
  have lim : ∀ y : ℝ, ∃ L : EReal, Tendsto (fun B => ((v B + B * y : ℝ) : EReal)) U (𝓝 L) := fun y => by
    obtain ⟨L, -, hL⟩ := isCompact_univ.ultrafilter_le_nhds (U.map fun B => ((v B + B * y : ℝ) : EReal)) (by simp)
    exact ⟨L, hL⟩
  choose A hA using lim
  have big : ∀ᶠ B in (U : Filter ℝ), M + η < sumRows left fun w => w.adds B (exp (v B + log B)) := by
    filter_upwards [hin, hb.eventually_gt_atTop 0] with B hB B0
    obtain ⟨p₁, p₂⟩ := hal B hB
    rwa [adds_of hL p₁ B0] at p₂
  have endc : ∀ r n, Row.endAge ⟨.failedBy c, 0, r, n⟩ = c := fun r n => rfl
  -- a row that falls leaves nothing
  have falls : ∀ w ∈ left, ¬(w.StartsInside ∧ A (log w.aliveAt) = ⊤ ∨ w.EndsInside ∧ A (log w.endAge) = ⊥) := fun w hw hf => by
    have down := Row.steep_falls (hL w hw) (hL0 w hw) hb (hA _) (hA _) hf
    obtain ⟨B, h₁, h₂, h₃⟩ := (big.and ((down.eventually_le_atBot (M + η)).and (hb.eventually_gt_atTop 0))).exists
    have := sumRows_le_one (F := fun w => w.adds B (exp (v B + log B))) (fun w hw => adds_nonpos (hL w hw) (hL0 w hw) h₃ (exp_pos _)) hw
    linarith
  -- so all of them have a limit
  have all : Tendsto (fun B => sumRows left fun w => w.adds B (exp (v B + log B))) U (𝓝 (sumRows left fun w => w.steepValue (A (log w.aliveAt)) (A (log w.endAge)))) :=
    tendsto_sumRows (F := fun w B => w.adds B (exp (v B + log B))) fun w hw =>
      Row.steep_limit (hL w hw) (hL0 w hw) hb (hA _) (hA _) (fun hs e => falls w hw (Or.inl ⟨hs, e⟩)) (fun hi e => falls w hw (Or.inr ⟨hi, e⟩))
  have above : M + η ≤ sumRows left fun w => w.steepValue (A (log w.aliveAt)) (A (log w.endAge)) := ge_of_tendsto all (big.mono fun _ => le_of_lt)
  -- and it is one that the rows reach
  have nots : ∀ r n, ¬Row.StartsInside ⟨.failedBy c, 0, r, n⟩ := fun r n => id
  have note : ∀ l r n, ¬Row.EndsInside ⟨.running c, l, r, n⟩ := fun l r n => id
  have most : (sumRows left fun w => w.steepValue (A (log w.aliveAt)) (A (log w.endAge))) ≤ M := by
    rcases eq_or_ne (A (log c)) ⊥ with e | e
    · refine le_of_tendsto (x := atBot) (f := fun a => sumRows left (Row.inTheEnd a)) (tendsto_sumRows (F := fun w a => Row.inTheEnd a w) fun w hw => ?_) (Eventually.of_forall below)
      rcases kinds w hw with ⟨l, n, rfl, hl⟩ | ⟨r, n, rfl, hr⟩
      · have : Row.steepValue ⟨.running c, l, ⊤, n⟩ (A (log c)) (A (log (Row.endAge ⟨.running c, l, ⊤, n⟩))) = 0 := by
          unfold Row.steepValue; rw [ite_eq_right (by tauto), ite_eq_right (fun hh => note _ _ _ hh.1), add_zero]
        show Tendsto _ _ (𝓝 (Row.steepValue ⟨.running c, l, ⊤, n⟩ (A (log c)) _))
        rw [this]; exact inTheEnd_dies.1
      · exact absurd (Or.inr ⟨hr, by rw [endc]; exact e⟩) (falls _ hw)
    · rcases eq_or_ne (A (log c)) ⊤ with e' | e'
      · refine le_of_tendsto (x := atTop) (f := fun a => sumRows left (Row.inTheEnd a)) (tendsto_sumRows (F := fun w a => Row.inTheEnd a w) fun w hw => ?_) (Eventually.of_forall below)
        rcases kinds w hw with ⟨l, n, rfl, hl⟩ | ⟨r, n, rfl, hr⟩
        · exact absurd (Or.inl ⟨hl, e'⟩) (falls _ hw)
        · have : Row.steepValue ⟨.failedBy c, 0, r, n⟩ (A (log (Row.aliveAt ⟨.failedBy c, 0, r, n⟩))) (A (log c)) = 0 := by
            unfold Row.steepValue; rw [ite_eq_right (fun hh => nots _ _ hh.1), ite_eq_right (by tauto), add_zero]
          rw [endc, this]; exact inTheEnd_dies.2
      · refine le_trans (le_of_eq (sumRows_congr fun w hw => ?_)) (below (A (log c)).toReal)
        rcases kinds w hw with ⟨l, n, rfl, hl⟩ | ⟨r, n, rfl, hr⟩
        · show Row.steepValue ⟨.running c, l, ⊤, n⟩ (A (log c)) _ = _
          unfold Row.steepValue
          rw [ite_eq_left ⟨hl, e, e'⟩, ite_eq_right (fun hh => note _ _ _ hh.1), add_zero]; rfl
        · rw [endc]
          unfold Row.steepValue
          rw [ite_eq_right (fun hh => nots _ _ hh.1), ite_eq_left ⟨hr, e, e'⟩, zero_add]; rfl
  linarith

lemma logLik_le_highest (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {alpha b : ℝ} (ha : 0 < alpha) (hb : 0 < b) : logLik rows alpha b ≤ highest rows b := by
  have hk : 0 < b * alpha ^ (-b) := mul_pos hb (rpow_pos_of_pos ha _)
  have := value_le_highest h hD hb hk
  rwa [← logLik_sumRows h hb hk, rateLik, mul_div_cancel_left₀ _ hb.ne', scaleAt_rate ha hb] at this

/-- **Lemma 5** of solved_many_peaks.rst, the upper end: as `B` grows the upper limit of `E₁(B)` is not above that of `ℓ*`; and from some `B` on there is a
ceiling. -/
theorem upper_tends (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) :
    (∀ M, (∀ᶠ b in atTop, highest rows b ≤ M) → ∀ η > 0, ∀ᶠ v in atTop, upperCeiling rows v ≤ ((M + η : ℝ) : EReal)) ∧ ∃ v > 0, upperCeiling rows v ≠ ⊤ := by
  classical
  have use : ∀ {B V M : ℝ}, UpperBound rows B V → V ≤ M → upperCeiling rows B ≤ (M : EReal) := fun {B V M} hV hVM =>
    (sInf_le (show (V : EReal) ∈ {V : EReal | ∃ V' : ℝ, UpperBound rows B V' ∧ V = V'} from ⟨V, hV, rfl⟩)).trans (EReal.coe_le_coe_iff.mpr hVM)
  by_cases hs : ∃ s e, (∃ row ∈ rows, Row.LateAt s row) ∧ (∃ row ∈ rows, Row.EarlyAt e row) ∧ e < s
  · obtain ⟨s, e, hs, he, hes⟩ := hs
    refine ⟨fun M _ η _ => (closed_falls h hs he hes (M + η)).mono fun B ⟨V, h₁, h₂⟩ => use h₁ h₂, ?_⟩
    obtain ⟨B, ⟨V, h₁, h₂⟩, hB⟩ := ((closed_falls h hs he hes 0).and (eventually_gt_atTop 0)).exists
    exact ⟨B, hB, ne_top_of_le_ne_top (EReal.coe_ne_top _) (use h₁ h₂)⟩
  · push Not at hs
    obtain ⟨s, e, ⟨rs, hrs, hls⟩, ⟨re, hre, hle⟩, hh⟩ := id hD
    obtain ⟨rfl, h0⟩ := hh.resolve_left (not_lt.mpr (hs s e ⟨rs, hrs, hls⟩ ⟨re, hre, hle⟩))
    have hc : 0 < e := (rs.parts (h rs hrs)).2.1.trans_lt hls.2
    have late : ∀ row ∈ rows, row.l < row.aliveAt → row.aliveAt ≤ e := fun row hr hl =>
      hs _ e ⟨row, hr, start_eq row, hl⟩ ⟨re, hre, hle⟩
    have early : ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → (q : WithTop ℝ) < row.r → e ≤ q := fun row hr q hq hqr =>
      hs e q ⟨rs, hrs, hls⟩ ⟨row, hr, (stop_of (h0 row hr)).trans hq, hqr⟩
    refine ⟨fun M hM η hη => ?_, 1, one_pos, ?_⟩
    · have hM' : ∀ᶠ b in atTop, ∀ alpha, 0 < alpha → logLik rows alpha b ≤ M := by
        filter_upwards [hM, eventually_gt_atTop 0] with b h₁ h₂ alpha ha
        exact (logLik_le_highest h hD ha h₂).trans h₁
      exact (equal_tends h h0 hc late early hM' hη).mono fun B hB => use (Or.inl ⟨e, hc, h0, hB⟩) le_rfl
    · refine ne_top_of_le_ne_top (EReal.coe_ne_top 0) (use (Or.inl ⟨e, hc, h0, fun alpha ha => ?_⟩) le_rfl)
      have hL := worse_legal h h0 hc
      rw [adds_of hL ha one_pos]
      refine sumRows_nonpos fun w hw => adds_nonpos (hL w hw) ?_ one_pos (exp_pos _)
      obtain ⟨row, hr, e'⟩ := List.mem_filterMap.mp hw
      rcases worse_is (early row hr) (late row hr) e' with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> rfl

end Surpyval.SolvedManyPeaksFar

#print axioms Surpyval.SolvedManyPeaksFar.upper_above
#print axioms Surpyval.SolvedManyPeaksFar.upper_tends
