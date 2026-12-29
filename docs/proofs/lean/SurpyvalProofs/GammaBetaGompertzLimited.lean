import SurpyvalProofs.GammaBetaGompertzHeld

/-!
# A limited share: any family

What Theorem 18 of `docs/proofs/gamma_beta_gompertz.rst` uses. Only a share `p` of the units can ever fail. The share failed by the age `x` is `G(x) = p F(x)`, and the likelihood of rows without an exact failure hangs on these shares at the ages of the rows alone. `shareChance` is the likelihood itself, 0 where a chance is 0, so the page's `ℓ = -∞` is `0` here,
and `stepBest` is `e^S`, the highest likelihood of a step.

* `Gathers`: near any step there is a member. `Leaves`: a member far out has shares near those of a step.
* `limited_iff`: so there is a best member exactly when some member is at least level with the best step.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzLimited

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzOneAge

/-- The density and the chance to run longer, when the share `p` can fail. -/
noncomputable def limDens (p : ℝ) (d : ℝ → ℝ) (x : ℝ) : ℝ := p * d x
noncomputable def limSurv (p : ℝ) (S : ℝ → ℝ) (x : ℝ) : ℝ := 1 - p * (1 - S x)

/-- The log-likelihood with a limited share. -/
noncomputable def limLik (rows : List Row) (p : ℝ) (d S : ℝ → ℝ) : ℝ := lawLogLik (limDens p d) (limSurv p S) rows

/-- The chance of a row, not an exact failure, by the shares `G` failed. -/
noncomputable def rowShare (G : ℝ → ℝ) (row : Row) : ℝ := match row.seen with
  | .failedAt _ => 0
  | .running x => 1 - G x
  | .failedBy x => G x
  | .failedBetween a b => G b - if a = 0 then 0 else G a

/-- The likelihood of the shares `G`. -/
noncomputable def shareChance (rows : List Row) (G : ℝ → ℝ) : ℝ := (rows.map fun row => rowShare G row ^ row.n).prod

/-- A step at `t`: 0 before it, `v` at it, `w` after it. -/
noncomputable def step (t v w x : ℝ) : ℝ := if x < t then 0 else if x = t then v else w

/-- A row without an exact failure, whose unit, if it is known to have failed, did so by one of the ages `E`; all ages of the row are of `E`. -/
def Known (E : Finset ℝ) (row : Row) : Prop := row.Plain ∧ match row.seen with
  | .failedAt _ => False
  | .running x => x ∈ E
  | .failedBy x => x ∈ E
  | .failedBetween a b => (a = 0 ∨ a ∈ E) ∧ b ∈ E

/-- `e^S`: the highest likelihood of the steps at the ages `E`. -/
noncomputable def stepBest (rows : List Row) (E : Finset ℝ) : ℝ := sSup {c | ∃ t ∈ E, ∃ v w : ℝ, 0 ≤ v ∧ v ≤ w ∧ w ≤ 1 ∧ c = shareChance rows (step t v w)}

variable {E : Finset ℝ} {rows : List Row}

/-- The shares lie between 0 and 1 and do not fall. -/
def Rises (E : Finset ℝ) (G : ℝ → ℝ) : Prop := (∀ x ∈ E, 0 ≤ G x ∧ G x ≤ 1) ∧ ∀ x ∈ E, ∀ y ∈ E, x ≤ y → G x ≤ G y

lemma step_rises {t v w : ℝ} (hv : 0 ≤ v) (hvw : v ≤ w) (hw : w ≤ 1) : Rises E (step t v w) := by
  have b : ∀ x, 0 ≤ step t v w x ∧ step t v w x ≤ 1 := fun x => by unfold step; split_ifs <;> constructor <;> linarith
  refine ⟨fun x _ => b x, fun x _ y _ h => ?_⟩
  unfold step; split_ifs <;> first | linarith | (exfalso; subst_vars; linarith) | (exfalso; rcases lt_trichotomy x t with q | q | q <;> first | linarith | contradiction | (subst q; rcases eq_or_lt_of_le h with k | k <;> first | (subst k; contradiction) | linarith))

lemma rowShare_in {row : Row} (h : Known E row) {G : ℝ → ℝ} (hG : Rises E G) : 0 ≤ rowShare G row ∧ rowShare G row ≤ 1 := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨⟨-, -, hl⟩, -, -⟩, hk⟩ := h
  cases seen with
  | failedAt x => exact absurd hk id
  | running x => have := hG.1 x hk; change 0 ≤ 1 - G x ∧ 1 - G x ≤ 1; constructor <;> linarith
  | failedBy x => exact hG.1 x hk
  | failedBetween a b =>
    obtain ⟨ha, hb⟩ := hk
    have b1 := hG.1 b hb
    change 0 ≤ G b - (if a = 0 then 0 else G a) ∧ G b - (if a = 0 then 0 else G a) ≤ 1
    split_ifs with e
    · simpa using b1
    · have ha := ha.resolve_left e
      have := hG.2 a ha b hb hl.2.1.le
      have := hG.1 a ha
      constructor <;> linarith

/-- The likelihood moves without jumps in the shares: near shares, near likelihoods, all over at once. -/
lemma share_close (h : ∀ row ∈ rows, Known E row) {δ : ℝ} (hδ : 0 < δ) : ∃ ε > 0, ∀ G G' : ℝ → ℝ, Rises E G → Rises E G' → (∀ x ∈ E, |G x - G' x| ≤ ε) → |shareChance rows G - shareChance rows G'| < δ := by
  induction rows generalizing δ with
  | nil => exact ⟨1, one_pos, fun G G' _ _ _ => by simpa [shareChance] using hδ⟩
  | cons row R ih =>
    obtain ⟨ε₁, e1, k1⟩ := ih (fun q hq => h q (by simp [hq])) (half_pos hδ)
    have hrow := h row (by simp)
    have n0 := hrow.1.1.1
    -- the power is uniformly continuous on `[0, 1]`
    have uc := isCompact_Icc.uniformContinuousOn_of_continuous (s := Icc (0 : ℝ) 1) (f := fun x : ℝ => x ^ row.n) (continuous_id.rpow_const fun _ => Or.inr n0.le).continuousOn
    obtain ⟨ε₂, e2, k2⟩ := Metric.uniformContinuousOn_iff.1 uc (δ / 2) (half_pos hδ)
    refine ⟨min ε₁ (ε₂ / 4), lt_min e1 (by linarith), fun G G' hG hG' near => ?_⟩
    have near1 : ∀ x ∈ E, |G x - G' x| ≤ ε₁ := fun x hx => (near x hx).trans (min_le_left _ _)
    have near2 : ∀ x ∈ E, |G x - G' x| ≤ ε₂ / 4 := fun x hx => (near x hx).trans (min_le_right _ _)
    have a := rowShare_in hrow hG
    have b := rowShare_in hrow hG'
    have move : |rowShare G row - rowShare G' row| < ε₂ := by
      obtain ⟨seen, l, r, n⟩ := row
      obtain ⟨-, hk⟩ := hrow
      cases seen with
      | failedAt x => exact absurd hk id
      | running x =>
        have := near2 x hk
        change |(1 - G x) - (1 - G' x)| < ε₂
        rw [show (1 - G x) - (1 - G' x) = -(G x - G' x) by ring, abs_neg]; linarith
      | failedBy x => have := near2 x hk; change |G x - G' x| < ε₂; linarith
      | failedBetween c d =>
        obtain ⟨hc, hd⟩ := hk
        have q1 := abs_le.1 (near2 d hd)
        change |(G d - if c = 0 then 0 else G c) - (G' d - if c = 0 then 0 else G' c)| < ε₂
        split_ifs with e
        · rw [abs_lt]; constructor <;> linarith [q1.1, q1.2]
        · have q2 := abs_le.1 (near2 c (hc.resolve_left e))
          rw [abs_lt]; constructor <;> linarith [q1.1, q1.2, q2.1, q2.2]
    have m1 := k2 _ (show rowShare G row ∈ Icc (0 : ℝ) 1 from a) _ (show rowShare G' row ∈ Icc (0 : ℝ) 1 from b) (by rw [Real.dist_eq]; exact move)
    rw [Real.dist_eq] at m1
    have m2 := k1 G G' hG hG' near1
    have unit : ∀ {H : ℝ → ℝ}, Rises E H → ∀ R : List Row, (∀ q ∈ R, Known E q) → 0 ≤ shareChance R H ∧ shareChance R H ≤ 1 := fun {H} hH R hR => by
      induction R with
      | nil => simp [shareChance]
      | cons q R ih =>
        obtain ⟨i1, i2⟩ := ih (fun r hr => hR r (by simp [hr]))
        obtain ⟨j1, j2⟩ := rowShare_in (hR q (by simp)) hH
        have p1 := rpow_nonneg j1 q.n
        have p2 := rpow_le_one j1 j2 (hR q (by simp)).1.1.1.le
        unfold shareChance at *
        simp only [List.map_cons, List.prod_cons]
        exact ⟨mul_nonneg p1 i1, by nlinarith⟩
    obtain ⟨u1, u2⟩ := unit hG R fun q hq => h q (by simp [hq])
    have w1 := rpow_nonneg b.1 row.n
    have w2 := rpow_le_one b.1 b.2 n0.le
    have e : shareChance (row :: R) G - shareChance (row :: R) G' = (rowShare G row ^ row.n - rowShare G' row ^ row.n) * shareChance R G + rowShare G' row ^ row.n * (shareChance R G - shareChance R G') := by
      unfold shareChance; simp only [List.map_cons, List.prod_cons]; ring
    rw [e]
    refine (abs_add_le _ _).trans_lt ?_
    rw [abs_mul, abs_mul, abs_of_nonneg u1, abs_of_nonneg w1]
    have t1 : |rowShare G row ^ row.n - rowShare G' row ^ row.n| * shareChance R G ≤ |rowShare G row ^ row.n - rowShare G' row ^ row.n| := mul_le_of_le_one_right (abs_nonneg _) u2
    have t2 : rowShare G' row ^ row.n * |shareChance R G - shareChance R G'| ≤ |shareChance R G - shareChance R G'| := mul_le_of_le_one_left (abs_nonneg _) w2
    linarith

lemma unit_share (h : ∀ row ∈ rows, Known E row) {G : ℝ → ℝ} (hG : Rises E G) : 0 ≤ shareChance rows G ∧ shareChance rows G ≤ 1 := by
  induction rows with
  | nil => simp [shareChance]
  | cons q R ih =>
    obtain ⟨i1, i2⟩ := ih (fun r hr => h r (by simp [hr]))
    obtain ⟨j1, j2⟩ := rowShare_in (h q (by simp)) hG
    have p1 := rpow_nonneg j1 q.n
    have p2 := rpow_le_one j1 j2 (h q (by simp)).1.1.1.le
    unfold shareChance at *
    simp only [List.map_cons, List.prod_cons]
    exact ⟨mul_nonneg p1 i1, by nlinarith⟩

/-- Every step's likelihood is at most the best, and the best is as near as wanted to one. -/
lemma step_le (h : ∀ row ∈ rows, Known E row) {t v w : ℝ} (ht : t ∈ E) (hv : 0 ≤ v) (hvw : v ≤ w) (hw : w ≤ 1) : shareChance rows (step t v w) ≤ stepBest rows E := by
  refine le_csSup ⟨1, ?_⟩ ⟨t, ht, v, w, hv, hvw, hw, rfl⟩
  rintro c ⟨t, -, v, w, h1, h2, h3, rfl⟩
  exact (unit_share h (step_rises h1 h2 h3)).2

/-- What is used of a family `S m`, the chances to outlive an age, with parameters `m` in `U`. -/
structure Limited {M : Type*} [TopologicalSpace M] (E : Finset ℝ) (U : Set M) (S : M → ℝ → ℝ) : Prop where
  ne : E.Nonempty
  pos : ∀ x ∈ E, 0 < x
  start : ∀ m ∈ U, S m 0 = 1
  fall : ∀ m ∈ U, ∀ x y : ℝ, (x = 0 ∨ x ∈ E) → y ∈ E → x < y → S m y < S m x
  live : ∀ m ∈ U, ∀ x ∈ E, 0 < S m x
  cont : ∀ x ∈ E, ContinuousOn (fun m => S m x) U
  /-- the law gathers at any age of the rows, with any share failed by it -/
  gathers : ∀ t ∈ E, ∀ α, 0 < α → α < 1 → ∀ ε, 0 < ε → ∃ m ∈ U, 1 - S m t = α ∧ (∀ x ∈ E, x < t → 1 - S m x ≤ ε) ∧ ∀ x ∈ E, t < x → S m x ≤ ε
  /-- far out it has gathered at an age, or spread out flat -/
  leaves : ∀ ε, 0 < ε → ∃ K ⊆ U, IsCompact K ∧ ∀ m ∈ U, m ∉ K → (∃ t ∈ E, (∀ x ∈ E, x < t → 1 - S m x ≤ ε) ∧ ∀ x ∈ E, t < x → S m x ≤ ε) ∨ ∀ x ∈ E, ∀ y ∈ E, |S m x - S m y| ≤ ε

/-- A function without jumps that comes as near to `e` as wanted, and is little above it at most outside closed and bounded sets, has a highest value exactly if it reaches `e`. -/
lemma level_iff {α : Type*} [TopologicalSpace α] {f : α → ℝ} {U : Set α} {e : ℝ} (cont : ContinuousOn f U) (reach : ∀ c, c < e → ∃ m ∈ U, c < f m) (ways : ∀ c, e < c → ∃ K ⊆ U, IsCompact K ∧ ∀ m ∈ U, m ∉ K → f m < c) :
    (∃ m ∈ U, ∀ m' ∈ U, f m' ≤ f m) ↔ ∃ m ∈ U, e ≤ f m := by
  constructor
  · rintro ⟨m, hm, best⟩
    refine ⟨m, hm, ?_⟩
    by_contra hn
    obtain ⟨m', hm', k⟩ := reach _ (not_le.1 hn)
    exact absurd (best m' hm') (not_le.2 k)
  · rintro ⟨m, hm, k⟩
    by_cases q : ∃ m ∈ U, e < f m
    · obtain ⟨m₀, hm₀, k₀⟩ := q
      obtain ⟨K, hK, cK, low⟩ := ways _ k₀
      have i : m₀ ∈ K := by by_contra hn; exact absurd (low m₀ hm₀ hn) (lt_irrefl _)
      obtain ⟨v, hv, top⟩ := cK.exists_isMaxOn ⟨m₀, i⟩ (cont.mono hK)
      refine ⟨v, hK hv, fun w hw => ?_⟩
      by_cases j : w ∈ K
      · exact top j
      · exact (low w hw j).le.trans (top i)
    · push Not at q
      exact ⟨m, hm, fun m' hm' => (q m' hm').trans k⟩

variable {M : Type*} [TopologicalSpace M] {U : Set M} {S : M → ℝ → ℝ}

lemma share_rises (F : Limited E U S) {p : ℝ} (hp : p ∈ Ioc (0 : ℝ) 1) {m : M} (hm : m ∈ U) : Rises E fun x => p * (1 - S m x) := by
  have b : ∀ x ∈ E, 0 < S m x ∧ S m x < 1 := fun x hx => ⟨F.live m hm x hx, by have := F.fall m hm 0 x (Or.inl rfl) hx (F.pos x hx); rwa [F.start m hm] at this⟩
  refine ⟨fun x hx => ?_, fun x hx y hy h => ?_⟩
  · obtain ⟨b1, b2⟩ := b x hx
    exact ⟨mul_nonneg hp.1.le (by linarith), by nlinarith [hp.2, hp.1]⟩
  · refine mul_le_mul_of_nonneg_left ?_ hp.1.le
    rcases eq_or_lt_of_le h with e | e
    · rw [e]
    · linarith [F.fall m hm x y (Or.inr hx) hy e]

/-- The likelihood of a member is that of its shares. -/
lemma lik_share (F : Limited E U S) (h : ∀ row ∈ rows, Known E row) {p : ℝ} (hp : p ∈ Ioc (0 : ℝ) 1) {m : M} (hm : m ∈ U) (d : ℝ → ℝ) : exp (limLik rows p d (S m)) = shareChance rows fun x => p * (1 - S m x) := by
  have s0 : limSurv p (S m) 0 = 1 := by unfold limSurv; rw [F.start m hm]; ring
  unfold limLik
  rw [lawLogLik_whole (fun row hr => (h row hr).1) s0]
  unfold shareChance
  induction rows with
  | nil => simp
  | cons row R ih =>
    simp only [List.map_cons, List.sum_cons, List.prod_cons]
    rw [exp_add, ih fun q hq => h q (by simp [hq])]
    congr 1
    have hk := h row (by simp)
    have same : lawSeen (limDens p d) (limSurv p (S m)) row = rowShare (fun x => p * (1 - S m x)) row ∧ 0 < rowShare (fun x => p * (1 - S m x)) row := by
      have one : ∀ x ∈ E, S m x < 1 := fun x hx => by have := F.fall m hm 0 x (Or.inl rfl) hx (F.pos x hx); rwa [F.start m hm] at this
      obtain ⟨seen, l, r, n⟩ := row
      obtain ⟨⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, -⟩, hk⟩ := hk
      cases seen with
      | failedAt x => exact absurd hk id
      | running x =>
        refine ⟨rfl, ?_⟩
        change 0 < 1 - p * (1 - S m x)
        have := F.live m hm x hk; have := one x hk; nlinarith [hp.1, hp.2]
      | failedBy x =>
        refine ⟨?_, mul_pos hp.1 (by linarith [one x hk])⟩
        change limSurv p (S m) 0 - limSurv p (S m) x = p * (1 - S m x)
        rw [s0]; unfold limSurv; ring
      | failedBetween a b =>
        obtain ⟨ha, hb⟩ := hk
        have fl := F.fall m hm a b ha hb hl.2.1
        have e : limSurv p (S m) a - limSurv p (S m) b = p * (1 - S m b) - if a = 0 then 0 else p * (1 - S m a) := by
          unfold limSurv
          split_ifs with z
          · rw [z, F.start m hm]; ring
          · ring
        refine ⟨e, ?_⟩
        change 0 < p * (1 - S m b) - if a = 0 then 0 else p * (1 - S m a)
        rw [← e]; unfold limSurv
        have := mul_pos hp.1 (sub_pos.2 fl); linarith
    rw [same.1, mul_comm, exp_mul, exp_log same.2]

/-- Near any step there is a member. -/
lemma members_reach (F : Limited E U S) (h : ∀ row ∈ rows, Known E row) {c : ℝ} (hc : c < stepBest rows E) : ∃ q ∈ Ioc (0 : ℝ) 1 ×ˢ U, c < shareChance rows fun x => q.1 * (1 - S q.2 x) := by
  obtain ⟨t0, ht0⟩ := F.ne
  obtain ⟨c', ⟨t, ht, v, w, hv, hvw, hw, rfl⟩, lt⟩ := exists_lt_of_lt_csSup (s := {c | ∃ t ∈ E, ∃ v w : ℝ, 0 ≤ v ∧ v ≤ w ∧ w ≤ 1 ∧ c = shareChance rows (step t v w)}) ⟨_, t0, ht0, 0, 0, le_rfl, le_rfl, zero_le_one, rfl⟩ hc
  obtain ⟨ε, hε, close⟩ := share_close h (sub_pos.2 lt)
  set η := min (ε / 3) (1 / 4) with hη
  have η0 : 0 < η := lt_min (by linarith) (by norm_num)
  have η1 : η ≤ 1 / 4 := min_le_right _ _
  have η3 : 3 * η ≤ ε := by have := min_le_left (ε / 3) (1 / 4); linarith
  set v' := (1 - 2 * η) * v + η / 2 with hv'
  set w' := (1 - 2 * η) * w + η with hw'
  have a0 : 0 ≤ 1 - 2 * η := by linarith
  have v0 : 0 < v' := by have := mul_nonneg a0 hv; linarith
  have vw : v' < w' := by have := mul_le_mul_of_nonneg_left hvw a0; linarith
  have w1 : w' < 1 := by have := mul_le_mul_of_nonneg_left hw a0; linarith
  have w0 := v0.trans vw
  obtain ⟨m, hm, e, before, after⟩ := F.gathers t ht (v' / w') (by positivity) (by rwa [div_lt_one w0]) η η0
  refine ⟨(w', m), ⟨⟨w0, w1.le⟩, hm⟩, ?_⟩
  have k := close _ _ (share_rises F ⟨w0, w1.le⟩ hm) (step_rises (E := E) (t := t) hv hvw hw) fun x hx => by
    have dv : |v' - v| ≤ 3 * η := by rw [abs_le]; constructor <;> nlinarith
    have dw : -(η) ≤ w' - w ∧ w' - w ≤ η := by constructor <;> nlinarith
    unfold step
    rcases lt_trichotomy x t with q | q | q
    · rw [ite_eq_left q, sub_zero]
      have b := before x hx q
      have c := (share_rises F ⟨w0, w1.le⟩ hm).1 x hx
      rw [abs_of_nonneg c.1]
      have : w' * (1 - S m x) ≤ 1 * η := mul_le_mul w1.le b (by have := c.1; exact nonneg_of_mul_nonneg_right this w0) zero_le_one
      linarith
    · subst q
      rw [ite_eq_right (lt_irrefl _), ite_eq_left rfl, e, mul_div_cancel₀ _ w0.ne']; linarith
    · rw [ite_eq_right (not_lt.2 q.le), ite_eq_right q.ne']
      have b := after x hx q
      have b0 := F.live m hm x hx
      have : w' * S m x ≤ 1 * η := mul_le_mul w1.le b b0.le zero_le_one
      have : 0 ≤ w' * S m x := by positivity
      rw [abs_le]; constructor <;> nlinarith
  have := (abs_lt.1 k).1
  simp only at this ⊢; linarith

/-- Far out, no member is much above the best step. -/
lemma members_leave (F : Limited E U S) (h : ∀ row ∈ rows, Known E row) {c : ℝ} (hc : stepBest rows E < c) : ∃ K ⊆ Ioc (0 : ℝ) 1 ×ˢ U, IsCompact K ∧ ∀ q ∈ Ioc (0 : ℝ) 1 ×ˢ U, q ∉ K → (shareChance rows fun x => q.1 * (1 - S q.2 x)) < c := by
  obtain ⟨ε, hε, close⟩ := share_close h (sub_pos.2 hc)
  obtain ⟨K, hK, cK, out⟩ := F.leaves ε hε
  refine ⟨Icc ε 1 ×ˢ K, prod_mono (fun x hx => ⟨hε.trans_le hx.1, hx.2⟩) hK, isCompact_Icc.prod cK, ?_⟩
  rintro ⟨p, m⟩ ⟨hp, hm⟩ hq
  have hp : p ∈ Ioc (0 : ℝ) 1 := hp
  have hm : m ∈ U := hm
  have R := share_rises F hp hm
  have done : ∀ {t v w : ℝ}, t ∈ E → 0 ≤ v → v ≤ w → w ≤ 1 → (∀ x ∈ E, |p * (1 - S m x) - step t v w x| ≤ ε) → (shareChance rows fun x => p * (1 - S m x)) < c := fun ht hv hvw hw near => by
    have a := (abs_lt.1 (close _ _ R (step_rises hv hvw hw) near)).2
    have b := step_le h ht hv hvw hw
    linarith
  obtain ⟨t0, ht0⟩ := F.ne
  by_cases k : p < ε
  · refine done ht0 le_rfl le_rfl zero_le_one fun x hx => ?_
    have z : step t0 0 0 x = 0 := by unfold step; split_ifs <;> rfl
    have b := R.1 x hx
    simp only at b
    rw [z, sub_zero, abs_of_nonneg b.1]
    have : 0 < S m x := F.live m hm x hx
    nlinarith [hp.1]
  · have mK : m ∉ K := fun j => hq ⟨⟨not_lt.1 k, hp.2⟩, j⟩
    rcases out m hm mK with ⟨t, ht, before, after⟩ | flat
    · have bt := R.1 t ht
      simp only at bt
      have lt := F.live m hm t ht
      refine done ht bt.1 (by nlinarith [hp.1] : p * (1 - S m t) ≤ p) hp.2 fun x hx => ?_
      unfold step
      rcases lt_trichotomy x t with q | q | q
      · rw [ite_eq_left q, sub_zero]
        have b := R.1 x hx
        simp only at b
        rw [abs_of_nonneg b.1]
        have : p * (1 - S m x) ≤ 1 * ε := mul_le_mul hp.2 (before x hx q) (nonneg_of_mul_nonneg_right b.1 hp.1) zero_le_one
        linarith
      · subst q; rw [ite_eq_right (lt_irrefl _), ite_eq_left rfl, sub_self, abs_zero]; exact hε.le
      · rw [ite_eq_right (not_lt.2 q.le), ite_eq_right q.ne', show p * (1 - S m x) - p = -(p * S m x) by ring, abs_neg]
        have l := F.live m hm x hx
        rw [abs_of_nonneg (mul_nonneg hp.1.le l.le)]
        have : p * S m x ≤ 1 * ε := mul_le_mul hp.2 (after x hx q) l.le zero_le_one
        linarith
    · set t := E.min' F.ne
      have ht : t ∈ E := E.min'_mem _
      have bt := R.1 t ht
      refine done ht bt.1 le_rfl bt.2 fun x hx => ?_
      have z : step t (p * (1 - S m t)) (p * (1 - S m t)) x = p * (1 - S m t) := by
        unfold step
        rw [ite_eq_right (not_lt.2 (E.min'_le x hx))]; split_ifs <;> rfl
      simp only
      rw [z, show p * (1 - S m x) - p * (1 - S m t) = p * (S m t - S m x) by ring, abs_mul, abs_of_pos hp.1]
      have := flat t ht x hx
      have := abs_nonneg (S m t - S m x)
      nlinarith [hp.1, hp.2]

lemma share_cont (F : Limited E U S) (h : ∀ row ∈ rows, Known E row) : ContinuousOn (fun q : ℝ × M => shareChance rows fun x => q.1 * (1 - S q.2 x)) (Ioc (0 : ℝ) 1 ×ˢ U) := by
  have one : ∀ x ∈ E, ContinuousOn (fun q : ℝ × M => q.1 * (1 - S q.2 x)) (Ioc (0 : ℝ) 1 ×ˢ U) := fun x hx =>
    continuousOn_fst.mul (continuousOn_const.sub ((F.cont x hx).comp continuousOn_snd fun q hq => hq.2))
  unfold shareChance
  induction rows with
  | nil => simpa using continuousOn_const
  | cons row R ih =>
    simp only [List.map_cons, List.prod_cons]
    refine ContinuousOn.mul ?_ (ih fun q hq => h q (by simp [hq]))
    have hk := h row (by simp)
    have n0 := hk.1.1.1
    refine ContinuousOn.rpow_const ?_ fun _ _ => Or.inr n0.le
    obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨-, hk⟩ := hk
    cases seen with
    | failedAt x => exact absurd hk id
    | running x => exact continuousOn_const.sub (one x hk)
    | failedBy x => exact one x hk
    | failedBetween a b =>
      obtain ⟨ha, hb⟩ := hk
      by_cases e : a = 0
      · have : (fun q : ℝ × M => rowShare (fun x => q.1 * (1 - S q.2 x)) ⟨.failedBetween a b, l, r, n⟩) = fun q => q.1 * (1 - S q.2 b) := by funext q; simp [rowShare, e]
        rw [this]; exact one b hb
      · have : (fun q : ℝ × M => rowShare (fun x => q.1 * (1 - S q.2 x)) ⟨.failedBetween a b, l, r, n⟩) = fun q => q.1 * (1 - S q.2 b) - q.1 * (1 - S q.2 a) := by funext q; simp [rowShare, e]
        rw [this]; exact (one b hb).sub (one a (ha.resolve_left e))

/-- **For Theorem 18 (ii)** of gamma_beta_gompertz.rst, any family that gathers and leaves so. No unit is an exact failure, and all ages of the rows are of `E`. There is a best member, of all shares `0 < p ≤ 1` and all parameters in `U`, exactly when some member is at least level with the best step. -/
theorem limited_iff (F : Limited E U S) (h : ∀ row ∈ rows, Known E row) (d : M → ℝ → ℝ) :
    (∃ p ∈ Ioc (0 : ℝ) 1, ∃ m ∈ U, ∀ p' ∈ Ioc (0 : ℝ) 1, ∀ m' ∈ U, limLik rows p' (d m') (S m') ≤ limLik rows p (d m) (S m)) ↔ ∃ p ∈ Ioc (0 : ℝ) 1, ∃ m ∈ U, stepBest rows E ≤ exp (limLik rows p (d m) (S m)) := by
  have e : ∀ p ∈ Ioc (0 : ℝ) 1, ∀ m ∈ U, exp (limLik rows p (d m) (S m)) = shareChance rows fun x => p * (1 - S m x) := fun p hp m hm => lik_share F h hp hm (d m)
  have k := level_iff (share_cont F h) (fun c hc => members_reach F h hc) fun c hc => members_leave F h hc
  constructor
  · rintro ⟨p, hp, m, hm, best⟩
    obtain ⟨⟨p', m'⟩, hq, hl⟩ := k.1 ⟨(p, m), ⟨hp, hm⟩, fun q hq => by rw [← e q.1 hq.1 q.2 hq.2, ← e p hp m hm]; exact exp_le_exp.2 (best q.1 hq.1 q.2 hq.2)⟩
    exact ⟨p', hq.1, m', hq.2, by rw [e p' hq.1 m' hq.2]; exact hl⟩
  · rintro ⟨p, hp, m, hm, hl⟩
    obtain ⟨⟨p', m'⟩, hq, best⟩ := k.2 ⟨(p, m), ⟨hp, hm⟩, by rw [← e p hp m hm]; exact hl⟩
    refine ⟨p', hq.1, m', hq.2, fun p'' h1 m'' h2 => ?_⟩
    have := best (p'', m'') ⟨h1, h2⟩
    rw [← e p'' h1 m'' h2, ← e p' hq.1 m' hq.2] at this
    exact exp_le_exp.1 this

end Surpyval.GammaBetaGompertzLimited

#print axioms Surpyval.GammaBetaGompertzLimited.limited_iff
