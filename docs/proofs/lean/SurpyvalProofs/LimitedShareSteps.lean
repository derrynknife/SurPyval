import SurpyvalProofs.LimitedShareRows

/-!
# Without an exact failure: the shares, and the best step

Theorem 2 and Lemma 1 of `docs/proofs/limited_share.rst`. With no exact failure the likelihood depends only on the shares `G` failed by the finite ends of the rows. `shareChance D G` is the likelihood itself, `e^ℓ`: a product of powers, 0 where a chance is 0. So `ℓ = -∞` of the page is `0` here, and `bestStep D` is
`e^S`, the highest likelihood of all steps.
-/

open Real Set Filter Topology

namespace Surpyval.LimitedShareSteps

open FirstPageLaw FirstPageRows FirstPageExists FirstPageFamilies LimitedShareRows

/-- No failed row is an exact failure. -/
def NoExact (D : ShareData) : Prop := ∀ row ∈ D.failed, ¬row.Exact

/-- The share failed by an end: 0 for `-∞`. (No failed row ends at `∞`.) -/
def shareAt (G : ℝ → ℝ) : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 1
  | (y : ℝ) => G y

@[simp] lemma shareAt_bot (G : ℝ → ℝ) : shareAt G ⊥ = 0 := rfl
@[simp] lemma shareAt_top (G : ℝ → ℝ) : shareAt G ⊤ = 1 := rfl
@[simp] lemma shareAt_coe (G : ℝ → ℝ) (y : ℝ) : shareAt G (y : EReal) = G y := rfl

/-- The chance of a failed row: the share failed by its end less that by its start. -/
def rowChance (G : ℝ → ℝ) (row : TimeRow) : ℝ := match row.seen with
  | .at _ => 0
  | .within l r => shareAt G r - shareAt G l

/-- The likelihood of the shares `G`. -/
noncomputable def shareChance (D : ShareData) (G : ℝ → ℝ) : ℝ := (D.failed.map fun row => rowChance G row ^ row.n).prod * (D.running.map fun c => (1 - G c.1) ^ c.2).prod

open Classical in
/-- The finite ends of a row. -/
noncomputable def rowEnds (row : TimeRow) : Finset ℝ := match row.seen with
  | .at _ => ∅
  | .within l r => (if l = ⊥ then ∅ else {l.toReal}) ∪ if r = ⊤ then ∅ else {r.toReal}

open Classical in
/-- `e_1 < … < e_K`: all finite ends of the rows, and the times of the units still running. -/
noncomputable def endsOf (D : ShareData) : Finset ℝ := (D.failed.map rowEnds).foldr (· ∪ ·) ∅ ∪ (D.running.map Prod.fst).toFinset

lemma mem_foldr {l : List (Finset ℝ)} {x : ℝ} [DecidableEq ℝ] : x ∈ l.foldr (· ∪ ·) ∅ ↔ ∃ s ∈ l, x ∈ s := by
  induction l with
  | nil => simp
  | cons s l ih => simp [ih]

lemma mem_endsOf {D : ShareData} {x : ℝ} : x ∈ endsOf D ↔ (∃ row ∈ D.failed, x ∈ rowEnds row) ∨ ∃ c ∈ D.running, c.1 = x := by
  classical
  unfold endsOf
  rw [Finset.mem_union, mem_foldr]
  simp

/-- What a failed row is, without exact failures. -/
lemma failed_shape {row : TimeRow} (h : FailedRow row) (he : ¬row.Exact) : 0 < row.n ∧ ∃ (l : EReal) (r : ℝ), row.seen = .within l (r : EReal) ∧ l < r ∧ (l = ⊥ ∨ ∃ y : ℝ, l = y) := by
  obtain ⟨⟨hn, hl⟩, hr⟩ := h
  obtain ⟨seen, n⟩ := row
  refine ⟨hn, ?_⟩
  cases seen with
  | «at» y => exact absurd ⟨y, rfl⟩ he
  | within l r =>
    obtain ⟨hlr, -⟩ := hl
    have hr : r ≠ ⊤ := hr
    induction r with
    | bot => exact absurd hlr not_lt_bot
    | top => exact absurd rfl hr
    | coe r =>
      refine ⟨l, r, rfl, hlr, ?_⟩
      induction l with
      | bot => exact Or.inl rfl
      | top => exact absurd hlr not_top_lt
      | coe y => exact Or.inr ⟨y, rfl⟩

lemma rowEnds_eq {row : TimeRow} {l : EReal} {r : ℝ} (h : row.seen = .within l (r : EReal)) : r ∈ rowEnds row ∧ ∀ y : ℝ, l = y → y ∈ rowEnds row := by
  classical
  unfold rowEnds; rw [h]
  constructor
  · simp
  · rintro y rfl; simp

/-- Nothing but the shares at the ends has a say. -/
lemma shareChance_congr {D : ShareData} (hD : D.Legal) (hE : NoExact D) {G G' : ℝ → ℝ} (h : ∀ e ∈ endsOf D, G e = G' e) : shareChance D G = shareChance D G' := by
  unfold shareChance
  congr 1
  · refine congrArg List.prod (List.map_congr_left fun row hr => ?_)
    obtain ⟨-, l, r, hs, hlr, hl⟩ := failed_shape (hD.1 row hr) (hE row hr)
    obtain ⟨h1, h2⟩ := rowEnds_eq hs
    have e1 := h r (mem_endsOf.mpr (Or.inl ⟨row, hr, h1⟩))
    unfold rowChance; rw [hs]
    simp only [shareAt_coe]
    rcases hl with rfl | ⟨y, rfl⟩
    · simp [e1]
    · have e2 := h y (mem_endsOf.mpr (Or.inl ⟨row, hr, h2 y rfl⟩))
      simp [e1, e2]
  · refine congrArg List.prod (List.map_congr_left fun c hc => ?_)
    rw [h c.1 (mem_endsOf.mpr (Or.inr ⟨c, hc, rfl⟩))]

/-- It is continuous in the shares. -/
lemma continuous_shareChance {D : ShareData} (hD : D.Legal) : Continuous fun G : ℝ → ℝ => shareChance D G := by
  have p : ∀ (l : List ((ℝ → ℝ) → ℝ)), (∀ f ∈ l, Continuous f) → Continuous fun G => (l.map fun f => f G).prod := fun l hl => by
    induction l with
    | nil => simpa using continuous_const
    | cons f l ih =>
      simp only [List.map_cons, List.prod_cons]
      exact (hl f List.mem_cons_self).mul (ih fun g hg => hl g (List.mem_cons_of_mem _ hg))
  have at1 : ∀ e : EReal, Continuous fun G : ℝ → ℝ => shareAt G e := fun e => by
    induction e with
    | bot => simpa using continuous_const
    | top => simpa using continuous_const
    | coe y => simpa using continuous_apply y
  have h1 := p (D.failed.map fun row G => rowChance G row ^ row.n) (fun f hf => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hf
    refine (continuous_rpow_const (hD.1 row hr).1.1.le).comp ?_
    obtain ⟨seen, n⟩ := row
    cases seen with
    | «at» y => exact continuous_const
    | within l r => exact (at1 r).sub (at1 l))
  have h2 := p (D.running.map fun c G => (1 - G c.1) ^ c.2) (fun f hf => by
    obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hf
    exact (continuous_rpow_const (hD.2 c hc).le).comp (continuous_const.sub (continuous_apply c.1)))
  simp only [List.map_map, Function.comp_def] at h1 h2
  exact h1.mul h2

/-- Shares that tend to others at every end: so does the likelihood. -/
lemma tendsto_shareChance {D : ShareData} (hD : D.Legal) (hE : NoExact D) {X : Type*} {l : Filter X} {G : X → ℝ → ℝ} {G0 : ℝ → ℝ} (h : ∀ e ∈ endsOf D, Tendsto (fun x => G x e) l (𝓝 (G0 e))) : Tendsto (fun x => shareChance D (G x)) l (𝓝 (shareChance D G0)) := by
  classical
  have h1 : Tendsto (fun x => fun e => if e ∈ endsOf D then G x e else 0) l (𝓝 fun e => if e ∈ endsOf D then G0 e else 0) := by
    rw [tendsto_pi_nhds]; intro e
    by_cases he : e ∈ endsOf D
    · simpa [he] using h e he
    · simpa [he] using tendsto_const_nhds
  have h2 := ((continuous_shareChance hD).tendsto _).comp h1
  have e : ∀ G : ℝ → ℝ, shareChance D (fun e => if e ∈ endsOf D then G e else 0) = shareChance D G := fun G => shareChance_congr hD hE fun e he => by simp [he]
  simp only [Function.comp_def, e] at h2
  exact h2

variable (L : Law)

/-- The shares of a member. -/
noncomputable def memberShare (q : ℝ × (ℝ × ℝ)) (c : ℝ) : ℝ := q.1 * L.F (q.2.2 * c - q.2.1)

/-- **The likelihood of a member is that of its shares.** -/
lemma exp_limLik {D : ShareData} (hD : D.Legal) (hE : NoExact D) {q : ℝ × (ℝ × ℝ)} (hq : q ∈ members) : exp (limLik L D q) = shareChance D (memberShare L q) := by
  obtain ⟨p, a, b⟩ := q
  obtain ⟨⟨hp, hp1⟩, hb⟩ := hq
  have hb : 0 < b := hb
  have hp : 0 < p := hp
  unfold limLik shareChance
  rw [exp_add]
  congr 1
  · -- the failed rows
    have key : ∀ rows : List TimeRow, (∀ row ∈ rows, FailedRow row ∧ ¬row.Exact) → exp ((rows.map TimeRow.n).sum * log p + ell L rows (a, b)) = (rows.map fun row => rowChance (memberShare L (p, (a, b))) row ^ row.n).prod := by
      intro rows h
      induction rows with
      | nil => simp [ell]
      | cons row rows ih =>
        have ih := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
        obtain ⟨hf, he⟩ := h row List.mem_cons_self
        obtain ⟨hn, l, r, hs, hlr, hl⟩ := failed_shape hf he
        have hc := chance_place_pos L hlr (p := (a, b)) hb
        have e1 : rowChance (memberShare L (p, (a, b))) row = p * L.chance (place a b l) (place a b r) := by
          unfold rowChance; rw [hs]
          rcases hl with rfl | ⟨y, rfl⟩
          · simp only [shareAt_coe, shareAt_bot, memberShare, Law.chance, place_bot, place_coe, Law.Fe_bot, Law.Fe_coe]; ring
          · simp only [shareAt_coe, memberShare, Law.chance, place_coe, Law.Fe_coe]; ring
        have e2 : ell L (row :: rows) (a, b) = row.value L a b + ell L rows (a, b) := by simp [ell]
        have e3 : row.value L a b = row.n * log (L.chance (place a b l) (place a b r)) := by unfold TimeRow.value; rw [hs]
        rw [List.map_cons, List.map_cons, List.prod_cons, List.sum_cons, ← ih, e1, rpow_def_of_pos (mul_pos hp hc), ← exp_add, e2, e3, log_mul hp.ne' hc.ne']
        congr 1; ring
    exact key D.failed fun row hr => ⟨hD.1 row hr, hE row hr⟩
  · unfold runLik
    have : ∀ l : List (ℝ × ℝ), exp (l.map fun c => c.2 * log (1 - p * L.F (b * c.1 - a))).sum = (l.map fun c => (1 - memberShare L (p, (a, b)) c.1) ^ c.2).prod := fun l => by
      induction l with
      | nil => simp
      | cons c l ih =>
        have := (share_lt L (p := p) ⟨hp, hp1⟩ (b * c.1 - a)).2
        rw [List.map_cons, List.map_cons, List.sum_cons, List.prod_cons, exp_add, ih, rpow_def_of_pos (show 0 < 1 - memberShare L (p, (a, b)) c.1 by unfold memberShare; simp only; linarith), mul_comm c.2]
        rfl
    exact this D.running

/-! ## Steps -/

/-- The *step* at `s`: 0 before it, `v` at it, `w` after it. -/
noncomputable def step (s v w : ℝ) (y : ℝ) : ℝ := if y < s then 0 else if y = s then v else w

/-- The likelihoods of all steps at an end, `0 ≤ v ≤ w ≤ 1`. -/
def stepChances (D : ShareData) : Set ℝ := {x | ∃ s ∈ endsOf D, ∃ v w : ℝ, 0 ≤ v ∧ v ≤ w ∧ w ≤ 1 ∧ x = shareChance D (step s v w)}

/-- `e^S`. -/
noncomputable def bestStep (D : ShareData) : ℝ := sSup (stepChances D)

lemma continuous_step (s y : ℝ) : Continuous fun q : ℝ × ℝ => step s q.1 q.2 y := by
  unfold step; split_ifs <;> fun_prop

/-- **There is a best step.** -/
lemma bestStep_greatest {D : ShareData} (hD : D.Legal) (hne : (endsOf D).Nonempty) : IsGreatest (stepChances D) (bestStep D) := by
  have hT : IsCompact {q : ℝ × ℝ | 0 ≤ q.1 ∧ q.1 ≤ q.2 ∧ q.2 ≤ 1} := by
    refine (isCompact_Icc.prod isCompact_Icc : IsCompact (Icc (0 : ℝ) 1 ×ˢ Icc (0 : ℝ) 1)).of_isClosed_subset ?_ fun q hq => ⟨⟨hq.1, hq.2.1.trans hq.2.2⟩, ⟨hq.1.trans hq.2.1, hq.2.2⟩⟩
    have c1 : IsClosed {q : ℝ × ℝ | 0 ≤ q.1} := isClosed_le (by fun_prop) (by fun_prop)
    have c2 : IsClosed {q : ℝ × ℝ | q.1 ≤ q.2} := isClosed_le (by fun_prop) (by fun_prop)
    have c3 : IsClosed {q : ℝ × ℝ | q.2 ≤ 1} := isClosed_le (by fun_prop) (by fun_prop)
    exact c1.inter (c2.inter c3)
  have hc : IsCompact (stepChances D) := by
    have e : stepChances D = ⋃ s ∈ endsOf D, (fun q : ℝ × ℝ => shareChance D (step s q.1 q.2)) '' {q : ℝ × ℝ | 0 ≤ q.1 ∧ q.1 ≤ q.2 ∧ q.2 ≤ 1} := by
      ext x; simp only [stepChances, mem_ofPred_eq, mem_iUnion, mem_image, Prod.exists, exists_prop]
      constructor
      · rintro ⟨s, hs, v, w, h1, h2, h3, rfl⟩; exact ⟨s, hs, v, w, ⟨h1, h2, h3⟩, rfl⟩
      · rintro ⟨s, hs, v, w, ⟨h1, h2, h3⟩, rfl⟩; exact ⟨s, hs, v, w, h1, h2, h3, rfl⟩
    rw [e]
    refine (endsOf D).isCompact_biUnion fun s _ => hT.image ?_
    exact (continuous_shareChance hD).comp (continuous_pi fun y => continuous_step s y)
  obtain ⟨s, hs⟩ := hne
  exact hc.isGreatest_sSup ⟨_, s, hs, 0, 0, le_rfl, le_rfl, zero_le_one, rfl⟩

/-- **Members come as near to every step as wanted.** -/
lemma near_step {D : ShareData} (hD : D.Legal) (hE : NoExact D) {s v w : ℝ} (h0 : 0 ≤ v) (hvw : v ≤ w) (h1 : w ≤ 1) {x : ℝ} (hx : x < shareChance D (step s v w)) : ∃ q ∈ members, x < shareChance D (memberShare L q) := by
  -- a step with `0 < v < w < 1`
  have hc : Continuous fun ε : ℝ => shareChance D (step s ((1 - ε) * v + ε * (1 / 3)) ((1 - ε) * w + ε * (2 / 3))) :=
    (continuous_shareChance hD).comp (continuous_pi fun y => (continuous_step s y).comp (by fun_prop : Continuous fun ε : ℝ => ((1 - ε) * v + ε * (1 / 3), (1 - ε) * w + ε * (2 / 3))))
  have hε : ∀ᶠ ε in 𝓝 (0 : ℝ), x < shareChance D (step s ((1 - ε) * v + ε * (1 / 3)) ((1 - ε) * w + ε * (2 / 3))) :=
    hc.continuousAt.eventually (lt_mem_nhds (by simpa using hx))
  obtain ⟨ε, ⟨hx', hε1⟩, hε0⟩ := (((hε.and (gt_mem_nhds one_pos)).filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Ioi (0 : ℝ)))).exists
  have hε0 : 0 < ε := hε0
  set v' := (1 - ε) * v + ε * (1 / 3) with hv'
  set w' := (1 - ε) * w + ε * (2 / 3) with hw'
  have hv0 : 0 < v' := by have := mul_nonneg (by linarith : 0 ≤ 1 - ε) h0; linarith
  have hvw' : v' < w' := by have := mul_le_mul_of_nonneg_left hvw (by linarith : 0 ≤ 1 - ε); linarith
  have hw1 : w' < 1 := by have := mul_le_mul_of_nonneg_left h1 (by linarith : 0 ≤ 1 - ε); linarith
  have hw0 : 0 < w' := hv0.trans hvw'
  -- the place at which the law has the share `v' / w'`
  obtain ⟨z, hz⟩ : ∃ z, L.F z = v' / w' := by
    have hr : 0 < v' / w' ∧ v' / w' < 1 := ⟨by positivity, by rw [div_lt_one (by linarith)]; exact hvw'⟩
    obtain ⟨y1, h1⟩ := (L.bot.eventually (gt_mem_nhds hr.1)).exists
    obtain ⟨y2, h2⟩ := (L.top.eventually (lt_mem_nhds hr.2)).exists
    exact mem_range_of_exists_le_of_exists_ge L.continuous_F ⟨y1, h1.le⟩ ⟨y2, h2.le⟩
  have lim : Tendsto (fun b : ℝ => shareChance D (memberShare L (w', (b * s - z, b)))) atTop (𝓝 (shareChance D (step s v' w'))) := by
    refine tendsto_shareChance hD hE fun e _ => ?_
    have earg : ∀ b : ℝ, memberShare L (w', (b * s - z, b)) e = w' * L.F (b * (e - s) + z) := fun b => by unfold memberShare; simp only; congr 2; ring
    simp only [earg]
    unfold step
    rcases lt_trichotomy e s with hlt | rfl | hgt
    · simp only [hlt, ite_true]
      have : Tendsto (fun b : ℝ => b * (e - s) + z) atTop atBot := tendsto_atBot_add_const_right _ z (tendsto_id.atTop_mul_const_of_neg (by linarith))
      simpa using (L.bot.comp this).const_mul w'
    · simp only [lt_irrefl, ite_false, ite_true, sub_self, mul_zero, zero_add]
      rw [hz, mul_div_cancel₀ _ hw0.ne']; exact tendsto_const_nhds
    · simp only [not_lt.mpr hgt.le, hgt.ne', ite_false]
      have : Tendsto (fun b : ℝ => b * (e - s) + z) atTop atTop := tendsto_atTop_add_const_right _ z (tendsto_id.atTop_mul_const (by linarith))
      simpa using (L.top.comp this).const_mul w'
  obtain ⟨b, hb1, hb0⟩ := ((lim.eventually (lt_mem_nhds hx')).and (eventually_gt_atTop 0)).exists
  exact ⟨(w', (b * s - z, b)), ⟨⟨hw0, hw1.le⟩, hb0⟩, hb1⟩

/-! ## Theorem 2 -/

/-- The shares of a member rise with the age. -/
lemma memberShare_mono {q : ℝ × (ℝ × ℝ)} (hq : q ∈ members) : StrictMono (memberShare L q) := fun x y h => by
  unfold memberShare
  have hb : 0 < q.2.2 := hq.2
  exact mul_lt_mul_of_pos_left (L.F_mono (by nlinarith)) hq.1.1

/-- **The members tend to nothing but steps**, when they leave every closed and bounded set: the levels above that of the best step are closed and bounded. -/
lemma levels_compact {D : ShareData} (hD : D.Legal) (hE : NoExact D) (hne : (endsOf D).Nonempty) {c : ℝ} (hc : bestStep D < c) : IsCompact {q ∈ members | c ≤ shareChance D (memberShare L q)} := by
  have hbest := bestStep_greatest hD hne
  refine IsSeqCompact.isCompact fun u hu => ?_
  -- a part along which `p`, and the place of each end, have a limit
  obtain ⟨⟨P, U'⟩, -, ψ, hψ, ht⟩ := isCompact_univ.tendsto_subseq (x := fun k => ((((u k).1 : ℝ) : EReal), fun e : {e // e ∈ endsOf D} => (((u k).2.2 * e - (u k).2.1 : ℝ) : EReal))) fun _ => mem_univ _
  rw [nhds_prod_eq, tendsto_prod_iff'] at ht
  obtain ⟨tP, tU'⟩ := ht
  classical
  obtain ⟨U, tU⟩ : ∃ U : ℝ → EReal, ∀ e ∈ endsOf D, Tendsto (fun k => (((u (ψ k)).2.2 * e - (u (ψ k)).2.1 : ℝ) : EReal)) atTop (𝓝 (U e)) :=
    ⟨fun e => if h : e ∈ endsOf D then U' ⟨e, h⟩ else 0, fun e he => by simp only [he, ↓reduceDIte]; exact (tendsto_pi_nhds.mp tU') ⟨e, he⟩⟩
  -- `p` has a limit from 0 to 1
  obtain ⟨p, rfl⟩ : ∃ p : ℝ, P = p := by
    have h1 : (0 : EReal) ≤ P := ge_of_tendsto' tP fun k => EReal.coe_le_coe_iff.mpr (hu (ψ k)).1.1.1.le
    have h2 : P ≤ (1 : EReal) := le_of_tendsto' tP fun k => EReal.coe_le_coe_iff.mpr (hu (ψ k)).1.1.2
    induction P with
    | bot => simp at h1
    | top => exact absurd h2 (not_le.mpr (EReal.coe_lt_top 1))
    | coe p => exact ⟨p, rfl⟩
  have tp : Tendsto (fun k => (u (ψ k)).1) atTop (𝓝 p) := EReal.tendsto_coe.mp tP
  have hp0 : 0 ≤ p := ge_of_tendsto' tp fun k => (hu (ψ k)).1.1.1.le
  have hp1 : p ≤ 1 := le_of_tendsto' tp fun k => (hu (ψ k)).1.1.2
  -- the places rise
  have mU : ∀ x ∈ endsOf D, ∀ y ∈ endsOf D, x ≤ y → U x ≤ U y := fun x hx y hy h => le_of_tendsto_of_tendsto' (tU x hx) (tU y hy) fun k => by
    have hb : 0 < (u (ψ k)).2.2 := (hu (ψ k)).1.2
    exact_mod_cast (by nlinarith : (u (ψ k)).2.2 * x - (u (ψ k)).2.1 ≤ (u (ψ k)).2.2 * y - (u (ψ k)).2.1)
  -- the shares tend to `p F(U e)`
  have tG : ∀ e ∈ endsOf D, Tendsto (fun k => memberShare L (u (ψ k)) e) atTop (𝓝 (p * L.Fe (U e))) := fun e he => by
    refine tp.mul ?_
    have h := tU e he
    generalize U e = z at h ⊢
    induction z with
    | bot => exact L.bot.comp (EReal.tendsto_coe_nhds_bot_iff.mp h)
    | top => exact L.top.comp (EReal.tendsto_coe_nhds_top_iff.mp h)
    | coe z => exact (L.continuous_F.tendsto z).comp (EReal.tendsto_coe.mp h)
  -- so the limit cannot be a step
  have notstep : ∀ s ∈ endsOf D, ∀ v w : ℝ, 0 ≤ v → v ≤ w → w ≤ 1 → ¬∀ e ∈ endsOf D, p * L.Fe (U e) = step s v w e := by
    intro s hs v w h0 h1 h2 h
    have lim := tendsto_shareChance hD hE (l := atTop) (G := fun k => memberShare L (u (ψ k))) (G0 := step s v w) fun e he => h e he ▸ tG e he
    have := ge_of_tendsto' lim fun k => (hu (ψ k)).2
    exact absurd (hbest.2 ⟨s, hs, v, w, h0, h1, h2, rfl⟩) (not_le.mpr (hc.trans_le this))
  obtain ⟨e0, he0⟩ := hne
  have hFe : ∀ z, 0 ≤ L.Fe z ∧ L.Fe z ≤ 1 := fun z => ⟨by rw [← L.Fe_bot]; exact L.Fe_mono.monotone bot_le, by rw [← L.Fe_top]; exact L.Fe_mono.monotone le_top⟩
  have pF : ∀ z, 0 ≤ p * L.Fe z ∧ p * L.Fe z ≤ p := fun z => ⟨mul_nonneg hp0 (hFe z).1, by nlinarith [(hFe z).2]⟩
  -- `p` is not 0
  have hp : 0 < p := by
    refine lt_of_le_of_ne hp0 fun e => notstep e0 he0 0 0 le_rfl le_rfl zero_le_one fun e' _ => ?_
    rw [← e, zero_mul]; unfold step; split_ifs <;> rfl
  -- two ends keep a finite place
  obtain ⟨x, hx, y, hy, hxy, ⟨ux, hux⟩, ⟨uy, huy⟩⟩ : ∃ x ∈ endsOf D, ∃ y ∈ endsOf D, x < y ∧ (∃ a : ℝ, U x = a) ∧ ∃ b : ℝ, U y = b := by
    by_contra hno
    by_cases hfin : ∃ s ∈ endsOf D, ∃ a : ℝ, U s = a
    · obtain ⟨s, hs, a, ha⟩ := hfin
      refine notstep s hs (p * L.Fe (U s)) p (pF _).1 (pF _).2 hp1 fun e he => ?_
      unfold step
      rcases lt_trichotomy e s with hlt | rfl | hgt
      · have h1 : U e = ⊥ := by
          have hle := mU e he s hs hlt.le
          generalize hz : U e = z at hle
          induction z with
          | bot => rfl
          | top => rw [ha] at hle; simp at hle
          | coe z => exact absurd ⟨e, he, s, hs, hlt, ⟨z, hz⟩, ⟨a, ha⟩⟩ hno
        simp [hlt, h1]
      · simp
      · have h1 : U e = ⊤ := by
          have hle := mU s hs e he hgt.le
          generalize hz : U e = z at hle
          induction z with
          | top => rfl
          | bot => rw [ha] at hle; simp at hle
          | coe z => exact absurd ⟨s, hs, e, he, hgt, ⟨a, ha⟩, ⟨z, hz⟩⟩ hno
        simp [not_lt.mpr hgt.le, hgt.ne', h1]
    · push Not at hfin
      -- all places are infinite
      have inf : ∀ e ∈ endsOf D, U e = ⊥ ∨ U e = ⊤ := fun e he => by
        have := hfin e he
        generalize U e = z at this
        induction z with
        | bot => exact Or.inl rfl
        | top => exact Or.inr rfl
        | coe z => exact absurd rfl (this z)
      by_cases htop : ∃ e ∈ endsOf D, U e = ⊤
      · obtain ⟨s, hs, hsm⟩ := Finset.exists_min_image ((endsOf D).filter fun e => U e = ⊤) id (by obtain ⟨e, he, h⟩ := htop; exact ⟨e, Finset.mem_filter.mpr ⟨he, h⟩⟩)
        obtain ⟨hs, hst⟩ := Finset.mem_filter.mp hs
        refine notstep s hs p p hp0 le_rfl hp1 fun e he => ?_
        unfold step
        rcases inf e he with h | h
        · have : e < s := by
            by_contra hle
            have := mU s hs e he (not_lt.mp hle); rw [hst, h] at this; simp at this
          simp [this, h]
        · have : s ≤ e := hsm e (Finset.mem_filter.mpr ⟨he, h⟩)
          simp only [not_lt.mpr this, ite_false, h, L.Fe_top, mul_one]; split_ifs <;> rfl
      · push Not at htop
        refine notstep e0 he0 0 0 le_rfl le_rfl zero_le_one fun e he => ?_
        rw [(inf e he).resolve_right (htop e he)]; unfold step; simp
  -- so `b` and `a` have finite limits
  have t1 : Tendsto (fun k => (u (ψ k)).2.2 * x - (u (ψ k)).2.1) atTop (𝓝 ux) := EReal.tendsto_coe.mp (hux ▸ tU x hx)
  have t2 : Tendsto (fun k => (u (ψ k)).2.2 * y - (u (ψ k)).2.1) atTop (𝓝 uy) := EReal.tendsto_coe.mp (huy ▸ tU y hy)
  have hyx : 0 < y - x := by linarith
  have tb : Tendsto (fun k => (u (ψ k)).2.2) atTop (𝓝 ((uy - ux) / (y - x))) := by
    refine ((t2.sub t1).div_const (y - x)).congr fun k => ?_
    field_simp; ring
  set b := (uy - ux) / (y - x) with hb
  have ta : Tendsto (fun k => (u (ψ k)).2.1) atTop (𝓝 (b * x - ux)) := ((tb.mul_const x).sub t1).congr fun k => by ring
  have hb0 : 0 ≤ b := ge_of_tendsto' tb fun k => le_of_lt (hu (ψ k)).1.2
  -- and `b` is not 0
  have hbp : 0 < b := by
    refine lt_of_le_of_ne hb0 fun e => ?_
    obtain ⟨s, hs, hsm⟩ := Finset.exists_min_image (endsOf D) id ⟨e0, he0⟩
    refine notstep s hs (p * L.F ux) (p * L.F ux) (mul_nonneg hp0 (L.F_pos _).le) le_rfl (by nlinarith [L.F_lt_one ux]) fun e' he' => ?_
    have h1 : U e' = (ux : EReal) := by
      have h2 : Tendsto (fun k => (u (ψ k)).2.2 * e' - (u (ψ k)).2.1) atTop (𝓝 ux) := by
        have := (tb.mul_const e').sub ta
        rw [← e] at this
        simpa using this
      exact tendsto_nhds_unique (tU e' he') (EReal.tendsto_coe.mpr h2)
    have h3 : s ≤ e' := hsm e' he'
    rw [h1, L.Fe_coe]; unfold step
    simp only [not_lt.mpr h3, ite_false]; split_ifs <;> rfl
  -- the limit is a member, and as high
  have hmem : (p, (b * x - ux, b)) ∈ members := ⟨⟨hp, hp1⟩, hbp⟩
  have tq : Tendsto (u ∘ ψ) atTop (𝓝 (p, (b * x - ux, b))) := by
    rw [nhds_prod_eq, nhds_prod_eq]
    exact tp.prodMk (ta.prodMk tb)
  refine ⟨_, ⟨hmem, ?_⟩, ψ, hψ, tq⟩
  have cont : ∀ e, Continuous fun q : ℝ × (ℝ × ℝ) => memberShare L q e := fun e => continuous_fst.mul (L.continuous_F.comp (by fun_prop : Continuous fun q : ℝ × (ℝ × ℝ) => q.2.2 * e - q.2.1))
  have lim := ((continuous_shareChance hD).comp (continuous_pi cont)).tendsto (p, (b * x - ux, b)) |>.comp tq
  exact ge_of_tendsto' lim fun k => (hu (ψ k)).2

/-- **Theorem 2** of limited_share.rst, in `(p, a, b)`. No failed row is an exact failure. Then there is a highest point if and only if some member has `ℓ ≥ S`, `S` the log-likelihood of the best step (here `e^S ≤ e^ℓ`). -/
theorem limited_step_iff {D : ShareData} (hD : D.Legal) (hE : NoExact D) (hne : (endsOf D).Nonempty) :
    (∃ q ∈ members, ∀ q' ∈ members, limLik L D q' ≤ limLik L D q) ↔ ∃ q ∈ members, bestStep D ≤ exp (limLik L D q) := by
  have hbest := bestStep_greatest hD hne
  constructor
  · rintro ⟨q, hq, ht⟩
    refine ⟨q, hq, ?_⟩
    by_contra hlt
    obtain ⟨s, -, v, w, h0, h1, h2, e⟩ := hbest.1
    rw [not_le, e] at hlt
    obtain ⟨q', hq', hlt'⟩ := near_step L hD hE h0 h1 h2 hlt
    rw [← exp_limLik L hD hE hq', exp_lt_exp] at hlt'
    exact absurd (ht q' hq') (not_le.mpr hlt')
  · rintro ⟨q0, hq0, hle⟩
    by_cases hmore : ∃ q ∈ members, bestStep D < exp (limLik L D q)
    · obtain ⟨q1, hq1, hlt⟩ := hmore
      rw [exp_limLik L hD hE hq1] at hlt
      have hK := levels_compact L hD hE hne hlt
      obtain ⟨q, hq, hmax⟩ := hK.exists_isMaxOn ⟨q1, hq1, le_rfl⟩ ((continuousOn_limLik L hD).mono fun q hq => hq.1)
      refine ⟨q, hq.1, fun q' hq' => ?_⟩
      by_cases h : shareChance D (memberShare L q1) ≤ shareChance D (memberShare L q')
      · exact hmax ⟨hq', h⟩
      · have h1 : limLik L D q' ≤ limLik L D q1 := by
          rw [← exp_le_exp, exp_limLik L hD hE hq', exp_limLik L hD hE hq1]; exact (not_le.mp h).le
        exact h1.trans (hmax ⟨hq1, le_rfl⟩)
    · push Not at hmore
      refine ⟨q0, hq0, fun q' hq' => ?_⟩
      rw [← exp_le_exp]; exact (hmore q' hq').trans hle

/-- **Theorem 2** of limited_share.rst, for every family of `FirstPageMembers.lean`. No unit failed at a known age (and the rows have an end). There is a best answer `(p, θ)` if and only if some member has a likelihood of at least that of the best step (times the same number: `share_lik_eq`; without exact failures that
number is 1). -/
theorem limited_share_step_iff {k : Clock} {S : Set (ℝ × ℝ)} {ab back : ℝ × ℝ → ℝ × ℝ} {F f : ℝ × ℝ → ℝ → ℝ} {units : List Units} {L : Law} (H : Family L k S ab back F f) (h : ∀ u ∈ units, u.Legal k) (he : ∀ u ∈ units, ∀ x, u.seen ≠ .failedAt x) (hne : (endsOf (shareData k units)).Nonempty) :
    (∃ q ∈ Ioc 0 1 ×ˢ S, ∀ q' ∈ Ioc 0 1 ×ˢ S, shareLik F f units q' ≤ shareLik F f units q) ↔ ∃ q ∈ Ioc 0 1 ×ˢ S, bestStep (shareData k units) ≤ exp (shareLik F f units q) := by
  have hE : NoExact (shareData k units) := by
    rintro row hr ⟨y, hy⟩
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hr
    have := he u (failedUnits_sub hu).1
    obtain ⟨seen, n⟩ := u
    cases seen <;> simp only [Units.row] at hy <;> first | exact absurd rfl (this _) | cases hy
  have h0 : (units.map (Units.extra k)).sum = 0 := by
    refine List.sum_eq_zero fun x hx => ?_
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hx
    have := he u hu
    obtain ⟨seen, n⟩ := u
    cases k <;> cases seen <;> first | rfl | exact absurd rfl (this _)
  rw [share_best_iff_page H h, limited_step_iff L (shareData_legal h) hE hne]
  constructor
  · rintro ⟨q, hq, hle⟩
    have hq2 : (q.1, back q.2) ∈ Ioc 0 1 ×ˢ S := ⟨hq.1, H.maps' hq.2⟩
    refine ⟨_, hq2, ?_⟩
    rw [share_lik_eq H h hq2, h0, sub_zero, H.right _ hq.2]; exact hle
  · rintro ⟨q, hq, hle⟩
    refine ⟨(q.1, ab q.2), ⟨hq.1, H.maps hq.2⟩, ?_⟩
    rw [share_lik_eq H h hq, h0, sub_zero] at hle; exact hle

end Surpyval.LimitedShareSteps

#print axioms Surpyval.LimitedShareSteps.limited_step_iff
#print axioms Surpyval.LimitedShareSteps.limited_share_step_iff
