import SurpyvalProofs.FirstPageMembers

/-!
# A limited share that can fail: the data, the likelihood, and Theorem 1

`docs/proofs/limited_share.rst` (`lfp=True` in SurPyval). A unit can fail with the chance `p`, `0 < p ≤ 1`, and then fails by the age `x` with the chance `F(x)` of a family; otherwise it never fails.

* `shareLik F f units (p, θ)` is the log-likelihood in the family's own parameters: a unit still running at `x` has `1 - p F(x)`, and every other row that of the family times `p`. This is the part to compare with the package.
* `limLik L D (p, (a, b))` is that of the page for a law of the line at `b y - a` (`Law`, `FirstPageLaw.lean`): `n_F log p + C + Σ n_j log(1 - p Φ(b c_j - a))`, `C` the log-likelihood of the failed rows alone (`ell`, `FirstPageRows.lean`).
* `share_lik_eq` says that the second is the first, but for a number that no parameter changes.

Theorem 1 is then proven for each of the families of `FirstPageMembers.lean`, the seven of the page among them.
-/

open Real Set Filter Topology

namespace Surpyval.LimitedShareRows

open FirstPageLaw FirstPageRows FirstPageExists FirstPageFamilies FirstPageMembers

/-! ## The data of the page -/

/-- The failed rows, and for each unit still running its time and weight. -/
structure ShareData where
  failed : List TimeRow
  running : List (ℝ × ℝ)

/-- A failed row: an exact failure, or a range with a finite end. -/
def FailedRow (row : TimeRow) : Prop := row.Legal ∧ match row.seen with
  | .at _ => True
  | .within _ r => r ≠ ⊤

/-- The rows of the page. -/
def ShareData.Legal (D : ShareData) : Prop := (∀ row ∈ D.failed, FailedRow row) ∧ ∀ c ∈ D.running, 0 < c.2

/-- `n_F`. -/
noncomputable def nF (D : ShareData) : ℝ := (D.failed.map TimeRow.n).sum

variable (L : Law)

/-- What the running units add at the shares failed `G`. -/
noncomputable def runLik (D : ShareData) (G : ℝ → ℝ) : ℝ := (D.running.map fun c => c.2 * log (1 - G c.1)).sum

/-- The log-likelihood of the page, at `(p, (a, b))`. -/
noncomputable def limLik (D : ShareData) (q : ℝ × (ℝ × ℝ)) : ℝ :=
  nF D * log q.1 + ell L D.failed q.2 + runLik D fun c => q.1 * L.F (q.2.2 * c - q.2.1)

/-- The members: `0 < p ≤ 1` and `b > 0`. -/
def members : Set (ℝ × (ℝ × ℝ)) := Ioc 0 1 ×ˢ half

lemma nF_nonneg {D : ShareData} (hD : D.Legal) : 0 ≤ nF D := List.sum_nonneg fun x hx => by
  obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
  exact (hD.1 row hr).1.1.le

lemma share_lt {p : ℝ} (hp : p ∈ Ioc (0 : ℝ) 1) (w : ℝ) : 0 < p * L.F w ∧ p * L.F w < 1 := by
  have h1 := L.F_pos w
  have h2 := L.F_lt_one w
  exact ⟨mul_pos hp.1 h1, by nlinarith [hp.1, hp.2]⟩

lemma list_sum_nonpos {l : List ℝ} (h : ∀ x ∈ l, x ≤ 0) : l.sum ≤ 0 := by
  induction l with
  | nil => simp
  | cons x l ih =>
    rw [List.sum_cons]
    linarith [h x List.mem_cons_self, ih fun y hy => h y (List.mem_cons_of_mem _ hy)]

/-- No running row adds more than 0. -/
lemma runLik_le {D : ShareData} (hD : D.Legal) {G : ℝ → ℝ} (hG : ∀ c, 0 ≤ G c ∧ G c ≤ 1) : runLik D G ≤ 0 := by
  refine list_sum_nonpos fun x hx => ?_
  obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hx
  exact mul_nonpos_of_nonneg_of_nonpos (hD.2 c hc).le (log_nonpos (by linarith [(hG c.1).2]) (by linarith [(hG c.1).1]))

lemma continuous_runLik {D : ShareData} : ContinuousOn (fun q : ℝ × (ℝ × ℝ) => runLik D fun c => q.1 * L.F (q.2.2 * c - q.2.1)) members := by
  unfold runLik
  induction D.running with
  | nil => simpa using continuousOn_const
  | cons c l ih =>
    simp only [List.map_cons, List.sum_cons]
    refine ContinuousOn.add (continuousOn_const.mul (ContinuousOn.log ?_ fun q hq => ?_)) ih
    · exact (continuous_const.sub (continuous_fst.mul (L.continuous_F.comp (by fun_prop : Continuous fun q : ℝ × (ℝ × ℝ) => q.2.2 * c.1 - q.2.1)))).continuousOn
    · have := (share_lt L hq.1 (q.2.2 * c.1 - q.2.1)).2; linarith

lemma continuousOn_limLik {D : ShareData} (hD : D.Legal) : ContinuousOn (limLik L D) members := by
  refine ContinuousOn.add (ContinuousOn.add (continuousOn_const.mul (continuous_fst.continuousOn.log fun q hq => ne_of_gt hq.1.1)) ?_) (continuous_runLik L)
  exact (continuousOn_ell L fun row hr => (hD.1 row hr).1).comp continuous_snd.continuousOn fun q hq => hq.2

/-! ## Theorem 1 -/

/-- If the levels of `C` are closed and bounded sets of `b > 0`, there is a highest point: the first half of the proof of Theorem 1, which uses nothing else of the family. -/
lemma best_of_levels {X : Type*} [TopologicalSpace X] {S : Set X} {C : X → ℝ} {R : ℝ × X → ℝ} {n : ℝ} (hn : 0 < n) (hne : S.Nonempty) (hC : ContinuousOn C S) (hlev : ∀ c, IsCompact {x ∈ S | c ≤ C x}) (hR : ContinuousOn R (Ioc 0 1 ×ˢ S)) (hR0 : ∀ q ∈ Ioc 0 1 ×ˢ S, R q ≤ 0) :
    ∃ q ∈ Ioc (0 : ℝ) 1 ×ˢ S, ∀ q' ∈ Ioc (0 : ℝ) 1 ×ˢ S, n * log q'.1 + C q'.2 + R q' ≤ n * log q.1 + C q.2 + R q := by
  obtain ⟨x0, hx0⟩ := hne
  -- the highest value of `C`
  obtain ⟨xs, hxs, hmax⟩ := (hlev (C x0)).exists_isMaxOn ⟨x0, hx0, le_rfl⟩ (hC.mono fun x hx => hx.1)
  have hCs : ∀ x ∈ S, C x ≤ C xs := fun x hx => by
    by_cases h : C x0 ≤ C x
    · exact hmax ⟨hx, h⟩
    · exact (not_le.mp h).le.trans hxs.2
  set ℓ : ℝ × X → ℝ := fun q => n * log q.1 + C q.2 + R q with hℓ
  set q0 : ℝ × X := (1, x0) with hq0
  have hq0m : q0 ∈ Ioc (0 : ℝ) 1 ×ˢ S := ⟨⟨one_pos, le_rfl⟩, hx0⟩
  -- the members as high as the one in hand have `C` and `p` no lower than some number
  set Lv := ℓ q0 with hLv
  set p0 := exp ((Lv - C xs) / n) with hp0
  have hin : ∀ q ∈ Ioc (0 : ℝ) 1 ×ˢ S, Lv ≤ ℓ q → q ∈ Icc p0 1 ×ˢ {x ∈ S | Lv ≤ C x} := by
    intro q hq hle
    have h1 : log q.1 ≤ 0 := log_nonpos hq.1.1.le hq.1.2
    have h2 := hR0 q hq
    have h3 := hCs q.2 hq.2
    have h4 : n * log q.1 ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hn.le h1
    have h5 : ℓ q = n * log q.1 + C q.2 + R q := rfl
    refine ⟨⟨?_, hq.1.2⟩, hq.2, by linarith⟩
    rw [hp0, ← le_log_iff_exp_le hq.1.1, div_le_iff₀ hn]
    linarith
  have hK : IsCompact (Icc p0 1 ×ˢ {x ∈ S | Lv ≤ C x}) := isCompact_Icc.prod (hlev Lv)
  have hsub : Icc p0 1 ×ˢ {x ∈ S | Lv ≤ C x} ⊆ Ioc (0 : ℝ) 1 ×ˢ S := fun q hq => ⟨⟨(exp_pos _).trans_le hq.1.1, hq.1.2⟩, hq.2.1⟩
  have hcont : ContinuousOn ℓ (Icc p0 1 ×ˢ {x ∈ S | Lv ≤ C x}) := by
    refine ContinuousOn.add (ContinuousOn.add (continuousOn_const.mul (continuous_fst.continuousOn.log fun q hq => ne_of_gt (hsub hq).1.1)) ?_) (hR.mono hsub)
    exact hC.comp continuous_snd.continuousOn fun q hq => (hsub hq).2
  obtain ⟨q, hq, hqm⟩ := hK.exists_isMaxOn ⟨q0, hin q0 hq0m le_rfl⟩ hcont
  refine ⟨q, hsub hq, fun q' hq' => ?_⟩
  by_cases h : Lv ≤ ℓ q'
  · exact hqm (hin q' hq' h)
  · exact (not_le.mp h).le.trans (hqm (hin q0 hq0m le_rfl))

/-- **Theorem 1** of limited_share.rst, that there is one, in `(p, a, b)`: some failed row is an exact failure or a range with two finite ends, and no one time explains every failed row. -/
theorem limited_exists {D : ShareData} (hD : D.Legal) (hb : ∃ row ∈ D.failed, row.Bounded) (hn : ¬∃ t : ℝ, ∀ row ∈ D.failed, row.Explained t) :
    ∃ q ∈ members, ∀ q' ∈ members, limLik L D q' ≤ limLik L D q := by
  have hl : ∀ row ∈ D.failed, row.Legal := fun row hr => (hD.1 row hr).1
  have hpos : 0 < nF D := by
    obtain ⟨row, hr, -⟩ := hb
    refine lt_of_lt_of_le (hl row hr).1 (List.single_le_sum (fun x hx => ?_) _ (List.mem_map_of_mem hr))
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hx; exact (hl r hr).1.le
  exact best_of_levels hpos ⟨(0, 1), show (0 : ℝ) < 1 from one_pos⟩ (continuousOn_ell L hl) (first_level_compact (L := L) hl hb hn) (continuous_runLik L) fun q hq => runLik_le hD fun c => ⟨(share_lt L hq.1 _).1.le, (share_lt L hq.1 _).2.le⟩

/-- **Theorem 1** of limited_share.rst, that there is none, in `(p, a, b)`: some failed row is an exact failure, and one time explains every failed row. The log-likelihood has no upper limit then. -/
theorem limited_none {D : ShareData} (hD : D.Legal) (he : ∃ row ∈ D.failed, row.Exact) {t : ℝ} (ht : ∀ row ∈ D.failed, row.Explained t) (M : ℝ) : ∃ q ∈ members, M < limLik L D q := by
  have hl : ∀ row ∈ D.failed, row.Legal := fun row hr => (hD.1 row hr).1
  -- from `(0, 1)` to `(s t, 1 + s)`, `p` held at a half
  have grow : ∀ rows : List TimeRow, (∀ row ∈ rows, row.Legal ∧ row.Explained t) → (∃ row ∈ rows, row.Exact) → ∃ n : ℝ, 0 < n ∧ ∀ s : ℝ, 0 < s → ell L rows (0, 1) + n * log (1 + s) ≤ ell L rows (s * t, 1 + s) := by
    intro rows h hex
    induction rows with
    | nil => obtain ⟨_, h, _⟩ := hex; simp at h
    | cons row rows ih =>
      have mono : ∀ rs : List TimeRow, (∀ r ∈ rs, r.Legal ∧ r.Explained t) → ∀ s : ℝ, 0 < s → ell L rs (0, 1) ≤ ell L rs (s * t, 1 + s) := by
        intro rs hrs s hs
        refine List.sum_le_sum fun r hr => ?_
        have := (step_value L (hrs r hr).1 (hrs r hr).2 (p := (0, 1)) (show (0 : ℝ) < 1 from one_pos) hs).1
        simpa using this
      have hcons : ∀ q, ell L (row :: rows) q = row.value L q.1 q.2 + ell L rows q := fun q => by simp [ell]
      by_cases hr : row.Exact
      · obtain ⟨y, hy⟩ := hr
        have hlr := h row List.mem_cons_self
        refine ⟨row.n, hlr.1.1, fun s hs => ?_⟩
        have h1 := mono rows (fun r hr => h r (List.mem_cons_of_mem _ hr)) s hs
        rw [hcons, hcons]
        have hyt : y = t := by have := hlr.2; unfold TimeRow.Explained at this; rw [hy] at this; exact this
        have h2 : row.value L (s * t) (1 + s) = row.value L 0 1 + row.n * log (1 + s) := by
          unfold TimeRow.value; rw [hy, hyt]
          simp only
          rw [show (1 + s) * t - s * t = 1 * t - 0 by ring, log_one]; ring
        rw [h2]; linarith
      · obtain ⟨r, hr', hre⟩ := hex
        have hr' : r ∈ rows := (List.mem_cons.mp hr').resolve_left fun e => hr (e ▸ hre)
        obtain ⟨n, hn, h1⟩ := ih (fun r hr => h r (List.mem_cons_of_mem _ hr)) ⟨r, hr', hre⟩
        refine ⟨n, hn, fun s hs => ?_⟩
        have hlr := h row List.mem_cons_self
        have h2 := (step_value L hlr.1 hlr.2 (p := (0, 1)) (show (0 : ℝ) < 1 from one_pos) hs).1
        simp only [zero_add] at h2
        rw [hcons, hcons]; linarith [h1 s hs]
  obtain ⟨n, hn, hgrow⟩ := grow D.failed (fun row hr => ⟨hl row hr, ht row hr⟩) he
  -- the running units add at least a number
  have hrun : ∀ q ∈ members, q.1 = 1 / 2 → (D.running.map fun c => c.2 * log (1 / 2)).sum ≤ runLik D fun c => q.1 * L.F (q.2.2 * c - q.2.1) := by
    intro q hq hq1
    refine List.sum_le_sum fun c hc => mul_le_mul_of_nonneg_left (log_le_log (by norm_num) ?_) (hD.2 c hc).le
    rw [hq1]; have := L.F_lt_one (q.2.2 * c.1 - q.2.1); linarith
  set B := nF D * log (1 / 2) + ell L D.failed (0, 1) + (D.running.map fun c => c.2 * log (1 / 2)).sum with hB
  obtain ⟨s, hs0, hs⟩ : ∃ s : ℝ, 0 < s ∧ M < B + n * log (1 + s) := by
    have h1 : Tendsto (fun s : ℝ => B + n * log (1 + s)) atTop atTop :=
      tendsto_atTop_add_const_left _ B ((tendsto_log_atTop.comp (tendsto_atTop_add_const_left _ 1 tendsto_id)).const_mul_atTop hn)
    obtain ⟨s, h2, h3⟩ := ((h1.eventually_gt_atTop M).and (eventually_gt_atTop 0)).exists
    exact ⟨s, h3, h2⟩
  have hm : ((1 / 2 : ℝ), ((s * t, 1 + s) : ℝ × ℝ)) ∈ members := ⟨⟨by norm_num, by norm_num⟩, show 0 < 1 + s by linarith⟩
  refine ⟨_, hm, hs.trans_le ?_⟩
  have := hgrow s hs0
  have := hrun _ hm rfl
  unfold limLik
  simp only at this ⊢
  linarith

/-! ## The families, in their own parameters -/

/-- The log-likelihood with a limited share: a unit still running at `x` has `1 - p F(x)`, every other row that of the family times `p`. The parameters are `(p, θ)`. -/
noncomputable def shareLik (F f : ℝ × ℝ → ℝ → ℝ) (units : List Units) (q : ℝ × (ℝ × ℝ)) : ℝ :=
  (units.map fun u => u.n * log (match u.seen with
    | .running x => 1 - q.1 * F q.2 x
    | s => q.1 * LS.seenChance (F q.2) (f q.2) s)).sum

/-- A unit known to have failed. -/
def IsFailed (u : Units) : Prop := ∀ x, u.seen ≠ .running x

open Classical in
/-- The rows of the units known to have failed. -/
noncomputable def failedUnits (units : List Units) : List Units := units.filter fun u => IsFailed u

/-- The time and the weight of a unit still running; none for a failed one, and none for one running at age 0 for a law of the log, which says nothing. -/
noncomputable def runTime (k : Clock) (u : Units) : Option (ℝ × ℝ) := match u.seen with
  | .running x => if k = .log ∧ x = 0 then none else some (k.at x, u.n)
  | _ => none

/-- The data of the page. -/
noncomputable def shareData (k : Clock) (units : List Units) : ShareData := ⟨(failedUnits units).map (Units.row k), units.filterMap (runTime k)⟩

section
variable {L} {k : Clock} {S : Set (ℝ × ℝ)} {ab back : ℝ × ℝ → ℝ × ℝ} {F f : ℝ × ℝ → ℝ → ℝ} {units : List Units}

lemma failedUnits_sub {u : Units} (h : u ∈ failedUnits units) : u ∈ units ∧ IsFailed u := by simpa [failedUnits] using h

lemma failed_not_empty {u : Units} (h : IsFailed u) : ¬u.Empty k := fun e => h 0 e.2

lemma shareData_legal (h : ∀ u ∈ units, u.Legal k) : (shareData k units).Legal := by
  constructor
  · intro row hr
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hr
    obtain ⟨hu, hf⟩ := failedUnits_sub hu
    have hl := h u hu
    refine ⟨row_legal hl (failed_not_empty hf), ?_⟩
    obtain ⟨seen, n⟩ := u
    obtain ⟨-, hl⟩ := hl
    cases seen with
    | failedAt x => trivial
    | running x => exact absurd rfl (hf x)
    | failedBy x => cases k <;> simp only [Units.row, Clock.time] <;> [exact EReal.coe_ne_top _; (split_ifs <;> simp)]
    | failedBetween x y => cases k <;> simp only [Units.row, Clock.time] <;> [exact EReal.coe_ne_top _; (split_ifs <;> simp)]
  · intro c hc
    obtain ⟨u, hu, e⟩ := List.mem_filterMap.mp hc
    have hl := (h u hu).1
    obtain ⟨seen, n⟩ := u
    cases seen <;> simp only [runTime] at e <;> try cases e
    split_ifs at e
    cases e; exact hl

/-- The chance of what is known of a failed unit is above 0. -/
lemma failed_chance_pos (H : Family L k S ab back F f) {u : Units} (hl : u.Legal k) (hf : IsFailed u) {θ : ℝ × ℝ} (hθ : θ ∈ S) : 0 < LS.seenChance (F θ) (f θ) u.seen := by
  have hb : 0 < (ab θ).2 := H.maps hθ
  have hF := H.dist θ hθ
  obtain ⟨seen, n⟩ := u
  obtain ⟨-, hl⟩ := hl
  cases seen with
  | running x => exact absurd rfl (hf x)
  | failedAt x =>
    have hx : k.Ok x := by cases k <;> [trivial; exact hl]
    change 0 < f θ x
    rw [H.dens θ hθ x hx]
    refine mul_pos (mul_pos hb (L.φ_pos _)) ?_
    split_ifs with e
    · subst e; exact one_div_pos.mpr hx
    · exact one_pos
  | failedBy x =>
    have hx : k.Ok x := by cases k <;> [trivial; exact hl]
    change 0 < F θ x
    rw [hF x hx]; exact L.F_pos _
  | failedBetween x y =>
    change 0 < F θ y - F θ x
    have mono : ∀ x y, k.Ok x → k.Ok y → k.at x < k.at y → 0 < F θ y - F θ x := fun x y hx hy h => by
      rw [hF x hx, hF y hy]
      exact sub_pos.mpr (L.F_mono (by nlinarith))
    cases k with
    | age => exact mono x y trivial trivial hl
    | log =>
      obtain ⟨h0, h1⟩ := hl
      rcases h0.eq_or_lt with rfl | h0
      · rw [H.dist_zero rfl θ hθ, hF y h1, sub_zero]; exact L.F_pos _
      · exact mono x y h0 (h0.trans h1) (log_lt_log h0 h1)

/-- **The log-likelihood is that of the page** at `(p, (a, b))`, less a number that no parameter changes. -/
theorem share_lik_eq (H : Family L k S ab back F f) (h : ∀ u ∈ units, u.Legal k) {q : ℝ × (ℝ × ℝ)} (hq : q ∈ Ioc 0 1 ×ˢ S) :
    shareLik F f units q = limLik L (shareData k units) (q.1, ab q.2) - (units.map (Units.extra k)).sum := by
  classical
  obtain ⟨p, θ⟩ := q
  obtain ⟨⟨hp, hp1⟩, hθ⟩ := hq
  simp only at hp hp1 hθ
  induction units with
  | nil => simp [shareLik, limLik, shareData, failedUnits, nF, ell, runLik]
  | cons u units ih =>
    have ih := ih fun v hv => h v (List.mem_cons_of_mem _ hv)
    have hl := h u List.mem_cons_self
    obtain ⟨v1, v2⟩ := unit_value H hl hθ
    have e0 : shareLik F f (u :: units) (p, θ) = u.n * log (match u.seen with
        | .running x => 1 - p * F θ x
        | s => p * LS.seenChance (F θ) (f θ) s) + shareLik F f units (p, θ) := by simp [shareLik]
    rw [e0, ih, List.map_cons, List.sum_cons]
    by_cases hf : IsFailed u
    · -- a failed row
      have e1 : failedUnits (u :: units) = u :: failedUnits units := by unfold failedUnits; rw [List.filter_cons_of_pos (by simpa using hf)]
      have e2 : runTime k u = none := by
        obtain ⟨seen, n⟩ := u
        cases seen <;> first | rfl | exact absurd rfl (hf _)
      have e3 : limLik L (shareData k (u :: units)) (p, ab θ) = limLik L (shareData k units) (p, ab θ) + u.n * log p + (u.row k).value L (ab θ).1 (ab θ).2 := by
        simp only [limLik, shareData, e1, List.filterMap_cons, e2, nF, ell, runLik, List.map_cons, List.sum_cons]
        have : (Units.row k u).n = u.n := rfl
        rw [this]; ring
      have hpos : 0 < LS.seenChance (F θ) (f θ) u.seen := failed_chance_pos H hl hf hθ
      have e4 : (match u.seen with
        | .running x => 1 - p * F θ x
        | s => p * LS.seenChance (F θ) (f θ) s) = p * LS.seenChance (F θ) (f θ) u.seen := by
        obtain ⟨seen, n⟩ := u
        cases seen <;> first | rfl | exact absurd rfl (hf _)
      rw [e4, e3, log_mul hp.ne' hpos.ne', mul_add, v1]; ring
    · -- a unit still running
      obtain ⟨x, hx⟩ : ∃ x, u.seen = .running x := by simpa [IsFailed] using hf
      have e1 : failedUnits (u :: units) = failedUnits units := by unfold failedUnits; rw [List.filter_cons_of_neg (by simpa using hf)]
      have e5 : Units.extra k u = 0 := by unfold Units.extra; rw [hx]; cases k <;> rfl
      rw [hx, e5]
      by_cases h0 : k = .log ∧ x = 0
      · have e2 : runTime k u = none := by unfold runTime; rw [hx]; simp [h0]
        have hF0 : F θ x = 0 := by rw [h0.2]; exact H.dist_zero h0.1 θ hθ
        simp only [limLik, shareData, e1, List.filterMap_cons, e2, hF0]; simp
      · have e2 : runTime k u = some (k.at x, u.n) := by unfold runTime; rw [hx]; simp only [h0, ite_false]
        have hok : k.Ok x := by
          have hl2 := hl.2; rw [hx] at hl2
          cases k with
          | age => trivial
          | log => exact lt_of_le_of_ne hl2 fun e => h0 ⟨rfl, e.symm⟩
        simp only [limLik, shareData, e1, List.filterMap_cons, e2, runLik, nF, List.map_cons, List.sum_cons]
        rw [H.dist θ hθ x hok]; ring
/-- The best answers go over. -/
lemma share_best_iff_page (H : Family L k S ab back F f) (h : ∀ u ∈ units, u.Legal k) :
    (∃ q ∈ Ioc 0 1 ×ˢ S, ∀ q' ∈ Ioc 0 1 ×ˢ S, shareLik F f units q' ≤ shareLik F f units q) ↔ ∃ q ∈ members, ∀ q' ∈ members, limLik L (shareData k units) q' ≤ limLik L (shareData k units) q := by
  constructor
  · rintro ⟨q, hq, ht⟩
    refine ⟨(q.1, ab q.2), ⟨hq.1, H.maps hq.2⟩, fun q' hq' => ?_⟩
    have hq'' : (q'.1, back q'.2) ∈ Ioc 0 1 ×ˢ S := ⟨hq'.1, H.maps' hq'.2⟩
    have := ht _ hq''
    rw [share_lik_eq H h hq'', share_lik_eq H h hq, H.right _ hq'.2] at this; linarith
  · rintro ⟨q, hq, ht⟩
    have hq2 : (q.1, back q.2) ∈ Ioc 0 1 ×ˢ S := ⟨hq.1, H.maps' hq.2⟩
    refine ⟨(q.1, back q.2), hq2, fun q' hq' => ?_⟩
    have := ht (q'.1, ab q'.2) ⟨hq'.1, H.maps hq'.2⟩
    rw [share_lik_eq H h hq', share_lik_eq H h hq2, H.right _ hq.2]; linarith

lemma rows_of_failed : rowsOf k (failedUnits units) = (failedUnits units).map (Units.row k) := by
  classical
  unfold rowsOf
  rw [List.filter_eq_self.mpr fun u hu => by simpa using failed_not_empty (failedUnits_sub hu).2]

/-- **Theorem 1** of limited_share.rst, for every family of `FirstPageMembers.lean`: the Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV (and the Weibull behind a DiscreteWeibull). Some unit failed at a known age. Then there is a best answer `(p, θ)`, `0 < p ≤ 1`, exactly if no one age explains every failed row. -/
theorem limited_share_best_iff (H : Family L k S ab back F f) (h : ∀ u ∈ units, u.Legal k) (he : ∃ u ∈ units, ∃ x, u.seen = .failedAt x) :
    (∃ q ∈ Ioc 0 1 ×ˢ S, ∀ q' ∈ Ioc 0 1 ×ˢ S, shareLik F f units q' ≤ shareLik F f units q) ↔ ¬OneAge k (failedUnits units) := by
  classical
  have hf : ∀ u ∈ failedUnits units, u.Legal k := fun u hu => h u (failedUnits_sub hu).1
  rw [share_best_iff_page H h, explained_iff hf, rows_of_failed]
  obtain ⟨u, hu, x, hx⟩ := he
  have huf : u ∈ failedUnits units := by
    unfold failedUnits
    exact List.mem_filter.mpr ⟨hu, by simp [IsFailed, hx]⟩
  have hex : ∃ row ∈ (shareData k units).failed, row.Exact := ⟨u.row k, List.mem_map_of_mem huf, k.at x, by unfold Units.row; rw [hx]⟩
  have hD := shareData_legal h
  constructor
  · rintro ⟨q, hq, ht⟩ ⟨t, hall⟩
    obtain ⟨q', hq', hlt⟩ := limited_none L hD hex (t := t) hall (limLik L (shareData k units) q)
    exact absurd (ht q' hq') (not_le.mpr hlt)
  · intro hn
    obtain ⟨row, hr, y, hy⟩ := hex
    exact limited_exists L hD ⟨row, hr, by unfold TimeRow.Bounded; rw [hy]; trivial⟩ hn

/-- **Theorem 1** of limited_share.rst, its last sentence: some failed row is a range with two finite ends (for a law of the log one that starts after age 0). There is a best answer if no one age explains every failed row. -/
theorem limited_share_exists (H : Family L k S ab back F f) (h : ∀ u ∈ units, u.Legal k) (he : ∃ u ∈ units, u.TwoEnds k) (hn : ¬OneAge k (failedUnits units)) :
    ∃ q ∈ Ioc 0 1 ×ˢ S, ∀ q' ∈ Ioc 0 1 ×ˢ S, shareLik F f units q' ≤ shareLik F f units q := by
  classical
  have hf : ∀ u ∈ failedUnits units, u.Legal k := fun u hu => h u (failedUnits_sub hu).1
  rw [explained_iff hf, rows_of_failed] at hn
  rw [share_best_iff_page H h]
  obtain ⟨u, hu, hx⟩ := he
  have huf : u ∈ failedUnits units := by
    unfold failedUnits
    refine List.mem_filter.mpr ⟨hu, ?_⟩
    simp only [decide_eq_true_eq]
    intro x e; unfold Units.TwoEnds at hx; rw [e] at hx; cases k <;> exact hx
  obtain ⟨row, hr, hb⟩ := bounded_of_twoEnds hf ⟨u, huf, hx⟩
  rw [rows_of_failed] at hr
  exact limited_exists L (shareData_legal h) ⟨row, hr, hb⟩ hn
end

end Surpyval.LimitedShareRows

#print axioms Surpyval.LimitedShareRows.share_lik_eq
#print axioms Surpyval.LimitedShareRows.limited_none
#print axioms Surpyval.LimitedShareRows.limited_share_best_iff
#print axioms Surpyval.LimitedShareRows.limited_share_exists
