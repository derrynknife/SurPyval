import SurpyvalProofs.SolvedGompertzEnds

/-!
# The limit of Lemma 2: failure at entry or never

`docs/proofs/solved_gompertz.rst`, the last part of Lemma 2. As the end `-B` goes to minus infinity the ceiling comes down to `R` (`entryOrNever`), or to minus infinity where the rows rule `R` out, if `c` is the last age at which a unit entered that was found failed with nothing known since (`LastEntry`).
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzEnds

open SolvedGompertzRows SolvedGompertzCeiling SolvedManyPeaksRows

/-- `c` is the last entry of the rows of `F`; any age if there are none. -/
def LastEntry (rows : List Row) (c : ℝ) : Prop := (∀ row ∈ rows, AtEntry row → row.l ≤ c) ∧ ((∃ row ∈ rows, AtEntry row) → ∃ row ∈ rows, AtEntry row ∧ row.l = c)

open Classical in
/-- The weight of the rows of `F` that entered at `c`. -/
noncomputable def failedAtEntry (rows : List Row) (c : ℝ) : ℝ := (rows.map fun row => if AtEntry row ∧ row.l = c then row.n else 0).sum

open Classical in
/-- The weight of the rows of `H` that did. -/
noncomputable def ranFrom (rows : List Row) (c : ℝ) : ℝ := (rows.map fun row => if Runs row ∧ row.l = c then row.n else 0).sum

/-- `u log (u / (u + v)) + v log (v / (u + v))` -/
noncomputable def twoShares (u v : ℝ) : ℝ := u * log (u / (u + v)) + v * log (v / (u + v))

/-- Ruled out: some unit is known to have failed later than at its entry, or one still running entered before one found failed. -/
def RuledOut (rows : List Row) : Prop := (∃ row ∈ rows, IsLater row) ∨ ∃ f ∈ rows, ∃ r ∈ rows, AtEntry f ∧ Runs r ∧ r.l < f.l

open Classical in
/-- **The page's** `R`: failure at entry or never. (Without a unit of `F`, or without one still running from the same age, it is 0.) -/
noncomputable def entryOrNever (rows : List Row) (c : ℝ) : EReal := if RuledOut rows then ⊥ else if ∃ row ∈ rows, AtEntry row then ((twoShares (failedAtEntry rows c) (ranFrom rows c) : ℝ) : EReal) else 0

/-! ## Numbers -/

/-- What two shares can have at most. -/
lemma two_shares_most {u v p : ℝ} (hu : 0 < u) (hv : 0 ≤ v) (h0 : 0 < p) (h1 : p < 1) : u * log p + v * log (1 - p) ≤ twoShares u v := by
  have s : 0 < u + v := by linarith
  have a : u * log p ≤ u * log (u / (u + v)) + (p * (u + v) - u) := by
    have k := log_le_sub_one_of_pos (show 0 < p / (u / (u + v)) by positivity)
    rw [log_div h0.ne' (by positivity)] at k
    have := mul_le_mul_of_nonneg_left k hu.le
    have e : u * (p / (u / (u + v)) - 1) = p * (u + v) - u := by field_simp
    linarith
  rcases hv.eq_or_lt with h | hv
  · subst h
    unfold twoShares
    rw [add_zero, div_self hu.ne', log_one]
    have := mul_nonpos_of_nonneg_of_nonpos hu.le (log_nonpos h0.le h1.le); simp; linarith
  have q0 : 0 < 1 - p := by linarith
  have b : v * log (1 - p) ≤ v * log (v / (u + v)) + ((1 - p) * (u + v) - v) := by
    have k := log_le_sub_one_of_pos (show 0 < (1 - p) / (v / (u + v)) by positivity)
    rw [log_div q0.ne' (by positivity)] at k
    have := mul_le_mul_of_nonneg_left k hv.le
    have e : v * ((1 - p) / (v / (u + v)) - 1) = (1 - p) * (u + v) - v := by field_simp
    linarith
  unfold twoShares; linarith

lemma two_shares_continuous {u v : ℝ} (hu : 0 < u) (hv : 0 < v) : ContinuousAt (twoShares u) v := by
  unfold twoShares
  have s : u + v ≠ 0 := by linarith
  have c1 : ContinuousAt (fun v : ℝ => u + v) v := by fun_prop
  have n1 : u / (u + v) ≠ 0 := (div_pos hu (by linarith)).ne'
  have n2 : v / (u + v) ≠ 0 := (div_pos hv (by linarith)).ne'
  have c2 : ContinuousAt (fun v : ℝ => v) v := continuousAt_id
  exact (continuousAt_const.mul ((continuousAt_const.div c1 s).log n1)).add (c2.mul ((c2.div c1 s).log n2))

/-- `u log (1 - e^(-Λ)) - Λ K` is at most `u log (u / K)`. -/
lemma large_factor {u K Λ : ℝ} (hu : 0 < u) (hK : 0 < K) (hΛ : 0 < Λ) : u * log (1 - exp (-Λ)) - Λ * K ≤ u * log (u / K) := by
  have k1 : log (1 - exp (-Λ)) ≤ log Λ := log_le_log (one_sub_exp_pos hΛ) (by linarith [add_one_le_exp (-Λ)])
  have k2 := log_le_sub_one_of_pos (show 0 < Λ * K / u by positivity)
  rw [log_div (by positivity) hu.ne', log_mul hΛ.ne' hK.ne'] at k2
  have k3 := mul_le_mul_of_nonneg_left k2 hu.le
  have e : u * (Λ * K / u - 1) = Λ * K - u := by field_simp
  rw [log_div hu.ne' hK.ne']
  have := mul_le_mul_of_nonneg_left k1 hu.le
  linarith

/-- A sum of functions of which one falls below every number, and the others come below 0. -/
lemma sum_falls {rows : List Row} {F : Row → ℝ → ℝ} (le : ∀ row ∈ rows, ∀ᶠ B in atTop, F row B ≤ 0) {r : Row} (hr : r ∈ rows) (fall : ∀ M, ∀ᶠ B in atTop, F r B ≤ M) (M : ℝ) :
    ∀ᶠ B in atTop, (rows.map fun row => F row B).sum ≤ M := by
  have nonpos : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) → ∀ᶠ B in atTop, (l.map fun row => F row B).sum ≤ 0 := fun l => by
    induction l with
    | nil => intro _; simp
    | cons x l ih =>
      intro hl
      filter_upwards [le x (hl x List.mem_cons_self), ih fun y hy => hl y (List.mem_cons_of_mem _ hy)] with B h1 h2
      rw [List.map_cons, List.sum_cons]; linarith
  have key : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) → r ∈ l → ∀ᶠ B in atTop, (l.map fun row => F row B).sum ≤ M := fun l => by
    induction l with
    | nil => intro _ h; exact absurd h List.not_mem_nil
    | cons x l ih =>
      intro hl hx
      rcases List.mem_cons.mp hx with rfl | hx
      · filter_upwards [fall M, nonpos l fun y hy => hl y (List.mem_cons_of_mem _ hy)] with B h1 h2
        rw [List.map_cons, List.sum_cons]; linarith
      · filter_upwards [le x (hl x List.mem_cons_self), ih (fun y hy => hl y (List.mem_cons_of_mem _ hy)) hx] with B h1 h2
        rw [List.map_cons, List.sum_cons]; linarith
  exact key rows (fun _ h => h) hr

/-! ## The sums -/

lemma later_falls {row : Row} (h : row.Legal) (hI : IsLater row) (M : ℝ) : ∀ᶠ B in atTop, laterBound B row ≤ M := by
  have hn := h.1
  set d := row.aliveAt - row.l with hd
  have d0 : 0 < d := sub_pos.mpr hI.1
  have e0 : row.exact = 1 ∨ row.exact = 0 := by unfold Row.exact; split <;> simp
  -- `B d` beats the log of `B`
  have l1 : Tendsto (fun B : ℝ => B * d) atTop atTop := tendsto_id.atTop_mul_const d0
  have l2 : ∀ᶠ B : ℝ in atTop, log B ≤ B * (d / 2) := by
    have := (isLittleO_log_id_atTop.def (show 0 < d / 2 by positivity))
    filter_upwards [this, eventually_gt_atTop 0] with B h1 h2
    rw [Real.norm_eq_abs, Real.norm_eq_abs, id, abs_of_pos h2] at h1
    linarith [le_abs_self (log B)]
  have l3 : ∀ᶠ B : ℝ in atTop, -log (1 - exp (-(B * d))) ≤ 1 := by
    have c : Tendsto (fun B : ℝ => 1 - exp (-(B * d))) atTop (𝓝 (1 - 0)) := (tendsto_exp_neg_atTop_nhds_zero.comp l1).const_sub 1
    have c' := (c.log (by norm_num)).neg
    rw [sub_zero, log_one, neg_zero] at c'
    exact (c'.eventually (gt_mem_nhds one_pos)).mono fun B h => h.le
  have l4 : ∀ᶠ B : ℝ in atTop, 1 - M / row.n ≤ B * (d / 2) := (tendsto_id.atTop_mul_const (show 0 < d / 2 by positivity)).eventually_ge_atTop _
  filter_upwards [l2, l3, l4, eventually_ge_atTop 1] with B h1 h2 h3 h4
  unfold laterBound
  have lb : row.exact * log B ≤ B * (d / 2) := by
    rcases e0 with e | e <;> rw [e]
    · linarith
    · have : 0 ≤ B * (d / 2) := by positivity
      linarith
  have : -(B * (row.aliveAt - row.l)) - log (1 - exp (-(B * (row.aliveAt - row.l)))) + row.exact * log B ≤ M / row.n := by rw [← hd]; linarith
  have := mul_le_mul_of_nonneg_left this hn.le
  rwa [mul_div_cancel₀ _ hn.ne'] at this

lemma entryRow_nonpos {row : Row} (h : row.Legal) {B c Λ : ℝ} (hB : 0 < B) (hΛ : 0 < Λ) : entryRow B c Λ row ≤ 0 := by
  have hn := h.1
  unfold entryRow
  split_ifs with h1 h2
  · exact mul_nonpos_of_nonneg_of_nonpos hn.le (log_chance_nonpos (mul_pos hΛ (exp_pos _)))
  · have := one_sub_exp_pos (mul_pos hB (sub_pos.mpr h2.1.1))
    have : 0 ≤ Λ * (row.n * (exp (B * (c - row.l)) * (1 - exp (-(B * (row.aliveAt - row.l)))))) := by positivity
    linarith
  · exact le_rfl

lemma entrySum_nonpos {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {B c Λ : ℝ} (hB : 0 < B) (hΛ : 0 < Λ) : entrySum rows B c Λ ≤ 0 := by
  classical
  unfold entrySum
  have := List.sum_le_sum (l := rows) (f := fun row => if IsLater row then 0 else entryRow B c Λ row) (g := fun _ => (0:ℝ)) fun row hr => by
    split_ifs
    exacts [le_rfl, entryRow_nonpos (h row hr) hB hΛ]
  simpa using this

/-- The highest value over the hazard to come. -/
noncomputable def entryBest (rows : List Row) (B c : ℝ) : ℝ := sSup (entrySum rows B c '' Ioi 0)

lemma entryBest_ge {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {B : ℝ} (hB : 0 < B) (c : ℝ) {Λ : ℝ} (hΛ : 0 < Λ) : entrySum rows B c Λ ≤ entryBest rows B c :=
  le_csSup ⟨0, by rintro _ ⟨Λ, hΛ, rfl⟩; exact entrySum_nonpos h hB hΛ⟩ ⟨Λ, hΛ, rfl⟩

lemma entryBest_le {rows : List Row} {B c M : ℝ} (hM : ∀ Λ, 0 < Λ → entrySum rows B c Λ ≤ M) : entryBest rows B c ≤ M :=
  csSup_le ⟨_, 1, mem_Ioi.mpr one_pos, rfl⟩ (by rintro _ ⟨Λ, hΛ, rfl⟩; exact hM Λ hΛ)

/-- The rows of `F` and `H` that entered at `c`, when none of `H` did before and none of `F` after. -/
lemma entrySum_at {rows : List Row} {c : ℝ} (hc : LastEntry rows c) (hno : ∀ row ∈ rows, ¬IsLater row) (hH : ∀ row ∈ rows, Runs row → c ≤ row.l) (B Λ : ℝ) :
    ∃ v', entrySum rows B c Λ = failedAtEntry rows c * log (1 - exp (-Λ)) - Λ * v' ∧ v' = (rows.map fun row => by classical exact if Runs row ∧ row.l = c then row.n * (1 - exp (-(B * (row.aliveAt - row.l)))) else 0).sum := by
  classical
  refine ⟨_, ?_, rfl⟩
  unfold entrySum failedAtEntry
  have key : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) → (l.map fun row => if IsLater row then 0 else entryRow B c Λ row).sum = (l.map fun row => if AtEntry row ∧ row.l = c then row.n else 0).sum * log (1 - exp (-Λ)) -
      Λ * (l.map fun row => if Runs row ∧ row.l = c then row.n * (1 - exp (-(B * (row.aliveAt - row.l)))) else 0).sum := by
    intro l
    induction l with
    | nil => intro _; simp
    | cons x l ih =>
      intro hl
      have hx := hl x List.mem_cons_self
      simp only [List.map_cons, List.sum_cons]
      rw [ih fun y hy => hl y (List.mem_cons_of_mem _ hy), ite_eq_right (hno x hx)]
      have one : entryRow B c Λ x = (if AtEntry x ∧ x.l = c then x.n else 0) * log (1 - exp (-Λ)) - Λ * (if Runs x ∧ x.l = c then x.n * (1 - exp (-(B * (x.aliveAt - x.l)))) else 0) := by
        unfold entryRow
        by_cases ha : AtEntry x
        · have nr : ¬Runs x := fun hr => absurd ha.1 hr.1.ne'
          have hle := hc.1 x hx ha
          by_cases e : x.l = c
          · rw [ite_eq_left ⟨ha, e.ge⟩, ite_eq_left ⟨ha, e⟩, ite_eq_right (fun h => nr h.1), e]; simp
          · rw [ite_eq_right (fun h => e (le_antisymm hle h.2)), ite_eq_right (fun h => nr h.1), ite_eq_right (fun h => e h.2), ite_eq_right (fun h => nr h.1)]; simp
        · by_cases hr : Runs x
          · have hge := hH x hx hr
            by_cases e : x.l = c
            · rw [ite_eq_right (fun h => ha h.1), ite_eq_left ⟨hr, e.le⟩, ite_eq_right (fun h => ha h.1), ite_eq_left ⟨hr, e⟩, e]; simp
            · rw [ite_eq_right (fun h => ha h.1), ite_eq_right (fun h => e (le_antisymm h.2 hge)), ite_eq_right (fun h => ha h.1), ite_eq_right (fun h => e h.2)]; simp
          · rw [ite_eq_right (fun h => ha h.1), ite_eq_right (fun h => hr h.1), ite_eq_right (fun h => ha h.1), ite_eq_right (fun h => hr h.1)]; simp
      rw [one]; ring
  exact key rows fun _ h => h

/-- **Lemma 2, the limit.** With `c` the last entry of `F` the ceiling comes below every number that is above `R`, as `B` grows. -/
theorem fall_limit {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {c : ℝ} (hc : LastEntry rows c) {M : ℝ} (hM : entryOrNever rows c ≤ (M : EReal)) {η : ℝ} (hη : 0 < η) :
    ∀ᶠ B in atTop, laterSum rows B + entryBest rows B c ≤ M + η := by
  classical
  have best0 : ∀ᶠ B : ℝ in atTop, entryBest rows B c ≤ 0 := (eventually_gt_atTop 0).mono fun B hB => entryBest_le fun Λ hΛ => entrySum_nonpos h hB hΛ
  by_cases hL : ∃ row ∈ rows, IsLater row
  · -- a unit known to have failed later than at its entry
    obtain ⟨r, hr, hI⟩ := hL
    have le : ∀ row ∈ rows, ∀ᶠ B : ℝ in atTop, (if IsLater row then laterBound B row else 0) ≤ 0 := fun row hr => by
      by_cases hI : IsLater row
      · simp only [ite_eq_left hI]; exact later_falls (h row hr) hI 0
      · simp only [ite_eq_right hI]; exact Eventually.of_forall fun _ => le_rfl
    have := sum_falls (F := fun row B => if IsLater row then laterBound B row else 0) le hr (fun M => by simp only [ite_eq_left hI]; exact later_falls (h r hr) hI M) M
    filter_upwards [this, best0] with B h1 h2
    unfold laterSum; linarith
  have hno : ∀ row ∈ rows, ¬IsLater row := fun row hr hI => hL ⟨row, hr, hI⟩
  have l0 : ∀ B, laterSum rows B = 0 := fun B => by
    unfold laterSum
    refine List.sum_eq_zero fun x hx => ?_
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
    exact ite_eq_right (hno row hr)
  simp only [l0, zero_add]
  by_cases hF : ∃ row ∈ rows, AtEntry row
  swap
  · -- nobody found failed: the limit is 0
    have : ¬RuledOut rows := by rintro (⟨r, hr, h'⟩ | ⟨f, hf, -, -, h', -⟩); exacts [hno r hr h', hF ⟨f, hf, h'⟩]
    unfold entryOrNever at hM
    rw [ite_eq_right this, ite_eq_right hF] at hM
    have hM : (0:ℝ) ≤ M := by exact_mod_cast hM
    exact best0.mono fun B hB => by linarith
  obtain ⟨f, hf, ff, fl⟩ := hc.2 hF
  have fn := (h f hf).1
  by_cases hH : ∃ row ∈ rows, Runs row ∧ row.l < c
  · -- one still running entered before
    obtain ⟨r, hr, rr, rl⟩ := hH
    have rn := (h r hr).1
    have d0 : 0 < r.aliveAt - r.l := sub_pos.mpr rr.1
    set K : ℝ → ℝ := fun B => r.n * (exp (B * (c - r.l)) * (1 - exp (-(B * (r.aliveAt - r.l))))) with hK
    have Kup : Tendsto K atTop atTop := by
      have t1 : Tendsto (fun B : ℝ => exp (B * (c - r.l))) atTop atTop := tendsto_exp_atTop.comp (tendsto_id.atTop_mul_const (sub_pos.mpr rl))
      have t2 : Tendsto (fun B : ℝ => 1 - exp (-(B * (r.aliveAt - r.l)))) atTop (𝓝 (1 - 0)) := (tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const d0)).const_sub 1
      rw [sub_zero] at t2
      exact (t1.atTop_mul_pos one_pos t2).const_mul_atTop rn
    -- the sum is at most what these two rows add
    have two : ∀ B, 0 < B → ∀ Λ, 0 < Λ → entrySum rows B c Λ ≤ f.n * log (1 - exp (-Λ)) - Λ * K B := fun B hB Λ hΛ => by
      have ef : entryRow B c Λ f = f.n * log (1 - exp (-Λ)) := by unfold entryRow; rw [ite_eq_left ⟨ff, fl.ge⟩, fl]; simp
      have nr : ¬AtEntry r := fun ha => absurd ha.1 rr.1.ne'
      have er : entryRow B c Λ r = -(Λ * K B) := by unfold entryRow; rw [ite_eq_right (fun h => nr h.1), ite_eq_left ⟨rr, rl.le⟩]
      have ne : f ≠ r := fun e => nr (e ▸ ff)
      have pick : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) → ((f ∈ l → r ∈ l → (l.map fun row => if IsLater row then 0 else entryRow B c Λ row).sum ≤ entryRow B c Λ f + entryRow B c Λ r) ∧
          (f ∈ l → (l.map fun row => if IsLater row then 0 else entryRow B c Λ row).sum ≤ entryRow B c Λ f) ∧ (r ∈ l → (l.map fun row => if IsLater row then 0 else entryRow B c Λ row).sum ≤ entryRow B c Λ r) ∧
          (l.map fun row => if IsLater row then 0 else entryRow B c Λ row).sum ≤ 0) := by
        intro l
        induction l with
        | nil => intro _; simp
        | cons x l ih =>
          intro hl
          have hx := hl x List.mem_cons_self
          obtain ⟨i1, i2, i3, i4⟩ := ih fun y hy => hl y (List.mem_cons_of_mem _ hy)
          have x0 := entryRow_nonpos (h x hx) hB hΛ (c := c)
          simp only [List.map_cons, List.sum_cons, ite_eq_right (hno x hx)]
          refine ⟨fun h1 h2 => ?_, fun h1 => ?_, fun h2 => ?_, by linarith⟩
          · rcases List.mem_cons.mp h1 with e1 | k1 <;> rcases List.mem_cons.mp h2 with e2 | k2
            · exact absurd (e1.trans e2.symm) ne
            · rw [← e1]; linarith [i3 k2]
            · rw [← e2]; linarith [i2 k1]
            · linarith [i1 k1 k2]
          · rcases List.mem_cons.mp h1 with e1 | h1
            · subst e1; linarith
            · linarith [i2 h1]
          · rcases List.mem_cons.mp h2 with e2 | h2
            · subst e2; linarith
            · linarith [i3 h2]
      have := (pick rows fun _ h => h).1 hf hr
      rw [ef, er] at this
      unfold entrySum; linarith
    have lim : Tendsto (fun B => f.n * log (f.n / K B)) atTop atBot := by
      have t1 : Tendsto (fun B => f.n / K B) atTop (𝓝[>] 0) := tendsto_nhdsWithin_iff.mpr ⟨tendsto_const_nhds.div_atTop Kup, (Kup.eventually_gt_atTop 0).mono fun B hB => div_pos fn hB⟩
      exact (tendsto_log_nhdsGT_zero.comp t1).const_mul_atBot fn
    filter_upwards [lim.eventually_le_atBot M, Kup.eventually_gt_atTop 0, eventually_gt_atTop 0] with B h1 h2 h3
    have := entryBest_le (rows := rows) (B := B) (c := c) fun Λ hΛ => (two B h3 Λ hΛ).trans (large_factor fn h2 hΛ)
    linarith
  · -- all at `c` or later
    have hH' : ∀ row ∈ rows, Runs row → c ≤ row.l := fun row hr rr => not_lt.mp fun hl => hH ⟨row, hr, rr, hl⟩
    have nR : ¬RuledOut rows := by
      rintro (⟨r, hr, h'⟩ | ⟨g, hg, r, hr, gg, rr, hlt⟩)
      · exact hno r hr h'
      · exact absurd ((hH' r hr rr).trans_lt hlt) (not_lt.mpr (hc.1 g hg gg))
    unfold entryOrNever at hM
    rw [ite_eq_right nR, ite_eq_left hF, EReal.coe_le_coe_iff] at hM
    set u := failedAtEntry rows c with hu
    set v := ranFrom rows c with hv
    have u0 : 0 < u := by
      have k : (if AtEntry f ∧ f.l = c then f.n else 0) ≤ u := by
        rw [hu]; unfold failedAtEntry
        refine List.single_le_sum (fun x hx => ?_) _ (List.mem_map_of_mem hf)
        obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hx
        split_ifs; exacts [(h r hr).1.le, le_rfl]
      rw [ite_eq_left ⟨ff, fl⟩] at k; linarith
    set w : ℝ → ℝ := fun B => (rows.map fun row => if Runs row ∧ row.l = c then row.n * (1 - exp (-(B * (row.aliveAt - row.l)))) else 0).sum with hw
    have w0 : ∀ B, 0 < B → 0 ≤ w B := fun B hB => List.sum_nonneg fun x hx => by
      obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hx
      split_ifs with h1
      exacts [mul_nonneg (h r hr).1.le (one_sub_exp_pos (mul_pos hB (sub_pos.mpr h1.1.1))).le, le_rfl]
    have wlim : Tendsto w atTop (𝓝 v) := by
      rw [hw, hv]; unfold ranFrom
      have : ∀ l : List Row, Tendsto (fun B : ℝ => (l.map fun row => if Runs row ∧ row.l = c then row.n * (1 - exp (-(B * (row.aliveAt - row.l)))) else 0).sum) atTop (𝓝 (l.map fun row => if Runs row ∧ row.l = c then row.n else 0).sum) := fun l => by
        induction l with
        | nil => simp
        | cons x l ih =>
          simp only [List.map_cons, List.sum_cons]
          refine Tendsto.add ?_ ih
          split_ifs with h1
          · have t : Tendsto (fun B : ℝ => 1 - exp (-(B * (x.aliveAt - x.l)))) atTop (𝓝 (1 - 0)) := (tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (sub_pos.mpr h1.1.1))).const_sub 1
            have := t.const_mul x.n
            rwa [sub_zero, mul_one] at this
          · exact tendsto_const_nhds
      exact this rows
    have most : ∀ B, 0 < B → entryBest rows B c ≤ twoShares u (w B) := fun B hB => entryBest_le fun Λ hΛ => by
      obtain ⟨v', e, hv'⟩ := entrySum_at hc hno hH' B Λ
      have hv' : v' = w B := by rw [hv', hw]
      rw [e, hv']
      have p := one_sub_exp_pos hΛ
      have := two_shares_most u0 (w0 B hB) p (by linarith [exp_pos (-Λ)])
      rw [sub_sub_cancel, log_exp] at this
      linarith
    have v0 : 0 ≤ v := by rw [hv]; unfold ranFrom; exact List.sum_nonneg fun x hx => by
                            obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hx
                            split_ifs; exacts [(h r hr).1.le, le_rfl]
    rcases v0.eq_or_lt with e | v0
    · -- no unit still running from there
      have : ∀ B : ℝ, 0 < B → w B ≤ v := fun B hB => by
        rw [hw, hv]; unfold ranFrom
        refine List.sum_le_sum fun x hx => ?_
        split_ifs
        · exact mul_le_of_le_one_right (h x hx).1.le (by linarith [exp_pos (-(B * (x.aliveAt - x.l)))])
        · exact le_rfl
      filter_upwards [eventually_gt_atTop 0] with B hB
      have : w B = v := le_antisymm (this B hB) (e ▸ w0 B hB)
      have := most B hB
      rw [‹w B = v›] at this; linarith
    · have := ((two_shares_continuous u0 v0).tendsto.comp wlim).eventually (gt_mem_nhds (show twoShares u v < twoShares u v + η by linarith))
      filter_upwards [this, eventually_gt_atTop 0] with B h1 h2
      have h1 : twoShares u (w B) < twoShares u v + η := h1
      linarith [most B h2]

end Surpyval.SolvedGompertzEnds

#print axioms Surpyval.SolvedGompertzEnds.two_shares_most
#print axioms Surpyval.SolvedGompertzEnds.fall_limit
