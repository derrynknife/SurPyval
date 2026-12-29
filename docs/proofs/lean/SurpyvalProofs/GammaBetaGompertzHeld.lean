import SurpyvalProofs.GammaBetaGompertzOneAge

/-!
# One parameter held: any family

What Theorem 5 of `docs/proofs/gamma_beta_gompertz.rst` uses of a Gamma, a Beta or a Gompertz with one parameter held. `u` is the free one, put so that a higher `u` fails units sooner: the law gathers at age 0 as `u` goes to infinity, at the far end as it goes to minus infinity, and the density at any age goes to 0 on both sides.

`held_best_iff`: there is a best `u` exactly when some unit is known to have failed by an age inside, and some to have outlived one. An exact failure is both.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzHeld

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzOneAge

/-- What is used of the laws with the densities `d u` and the chances `S u` to live longer. -/
structure Sweep (s : Set ℝ) (d S : ℝ → ℝ → ℝ) : Prop where
  ages : ∀ x ∈ s, 0 < x
  start : ∀ u, S u 0 = 1
  fall : ∀ u x y, (x = 0 ∨ x ∈ s) → x < y → S u y < S u x
  live : ∀ u, ∀ x ∈ s, 0 < S u x
  gone : ∀ u, ∀ x ∉ s, 0 < x → S u x = 0
  dens : ∀ u, ∀ x ∈ s, 0 < d u x
  cont : ∀ x ∈ s, Continuous (fun u => S u x)
  cont_dens : ∀ x ∈ s, Continuous (fun u => d u x)
  sooner : ∀ x ∈ s, StrictAnti fun u => S u x
  top : ∀ x ∈ s, Tendsto (fun u => S u x) atTop (𝓝 0)
  bot : ∀ x ∈ s, Tendsto (fun u => S u x) atBot (𝓝 1)
  dens_top : ∀ x ∈ s, Tendsto (fun u => d u x) atTop (𝓝 0)
  dens_bot : ∀ x ∈ s, Tendsto (fun u => d u x) atBot (𝓝 0)

/-- The unit is known to have failed by an age of `s`: the page's `r_i` is below the end of the ages. -/
def FailedIn (s : Set ℝ) (row : Row) : Prop := match row.seen with
  | .failedAt _ => True
  | .running _ => False
  | .failedBy x => x ∈ s
  | .failedBetween _ b => b ∈ s

/-- The unit is known to have outlived an age of `s`: the page's `l_i` is above 0. -/
def Outlived (s : Set ℝ) (row : Row) : Prop := match row.seen with
  | .failedAt _ => True
  | .running x => x ∈ s
  | .failedBy _ => False
  | .failedBetween a _ => a ∈ s

variable {s : Set ℝ} {d S : ℝ → ℝ → ℝ} {rows : List Row}

lemma row_pos (F : Sweep s d S) (u : ℝ) {row : Row} (h : InAges s row) : 0 < lawSeen (d u) (S u) row := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, -⟩, hs⟩ := h
  cases seen with
  | failedAt x => exact F.dens u x hs
  | running x => exact F.live u x hs
  | failedBy x => exact sub_pos.2 (F.fall u 0 x (Or.inl rfl) hl.1)
  | failedBetween a b => exact sub_pos.2 (F.fall u a b hs hl.2.1)

/-- The chance to outlive any age, 0 and the ages past the end among them, does not rise with `u`, and has no jumps. -/
lemma surv_any (F : Sweep s d S) {x : ℝ} (hx : 0 ≤ x) : Continuous (fun u => S u x) ∧ (∀ u, 0 ≤ S u x ∧ S u x ≤ 1) := by
  rcases eq_or_lt_of_le hx with e | e
  · subst e; simp only [F.start]; exact ⟨continuous_const, fun _ => ⟨zero_le_one, le_rfl⟩⟩
  · by_cases hs : x ∈ s
    · exact ⟨F.cont x hs, fun u => ⟨(F.live u x hs).le, by have := F.fall u 0 x (Or.inl rfl) e; rw [F.start] at this; exact this.le⟩⟩
    · simp only [F.gone _ x hs e]; exact ⟨continuous_const, fun _ => ⟨le_rfl, zero_le_one⟩⟩

/-- A row's term has no jumps, is bounded, and falls without limit where the law gathers away from the row. -/
lemma row_term (F : Sweep s d S) {row : Row} (h : InAges s row) : Continuous (fun u => log (lawSeen (d u) (S u) row)) ∧ (∃ C, ∀ u, log (lawSeen (d u) (S u) row) ≤ C) ∧
    (Outlived s row → Tendsto (fun u => log (lawSeen (d u) (S u) row)) atTop atBot) ∧ (FailedIn s row → Tendsto (fun u => log (lawSeen (d u) (S u) row)) atBot atBot) := by
  have pos := fun u => row_pos F u h
  have low : ∀ {l : Filter ℝ}, Tendsto (fun u => lawSeen (d u) (S u) row) l (𝓝 0) → Tendsto (fun u => log (lawSeen (d u) (S u) row)) l atBot := fun k =>
    tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨k, Eventually.of_forall fun u => pos u⟩)
  have small : ∀ (P : ℝ → ℝ) {l : Filter ℝ}, Tendsto P l (𝓝 0) → (∀ u, 0 ≤ lawSeen (d u) (S u) row ∧ lawSeen (d u) (S u) row ≤ P u) → Tendsto (fun u => lawSeen (d u) (S u) row) l (𝓝 0) := fun P l k b =>
    squeeze_zero (fun u => (b u).1) (fun u => (b u).2) k
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, -⟩, hs⟩ := h
  cases seen with
  | failedAt x =>
    have hs : x ∈ s := hs
    refine ⟨(F.cont_dens x hs).log fun u => (F.dens u x hs).ne', ?_, fun _ => low (F.dens_top x hs), fun _ => low (F.dens_bot x hs)⟩
    have big : Tendsto (fun u => log (d u x)) (cocompact ℝ) atBot := by
      rw [cocompact_eq_atBot_atTop]; exact (low (F.dens_bot x hs)).sup (low (F.dens_top x hs))
    obtain ⟨u, hu⟩ := ((F.cont_dens x hs).log fun u => (F.dens u x hs).ne').exists_forall_ge big
    exact ⟨_, hu⟩
  | running x =>
    have hs : x ∈ s := hs
    refine ⟨(F.cont x hs).log fun u => (F.live u x hs).ne', ⟨0, fun u => log_nonpos (F.live u x hs).le ((surv_any F (F.ages x hs).le).2 u).2⟩, fun _ => low (F.top x hs), fun h => absurd h id⟩
  | failedBy x =>
    have h0 := surv_any F le_rfl
    have h1 := surv_any F (le_of_lt hl.1)
    refine ⟨(h0.1.sub h1.1).log fun u => (pos u).ne', ⟨0, fun u => log_nonpos (pos u).le ?_⟩, fun h => absurd h id, fun hx => low ?_⟩
    · change S u 0 - S u x ≤ 1
      linarith [(h0.2 u).2, (h1.2 u).1]
    · have hx : x ∈ s := hx
      have := (F.bot x hx).const_sub 1
      rw [sub_self] at this
      exact this.congr fun u => by change 1 - S u x = S u 0 - S u x; rw [F.start]
  | failedBetween a b =>
    have h0 := surv_any F hl.1
    have h1 := surv_any F (hl.1.trans hl.2.1.le)
    refine ⟨(h0.1.sub h1.1).log fun u => (pos u).ne', ⟨0, fun u => log_nonpos (pos u).le ?_⟩, fun ha => low ?_, fun hb => low ?_⟩
    · change S u a - S u b ≤ 1
      linarith [(h0.2 u).2, (h1.2 u).1]
    · have ha : a ∈ s := ha
      exact small (fun u => S u a) (F.top a ha) fun u => ⟨(pos u).le, by change S u a - S u b ≤ S u a; linarith [(h1.2 u).1]⟩
    · have hb : b ∈ s := hb
      refine small (fun u => 1 - S u b) (by simpa using (F.bot b hb).const_sub 1) fun u => ⟨(pos u).le, by change S u a - S u b ≤ 1 - S u b; linarith [(h0.2 u).2]⟩

/-- With one row whose term falls without limit, and all bounded, the log-likelihood does. -/
lemma sum_falls (F : Sweep s d S) (h : ∀ row ∈ rows, InAges s row) {l : Filter ℝ} (one : ∃ row ∈ rows, Tendsto (fun u => log (lawSeen (d u) (S u) row)) l atBot) :
    Tendsto (fun u => (rows.map fun row => row.n * log (lawSeen (d u) (S u) row)).sum) l atBot := by
  have most : ∀ R : List Row, (∀ row ∈ R, InAges s row) → ∃ C, ∀ u, (R.map fun row => row.n * log (lawSeen (d u) (S u) row)).sum ≤ C := fun R => by
    induction R with
    | nil => exact fun _ => ⟨0, fun u => by simp⟩
    | cons row R ih =>
      intro hR
      obtain ⟨C, hC⟩ := ih fun q hq => hR q (by simp [hq])
      obtain ⟨C', hC'⟩ := (row_term F (hR row (by simp))).2.1
      refine ⟨row.n * C' + C, fun u => ?_⟩
      simp only [List.map_cons, List.sum_cons]
      exact add_le_add (mul_le_mul_of_nonneg_left (hC' u) (hR row (by simp)).1.1.1.le) (hC u)
  induction rows with
  | nil => obtain ⟨row, hr, -⟩ := one; exact absurd hr List.not_mem_nil
  | cons row R ih =>
    simp only [List.map_cons, List.sum_cons]
    obtain ⟨q, hq, k⟩ := one
    rcases List.mem_cons.1 hq with e | e
    · subst e
      obtain ⟨C, hC⟩ := most R fun r hr => h r (by simp [hr])
      exact tendsto_atBot_add_right_of_ge _ C (k.const_mul_atBot (h q (by simp)).1.1.1) hC
    · obtain ⟨C, hC⟩ := (row_term F (h row (by simp))).2.1
      exact tendsto_atBot_add_left_of_ge _ (row.n * C) (fun u => mul_le_mul_of_nonneg_left (hC u) (h row (by simp)).1.1.1.le) (ih (fun r hr => h r (by simp [hr])) ⟨q, e, k⟩)

/-- **For Theorem 5** of gamma_beta_gompertz.rst. No row allows every age. There is a best value of the free parameter exactly when some unit is known to have failed by an age inside, and some unit to have outlived one. -/
theorem held_best_iff (F : Sweep s d S) (h : ∀ row ∈ rows, InAges s row) (ne : rows ≠ []) (speaks : ∀ row ∈ rows, FailedIn s row ∨ Outlived s row) :
    (∃ u, ∀ u', lawLogLik (d u') (S u') rows ≤ lawLogLik (d u) (S u) rows) ↔ (∃ row ∈ rows, FailedIn s row) ∧ ∃ row ∈ rows, Outlived s row := by
  have lik : ∀ u, lawLogLik (d u) (S u) rows = (rows.map fun row => row.n * log (lawSeen (d u) (S u) row)).sum := fun u => lawLogLik_whole (fun row hr => (h row hr).1) (F.start u)
  simp only [lik]
  constructor
  · rintro ⟨u, best⟩
    by_contra hn
    have better : ∀ u', (∀ row ∈ rows, lawSeen (d u) (S u) row < lawSeen (d u') (S u') row) → False := fun u' k => by
      refine absurd (best u') (not_le.2 ?_)
      obtain ⟨row, hr⟩ := List.exists_mem_of_ne_nil _ ne
      exact List.sum_lt_sum _ _ (fun row hr => mul_le_mul_of_nonneg_left (log_le_log (row_pos F u (h row hr)) (k row hr).le) (h row hr).1.1.1.le)
        ⟨row, hr, mul_lt_mul_of_pos_left (log_lt_log (row_pos F u (h row hr)) (k row hr)) (h row hr).1.1.1⟩
    by_cases f : ∃ row ∈ rows, FailedIn s row
    · -- no unit outlived an age: sooner is better
      have o : ∀ row ∈ rows, ¬Outlived s row := fun row hr k => hn ⟨f, row, hr, k⟩
      refine better (u + 1) fun row hr => ?_
      have hf := (speaks row hr).resolve_right (o row hr)
      have ho := o row hr
      obtain ⟨⟨⟨-, -, hl⟩, ⟨h0, h1⟩, -⟩, hs⟩ := h row hr
      obtain ⟨seen, l, r, n⟩ := row
      simp only at h0 h1; subst h0 h1
      cases seen with
      | failedAt x => exact absurd trivial ho
      | running x => exact absurd hf id
      | failedBy x =>
        change S u 0 - S u x < S (u + 1) 0 - S (u + 1) x
        have := F.sooner x hf (by linarith : u < u + 1)
        simp only at this; rw [F.start, F.start]; linarith
      | failedBetween a b =>
        have ha : a = 0 := hs.resolve_right ho
        change S u a - S u b < S (u + 1) a - S (u + 1) b
        have := F.sooner b hf (by linarith : u < u + 1)
        simp only at this; rw [ha, F.start, F.start]; linarith
    · push Not at f
      refine better (u - 1) fun row hr => ?_
      have ho := (speaks row hr).resolve_left (f row hr)
      have hf := f row hr
      obtain ⟨⟨⟨-, -, hl⟩, ⟨h0, h1⟩, -⟩, hs⟩ := h row hr
      obtain ⟨seen, l, r, n⟩ := row
      simp only at h0 h1; subst h0 h1
      cases seen with
      | failedAt x => exact absurd trivial hf
      | running x =>
        exact F.sooner x hs (by linarith : u - 1 < u)
      | failedBy x => exact absurd ho id
      | failedBetween a b =>
        change S u a - S u b < S (u - 1) a - S (u - 1) b
        have b0 : 0 < b := lt_of_le_of_lt hl.1 hl.2.1
        have := F.sooner a ho (by linarith : u - 1 < u)
        simp only at this; rw [F.gone u b hf b0, F.gone (u - 1) b hf b0]; linarith
  · rintro ⟨⟨B, hB, fB⟩, A, hA, oA⟩
    have c : Continuous fun u => (rows.map fun row => row.n * log (lawSeen (d u) (S u) row)).sum := by
      have : ∀ R : List Row, (∀ row ∈ R, InAges s row) → Continuous fun u => (R.map fun row => row.n * log (lawSeen (d u) (S u) row)).sum := fun R => by
        induction R with
        | nil => intro _; simpa using continuous_const
        | cons row R ih =>
          intro hR
          simp only [List.map_cons, List.sum_cons]
          exact (continuous_const.mul (row_term F (hR row (by simp))).1).add (ih fun q hq => hR q (by simp [hq]))
      exact this rows h
    refine c.exists_forall_ge ?_
    rw [cocompact_eq_atBot_atTop]
    exact (sum_falls F h ⟨B, hB, (row_term F (h B hB)).2.2.2 fB⟩).sup (sum_falls F h ⟨A, hA, (row_term F (h A hA)).2.2.1 oA⟩)

end Surpyval.GammaBetaGompertzHeld

#print axioms Surpyval.GammaBetaGompertzHeld.held_best_iff
