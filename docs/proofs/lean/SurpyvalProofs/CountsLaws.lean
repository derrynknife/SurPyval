import SurpyvalProofs.CountsOneNumber

/-!
# Laws of a count in general, and the edge laws `N_w`

Used in all of `docs/proofs/counts.rst`.

* `Law f`: every count has a chance above 0, and they add up to 1. Then every row is possible and none is certain, so the likelihood is above 0 and below 1 (`Law.lik_mem`).
* `lik_tendsto`: where the chance of every count tends to that under `g`, the likelihood tends to that under `g`. `g` need not add up to 1: what is lost is above every number.
* `lik_neverOr`, …: the likelihood under `N_w`.
* `none_of_limit`: if the likelihood comes as near to 1 as one likes along members, there is no best answer.
-/

open Real Set Filter Topology

namespace Surpyval.CountsLaws

open CountsDefinitions CountsOneNumber

variable {rows : List Row} {f g : ℕ → ℝ}

/-- A law under which every count is possible. -/
structure Law (f : ℕ → ℝ) : Prop where
  pos : ∀ y, 0 < f y
  one : HasSum f 1

lemma Climber.law {f : ℝ → ℕ → ℝ} (h : Climber f) (t : ℝ) : Law (f t) := ⟨h.pos t, h.one t⟩

lemma Law.sum_lt (h : Law f) (A : Finset ℕ) : ∑ y ∈ A, f y < 1 := by
  obtain ⟨z, hz⟩ := A.exists_notMem
  have h1 := sum_le_hasSum (insert z A) (fun y _ => (h.pos y).le) h.one
  rw [Finset.sum_insert hz] at h1
  linarith [h.pos z]

lemma Law.chance_pos (h : Law f) {s : ℕ} {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) : 0 < chance f s b := by
  induction b with
  | top => rw [chance_top]; linarith [h.sum_lt (Finset.range s)]
  | coe b => exact Finset.sum_pos (fun y _ => h.pos y) ⟨s, by simpa using hsb⟩

lemma Law.chance_lt_one (h : Law f) {s : ℕ} {b : ℕ∞} (hb : 1 ≤ s ∨ b < ⊤) : chance f s b < 1 := by
  induction b with
  | top =>
    have hs : 1 ≤ s := by simpa using hb
    have := Finset.sum_pos (s := Finset.range s) (fun y _ => h.pos y) ⟨0, Finset.mem_range.2 hs⟩
    rw [chance_top]; linarith
  | coe b => exact h.sum_lt _

lemma Law.share_pos (h : Law f) {r : Row} (hr : r.Legal) : 0 < r.share f :=
  div_pos (h.chance_pos hr.order) (h.chance_pos ((Nat.cast_le.2 hr.start).trans (hr.order.trans hr.stop)))

lemma Law.lik_pos (h : Law f) (hr : ∀ r ∈ rows, r.Legal) : 0 < lik rows f := CountsDefinitions.lik_pos fun r m => h.share_pos (hr r m)

lemma Law.log_lik (h : Law f) (hr : ∀ r ∈ rows, r.Legal) : log (lik rows f) = logLik rows f := counts_log_lik fun r m => h.share_pos (hr r m)

lemma lik_lt_of_log (hf : Law f) (hg : Law g) (hr : ∀ r ∈ rows, r.Legal) (h : logLik rows f < logLik rows g) : lik rows f < lik rows g := by
  rw [← hf.log_lik hr, ← hg.log_lik hr] at h
  exact (log_lt_log_iff (hf.lik_pos hr) (hg.lik_pos hr)).1 h

lemma Law.lik_lt_one (h : Law f) (hr : PlainRows rows) (hne : rows ≠ []) : lik rows f < 1 := by
  rw [← log_neg_iff (h.lik_pos hr.legal), h.log_lik hr.legal, logLik_eq hr]
  obtain ⟨r, m⟩ := List.exists_mem_of_ne_nil _ hne
  have each : ∀ r ∈ rows, r.n * log (chance f r.s r.b) < 0 := fun r m =>
    mul_neg_of_pos_of_neg (hr.legal r m).weight (log_neg (h.chance_pos (hr.legal r m).order) (h.chance_lt_one (tells_plain hr m)))
  have := List.sum_lt_sum (l := rows) (g := fun _ => (0:ℝ)) _ (fun r m => (each r m).le) ⟨r, m, each r m⟩
  simpa using this

/-! ## Limits -/

variable {X : Type*} {l : Filter X}

lemma chance_tendsto {F : X → ℕ → ℝ} (h : ∀ y, Tendsto (fun x => F x y) l (𝓝 (g y))) (s : ℕ) (b : ℕ∞) : Tendsto (fun x => chance (F x) s b) l (𝓝 (chance g s b)) := by
  induction b with
  | top => simp only [chance_top]; exact (tendsto_finsetSum _ fun y _ => h y).const_sub 1
  | coe b => simp only [chance_coe]; exact tendsto_finsetSum _ fun y _ => h y

lemma lik_eq (hr : ∀ r ∈ rows, r.Plain) (g : ℕ → ℝ) : lik rows g = (rows.map fun r => chance g r.s r.b ^ r.n).prod := by
  unfold lik; congr 1
  exact List.map_congr_left fun r m => by rw [share_plain (hr r m)]

/-- The likelihood goes with the chances of the counts. -/
theorem lik_tendsto (hr : PlainRows rows) {F : X → ℕ → ℝ} (h : ∀ y, Tendsto (fun x => F x y) l (𝓝 (g y))) : Tendsto (fun x => lik rows (F x)) l (𝓝 (lik rows g)) := by
  simp only [lik_eq hr.plain]
  have gen : ∀ k : List Row, (∀ r ∈ k, r ∈ rows) → Tendsto (fun x => (k.map fun r => chance (F x) r.s r.b ^ r.n).prod) l (𝓝 (k.map fun r => chance g r.s r.b ^ r.n).prod) := by
    intro k
    induction k with
    | nil => intro _; simpa using tendsto_const_nhds
    | cons r k ih =>
      intro hk
      simp only [List.map_cons, List.prod_cons]
      exact ((chance_tendsto h r.s r.b).rpow_const (Or.inr (hr.legal r (hk r (by simp))).weight.le)).mul (ih fun q hq => hk q (by simp [hq]))
  exact gen rows fun _ h => h

/-- If every member is below 1 and the likelihood tends to 1 along members, none is best. -/
lemma none_of_limit {Y : Type*} {k : Filter Y} [k.NeBot] {U : Set X} {L : X → ℝ} {F : Y → X} (h1 : ∀ x ∈ U, L x < 1) (hF : ∀ᶠ x in k, F x ∈ U) (h : Tendsto (fun x => L (F x)) k (𝓝 1)) :
    ¬∃ x, Highest L U x := by
  rintro ⟨x, hx, hm⟩
  obtain ⟨y, hy, hU⟩ := ((h.eventually (lt_mem_nhds (h1 x hx))).and hF).exists
  exact absurd (hm _ hU) (not_le.2 hy)

/-! ## The edge laws `N_w` -/

lemma chance_neverOr (w : ℝ) (s : ℕ) {b : ℕ∞} : chance (neverOr w) s b = if s = 0 then (if b = ⊤ then 1 else 1 - w) else if b = ⊤ then w else 0 := by
  induction b with
  | top =>
    rcases Nat.eq_zero_or_pos s with rfl | hs
    · simp [chance_all]
    · rw [chance_top]
      simp [neverOr, Finset.sum_ite_eq', hs, hs.ne']
  | coe b =>
    rcases Nat.eq_zero_or_pos s with rfl | hs
    · simp [chance_coe, neverOr, Finset.sum_ite_eq']
    · simp [chance_coe, neverOr, Finset.sum_ite_eq', hs.ne']

lemma prod_ones {k : List Row} {F : Row → ℝ} (h : ∀ r ∈ k, F r = 1) : (k.map F).prod = 1 := by
  rw [List.map_congr_left h]; simp

/-- Where no row starts late, the law of the count 0 makes every row certain. -/
lemma lik_all_zero (hr : PlainRows rows) (h : ∀ r ∈ rows, ¬r.StartsLate) : lik rows (neverOr 0) = 1 := by
  rw [lik_eq hr.plain]
  refine prod_ones fun r m => ?_
  have : r.s = 0 := by have := h r m; unfold Row.StartsLate at this; omega
  rw [chance_neverOr, this]; simp

/-- Where no row ends, the law under which no unit ever fails makes every row certain. -/
lemma lik_never (hr : PlainRows rows) (h : ∀ r ∈ rows, ¬r.Ends) : lik rows (neverOr 1) = 1 := by
  rw [lik_eq hr.plain]
  refine prod_ones fun r m => ?_
  have hb : r.b = ⊤ := by simpa [Row.Ends] using h r m
  have := tells_plain hr m
  rw [hb] at this
  have hs : r.s ≠ 0 := by have : 1 ≤ r.s := by simpa using this
                          omega
  rw [chance_neverOr, hb]; simp [hs]

lemma prod_zero_of_mem {k : List Row} {F : Row → ℝ} {r : Row} (m : r ∈ k) (h : F r = 0) : (k.map F).prod = 0 :=
  List.prod_eq_zero (List.mem_map.2 ⟨r, m, h⟩)

lemma lik_zero_of_late (hr : PlainRows rows) {r : Row} (m : r ∈ rows) (h : r.StartsLate) : lik rows (neverOr 0) = 0 := by
  rw [lik_eq hr.plain]
  refine prod_zero_of_mem m ?_
  have hs : r.s ≠ 0 := by unfold Row.StartsLate at h; omega
  rw [chance_neverOr]; simp [hs, zero_rpow (hr.legal r m).weight.ne']

lemma lik_zero_of_ends (hr : PlainRows rows) {r : Row} (m : r ∈ rows) (h : r.Ends) : lik rows (neverOr 1) = 0 := by
  rw [lik_eq hr.plain]
  refine prod_zero_of_mem m ?_
  rw [chance_neverOr]; simp [h.ne, zero_rpow (hr.legal r m).weight.ne']

lemma lik_zero_of_both (hr : PlainRows rows) {r : Row} (m : r ∈ rows) (h : r.StartsLate) (h' : r.Ends) (w : ℝ) : lik rows (neverOr w) = 0 := by
  rw [lik_eq hr.plain]
  refine prod_zero_of_mem m ?_
  have hs : r.s ≠ 0 := by unfold Row.StartsLate at h; omega
  rw [chance_neverOr]; simp [hs, h'.ne, zero_rpow (hr.legal r m).weight.ne']

end Surpyval.CountsLaws
