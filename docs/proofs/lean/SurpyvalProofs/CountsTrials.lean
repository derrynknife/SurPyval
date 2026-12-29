import SurpyvalProofs.CountsMembers
import SurpyvalProofs.CountsPoissonGeometric

/-!
# Laws of a count by the chance to pass each trial, with late entry

For **Theorems 6 to 8** of `docs/proofs/counts.rst`. `byTrials ρ` is the law of a unit that passes trial `j` with the chance `ρ j`, having passed those before. The Geometric, the BetaGeometric and the `N_w` are such laws.

* `Late rows`: the rows have no window but a late entry.
* `known ρ r`: the page's chance of a row: it passed the trials from its entry `e` to `s - 1` and, if the row ends, failed on one from `s` to `b`. `share_byTrials`: this is the chance given the entry; `lik_byTrials`: so the likelihood is the product of the `known`.
-/

open Real Set Filter Topology

namespace Surpyval.CountsTrials

open CountsDefinitions CountsOneNumber CountsLaws CountsMembers CountsPoissonGeometric

variable {rows : List Row}

/-- The law of a unit that passes trial `j` with the chance `ρ j`. -/
noncomputable def byTrials (ρ : ℕ → ℝ) (y : ℕ) : ℝ := (∏ j ∈ Finset.range y, ρ j) * (1 - ρ y)

lemma betaGeo_trials (pi theta : ℝ) : betaGeo pi theta = byTrials (passes pi theta) := rfl

lemma geometric_trials (p : ℝ) : geometric p = byTrials fun _ => 1 - p := by
  ext y; simp [geometric, byTrials]; ring

lemma neverOr_trials (w : ℝ) : neverOr w = byTrials fun j => if j = 0 then w else 1 := by
  ext y; cases y <;> simp [neverOr, byTrials]

/-- The rows make sense, and their only window is a late entry. -/
structure Late (rows : List Row) : Prop where
  legal : ∀ r ∈ rows, r.Legal
  open_ : ∀ r ∈ rows, r.d = ⊤

lemma plain_late (h : PlainRows rows) : Late rows := ⟨h.legal, fun r m => (h.plain r m).2⟩

/-- The page's chance of a row. -/
noncomputable def known (ρ : ℕ → ℝ) (r : Row) : ℝ := (∏ j ∈ Finset.Ico r.e r.s, ρ j) * if r.b = ⊤ then 1 else 1 - ∏ j ∈ Finset.Icc r.s r.b.toNat, ρ j

lemma sum_byTrials (ρ : ℕ → ℝ) (x : ℕ) : ∑ y ∈ Finset.range x, byTrials ρ y = 1 - ∏ j ∈ Finset.range x, ρ j := by
  induction x with
  | zero => simp
  | succ x ih => rw [Finset.sum_range_succ, ih, Finset.prod_range_succ, byTrials]; ring

lemma chance_byTrials (ρ : ℕ → ℝ) {s : ℕ} {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) :
    chance (byTrials ρ) s b = (∏ j ∈ Finset.range s, ρ j) * if b = ⊤ then 1 else 1 - ∏ j ∈ Finset.Icc s b.toNat, ρ j := by
  induction b with
  | top => rw [chance_top, sum_byTrials]; simp
  | coe b =>
    have hsb : s ≤ b := by exact_mod_cast hsb
    have e := chance_fin (fun _ : ℝ => byTrials ρ) 0 hsb
    rw [e, sum_byTrials, sum_byTrials, ← Finset.prod_range_mul_prod_Ico _ (show s ≤ b + 1 by omega)]
    simp only [ENat.natCast_ne_top, ite_false, ENat.toNat_natCast]
    have : Finset.Ico s (b + 1) = Finset.Icc s b := by ext; simp
    rw [this]; ring

/-- The chance of a row given its entry. -/
theorem share_byTrials (hr : Late rows) {ρ : ℕ → ℝ} {r : Row} (m : r ∈ rows) (h : ∏ j ∈ Finset.range r.e, ρ j ≠ 0) : r.share (byTrials ρ) = known ρ r := by
  have L := hr.legal r m
  rw [Row.share, chance_byTrials ρ L.order, hr.open_ r m, chance_byTrials ρ le_top, ← Finset.prod_range_mul_prod_Ico _ L.start, known]
  simp only [ite_true, mul_one]
  rw [mul_assoc, mul_div_cancel_left₀ _ h]

/-- The product of the chances of the rows. -/
noncomputable def allKnown (rows : List Row) (ρ : ℕ → ℝ) : ℝ := (rows.map fun r => known ρ r ^ r.n).prod

theorem lik_byTrials (hr : Late rows) {ρ : ℕ → ℝ} (h : ∀ r ∈ rows, ∏ j ∈ Finset.range r.e, ρ j ≠ 0) : lik rows (byTrials ρ) = allKnown rows ρ := by
  unfold lik allKnown; congr 1
  exact List.map_congr_left fun r m => by rw [share_byTrials hr m (h r m)]

lemma known_continuous {X : Type*} [TopologicalSpace X] {ρ : X → ℕ → ℝ} {U : Set X} (h : ∀ j, ContinuousOn (fun x => ρ x j) U) (r : Row) : ContinuousOn (fun x => known (ρ x) r) U := by
  unfold known
  refine (continuousOn_finsetProd _ fun j _ => h j).mul ?_
  split_ifs
  · exact continuousOn_const
  · have := continuousOn_finsetProd (Finset.Icc r.s r.b.toNat) fun j _ => h j
    exact continuousOn_const.sub this

lemma allKnown_continuous (hr : Late rows) {X : Type*} [TopologicalSpace X] {ρ : X → ℕ → ℝ} {U : Set X} (h : ∀ j, ContinuousOn (fun x => ρ x j) U) : ContinuousOn (fun x => allKnown rows (ρ x)) U := by
  unfold allKnown
  have gen : ∀ k : List Row, (∀ r ∈ k, r ∈ rows) → ContinuousOn (fun x => (k.map fun r => known (ρ x) r ^ r.n).prod) U := by
    intro k
    induction k with
    | nil => intro _; simpa using continuousOn_const
    | cons r k ih =>
      intro hk
      simp only [List.map_cons, List.prod_cons]
      exact ((known_continuous h r).rpow_const fun _ _ => Or.inr (hr.legal r (hk r (by simp))).weight.le).mul (ih fun q hq => hk q (by simp [hq]))
  exact gen rows fun _ h => h

lemma allKnown_zero (hr : Late rows) {ρ : ℕ → ℝ} {r : Row} (m : r ∈ rows) (h : known ρ r = 0) : allKnown rows ρ = 0 :=
  List.prod_eq_zero (List.mem_map.2 ⟨r, m, by rw [h, zero_rpow (hr.legal r m).weight.ne']⟩)

lemma known_pos {ρ : ℕ → ℝ} (h0 : ∀ j, 0 < ρ j) (h1 : ∀ j, ρ j < 1) {r : Row} (hr : r.Legal) : 0 < known ρ r := by
  refine mul_pos (Finset.prod_pos fun j _ => h0 j) ?_
  split_ifs with hb
  · exact one_pos
  · have hs : r.s ≤ r.b.toNat := by
      have := hr.order
      rwa [← ENat.natCast_toNat hb, Nat.cast_le] at this
    have := Finset.prod_lt_prod_of_nonempty₀ (s := Finset.Icc r.s r.b.toNat) (fun j _ => h0 j) (fun j _ => h1 j) ⟨r.s, Finset.mem_Icc.2 ⟨le_rfl, hs⟩⟩
    rw [Finset.prod_const_one] at this
    linarith

end Surpyval.CountsTrials
