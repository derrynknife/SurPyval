import SurpyvalProofs.CountsWindowNegBinBest
import SurpyvalProofs.CountsTrials

/-!
# The BetaGeometric in windows: the chances of the rows and their limits

`docs/proofs/counts.rst`, "The BetaGeometric in windows". With `a = α` and `b = β` the chance to pass trial `j` is `ρ_j = (β + j) / (α + β + j)`. In a window without an end a row has the chance `∏ ρ` up to its start times `1 - ∏ ρ` to its end; in one with an end its chance is a share of masses, `∏ ρ / (α + β + y)`. Both have limits where the parameters tend to an edge.
-/

open Real Set Filter Topology

namespace Surpyval.CountsWindowBeta

open CountsDefinitions CountsLaws CountsMembers CountsWindows CountsWindowNegBin CountsWindowNegBinBest CountsTrials

/-- `ρ_j`. -/
noncomputable def rho (α β : ℝ) (j : ℕ) : ℝ := (β + j) / (α + β + j)

/-- The masses of SurPyval's `BetaGeometric` with the parameters `a = α` and `b = β`. -/
noncomputable def betaLaw (α β : ℝ) : ℕ → ℝ := betaGeo (α / (α + β)) (1 / (α + β))

/-- The chance of a row under chances `ρ` to pass each trial, and masses `ν e y` in a window that starts at `e` and has an end. -/
noncomputable def pathShare (ρ : ℕ → ℝ) (ν : ℕ → ℕ → ℝ) (r : Row) : ℝ :=
  if r.d = ⊤ then (∏ j ∈ Finset.Ico r.e r.s, ρ j) * (if r.b = ⊤ then 1 else 1 - ∏ j ∈ Finset.Icc r.s r.b.toNat, ρ j)
  else (∑ y ∈ Finset.Icc r.s r.b.toNat, ν r.e y) / ∑ y ∈ Finset.Icc r.e r.d.toNat, ν r.e y

/-- The masses in a window from `e`, but for a factor: the page's `μ`. -/
noncomputable def mu (α β : ℝ) (e y : ℕ) : ℝ := (∏ j ∈ Finset.Ico e y, rho α β j) / (α + β + y)

variable {α β : ℝ}

lemma rho_passes (ha : 0 < α) (hb : 0 < β) (j : ℕ) : passes (α / (α + β)) (1 / (α + β)) j = rho α β j := by
  have : 0 < α + β := by positivity
  have h2 : 1 + (j : ℝ) * (1 / (α + β)) = (α + β + j) / (α + β) := by field_simp
  have h3 : 1 - α / (α + β) + (j : ℝ) * (1 / (α + β)) = (β + j) / (α + β) := by field_simp; ring
  have h4 : (0 : ℝ) < α + β + j := by positivity
  unfold passes rho; rw [h2, h3]; field_simp

lemma rho_mem (ha : 0 < α) (hb : 0 < β) (j : ℕ) : 0 < rho α β j ∧ rho α β j < 1 := by
  unfold rho
  have : (0 : ℝ) ≤ j := Nat.cast_nonneg j
  exact ⟨by positivity, by rw [div_lt_one (by positivity)]; linarith⟩

lemma one_sub_rho (ha : 0 < α) (hb : 0 < β) (j : ℕ) : 1 - rho α β j = α / (α + β + j) := by
  unfold rho; have : (0 : ℝ) < α + β + j := by positivity
  field_simp; ring

lemma betaLaw_eq (ha : 0 < α) (hb : 0 < β) : betaLaw α β = byTrials (rho α β) := by
  funext y; unfold betaLaw betaGeo byTrials
  rw [rho_passes ha hb]; congr 1; exact Finset.prod_congr rfl fun j _ => rho_passes ha hb j

lemma betaLaw_law (ha : 0 < α) (hb : 0 < β) : Law (betaLaw α β) := by
  have s : 0 < α + β := by positivity
  exact betaGeo_law (div_pos ha s) (by rw [div_lt_one s]; linarith) (by positivity)

/-- **The page's form of the chance of a row**; the masses can have any factor `c > 0`. -/
lemma beta_share (ha : 0 < α) (hb : 0 < β) {c : ℝ} (hc : 0 < c) {r : Row} (hr : r.Legal) : r.share (betaLaw α β) = pathShare (rho α β) (fun e y => c * mu α β e y) r := by
  have pos : ∀ A : Finset ℕ, 0 < ∏ j ∈ A, rho α β j := fun A => Finset.prod_pos fun j _ => (rho_mem ha hb j).1
  unfold pathShare
  by_cases hd : r.d = ⊤
  · have L : Late [r] := ⟨by simpa using hr, by simpa using hd⟩
    rw [betaLaw_eq ha hb, share_byTrials L (by simp) (pos _).ne', ite_eq_left hd]; unfold known; split_ifs <;> simp
  · -- the masses of the law are `μ` times a number
    rw [ite_eq_right hd]
    obtain ⟨d, hde⟩ : ∃ d : ℕ, r.d = d := ⟨_, (ENat.natCast_toNat hd).symm⟩
    obtain ⟨b, hbe⟩ : ∃ b : ℕ, r.b = b := ⟨_, (ENat.natCast_toNat (ne_top_of_le_ne_top hd hr.stop)).symm⟩
    set K := (∏ j ∈ Finset.range r.e, rho α β j) * α / c with hK
    have K0 : 0 < K := div_pos (mul_pos (pos _) ha) hc
    have m : ∀ y, r.e ≤ y → betaLaw α β y = K * (c * mu α β r.e y) := fun y hy => by
      rw [betaLaw_eq ha hb]; unfold byTrials mu
      rw [one_sub_rho ha hb, ← Finset.prod_range_mul_prod_Ico _ hy, hK]; field_simp
    have s : ∀ s b, r.e ≤ s → chance (betaLaw α β) s ((b : ℕ) : ℕ∞) = K * ∑ y ∈ Finset.Icc s b, c * mu α β r.e y := fun s b hs => by
      rw [chance_coe, Finset.mul_sum]; exact Finset.sum_congr rfl fun y hy => m y (hs.trans (Finset.mem_Icc.mp hy).1)
    unfold Row.share
    rw [hde, hbe, s _ _ hr.start, s _ _ le_rfl, mul_div_mul_left _ _ K0.ne']; rfl

section
variable {X : Type*} {l : Filter X}

/-- If the chances and the masses have limits, so has the chance of a row. -/
lemma path_tendsto {P : X → ℕ → ℝ} {N : X → ℕ → ℕ → ℝ} {ρ : ℕ → ℝ} {ν : ℕ → ℕ → ℝ} {r : Row} (hP : ∀ j, r.e ≤ j → Tendsto (fun x => P x j) l (𝓝 (ρ j))) (hN : r.d ≠ ⊤ → ∀ y, r.e ≤ y → Tendsto (fun x => N x r.e y) l (𝓝 (ν r.e y))) (hr : r.Legal)
    (h0 : r.d ≠ ⊤ → ∑ y ∈ Finset.Icc r.e r.d.toNat, ν r.e y ≠ 0) : Tendsto (fun x => pathShare (P x) (N x) r) l (𝓝 (pathShare ρ ν r)) := by
  have pr : ∀ A : Finset ℕ, (∀ j ∈ A, r.e ≤ j) → Tendsto (fun x => ∏ j ∈ A, P x j) l (𝓝 (∏ j ∈ A, ρ j)) := fun A hA => tendsto_finsetProd _ fun j hj => hP j (hA j hj)
  unfold pathShare
  split_ifs with hd hb
  · exact (pr _ fun j hj => (Finset.mem_Ico.mp hj).1).mul tendsto_const_nhds
  · exact (pr _ fun j hj => (Finset.mem_Ico.mp hj).1).mul ((pr _ fun j hj => hr.start.trans (Finset.mem_Icc.mp hj).1).const_sub 1)
  · exact (tendsto_finsetSum _ fun y hy => hN hd y (hr.start.trans (Finset.mem_Icc.mp hy).1)).div (tendsto_finsetSum _ fun y hy => hN hd y (Finset.mem_Icc.mp hy).1) (h0 hd)

lemma window_sum_pos (ν : ℕ → ℕ → ℝ) {r : Row} (hr : r.Legal) (hd : r.d ≠ ⊤) (h1 : ∀ y, r.e ≤ y → 0 ≤ ν r.e y) (h2 : 0 < ν r.e r.e) : ∑ y ∈ Finset.Icc r.e r.d.toNat, ν r.e y ≠ 0 := by
  obtain ⟨d, hde⟩ : ∃ d : ℕ, r.d = d := ⟨_, (ENat.natCast_toNat hd).symm⟩
  have hed : r.e ≤ d := by have := window_order' hr; rw [hde] at this; exact_mod_cast this
  rw [hde, ENat.toNat_natCast]
  exact (h2.trans_le (Finset.single_le_sum (fun y hy => h1 y (Finset.mem_Icc.mp hy).1) (Finset.left_mem_Icc.mpr hed))).ne'
where
  window_order' {r : Row} (hr : r.Legal) : (r.e : ℕ∞) ≤ r.d := ((Nat.cast_le.mpr hr.start).trans hr.order).trans hr.stop
end

/-! ## The edge laws -/

/-- (a): every trial is passed with the chance `q`; in a window with an end the masses are in proportion to `q^y`. For `q < 1` a Geometric (`geoShare_eq`); for `q = 1` equal masses, and no failure in a window without an end. -/
noncomputable def geoShare (q : ℝ) : Row → ℝ := pathShare (fun _ => q) fun e y => q ^ (y - e)

/-- (b): no failure in a window without an end, and masses in proportion to `1 / (β + y)` in one with an end. -/
noncomputable def lateShare (β : ℝ) : Row → ℝ := pathShare (fun _ => 1) fun _ y => 1 / (β + y)

/-- (c): a unit seen from the start fails on its first trial, and one that entered later passes trial `j` with the chance `j / (α + j)`. -/
noncomputable def earlyShare (α : ℝ) (r : Row) : ℝ :=
  if r.e = 0 then r.share (neverOr 0) else pathShare (fun j => j / (α + j)) (fun e y => (∏ j ∈ Finset.Ico e y, ((j : ℝ) / (α + j))) / (α + y)) r

/-- For `q < 1` (a) is SurPyval's `Geometric` with `p = 1 - q`. -/
lemma geoShare_eq {q : ℝ} (h0 : 0 < q) (h1 : q < 1) {r : Row} (hr : r.Legal) : geoShare q r = r.share (geometric (1 - q)) := by
  have e : geometric (1 - q) = byTrials fun _ => q := by funext y; unfold geometric byTrials; rw [Finset.prod_const, Finset.card_range, sub_sub_cancel]; ring
  unfold geoShare pathShare
  by_cases hd : r.d = ⊤
  · have L : Late [r] := ⟨by simpa using hr, by simpa using hd⟩
    rw [e, share_byTrials L (by simp) (Finset.prod_pos fun _ _ => h0).ne', ite_eq_left hd]; unfold known; split_ifs <;> simp
  · rw [ite_eq_right hd]
    obtain ⟨d, hde⟩ : ∃ d : ℕ, r.d = d := ⟨_, (ENat.natCast_toNat hd).symm⟩
    obtain ⟨b, hbe⟩ : ∃ b : ℕ, r.b = b := ⟨_, (ENat.natCast_toNat (ne_top_of_le_ne_top hd hr.stop)).symm⟩
    have K0 : 0 < (1 - q) * q ^ r.e := mul_pos (by linarith) (pow_pos h0 _)
    have s : ∀ s b, r.e ≤ s → chance (geometric (1 - q)) s ((b : ℕ) : ℕ∞) = (1 - q) * q ^ r.e * ∑ y ∈ Finset.Icc s b, q ^ (y - r.e) := fun s b hs => by
      rw [chance_coe, Finset.mul_sum]
      refine Finset.sum_congr rfl fun y hy => ?_
      have hy := hs.trans (Finset.mem_Icc.mp hy).1
      unfold geometric; rw [sub_sub_cancel, mul_assoc, ← pow_add, Nat.add_sub_cancel' hy]
    unfold Row.share
    rw [hde, hbe, s _ _ hr.start, s _ _ le_rfl, mul_div_mul_left _ _ K0.ne']; rfl

/-- Where the first trial is never passed, a unit seen from the start fails on it. -/
lemma first_fails {ρ : ℕ → ℝ} {ν : ℕ → ℕ → ℝ} {r : Row} (hr : r.Legal) (he : r.e = 0) (h0 : ρ 0 = 0) (hν : ∀ y, 0 ≤ ν 0 y ∧ (0 < y → ν 0 y = 0)) (h1 : 0 < ν 0 0) : pathShare ρ ν r = r.share (neverOr 0) := by
  obtain ⟨s, b, e, d, n⟩ := r
  have hsb := hr.order
  have hbd := hr.stop
  simp only at he hsb hbd
  subst he
  unfold pathShare Row.share; simp only
  rw [chance_neverOr, chance_neverOr]
  have pz : ∀ F : Finset ℕ, 0 ∈ F → ∏ j ∈ F, ρ j = 0 := fun F h => Finset.prod_eq_zero h h0
  have sm : ∀ F : Finset ℕ, ∑ y ∈ F, ν 0 y = if 0 ∈ F then ν 0 0 else 0 := fun F => by
    split_ifs with h
    · exact Finset.sum_eq_single_of_mem 0 h fun y _ hy => (hν y).2 (Nat.pos_of_ne_zero hy)
    · exact Finset.sum_eq_zero fun y hy => (hν y).2 (Nat.pos_of_ne_zero fun e => h (e ▸ hy))
  by_cases hd : d = ⊤
  · simp only [hd, ite_true, div_one]
    rcases Nat.eq_zero_or_pos s with rfl | hs
    · simp only [Finset.Ico_self, Finset.prod_empty, one_mul, ite_true, sub_zero, ite_self]
      split_ifs with hb
      · rfl
      · rw [pz _ (Finset.mem_Icc.mpr ⟨le_rfl, Nat.zero_le _⟩), sub_zero]
    · rw [pz _ (Finset.mem_Ico.mpr ⟨le_rfl, hs⟩), zero_mul]; simp [hs.ne']
  · simp only [hd, ite_false, ite_true, sub_zero, div_one]
    rw [sm, sm]
    have h3 : (0 : ℕ) ∈ Finset.Icc 0 d.toNat := Finset.mem_Icc.mpr ⟨le_rfl, Nat.zero_le _⟩
    simp only [h3, ite_true]
    rcases Nat.eq_zero_or_pos s with rfl | hs
    · have h4 : (0 : ℕ) ∈ Finset.Icc 0 b.toNat := Finset.mem_Icc.mpr ⟨le_rfl, Nat.zero_le _⟩
      simp only [h4, ite_true, ite_self]; exact div_self h1.ne'
    · have h4 : (0 : ℕ) ∉ Finset.Icc s b.toNat := fun h => absurd (Finset.mem_Icc.mp h).1 (not_le.mpr hs)
      simp [h4, hs.ne']

/-! ## The limits -/

section
variable {X : Type*} {l : Filter X} {A B : X → ℝ}

lemma share_to_late (hA : Tendsto A l (𝓝 0)) (hB : Tendsto B l (𝓝 β)) (hb : 0 < β) {r : Row} (hr : r.Legal) (ev : ∀ᶠ x in l, 0 < A x ∧ 0 < B x) : Tendsto (fun x => r.share (betaLaw (A x) (B x))) l (𝓝 (lateShare β r)) := by
  have s : ∀ j : ℕ, Tendsto (fun x => A x + B x + j) l (𝓝 (β + j)) := fun j => by have := (hA.add hB).add_const (j : ℝ); rwa [zero_add] at this
  have p : ∀ j : ℕ, 0 < β + (j : ℝ) := fun j => by positivity
  have t := path_tendsto (P := fun x => rho (A x) (B x)) (N := fun x e y => 1 * mu (A x) (B x) e y) (ρ := fun _ => 1) (ν := fun _ y => 1 / (β + (y : ℝ))) (l := l) (r := r) (fun j _ => ?_) (fun _ y _ => ?_) hr fun hd => window_sum_pos (fun _ y => 1 / (β + (y : ℝ))) hr hd (fun y _ => (one_div_pos.mpr (p y)).le) (one_div_pos.mpr (p _))
  · exact t.congr' (ev.mono fun x hx => (beta_share hx.1 hx.2 one_pos hr).symm)
  · have := (hB.add_const (j : ℝ)).div (s j) (p j).ne'
    rwa [div_self (p j).ne'] at this
  · have h1 : Tendsto (fun x => ∏ j ∈ Finset.Ico r.e y, rho (A x) (B x) j) l (𝓝 1) := by
      have := tendsto_finsetProd (Finset.Ico r.e y) fun j _ => (show Tendsto (fun x => rho (A x) (B x) j) l (𝓝 1) by
        have := (hB.add_const (j : ℝ)).div (s j) (p j).ne'
        rwa [div_self (p j).ne'] at this)
      simpa using this
    simp only [one_mul, mu]; exact h1.div (s y) (p y).ne'

lemma share_to_early (hA : Tendsto A l (𝓝 α)) (hB : Tendsto B l (𝓝 0)) (ha : 0 < α) {r : Row} (hr : r.Legal) (ev : ∀ᶠ x in l, 0 < A x ∧ 0 < B x) : Tendsto (fun x => r.share (betaLaw (A x) (B x))) l (𝓝 (earlyShare α r)) := by
  have s : ∀ j : ℕ, Tendsto (fun x => A x + B x + j) l (𝓝 (α + j)) := fun j => by have := (hA.add hB).add_const (j : ℝ); rwa [add_zero] at this
  have p : ∀ j : ℕ, 0 < α + (j : ℝ) := fun j => by positivity
  have hrho : ∀ j : ℕ, Tendsto (fun x => rho (A x) (B x) j) l (𝓝 (j / (α + j))) := fun j => by
    have := (hB.add_const (j : ℝ)).div (s j) (p j).ne'
    rwa [zero_add] at this
  have hmu : ∀ e y : ℕ, Tendsto (fun x => 1 * mu (A x) (B x) e y) l (𝓝 ((∏ j ∈ Finset.Ico e y, ((j : ℝ) / (α + j))) / (α + y))) := fun e y => by
    simp only [one_mul, mu]; exact (tendsto_finsetProd (Finset.Ico e y) fun j _ => hrho j).div (s y) (p y).ne'
  have nn : ∀ e y : ℕ, 0 ≤ (∏ j ∈ Finset.Ico e y, ((j : ℝ) / (α + j))) / (α + y) := fun e y => div_nonneg (Finset.prod_nonneg fun j _ => div_nonneg (Nat.cast_nonneg j) (p j).le) (p y).le
  have t := path_tendsto (P := fun x => rho (A x) (B x)) (N := fun x e y => 1 * mu (A x) (B x) e y) (ρ := fun j => (j : ℝ) / (α + j)) (ν := fun e y => (∏ j ∈ Finset.Ico e y, ((j : ℝ) / (α + j))) / (α + y)) (l := l) (r := r) (fun j _ => hrho j) (fun _ y _ => hmu r.e y) hr
    fun hd => window_sum_pos (fun e y => (∏ j ∈ Finset.Ico e y, ((j : ℝ) / (α + j))) / (α + y)) hr hd (fun y _ => nn _ y) (by simp only [Finset.Ico_self, Finset.prod_empty]; exact one_div_pos.mpr (p _))
  have t := t.congr' (ev.mono fun x hx => (beta_share hx.1 hx.2 one_pos hr).symm)
  have e : pathShare (fun j => (j : ℝ) / (α + j)) (fun e y => (∏ j ∈ Finset.Ico e y, ((j : ℝ) / (α + j))) / (α + y)) r = earlyShare α r := by
    unfold earlyShare
    split_ifs with he
    · exact first_fails hr he (by simp) (fun y => ⟨nn 0 y, fun hy => by
        rw [Finset.prod_eq_zero (Finset.mem_Ico.mpr ⟨le_rfl, hy⟩ : 0 ∈ _) (by simp), zero_div]⟩) (by simp only [Finset.Ico_self, Finset.prod_empty]; exact one_div_pos.mpr (p _))
    · rfl
  rwa [e] at t

/-- To a point with both 0: `ρ_0` tends to `w`. -/
lemma share_to_corner {w : ℝ} (hA : Tendsto A l (𝓝 0)) (hB : Tendsto B l (𝓝 0)) (hw : Tendsto (fun x => B x / (A x + B x)) l (𝓝 w)) {r : Row} (hr : r.Legal) (ev : ∀ᶠ x in l, 0 < A x ∧ 0 < B x) : Tendsto (fun x => r.share (betaLaw (A x) (B x))) l (𝓝 (cornerShare w r)) := by
  have s : ∀ j : ℕ, Tendsto (fun x => A x + B x + j) l (𝓝 (j : ℝ)) := fun j => by have := (hA.add hB).add_const (j : ℝ); rwa [add_zero, zero_add] at this
  have hrho : ∀ j : ℕ, 1 ≤ j → Tendsto (fun x => rho (A x) (B x) j) l (𝓝 1) := fun j hj => by
    have p : (j : ℝ) ≠ 0 := by positivity
    have := (hB.add_const (j : ℝ)).div (s j) p
    rwa [zero_add, div_self p] at this
  unfold cornerShare
  split_ifs with he hd
  · -- a window from the start without an end
    have h0 : Tendsto (fun x => rho (A x) (B x) 0) l (𝓝 w) := by simpa [rho] using hw
    have t := path_tendsto (P := fun x => rho (A x) (B x)) (N := fun x e y => 1 * mu (A x) (B x) e y) (ρ := fun j => if j = 0 then w else 1) (ν := fun _ _ => 0) (l := l) (r := r) (fun j _ => by
      split_ifs with h
      · subst h; exact h0
      · exact hrho j (Nat.one_le_iff_ne_zero.mpr h)) (fun h => absurd hd h) hr fun h => absurd hd h
    have t := t.congr' (ev.mono fun x hx => (beta_share hx.1 hx.2 one_pos hr).symm)
    have e : pathShare (fun j => if j = 0 then w else 1) (fun _ _ => 0) r = r.share (neverOr w) := by
      unfold pathShare Row.share
      rw [hd, he, chance_neverOr, chance_neverOr]
      simp only [ite_true, div_one]
      have pr : ∀ F : Finset ℕ, ∏ j ∈ F, (if j = 0 then w else 1) = if 0 ∈ F then w else 1 := fun F => by rw [Finset.prod_ite_eq']
      rw [pr, pr]
      rcases Nat.eq_zero_or_pos r.s with h | h
      · rw [h]; simp
      · simp [h, h.ne']
    rwa [e] at t
  · -- one with an end: the first mass is far above the others
    have t := path_tendsto (P := fun x => rho (A x) (B x)) (N := fun x e y => (A x + B x) * mu (A x) (B x) e y) (ρ := fun j => if j = 0 then w else 1) (ν := fun _ y => if y = 0 then 1 else 0) (l := l) (r := r) (fun j _ => by
      split_ifs with h
      · subst h; simpa [rho] using hw
      · exact hrho j (Nat.one_le_iff_ne_zero.mpr h)) (fun _ y _ => by
      rw [he]
      split_ifs with h
      · subst h
        refine (tendsto_const_nhds (x := (1 : ℝ))).congr' (ev.mono fun x hx => ?_)
        have : 0 < A x + B x := add_pos hx.1 hx.2
        simp only [mu, Finset.Ico_self, Finset.prod_empty, Nat.cast_zero, add_zero]; field_simp
      · have y0 : (y : ℝ) ≠ 0 := by exact_mod_cast h
        -- `∏ ρ` stays below 1
        have up : Tendsto (fun x => (A x + B x) * (1 / (A x + B x + y))) l (𝓝 0) := by
          have := (hA.add hB).mul ((tendsto_const_nhds (x := (1 : ℝ))).div (s y) y0)
          simpa using this
        refine squeeze_zero' (ev.mono fun x hx => ?_) (ev.mono fun x hx => ?_) up
        · have : 0 < A x + B x := add_pos hx.1 hx.2
          exact mul_nonneg this.le (div_nonneg (Finset.prod_nonneg fun j _ => (rho_mem hx.1 hx.2 j).1.le) (by positivity))
        · have : 0 < A x + B x := add_pos hx.1 hx.2
          exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right (Finset.prod_le_one₀ (fun j _ => (rho_mem hx.1 hx.2 j).1.le) fun j _ => (rho_mem hx.1 hx.2 j).2.le) (by positivity)) this.le) hr
      fun hd => window_sum_pos (fun _ y => if y = 0 then (1 : ℝ) else 0) hr hd (fun y _ => by split_ifs <;> norm_num) (by simp [he])
    have t := t.congr' (ev.mono fun x hx => (beta_share hx.1 hx.2 (add_pos hx.1 hx.2) hr).symm)
    have e : pathShare (fun j => if j = 0 then w else 1) (fun _ y => if y = 0 then 1 else 0) r = r.share (neverOr 0) := by
      have e2 : pathShare (fun j => if j = 0 then w else 1) (fun _ y => if y = 0 then 1 else 0) r = pathShare (fun _ => 0) (fun _ y => if y = 0 then 1 else 0) r := by unfold pathShare; simp only [hd, ite_false]
      rw [e2]
      exact first_fails hr he rfl (fun y => ⟨by split_ifs <;> norm_num, fun hy => by simp [hy.ne']⟩) (by simp)
    rwa [e] at t
  · -- entered later
    have he1 : 1 ≤ r.e := Nat.one_le_iff_ne_zero.mpr he
    have t := path_tendsto (P := fun x => rho (A x) (B x)) (N := fun x e y => 1 * mu (A x) (B x) e y) (ρ := fun _ => 1) (ν := fun _ y => 1 / (y : ℝ)) (l := l) (r := r) (fun j hj => hrho j (he1.trans hj)) (fun _ y hy => by
      have y0 : (y : ℝ) ≠ 0 := by have : 1 ≤ y := he1.trans hy
                                  positivity
      have h1 : Tendsto (fun x => ∏ j ∈ Finset.Ico r.e y, rho (A x) (B x) j) l (𝓝 1) := by
        have := tendsto_finsetProd (Finset.Ico r.e y) fun j hj => hrho j (he1.trans (Finset.mem_Ico.mp hj).1)
        simpa using this
      simp only [one_mul, mu]; exact h1.div (s y) y0) hr
      fun hd => window_sum_pos (fun _ y => 1 / (y : ℝ)) hr hd (fun y _ => by positivity) (one_div_pos.mpr (Nat.cast_pos.mpr he1))
    have t := t.congr' (ev.mono fun x hx => (beta_share hx.1 hx.2 one_pos hr).symm)
    have e : pathShare (fun _ => 1) (fun _ y => 1 / (y : ℝ)) r = heavyShare (fun y => 1 / (y : ℝ)) r := by
      unfold pathShare heavyShare; simp only [Finset.prod_const_one, one_mul, sub_self]
    rwa [e] at t

/-- To `α + β = ∞`, along a way on which `ρ_0` tends to `q`. -/
lemma share_to_geo {q : ℝ} (hS : Tendsto (fun x => A x + B x) l atTop) (hq : Tendsto (fun x => B x / (A x + B x)) l (𝓝 q)) (q0 : 0 ≤ q) {r : Row} (hr : r.Legal) (ev : ∀ᶠ x in l, 0 < A x ∧ 0 < B x) : Tendsto (fun x => r.share (betaLaw (A x) (B x))) l (𝓝 (geoShare q r)) := by
  have far : ∀ j : ℕ, Tendsto (fun x => (j : ℝ) / (A x + B x)) l (𝓝 0) := fun j => tendsto_const_nhds.div_atTop hS
  have hrho : ∀ j : ℕ, Tendsto (fun x => rho (A x) (B x) j) l (𝓝 q) := fun j => by
    have := (hq.add (far j)).div ((far j).const_add 1) (by norm_num)
    rw [add_zero, add_zero, div_one] at this
    refine this.congr' (ev.mono fun x hx => ?_)
    have s0 : 0 < A x + B x := add_pos hx.1 hx.2
    simp only [Pi.div_apply]; unfold rho; field_simp
  have t := path_tendsto (P := fun x => rho (A x) (B x)) (N := fun x e y => (A x + B x) * mu (A x) (B x) e y) (ρ := fun _ => q) (ν := fun e y => q ^ (y - e)) (l := l) (r := r) (fun j _ => hrho j) (fun _ y hy => by
    have h1 : Tendsto (fun x => ∏ j ∈ Finset.Ico r.e y, rho (A x) (B x) j) l (𝓝 (q ^ (y - r.e))) := by
      have := tendsto_finsetProd (Finset.Ico r.e y) fun j _ => hrho j
      rwa [Finset.prod_const, Nat.card_Ico] at this
    have h2 := h1.div ((far y).const_add 1) (by norm_num)
    rw [add_zero, div_one] at h2
    refine h2.congr' (ev.mono fun x hx => ?_)
    have s0 : 0 < A x + B x := add_pos hx.1 hx.2
    simp only [Pi.div_apply]; unfold mu; field_simp) hr
    fun hd => window_sum_pos (fun e y => q ^ (y - e)) hr hd (fun y _ => pow_nonneg q0 _) (by simp)
  exact t.congr' (ev.mono fun x hx => (beta_share hx.1 hx.2 (add_pos hx.1 hx.2) hr).symm)

/-- At `q = 0` all of the mass is at the entry. -/
lemma geoShare_zero {r : Row} (h : r.e < r.s) : geoShare 0 r = 0 := by
  unfold geoShare pathShare
  split_ifs with hd hb
  · rw [Finset.prod_const, Nat.card_Ico, zero_pow (by omega), zero_mul]
  · rw [Finset.prod_const, Nat.card_Ico, zero_pow (by omega), zero_mul]
  · rw [Finset.sum_eq_zero fun y hy => zero_pow (by have := (Finset.mem_Icc.mp hy).1; omega), zero_div]

end

end Surpyval.CountsWindowBeta
