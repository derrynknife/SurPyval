import SurpyvalProofs.RingCount
import SurpyvalProofs.Brackets

/-!
# From end to end

Theorem 4 of `docs/proofs/turning_count.rst`: where a ring holds at least as many changes of the sign of the slope as its count says that it has level points, each change holds exactly one and there is no other (`ring_settles`). Then the peaks are the changes from above 0 to below 0
(`peaks_in_rings`, `peaks_by_rings`).
-/

open Set Filter Topology

namespace Surpyval

/-- The slope of the curve is above 0 at the shape `b`, and below 0. -/
def Rising (rows : List Row) (b : ℝ) : Prop := ∀ k, 0 < k → rateSum rows b k = 0 → 0 < lineSum rows 0 b k
def Falling (rows : List Row) (b : ℝ) : Prop := ∀ k, 0 < k → rateSum rows b k = 0 → lineSum rows 0 b k < 0

/-- There is a level point at the shape `b`. -/
def LevelAt (rows : List Row) (b : ℝ) : Prop := ∃ k, 0 < k ∧ FlatAt rows b k

/-- There is a best rate at the shape `b`. -/
def HasBest (rows : List Row) (b : ℝ) : Prop := ∃ k, 0 < k ∧ rateSum rows b k = 0

lemma HasBest.not_level {rows : List Row} {b : ℝ} (hs : Rising rows b ∨ Falling rows b) : ¬LevelAt rows b := by
  rintro ⟨k, hk, f0, f1⟩
  have f1 : lineSum rows 0 b k = 0 := f1 0
  rcases hs with s | s
  · have := s k hk f0; linarith
  · have := s k hk f0; linarith

namespace RingTurns

open Complex
open scoped Real ComplexConjugate

/-- The shapes of a ring: those on the axis inside. -/
def shapesIn (D : Set ℂ) (β : ℂ → ℂ) : Set ℝ := {b | ∃ x : ℝ, (x : ℂ) ∈ D ∧ (β x).re = b}

/-- **Theorem 4, one ring.** The count of the ring says that it has `N` level points. The known points `e 0 < e 1 < ... < e n` have at least `N` pairs `i` of neighbours in the ring with slopes of different signs. Then there is exactly one level point between the two of each pair, a simple one, and there is no other in the ring. -/
theorem ring_settles {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {D : Set ℂ} {γ : ℝ → ℂ} {β κ : ℂ → ℂ} (C : Chart D γ β κ) {r : ℝ} (G : Good rows γ β κ r)
    {u : ℂ → ℂ} (au : AnalyticOnNhd ℂ u D) (hu : ∀ v ∈ D, ‖u v‖ < r ∧ cRate rows (β v) (exp (κ v + u v)) = 0)
    (real : ∀ x : ℝ, (x : ℂ) ∈ D → β x = ((β x).re : ℂ) ∧ 0 < (β x).re ∧ κ x + u x = ((κ x + u x).re : ℂ) ∧ rateSum rows (β x).re (Real.exp (κ x + u x).re) = 0)
    {γ' : ℝ → ℂ} (once : Turns γ' 1) (H : ℝ → ℂ) (hH : ∀ θ, H θ = γ' θ * (deriv β (γ θ) * cAlong rows 0 1 (β (γ θ)) (exp (κ (γ θ) + u (γ θ)))))
    (H0 : ∀ θ, H θ ≠ 0) {N : ℕ} (count : Turns H (N + 1))
    (e : ℕ → ℝ) {n : ℕ} (order : ∀ i < n, e i < e (i + 1)) (B : Finset ℕ) (hB : ∀ i ∈ B, i < n ∧ e i ∈ shapesIn D β ∧ e (i + 1) ∈ shapesIn D β)
    (change : ∀ i ∈ B, (Rising rows (e i) ∧ Falling rows (e (i + 1))) ∨ (Falling rows (e i) ∧ Rising rows (e (i + 1)))) (enough : N ≤ B.card) :
    N = B.card ∧ (∀ i ∈ B, OneLevel rows (e i) (e (i + 1)) ∧ ∃! b, b ∈ Ioo (e i) (e (i + 1)) ∧ LevelAt rows b) ∧ (∀ b ∈ shapesIn D β, HasBest rows b) ∧
      (∀ b ∈ shapesIn D β, LevelAt rows b → ∃ i ∈ B, b ∈ Ioo (e i) (e (i + 1))) ∧ ∀ v ∈ D, cAlong rows 0 1 (β v) (exp (κ v + u v)) = 0 → analyticOrderNatAt (fun v => cAlong rows 0 1 (β v) (exp (κ v + u v))) v = 1 := by
  obtain ⟨ag, cnt, -, -⟩ := ring_counts h C G au hu once H hH
  obtain ⟨Z, hZ, one, T⟩ := cnt H0
  set m : ℂ → ℕ := fun v => analyticOrderNatAt (fun v => cAlong rows 0 1 (β v) (exp (κ v + u v))) v with hm
  have eN : ∑ v ∈ Z, m v = N := by have := T.unique count; push_cast at this; exact_mod_cast add_right_cancel this
  set g : ℝ → ℝ := fun x => lineSum rows 0 (β x).re (Real.exp (κ x + u x).re) with hg
  have gc : ∀ x : ℝ, (x : ℂ) ∈ D → cAlong rows 0 1 (β x) (exp (κ x + u x)) = (g x : ℝ) := fun x hx => by
    obtain ⟨e1, p, e2, -⟩ := real x hx
    conv_lhs => rw [e1, e2, ← ofReal_exp, ← ofReal_zero, cAlong_real h p]
  have cg : ∀ x : ℝ, (x : ℂ) ∈ D → ContinuousAt (fun x : ℝ => (cAlong rows 0 1 (β x) (exp (κ x + u x))).re) x := fun x hx =>
    continuous_re.continuousAt.comp ((ag x hx).continuousAt.comp_of_eq continuous_ofReal.continuousAt rfl)
  have cb : ∀ x : ℝ, (x : ℂ) ∈ D → ContinuousAt (fun x : ℝ => (β x).re) x := fun x hx =>
    continuous_re.continuousAt.comp ((C.shape x hx).continuousAt.comp_of_eq continuous_ofReal.continuousAt rfl)
  have seg : ∀ x y z : ℝ, (x : ℂ) ∈ D → (y : ℂ) ∈ D → z ∈ Icc x y → (z : ℂ) ∈ D := fun x y z hx hy hz => by
    have cv : Convex ℝ {x : ℝ | (x : ℂ) ∈ D} := C.loop.convex.linear_preimage ofRealCLM.toLinearMap
    exact cv.ordConnected.out hx hy hz
  -- a level point is a zero
  have zero : ∀ x : ℝ, (x : ℂ) ∈ D → LevelAt rows (β x).re → (x : ℂ) ∈ Z := fun x hx ⟨k, hk, f0, f1⟩ => by
    obtain ⟨-, p, -, z⟩ := real x hx
    have t := best_rate h hs p z
    have ek : k = Real.exp (κ x + u x).re := by
      by_contra ne
      rcases lt_or_gt_of_ne (fun e => ne (by rw [← e, Real.exp_log hk]) : Real.log k ≠ (κ x + u x).re) with lt | lt
      · have := t.2.1 _ lt; rw [Real.exp_log hk] at this; exact this.ne' f0
      · have := t.2.2 _ lt; rw [Real.exp_log hk] at this; exact this.ne f0
    refine (hZ x).mpr ⟨hx, ?_⟩
    rw [gc x hx]
    have : g x = 0 := by have := f1 0; rw [ek] at this; exact this
    rw [this, ofReal_zero]
  have ne : ∀ i ∈ B, ¬LevelAt rows (e i) ∧ ¬LevelAt rows (e (i + 1)) := fun i hi =>
    ⟨HasBest.not_level ((change i hi).imp And.left And.left), HasBest.not_level ((change i hi).symm.imp And.right And.right)⟩
  -- the pairs do not meet
  have up : ∀ i j, i ≤ j → j ≤ n → e i ≤ e j := fun i j hij => by
    induction j, hij using Nat.le_induction with
    | base => exact fun _ => le_rfl
    | succ j _ ih => exact fun hj => (ih (by omega)).trans (order j (by omega)).le
  let P : ℕ → Set ℂ := fun i => {v | ∃ x : ℝ, v = x ∧ (β x).re ∈ Ioo (e i) (e (i + 1))}
  have apart : ∀ i ∈ B, ∀ j ∈ B, i ≠ j → Disjoint (P i) (P j) := fun i hi j hj hij => by
    rw [Set.disjoint_left]
    rintro v ⟨x, rfl, h1⟩ ⟨y, exy, h2⟩
    rw [← ofReal_injective exy] at h2
    rcases lt_or_gt_of_ne hij with k | k
    · have := up (i + 1) j k (hB j hj).1.le; linarith [h1.2, h2.1]
    · have := up (j + 1) i k (hB i hi).1.le; linarith [h2.2, h1.1]
  -- each pair holds one
  have holds : ∀ i ∈ B, ∃ z ∈ Z, z ∈ P i := fun i hi => by
    obtain ⟨hin, ⟨x, hx, ex⟩, ⟨y, hy, ey⟩⟩ := hB i hi
    have lt := order i hin
    have xy : x < y := by
      by_contra hc
      rcases (not_lt.mp hc).eq_or_lt with k | k
      · rw [← ex, ← ey, k] at lt; exact lt_irrefl _ lt
      · have := C.rises y x hy hx k; rw [ex, ey] at this; linarith
    have cI : ContinuousOn g (Icc x y) := fun z hz => by
      have hz' := seg x y z hx hy hz
      refine ((cg z hz').continuousWithinAt.congr (fun w hw => ?_) ?_)
      · rw [gc w (seg x y w hx hy hw)]; simp
      · rw [gc z hz']; simp
    have sx : (0 < g x ∧ g y < 0) ∨ (g x < 0 ∧ 0 < g y) := by
      obtain ⟨-, -, -, zx⟩ := real x hx
      obtain ⟨-, -, -, zy⟩ := real y hy
      rw [ex] at zx; rw [ey] at zy
      have e1 : g x = lineSum rows 0 (e i) (Real.exp (κ x + u x).re) := by rw [← ex]
      have e2 : g y = lineSum rows 0 (e (i + 1)) (Real.exp (κ y + u y).re) := by rw [← ey]
      rw [e1, e2]
      exact (change i hi).imp (fun s => ⟨s.1 _ (Real.exp_pos _) zx, s.2 _ (Real.exp_pos _) zy⟩) fun s => ⟨s.1 _ (Real.exp_pos _) zx, s.2 _ (Real.exp_pos _) zy⟩
    obtain ⟨z, hz, gz⟩ : ∃ z ∈ Icc x y, g z = 0 := by
      rcases sx with s | s
      · exact intermediate_value_Icc' xy.le cI ⟨s.2.le, s.1.le⟩
      · exact intermediate_value_Icc xy.le cI ⟨s.1.le, s.2.le⟩
    have hzD := seg x y z hx hy hz
    refine ⟨z, (hZ z).mpr ⟨hzD, by rw [gc z hzD, gz, ofReal_zero]⟩, z, rfl, ?_, ?_⟩
    · rw [← ex]
      refine C.rises x z hx hzD (lt_of_le_of_ne hz.1 fun k => ?_)
      rw [← k] at gz; rcases sx with s | s <;> linarith [s.1]
    · rw [← ey]
      refine C.rises z y hzD hy (lt_of_le_of_ne hz.2 fun k => ?_)
      rw [k] at gz; rcases sx with s | s <;> linarith [s.2]
  obtain ⟨all, uni, simple, every⟩ := Turning.brackets_hold_one one apart holds (by rw [eN]; exact enough)
  have best : ∀ b ∈ shapesIn D β, HasBest rows b := by
    rintro b ⟨x, hx, rfl⟩
    exact ⟨_, Real.exp_pos _, (real x hx).2.2.2⟩
  refine ⟨eN ▸ all, fun i hi => ?_, best, ?_, fun v hv z => simple v ((hZ v).mpr ⟨hv, z⟩)⟩
  · obtain ⟨hin, ⟨x, hx, ex⟩, ⟨y, hy, ey⟩⟩ := hB i hi
    have lt := order i hin
    have xy : x ≤ y := by
      by_contra hc
      have := C.rises y x hy hx (not_le.mp hc); rw [ex, ey] at this; linarith
    have cover : ∀ b ∈ Icc (e i) (e (i + 1)), ∃ z : ℝ, (z : ℂ) ∈ D ∧ (β z).re = b := fun b hb => by
      obtain ⟨z, hz, ez⟩ := intermediate_value_Icc xy (fun z hz => (cb z (seg x y z hx hy hz)).continuousWithinAt) (by rw [ex, ey]; exact hb)
      exact ⟨z, seg x y z hx hy hz, ez⟩
    have inside : ∀ b ∈ Icc (e i) (e (i + 1)), LevelAt rows b → ∃ z : ℝ, (β z).re = b ∧ (z : ℂ) ∈ Z ∧ (z : ℂ) ∈ P i := fun b hb l => by
      obtain ⟨z, hz, ez⟩ := cover b hb
      refine ⟨z, ez, zero z hz (by rw [ez]; exact l), z, rfl, ?_⟩
      rw [ez]
      exact ⟨lt_of_le_of_ne hb.1 fun k => (ne i hi).1 (k ▸ l), lt_of_le_of_ne hb.2 fun k => (ne i hi).2 (k ▸ l)⟩
    have only : ∀ b ∈ Icc (e i) (e (i + 1)), ∀ b' ∈ Icc (e i) (e (i + 1)), LevelAt rows b → LevelAt rows b' → b = b' := fun b hb b' hb' l l' => by
      obtain ⟨z, ez, z1, z2⟩ := inside b hb l
      obtain ⟨z', ez', z1', z2'⟩ := inside b' hb' l'
      have := (uni i hi).unique ⟨z1, z2⟩ ⟨z1', z2'⟩
      rw [← ez, ← ez', ofReal_injective this]
    refine ⟨⟨by rw [← ex]; exact (real x hx).2.1, lt, fun b hb => ?_, only, fun k hk f => (ne i hi).1 ⟨k, hk, f⟩, fun k hk f => (ne i hi).2 ⟨k, hk, f⟩⟩, ?_⟩
    · obtain ⟨z, hz, ez⟩ := cover b hb
      exact best b ⟨z, hz, ez⟩
    · obtain ⟨v, hv, z, rfl, hz⟩ := holds i hi
      obtain ⟨hzD, e0⟩ := (hZ z).mp hv
      refine ⟨(β z).re, ⟨hz, _, Real.exp_pos _, (flat_iff 0).mpr ⟨(real z hzD).2.2.2, ?_⟩⟩, fun b hb => (only _ ⟨hz.1.le, hz.2.le⟩ b ⟨hb.1.1.le, hb.1.2.le⟩ ?_ hb.2).symm⟩
      · rw [gc z hzD] at e0; exact_mod_cast e0
      · refine ⟨_, Real.exp_pos _, (flat_iff 0).mpr ⟨(real z hzD).2.2.2, ?_⟩⟩
        rw [gc z hzD] at e0; exact_mod_cast e0
  · rintro b ⟨x, hx, rfl⟩ l
    obtain ⟨i, hi, y, exy, k⟩ := every x (zero x hx l)
    rw [← ofReal_injective exy] at k
    exact ⟨i, hi, k⟩

end RingTurns

section ends

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says)
include h hs

/-- Where the slope goes from above 0 to below 0 and there is a best rate all the way, there is a level point on the way. -/
lemma level_between {φ u v : ℝ} (hu : 0 < u) (huv : u ≤ v) (best : ∀ b ∈ Icc u v, HasBest rows b) (goes : GoesOver rows φ u v) : ∃ b ∈ Icc u v, LevelAt rows b := by
  have ex : ∀ b, ∃ c, b ∈ Icc u v → rateSum rows b (Real.exp c) = 0 := fun b => by
    by_cases hb : b ∈ Icc u v
    · obtain ⟨k, hk, e⟩ := best b hb
      exact ⟨Real.log k, fun _ => by rw [Real.exp_log hk]; exact e⟩
    · exact ⟨0, fun h => absurd h hb⟩
  choose K hK using ex
  have pos : ∀ b ∈ Icc u v, 0 < b := fun b hb => hu.trans_le hb.1
  have contK := curve_continuous h hs pos hK
  have cont : ContinuousOn (fun b => lineSum rows φ b (Real.exp (K b))) (Icc u v) := fun b hb =>
    ContinuousAt.comp_continuousWithinAt (f := fun b => (b, K b)) (g := fun x : ℝ × ℝ => lineSum rows φ x.1 (Real.exp x.2)) (near_line (pos b hb) h φ) (continuousWithinAt_id.prodMk (contK b hb))
  have a := goes.1 _ (Real.exp_pos _) (hK u ⟨le_rfl, huv⟩)
  have b := goes.2 _ (Real.exp_pos _) (hK v ⟨huv, le_rfl⟩)
  obtain ⟨x, hx, e⟩ := intermediate_value_Icc' huv cont ⟨b.le, a.le⟩
  exact ⟨x, hx, _, Real.exp_pos _, (flat_iff φ).mpr ⟨hK x hx, e⟩⟩

/-- **Theorem 4: from one end to another.** Points `e 0 < e 1 < ... < e N` are known, and a set `A` of shapes, all those in the rings, on which every level point is between two neighbours `e i`, `e (i + 1)` that hold no other (`ring_settles`). The stretch in question is from `e m` to `e n`; the rings can reach beyond it. Each stretch between neighbours there is in `A`,
or has no level point, or is a strip of `CurvePeaks`. Then there are exactly as many peaks with a shape from `e m` to `e n` as stretches of the first and the last kind on which the slope goes from above 0 to below 0. -/
theorem peaks_in_rings (e φ : ℕ → ℝ) {m n N : ℕ} (hn : m < n) (hN : n ≤ N) (order : ∀ i < N, e i < e (i + 1)) (start : 0 < e m)
    (A : Set ℝ) (best : ∀ b ∈ A, HasBest rows b) (settled : ∀ b ∈ A, LevelAt rows b → ∃ i < N, b ∈ Ioo (e i) (e (i + 1)) ∧ OneLevel rows (e i) (e (i + 1)))
    (strips : ∀ i, m ≤ i → i < n → Icc (e i) (e (i + 1)) ⊆ A ∨ FirstKind rows (e i) (e (i + 1)) ∨ CurvedStrip rows (φ i) (e i) (e (i + 1))) :
    {p : ℝ × ℝ | IsPeak rows p.1 p.2 ∧ p.2 ∈ Icc (e m) (e n)}.encard =
      {i | m ≤ i ∧ i < n ∧ (Icc (e i) (e (i + 1)) ⊆ A ∨ CurvedStrip rows (φ i) (e i) (e (i + 1))) ∧ GoesOver rows (φ i) (e i) (e (i + 1))}.encard := by
  have up : ∀ i j, i ≤ j → j ≤ N → e i ≤ e j := fun i j hij => by
    induction j, hij using Nat.le_induction with
    | base => exact fun _ => le_rfl
    | succ j _ ih => exact fun hj => (ih (by omega)).trans (order j (by omega)).le
  -- a stretch in the rings with a level point holds one
  have single : ∀ i < N, Icc (e i) (e (i + 1)) ⊆ A → ∀ b ∈ Icc (e i) (e (i + 1)), LevelAt rows b → OneLevel rows (e i) (e (i + 1)) := fun i hi sub b hb l => by
    obtain ⟨j, hj, k, o⟩ := settled b (sub hb) l
    rcases lt_trichotomy i j with c | c | c
    · have := up (i + 1) j c hj.le; linarith [hb.2, k.1]
    · rw [c]; exact o
    · have := up (j + 1) i c hi.le; linarith [hb.1, k.2]
  refine peaks_in_stretches e hn (fun i _ hi => order i (hi.trans_le hN)) _ (fun i hm hi g => ?_) fun i hm hi hno alpha beta hp hb => ?_
  · have hi := hi.trans_le hN
    rcases g.1 with k | k
    · obtain ⟨b, hb, l⟩ := level_between h hs (start.trans_le (up m i hm hi.le)) (order i hi).le (fun b hb => best b (k hb)) g.2
      exact (peaks_on_one_level h hs (single i hi k b hb l)).1 g.2
    · exact (peaks_on_strip h hs k).1 g.2
  · have l : LevelAt rows beta := ⟨_, mul_pos hp.2.1 (Real.rpow_pos_of_pos hp.1 _), peak_flatAt h hp⟩
    rcases strips i hm hi with k | k | k
    · exact (peaks_on_one_level h hs (single i (hi.trans_le hN) k beta hb l)).2 (fun g => hno ⟨Or.inl k, g⟩) _ _ hp hb
    · obtain ⟨q, hq, f⟩ := l; exact k beta hb q hq f
    · exact (peaks_on_strip h hs k).2 (fun g => hno ⟨Or.inr k, g⟩) _ _ hp hb

/-- **All the peaks**: with no level point before `e 0` or after `e n` there is no other. -/
theorem peaks_by_rings (e φ : ℕ → ℝ) {n : ℕ} (hn : 0 < n) (order : ∀ i < n, e i < e (i + 1)) (start : 0 < e 0) (small : ∀ b k, 0 < b → b < e 0 → 0 < k → ¬FlatAt rows b k) (large : ∀ b k, e n < b → 0 < k → ¬FlatAt rows b k)
    (A : Set ℝ) (best : ∀ b ∈ A, HasBest rows b) (settled : ∀ b ∈ A, LevelAt rows b → ∃ i < n, b ∈ Ioo (e i) (e (i + 1)) ∧ OneLevel rows (e i) (e (i + 1)))
    (strips : ∀ i < n, Icc (e i) (e (i + 1)) ⊆ A ∨ FirstKind rows (e i) (e (i + 1)) ∨ CurvedStrip rows (φ i) (e i) (e (i + 1))) :
    {p : ℝ × ℝ | IsPeak rows p.1 p.2}.encard =
      {i | i < n ∧ (Icc (e i) (e (i + 1)) ⊆ A ∨ CurvedStrip rows (φ i) (e i) (e (i + 1))) ∧ GoesOver rows (φ i) (e i) (e (i + 1))}.encard := by
  have := peaks_in_rings h hs e φ hn le_rfl order start A best settled fun i _ => strips i
  simp only [Nat.zero_le, true_and] at this
  rw [← this]
  congr 1
  ext q
  refine ⟨fun hq => ⟨hq, ?_⟩, fun hq => hq.1⟩
  have hq : IsPeak rows q.1 q.2 := hq
  have flat := peak_flatAt h hq
  have k0 : 0 < q.2 * q.1 ^ (-q.2) := mul_pos hq.2.1 (Real.rpow_pos_of_pos hq.1 _)
  exact ⟨by by_contra hc; exact small _ _ hq.2.1 (not_le.mp hc) k0 flat, by by_contra hc; exact large _ _ (not_le.mp hc) k0 flat⟩

end ends

end Surpyval

#print axioms Surpyval.RingTurns.ring_settles
#print axioms Surpyval.peaks_in_rings
#print axioms Surpyval.peaks_by_rings
