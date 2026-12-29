import SurpyvalProofs.TruncatedLimitsReached

/-!
# The ceilings for steep members

For **Theorem 12** of `docs/proofs/truncated.rst`, "Steep members": a member is taken by its steepness `a` and its mode `m`, `m ≤ m₂`, and a row starts at `p` after some `c`, `c` in its window and `m₂ ≤ c`. The page's (i) to (v) are ceilings of what the row adds
(`steep_range`, `steep_known`, `steep_share_known`, `steep_share_range`, `start_*`); and where the losses at `a = A` are at least what the terms that grow gain, the ceiling at `A` holds for every `a ≥ A` (`steeper_no_higher`), and for a mode ever farther off
(`farther_no_higher`). The mirror image is `TruncatedLosses.add_flip`.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedSteepCeilings

open TruncatedDefinitions TruncatedRates TruncatedLimitsRight TruncatedGather

variable {L : Law}

/-- The place of the time `y` for the member with the steepness `a` and the mode `m`. -/
def at' (a m y : ℝ) : ℝ := a * (y - m)

lemma place_at (a m y : ℝ) : a * y + -(a * m) = at' a m y := by unfold at'; ring

/-- The chance to live on. -/
noncomputable def live (L : Law) (z : ℝ) : ℝ := 1 - L.F z

lemma live_pos (z : ℝ) : 0 < live L z := sub_pos.mpr (L.F_lt_one z)

lemma deriv_live (z : ℝ) : HasDerivAt (fun z => -log (live L z)) (haz L z) z := by
  have := (((L.deriv z).const_sub 1).log (live_pos (L := L) z).ne').neg
  exact this.congr_deriv (by change -(-L.f z / (1 - L.F z)) = L.f z / (1 - L.F z); ring)

/-- What a range loses from `c` to `p`: minus the log of the chance to live from `c` to `p`. -/
noncomputable def lossRange (L : Law) (a m c p : ℝ) : ℝ := log (live L (at' a m c)) - log (live L (at' a m p))

/-- The hazard's integral, and so it rises with the place. -/
lemma loss_shift (h : Tame L) {z z' D : ℝ} (hD : 0 ≤ D) (hz : z ≤ z') : log (live L z) - log (live L (z + D)) ≤ log (live L z') - log (live L (z' + D)) := by
  have mono : Monotone fun z => log (live L z) - log (live L (z + D)) := by
    refine monotone_of_hasDerivAt_nonneg (f' := fun z => haz L (z + D) - haz L z) (fun z => ?_) fun z => sub_nonneg.mpr (h.haz_mono (by linarith))
    have a := deriv_live (L := L) z
    have b := (deriv_live (L := L) (z + D)).comp_add_const z D
    refine ((a.neg.sub b.neg).congr_deriv (by ring)).congr_of_eventuallyEq (.of_forall fun z => ?_)
    simp
  exact mono hz

lemma lossRange_mode (h : Tame L) {a m m₂ c p : ℝ} (ha : 0 < a) (hm : m ≤ m₂) (hcp : c ≤ p) : lossRange L a m₂ c p ≤ lossRange L a m c p := by
  have := loss_shift h (z := at' a m₂ c) (z' := at' a m c) (D := a * (p - c)) (mul_nonneg ha.le (by linarith)) (by unfold at'; nlinarith)
  have e : ∀ m, at' a m c + a * (p - c) = at' a m p := fun m => by unfold at'; ring
  rwa [e, e] at this

/-- **(i) A range** that starts at `p`, `c` in its window before `p`: at most minus the integral of the hazard from `c` to `p`, for the mode `m₂` and so for every mode before it. -/
theorem steep_range (h : Tame L) {row : LineRow} (hL : Fair row) {a m m₂ c p : ℝ} (ha : 0 < a) (hm : m ≤ m₂) (hs : ∀ y, row.seen ≠ .at y) (hp : row.starts = p) (hl : row.l ≤ c) (hcp : c ≤ p) :
    L.add a (-(a * m)) row ≤ row.n * -lossRange L a m₂ c p := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact absurd rfl (hs y)
  | within p' q =>
    obtain rfl : p' = p := hp
    have hpq := hL.range _ _ rfl
    have m1 := L.upTo_strictMono ha (-(a * m))
    have up : ∀ x : ℝ, L.upTo a (-(a * m)) x = 1 - live L (at' a m x) := fun x => by rw [Law.upTo_coe, place_at]; unfold live; ring
    have c1 := m1.monotone hl
    have c2 := m1.monotone (show q ≤ r from hL.last)
    have c3 := m1 hpq
    have c4 := L.upTo_le_one a (-(a * m)) q
    rw [up] at c1 c3
    have s1 := live_pos (L := L) (at' a m c); have s2 := live_pos (L := L) (at' a m p)
    have s3 : live L (at' a m p) ≤ live L (at' a m c) := by have := L.mono.monotone (show at' a m c ≤ at' a m p by unfold at'; nlinarith); unfold live; linarith
    refine mul_le_mul_of_nonneg_left ?_ hL.weight.le
    refine le_trans ?_ (neg_le_neg (lossRange_mode h ha hm hcp))
    have w := L.chance_pos ha (-(a * m)) hL.window
    have e := L.chance_pos ha (-(a * m)) hpq
    simp only [Law.seen]
    rw [← log_div e.ne' w.ne', lossRange, neg_sub, ← log_div s2.ne' s1.ne']
    refine log_le_log (div_pos e w) ?_
    -- `(x - e) / (y - e) ≤ x / y`
    have k := sub_div_sub_le (x := live L (at' a m p)) (y := live L (at' a m c)) (e := 1 - L.upTo a (-(a * m)) q) (by linarith) s3 (by linarith)
    refine le_trans ?_ k
    have e1 : live L (at' a m p) - (1 - L.upTo a (-(a * m)) q) = L.chance a (-(a * m)) p q := by unfold Law.chance; rw [up]; ring
    have e2 : live L (at' a m c) - (1 - L.upTo a (-(a * m)) q) ≤ L.chance a (-(a * m)) l r := by unfold Law.chance; dsimp only at c1; linarith
    rw [e1]; exact div_le_div_of_nonneg_left e.le (by linarith) e2

/-- The log of the density. -/
noncomputable def top (L : Law) (z : ℝ) : ℝ := log (L.f z)

/-- What a failure at a known time loses from `w` to `p`. -/
noncomputable def lossKnown (L : Law) (a m w p : ℝ) : ℝ := top L (at' a m w) - top L (at' a m p)

/-- The density falls faster farther out, and from 0 on. -/
lemma top_facts (h : Tame L) : (∀ z z' D : ℝ, 0 ≤ D → z ≤ z' → top L z - top L (z + D) ≤ top L z' - top L (z' + D)) ∧ ∀ z z', 0 ≤ z → z ≤ z' → top L z' ≤ top L z := by
  obtain ⟨ψ, hc, h0⟩ := h.shape
  have d : ∀ z, HasDerivAt (top L) (ψ z) z := fun z => ((hc.slope z).log (L.pos z).ne').congr_deriv (by have := (L.pos z).ne'; field_simp)
  refine ⟨fun z z' D hD hz => ?_, fun z z' h1 h2 => log_le_log (L.pos _) (h.falls h1 (mem_Ici.mpr (h1.trans h2)) h2)⟩
  have mono : Monotone fun z => top L z - top L (z + D) :=
    monotone_of_hasDerivAt_nonneg (f' := fun z => ψ z - ψ (z + D)) (fun z => (d z).sub ((d (z + D)).comp_add_const z D)) fun z => sub_nonneg.mpr (hc.falls (by linarith))
  exact mono hz

lemma lossKnown_mode (h : Tame L) {a m m₂ w p : ℝ} (ha : 0 < a) (hm : m ≤ m₂) (hcp : w ≤ p) : lossKnown L a m₂ w p ≤ lossKnown L a m w p := by
  have := (top_facts h).1 (at' a m₂ w) (at' a m w) (a * (p - w)) (mul_nonneg ha.le (by linarith)) (by unfold at'; nlinarith)
  have e : ∀ m, at' a m w + a * (p - w) = at' a m p := fun m => by unfold at'; ring
  rwa [e, e] at this

/-- **(ii) An exact failure** at `p`: from `c` half-way to `p` the density is at least that half-way. -/
theorem steep_known (h : Tame L) {a m m₂ c p n : ℝ} {l r : EReal} (hL : Fair ⟨.at p, l, r, n⟩) (ha : 0 < a) (hm : m ≤ m₂) (hl : l ≤ c) (hc : m₂ ≤ c) (hcp : c < p) :
    L.add a (-(a * m)) ⟨.at p, l, r, n⟩ ≤ n * (log (2 / (p - c)) - lossKnown L a m₂ ((c + p) / 2) p) := by
  set w := (c + p) / 2 with hw
  have cw : c < w := by rw [hw]; linarith
  have wp : w < p := by rw [hw]; linarith
  have m1 := L.upTo_strictMono ha (-(a * m))
  have win := L.chance_pos ha (-(a * m)) hL.window
  -- the density half-way, all along the first half
  have big : (w - c) * (a * L.f (at' a m w)) ≤ L.chance a (-(a * m)) l r := by
    have c1 := m1.monotone hl
    have c2 := m1.monotone ((EReal.coe_le_coe_iff.mpr wp.le).trans (show (p : EReal) ≤ r from hL.last))
    have d : ∀ y, HasDerivAt (fun y => L.F (at' a m y)) (L.f (at' a m y) * a) y := fun y => by
      have : HasDerivAt (at' a m) a y := by unfold at'; simpa using ((hasDerivAt_id y).sub_const m).const_mul a
      exact (L.deriv _).comp y this
    obtain ⟨y, hy, e⟩ := exists_hasDerivAt_eq_slope _ _ cw (fun x _ => (d x).continuousAt.continuousWithinAt) fun x _ => d x
    rw [eq_div_iff (sub_pos.mpr cw).ne'] at e
    have f : L.f (at' a m w) ≤ L.f (at' a m y) := h.falls (mem_Ici.mpr (by unfold at'; exact mul_nonneg ha.le (by linarith [hy.1]))) (mem_Ici.mpr (by unfold at'; exact mul_nonneg ha.le (by linarith))) (by unfold at'; nlinarith [hy.2])
    rw [Law.upTo_coe, place_at] at c1 c2
    have : (w - c) * (a * L.f (at' a m w)) ≤ (w - c) * (a * L.f (at' a m y)) := by have := sub_pos.mpr cw; gcongr
    unfold Law.chance; linarith
  have f0 := L.pos (at' a m w); have f1 := L.pos (at' a m p)
  refine mul_le_mul_of_nonneg_left ?_ hL.weight.le
  refine le_trans ?_ (sub_le_sub_left (lossKnown_mode h ha hm wp.le) _)
  simp only [Law.seen, Law.dens]
  rw [place_at, ← log_div (mul_pos ha f1).ne' win.ne', lossKnown, top, top]
  have hd : 0 < p - c := by linarith
  have e : log (2 / (p - c)) - (log (L.f (at' a m w)) - log (L.f (at' a m p))) = log (2 / (p - c) * (L.f (at' a m p) / L.f (at' a m w))) := by
    rw [log_mul (by positivity) (by positivity), log_div f1.ne' f0.ne']; ring
  rw [e]
  refine log_le_log (div_pos (mul_pos ha f1) win) ?_
  have h2 : w - c = (p - c) / 2 := by rw [hw]; ring
  rw [h2] at big
  rw [div_le_iff₀ win]
  calc a * L.f (at' a m p) = 2 / (p - c) * (L.f (at' a m p) / L.f (at' a m w)) * ((p - c) / 2 * (a * L.f (at' a m w))) := by field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left big (by positivity)

/-! ## (iv) The share of the stretch from `c` on -/

/-- Beyond the mode the log of the density falls between two times at least as much for a greater steepness and an earlier mode. -/
lemma fall_more (h : Tame L) {a A m m₂ x y : ℝ} (hA : 0 < A) (ha : A ≤ a) (hm : m ≤ m₂) (hx : m₂ ≤ x) (hxy : x ≤ y) : lossKnown L A m₂ x y ≤ lossKnown L a m x y := by
  have a0 : 0 < a := hA.trans_le ha
  have z0 : 0 ≤ at' A m₂ x := mul_nonneg hA.le (by linarith)
  have z1 : at' A m₂ x ≤ at' a m x := by unfold at'; nlinarith [mul_le_mul ha (show x - m₂ ≤ x - m by linarith) (by linarith) a0.le]
  have D : 0 ≤ A * (y - x) := mul_nonneg hA.le (by linarith)
  have k := (top_facts h).1 _ _ _ D z1
  have e : at' A m₂ x + A * (y - x) = at' A m₂ y := by unfold at'; ring
  have g := (top_facts h).2 (at' a m x + A * (y - x)) (at' a m y) (by linarith) (by unfold at'; nlinarith)
  rw [e] at k
  unfold lossKnown; linarith

/-- A bound on the density from its value at `p`, on both sides of `p`. -/
lemma dens_beside (h : Tame L) {a A m m₂ : ℝ} (hA : 0 < A) (ha : A ≤ a) (hm : m ≤ m₂) {x y : ℝ} (hx : m₂ ≤ x) (hxy : x ≤ y) : L.f (at' a m y) * L.f (at' A m₂ x) ≤ L.f (at' a m x) * L.f (at' A m₂ y) := by
  have k := fall_more h hA ha hm hx hxy
  have p1 := L.pos (at' a m x); have p2 := L.pos (at' a m y); have p3 := L.pos (at' A m₂ x); have p4 := L.pos (at' A m₂ y)
  unfold lossKnown top at k
  rw [← log_le_log_iff (by positivity) (by positivity), log_mul p2.ne' p3.ne', log_mul p1.ne' p4.ne']; linarith

/-- The chance of a stretch between two times, compared through the density at a third. -/
lemma chance_scale (A₁ B₁ A₂ B₂ : ℝ) {k x y : ℝ} (hxy : x ≤ y) (hk : ∀ u ∈ Icc x y, L.dens A₁ B₁ u ≤ k * L.dens A₂ B₂ u) : L.F (A₁ * y + B₁) - L.F (A₁ * x + B₁) ≤ k * (L.F (A₂ * y + B₂) - L.F (A₂ * x + B₂)) := by
  have d : ∀ A B u, HasDerivAt (fun u => L.F (A * u + B)) (L.dens A B u) u := fun A B u => by
    have : HasDerivAt (fun u : ℝ => A * u + B) A u := by simpa using ((hasDerivAt_id u).const_mul A).add_const B
    exact ((L.deriv _).comp u this).congr_deriv (by unfold Law.dens; ring)
  have mono : MonotoneOn (fun u => k * L.F (A₂ * u + B₂) - L.F (A₁ * u + B₁)) (Icc x y) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc x y) (fun u _ => (((d A₂ B₂ u).const_mul k).sub (d A₁ B₁ u)).continuousAt.continuousWithinAt) (fun u _ => (((d A₂ B₂ u).const_mul k).sub (d A₁ B₁ u)).differentiableAt.differentiableWithinAt) fun u hu => ?_
    rw [(((d A₂ B₂ u).const_mul k).fun_sub (d A₁ B₁ u)).deriv]; exact sub_nonneg.mpr (hk u (interior_subset hu))
  have := mono ⟨le_rfl, hxy⟩ ⟨hxy, le_rfl⟩ hxy
  simp only at this; linarith

/-- **(iv), an exact failure**: at most its share of the stretch from `c` to `p`, at `a = A` and the mode `m₂`, for every `a ≥ A` and every mode before `m₂`. -/
theorem steep_share_known (h : Tame L) {a A m m₂ c p n : ℝ} {l r : EReal} (hL : Fair ⟨.at p, l, r, n⟩) (hA : 0 < A) (ha : A ≤ a) (hm : m ≤ m₂) (hl : l ≤ c) (hc : m₂ ≤ c) (hcp : c < p) :
    L.add a (-(a * m)) ⟨.at p, l, r, n⟩ ≤ n * (log (L.dens A (-(A * m₂)) p) - log (L.chance A (-(A * m₂)) c p)) := by
  have a0 : 0 < a := hA.trans_le ha
  have dp := L.dens_pos a0 (-(a * m)) p; have dP := L.dens_pos hA (-(A * m₂)) p
  have win := L.chance_pos a0 (-(a * m)) hL.window
  have base := L.chance_pos hA (-(A * m₂)) (EReal.coe_lt_coe_iff.mpr hcp)
  have key : L.chance A (-(A * m₂)) c p ≤ L.dens A (-(A * m₂)) p / L.dens a (-(a * m)) p * L.chance a (-(a * m)) l r := by
    have s : L.chance A (-(A * m₂)) c p ≤ L.dens A (-(A * m₂)) p / L.dens a (-(a * m)) p * L.chance a (-(a * m)) c p := by
      unfold Law.chance; simp only [Law.upTo_coe]
      refine chance_scale A _ a _ hcp.le fun u hu => ?_
      have k := dens_beside h hA ha hm (hc.trans hu.1) hu.2
      rw [div_mul_eq_mul_div, le_div_iff₀ dp]
      simp only [Law.dens, place_at]
      calc A * L.f (at' A m₂ u) * (a * L.f (at' a m p)) = A * a * (L.f (at' a m p) * L.f (at' A m₂ u)) := by ring
        _ ≤ A * a * (L.f (at' a m u) * L.f (at' A m₂ p)) := by gcongr
        _ = _ := by ring
    exact s.trans (mul_le_mul_of_nonneg_left (L.chance_mono a0 _ hl hL.last) (by positivity))
  refine mul_le_mul_of_nonneg_left ?_ hL.weight.le
  simp only [Law.seen]
  rw [← log_div dp.ne' win.ne', ← log_div dP.ne' base.ne']
  refine log_le_log (div_pos dp win) ?_
  rw [div_le_div_iff₀ win base]
  calc L.dens a (-(a * m)) p * L.chance A (-(A * m₂)) c p ≤ L.dens a (-(a * m)) p * (L.dens A (-(A * m₂)) p / L.dens a (-(a * m)) p * L.chance a (-(a * m)) l r) := by gcongr
    _ = _ := by field_simp

/-- **(iv), a range** from `p` to `q`: at most its share of the stretch from `c` to `q`. -/
theorem steep_share_range (h : Tame L) {a A m m₂ c p n : ℝ} {l r q : EReal} (hL : Fair ⟨.within p q, l, r, n⟩) (hA : 0 < A) (ha : A ≤ a) (hm : m ≤ m₂) (hl : l ≤ c) (hc : m₂ ≤ c) (hcp : c < p) :
    L.add a (-(a * m)) ⟨.within p q, l, r, n⟩ ≤ n * (log (L.chance A (-(A * m₂)) p q) - log (L.chance A (-(A * m₂)) c q)) := by
  have a0 : 0 < a := hA.trans_le ha
  have hpq : (p : EReal) < q := hL.range _ _ rfl
  have dp := L.dens_pos a0 (-(a * m)) p; have dP := L.dens_pos hA (-(A * m₂)) p
  set κ := L.dens a (-(a * m)) p / L.dens A (-(A * m₂)) p with hκ
  have κ0 : 0 < κ := div_pos dp dP
  -- before `p` the steeper member has at least `κ` times the density, after it at most
  have near : ∀ u, m₂ ≤ u → u ≤ p → κ * L.dens A (-(A * m₂)) u ≤ L.dens a (-(a * m)) u := fun u h1 h2 => by
    have k := dens_beside h hA ha hm h1 h2
    rw [hκ, div_mul_eq_mul_div, div_le_iff₀ dP]
    simp only [Law.dens, place_at]
    calc a * L.f (at' a m p) * (A * L.f (at' A m₂ u)) = A * a * (L.f (at' a m p) * L.f (at' A m₂ u)) := by ring
      _ ≤ A * a * (L.f (at' a m u) * L.f (at' A m₂ p)) := by gcongr
      _ = _ := by ring
  have far : ∀ u, p ≤ u → L.dens a (-(a * m)) u ≤ κ * L.dens A (-(A * m₂)) u := fun u h1 => by
    have k := dens_beside h hA ha hm (hc.trans hcp.le) h1
    rw [hκ, div_mul_eq_mul_div, le_div_iff₀ dP]
    simp only [Law.dens, place_at]
    calc a * L.f (at' a m u) * (A * L.f (at' A m₂ p)) = A * a * (L.f (at' a m u) * L.f (at' A m₂ p)) := by ring
      _ ≤ A * a * (L.f (at' a m p) * L.f (at' A m₂ u)) := by gcongr
      _ = _ := by ring
  have s1 : κ * L.chance A (-(A * m₂)) c p ≤ L.chance a (-(a * m)) c p := by
    unfold Law.chance; simp only [Law.upTo_coe]
    have := chance_scale (L := L) A (-(A * m₂)) a (-(a * m)) (k := κ⁻¹) hcp.le fun u hu => by
      rw [inv_mul_eq_div, le_div_iff₀ κ0]; have := near u (hc.trans hu.1) hu.2; linarith
    rw [inv_mul_eq_div, le_div_iff₀ κ0] at this; linarith
  have s2 : L.chance a (-(a * m)) p q ≤ κ * L.chance A (-(A * m₂)) p q := by
    induction q with
    | bot => exact absurd hpq not_lt_bot
    | coe q =>
      unfold Law.chance; simp only [Law.upTo_coe]
      exact chance_scale a _ A _ (EReal.coe_lt_coe_iff.mp hpq).le fun u hu => far u hu.1
    | top =>
      unfold Law.chance; simp only [Law.upTo_coe]
      -- let the end go to infinity
      have l1 : Tendsto (fun y : ℝ => L.F (a * y + -(a * m)) - L.F (a * p + -(a * m))) atTop (𝓝 (1 - L.F (a * p + -(a * m)))) := (L.high.comp (tendsto_atTop_add_const_right _ _ (tendsto_id.const_mul_atTop a0))).sub_const _
      have l2 : Tendsto (fun y : ℝ => κ * (L.F (A * y + -(A * m₂)) - L.F (A * p + -(A * m₂)))) atTop (𝓝 (κ * (1 - L.F (A * p + -(A * m₂))))) := ((L.high.comp (tendsto_atTop_add_const_right _ _ (tendsto_id.const_mul_atTop hA))).sub_const _).const_mul κ
      refine le_of_tendsto_of_tendsto l1 l2 ?_
      filter_upwards [eventually_ge_atTop p] with y hy
      exact chance_scale a _ A _ hy fun u hu => far u hu.1
  have win := L.chance_pos a0 (-(a * m)) hL.window
  have e0 := L.chance_pos a0 (-(a * m)) hpq
  have cq : (c : EReal) < q := (EReal.coe_lt_coe_iff.mpr hcp).trans hpq
  have b0 := L.chance_pos hA (-(A * m₂)) hpq
  have b1 := L.chance_pos hA (-(A * m₂)) cq
  have split : ∀ a b, L.chance a b c q = L.chance a b c p + L.chance a b p q := fun a b => by unfold Law.chance; ring
  refine mul_le_mul_of_nonneg_left ?_ hL.weight.le
  simp only [Law.seen]
  rw [← log_div e0.ne' win.ne', ← log_div b0.ne' b1.ne']
  refine log_le_log (div_pos e0 win) ?_
  have w : L.chance a (-(a * m)) c q ≤ L.chance a (-(a * m)) l r := L.chance_mono a0 _ hl hL.last
  rw [div_le_div_iff₀ win b1, split A]
  have cp0 := L.chance_pos hA (-(A * m₂)) (EReal.coe_lt_coe_iff.mpr hcp)
  have w' : κ * L.chance A (-(A * m₂)) c p + L.chance a (-(a * m)) p q ≤ L.chance a (-(a * m)) l r := by rw [split a] at w; linarith
  calc L.chance a (-(a * m)) p q * (L.chance A (-(A * m₂)) c p + L.chance A (-(A * m₂)) p q)
      = L.chance a (-(a * m)) p q * L.chance A (-(A * m₂)) c p + L.chance a (-(a * m)) p q * L.chance A (-(A * m₂)) p q := by ring
    _ ≤ κ * L.chance A (-(A * m₂)) p q * L.chance A (-(A * m₂)) c p + L.chance a (-(a * m)) p q * L.chance A (-(A * m₂)) p q := by gcongr
    _ = L.chance A (-(A * m₂)) p q * (κ * L.chance A (-(A * m₂)) c p + L.chance a (-(a * m)) p q) := by ring
    _ ≤ _ := by gcongr

end Surpyval.TruncatedSteepCeilings
