import SurpyvalProofs.CountsWindowBeta
import SurpyvalProofs.CountsWindowNegBinIff

/-!
# When there is a best BetaGeometric in windows

Theorems 26 and 27 of `docs/proofs/counts.rst`: rows with windows of any kind. The parameters are `(α, β)`, SurPyval's `a` and `b`.
-/

open Real Set Filter Topology

namespace Surpyval.CountsWindowBetaIff

open CountsDefinitions CountsLaws CountsMembers CountsEdges CountsWindowNegBin CountsWindowNegBinBest CountsWindowNegBinIff CountsWindowBeta CountsNegBinExists CountsOneNumber

/-- The parameters: `α > 0` and `β > 0`. -/
def Above : Set (ℝ × ℝ) := {x | 0 < x.1 ∧ 0 < x.2}

variable {rows : List Row}

section
variable {X : Type*} {l : Filter X} {A B : X → ℝ} {α β : ℝ}

lemma share_to_member (hA : Tendsto A l (𝓝 α)) (hB : Tendsto B l (𝓝 β)) (ha : 0 < α) (hb : 0 < β) {r : Row} (hr : r.Legal) (ev : ∀ᶠ x in l, 0 < A x ∧ 0 < B x) : Tendsto (fun x => r.share (betaLaw (A x) (B x))) l (𝓝 (r.share (betaLaw α β))) := by
  have p : ∀ j : ℕ, α + β + (j : ℝ) ≠ 0 := fun j => by positivity
  have s : ∀ j : ℕ, Tendsto (fun x => A x + B x + j) l (𝓝 (α + β + j)) := fun j => (hA.add hB).add_const _
  have h1 : ∀ j : ℕ, Tendsto (fun x => rho (A x) (B x) j) l (𝓝 (rho α β j)) := fun j => (hB.add_const _).div (s j) (p j)
  have h2 : ∀ e y : ℕ, Tendsto (fun x => 1 * mu (A x) (B x) e y) l (𝓝 (1 * mu α β e y)) := fun e y => ((tendsto_finsetProd _ fun j _ => h1 j).div (s y) (p y)).const_mul 1
  have m : ∀ e y : ℕ, 0 < 1 * mu α β e y := fun e y => mul_pos one_pos (div_pos (Finset.prod_pos fun j _ => (rho_mem ha hb j).1) (by positivity))
  have t := path_tendsto (P := fun x => rho (A x) (B x)) (N := fun x e y => 1 * mu (A x) (B x) e y) (ρ := rho α β) (ν := fun e y => 1 * mu α β e y) (r := r) (fun j _ => h1 j) (fun _ y _ => h2 _ y) hr fun hd => window_sum_pos (fun e y => 1 * mu α β e y) hr hd (fun y _ => (m _ y).le) (m _ _)
  rw [beta_share ha hb one_pos hr]
  exact t.congr' (ev.mono fun x hx => (beta_share hx.1 hx.2 one_pos hr).symm)
end

lemma above_unit (hr : ∀ r ∈ rows, r.Legal) {x : ℝ × ℝ} (hx : x ∈ Above) : 0 < lik rows (betaLaw x.1 x.2) :=
  List.prod_pos fun y hy => by
    obtain ⟨r, m, rfl⟩ := List.mem_map.mp hy
    exact rpow_pos_of_pos ((betaLaw_law hx.1 hx.2).share_pos (hr r m)) _

/-! ## Ways to the edges -/

/-- To the corner, on a way on which `ρ_0` tends to `w`. -/
lemma way_corner {w : ℝ} (hw : w ∈ Icc (0 : ℝ) 1) : ∃ x : ℕ → ℝ × ℝ, (∀ n, x n ∈ Above) ∧ ∀ r : Row, r.Legal → Tendsto (fun n => r.share (betaLaw (x n).1 (x n).2)) atTop (𝓝 (cornerShare w r)) := by
  have t0 := fun n => (tiny_mem n).1
  have p1 : ∀ n, 0 < tiny n * (1 - w + tiny n) := fun n => mul_pos (t0 n) (by linarith [t0 n, hw.2])
  have p2 : ∀ n, 0 < tiny n * (w + tiny n) := fun n => mul_pos (t0 n) (by linarith [t0 n, hw.1])
  refine ⟨fun n => (tiny n * (1 - w + tiny n), tiny n * (w + tiny n)), fun n => ⟨p1 n, p2 n⟩, fun r hr => share_to_corner ?_ ?_ ?_ hr (Eventually.of_forall fun n => ⟨p1 n, p2 n⟩)⟩
  · simpa using tiny_tendsto.mul (tiny_tendsto.const_add (1 - w))
  · simpa using tiny_tendsto.mul (tiny_tendsto.const_add w)
  · have h := (tiny_tendsto.const_add w).div ((tiny_tendsto.const_mul 2).const_add 1) (by norm_num)
    simp only [mul_zero, add_zero, div_one] at h
    refine h.congr fun n => ?_
    have := t0 n
    simp only [Pi.div_apply]
    rw [div_eq_div_iff (by positivity) (by nlinarith [p1 n, p2 n])]; ring

/-- To `α + β = ∞`, with a limit `q` of `ρ_0`. -/
lemma way_geo {q : ℝ} (h0 : 0 ≤ q) (h1 : q ≤ 1) : ∃ x : ℕ → ℝ × ℝ, (∀ n, x n ∈ Above) ∧ ∀ r : Row, r.Legal → Tendsto (fun n => r.share (betaLaw (x n).1 (x n).2)) atTop (𝓝 (geoShare q r)) := by
  have hN : Tendsto (fun n : ℕ => (n : ℝ) + 2) atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
  have p1 : ∀ n : ℕ, 0 < (1 - q) * n + 1 := fun n => by have := mul_nonneg (sub_nonneg.mpr h1) (Nat.cast_nonneg (α := ℝ) n); linarith
  have p2 : ∀ n : ℕ, 0 < q * n + 1 := fun n => by positivity
  have sum : ∀ n : ℕ, (1 - q) * n + 1 + (q * n + 1) = (n : ℝ) + 2 := fun n => by ring
  refine ⟨fun n => ((1 - q) * n + 1, q * n + 1), fun n => ⟨p1 n, p2 n⟩, fun r hr => share_to_geo (hN.congr fun n => (sum n).symm) ?_ h0 hr (Eventually.of_forall fun n => ⟨p1 n, p2 n⟩)⟩
  have h := (tiny_tendsto.const_mul (1 - 2 * q)).const_add q
  rw [mul_zero, add_zero] at h
  refine h.congr fun n => ?_
  simp only [sum]; unfold tiny; field_simp; ring

/-! ## Theorem 26 -/

lemma none_on_way (hr : ∀ r ∈ rows, r.Legal) (hne : rows ≠ []) {σ : Row → ℝ} (hσ : ∀ r ∈ rows, σ r = 1) (h : ∃ x : ℕ → ℝ × ℝ, (∀ n, x n ∈ Above) ∧ ∀ r : Row, r.Legal → Tendsto (fun n => r.share (betaLaw (x n).1 (x n).2)) atTop (𝓝 (σ r))) : ¬∃ x, Highest (fun x : ℝ × ℝ => lik rows (betaLaw x.1 x.2)) Above x := by
  obtain ⟨x, hx, t⟩ := h
  refine none_of_limit (k := atTop) (F := x) (fun y hy => lik_lt_one (betaLaw_law hy.1 hy.2) hr hne) (Eventually.of_forall hx) ?_
  have := likOf_tendsto hr (G := fun n r => r.share (betaLaw (x n).1 (x n).2)) fun r m => t r (hr r m)
  have e : likOf rows σ = 1 := prod_ones fun r m => by rw [hσ r m, one_rpow]
  rwa [e] at this

lemma neverOr_certain {w : ℝ} {r : Row} (he : r.e = 0) (h : r.s = 0 ∧ w = 0 ∨ w = 1 ∧ r.d = ⊤ ∧ r.b = ⊤) : r.share (neverOr w) = 1 := by
  unfold Row.share
  rcases h with ⟨h1, rfl⟩ | ⟨rfl, h1, h2⟩
  · rw [he, h1, chance_neverOr, chance_neverOr]; simp
  · rw [he, h1, h2, chance_neverOr, chance_neverOr]; simp

/-- **Theorem 26** of counts.rst. There is no best BetaGeometric (a) if every row starts at the first number of its window, (b) if no row in an open window ends and every row in a shut one was seen from the start and starts there, (c) if every row seen from the start starts there and every one that entered later is in an open window and does not end. -/
theorem betaGeo_window_none (hr : ∀ r ∈ rows, r.Legal) (hne : rows ≠ [])
    (h : (∀ r ∈ rows, r.s = r.e) ∨ (∀ r ∈ rows, (r.d = ⊤ → r.b = ⊤) ∧ (r.d ≠ ⊤ → r.e = 0 ∧ r.s = 0)) ∨ ∀ r ∈ rows, (r.e = 0 → r.s = 0) ∧ (r.e ≠ 0 → r.d = ⊤ ∧ r.b = ⊤)) :
    ¬∃ x, Highest (fun x : ℝ × ℝ => lik rows (betaLaw x.1 x.2)) Above x := by
  rcases h with h | h | h
  · refine none_on_way hr hne (fun r m => ?_) (way_geo le_rfl zero_le_one)
    have hl := hr r m
    have one : ∀ b : ℕ, r.e ≤ b → ∑ y ∈ Finset.Icc r.e b, (0 : ℝ) ^ (y - r.e) = 1 := fun b hb => by
      rw [Finset.sum_eq_single_of_mem r.e (Finset.left_mem_Icc.mpr hb) fun y hy hne => zero_pow (by have := (Finset.mem_Icc.mp hy).1; omega), Nat.sub_self, pow_zero]
    have low : ∀ b : ℕ∞, b ≠ ⊤ → (r.s : ℕ∞) ≤ b → r.e ≤ b.toNat := fun b hb h2 => by
      rw [← h r m]; rw [← ENat.natCast_toNat hb] at h2; exact_mod_cast h2
    unfold geoShare pathShare
    split_ifs with hd hb
    · rw [h r m]; simp
    · have := low r.b hb hl.order
      rw [h r m, Finset.prod_eq_zero (Finset.left_mem_Icc.mpr this) rfl]; simp
    · have hb := ne_top_of_le_ne_top hd hl.stop
      rw [h r m, one _ (low _ hb hl.order), one _ (low _ hd (hl.order.trans hl.stop)), div_one]
  · refine none_on_way hr hne (fun r m => ?_) (way_corner (w := 1) (by simp))
    unfold cornerShare heavyShare
    split_ifs with he hd hd hb
    · exact neverOr_certain he (Or.inr ⟨rfl, hd, (h r m).1 hd⟩)
    · exact neverOr_certain he (Or.inl ⟨((h r m).2 hd).2, rfl⟩)
    · rfl
    · exact absurd ((h r m).1 hd) hb
    · exact absurd ((h r m).2 hd).1 he
  · refine none_on_way hr hne (fun r m => ?_) (way_corner (w := 0) (by simp))
    unfold cornerShare heavyShare
    split_ifs with he hd hd hb
    · exact neverOr_certain he (Or.inl ⟨(h r m).1 he, rfl⟩)
    · exact neverOr_certain he (Or.inl ⟨(h r m).1 he, rfl⟩)
    · rfl
    · exact absurd ((h r m).2 he).2 hb
    · exact absurd ((h r m).2 he).1 hd

/-! ## Theorem 27 -/

/-- The likelihoods of the edge laws, and 0. -/
def betaEdges (rows : List Row) : Set EReal := {L | L = ((0 : ℝ) : EReal) ∨ (∃ q, 0 < q ∧ q ≤ 1 ∧ L = ((likOf rows (geoShare q) : ℝ) : EReal)) ∨ (∃ β, 0 < β ∧ L = ((likOf rows (lateShare β) : ℝ) : EReal)) ∨
  (∃ α, 0 < α ∧ L = ((likOf rows (earlyShare α) : ℝ) : EReal)) ∨ ∃ w ∈ Icc (0 : ℝ) 1, L = ((likOf rows (cornerShare w) : ℝ) : EReal)}

/-- What Lemma 1 asks for. -/
lemma beta_edges (hr : ∀ r ∈ rows, r.Legal) (h1 : ∃ r ∈ rows, r.e < r.s) : Edges (fun x : ℝ × ℝ => ((lik rows (betaLaw x.1 x.2) : ℝ) : EReal)) Above (betaEdges rows) := by
  constructor
  · intro x hx
    set Q : ℕ → ℝ := fun n => (x n).2 / ((x n).1 + (x n).2) with hQ
    have q0 : ∀ n, Q n ∈ Icc (0 : ℝ) 1 := fun n => ⟨div_nonneg (hx n).2.le (add_pos (hx n).1 (hx n).2).le, by simp only [hQ]; rw [div_le_one (add_pos (hx n).1 (hx n).2)]; linarith [(hx n).1]⟩
    have go : ∀ (φ : ℕ → ℕ) (σ : Row → ℝ), (∀ r ∈ rows, Tendsto (fun n => r.share (betaLaw (x (φ n)).1 (x (φ n)).2)) atTop (𝓝 (σ r))) → ((likOf rows σ : ℝ) : EReal) ∈ betaEdges rows → ∃ L ∈ betaEdges rows, Tendsto ((fun x : ℝ × ℝ => ((lik rows (betaLaw x.1 x.2) : ℝ) : EReal)) ∘ x ∘ φ) atTop (𝓝 L) := fun φ σ h m =>
      ⟨_, m, to_ereal (likOf_tendsto hr h)⟩
    have ev : ∀ φ : ℕ → ℕ, ∀ᶠ n in atTop, 0 < (x (φ n)).1 ∧ 0 < (x (φ n)).2 := fun φ => Eventually.of_forall fun n => hx _
    by_cases hb : ∃ C : ℝ, ∃ᶠ n in atTop, (x n).1 + (x n).2 ≤ C
    · obtain ⟨C, hC⟩ := hb
      have bd : Bornology.IsBounded (Icc 0 C ×ˢ (Icc 0 C ×ˢ Icc 0 1) : Set (ℝ × ℝ × ℝ)) := (Metric.isBounded_Icc _ _).prod ((Metric.isBounded_Icc _ _).prod (Metric.isBounded_Icc _ _))
      obtain ⟨⟨a, b, q⟩, hc, φ, hφ, lim⟩ := tendsto_subseq_of_frequently_bounded (x := fun n => ((x n).1, (x n).2, Q n)) bd (hC.mono fun n hn => ⟨⟨(hx n).1.le, by linarith [(hx n).2]⟩, ⟨(hx n).2.le, by linarith [(hx n).1]⟩, q0 n⟩)
      rw [(isClosed_Icc.prod (isClosed_Icc.prod isClosed_Icc)).closure_eq] at hc
      obtain ⟨⟨ha, -⟩, ⟨hb, -⟩, hq⟩ := hc
      simp only at ha hb hq
      have lA : Tendsto (fun n => (x (φ n)).1) atTop (𝓝 a) := (continuous_fst.tendsto _).comp lim
      have lB : Tendsto (fun n => (x (φ n)).2) atTop (𝓝 b) := (continuous_fst.tendsto _).comp ((continuous_snd.tendsto _).comp lim)
      have lQ : Tendsto (fun n => Q (φ n)) atTop (𝓝 q) := (continuous_snd.tendsto _).comp ((continuous_snd.tendsto _).comp lim)
      refine ⟨φ, hφ, ?_⟩
      rcases ha.eq_or_lt with rfl | ha <;> rcases hb.eq_or_lt with rfl | hb
      · exact Or.inr (go φ _ (fun r m => share_to_corner lA lB lQ (hr r m) (ev φ)) (Or.inr (Or.inr (Or.inr (Or.inr ⟨q, hq, rfl⟩)))))
      · exact Or.inr (go φ _ (fun r m => share_to_late lA lB hb (hr r m) (ev φ)) (Or.inr (Or.inr (Or.inl ⟨b, hb, rfl⟩))))
      · exact Or.inr (go φ _ (fun r m => share_to_early lA lB ha (hr r m) (ev φ)) (Or.inr (Or.inr (Or.inr (Or.inl ⟨a, ha, rfl⟩)))))
      · exact Or.inl ⟨(a, b), ⟨ha, hb⟩, lA.prodMk_nhds lB⟩
    · push Not at hb
      have far : Tendsto (fun n => (x n).1 + (x n).2) atTop atTop := tendsto_atTop.mpr fun C => (hb C).mono fun n hn => hn.le
      obtain ⟨q, hq, φ, hφ, lQ⟩ := isCompact_Icc.tendsto_subseq q0
      have t := fun r m => share_to_geo (far.comp hφ.tendsto_atTop) lQ hq.1 (hr r m) (ev φ)
      refine ⟨φ, hφ, Or.inr (go φ _ t ?_)⟩
      rcases hq.1.eq_or_lt with rfl | hq0
      · obtain ⟨r, m, h⟩ := h1
        exact Or.inl (by rw [likOf_zero hr m (geoShare_zero h)])
      · exact Or.inr (Or.inl ⟨q, hq0, hq.2, rfl⟩)
  · have go : ∀ σ : Row → ℝ, (∃ x : ℕ → ℝ × ℝ, (∀ n, x n ∈ Above) ∧ ∀ r : Row, r.Legal → Tendsto (fun n => r.share (betaLaw (x n).1 (x n).2)) atTop (𝓝 (σ r))) → ∃ x : ℕ → ℝ × ℝ, (∀ n, x n ∈ Above) ∧ Tendsto ((fun x : ℝ × ℝ => ((lik rows (betaLaw x.1 x.2) : ℝ) : EReal)) ∘ x) atTop (𝓝 ((likOf rows σ : ℝ) : EReal)) := fun σ ⟨x, hx, t⟩ =>
      ⟨x, hx, to_ereal (likOf_tendsto hr fun r m => t r (hr r m))⟩
    rintro L (rfl | ⟨q, hq, hq1, rfl⟩ | ⟨b, hb, rfl⟩ | ⟨a, ha, rfl⟩ | ⟨w, hw, rfl⟩)
    · obtain ⟨r, m, h⟩ := h1
      rw [← likOf_zero hr m (geoShare_zero h)]
      exact go _ (way_geo le_rfl zero_le_one)
    · exact go _ (way_geo hq.le hq1)
    · exact go _ ⟨fun n => (tiny n, b), fun n => ⟨(tiny_mem n).1, hb⟩, fun r hl => share_to_late tiny_tendsto tendsto_const_nhds hb hl (Eventually.of_forall fun n => ⟨(tiny_mem n).1, hb⟩)⟩
    · exact go _ ⟨fun n => (a, tiny n), fun n => ⟨ha, (tiny_mem n).1⟩, fun r hl => share_to_early tendsto_const_nhds tiny_tendsto ha hl (Eventually.of_forall fun n => ⟨ha, (tiny_mem n).1⟩)⟩
    · exact go _ (way_corner hw)

lemma beta_lik_continuous (hr : ∀ r ∈ rows, r.Legal) : ContinuousOn (fun x : ℝ × ℝ => lik rows (betaLaw x.1 x.2)) Above := fun x hx =>
  likOf_tendsto hr fun r m => share_to_member (A := Prod.fst) (B := Prod.snd) (continuous_fst.continuousWithinAt.tendsto) (continuous_snd.continuousWithinAt.tendsto) hx.1 hx.2 (hr r m) (eventually_mem_nhdsWithin.mono fun _ h => h)

/-- **Theorem 27** of counts.rst. Let some row not start at the first number of its window. There is a best BetaGeometric exactly if some member is at least as likely, in the same windows, as every one of these edge laws under which the data have a chance above 0: (a) one chance `q ≤ 1` to pass every trial, (b) `α = 0`, (c) `β = 0`, (d) the laws of the corner. (In the cases (b) and (c) of Theorem 26, too, this says that there is none.) -/
theorem betaGeo_window_best_iff (hr : ∀ r ∈ rows, r.Legal) (h1 : ∃ r ∈ rows, r.s ≠ r.e) :
    (∃ x, Highest (fun x : ℝ × ℝ => lik rows (betaLaw x.1 x.2)) Above x) ↔ ∃ x ∈ Above,
      (∀ q, 0 < q → q ≤ 1 → 0 < likOf rows (geoShare q) → likOf rows (geoShare q) ≤ lik rows (betaLaw x.1 x.2)) ∧
      (∀ β, 0 < β → 0 < likOf rows (lateShare β) → likOf rows (lateShare β) ≤ lik rows (betaLaw x.1 x.2)) ∧
      (∀ α, 0 < α → 0 < likOf rows (earlyShare α) → likOf rows (earlyShare α) ≤ lik rows (betaLaw x.1 x.2)) ∧
      ∀ w ∈ Icc (0 : ℝ) 1, 0 < likOf rows (cornerShare w) → likOf rows (cornerShare w) ≤ lik rows (betaLaw x.1 x.2) := by
  obtain ⟨r, m, h⟩ := h1
  have key := edges_best_iff (continuous_coe_real_ereal.comp_continuousOn (beta_lik_continuous hr)) (beta_edges hr ⟨r, m, lt_of_le_of_ne (hr r m).start (Ne.symm h)⟩)
  simp only [Function.comp, EReal.coe_le_coe_iff] at key
  have e : (∃ x, Highest (fun x : ℝ × ℝ => lik rows (betaLaw x.1 x.2)) Above x) ↔ ∃ x ∈ Above, ∀ y ∈ Above, lik rows (betaLaw y.1 y.2) ≤ lik rows (betaLaw x.1 x.2) := Iff.rfl
  rw [e, key]
  refine exists_congr fun _ => and_congr_right fun hx => ?_
  have pos := above_unit hr hx
  have im : ∀ {L : ℝ}, (0 < L → L ≤ _) → L ≤ _ := fun h => (lt_or_ge 0 _).elim h fun h => h.trans pos.le
  constructor
  · intro H
    exact ⟨fun q h0 h1 _ => EReal.coe_le_coe_iff.mp (H _ (Or.inr (Or.inl ⟨q, h0, h1, rfl⟩))), fun b h0 _ => EReal.coe_le_coe_iff.mp (H _ (Or.inr (Or.inr (Or.inl ⟨b, h0, rfl⟩)))),
      fun a h0 _ => EReal.coe_le_coe_iff.mp (H _ (Or.inr (Or.inr (Or.inr (Or.inl ⟨a, h0, rfl⟩))))), fun w h0 _ => EReal.coe_le_coe_iff.mp (H _ (Or.inr (Or.inr (Or.inr (Or.inr ⟨w, h0, rfl⟩)))))⟩
  · rintro ⟨H1, H2, H3, H4⟩ L (rfl | ⟨q, hq, hq1, rfl⟩ | ⟨b, hb, rfl⟩ | ⟨a, ha, rfl⟩ | ⟨w, hw, rfl⟩) <;> rw [EReal.coe_le_coe_iff]
    · exact pos.le
    · exact im (H1 q hq hq1)
    · exact im (H2 b hb)
    · exact im (H3 a ha)
    · exact im (H4 w hw)

end Surpyval.CountsWindowBetaIff

#print axioms Surpyval.CountsWindowBetaIff.betaGeo_window_none
#print axioms Surpyval.CountsWindowBetaIff.betaGeo_window_best_iff
