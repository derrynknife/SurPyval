import SurpyvalProofs.GammaBetaGompertzOneAge
import SurpyvalProofs.GammaBetaGompertzBetaLaw
import SurpyvalProofs.GammaBetaGompertzBetaWays

/-!
# When one age explains every row: the Beta

Lemma 2 and Theorem 1 of `docs/proofs/gamma_beta_gompertz.rst` for the Beta. The mean age is `a / (a + b)`, so the chance to outlive `t` is at most `a / ((a + b) t)`, and the chance to fail by `t` at most `b / ((a + b) (1 - t))`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzBetaOneAge

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzOneAge GammaBetaGompertzBetaLaw

variable {a b t : ℝ}

lemma law (ha : 0 < a) (hb : 0 < b) : IsLaw (Ioo 0 1) (betaDens a b) (betaSurv a b) := beta_isLaw (v := (a, b)) ⟨ha, hb⟩

lemma dens_pos (ha : 0 < a) (hb : 0 < b) {x : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) : 0 < betaDens a b x := ProbabilityTheory.betaPDFReal_pos hx.1 hx.2 ha hb

lemma dens_up (ha : 0 < a) (hb : 0 < b) {x : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) : x * betaDens a b x = a / (a + b) * betaDens (a + 1) b x := LimitedShareGammaBeta.beta_up ha hb hx

lemma dens_down (ha : 0 < a) (hb : 0 < b) {x : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) : (1 - x) * betaDens a b x = b / (a + b) * betaDens a (b + 1) x := by
  have := LimitedShareGammaBeta.beta_up hb ha (x := 1 - x) ⟨by linarith [hx.2], by linarith [hx.1]⟩
  unfold betaDens
  rw [GammaBetaGompertzBetaWays.dens_flip a b, GammaBetaGompertzBetaWays.dens_flip a (b + 1), this, add_comm b a]

lemma dens_nonneg (ha : 0 < a) (hb : 0 < b) (x : ℝ) : 0 ≤ betaDens a b x := by
  by_cases hx : x ∈ Ioo (0 : ℝ) 1
  · exact (dens_pos ha hb hx).le
  · rw [dens_outside hx]

/-- If `c f ≤ k g` on a piece of `s`, and the total of `g ≥ 0` over `s` is 1, `c` times the integral of `f` over the piece is at most `k`. -/
lemma piece_le {s A : Set ℝ} {f g : ℝ → ℝ} {c k : ℝ} (hA : MeasurableSet A) (sub : A ⊆ s) (hf : IntegrableOn f s) (hg : IntegrableOn g s) (tot : ∫ x in s, g x = 1) (nn : ∀ x, 0 ≤ g x) (hk : 0 ≤ k) (h : ∀ x ∈ A, c * f x ≤ k * g x) :
    c * ∫ x in A, f x ≤ k := by
  have h1 : ∫ x in A, g x ≤ 1 := by rw [← tot]; exact setIntegral_mono_set hg (Eventually.of_forall nn) (Eventually.of_forall sub)
  have h2 : c * ∫ x in A, f x ≤ k * ∫ x in A, g x := by
    rw [← integral_const_mul, ← integral_const_mul]
    exact setIntegral_mono_on ((hf.mono_set sub).const_mul c) ((hg.mono_set sub).const_mul k) hA h
  exact h2.trans ((mul_le_mul_of_nonneg_left h1 hk).trans_eq (mul_one k))

/-- The chance to outlive `t` is at most the mean age over `t`. -/
lemma outlive_le (ha : 0 < a) (hb : 0 < b) (ht : 0 < t) : betaSurv a b t ≤ a / (a + b) / t := by
  have L := law ha hb
  have L' := law (by linarith : 0 < a + 1) hb
  rw [L.2.2 t ht.le, le_div_iff₀ ht, mul_comm]
  refine piece_le (measurableSet_Ioo.inter measurableSet_Ioi) inter_subset_left L.1 L'.1 L'.2.1 (dens_nonneg (by linarith) hb) (by positivity) fun x hx => ?_
  rw [← dens_up ha hb hx.1]
  exact mul_le_mul_of_nonneg_right (le_of_lt hx.2) (dens_nonneg ha hb x)

lemma both_sides (ha : 0 < a) (hb : 0 < b) (ht : 0 ≤ t) : (∫ x in Ioo 0 1 ∩ Iic t, betaDens a b x) = 1 - betaSurv a b t := by
  have L := law ha hb
  have disj : Disjoint (Ioo (0 : ℝ) 1 ∩ Iic t) (Ioo 0 1 ∩ Ioi t) := disjoint_left.2 fun y h1 h2 => absurd (mem_Ioi.1 h2.2) (not_lt.2 h1.2)
  have e := setIntegral_union disj (measurableSet_Ioo.inter measurableSet_Ioi) (L.1.mono_set inter_subset_left) (L.1.mono_set inter_subset_left)
  rw [← inter_union_distrib_left, Iic_union_Ioi, inter_univ, L.2.1, ← L.2.2 t ht] at e
  linarith

/-- The chance to fail by `t` is at most the mean of `1 - x` over `1 - t`. -/
lemma fail_le (ha : 0 < a) (hb : 0 < b) (ht : t ∈ Ioo (0 : ℝ) 1) : 1 - betaSurv a b t ≤ b / (a + b) / (1 - t) := by
  have L := law ha hb
  have L' := law ha (by linarith : 0 < b + 1)
  rw [← both_sides ha hb ht.1.le, le_div_iff₀ (by linarith [ht.2]), mul_comm]
  refine piece_le (measurableSet_Ioo.inter measurableSet_Iic) inter_subset_left L.1 L'.1 L'.2.1 (dens_nonneg ha (by linarith)) (by positivity) fun x hx => ?_
  rw [← dens_down ha hb hx.1]
  exact mul_le_mul_of_nonneg_right (by linarith [mem_Iic.1 hx.2]) (dens_nonneg ha hb x)

/-- The chance to outlive an age inside: between 0 and 1, falling with the age, and 0 from 1 on. -/
lemma surv_falls (ha : 0 < a) (hb : 0 < b) {x y : ℝ} (hx : x = 0 ∨ x ∈ Ioo (0 : ℝ) 1) (hxy : x < y) : betaSurv a b y < betaSurv a b x := by
  have hx0 : 0 ≤ x := hx.elim (fun e => e.ge) fun h => h.1.le
  have hx1 : x < 1 := hx.elim (fun e => by rw [e]; exact one_pos) fun h => h.2
  have d := surv_diff (v := (a, b)) ⟨ha, hb⟩ hx0 hxy.le
  have p := piece_pos measurableSet_Ioo ((beta_integrable (v := (a, b)) ⟨ha, hb⟩).1.integrableOn) (lt_min hxy hx1) Subset.rfl fun z hz => dens_pos ha hb ⟨hx0.trans_lt hz.1, hz.2.trans_le (min_le_right _ _)⟩
  exact sub_pos.1 (d ▸ p)

lemma surv_gone (ha : 0 < a) (hb : 0 < b) {x : ℝ} (hx : 1 ≤ x) : betaSurv a b x = 0 := by
  rw [surv_from (v := (a, b)) ⟨ha, hb⟩ (zero_le_one.trans hx), Ioo_eq_empty (not_lt.2 hx), Measure.restrict_empty, integral_zero_measure]

lemma surv_one (ha : 0 < a) (hb : 0 < b) : betaSurv a b 0 = 1 := by
  rw [surv_from (v := (a, b)) ⟨ha, hb⟩ le_rfl]; exact (law ha hb).2.1

lemma surv_pos (ha : 0 < a) (hb : 0 < b) (ht : t ∈ Ioo (0 : ℝ) 1) : 0 < betaSurv a b t := surv_gone ha hb le_rfl ▸ surv_falls ha hb (Or.inr ht) ht.2

/-- The chance to outlive an age moves without jumps in `(a, b)`. -/
lemma surv_cont (ht : t ∈ Ioo (0 : ℝ) 1) : ContinuousOn (fun v : ℝ × ℝ => betaSurv v.1 v.2 t) Both := by
  have hrow : InUnit ⟨.running t, 0, ⊤, 1⟩ := ⟨⟨⟨one_pos, le_rfl, ht.1.le, WithTop.coe_lt_top t⟩, ⟨rfl, rfl⟩, fun x e => by cases e; exact ht.1⟩, ht.2⟩
  have c := (((rowMass_convex hrow).continuousOn both_open).sub logB_cont).rexp
  refine c.congr fun v hv => ?_
  have e := (log_seen hrow hv).1
  have : lawSeen (betaDens v.1 v.2) (betaSurv v.1 v.2) ⟨.running t, 0, ⊤, 1⟩ = betaSurv v.1 v.2 t := rfl
  rw [this] at e
  simp only [Pi.sub_apply]
  rw [← e, exp_log (surv_pos hv.1 hv.2 ht)]

/-- For each `a`, some `b` gives any chance to outlive an age. -/
lemma shape_for (ha : 0 < a) (ht : t ∈ Ioo (0 : ℝ) 1) {p lo : ℝ} (h0 : 0 < p) (hlo : 0 < lo) (h1 : p < betaSurv a lo t) : ∃ b, lo < b ∧ betaSurv a b t = p := by
  set hi := max (lo + 1) (a / (t * p) + 1) with hhi
  have h2 : lo < hi := lt_of_lt_of_le (by linarith) (le_max_left _ _)
  have h3 : a / (t * p) < hi := lt_of_lt_of_le (by linarith) (le_max_right _ _)
  have hb : 0 < hi := hlo.trans h2
  have low : betaSurv a hi t ≤ p := by
    refine (outlive_le ha hb ht.1).trans ?_
    have tp := mul_pos ht.1 h0
    rw [div_lt_iff₀ tp] at h3
    rw [div_div, div_le_iff₀ (mul_pos (by linarith) ht.1)]
    nlinarith
  have c : ContinuousOn (fun b => betaSurv a b t) (Icc lo hi) := (surv_cont ht).comp (f := fun b : ℝ => (a, b)) (by fun_prop) fun b hb => ⟨ha, hlo.trans_le hb.1⟩
  obtain ⟨b, hb, e⟩ := intermediate_value_Icc' h2.le c ⟨low, h1.le⟩
  exact ⟨b, lt_of_le_of_ne hb.1 fun q => by rw [← q] at e; exact h1.ne' e, e⟩

lemma shape_any (ha : 0 < a) (ht : t ∈ Ioo (0 : ℝ) 1) {p : ℝ} (h0 : 0 < p) (h1 : p < 1) : ∃ b, 0 < b ∧ betaSurv a b t = p := by
  have h3 : 0 < 1 - t := by linarith [ht.2]
  have hlo : 0 < a * ((1 - p) * (1 - t)) / 2 := by have : 0 < 1 - p := by linarith
                                                   positivity
  obtain ⟨b, hb, e⟩ := shape_for ha ht h0 hlo (by
    have f := fail_le ha hlo ht
    have : a * ((1 - p) * (1 - t)) / 2 / (a + a * ((1 - p) * (1 - t)) / 2) / (1 - t) < 1 - p := by
      rw [div_div, div_lt_iff₀ (by positivity)]
      have q : 0 < 1 - p := by linarith
      nlinarith [mul_pos ha (mul_pos q h3), mul_pos (mul_pos ha (mul_pos q h3)) (mul_pos q h3)]
    linarith)
  exact ⟨b, hlo.trans hb, e⟩

/-- **Lemma 2** of gamma_beta_gompertz.rst for the Beta. For every Beta and every age `t` between 0 and 1 there is another with the same chance to fail by `t`, a lower one by every earlier age, a higher one by every later age, and a higher density at `t`. -/
theorem beta_sharper (ha : 0 < a) (hb : 0 < b) (ht : t ∈ Ioo (0 : ℝ) 1) : ∃ a₁ b₁, 0 < a₁ ∧ 0 < b₁ ∧ Sharper (Ioo 0 1) t (betaDens a b) (betaSurv a b) (betaDens a₁ b₁) (betaSurv a₁ b₁) := by
  have ha1 : 0 < a + 1 := by linarith
  have q : 0 < a / (a + b) := by positivity
  have lt : betaSurv a b t < betaSurv (a + 1) b t := later (ρ := fun x => (a / (a + b))⁻¹ * x) isOpen_Ioo ht ht.1.le (law ha hb) (law ha1 hb) (fun x hx => dens_pos ha hb hx)
    (fun x hx => by have := dens_up ha hb hx; rw [mul_assoc, this]; field_simp) fun x _ y _ h => mul_lt_mul_of_pos_left h (inv_pos.2 q)
  obtain ⟨b₁, h1, e⟩ := shape_for ha1 ht (surv_pos ha hb ht) hb lt
  have hb₁ := hb.trans h1
  refine ⟨a + 1, b₁, ha1, hb₁, sharper_of_concave isOpen_Ioo ordConnected_Ioo ht (law ha hb) (law ha1 hb₁) (fun x hx => dens_pos ha hb hx) (fun x hx => dens_pos ha1 hb₁ hx) ?_ e (fun x hx => hx.1.le) fun x hx h0 => ?_⟩
  · have c1 : StrictConcaveOn ℝ (Ioo (0 : ℝ) 1) log := strictConcaveOn_log_Ioi.subset Ioo_subset_Ioi_self (convex_Ioo 0 1)
    have c2 : ConcaveOn ℝ (Ioo (0 : ℝ) 1) fun x => (b₁ - b) * log (1 - x) := by
      suffices k : ConcaveOn ℝ (Ioo (0 : ℝ) 1) fun x => log (1 - x) from k.smul (by linarith : 0 ≤ b₁ - b)
      refine ⟨convex_Ioo 0 1, fun x hx y hy α β hα hβ hab => ?_⟩
      have := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (by linarith [hx.2] : 0 < 1 - x)) (mem_Ioi.2 (by linarith [hy.2] : 0 < 1 - y)) hα hβ hab
      have e : 1 - (α • x + β • y) = α • (1 - x) + β • (1 - y) := by simp only [smul_eq_mul]; linear_combination (-1) * hab
      change α • log (1 - x) + β • log (1 - y) ≤ log (1 - (α • x + β • y))
      rw [e]; exact this
    refine ((c1.add_concaveOn c2).add_const (logB (a, b) - logB (a + 1, b₁))).congr fun x hx => ?_
    have form : ∀ {p q : ℝ}, 0 < p → 0 < q → log (betaDens p q x) = ages (p, q) x - logB (p, q) := fun {p q} hp hq => by
      obtain ⟨w1, w2⟩ := beta_eq (v := (p, q)) ⟨hp, hq⟩
      rw [show betaDens p q x = _ from dens_inside (v := (p, q)) ⟨hp, hq⟩ hx, log_div (exp_pos _).ne' w1.ne', log_exp, w2]
    simp only [Pi.add_apply]
    rw [form ha1 hb₁, form ha hb]; unfold ages; ring
  · rcases le_or_gt x 0 with q | q
    · exact Or.inl (inter_eq_left.2 fun y hy => q.trans_lt hy.1)
    · exact Or.inr (by
        have : 1 ≤ x := not_lt.1 fun h => hx ⟨q, h⟩
        ext y; simp only [mem_inter_iff, mem_Ioo, mem_Ioi, mem_empty_iff_false, iff_false, not_and, not_lt]; intro h; linarith [h.2])

/-- The Beta laws are a family of the kind. -/
lemma beta_family : Family (Ioo 0 1) (fun v : {v : ℝ × ℝ // v ∈ Both} => betaDens v.1.1 v.1.2) (fun v => betaSurv v.1.1 v.1.2) where
  ages := fun x hx => hx.1
  start := fun i => surv_one i.2.1 i.2.2
  fall := fun i x y h => surv_falls i.2.1 i.2.2 h
  live := fun i x hx => surv_pos i.2.1 i.2.2 hx
  gone := fun i x hx h => surv_gone i.2.1 i.2.2 (not_lt.1 fun q => hx ⟨h, q⟩)
  dens := fun i x hx => dens_pos i.2.1 i.2.2 hx
  sharp := fun i t ht => by
    obtain ⟨a₁, b₁, h1, h2, s⟩ := beta_sharper i.2.1 i.2.2 ht
    exact ⟨⟨(a₁, b₁), h1, h2⟩, s⟩
  every := fun t ht p h0 h1 => by
    obtain ⟨b, h, e⟩ := shape_any one_pos ht h0 h1
    exact ⟨⟨(1, b), one_pos, h⟩, e⟩

variable {rows : List Row}

lemma beta_inAges (h : ∀ row ∈ rows, InUnit row) : ∀ row ∈ rows, InAges (Ioo 0 1) row := fun row hr => by
  obtain ⟨p, u⟩ := h row hr
  refine ⟨p, ?_⟩
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := p
  cases seen with
  | failedAt x => exact ⟨hl.1, u⟩
  | running x => exact ⟨hs x rfl, u⟩
  | failedBy x => trivial
  | failedBetween c d => exact (eq_or_lt_of_le hl.1).imp Eq.symm fun q => ⟨q, u⟩

/-- **Theorem 1** of gamma_beta_gompertz.rst for the Beta. If one age `t` between 0 and 1 explains every row, no Beta is the best: for each there is a higher one. (But for rows that are all one-sided at `t`: see the two theorems that follow.) -/
theorem beta_none_explained (h : ∀ row ∈ rows, InUnit row) (ht : t ∈ Ioo (0 : ℝ) 1) (he : ∀ row ∈ rows, row.ExplainedBy t) (hn : ∃ row ∈ rows, ¬row.OneSidedAt (Ioo 0 1) t) (ha : 0 < a) (hb : 0 < b) :
    ∃ a₁ b₁, 0 < a₁ ∧ 0 < b₁ ∧ betaLogLik rows a b < betaLogLik rows a₁ b₁ := by
  obtain ⟨j, hj⟩ := none_explained beta_family (beta_inAges h) ht he hn ⟨(a, b), ha, hb⟩
  exact ⟨j.1.1, j.1.2, j.2.1, j.2.2, hj⟩

/-- **Theorem 1** of gamma_beta_gompertz.rst for the Beta: rows that are all one-sided at the same age, and of one kind (no unit is known to have failed by an age below 1, or none is known to have outlived one above 0). Then no Beta is the best. -/
theorem beta_one_sided_one_kind (h : ∀ row ∈ rows, InUnit row) (ht : t ∈ Ioo (0 : ℝ) 1) (ho : ∀ row ∈ rows, row.OneSidedAt (Ioo 0 1) t)
    (one : ((rows.map (failWeight (Ioo 0 1))).sum = 0 ∧ 0 < (rows.map (runWeight (Ioo 0 1))).sum) ∨ (0 < (rows.map (failWeight (Ioo 0 1))).sum ∧ (rows.map (runWeight (Ioo 0 1))).sum = 0)) (ha : 0 < a) (hb : 0 < b) :
    ∃ a₁ b₁, 0 < a₁ ∧ 0 < b₁ ∧ betaLogLik rows a b < betaLogLik rows a₁ b₁ := by
  obtain ⟨j, hj⟩ := one_kind beta_family (beta_inAges h) ht ho one ⟨(a, b), ha, hb⟩
  exact ⟨j.1.1, j.1.2, j.2.1, j.2.2, hj⟩

/-- **Theorem 1** of gamma_beta_gompertz.rst for the Beta, its one exception: every row is one-sided at the same age `t`, and there are rows of both kinds. The best are those by which the share found failed fails by `t`, and there is one with every `a`: a whole curve. -/
theorem beta_one_sided_curve (h : ∀ row ∈ rows, InUnit row) (ht : t ∈ Ioo (0 : ℝ) 1) (ho : ∀ row ∈ rows, row.OneSidedAt (Ioo 0 1) t)
    (hF : 0 < (rows.map (failWeight (Ioo 0 1))).sum) (hR : 0 < (rows.map (runWeight (Ioo 0 1))).sum) :
    (∀ a, 0 < a → ∃ b, 0 < b ∧ betaSurv a b t = (rows.map (runWeight (Ioo 0 1))).sum / ((rows.map (failWeight (Ioo 0 1))).sum + (rows.map (runWeight (Ioo 0 1))).sum)) ∧
      ∀ a b, 0 < a → 0 < b → ((∀ a' b', 0 < a' → 0 < b' → betaLogLik rows a' b' ≤ betaLogLik rows a b) ↔
        betaSurv a b t = (rows.map (runWeight (Ioo 0 1))).sum / ((rows.map (failWeight (Ioo 0 1))).sum + (rows.map (runWeight (Ioo 0 1))).sum)) := by
  refine ⟨fun a ha => shape_any ha ht (by positivity) (by rw [div_lt_one (by linarith)]; linarith), fun a b ha hb => ?_⟩
  rw [← both_kinds beta_family (beta_inAges h) ht ho hF hR ⟨(a, b), ha, hb⟩]
  exact ⟨fun k j => k j.1.1 j.1.2 j.2.1 j.2.2, fun k a' b' h1 h2 => k ⟨(a', b'), h1, h2⟩⟩

end Surpyval.GammaBetaGompertzBetaOneAge

#print axioms Surpyval.GammaBetaGompertzBetaOneAge.beta_sharper
#print axioms Surpyval.GammaBetaGompertzBetaOneAge.beta_none_explained
#print axioms Surpyval.GammaBetaGompertzBetaOneAge.beta_one_sided_one_kind
#print axioms Surpyval.GammaBetaGompertzBetaOneAge.beta_one_sided_curve
