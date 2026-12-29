import SurpyvalProofs.PromotionRows
import SurpyvalProofs.PromotionEdge

/-!
# PromotionTime: when there is a best answer

Theorem 22 of `docs/proofs/counts.rst` for an exponential family on the ages above 0 with what `EdgeFam` asks for. `PromotionFour.lean` shows it of the four families of the page.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.PromotionExists

open PromotionHazard PromotionRows PromotionEdge LimitedShareOnePeak LimitedShareOwn

variable {κ : Type} [Fintype κ] [DecidableEq κ]

/-- What Theorem 22 uses of the family. `K` is the closed set of numbers with the members and the edge `t_j = 0` in it, and on the edge the law has a finite hazard where `Pos`. -/
structure EdgeFam (F : ExpFam κ) (hX : F.X = Ioi 0) (K : Set (Option κ → ℝ)) (j : κ) (Pos : (Option κ → ℝ) → Prop) (Enough : Set ℝ → Prop) : Prop where
  closed : IsClosed K
  convex : Convex ℝ K
  low : ∀ t ∈ K, t (some j) ≤ 0
  members : ∀ t ∈ natural F, t ∈ K ∧ t (some j) < 0
  some_member : (natural F).Nonempty
  /-- a finite hazard up to some age is that of a member, or of a law of the edge with `Pos` -/
  finite : ∀ t ∈ K, ∀ x, 0 < x → IntegrableOn (fun u => exp ((hazOf F hX).v t u)) (Ioc 0 x) → t ∈ natural F ∨ t (some j) = 0 ∧ Pos t
  edge_finite : ∀ t ∈ K, t (some j) = 0 → Pos t → ∀ x, IntegrableOn (fun u => exp ((hazOf F hX).v t u)) (Ioc 0 x)
  start : ∃ x0 ∈ K, x0 (some j) = 0 ∧ Pos x0 ∧ ∀ δ : Option κ → ℝ, δ ≠ 0 → (∀ lam : ℝ, 0 ≤ lam → x0 + lam • δ ∈ K) → ∀ A : Set ℝ, A ⊆ Ioi 0 → Enough A →
    (∀ x ∈ A, ∀ u, 0 < u → u ≤ x → dot (hazOf F hX) δ u ≤ 0) → ∃ x ∈ A, dot (hazOf F hX) δ x ≠ 0
  along : ∀ t ∈ K, t (some j) = 0 → Pos t → ∀ o, o ≠ some j → ∀ σ ∈ ({1, -1} : Set ℝ), ∃ ε₀ : ℝ, 0 < ε₀ ∧ (∀ ε, 0 ≤ ε → ε ≤ ε₀ → t + ε • (σ • (unit o : Option κ → ℝ)) ∈ K) ∧
    ∀ x, IntegrableOn (fun u => exp ((hazOf F hX).v t u) * (|σ * (hazOf F hX).T u o| * max 1 (exp (ε₀ * (σ * (hazOf F hX).T u o))))) (Ioc 0 x)
  into : ∀ t ∈ K, t (some j) = 0 → Pos t → ∃ ε₀ : ℝ, 0 < ε₀ ∧ (∀ ε, 0 ≤ ε → ε ≤ ε₀ → t + ε • ((-1 : ℝ) • (unit (some j) : Option κ → ℝ)) ∈ K) ∧
    ∀ x, IntegrableOn (fun u => exp ((hazOf F hX).v t u) * (|-1 * (hazOf F hX).T u (some j)| * max 1 (exp (ε₀ * (-1 * (hazOf F hX).T u (some j)))))) (Ioc 0 x)

variable {F : ExpFam κ} {hX : F.X = Ioi 0} {K : Set (Option κ → ℝ)} {j : κ} {Pos : (Option κ → ℝ) → Prop} {Enough : Set ℝ → Prop} {rows : List PRow}

/-- Every unit is watched from new. -/
def FromNew (rows : List PRow) : Prop := (∀ r ∈ rows, r.Legal) ∧ ∀ r ∈ rows, r.e = 0

/-- The ages of the failures. -/
def failAges (rows : List PRow) : Set ℝ := {x | ∃ r ∈ rows, r.failed = true ∧ r.x = x}

lemma latest (hne : rows ≠ []) : ∃ r ∈ rows, ∀ s ∈ rows, s.x ≤ r.x := by
  induction rows with
  | nil => exact absurd rfl hne
  | cons r rows ih =>
    by_cases h : rows = []
    · subst h; exact ⟨r, by simp, by simp⟩
    · obtain ⟨m, hm, hle⟩ := ih h
      rcases le_total m.x r.x with h1 | h1
      · refine ⟨r, by simp, fun s hs => ?_⟩
        rcases List.mem_cons.mp hs with rfl | hs
        · exact le_rfl
        · exact (hle s hs).trans h1
      · refine ⟨m, by simp [hm], fun s hs => ?_⟩
        rcases List.mem_cons.mp hs with rfl | hs
        · exact h1
        · exact hle s hs

/-- What holds of the family and the rows together. -/
lemma setting (E : EdgeFam F hX K j Pos Enough) (h : FromNew rows) (hA : Enough (failAges rows)) (hne : ∃ r ∈ rows, r.failed = true) : ∃ X, Setting (hazOf F hX) (seenOf rows) K (natural F) (some j) X := by
  have hrows : rows ≠ [] := by rintro rfl; obtain ⟨r, hr, -⟩ := hne; simp at hr
  obtain ⟨m, hm, hle⟩ := latest hrows
  have L := h.1
  have m0 : 0 < m.x := by have := L m hm; exact this.1.trans_lt this.2.1
  -- the hazard is finite for the data exactly if it is up to an age
  have fin_of : ∀ t, (∀ x, IntegrableOn (fun u => exp ((hazOf F hX).v t u)) (Ioc 0 x)) → Finite' (hazOf F hX) (seenOf rows) t := fun t ht =>
    (seen_integral L fun r hr => by rw [h.2 r hr]; exact ht r.x).1
  have fin_to : ∀ t, Finite' (hazOf F hX) (seenOf rows) t → IntegrableOn (fun u => exp ((hazOf F hX).v t u)) (Ioc 0 m.x) := fun t ht => by
    have n0 := (L m hm).2.2
    have hsub : Ioc 0 m.x ⊆ Ioi 0 := fun u hu => hu.1
    refine Integrable.mono' ((ht.mono_set hsub).const_mul m.n⁻¹) (((cont_v t).mono hsub).rexp.aestronglyMeasurable measurableSet_Ioc) ((ae_restrict_iff' measurableSet_Ioc).mpr (ae_of_all _ fun u hu => ?_))
    rw [Real.norm_of_nonneg (exp_pos _).le, le_inv_mul_iff₀ n0]
    have : m.n ≤ (seenOf rows).W u := by
      have := List.single_le_sum (fun y hy => by
        obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hy
        exact indicator_nonneg (fun _ _ => (L s hs).2.2.le) _) _ (List.mem_map_of_mem (f := fun r : PRow => (Ioc r.e r.x).indicator (fun _ => r.n) u) hm)
      rw [indicator_of_mem (by rw [h.2 m hm]; exact hu)] at this
      exact this
    exact mul_le_mul_of_nonneg_right this (exp_pos _).le
  have smooth : ∀ (t : Option κ → ℝ) (o : Option κ) (σ ε₀ : ℝ), 0 < ε₀ → (∀ ε, 0 ≤ ε → ε ≤ ε₀ → t + ε • (σ • (unit o : Option κ → ℝ)) ∈ K) →
      (∀ x, IntegrableOn (fun u => exp ((hazOf F hX).v t u) * (|σ * (hazOf F hX).T u o| * max 1 (exp (ε₀ * (σ * (hazOf F hX).T u o))))) (Ioc 0 x)) → Smooth (hazOf F hX) (seenOf rows) K t (σ • unit o) := fun t o σ ε₀ h1 h2 h3 => by
    refine ⟨ε₀, h1, h2, ?_⟩
    have := (seen_integral L (f := fun u => exp ((hazOf F hX).v t u) * (|σ * (hazOf F hX).T u o| * max 1 (exp (ε₀ * (σ * (hazOf F hX).T u o))))) fun r hr => by rw [h.2 r hr]; exact h3 r.x).1
    have e : (fun u => load (hazOf F hX) (seenOf rows) t u * (|dot (hazOf F hX) (σ • unit o) u| * max 1 (exp (ε₀ * dot (hazOf F hX) (σ • unit o) u)))) = fun u => (seenOf rows).W u * (exp ((hazOf F hX).v t u) * (|σ * (hazOf F hX).T u o| * max 1 (exp (ε₀ * (σ * (hazOf F hX).T u o))))) := by
      funext u; unfold load; rw [dot_smul, dot_unit]; ring
    rw [e]; exact this
  have pos_of : ∀ t ∈ K, t (some j) = 0 → Finite' (hazOf F hX) (seenOf rows) t → Pos t := fun t ht h0 hf => by
    rcases E.finite t ht m.x m0 (fin_to t hf) with h1 | h1
    · exact absurd h0 (E.members t h1).2.ne
    · exact h1.2
  refine ⟨m.x, seen_good L, fun u hu => seen_pos L hm ⟨by rw [h.2 m hm]; exact hu.1, hu.2.le⟩, E.closed, E.convex, E.low, fun t => ⟨fun ht => ⟨(E.members t ht).1, (E.members t ht).2, natural_fin L ht⟩, fun ⟨h1, h2, h3⟩ => ?_⟩, E.some_member, fun δ hδ => hazards_differ L hrows hδ, ?_, fun t ht h0 hf o ho => ?_, fun t ht h0 hf => ?_⟩
  · exact (E.finite t h1 m.x m0 (fin_to t h3)).resolve_right fun h => h2.ne h.1
  · obtain ⟨x0, k1, k2, k3, k4⟩ := E.start
    refine ⟨x0, k1, k2, fin_of x0 (E.edge_finite x0 k1 k2 k3), fun δ hδ hray => ?_⟩
    by_contra hcon
    push Not at hcon
    obtain ⟨c1, c2⟩ := hcon
    -- no age up to the last has a higher hazard along the ray
    have low : ∀ u, 0 < u → u ≤ m.x → dot (hazOf F hX) δ u ≤ 0 := fun u hu hux => by
      rcases hux.lt_or_eq with hlt | rfl
      · exact c1 u ⟨hu, hlt⟩
      · have hc : ContinuousWithinAt (dot (hazOf F hX) δ) (Iio m.x) m.x := ((cont_dot δ).continuousAt (Ioi_mem_nhds hu)).continuousWithinAt
        refine le_of_tendsto hc.tendsto ?_
        filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (Ioi_mem_nhds hu)] with w h1 h2 using c1 w ⟨h2, h1⟩
    obtain ⟨x, ⟨r, hr, hrf, hrx⟩, hx⟩ := k4 δ hδ hray (failAges rows) (by rintro x ⟨r, hr, -, rfl⟩; have := L r hr; exact this.1.trans_lt this.2.1) hA (by
      rintro x ⟨r, hr, -, rfl⟩ u hu hux; exact low u hu (hux.trans (hle r hr)))
    -- so the failures lose
    have neg : rise (hazOf F hX) (seenOf rows) δ < 0 := by
      unfold rise
      have each : ∀ f ∈ (seenOf rows).fails, f.2 * dot (hazOf F hX) δ f.1 ≤ 0 := fun f hf => by
        obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hf
        have hs := (List.mem_filter.mp hs).1
        have ls := L s hs
        exact mul_nonpos_of_nonneg_of_nonpos ls.2.2.le (low s.x (ls.1.trans_lt ls.2.1) (hle s hs))
      have mem : (r.x, r.n) ∈ (seenOf rows).fails := List.mem_map.mpr ⟨r, List.mem_filter.mpr ⟨hr, hrf⟩, rfl⟩
      have lr := L r hr
      have one : r.n * dot (hazOf F hX) δ r.x < 0 := mul_neg_of_pos_of_neg lr.2.2 (lt_of_le_of_ne (low r.x (lr.1.trans_lt lr.2.1) (hle r hr)) (by rw [hrx]; exact hx))
      generalize (seenOf rows).fails = l at each mem
      induction l with
      | nil => simp at mem
      | cons f l ih =>
        simp only [List.map_cons, List.sum_cons]
        have f0 := each f List.mem_cons_self
        have l0 := list_nonpos fun y hy => each y (List.mem_cons_of_mem f hy)
        rcases List.mem_cons.mp mem with rfl | mem
        · linarith
        · linarith [ih (fun y hy => each y (List.mem_cons_of_mem _ hy)) mem]
    exact absurd neg (not_lt.mpr c2)
  · have P := pos_of t ht h0 hf
    obtain ⟨ε₁, a1, a2, a3⟩ := E.along t ht h0 P o ho 1 (by simp)
    obtain ⟨ε₂, b1, b2, b3⟩ := E.along t ht h0 P o ho (-1) (by simp)
    have s1 := smooth t o 1 ε₁ a1 a2 a3
    have s2 := smooth t o (-1) ε₂ b1 b2 b3
    rw [one_smul] at s1
    rw [neg_smul, one_smul] at s2
    exact ⟨s1, s2⟩
  · obtain ⟨ε₁, a1, a2, a3⟩ := E.into t ht h0 (pos_of t ht h0 hf)
    have s1 := smooth t (some j) (-1) ε₁ a1 a2 a3
    rwa [neg_smul, one_smul] at s1
where
  list_nonpos {l : List (ℝ × ℝ)} {f : ℝ × ℝ → ℝ} (h : ∀ y ∈ l, f y ≤ 0) : (l.map f).sum ≤ 0 := by
    induction l with
    | nil => simp
    | cons y l ih =>
      simp only [List.map_cons, List.sum_cons]
      linarith [h y List.mem_cons_self, ih fun z hz => h z (List.mem_cons_of_mem _ hz)]

/-- The page's `s`: with `g = T_j` and `v₀` the log of the hazard of the law `t`, `Σ n ∫ g e^{v₀} - Σ d g`. -/
noncomputable def turn (F : ExpFam κ) (hX : F.X = Ioi 0) (j : κ) (rows : List PRow) (t : Option κ → ℝ) : ℝ :=
  (rows.map fun r => r.n * ∫ u in Ioc 0 r.x, F.T u j * exp ((hazOf F hX).v t u)).sum - (rows.map fun r => if r.failed then r.n * F.T r.x j else 0).sum

lemma turn_eq (E : EdgeFam F hX K j Pos Enough) (h : FromNew rows) {t : Option κ → ℝ} (ht : t ∈ K) (h0 : t (some j) = 0) (hp : Pos t) : inward (hazOf F hX) (seenOf rows) t (some j) = turn F hX j rows t := by
  obtain ⟨ε₀, h1, -, h3⟩ := E.into t ht h0 hp
  have hi : ∀ x, IntegrableOn (fun u => F.T u j * exp ((hazOf F hX).v t u)) (Ioc 0 x) := fun x => by
    have hsub : Ioc 0 x ⊆ Ioi 0 := fun u hu => hu.1
    have cT : ContinuousOn (fun u => F.T u j) (Ioi 0) := by have := continuousOn_pi.mp F.cont_T j; rwa [hX] at this
    refine Integrable.mono' (h3 x) (((cT.mul (cont_v t).rexp).mono hsub).aestronglyMeasurable measurableSet_Ioc) (ae_of_all _ fun u => ?_)
    rw [norm_mul, Real.norm_eq_abs, Real.norm_of_nonneg (exp_pos _).le, mul_comm]
    refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
    have e : (hazOf F hX).T u (some j) = F.T u j := rfl
    rw [e, neg_one_mul, abs_neg]
    exact le_mul_of_one_le_right (abs_nonneg _) (le_max_left _ _)
  have int := (seen_integral h.1 (f := fun u => F.T u j * exp ((hazOf F hX).v t u)) fun r hr => by rw [h.2 r hr]; exact hi r.x).2
  have d : ∀ u, dot (hazOf F hX) (-unit (some j)) u = -F.T u j := fun u => by
    rw [show -unit (some j) = (-1 : ℝ) • (unit (some j) : Option κ → ℝ) by rw [neg_smul, one_smul], dot_smul, dot_unit, neg_one_mul]; rfl
  unfold inward slopeAt turn
  have e1 : ∫ u in Ioi (0 : ℝ), load (hazOf F hX) (seenOf rows) t u * dot (hazOf F hX) (-unit (some j)) u = -(rows.map fun r => r.n * ∫ u in Ioc 0 r.x, F.T u j * exp ((hazOf F hX).v t u)).sum := by
    have : (fun u => load (hazOf F hX) (seenOf rows) t u * dot (hazOf F hX) (-unit (some j)) u) = fun u => -((seenOf rows).W u * (F.T u j * exp ((hazOf F hX).v t u))) := by funext u; rw [d]; unfold load; ring
    rw [this, integral_neg, int, List.map_congr_left fun r hr => by rw [h.2 r hr]]
  have e2 : rise (hazOf F hX) (seenOf rows) (-unit (some j)) = -(rows.map fun r => if r.failed then r.n * F.T r.x j else 0).sum := by
    unfold rise seenOf; simp only [d]
    clear int hi e1 h
    induction rows with
    | nil => simp
    | cons r rows ih =>
      by_cases hf : r.failed = true
      · simp only [List.filter_cons, hf, ite_true, List.map_cons, List.sum_cons, ih]; ring
      · simp only [Bool.not_eq_true] at hf
        simp only [List.filter_cons, hf, Bool.false_eq_true, ite_false, List.map_cons, List.sum_cons, ih]; ring
  rw [e1, e2]; ring

variable {M : Type} [TopologicalSpace M] {S : Set M} {nat : M → κ → ℝ} {inv : (κ → ℝ) → M} {dens : M → ℝ → ℝ}

/-- **Theorem 22** of counts.rst, for a family with `EdgeFam`. The laws with `q = 0` have one that is above all others of them, `t`. With `s` at `t`: there is a best answer exactly if `s > 0`; and if `s ≤ 0` every member is less likely than `t`, and members come as near to it as one likes. -/
theorem promotion_exists (E : EdgeFam F hX K j Pos Enough) (ho : Own F S nat inv dens) (h : FromNew rows) (hA : Enough (failAges rows)) (hne : ∃ r ∈ rows, r.failed = true) :
    ∃ t ∈ K, t (some j) = 0 ∧ Pos t ∧
      (∀ y ∈ K, y (some j) = 0 → Pos y → y ≠ t → PromotionHazard.logLik (hazOf F hX) (seenOf rows) y < PromotionHazard.logLik (hazOf F hX) (seenOf rows) t) ∧
      ((∃ q, Highest (fun q : ℝ × M => promoLik rows q.1 (dens q.2)) (Ioi 0 ×ˢ S) q) ↔ 0 < turn F hX j rows t) ∧
      (turn F hX j rows t ≤ 0 → (∀ q ∈ Ioi (0 : ℝ) ×ˢ S, promoLik rows q.1 (dens q.2) < PromotionHazard.logLik (hazOf F hX) (seenOf rows) t) ∧
        ∀ η : ℝ, 0 < η → ∃ q ∈ Ioi (0 : ℝ) ×ˢ S, PromotionHazard.logLik (hazOf F hX) (seenOf rows) t - η < promoLik rows q.1 (dens q.2)) := by
  obtain ⟨X, W⟩ := setting E h hA hne
  obtain ⟨t, htK, ht0, ft, uniq, iff, low⟩ := edge_or_member W
  have hrows : rows ≠ [] := by rintro rfl; obtain ⟨r, hr, -⟩ := hne; simp at hr
  -- `t` has a finite hazard
  have finP : ∀ y ∈ K, y (some j) = 0 → Pos y → Finite' (hazOf F hX) (seenOf rows) y := fun y hy h0 hp => (seen_integral h.1 fun r hr => by rw [h.2 r hr]; exact E.edge_finite y hy h0 hp r.x).1
  obtain ⟨m, hm, hle⟩ := latest hrows
  have L := h.1
  have m0 : 0 < m.x := by have := L m hm; exact this.1.trans_lt this.2.1
  have hp : Pos t := by
    have n0 := (L m hm).2.2
    have hsub : Ioc 0 m.x ⊆ Ioi 0 := fun u hu => hu.1
    have : IntegrableOn (fun u => exp ((hazOf F hX).v t u)) (Ioc 0 m.x) := by
      refine Integrable.mono' ((ft.mono_set hsub).const_mul m.n⁻¹) (((cont_v t).mono hsub).rexp.aestronglyMeasurable measurableSet_Ioc) ((ae_restrict_iff' measurableSet_Ioc).mpr (ae_of_all _ fun u hu => ?_))
      rw [Real.norm_of_nonneg (exp_pos _).le, le_inv_mul_iff₀ n0]
      have : m.n ≤ (seenOf rows).W u := by
        have := List.single_le_sum (fun y hy => by
          obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hy
          exact indicator_nonneg (fun _ _ => (L s hs).2.2.le) _) _ (List.mem_map_of_mem (f := fun r : PRow => (Ioc r.e r.x).indicator (fun _ => r.n) u) hm)
        rw [indicator_of_mem (by rw [h.2 m hm]; exact hu)] at this
        exact this
      exact mul_le_mul_of_nonneg_right this (exp_pos _).le
    exact ((E.finite t htK m.x m0 this).resolve_left fun h1 => (E.members t h1).2.ne ht0).2
  have eT := turn_eq E h htK ht0 hp
  rw [eT] at iff low
  -- the members, in their own parameters
  have back : ∀ y ∈ natural F, ∃ q ∈ Ioi (0 : ℝ) ×ˢ S, numbers F nat q = y := fun y hy => by
    refine ⟨(exp (y none + F.A fun i => y (some i)), inv fun i => y (some i)), ⟨exp_pos _, ho.fro _ hy⟩, ?_⟩
    have er := ho.right _ hy
    funext o
    cases o with
    | none => simp only [numbers]; rw [er, log_exp]; ring
    | some i => exact congrFun er i
  have val : ∀ q ∈ Ioi (0 : ℝ) ×ˢ S, promoLik rows q.1 (dens q.2) = PromotionHazard.logLik (hazOf F hX) (seenOf rows) (numbers F nat q) := fun q hq => promo_eq ho L hq.1 hq.2
  have there : ∀ q ∈ Ioi (0 : ℝ) ×ˢ S, numbers F nat q ∈ natural F := fun q hq => numbers_natural ho hq.2
  refine ⟨t, htK, ht0, hp, fun y hy h0 hy' hyt => uniq y hy h0 (finP y hy h0 hy') hyt, Iff.trans ?_ iff, fun hs => ⟨fun q hq => ?_, fun η hη => ?_⟩⟩
  · constructor
    · rintro ⟨q, hq, hb⟩
      refine ⟨_, there q hq, fun y hy => ?_⟩
      obtain ⟨q', hq', rfl⟩ := back y hy
      rw [← val q hq, ← val q' hq']; exact hb q' hq'
    · rintro ⟨x, hx, hb⟩
      obtain ⟨q, hq, rfl⟩ := back x hx
      refine ⟨q, hq, fun q' hq' => ?_⟩
      simp only
      rw [val q hq, val q' hq']; exact hb _ (there q' hq')
  · rw [val q hq]; exact (low hs).1 _ (there q hq)
  · obtain ⟨y, hy, hlt⟩ := (low hs).2 η hη
    obtain ⟨q, hq, rfl⟩ := back y hy
    exact ⟨q, hq, by rw [val q hq]; exact hlt⟩

end Surpyval.PromotionExists

#print axioms Surpyval.PromotionExists.promotion_exists
