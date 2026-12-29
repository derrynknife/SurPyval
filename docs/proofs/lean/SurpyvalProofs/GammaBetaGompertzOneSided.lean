import SurpyvalProofs.GammaBetaGompertzOneAge
import SurpyvalProofs.GeneralBest

/-!
# Rows that say only on which side of an age a unit failed

Lemmas 3 and 4 of `docs/proofs/gamma_beta_gompertz.rst`, and what Theorems 2 (ii) and 3 (ii) share. A *mark* is an age with the weight found failed by it and the weight still running at it. `best p` is the highest value that one share failed, the same at every age, can reach: the page's `E`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzOneSided

/-- An age, the weight found failed by it, the weight still running at it. -/
abbrev Mark := ℝ × ℝ × ℝ

/-- The weight found failed, and that still running. -/
noncomputable def fails (Q : List Mark) : ℝ := (Q.map fun q => q.2.1).sum
noncomputable def runs (Q : List Mark) : ℝ := (Q.map fun q => q.2.2).sum

/-- The log-likelihood of the marks, when the chance to fail by an age `x` is `F x`. -/
noncomputable def markLik (Q : List Mark) (F : ℝ → ℝ) : ℝ := (Q.map fun q => q.2.1 * log (F q.1) + q.2.2 * log (1 - F q.1)).sum

/-- The share found failed: the page's `p̂`. -/
noncomputable def share (Q : List Mark) : ℝ := fails Q / (fails Q + runs Q)

/-- The page's `E`. -/
noncomputable def flatLik (Q : List Mark) : ℝ := fails Q * log (share Q) + runs Q * log (1 - share Q)

/-- No weight is below 0. -/
def Fair (Q : List Mark) : Prop := ∀ q ∈ Q, 0 ≤ q.2.1 ∧ 0 ≤ q.2.2

/-- Some unit was found failed by an age, and some other still running at a later one: no one age explains the marks. -/
def Crossed (Q : List Mark) : Prop := ∃ q ∈ Q, ∃ r ∈ Q, 0 < q.2.1 ∧ 0 < r.2.2 ∧ q.1 < r.1

variable {Q : List Mark} {F : ℝ → ℝ}

lemma sum_map_sub {α : Type*} (l : List α) (f g : α → ℝ) : (l.map fun x => f x - g x).sum = (l.map f).sum - (l.map g).sum := by
  induction l with
  | nil => simp
  | cons x l ih => simp only [List.map_cons, List.sum_cons, ih]; ring

lemma sum_pos_of {α : Type*} {l : List α} {f : α → ℝ} (h : ∀ x ∈ l, 0 ≤ f x) {a : α} (ha : a ∈ l) (p : 0 < f a) : 0 < (l.map f).sum := by
  have := List.sum_lt_sum (l := l) (fun _ => (0 : ℝ)) f h ⟨a, ha, p⟩
  simpa using this

lemma share_in (h : Fair Q) (c : Crossed Q) : 0 < fails Q ∧ 0 < runs Q ∧ 0 < share Q ∧ share Q < 1 := by
  obtain ⟨q, hq, r, hr, h1, h2, -⟩ := c
  have a : 0 < fails Q := sum_pos_of (fun x hx => (h x hx).1) hq h1
  have b : 0 < runs Q := sum_pos_of (fun x hx => (h x hx).2) hr h2
  exact ⟨a, b, by unfold share; positivity, by unfold share; rw [div_lt_one (by linarith)]; linarith⟩

lemma markLik_const (p : ℝ) : markLik Q (fun _ => p) = fails Q * log p + runs Q * log (1 - p) := by
  unfold markLik fails runs
  rw [List.sum_map_add, List.sum_map_mul_right, List.sum_map_mul_right]

/-- One share, the same at every age, is at most `E`. -/
lemma const_le (h : Fair Q) (c : Crossed Q) {p : ℝ} (h0 : 0 < p) (h1 : p < 1) : fails Q * log p + runs Q * log (1 - p) ≤ flatLik Q := by
  obtain ⟨a, b, s0, s1⟩ := share_in h c
  have e : runs Q / (fails Q + runs Q) = 1 - share Q := by unfold share; field_simp; ring
  by_cases q : 1 - p = runs Q / (fails Q + runs Q)
  · rw [e] at q; have : p = share Q := by linarith
    rw [this]; rfl
  · have := GammaBetaGompertzGamma.two_kinds a b (by linarith : 0 < 1 - p) (by linarith) q
    rw [sub_sub_cancel, e, sub_sub_cancel] at this; exact this.le

/-- If the sums of `d` over the marks up to any age are at least 0, and the whole sum is 0, the sum of `d F` is at most 0 for a rising `F`. -/
lemma layers {d : Mark → ℝ} (h0 : ∀ q ∈ Q, 0 < F q.1 ∧ F q.1 < 1) (up : ∀ q ∈ Q, ∀ r ∈ Q, q.1 < r.1 → F q.1 < F r.1) (tot : (Q.map d).sum = 0)
    (low : ∀ y : ℝ, 0 ≤ (Q.map fun q => if q.1 ≤ y then d q else 0).sum) : (Q.map fun q => d q * F q.1).sum ≤ 0 := by
  -- the marks at which `F` is at most `u` are those up to some age
  have cut : ∀ u : ℝ, 0 ≤ (Q.map fun q => if F q.1 ≤ u then d q else 0).sum := fun u => by
    by_cases hne : ∃ q ∈ Q, F q.1 ≤ u
    · set A := (Q.filter fun q => F q.1 ≤ u).map Prod.fst with hA
      have hAne : A.toFinset.Nonempty := by
        obtain ⟨q, hq, hu⟩ := hne
        exact ⟨q.1, by simp only [hA, List.mem_toFinset, List.mem_map, List.mem_filter, decide_eq_true_eq]; exact ⟨q, ⟨hq, hu⟩, rfl⟩⟩
      set y := A.toFinset.max' hAne
      have hy : y ∈ A.toFinset := A.toFinset.max'_mem hAne
      simp only [hA, List.mem_toFinset, List.mem_map, List.mem_filter, decide_eq_true_eq] at hy
      obtain ⟨r, ⟨hr, hru⟩, ery⟩ := hy
      refine (low y).trans_eq (congrArg List.sum (List.map_congr_left fun q hq => ?_))
      have : q.1 ≤ y ↔ F q.1 ≤ u := by
        constructor
        · intro k
          rcases eq_or_lt_of_le k with e | e
          · rw [e, ← ery]; exact hru
          · rw [← ery] at e; exact (up q hq r hr e).le.trans hru
        · intro k
          exact A.toFinset.le_max' _ (by simp only [hA, List.mem_toFinset, List.mem_map, List.mem_filter, decide_eq_true_eq]; exact ⟨q, ⟨hq, k⟩, rfl⟩)
      simp only [this]
    · push Not at hne
      refine le_of_eq (Eq.symm ?_)
      rw [List.map_congr_left fun q hq => ite_eq_right (not_le.2 (hne q hq))]; simp
  have one : ∀ g : ℝ, 0 < g → g < 1 → ∀ w : ℝ, IntegrableOn (fun u => if g ≤ u then w else 0) (Ioc 0 1) ∧ ∫ u in Ioc (0 : ℝ) 1, (if g ≤ u then w else 0) = w * (1 - g) := fun g hg hg1 w => by
    have e : (fun u => if g ≤ u then w else 0) = (Ici g).indicator fun _ => w := by funext u; simp [indicator, mem_Ici]
    rw [e]
    refine ⟨(integrableOn_const (by simp)).indicator measurableSet_Ici, ?_⟩
    rw [setIntegral_indicator measurableSet_Ici, setIntegral_const]
    have : Ioc 0 1 ∩ Ici g = Icc g 1 := by ext u; simp only [mem_inter_iff, mem_Ioc, mem_Ici, mem_Icc]; constructor <;> intro k <;> [exact ⟨k.2, k.1.2⟩; exact ⟨⟨hg.trans_le k.1, k.2⟩, k.1⟩]
    rw [this, smul_eq_mul, Real.volume_real_Icc_of_le hg1.le]; ring
  have int : ∀ R : List Mark, (∀ q ∈ R, q ∈ Q) → IntegrableOn (fun u => (R.map fun q => if F q.1 ≤ u then d q else 0).sum) (Ioc 0 1) ∧
      ∫ u in Ioc (0 : ℝ) 1, (R.map fun q => if F q.1 ≤ u then d q else 0).sum = (R.map fun q => d q * (1 - F q.1)).sum := fun R => by
    induction R with
    | nil => intro _; simp
    | cons q R ih =>
      intro sub
      obtain ⟨i1, e1⟩ := ih fun r hr => sub r (by simp [hr])
      obtain ⟨a, b⟩ := h0 q (sub q (by simp))
      obtain ⟨i2, e2⟩ := one (F q.1) a b (d q)
      simp only [List.map_cons, List.sum_cons]
      exact ⟨i2.add i1, by rw [integral_add i2 i1, e1, e2]⟩
  have pos : 0 ≤ (Q.map fun q => d q * (1 - F q.1)).sum := by
    rw [← (int Q fun q hq => hq).2]; exact integral_nonneg fun u => cut u
  have e : (Q.map fun q => d q * (1 - F q.1)).sum = (Q.map d).sum - (Q.map fun q => d q * F q.1).sum := by
    rw [← sum_map_sub]; exact congrArg List.sum (List.map_congr_left fun q _ => by ring)
  rw [e, tot] at pos; linarith

/-- `log` below its tangent, and strictly but where it touches. -/
lemma log_touch {p z : ℝ} (hp : 0 < p) (hz : 0 < z) : log z ≤ log p + (z - p) / p ∧ (z ≠ p → log z < log p + (z - p) / p) := by
  have e : (z - p) / p = z / p - 1 := by field_simp
  have q := log_div hz.ne' hp.ne'
  refine ⟨by have := log_le_sub_one_of_pos (div_pos hz hp); rw [e]; linarith, fun hne => ?_⟩
  have := log_lt_sub_one_of_pos (div_pos hz hp) fun k => hne ((div_eq_one_iff_eq hp.ne').1 k)
  rw [e]; linarith

/-- **Lemma 3** of gamma_beta_gompertz.rst. Every row says only on which side of an age its unit failed, and no age explains them all. If, for the rows up to each age, the weight found failed is at least `p̂` times their weight, every law whose distribution function rises strictly has a log-likelihood below `E`. -/
theorem one_sided_below (h : Fair Q) (c : Crossed Q) (h0 : ∀ q ∈ Q, 0 < F q.1 ∧ F q.1 < 1) (up : ∀ q ∈ Q, ∀ r ∈ Q, q.1 < r.1 → F q.1 < F r.1)
    (young : ∀ y : ℝ, share Q * (Q.map fun q => if q.1 ≤ y then q.2.1 + q.2.2 else 0).sum ≤ (Q.map fun q => if q.1 ≤ y then q.2.1 else 0).sum) :
    markLik Q F < flatLik Q := by
  obtain ⟨a, b, p0, p1⟩ := share_in h c
  set p := share Q with hp
  have p1' : 0 < 1 - p := by linarith
  set d : Mark → ℝ := fun q => q.2.1 - p * (q.2.1 + q.2.2) with hd
  have tot : (Q.map d).sum = 0 := by
    have : (Q.map d).sum = fails Q - p * (fails Q + runs Q) := by
      unfold fails runs; rw [sum_map_sub, List.sum_map_mul_left, List.sum_map_add]
    rw [this, hp]; unfold share; field_simp; ring
  have l := layers (d := d) h0 up tot fun y => by
    have : (Q.map fun q => if q.1 ≤ y then d q else 0).sum = (Q.map fun q => if q.1 ≤ y then q.2.1 else 0).sum - p * (Q.map fun q => if q.1 ≤ y then q.2.1 + q.2.2 else 0).sum := by
      rw [← List.sum_map_mul_left, ← sum_map_sub]
      exact congrArg List.sum (List.map_congr_left fun q _ => by split_ifs <;> simp [hd])
    rw [this]; linarith [young y]
  have key : markLik Q F < (Q.map fun q => (q.2.1 * log p + q.2.2 * log (1 - p)) + (p * (1 - p))⁻¹ * (d q * F q.1 - p * d q)).sum := by
    have term : ∀ q ∈ Q, q.2.1 * log (F q.1) + q.2.2 * log (1 - F q.1) ≤ (q.2.1 * log p + q.2.2 * log (1 - p)) + (p * (1 - p))⁻¹ * (d q * F q.1 - p * d q) ∧
        ((0 < q.2.1 ∨ 0 < q.2.2) → F q.1 ≠ p → q.2.1 * log (F q.1) + q.2.2 * log (1 - F q.1) < (q.2.1 * log p + q.2.2 * log (1 - p)) + (p * (1 - p))⁻¹ * (d q * F q.1 - p * d q)) := fun q hq => by
      obtain ⟨f0, r0⟩ := h q hq
      obtain ⟨g0, g1⟩ := h0 q hq
      obtain ⟨t1, t1'⟩ := log_touch p0 g0
      obtain ⟨t2, t2'⟩ := log_touch p1' (by linarith : 0 < 1 - F q.1)
      have e : (q.2.1 * log p + q.2.2 * log (1 - p)) + (p * (1 - p))⁻¹ * (d q * F q.1 - p * d q) = q.2.1 * (log p + (F q.1 - p) / p) + q.2.2 * (log (1 - p) + (1 - F q.1 - (1 - p)) / (1 - p)) := by
        simp only [hd]; field_simp; ring
      rw [e]
      have m1 := mul_le_mul_of_nonneg_left t1 f0
      have m2 := mul_le_mul_of_nonneg_left t2 r0
      refine ⟨add_le_add m1 m2, fun hw hne => ?_⟩
      rcases hw with w | w
      · exact add_lt_add_of_lt_of_le (mul_lt_mul_of_pos_left (t1' hne) w) m2
      · exact add_lt_add_of_le_of_lt m1 (mul_lt_mul_of_pos_left (t2' fun k => hne (by linarith)) w)
    unfold markLik
    refine List.sum_lt_sum _ _ (fun q hq => (term q hq).1) ?_
    obtain ⟨q, hq, r, hr, h1, h2, lt⟩ := c
    have := up q hq r hr lt
    by_cases e : F q.1 = p
    · exact ⟨r, hr, (term r hr).2 (Or.inr h2) (by linarith)⟩
    · exact ⟨q, hq, (term q hq).2 (Or.inl h1) e⟩
  refine key.trans_le ?_
  rw [List.sum_map_add, List.sum_map_mul_left, sum_map_sub, List.sum_map_mul_left, List.sum_map_add, List.sum_map_mul_right, List.sum_map_mul_right, show (Q.map fun q => d q).sum = 0 from tot]
  have : (p * (1 - p))⁻¹ * ((Q.map fun q => d q * F q.1).sum - p * 0) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)
  unfold flatLik fails runs at *
  linarith

/-- The mean of `y` over the units found failed, and over those still running. -/
noncomputable def failMean (Q : List Mark) (y : ℝ → ℝ) : ℝ := (Q.map fun q => q.2.1 * y q.1).sum / fails Q
noncomputable def runMean (Q : List Mark) (y : ℝ → ℝ) : ℝ := (Q.map fun q => q.2.2 * y q.1).sum / runs Q

lemma concave_touch {U : ℝ → ℝ} (hU : StrictConcaveOn ℝ univ U) {m a : ℝ} (da : HasDerivAt U a m) {z : ℝ} (hz : z ≠ m) : U z < U m + a * (z - m) := by
  have t : ∀ w : ℝ, U w ≤ U m + a * (w - m) := fun w => by
    refine GeneralBest.le_tangent hU.concaveOn (mem_univ m) (mem_univ w) ?_
    have l : HasDerivAt (fun t : ℝ => m + t • (w - m)) (w - m) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (w - m)).const_add m
    have da' : HasDerivAt U a (m + (0 : ℝ) • (w - m)) := by simpa using da
    exact da'.comp (0 : ℝ) l
  have := hU.2 (mem_univ z) (mem_univ m) hz (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
  have q := t ((1 / 2 : ℝ) • z + (1 / 2 : ℝ) • m)
  simp only [smul_eq_mul] at this q
  linarith

/-- **Lemma 4** of gamma_beta_gompertz.rst. Let `y` rise with the age, and let the logs of the chance to fail before and after be strictly concave in `y` (as they are if the density of `y` is strictly log-concave, by Lemma 1 of the first page). Every row is one-sided and no age explains them all. If the mean `y` of the units found failed is
at most that of the units still running, the log-likelihood is below `E`. -/
theorem spread_below (h : Fair Q) (c : Crossed Q) {y G : ℝ → ℝ} (up : ∀ q ∈ Q, ∀ r ∈ Q, q.1 < r.1 → y q.1 < y r.1) (G0 : ∀ u, 0 < G u ∧ G u < 1) (Gup : StrictMono G)
    (c1 : StrictConcaveOn ℝ univ fun u => log (G u)) (c2 : StrictConcaveOn ℝ univ fun u => log (1 - G u)) (dG : Differentiable ℝ G) (mean : failMean Q y ≤ runMean Q y) :
    markLik Q (fun x => G (y x)) < flatLik Q := by
  obtain ⟨a, b, p0, p1⟩ := share_in h c
  set u := failMean Q y with hu
  set v := runMean Q y with hv
  have d1 : HasDerivAt (fun u => log (G u)) _ u := ((dG u).hasDerivAt.log (G0 u).1.ne')
  have d2 : HasDerivAt (fun u => log (1 - G u)) _ v := (((dG v).hasDerivAt.const_sub 1).log (by linarith [(G0 v).2]))
  set s1 := deriv G u / G u
  set s2 := -deriv G v / (1 - G v)
  have last : fails Q * log (G u) + runs Q * log (1 - G v) ≤ flatLik Q ∧ (u < v → fails Q * log (G u) + runs Q * log (1 - G v) < flatLik Q) := by
    have k := const_le h c (G0 u).1 (G0 u).2
    refine ⟨?_, fun lt => ?_⟩
    · have := log_le_log (by linarith [(G0 v).2]) (by linarith [Gup.monotone mean] : 1 - G v ≤ 1 - G u)
      nlinarith
    · have := log_lt_log (by linarith [(G0 v).2]) (by linarith [Gup lt] : 1 - G v < 1 - G u)
      nlinarith
  have sums : (Q.map fun q => q.2.1 * (log (G u) + s1 * (y q.1 - u)) + q.2.2 * (log (1 - G v) + s2 * (y q.1 - v))).sum = fails Q * log (G u) + runs Q * log (1 - G v) := by
    have e : ∀ q : Mark, q.2.1 * (log (G u) + s1 * (y q.1 - u)) + q.2.2 * (log (1 - G v) + s2 * (y q.1 - v)) = (q.2.1 * (log (G u) - s1 * u) + s1 * (q.2.1 * y q.1)) + (q.2.2 * (log (1 - G v) - s2 * v) + s2 * (q.2.2 * y q.1)) := fun q => by ring
    simp only [e]
    rw [List.sum_map_add, List.sum_map_add, List.sum_map_add, List.sum_map_mul_right, List.sum_map_mul_left, List.sum_map_mul_right, List.sum_map_mul_left]
    have e1 : (Q.map fun q => q.2.1 * y q.1).sum = u * fails Q := by rw [hu]; unfold failMean; field_simp
    have e2 : (Q.map fun q => q.2.2 * y q.1).sum = v * runs Q := by rw [hv]; unfold runMean; field_simp
    rw [e1, e2]; unfold fails runs; ring
  have term : ∀ q ∈ Q, q.2.1 * log (G (y q.1)) + q.2.2 * log (1 - G (y q.1)) ≤ q.2.1 * (log (G u) + s1 * (y q.1 - u)) + q.2.2 * (log (1 - G v) + s2 * (y q.1 - v)) ∧
      ((0 < q.2.1 ∧ y q.1 ≠ u) ∨ (0 < q.2.2 ∧ y q.1 ≠ v) → q.2.1 * log (G (y q.1)) + q.2.2 * log (1 - G (y q.1)) < q.2.1 * (log (G u) + s1 * (y q.1 - u)) + q.2.2 * (log (1 - G v) + s2 * (y q.1 - v))) := fun q hq => by
    obtain ⟨f0, r0⟩ := h q hq
    have t1 : y q.1 ≠ u → log (G (y q.1)) < log (G u) + s1 * (y q.1 - u) := fun k => concave_touch c1 d1 k
    have t2 : y q.1 ≠ v → log (1 - G (y q.1)) < log (1 - G v) + s2 * (y q.1 - v) := fun k => concave_touch c2 d2 k
    have t1' : log (G (y q.1)) ≤ log (G u) + s1 * (y q.1 - u) := by
      by_cases k : y q.1 = u
      · rw [k, sub_self, mul_zero, add_zero]
      · exact (t1 k).le
    have t2' : log (1 - G (y q.1)) ≤ log (1 - G v) + s2 * (y q.1 - v) := by
      by_cases k : y q.1 = v
      · rw [k, sub_self, mul_zero, add_zero]
      · exact (t2 k).le
    have m1 := mul_le_mul_of_nonneg_left t1' f0
    have m2 := mul_le_mul_of_nonneg_left t2' r0
    refine ⟨add_le_add m1 m2, ?_⟩
    rintro (⟨w, k⟩ | ⟨w, k⟩)
    · exact add_lt_add_of_lt_of_le (mul_lt_mul_of_pos_left (t1 k) w) m2
    · exact add_lt_add_of_le_of_lt m1 (mul_lt_mul_of_pos_left (t2 k) w)
  have weak : markLik Q (fun x => G (y x)) ≤ fails Q * log (G u) + runs Q * log (1 - G v) := by
    rw [← sums]; exact List.sum_le_sum fun q hq => (term q hq).1
  obtain ⟨q, hq, r, hr, h1, h2, lt⟩ := c
  by_cases e1 : y q.1 = u
  · by_cases e2 : y r.1 = v
    · exact weak.trans_lt (last.2 (by rw [← e1, ← e2]; exact up q hq r hr lt))
    · refine lt_of_lt_of_le ?_ last.1
      rw [← sums]; exact List.sum_lt_sum _ _ (fun q hq => (term q hq).1) ⟨r, hr, (term r hr).2 (Or.inr ⟨h2, e2⟩)⟩
  · refine lt_of_lt_of_le ?_ last.1
    rw [← sums]; exact List.sum_lt_sum _ _ (fun q hq => (term q hq).1) ⟨q, hq, (term q hq).2 (Or.inl ⟨h1, e1⟩)⟩

end Surpyval.GammaBetaGompertzOneSided

#print axioms Surpyval.GammaBetaGompertzOneSided.one_sided_below
#print axioms Surpyval.GammaBetaGompertzOneSided.spread_below
