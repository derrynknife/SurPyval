import SurpyvalProofs.GammaBetaGompertzSharper
import SurpyvalProofs.GammaBetaGompertzGamma

/-!
# When one age explains every row: any family

Theorem 1 of `docs/proofs/gamma_beta_gompertz.rst`, of any family of laws on the ages `s` that has, about each age, a sharper member to each, and members with any chance to outlive any one age. The Beta, the Gompertz and the InverseGaussian use it.

* `none_explained`: if `t` explains every row, and some row is not one-sided at `t`, every member has a better one.
* `one_kind`: rows that are all one-sided at `t`, and of one kind: every member has a better one.
* `both_kinds`: rows of both kinds: the best members are those by which the share found failed fails by `t`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzOneAge

open GammaDirectLaw GammaBetaGompertzSharper

/-- A row of units whose ages are in `s`: nothing truncated, and what is known to have been reached is inside. -/
def InAges (s : Set ℝ) (row : Row) : Prop := row.Plain ∧ match row.seen with
  | .failedAt x => x ∈ s
  | .running x => x ∈ s
  | .failedBy _ => True
  | .failedBetween a _ => a = 0 ∨ a ∈ s

/-- What is used of a family with the densities `d i` and the chances `S i` to live longer. -/
structure Family {ι : Type*} (s : Set ℝ) (d S : ι → ℝ → ℝ) : Prop where
  ages : ∀ x ∈ s, 0 < x
  start : ∀ i, S i 0 = 1
  fall : ∀ i x y, (x = 0 ∨ x ∈ s) → x < y → S i y < S i x
  live : ∀ i, ∀ x ∈ s, 0 < S i x
  gone : ∀ i, ∀ x ∉ s, 0 < x → S i x = 0
  dens : ∀ i, ∀ x ∈ s, 0 < d i x
  sharp : ∀ i, ∀ t ∈ s, ∃ j, Sharper s t (d i) (S i) (d j) (S j)
  every : ∀ t ∈ s, ∀ p, 0 < p → p < 1 → ∃ j, S j t = p

open Classical in
/-- The weight of a unit that is known to have failed by an age of `s`. -/
noncomputable def failWeight (s : Set ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedBy x => if x ∈ s then row.n else 0
  | .failedBetween _ b => if b ∈ s then row.n else 0
  | _ => 0

open Classical in
/-- The weight of a unit that is known to have outlived an age of `s`. -/
noncomputable def runWeight (s : Set ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .running x => if x ∈ s then row.n else 0
  | .failedBetween a _ => if a ∈ s then row.n else 0
  | _ => 0

variable {ι : Type*} {s : Set ℝ} {d S : ι → ℝ → ℝ} {rows : List Row}

lemma inAges_pos (F : Family s d S) (i : ι) {row : Row} (h : InAges s row) : 0 < lawSeen (d i) (S i) row := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, -⟩, hs⟩ := h
  cases seen with
  | failedAt x => exact F.dens i x hs
  | running x => exact F.live i x hs
  | failedBy x => exact sub_pos.2 (F.fall i 0 x (Or.inl rfl) hl.1)
  | failedBetween a b => exact sub_pos.2 (F.fall i a b hs hl.2.1)

/-- With every age above 0 inside, any row without truncation is one of `s`. -/
lemma inAges_all (h : ∀ row ∈ rows, row.Plain) : ∀ row ∈ rows, InAges (Ioi 0) row := fun row hr => by
  have p := h row hr
  refine ⟨p, ?_⟩
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := p
  cases seen with
  | failedAt x => exact hl.1
  | running x => exact hs x rfl
  | failedBy x => trivial
  | failedBetween a b => exact (eq_or_lt_of_le hl.1).imp Eq.symm id

/-- If `t` explains every row, and some row is not one-sided at `t`, every member of the family has a better one. -/
theorem none_explained (F : Family s d S) (h : ∀ row ∈ rows, InAges s row) {t : ℝ} (ht : t ∈ s) (he : ∀ row ∈ rows, row.ExplainedBy t) (hn : ∃ row ∈ rows, ¬row.OneSidedAt s t) (i : ι) :
    ∃ j, lawLogLik (d i) (S i) rows < lawLogLik (d j) (S j) rows := by
  obtain ⟨j, sh⟩ := F.sharp i t ht
  exact ⟨j, sharper_lik (F.ages t ht) sh (F.start i) (F.start j) (fun row hr => (h row hr).1) he (fun row hr => inAges_pos F i (h row hr)) hn⟩

/-- Rows that are all one-sided at `t` hang on the chance to outlive `t` alone. -/
lemma oneSided_lik (F : Family s d S) (h : ∀ row ∈ rows, InAges s row) {t : ℝ} (ho : ∀ row ∈ rows, row.OneSidedAt s t) (i : ι) :
    lawLogLik (d i) (S i) rows = (rows.map (failWeight s)).sum * log (1 - S i t) + (rows.map (runWeight s)).sum * log (S i t) := by
  rw [lawLogLik_whole (fun row hr => (h row hr).1) (F.start i)]
  induction rows with
  | nil => simp
  | cons row rest ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih (fun q hq => h q (by simp [hq])) fun q hq => ho q (by simp [hq])]
    have hp := h row (by simp)
    have o := ho row (by simp)
    obtain ⟨seen, l, r', n⟩ := row
    obtain ⟨⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, -⟩, hs⟩ := hp
    have s0 := F.start i
    cases seen with
    | failedAt x => exact absurd o id
    | running x =>
      have e : x = t := o hs
      subst e
      have : lawSeen (d i) (S i) ⟨.running x, 0, ⊤, n⟩ = S i x := rfl
      have hs : x ∈ s := hs
      rw [this]; simp only [failWeight, runWeight, ite_eq_left hs]; ring
    | failedBy x =>
      have e0 : lawSeen (d i) (S i) ⟨.failedBy x, 0, ⊤, n⟩ = 1 - S i x := by rw [← s0]; rfl
      rw [e0]
      by_cases hx : x ∈ s
      · have e : x = t := o hx
        subst e
        simp only [failWeight, runWeight, ite_eq_left hx]; ring
      · rw [F.gone i x hx hl.1, sub_zero, log_one]
        simp only [failWeight, runWeight, ite_eq_right hx]; ring
    | failedBetween a b =>
      obtain ⟨h1, h2, -⟩ := hl
      have h1 : 0 ≤ a := h1
      have e0 : lawSeen (d i) (S i) ⟨.failedBetween a b, 0, ⊤, n⟩ = S i a - S i b := rfl
      rw [e0]
      by_cases ha : a ∈ s <;> by_cases hb : b ∈ s
      · exact absurd ((o.1 ha).trans (o.2 hb).symm) h2.ne
      · have e : a = t := o.1 ha
        subst e
        rw [F.gone i b hb (h1.trans_lt h2), sub_zero]
        simp only [failWeight, runWeight, ite_eq_left ha, ite_eq_right hb]; ring
      · have e : b = t := o.2 hb
        subst e
        rw [show a = 0 from hs.resolve_right ha, s0]
        rw [show a = 0 from hs.resolve_right ha] at ha
        simp only [failWeight, runWeight, ite_eq_right ha, ite_eq_left hb]; ring
      · rw [show a = 0 from hs.resolve_right ha, s0, F.gone i b hb (h1.trans_lt h2), sub_zero, log_one]
        rw [show a = 0 from hs.resolve_right ha] at ha
        simp only [failWeight, runWeight, ite_eq_right ha, ite_eq_right hb]; ring

lemma below_one (F : Family s d S) (i : ι) {t : ℝ} (ht : t ∈ s) : S i t < 1 := F.start i ▸ F.fall i 0 t (Or.inl rfl) (F.ages t ht)

/-- Rows that are all one-sided at the same age, and of one kind: every member of the family has a better one. -/
theorem one_kind (F : Family s d S) (h : ∀ row ∈ rows, InAges s row) {t : ℝ} (ht : t ∈ s) (ho : ∀ row ∈ rows, row.OneSidedAt s t)
    (one : ((rows.map (failWeight s)).sum = 0 ∧ 0 < (rows.map (runWeight s)).sum) ∨ (0 < (rows.map (failWeight s)).sum ∧ (rows.map (runWeight s)).sum = 0)) (i : ι) :
    ∃ j, lawLogLik (d i) (S i) rows < lawLogLik (d j) (S j) rows := by
  have a := F.live i t ht
  have b := below_one F i ht
  rcases one with ⟨e, w⟩ | ⟨w, e⟩
  · obtain ⟨j, hj⟩ := F.every t ht ((1 + S i t) / 2) (by linarith) (by linarith)
    refine ⟨j, ?_⟩
    rw [oneSided_lik F h ho i, oneSided_lik F h ho j, e, hj]
    have := mul_lt_mul_of_pos_left (log_lt_log a (by linarith : S i t < (1 + S i t) / 2)) w
    linarith
  · obtain ⟨j, hj⟩ := F.every t ht (S i t / 2) (by linarith) (by linarith)
    refine ⟨j, ?_⟩
    rw [oneSided_lik F h ho i, oneSided_lik F h ho j, e, hj]
    have := mul_lt_mul_of_pos_left (log_lt_log (by linarith) (by linarith : 1 - S i t < 1 - S i t / 2)) w
    linarith

/-- Rows that are all one-sided at the same age `t`, some of each kind: the best members of the family are those by which the share found failed fails by `t`. -/
theorem both_kinds (F : Family s d S) (h : ∀ row ∈ rows, InAges s row) {t : ℝ} (ht : t ∈ s) (ho : ∀ row ∈ rows, row.OneSidedAt s t)
    (hF : 0 < (rows.map (failWeight s)).sum) (hR : 0 < (rows.map (runWeight s)).sum) (i : ι) :
    (∀ j, lawLogLik (d j) (S j) rows ≤ lawLogLik (d i) (S i) rows) ↔ S i t = (rows.map (runWeight s)).sum / ((rows.map (failWeight s)).sum + (rows.map (runWeight s)).sum) := by
  set W := (rows.map (failWeight s)).sum with hW
  set R := (rows.map (runWeight s)).sum with hRd
  have p1 : R / (W + R) < 1 := by rw [div_lt_one (by linarith)]; linarith
  refine ⟨fun best => ?_, fun e j => ?_⟩
  · by_contra hne
    obtain ⟨j, e⟩ := F.every t ht (R / (W + R)) (by positivity) p1
    have b := best j
    rw [oneSided_lik F h ho i, oneSided_lik F h ho j, e] at b
    exact absurd b (not_le.2 (GammaBetaGompertzGamma.two_kinds hF hR (F.live i t ht) (below_one F i ht) hne))
  · rw [oneSided_lik F h ho i, oneSided_lik F h ho j, e]
    by_cases q : S j t = R / (W + R)
    · rw [q]
    · exact (GammaBetaGompertzGamma.two_kinds hF hR (F.live j t ht) (below_one F j ht) q).le

/-- If the ratio of a second density to a first rises with the age, the second law fails later: its chance to outlive any age inside is higher. -/
lemma later {f g F G ρ : ℝ → ℝ} (ho : IsOpen s) {t : ℝ} (ht : t ∈ s) (h0 : 0 ≤ t) (h : IsLaw s f F) (h₁ : IsLaw s g G) (pos : ∀ x ∈ s, 0 < f x) (e : ∀ x ∈ s, g x = ρ x * f x) (up : StrictMonoOn ρ s) : F t < G t := by
  obtain ⟨i, tot, hS⟩ := h
  obtain ⟨i₁, tot₁, hS₁⟩ := h₁
  have hm := ho.measurableSet
  have split : ∀ (f : ℝ → ℝ), IntegrableOn f s → (∫ y in s ∩ Iic t, f y) + ∫ y in s ∩ Ioi t, f y = ∫ y in s, f y := fun f hf => by
    have disj : Disjoint (s ∩ Iic t) (s ∩ Ioi t) := disjoint_left.2 fun y h1 h2 => absurd (mem_Ioi.1 h2.2) (not_lt.2 h1.2)
    rw [← setIntegral_union disj (hm.inter measurableSet_Ioi) (hf.mono_set inter_subset_left) (hf.mono_set inter_subset_left),
      ← inter_union_distrib_left, Iic_union_Ioi, inter_univ]
  obtain ⟨ε, hε, near⟩ := Metric.isOpen_iff.1 ho t ht
  have inn : ∀ x, t - ε < x → x < t + ε → x ∈ s := fun x h1 h2 => near (by rw [Metric.mem_ball, Real.dist_eq, abs_lt]; constructor <;> linarith)
  rw [hS t h0, hS₁ t h0]
  by_cases q : 1 ≤ ρ t
  · have a := piece_pos (h := fun x => g x - f x) (hm.inter measurableSet_Ioi) ((i₁.mono_set inter_subset_left).sub (i.mono_set inter_subset_left)) (by linarith : t < t + ε)
      (fun x hx => ⟨inn x (by linarith [hx.1]) hx.2, hx.1⟩) fun x hx => by
        have := up ht hx.1 hx.2
        have := pos x hx.1
        rw [e x hx.1]; nlinarith
    rw [integral_sub (i₁.mono_set inter_subset_left) (i.mono_set inter_subset_left)] at a
    linarith
  · have a := piece_pos (h := fun x => f x - g x) (hm.inter measurableSet_Iic) ((i.mono_set inter_subset_left).sub (i₁.mono_set inter_subset_left)) (by linarith : t - ε < t)
      (fun x hx => ⟨inn x hx.1 (by linarith [hx.2]), hx.2.le⟩) fun x hx => by
        have := up.monotoneOn hx.1 ht hx.2
        have := pos x hx.1
        rw [e x hx.1]; nlinarith [not_le.1 q]
    rw [integral_sub (i.mono_set inter_subset_left) (i₁.mono_set inter_subset_left)] at a
    have := split f i; have := split g i₁
    linarith

/-- If `c f ≤ k g` on a piece of `s`, and the total of `g ≥ 0` over `s` is 1, `c` times the integral of `f` over the piece is at most `k`. -/
lemma piece_le {s A : Set ℝ} {f g : ℝ → ℝ} {c k : ℝ} (hs : MeasurableSet s) (hA : MeasurableSet A) (sub : A ⊆ s) (hf : IntegrableOn f s) (hg : IntegrableOn g s) (tot : ∫ x in s, g x = 1) (nn : ∀ x ∈ s, 0 ≤ g x) (hk : 0 ≤ k) (h : ∀ x ∈ A, c * f x ≤ k * g x) :
    c * ∫ x in A, f x ≤ k := by
  have h1 : ∫ x in A, g x ≤ 1 := by rw [← tot]; exact setIntegral_mono_set hg (ae_restrict_of_forall_mem hs nn) (Eventually.of_forall sub)
  have h2 : c * ∫ x in A, f x ≤ k * ∫ x in A, g x := by
    rw [← integral_const_mul, ← integral_const_mul]
    exact setIntegral_mono_on ((hf.mono_set sub).const_mul c) ((hg.mono_set sub).const_mul k) hA h
  exact h2.trans ((mul_le_mul_of_nonneg_left h1 hk).trans_eq (mul_one k))

/-- If a function without jumps is below any number outside some closed and bounded set, it has a highest value. -/
lemma top_of_ways {α : Type*} [TopologicalSpace α] {f : α → ℝ} {U : Set α} (c : ContinuousOn f U) {z : α} (hz : z ∈ U) (ways : ∀ c : ℝ, ∃ K ⊆ U, IsCompact K ∧ ∀ v ∈ U, v ∉ K → f v < c) : ∃ v ∈ U, ∀ w ∈ U, f w ≤ f v := by
  obtain ⟨K, hK, cK, low⟩ := ways (f z)
  have m : z ∈ K := by by_contra hn; exact absurd (low z hz hn) (lt_irrefl _)
  obtain ⟨v, hv, top⟩ := cK.exists_isMaxOn ⟨z, m⟩ (c.mono hK)
  refine ⟨v, hK hv, fun w hw => ?_⟩
  by_cases hm : w ∈ K
  · exact top hm
  · exact (low w hw hm).le.trans (top m)

end Surpyval.GammaBetaGompertzOneAge

#print axioms Surpyval.GammaBetaGompertzOneAge.none_explained
#print axioms Surpyval.GammaBetaGompertzOneAge.one_kind
#print axioms Surpyval.GammaBetaGompertzOneAge.both_kinds
