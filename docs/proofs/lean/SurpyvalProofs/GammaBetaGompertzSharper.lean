import SurpyvalProofs.GammaDirectLaw

/-!
# A sharper law, and rows that one age explains

For Lemma 2 and Theorem 1 of `docs/proofs/gamma_beta_gompertz.rst`, of any law.

* `crossing`: two densities on the ages `s` with the same chance before and after `t`. If wherever the second is as high as the first at two ages it is higher between them, it is higher at `t`, its distribution function is lower before `t`
  and higher after it.
* `Sharper`: that relation. `sharper_seen`: a sharper law makes no row less likely that `t` explains, and every row more likely that is not one-sided at `t` itself.
* `sharper_lik`: so the log-likelihood is higher.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

/-- The row says only on which side of the age `t` its unit failed: it is not an exact failure, and `t` is the one end that it has among the ages `s`. -/
def Row.OneSidedAt (s : Set ℝ) (t : ℝ) (row : Row) : Prop :=
  match row.seen with
  | .failedAt _ => False
  | .running x => x ∈ s → x = t
  | .failedBy x => x ∈ s → x = t
  | .failedBetween a b => (a ∈ s → a = t) ∧ (b ∈ s → b = t)

end Surpyval

namespace Surpyval.GammaBetaGompertzSharper

open GammaDirectLaw

section Crossing

variable {s : Set ℝ} {f g : ℝ → ℝ} {t : ℝ}

/-- An integral of a function above 0 over a piece that holds a stretch is above 0. -/
lemma piece_pos {u : Set ℝ} {h : ℝ → ℝ} (hu : MeasurableSet u) (hi : IntegrableOn h u) {a b : ℝ} (hab : a < b) (sub : Ioo a b ⊆ u) (hp : ∀ x ∈ u, 0 < h x) :
    0 < ∫ x in u, h x := by
  rw [setIntegral_pos_iff_support_of_nonneg_ae ((ae_restrict_iff' hu).2 (Eventually.of_forall fun x hx => (hp x hx).le)) hi]
  have : Function.support h ∩ u = u := inter_eq_right.2 fun x hx => (hp x hx).ne'
  rw [this]
  refine lt_of_lt_of_le ?_ (measure_mono sub)
  simpa using hab

/-- **The crossing.** `s` is an open interval of ages. -/
lemma crossing (ho : IsOpen s) (hc : s.OrdConnected) (hf : IntegrableOn f s) (hg : IntegrableOn g s) (ht : t ∈ s)
    (q : ∀ a ∈ s, ∀ b ∈ s, ∀ c ∈ s, a < b → b < c → f a ≤ g a → f c ≤ g c → f b < g b)
    (before : ∫ x in s ∩ Iic t, f x = ∫ x in s ∩ Iic t, g x) (after : ∫ x in s ∩ Ioi t, f x = ∫ x in s ∩ Ioi t, g x) :
    f t < g t ∧ (∀ x ∈ s, x < t → ∫ y in s ∩ Iic x, g y < ∫ y in s ∩ Iic x, f y) ∧ (∀ x ∈ s, t < x → ∫ y in s ∩ Ioi x, g y < ∫ y in s ∩ Ioi x, f y) := by
  have hm := ho.measurableSet
  -- a stretch on either side of any age of `s`
  have room : ∀ x ∈ s, ∃ e > 0, Ioo (x - e) x ⊆ s ∧ Ioo x (x + e) ⊆ s := fun x hx => by
    obtain ⟨e, he, hb⟩ := Metric.isOpen_iff.1 ho x hx
    refine ⟨e, he, fun y hy => hb ?_, fun y hy => hb ?_⟩ <;> rw [Metric.mem_ball, dist_eq, abs_lt] <;> constructor <;> linarith [hy.1, hy.2]
  have int : ∀ u ⊆ s, IntegrableOn (fun x => f x - g x) u ∧ IntegrableOn (fun x => g x - f x) u := fun u hu =>
    ⟨(hf.mono_set hu).sub (hg.mono_set hu), (hg.mono_set hu).sub (hf.mono_set hu)⟩
  have dif : ∀ u ⊆ s, ∫ x in u, (f x - g x) = (∫ x in u, f x) - ∫ x in u, g x := fun u hu => integral_sub (hf.mono_set hu) (hg.mono_set hu)
  have dif' : ∀ u ⊆ s, ∫ x in u, (g x - f x) = (∫ x in u, g x) - ∫ x in u, f x := fun u hu => integral_sub (hg.mono_set hu) (hf.mono_set hu)
  -- it is higher at `t`
  have mid : f t < g t := by
    by_contra hn
    push Not at hn
    -- then on one side it is lower throughout
    by_cases hl : ∃ a ∈ s, a < t ∧ f a ≤ g a
    · obtain ⟨a, ha, hat, hfa⟩ := hl
      have low : ∀ x ∈ s ∩ Ioi t, 0 < f x - g x := fun x hx => by
        by_contra hh
        exact absurd (q a ha t ht x hx.1 hat hx.2 hfa (by linarith)) (not_lt.2 hn)
      obtain ⟨e, he, -, h2⟩ := room t ht
      have := piece_pos (hm.inter measurableSet_Ioi) (int _ inter_subset_left).1 (by linarith : t < t + e) (fun y hy => ⟨h2 hy, hy.1⟩) low
      rw [dif _ inter_subset_left, after] at this; linarith
    · push Not at hl
      have low : ∀ x ∈ s ∩ Iio t, 0 < f x - g x := fun x hx => by linarith [hl x hx.1 hx.2]
      obtain ⟨e, he, h1, -⟩ := room t ht
      have p := piece_pos (hm.inter measurableSet_Iio) (int _ inter_subset_left).1 (by linarith : t - e < t) (fun y hy => ⟨h1 hy, hy.2⟩) low
      have ae : (s ∩ Iio t : Set ℝ) =ᵐ[volume] (s ∩ Iic t : Set ℝ) := EventuallyEqSet.inter EventuallyEqSet.rfl Iio_ae_eq_Iic
      rw [setIntegral_congr_set ae, dif _ inter_subset_left, before] at p; linarith
  refine ⟨mid, fun x hx hxt => ?_, fun x hx hxt => ?_⟩
  · by_cases h : f x ≤ g x
    · -- higher from `x` to `t`
      have hi : ∀ y ∈ Ioc x t, 0 < g y - f y := fun y hy => by
        rcases eq_or_lt_of_le hy.2 with e | l
        · rw [e]; linarith
        · linarith [q x hx y (hc.out hx ht ⟨hy.1.le, hy.2⟩) t ht hy.1 l h mid.le]
      have sub : Ioc x t ⊆ s := fun y hy => hc.out hx ht ⟨hy.1.le, hy.2⟩
      have p := piece_pos measurableSet_Ioc (int _ sub).2 hxt Ioo_subset_Ioc_self hi
      have split : s ∩ Iic t = (s ∩ Iic x) ∪ Ioc x t := by
        ext y; constructor
        · rintro ⟨h1, h2⟩
          rcases le_or_gt y x with h | h
          · exact Or.inl ⟨h1, h⟩
          · exact Or.inr ⟨h, h2⟩
        · rintro (⟨h1, h2⟩ | h)
          · exact ⟨h1, (mem_Iic.1 h2).trans hxt.le⟩
          · exact ⟨sub h, h.2⟩
      have disj : Disjoint (s ∩ Iic x) (Ioc x t) := disjoint_left.2 fun y h1 h2 => absurd h2.1 (not_lt.2 h1.2)
      rw [split, setIntegral_union disj measurableSet_Ioc (hf.mono_set inter_subset_left) (hf.mono_set sub),
        setIntegral_union disj measurableSet_Ioc (hg.mono_set inter_subset_left) (hg.mono_set sub)] at before
      rw [dif' _ sub] at p; linarith
    · push Not at h
      have low : ∀ y ∈ s ∩ Iic x, 0 < f y - g y := fun y hy => by
        rcases eq_or_lt_of_le (mem_Iic.1 hy.2) with e | l
        · rw [e]; linarith
        · by_contra hh
          exact absurd (q y hy.1 x hx t ht l hxt (by linarith) mid.le) (not_lt.2 h.le)
      obtain ⟨e, he, h1, -⟩ := room x hx
      have p := piece_pos (hm.inter measurableSet_Iic) (int _ inter_subset_left).1 (by linarith : x - e < x) (fun y hy => ⟨h1 hy, hy.2.le⟩) low
      rw [dif _ inter_subset_left] at p; linarith
  · by_cases h : f x ≤ g x
    · -- higher from `t` to `x`
      have hi : ∀ y ∈ Ioo t x, 0 < g y - f y := fun y hy => by linarith [q t ht y (hc.out ht hx ⟨hy.1.le, hy.2.le⟩) x hx hy.1 hy.2 mid.le h]
      have sub : Ioo t x ⊆ s := fun y hy => hc.out ht hx ⟨hy.1.le, hy.2.le⟩
      have p := piece_pos measurableSet_Ioo (int _ sub).2 hxt Subset.rfl hi
      have split : s ∩ Ioi t = Ioo t x ∪ (s ∩ Ici x) := by
        ext y; constructor
        · rintro ⟨h1, h2⟩
          rcases lt_or_ge y x with h | h
          · exact Or.inl ⟨h2, h⟩
          · exact Or.inr ⟨h1, h⟩
        · rintro (h | ⟨h1, h2⟩)
          · exact ⟨sub h, h.1⟩
          · exact ⟨h1, hxt.trans_le (mem_Ici.1 h2)⟩
      have disj : Disjoint (Ioo t x) (s ∩ Ici x) := disjoint_left.2 fun y h1 h2 => absurd h1.2 (not_lt.2 h2.2)
      have ae : (s ∩ Ioi x : Set ℝ) =ᵐ[volume] (s ∩ Ici x : Set ℝ) := EventuallyEqSet.inter EventuallyEqSet.rfl Ioi_ae_eq_Ici
      rw [split, setIntegral_union disj (hm.inter measurableSet_Ici) (hf.mono_set sub) (hf.mono_set inter_subset_left),
        setIntegral_union disj (hm.inter measurableSet_Ici) (hg.mono_set sub) (hg.mono_set inter_subset_left)] at after
      rw [dif' _ sub] at p
      rw [setIntegral_congr_set ae, setIntegral_congr_set ae]; linarith
    · push Not at h
      have low : ∀ y ∈ s ∩ Ioi x, 0 < f y - g y := fun y hy => by
        by_contra hh
        exact absurd (q t ht x hx y hy.1 hxt hy.2 mid.le (by linarith)) (not_lt.2 h.le)
      obtain ⟨e, he, -, h2⟩ := room x hx
      have p := piece_pos (hm.inter measurableSet_Ioi) (int _ inter_subset_left).1 (by linarith : x < x + e) (fun y hy => ⟨h2 hy, hy.1⟩) low
      rw [dif _ inter_subset_left] at p; linarith

end Crossing

/-- Two ages at which one density is as high as the other have between them only ages at which it is higher, if the log of the ratio is strictly concave. -/
lemma between_of_concave {s : Set ℝ} {f g : ℝ → ℝ} (hf : ∀ x ∈ s, 0 < f x) (hg : ∀ x ∈ s, 0 < g x) (h : StrictConcaveOn ℝ s fun x => log (g x) - log (f x)) :
    ∀ a ∈ s, ∀ b ∈ s, ∀ c ∈ s, a < b → b < c → f a ≤ g a → f c ≤ g c → f b < g b := by
  intro a ha b hb c hc hab hbc h1 h2
  have q := h.lt_on_openSegment ha hc (hab.trans hbc).ne (Ioo_subset_openSegment ⟨hab, hbc⟩)
  have g1 := sub_nonneg.2 (log_le_log (hf a ha) h1)
  have g2 := sub_nonneg.2 (log_le_log (hf c hc) h2)
  have : 0 < log (g b) - log (f b) := (le_min g1 g2).trans_lt q
  exact (log_lt_log_iff (hf b hb) (hg b hb)).1 (sub_pos.1 this)

/-! ## Rows that one age explains -/

/-- `(d₁, S₁)` is sharper about `t` than `(d, S)`, on the ages `s`: the same chance to outlive `t`, more to outlive any earlier age, less to outlive any later one, and a higher density at `t`. -/
structure Sharper (s : Set ℝ) (t : ℝ) (d S d₁ S₁ : ℝ → ℝ) : Prop where
  same : S₁ t = S t
  before : ∀ x ∈ s, x < t → S x < S₁ x
  after : ∀ x ∈ s, t < x → S₁ x < S x
  outside : ∀ x ∉ s, 0 ≤ x → S₁ x = S x
  dens : d t < d₁ t

/-- `S(x)` as an integral of the density over the ages after `x`. -/
def IsLaw (s : Set ℝ) (d S : ℝ → ℝ) : Prop := IntegrableOn d s ∧ (∫ x in s, d x = 1) ∧ ∀ x, 0 ≤ x → S x = ∫ y in s ∩ Ioi x, d y

/-- **Two laws with the same chance to outlive `t`**: the one whose log density is the other's and a strictly concave function is the sharper one. -/
lemma sharper_of_concave {s : Set ℝ} (ho : IsOpen s) (hc : s.OrdConnected) {t : ℝ} (ht : t ∈ s) {d S d₁ S₁ : ℝ → ℝ} (h : IsLaw s d S) (h₁ : IsLaw s d₁ S₁)
    (hd : ∀ x ∈ s, 0 < d x) (hd₁ : ∀ x ∈ s, 0 < d₁ x) (conc : StrictConcaveOn ℝ s fun x => log (d₁ x) - log (d x)) (same : S₁ t = S t)
    (inside : ∀ x ∈ s, 0 ≤ x) (outside : ∀ x ∉ s, 0 ≤ x → s ∩ Ioi x = s ∨ s ∩ Ioi x = ∅) : Sharper s t d S d₁ S₁ := by
  obtain ⟨i, tot, hS⟩ := h
  obtain ⟨i₁, tot₁, hS₁⟩ := h₁
  have hm := ho.measurableSet
  have split : ∀ (f : ℝ → ℝ), IntegrableOn f s → ∀ x, (∫ y in s ∩ Iic x, f y) + ∫ y in s ∩ Ioi x, f y = ∫ y in s, f y := fun f hf x => by
    have disj : Disjoint (s ∩ Iic x) (s ∩ Ioi x) := disjoint_left.2 fun y h1 h2 => absurd (mem_Ioi.1 h2.2) (not_lt.2 h1.2)
    rw [← setIntegral_union disj (hm.inter measurableSet_Ioi) (hf.mono_set inter_subset_left) (hf.mono_set inter_subset_left),
      ← inter_union_distrib_left, Iic_union_Ioi, inter_univ]
  have after : ∫ x in s ∩ Ioi t, d x = ∫ x in s ∩ Ioi t, d₁ x := by rw [← hS t (inside t ht), ← hS₁ t (inside t ht), same]
  have before : ∫ x in s ∩ Iic t, d x = ∫ x in s ∩ Iic t, d₁ x := by have := split d i t; have := split d₁ i₁ t; linarith
  obtain ⟨c1, c2, c3⟩ := crossing ho hc i i₁ ht (between_of_concave hd hd₁ conc) before after
  refine ⟨same, fun x hx hxt => ?_, fun x hx hxt => ?_, fun x hx h0 => ?_, c1⟩
  · rw [hS x (inside x hx), hS₁ x (inside x hx)]; have := split d i x; have := split d₁ i₁ x; linarith [c2 x hx hxt]
  · rw [hS x (inside x hx), hS₁ x (inside x hx)]; exact c3 x hx hxt
  · rw [hS x h0, hS₁ x h0]
    rcases outside x hx h0 with e | e
    · rw [e, tot, tot₁]
    · rw [e]; simp

/-- A sharper law makes no row less likely that `t` explains, and every row more likely that is not one-sided at `t`. -/
lemma sharper_seen {s : Set ℝ} {t : ℝ} (ht : 0 < t) {d S d₁ S₁ : ℝ → ℝ} (h : Sharper s t d S d₁ S₁) {row : Row} (hp : row.Plain) (he : row.ExplainedBy t) :
    lawSeen d S row ≤ lawSeen d₁ S₁ row ∧ (¬row.OneSidedAt s t → lawSeen d S row < lawSeen d₁ S₁ row) := by
  have lo : ∀ x, 0 ≤ x → x ≤ t → S x ≤ S₁ x ∧ (¬(x ∈ s → x = t) → S x < S₁ x) := fun x h0 hx => by
    by_cases hs : x ∈ s
    · rcases eq_or_lt_of_le hx with e | e
      · exact ⟨by rw [e, h.same], fun hn => absurd (fun _ => e) hn⟩
      · exact ⟨(h.before x hs e).le, fun _ => h.before x hs e⟩
    · exact ⟨(h.outside x hs h0).ge, fun hn => absurd (fun q => absurd q hs) hn⟩
  have hi : ∀ x, t ≤ x → S₁ x ≤ S x ∧ (¬(x ∈ s → x = t) → S₁ x < S x) := fun x hx => by
    by_cases hs : x ∈ s
    · rcases eq_or_lt_of_le hx with e | e
      · exact ⟨by rw [← e, h.same], fun hn => absurd (fun _ => e.symm) hn⟩
      · exact ⟨(h.after x hs e).le, fun _ => h.after x hs e⟩
    · exact ⟨(h.outside x hs (ht.le.trans hx)).le, fun hn => absurd (fun q => absurd q hs) hn⟩
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := hp
  cases seen with
  | failedAt x =>
    have e : x = t := le_antisymm he.1 (he.2 (WithTop.coe_lt_top x))
    subst e
    exact ⟨h.dens.le, fun _ => h.dens⟩
  | running x => exact lo x (hs x rfl).le (he (hs x rfl))
  | failedBy x =>
    obtain ⟨a1, a2⟩ := hi x (he (WithTop.coe_lt_top x))
    obtain ⟨b1, -⟩ := lo 0 le_rfl ht.le
    show S 0 - S x ≤ S₁ 0 - S₁ x ∧ (_ → S 0 - S x < S₁ 0 - S₁ x)
    exact ⟨by linarith, fun hn => by linarith [a2 hn]⟩
  | failedBetween a b =>
    obtain ⟨h1, h2, -⟩ := hl
    have h1 : 0 ≤ a := h1
    have ea : a ≤ t := by
      rcases eq_or_lt_of_le h1 with e | e
      · rw [← e]; exact ht.le
      · exact he.1 e
    obtain ⟨a1, a2⟩ := hi b (he.2 (WithTop.coe_lt_top b))
    obtain ⟨b1, b2⟩ := lo a h1 ea
    show S a - S b ≤ S₁ a - S₁ b ∧ (_ → S a - S b < S₁ a - S₁ b)
    refine ⟨by linarith, fun hn => ?_⟩
    by_cases ha : a ∈ s → a = t
    · by_cases hb : b ∈ s → b = t
      · exact absurd ⟨ha, hb⟩ hn
      · linarith [a2 hb]
    · linarith [b2 ha]

/-- The log-likelihood of rows without truncation, for a law that is 1 at 0. -/
lemma lawLogLik_whole {rows : List Row} (h : ∀ row ∈ rows, row.Plain) {d S : ℝ → ℝ} (h0 : S 0 = 1) : lawLogLik d S rows = (rows.map fun row => row.n * log (lawSeen d S row)).sum := by
  unfold lawLogLik
  refine congrArg List.sum (List.map_congr_left fun row hr => ?_)
  obtain ⟨-, ⟨h1, h2⟩, -⟩ := h row hr
  have e : lawBetween S 0 ⊤ = S 0 := rfl
  rw [h1, h2, e, h0, log_one, sub_zero]

/-- If each row is no less likely by the second law, and one is more likely, the log-likelihood is higher. -/
lemma lik_lt {rows : List Row} (hp : ∀ row ∈ rows, row.Plain) {d S d₁ S₁ : ℝ → ℝ} (h0 : S 0 = 1) (h1 : S₁ 0 = 1) (pos : ∀ row ∈ rows, 0 < lawSeen d S row)
    (le : ∀ row ∈ rows, lawSeen d S row ≤ lawSeen d₁ S₁ row) (lt : ∃ row ∈ rows, lawSeen d S row < lawSeen d₁ S₁ row) : lawLogLik d S rows < lawLogLik d₁ S₁ rows := by
  rw [lawLogLik_whole hp h0, lawLogLik_whole hp h1]
  obtain ⟨row, hr, hn⟩ := lt
  exact List.sum_lt_sum _ _ (fun row hr => mul_le_mul_of_nonneg_left (log_le_log (pos row hr) (le row hr)) (hp row hr).1.1.le)
    ⟨row, hr, mul_lt_mul_of_pos_left (log_lt_log (pos row hr) hn) (hp row hr).1.1⟩

/-- If `t` explains every row, a sharper law is more likely unless every row is one-sided at `t`. -/
lemma sharper_lik {s : Set ℝ} {t : ℝ} (ht : 0 < t) {d S d₁ S₁ : ℝ → ℝ} (h : Sharper s t d S d₁ S₁) (h0 : S 0 = 1) (h1 : S₁ 0 = 1) {rows : List Row} (hp : ∀ row ∈ rows, row.Plain)
    (he : ∀ row ∈ rows, row.ExplainedBy t) (pos : ∀ row ∈ rows, 0 < lawSeen d S row) (hn : ∃ row ∈ rows, ¬row.OneSidedAt s t) : lawLogLik d S rows < lawLogLik d₁ S₁ rows := by
  obtain ⟨row, hr, hn⟩ := hn
  exact lik_lt hp h0 h1 pos (fun row hr => (sharper_seen ht h (hp row hr) (he row hr)).1) ⟨row, hr, (sharper_seen ht h (hp row hr) (he row hr)).2 hn⟩

end Surpyval.GammaBetaGompertzSharper
