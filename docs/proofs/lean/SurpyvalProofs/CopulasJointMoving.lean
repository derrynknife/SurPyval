import SurpyvalProofs.CopulasJointTheorem
import SurpyvalProofs.CopulasFrankTwo

/-!
# The likelihood of a row is continuous in margins and copula together

`docs/proofs/copulas.rst`, Theorem 14: the last step needs a continuous log-likelihood. Here for the copulas
with a generator, where the chances move with the margins and the generator with the copula's number.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasJoint

open FirstPageLaw CopulasRows
open CopulasGauss (Score)
open CopulasAMH (Side)
open CopulasFrankTwo (told)

/-- From places on the scale of the law to chances. -/
noncomputable def toSide (L : Law) : Score → Side
  | .at z => .seen (L.F z)
  | .range a b => .range (L.Fe a) (L.Fe b)

lemma Fe_mem (L : Law) (a : EReal) : 0 ≤ L.Fe a ∧ L.Fe a ≤ 1 := by
  have h0 : L.Fe ⊥ ≤ L.Fe a := L.Fe_mono.monotone bot_le
  have h1 : L.Fe a ≤ L.Fe ⊤ := L.Fe_mono.monotone le_top
  exact ⟨h0, h1⟩

lemma toSide_legal (L : Law) {s : Score} (h : s.Legal) : (toSide L s).Legal := by
  cases s with
  | «at» z => exact ⟨L.F_pos z, L.F_lt_one z⟩
  | range a b => exact ⟨(Fe_mem L a).1, L.Fe_mono h, (Fe_mem L b).2⟩

section Moving

variable {ι : Type*} {l : Filter ι} {G : ι → Gen} {g0 : Gen}

/-- An end of a range that moves: it is 0 throughout, or stays above 0. -/
def Ends (l : Filter ι) (x : ι → ℝ) (w : ℝ) : Prop :=
  (w = 0 ∧ ∀ i, x i = 0) ∨ (w ∈ Ioc (0 : ℝ) 1 ∧ (∀ᶠ i in l, x i ∈ Ioc (0 : ℝ) 1) ∧ Tendsto x l (𝓝 w))

/-- What is said of a series moves. -/
def SideMoves (l : Filter ι) (S : ι → Side) : Side → Prop
  | .seen u => u ∈ Ioo (0 : ℝ) 1 ∧ ∃ x : ι → ℝ, (∀ i, S i = .seen (x i)) ∧ Tendsto x l (𝓝 u)
  | .range a b => 0 < b ∧ ∃ x y : ι → ℝ, (∀ i, S i = .range (x i) (y i)) ∧ Ends l x a ∧ Ends l y b

/-- The inverse of the generator, at a moving chance. -/
lemma tau_move (h : Moves l G g0) {x : ι → ℝ} {w : ℝ} (hw : w ∈ Ioc (0 : ℝ) 1)
    (hx : ∀ᶠ i in l, x i ∈ Ioc (0 : ℝ) 1) (ht : Tendsto x l (𝓝 w)) :
    Tendsto (fun i => (G i).tau (x i)) l (𝓝 (g0.tau w)) := by
  have F := h.good0.falls
  have anti : StrictAntiOn (g0.D 0) (Ici 0) := by
    simpa [rng] using h.good0.rng_anti0 (r := []) (fun _ h => by simp at h)
  have t0 := F.nonneg hw
  refine tendsto_order.mpr ⟨fun a ha => ?_, fun a ha => ?_⟩
  · -- from below
    rcases lt_or_ge a 0 with n | n
    · filter_upwards [h.good, hx] with i g m
      exact n.trans_le (g.falls.nonneg m)
    · have d : w < g0.D 0 a := by
        have := anti (mem_Ici.mpr n) (mem_Ici.mpr t0) ha
        rwa [h.good0.inv w hw] at this
      have d1 : g0.D 0 a ≤ 1 := by
        rw [← h.good0.zero]; exact anti.antitoneOn (mem_Ici.mpr le_rfl) (mem_Ici.mpr n) n
      obtain ⟨c, c1, c2⟩ := exists_between d
      have hc : c ∈ Ioc (0 : ℝ) 1 := ⟨hw.1.trans c1, (c2.trans_le d1).le⟩
      have tc : a < g0.tau c := by
        by_contra k
        push Not at k
        have := anti.antitoneOn (mem_Ici.mpr (F.nonneg hc)) (mem_Ici.mpr n) k
        rw [h.good0.inv c hc] at this; linarith
      filter_upwards [h.good, hx, (h.tau c hc).eventually_const_lt tc, ht.eventually_lt_const c1] with i g m p q
      exact p.trans (g.falls.anti m hc q)
  · -- from above
    have d : g0.D 0 a < w := by
      have := anti (mem_Ici.mpr t0) (mem_Ici.mpr (t0.trans ha.le)) ha
      rwa [h.good0.inv w hw] at this
    have d0 : 0 < g0.D 0 a := h.good0.pos 0 a (t0.trans_lt ha)
    obtain ⟨c, c1, c2⟩ := exists_between d
    have hc : c ∈ Ioc (0 : ℝ) 1 := ⟨d0.trans c1, c2.le.trans hw.2⟩
    have tc : g0.tau c < a := by
      by_contra k
      push Not at k
      have := anti.antitoneOn (mem_Ici.mpr (t0.trans ha.le)) (mem_Ici.mpr (F.nonneg hc)) k
      rw [h.good0.inv c hc] at this; linarith
    filter_upwards [h.good, hx, (h.tau c hc).eventually_lt_const tc, ht.eventually_const_lt c2] with i g m p q
    exact (g.falls.anti hc m q).trans p

/-- Its slope, at a moving chance. -/
lemma g_move (h : Moves l G g0) {x : ι → ℝ} {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (ht : Tendsto x l (𝓝 u)) :
    Tendsto (fun i => (G i).g (x i)) l (𝓝 (g0.g u)) := by
  have hx : ∀ᶠ i in l, x i ∈ Ioo (0 : ℝ) 1 := ht.eventually (isOpen_Ioo.mem_nhds hu)
  have hw : u ∈ Ioc (0 : ℝ) 1 := ⟨hu.1, hu.2.le⟩
  have t := tau_move h hw (hx.mono fun i m => ⟨m.1, m.2.le⟩) ht
  have p := h.good0.falls.pos hu
  have q := h.rng_pos_point 1 [] (fun _ h => by simp at h) _ p _ t
  simp only [rng] at q
  have D0 : g0.D 1 (g0.tau u) ≠ 0 := (h.good0.pos 1 _ p).ne'
  have e : g0.g u = (g0.D 1 (g0.tau u))⁻¹ := eq_inv_of_mul_eq_one_left (CopulasGiven.whole h.good0 hu)
  rw [e]
  refine (q.inv₀ D0).congr' ?_
  filter_upwards [h.good, hx] with i g m
  exact (eq_inv_of_mul_eq_one_left (CopulasGiven.whole g m)).symm

/-- A row's chance or density, its ranges moving too. -/
lemma rng_move (h : Moves l G g0) (k : ℕ) {R : List ((ι → ℝ) × (ι → ℝ))} {r : List (ℝ × ℝ)}
    (hR : List.Forall₂ (fun X p => 0 < p.2 ∧ Ends l X.1 p.1 ∧ Ends l X.2 p.2) R r) :
    ∀ t, 0 < t ∨ k = 0 ∧ 0 ≤ t → ∀ x : ι → ℝ, Tendsto x l (𝓝 t) → (∀ᶠ i in l, 0 ≤ x i) →
      Tendsto (fun i => rng (G i).D (G i).tau k (R.map fun X => (X.1 i, X.2 i)) (x i)) l
        (𝓝 (rng g0.D g0.tau k r t)) := by
  induction hR with
  | nil =>
    intro t ht x hx h0
    have leg : CopulasRows.Legal [] := fun _ h => by simp at h
    rcases ht with ht | ⟨rfl, ht⟩
    · exact h.rng_pos_point k [] leg t ht x hx
    · exact h.rng_zero [] leg t ht x hx h0
  | @cons X p R r hp _ ih =>
    obtain ⟨a, b⟩ := p
    obtain ⟨b0, ha, hb⟩ := hp
    simp only at b0 ha hb
    intro t ht x hx h0
    have step : ∀ (y : ι → ℝ) (w : ℝ), w ∈ Ioc (0 : ℝ) 1 → (∀ᶠ i in l, y i ∈ Ioc (0 : ℝ) 1) →
        Tendsto y l (𝓝 w) → Tendsto (fun i => rng (G i).D (G i).tau k (R.map fun X => (X.1 i, X.2 i))
          (x i + (G i).tau (y i))) l (𝓝 (rng g0.D g0.tau k r (t + g0.tau w))) := by
      intro y w hw hy hyw
      have w0 := h.good0.falls.nonneg hw
      refine ih _ ?_ _ (hx.add (tau_move h hw hy hyw)) ?_
      · rcases ht with ht | ⟨k0, ht⟩
        · exact Or.inl (by linarith)
        · exact Or.inr ⟨k0, by linarith⟩
      · filter_upwards [h.good, h0, hy] with i g m n
        exact add_nonneg m (g.falls.nonneg n)
    rcases hb with ⟨rfl, -⟩ | ⟨hb, hb', hbt⟩
    · exact absurd b0 (lt_irrefl _)
    have tb := step X.2 b hb hb' hbt
    simp only [List.map_cons, rng]
    rcases ha with ⟨rfl, ha⟩ | ⟨ha, ha', hat⟩
    · simpa [ha] using tb
    · have ta := step X.1 a ha ha' hat
      rw [ite_eq_right ha.1.ne']
      refine (tb.sub ta).congr' ?_
      filter_upwards [ha'] with i m
      rw [ite_eq_right m.1.ne']

/-- The likelihood of a row of two series, both moving. -/
theorem told_move (h : Moves l G g0) {S Q : ι → Side} {s q : Side} (hs : SideMoves l S s)
    (hq : SideMoves l Q q) :
    Tendsto (fun i => (G i).like (told (S i) (Q i))) l (𝓝 (g0.like (told s q))) := by
  have tau : ∀ (x : ι → ℝ) (u : ℝ), u ∈ Ioo (0 : ℝ) 1 → Tendsto x l (𝓝 u) →
      Tendsto (fun i => (G i).tau (x i)) l (𝓝 (g0.tau u)) ∧ ∀ᶠ i in l, 0 ≤ (G i).tau (x i) := by
    intro x u hu hx
    have m : ∀ᶠ i in l, x i ∈ Ioc (0 : ℝ) 1 :=
      (hx.eventually (isOpen_Ioo.mem_nhds hu)).mono fun i m => ⟨m.1, m.2.le⟩
    refine ⟨tau_move h ⟨hu.1, hu.2.le⟩ m hx, ?_⟩
    filter_upwards [h.good, m] with i g m
    exact g.falls.nonneg m
  -- one series seen, the other a range
  have mixed : ∀ (x a b : ι → ℝ) (u c d : ℝ), u ∈ Ioo (0 : ℝ) 1 → Tendsto x l (𝓝 u) → 0 < d → Ends l a c →
      Ends l b d → Tendsto (fun i => (G i).like ⟨[x i], [(a i, b i)]⟩) l (𝓝 (g0.like ⟨[u], [(c, d)]⟩)) := by
    intro x a b u c d hu hx d0 ha hb
    obtain ⟨t, t0⟩ := tau x u hu hx
    have := rng_move h 1 (R := [(a, b)]) (r := [(c, d)]) (.cons ⟨d0, ha, hb⟩ .nil) _
      (Or.inl (h.good0.falls.pos hu)) _ t t0
    simpa [Gen.like] using (g_move h hu hx).mul this
  cases s with
  | seen u =>
    obtain ⟨hu, x, ex, hx⟩ := hs
    cases q with
    | seen v =>
      obtain ⟨hv, y, ey, hy⟩ := hq
      obtain ⟨t1, p1⟩ := tau x u hu hx
      obtain ⟨t2, p2⟩ := tau y v hv hy
      have := rng_move h 2 (R := []) (r := []) .nil _
        (Or.inl (add_pos (h.good0.falls.pos hu) (h.good0.falls.pos hv))) _ (t1.add t2)
        (by filter_upwards [p1, p2] with i a b using add_nonneg a b)
      simpa [ex, ey, told, Gen.like] using ((g_move h hu hx).mul (g_move h hv hy)).mul this
    | range c d =>
      obtain ⟨d0, a, b, e, ha, hb⟩ := hq
      simpa only [ex, e, told] using mixed x a b u c d hu hx d0 ha hb
  | range c d =>
    obtain ⟨d0, a, b, e, ha, hb⟩ := hs
    cases q with
    | seen v =>
      obtain ⟨hv, y, ey, hy⟩ := hq
      simpa only [ey, e, told] using mixed y a b v c d hv hy d0 ha hb
    | range c' d' =>
      obtain ⟨d0', a', b', e', ha', hb'⟩ := hq
      have := rng_move h 0 (R := [(a, b), (a', b')]) (r := [(c, d), (c', d')])
        (.cons ⟨d0, ha, hb⟩ (.cons ⟨d0', ha', hb'⟩ .nil)) 0 (Or.inr ⟨rfl, le_rfl⟩) (fun _ => 0)
        tendsto_const_nhds (Eventually.of_forall fun _ => le_rfl)
      simpa [e, e', told, Gen.like] using this

/-- A place moves with location and scale. -/
lemma put_move (L : Law) {m s : ι → ℝ} {m₀ s₀ : ℝ} (hm : Tendsto m l (𝓝 m₀)) (hs : Tendsto s l (𝓝 s₀))
    (s0 : 0 < s₀) {q : Score} (hq : q.Legal) :
    SideMoves l (fun i => toSide L (put (m i) (s i) q)) (toSide L (put m₀ s₀ q)) := by
  have pl : ∀ y : ℝ, Tendsto (fun i => L.F ((y - m i) / s i)) l (𝓝 (L.F ((y - m₀) / s₀))) := fun y =>
    (L.continuous_F.tendsto _).comp ((tendsto_const_nhds.sub hm).div hs s0.ne')
  have ends : ∀ a : EReal, Ends l (fun i => L.Fe (std (m i) (s i) a)) (L.Fe (std m₀ s₀ a)) := by
    intro a
    induction a with
    | bot => exact Or.inl ⟨rfl, fun _ => rfl⟩
    | top => exact Or.inr ⟨⟨zero_lt_one, le_rfl⟩, Eventually.of_forall fun _ => ⟨zero_lt_one, le_rfl⟩,
        tendsto_const_nhds⟩
    | coe y => exact Or.inr ⟨⟨L.F_pos _, (L.F_lt_one _).le⟩,
        Eventually.of_forall fun _ => ⟨L.F_pos _, (L.F_lt_one _).le⟩, pl y⟩
  cases q with
  | «at» y => exact ⟨⟨L.F_pos _, L.F_lt_one _⟩, _, fun _ => rfl, pl y⟩
  | range a b =>
    refine ⟨?_, _, _, fun _ => rfl, ends a, ends b⟩
    have := toSide_legal L (put_legal (m := m₀) s0 hq)
    exact this.1.trans_lt this.2.1

end Moving

end Surpyval.CopulasJoint
