# Paper edit plan pending the n=20 verdict (drafted 2026-08-30 while sweep drains)

The single branching fact: **reacher beta=-50 at n=20** (was +5.67, CI [+0.14,+11.20] at n=8).

Everything below cites only already-verified numbers; the XX placeholders are filled from
VERDICT_n20.md when the sweep drains. 严禁编造: no placeholder may be filled from memory.

## Edits common to BOTH outcomes

### E1. Abstract collapse ratio (line ~27)
Current: `down to a ${\sim}9\times$ collapse`
Replace: `down to a ${\sim}13\times$ collapse` — clean same-renderer pooled 12.83x.
  (Pending: confirm 12.8x survives at n=20; use the n=20 pooled value XX.)

### E2. F1 contribution bullet (line ~48)
Current: `down to a $9.3{\pm}1.4\times$ collapse on PushT`
Replace with n=20 pooled ratio + CI: `down to a $XX\times$ collapse on PushT (20 seeds)`

### E3. sec:beta dose-response sentence (line ~135)
Replace the 4-5-seed parenthetical with the n=20 numbers; drop "strictly monotone in three"
in favour of the resolvability language:
`success falls $XX\times$ on TwoRoom and $XX\times$ on PushT over the dose range; every
environment collapses at the largest weight (paired deficits $-33$ to $-79$ points, all
CIs excluding zero at $n{=}20$), while at intermediate weights the degradation on Cube
stays within the ${\sim}4$-point replicate noise floor.`

### E4. fig:beta caption (line ~131): swap figure for the new n=20 dose_response figure;
caption must state n=20/cell, osmesa, 50 episodes, noise floor band.

### E5. sec:reversed — REMOVE the rejected Reacher claim (line ~140)
Delete: "the gain is large and unusually stable: 12.5% relative with ~6x smaller seed
dispersion and non-overlapping per-seed ranges, the entire negative-beta range outperforming"
This is rejected at n=12: +1.44 [CI -1.66,+4.54]; dispersion ratio 1.82x; ranges overlap.

### E6. NEW claim to add (both outcomes): large negative beta HARMS on expert data
tworoom -50: -11.84 [CI -17.42,-6.26]; pusht -50: -5.00 [CI -9.46,-0.54].
(Pending: n=20 values XX.)

## Branch A — reacher beta=-50 collapses to null at n=20
sec:reversed becomes a clean two-sided-harm story:
`Reversing the sign does not rescue the epistemic term: at moderate weight the penalty is
null in all four environments (the largest paired effect at $\beta{=}{-}10$ is
$+XX$ points, CI includes zero everywhere), and at large weight it *harms* on TwoRoom and
PushT. The previously reported Reacher gain does not survive replication (n=20 paired:
$+XX$, CI $[XX,XX]$); we retract the coverage-gating interpretation and report the
epistemic term as harmful-or-null in both directions at deployment.`
F2 bullet retitled: "the epistemic signal is not a robustness prior either" — its content
becomes the blind-spot + drift diagnostic material, which is unaffected.
fig:roles caption must drop "avoiding it is robust planning and pays where...".

## Branch B — reacher beta=-50 holds at n=20 (CI excludes 0)
sec:reversed keeps a *narrowed* claim:
`At moderate weight the penalty is null everywhere ($\beta{=}{-}10$: all four CIs include
zero at $n{\ge}12$). A gain appears only on Reacher and only at the largest penalty
($\beta{=}{-}50$: $+XX$, CI $[XX,XX]$, $n{=}20$) — the one model trained on random-policy
data — while the same weight *harms* TwoRoom and PushT ($-11.8$ and $-5.0$). Coverage
gating survives, but as a large-dose effect an order of magnitude weaker than previously
reported, and sign-reversed on well-covered environments.`

## Also affected (both branches)
- fig:roles caption (line ~124): "avoiding it is robust planning and pays where the model's
  training data has gaps" — Branch A deletes; Branch B rewrites to "at large weight on
  random-policy data".
- sec:ladder intro sentence references sec:reversed's gain; reword to reference the
  (retracted|narrowed) claim.
- epistemic-aware stopping rule sentence (~5% on Reacher, tab:stopping): unaffected by
  the beta contrast, keep, but drop "consistently" since the premise changed.
- App scale seed-supplement paragraphs: replace both with one paragraph reporting the
  final n=20 grid and pointing at the new figure.
