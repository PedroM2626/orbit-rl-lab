# A student that sees only the picture of the game

**State, 28 December 2026: first live Dolphin completions from pixels alone.** After 13 live DAgger rounds
(`0..12`, `312` runs, `133,139` real Dolphin frames; held-out validation `buttons = 82.7% → 90.7%`,
`heading = 72.0% → 80.9%`, `loss = 1.928 → 1.471`), `student_10.pt` finished Sweet Sweet Galaxy from spawn
in live `Dolphin.exe` using **only four stacked `84×84` grayscale pictures** (zero RAM reads, zero simulator):
**`2/6`** on practice delays and **`1/32`** on the strictly held-out 32-delay test (`delay = 80`, `1,414`
controls, `3/3` health, zero errors; [measurements](../benchmarks/visual_student_sweet_live_20261228.json)).
Raising the held-out completion rate beyond `1/32` remains open.

The policies that finish retail courses read numbers: positions, speeds, the camera and clocks, from the memory of the
game. [`tools/visual_student.py`](../tools/visual_student.py) teaches a second network that gets the last four small grey pictures
(84×84) and nothing else.

## Method

1. **Teacher.** A network trained only in the simulator, unchanged. For Sweet Sweet it is `sw-23`, which finished 32 of 32 fresh starts
   in Dolphin ([evidence](EMULATOR_COMPLETIONS.md)).
2. **Round 0.** The teacher plays. Each decision stores the picture and the chances that the teacher gives to its actions.
3. **Later rounds.** The student plays, from the start in a quarter of the runs and from a random moment in the others. The teacher does not play
   any more, but says what it would press in the places where the student gets. The student learns from every round so far (DAgger).
4. **Test.** The student alone. The memory of the game only tells whether it finished. The 32 start delays of the final test are never used in a lesson.

The teacher chooses headings of the world, which a picture does not show, so the answers are stored as headings on the screen: 24
directions, where a heading in between is a share of two neighbours, and the buttons of both controls of the decision.

## What this is and is not

- It is imitation of our own policy. No person plays, and no reward is learned in the game.
- The student learns from pictures of the real game, so it is not a transfer of vision from the simulator. A student that
  only saw our pictures would need the camera and the look of the game, which the simulator does not have.
- The teacher reads the memory during the lessons. The student never does, neither then nor in the test.
- One course. Nothing suggests that it would play another one.

## Checks on the processor

- On three recorded winning runs in Dolphin the teacher gives the buttons of the recording in every control. The
  stored answers give back all of its jumps, crouches and spins. The eight stick directions differ in 11 to 17% of the controls, because
  two neighbours alternate at other moments; the sum of a second of stick differs by about 2%.
- In the simulator, with a camera that does not turn, a student that gave exactly the stored answers finished 10 of 12 starts and the
  teacher 11 of 12. The answers are enough to finish the course.
  With the camera of the simulator, which turns with the character at once, they finished 5 of 8 and 7 of 8: a heading on the screen loses
  precision when the view turns inside a decision. The camera of the game turns more slowly, but this was not measured there.
- Three rounds of 24 lessons with the pictures of the simulator and short trainings on the processor: the student finished **0 of 12** starts after
  each round. Its median run grew from 110 to 283 and 539 controls; the course takes about 1,400. The cycle works and more lessons
  help, but nobody has shown yet that a student finishes the course
  ([measurements](../benchmarks/visual_student_rehearsal_20261226.json)).

## Running it

It draws the game with Dolphin and trains on the graphics card. The recordings show a commercial game: they stay in `runs/`.

```powershell
smg-rl/.venv/Scripts/python.exe tools/visual_student.py collect OUT --teacher NET --round 0 --forbid DELAYS_OF_THE_TEST
python tools/visual_student.py train OUT --round 0
smg-rl/.venv/Scripts/python.exe tools/visual_student.py evaluate OUT --teacher NET --student OUT/student_0.pt --name practice_0 --delays 17 53 101
```
