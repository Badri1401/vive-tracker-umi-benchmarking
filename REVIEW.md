# Review of plan and spec

Goal: more than 950 of 1000 from every reviewer before the code is written (what really happened: see under the scores). The reviewers are Claude Opus agents with separate contexts and a fixed marking scheme. **That is not the same as review by real people:** they can share the same blind spots, and a score is an opinion, not a measurement. The proof is the test on the real gripper.

## The group, and why these people

| Role | Why it is needed | How they would start |
|---|---|---|
| Camera calibration and marker expert | A wrong lens model or marker size looks exactly like a tracking error | Real pictures first: what does the camera really deliver, which eye is which? |
| Robot calibration and measurement expert | Two unknown offsets must be found before anything can be compared | Which errors can this method see, and which can it never see? |
| Lighthouse tracking engineer | Vive is the ruler here, and the ruler has its own errors | Prove the stations and the still tracker before using them |
| Timing engineer | Two clocks, no wire. 10 ms wrong is 5 mm at normal hand speed | Find what each time stamp really means, then measure the drift |
| Test and statistics sceptic | Good numbers are easy to get by testing on the data used for fitting | Decide limits and test data before the first recording |

## Marking scheme

| Part | Points |
|---|---|
| Frames and formulas correct, no ambiguity | 200 |
| Marker IDs, prints and prerequisites complete | 150 |
| Clocks and time stamps | 150 |
| Calibration: can the unknowns really be found, are bad data refused | 150 |
| Benchmark is honest: separate test data, no help from the reference, right statistics | 100 |
| Failures are noticed and stop the run | 100 |
| Every fact has a source that says so | 100 |
| Clear enough to build and test | 50 |

## Scores

| Round | Camera and markers | Robot calibration and Vive | Timing and statistics |
|---|---|---|---|
| 1 | 608 | 685 | 734 |
| 2 | 831 | 862 | 860 |
| 3 | 892 | 927 | 941 |
| 4 | 937 | 954 | 947 |
| 5 | 942 | not finished | 958 |

Limit: more than 950 from each. **Round 5 did not reach it everywhere:** camera 942; the calibration reviewer was cut off by the usage limit (954 in round 4). The camera points were corrected afterwards but not marked again. Coding started on the user's word on 30 Dec ("plan is pretty much sorted, write the code"). The full texts are kept with the project, not in this repository. Three agents cover the five roles: robot calibration and Lighthouse are one, timing and statistics are one.

**What the rounds changed most**
1. The factory stereo calibration is off by more than 2 px on 5 of 6 cameras. We make our own.
2. After a gap in a recording the picture times can be wrong by one or two whole pictures. Takes with a gap are refused.
3. A lens turned by 0.1° sideways makes the cube wrong by 3.8 mm. The software now compares the distance from both eyes with the distance from the marker size.
4. Blur and bright paper make the markers look about 3 % too small in real pictures. The software measures and removes this.
5. Several of our own rules would have thrown away good recordings (home, ruler, refit, number of poses).
6. Markers 26 and 30 would never have been corrected, because they have a side without a white cell. The rule and its example code came from a reviewer and were wrong.
7. A lens calibration needs 50 different board places, not 50 pictures.

## Their top do's and don'ts

| Role | Do | Don't |
|---|---|---|
| Camera and markers | Calibrate the very camera that is used, and test on a second recording. Measure every marker with a caliper. Fill all four corners of the picture | Don't trust the factory file: 5 of 6 cameras were off by more than 2 px. Don't use one marker number twice, and never 28 |
| Robot calibration | Turn the gripper about 30° each way. Keep test poses in a separate recording. Push it along a real ruler in two directions | Don't call it "accuracy": constant camera errors disappear into the fitted offset. Don't reuse a calibration after the tracker, camera or a station was touched |
| Lighthouse tracking | Screw the stations to something that cannot move. Prove it with a 10-minute still test. Recognise trackers by serial number | Don't run room set-up again between takes. Don't judge the head test with two stations |
| Timing | Twist at the start, middle and end. Wait 20 s after starting the camera. Start the Vive log first, stop it last | Don't use the time of day or the arrival time. Don't use a take with a gap or with a failed middle twist |
| Tests and statistics | Fix the limits before the first recording. Count a missing cube pose as a miss. Plant faults and see that the software stops | Don't put all pictures into one average. Don't hide the bad poses behind the typical value |

## Devil's advocate

The strongest arguments against this whole benchmark, and what we answer.

| Objection | How serious | Answer |
|---|---|---|
| **Vive is not a true ruler.** Still error with 2 stations is 0.44 mm on each axis, and in motion the study reports 11 mm at 50 mm/s | high | For still poses it is good enough on the stand. In motion we only say how much the two *disagree*. If you need the true error in motion, only an optical motion-capture system or a robot arm can give it |
| **The method hides constant errors.** The fitted offsets swallow a wrong lens centre, a turned cube, a constant Vive bias | high | Caliper, ruler, distance check and a second lens calibration limit them. A cube glued on slightly turned stays hidden and is stated in every report |
| **A constant delay is invisible.** 15 ms passed every test | high for real-time use, low for recorded data | Stated in every report. Not solvable without a hardware signal |
| **We test our reader, not the production one** (`aruco_cap.py`) | medium | True. If the production reader does not correct the edge shift and uses the factory calibration, it will be worse than our numbers |
| **The made-up data shares our ideas.** What we did not think of is not in there | medium | `fake.py` may not use our library, code is broken on purpose, real recordings are used where we have them. The proof is still the first real take |
| **The reviewers are the same kind of AI as the author** | medium | True. Five rounds found many errors, some of them in the reviewers' own advice. It does not replace a person who has calibrated a camera and a tracker before |
| **Too much for the purpose.** A ruler and a turntable would show most cube errors in an afternoon | medium | Fair. If you only need "is the cube good to 5 mm", the takes `ruler_across` and `ruler_away` (guide, step 11) answer it without Vive |
| **The head test may never pass.** Even without a fault: 2.8 mm with 4 stations, 5.8 mm with 2 | medium | So the stand test comes first and gives the answer about the cube. The head test is for the head tracker |

**Verdict:** worth doing, but the stand test is the one that answers "how good is the cube". Do not buy two more stations before it has passed.
