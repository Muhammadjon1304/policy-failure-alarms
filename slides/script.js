// What to say on each slide. Used for the speaker notes and for docs/SLIDE_SCRIPT.md.
module.exports = [
 { title: "Title", time: "0:00–0:30", who: "Muhammadjon", say:
`Good afternoon. Our project is about robots that work from camera images. When something in the scene looks different, the robot sometimes fails and sometimes does fine. We built an alarm that tries to tell these two cases apart. It worked for one of our two robots and did not work for the other. We will show you both.` },
 { title: "Same change, different harm", time: "0:30–1:20", who: "Muhammadjon", say:
`A robot policy is a neural network. Camera images go in, arm movements come out. We trained two of them. They are the same, except that one also has a camera on its wrist.
This chart shows how often each one succeeds. Look at camera: when we move the main camera, the robot with the wrist camera succeeds 54 percent of the time, and the other one only 21 percent. Now look at light: there the order is reversed.
So you cannot look at an image and say "this change is dangerous". It depends on the robot.` },
 { title: "Existing alarms ask the wrong question", time: "1:20–2:05", who: "Shohjahon", say:
`Most failure alarms ask: "Is this image unfamiliar?" If the light changes, the image is unfamiliar, so they fire, even when the robot is doing fine. That is a false alarm.
We ask a different question: "Would the robot act differently without this change?"
Our baseline is DINOv2 k-nearest neighbours. It measures how far an image is from the training images, so it represents the first question. We test whether ours gives fewer false alarms without missing more failures.` },
 { title: "Our alarm removes the change and asks again", time: "2:05–3:20", who: "Shohjahon", say:
`The method has four steps.
First, we find the parts of the image that differ from the demonstrations. They are red here.
Second, we replace those parts with pixels from the most similar demonstration image. The green picture is only a sketch of where that happens.
Third, we run the robot's network twice, on the real image and on the edited one, with the same random noise. We measure how much the action changes. We call this action drift.
Fourth, if the drift is above a threshold, the alarm fires. We set the threshold on clean, successful episodes, aiming for at most five percent false alarms there. The network itself is never retrained.` },
 { title: "A fair test: same episodes, same calibration", time: "3:20–4:00", who: "Mardonali", say:
`We tested in the LIBERO simulator with five types of change. Each robot ran the same 598 episodes.
We label each episode by what really happened: did the robot succeed or fail?
Then we report two numbers. False alarms are alarms on changed episodes that succeeded; lower is better. Detected failures are alarms on changed episodes that failed; higher is better.
Every method uses the same episodes and the same calibration. Tasks zero and one were only for tuning, so they are not in the results.` },
 { title: "It worked with the wrist camera, not without it", time: "4:00–5:10", who: "Mardonali", say:
`This is the main result. On the left are false alarms. With the wrist camera, the baseline raised a false alarm on 83 percent of successful changed episodes. Ours did on 14 percent.
Without the wrist camera, ours did not help: 83 percent, against 71 for the baseline.
On the right are detected failures. With the wrist camera we detected 86 percent and the baseline 99. So there is a cost, although the difference is not statistically significant.
Our hypothesis is supported for one robot and not for the other.` },
 { title: "Where our alarm fails", time: "5:10–5:55", who: "Shohjahon", say:
`Here is one lighting change where our alarm was wrong for both robots. With the wrist camera the robot failed, and our score reached only 0.93 of the threshold, so we missed it. Without the wrist camera the robot succeeded, but our alarm fired.
There is a second weakness. A simpler version that replaces the whole image had fewer false alarms than our method for both robots, although it also detected fewer failures. So we have not shown that finding the exact patches is useful.
We also did not run three stronger published alarms: FIPER, FAIL-Detect and STAC.` },
 { title: "Demo", time: "5:55–7:15", who: "Muhammadjon", say:
`This is a replay of recorded test episodes, not a live run, because the policies need a GPU. Red is our alarm, blue is the baseline, and the dashed line is the threshold.
[Episode 1] The camera has moved. The baseline fires from the first step, but the robot succeeds. Our alarm stays quiet, which is correct.
[Episode 2] The same scene, without the wrist camera. This robot fails, and our alarm fires.
[Episode 3] Now the dark scene. The robot fails and our alarm just misses it.
[Episode 4] The same dark scene with the other robot. It succeeds, but our alarm fires for a moment. That is a false alarm.` },
 { title: "Asking the policy helps, but not always", time: "7:15–8:00", who: "Mardonali", say:
`To conclude: asking the robot's own network cut false alarms from 83 to 14 percent when the robot had a wrist camera. Without it, the alarm did not help.
Our test is small: one set of tasks, one training run, and only simulation.
Next, we would run the missing baselines, train more seeds, and test whole-image replacement as the main method. Thank you. We are happy to answer questions.` },
];
