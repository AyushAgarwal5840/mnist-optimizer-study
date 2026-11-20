# Group viva guide

## Opening

“We taught a model to read pictures of handwritten digits. First we compared a basic network and a CNN using Adam. Then we trained the same CNN four times, each time with a different optimizer, to see how quickly and accurately it learned.”

## Suggested 15-minute speaking order

| Time | Speaker | What to explain |
|---|---|---|
| 0–5 min | Speaker 1 | The question, what a digit image looks like, how we split the data, and the basic network. |
| 5–10 min | Speaker 2 | How the CNN uses nearby pixels, what an optimizer does, and what stayed the same in the four runs. |
| 10–15 min | Speaker 3 | The learning curve, the test results, a few wrong answers, and what the experiment can tell us. |

Use this as a speaking plan. Agree on your actual project contributions as a group.

## Questions the professor may ask

**Are the four CNNs different models?** They have the same design and start with the same weights. Their weights become different because each optimizer updates them differently.

**What is a gradient?** It tells us how changing a weight would change the error. The optimizer uses that information to move the weight.

**What does momentum do?** It keeps part of the previous direction, so it can keep moving when several updates agree.

**Why use a CNN?** A small filter looks at nearby pixels together, so the network can learn short lines, curves, and other parts of a digit.

**Why do you have a basic network as well?** It gives us a starting score. Both models use Adam for the model comparison. The four CNN runs answer the separate optimizer question.

**What is an epoch?** One pass through the training images. A batch is a small group of images used for one weight update.

**Did you use the test set to choose the best run?** We pick the CNN for the error examples using final validation accuracy. We report the test scores separately.

**Are the learning rates the same?** Plain SGD and momentum SGD use the same starting step size. Adam and RMSprop use a smaller chosen rate. Our results compare these exact settings and this five-epoch budget.

**Does a faster start always mean a better final score?** The validation graph answers the first question. The test table answers the second. One run can lead early while another catches up.

**What did you find?** The CNN with Adam scored 97.98% on the test set. The basic network with Adam scored 96.31%. Among the four CNN runs, SGD with momentum led on final validation accuracy at 97.93%. RMSprop led on the test set at 98.28%, just five images ahead of momentum.

**What would you do next?** Repeat the runs with more seeds and try a few learning rates using the validation set.
