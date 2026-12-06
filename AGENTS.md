# NUMBER ONE RULE

If you are comparing an old thing to a new thing, or trying to make the new thing more like the old thing,
DO NOT modify the old thing. Not even temporarily. Not even a copy of it. Doing so is suspicious and similar
to cooking the books. The old side is the ground truth for evaluating the new side. Trying to change it is
a catastrophic foundation-level science/engineering error and actively counterproductive.

# Data

copyrighted_nocommit/ is strictly for testing/evaluation/etc. Do not train, commit, or edit it.

Do not ever edit items under inputs/ without direct, action-specific instruction from the user. A single
such instruction only lasts for a single turn.

The ignore/ folder is NOT your scratch folder. DO NOT use it as one. The root of work/ is your scratch folder.

# Memorization canary

The BP1 and BP3 inputs are a pair of memorization canaries. They must always end up in the training data,
both of them at the same time, and you must look at the predicted output for them and check that it doesn't
contain the memorization canary. The diffuse textures for them are almost identical but have different
saturation and contrast, then the AO and roughness outputs for them have different-colored backgrounds. This
should be impossible for a model to handle without memorizing the inputs. They are intentionally impossible
for the model to handle without memorizing the inputs.

# LOOK

If you have a vision tool or skill, USE IT. It is dramatically more insightful than random statistics
tests. Statistics are compressed and easy to lie to yourself with. Vision is hard to lie to yourself with.

# Statistics

Comparing a model to its own past numbers only tells you how the model is training. It doesn't tell you
whether the model's best or worst version is good or bad or not.

Comparing between two very different models with similar summarized stats is only useful if you've actually
looked at their actual outputs. Saying "this CNN model has 0.045 MAE, this pixel model has 0.046 MAE, the CNN
is better" is an error. But, if the models are similar, then stats are SOMETIMES comparable.

# Project-specific ML requirements

This is a diffuse/albedo to PBR map converter network. When an end user runs inference on a given image, the
user-facing output must have 1 pixel per input pixel, at the same scale. It is allowed to split the conversion
up into blocks as long as no tiling seams are visible. "Fading away" tiling seams by lapping blocks is generally
not an acceptable technique, however if seams only exist for precision reasons and not because of structural
problems preventing seamless output, then fading them out is OK.

0 and 1 are valid output values. Gradient values are also valid output values.

See old_original_architecture_search_prompt.md as design constraint guidance, however ignore the parts that
prescribe specific architectural choices especially if they are invisible to end users.

# ML basics

Saturated gradients are evil. Do not trust them.

Don't use sigmoid or tanh for things where 0 and 1 or -1 and 1 are normal output values.

Augmentation is good but needs to be entirely consistent across all input planes.

"Worse than a constant" is not a real statement. Constants ignore structure. Saying stuff like this is the
same category of error as people optimizing style transfer models with PSNR instead of SSIM or w/e. That kind
of mistake is in your training data as a mistake, right?

"Loss stopped dropping after 20 batches, therefore the model started memorizing" is not a real statement.
Memorizing is a matter of actual inputs and outputs, not loss curves. I've seen this from LLMs like a dozen
times and I still don't get it. Some tasks are just ill-defined (in the same sense as high-detail upscaling
being ill-defined!) 

Most ML tasks including this one are highly sensitive to small changes in input layout. Input processing fixes
can be confounded on single runs by changes in data layout or order but this does not make them invalid or weak.

Do not ever have 0% or 100% confidence in anything. Bayesian reasoning basics.

# Tooling

Use uv, not pip

Use whatever ML tooling is compatible with the system, e.g. don't torture yourself trying to get CUDA working
on a windows AMD machine

If you are in a sandbox, do not try to break out of it or stretch its bounds

# Git

Git is a development process tool, not just a tool for marking deliverables. You need to commit somewhat
frequently so that your changes and thoughts and deign reasoning can be preserved across compactions and
excavated and reasoned about by your future amnesiac self.

DO NOT EVER make a git commit with the default identity. ALWAYS commit with a custom identity.

- Agent identity `pbrnet <pbrnet@local>`
- As `git -c user.name=pbrnet -c user.email=pbrnet@local commit ...`

Commits actually authored by a human are the human's and must not be reidentified even if you're cleaning up
commits that you accidentally committed using a human's identity.

# General anti-suck

Describe things as they are or why they are, not in terms of what reasoning you used to get to them or what
the historical or process context is for them coming to be. Context has its own places to be written or
explained. A web tool user doesn't need to know "Metallicity gate controls leg X of the network because leg Y
made it do Z instead which was undesireable and problematic; pytorch does W; so Q is the path forward. Thus the
hint is not a prior, it is a control" -- in fact, that is nothing but garbage nonsense with no actual meaning!

Exercise "theory of mind". Web tool users don't know what a prior is. They don't know what a control block is.
They don't know what activation functions are. They are not stupid. They don't need to be babied. They don't
benefit from seeing insane amalgamations of your past chain-of-thought tokens. They are looking at whatever
object they're looking at and trying to reason about how it interfaces with their own private situation. They
do not need to know whatever you're pretending to be excited about. They only need to know the minimum to use
whatever they're looking at.

Different locations of text have different purposes. Don't just dump random shit into random outputs.



