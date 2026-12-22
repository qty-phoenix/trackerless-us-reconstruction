# Balance with the pairwise concatenation branch removed

![Balance architecture](architecture-balance-en.png)

**Figure caption.** A frozen five-frame backbone encodes local correspondence and post-alignment feature change, producing a hidden vector and an initial relative pose for each adjacent frame pair (A). In parallel, image-based motion estimation provides displacement and compensated change at frame intervals of 1, 3 and 7 (B). A shared temporal convolutional network combines these signals and adds a six-dimensional correction to the initial motion estimate (C). The dashed connection denotes training supervision. Ultrasound frames and feature maps are generated illustrations.

## Generation prompt

Create a publication-quality English-only neural architecture figure for a medical imaging paper on trackerless freehand ultrasound. Landscape 16:10 white canvas, precise flat vector illustration, crisp readable dark navy sans-serif type, fine orthogonal arrows and generous whitespace. No overall title. Use three wide horizontal bands stacked vertically with small filled navy letter squares A, B, C and bold left-aligned headings. A and B are independent parallel feature sources; C summarizes how they combine. No arrows between bands. Short direct labels only. Color code correspondence in teal, change in warm orange, shared temporal features in muted indigo. Delicate pastel panel backgrounds. Make the pictorial tensors, realistic ultrasound speckle, flow fields and heatmaps beautifully clear. No performance numbers, watermark or explanatory paragraphs.

A   Inter-frame feature decomposition
Left to right: fan of five grayscale rectangular forearm B-mode images labeled “5 frames” → “Shared encoder” (two stacked feature tensors for adjacent frames) → “Bidirectional matching” (two small grids with anchors linked by opposing arrows, one 5 × 5 probability heatmap). Fork into exactly two vertically parallel paths, upper teal “Local correspondence” with a displacement distribution, lower orange “Post-alignment change” with an aligned feature difference map. Merge both into one “Fusion” node → “Global–local attention” → “Dual LSTM”. End with a compact two-line output card “Hidden features” and “Initial pose”. No other path or bypass. No specific branch encoder types.

B   Multi-scale motion evidence
Independent image pathway. Show four B-mode frames on a timeline labeled t, t+1, t+3, t+7. Draw three thin arcs from the first frame to the other three. To the right one “Local motion estimation” block splits into two parallel outputs: upper teal “Displacement” illustrated by small quiver fields over speckle, lower orange “Compensated change” illustrated by residual heatmaps. Show a small “320 → 32” projection at the end of each row. These two features come from the images themselves.

C   Temporal pose refinement
At left four compact rows “Pose + averages” (24), “Hidden projection” (48), “Displacement” (32), “Compensated change” (32). Use one bracket to join all four into one “Concat” → “136 → 96” → a single shared “Dilated TCN” illustrated by five connected temporal layers of dots, labeled “1, 2, 4, 8, 1” → “6-DoF correction” → circled plus → “Refined pose” shown as small tilted ultrasound planes along a curved trajectory. Crucial: draw a second input to the circled plus from above labeled “Initial pose”. Beneath refined pose a dashed vertical line leads to a small dashed training-only box “Pose + tilt + temporal losses”. No split pose heads. No separate temporal networks. Do not print any of these instructions.
