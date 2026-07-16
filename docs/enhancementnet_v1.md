# EnhancementNet_v1 As DrishtiEnhance -  A Smart Glass for YOLO


> Hypothesis: A lightweight residual enhancement network trained with detection-aware supervision and image preservation constraints will improve object detection under foggy conditions while avoiding the artifacts introduced by traditional dehazing methods.

## Philosophy

> DrishtiEnhance is a task-oriented feature enhancement network designed to maximize object detection performance under foggy conditions rather than visual image quality.

## Step 1: Define the Input

**Input tensor:**

- RGB Image
- Shape: (3, H, W)

- No resizing inside the model.
- YOLO's preprocessing handles image resizing.

## Step 2: Define the Output

**Output tensor:**

- RGB Image
- Shape: (3, H, W)

The network should not change:

- Image size
- Aspect ratio
- Color channels

## Step 3: Build the Pipeline

Here is EnhancementNet V1.

```text
Input (B, 3, H, W)
   │
   ▼
Conv 3×3 (3 → 32)
   │
ReLU
   │
Conv 3×3 (32 → 32)
   │
ReLU
   │
Conv 3×3 (32 → 32)
   │
ReLU
   │
Conv 3×3 (32 → 32)
   │
ReLU
   │
Conv 3×3 (32 → 3)
   │
Residual Addition
(Output = Input + Learned Residual)
   │
Clamp (0, 1)
   │
   ▼
Output (B, 3, H, W)
```

That's it.

- No attention.
- No transformers.
- No UNet.
- No encoder-decoder.

### Training Pipeline

```text
Dataset (FoggyDriving)
   │
   ├──▶ Input: Foggy Image (Degraded)
   │       │
   │       ▼
   │   [DrishtiEnhance V1] ──▶ Prediction (Enhanced Image)
   │                               │
   └──▶ Target: DehazeFormer ──────┤
        (Pseudo Ground Truth)      │
                                   ▼
                            Loss Calculation
                        ┌─────────────────────┐
                        │ 0.8 × L1 Loss       │
                        │ 0.2 × Edge Loss     │
                        └──────────┬──────────┘
                                   │
                                   ▼
                           Backpropagation
                           (Adam Optimizer)
                                   │
                                   ▼
                            Gradient Clipping
                             (Max Norm 1.0)
                                   │
                                   ▼
                             Weights Update
```


### Why this architecture?

Every layer must have a justification.

#### Layer 1

Purpose:

- Extract

- edges
- gradients
- basic textures

#### Layer 2

Purpose:

- Combine local information.

#### Layer 3

Purpose:

- Refine features.

#### Final Layer

Purpose:

- Predict only the adjustment, not a new image.

#### Residual Connection

Most important part.

Instead of

```text
Output = CNN(Input)
```

we use

```text
Output = Input + CNN(Input)
```

Why?

Because your previous project proved:

- Foggy images already contain valuable detection information.

- We don't want to replace it.

- We only want to improve it.

## Step 4: Should We Use Batch Normalization?

My answer:

No for V1.

Reason:

- small network
- simpler optimization
- easier debugging

If training becomes unstable later,

then we'll test BN.

## Step 5: Activation Function

Use

ReLU

- Not GELU.
- Not Swish.
- Not Mish.

Keep it simple.

## Step 6: Loss Function

This is the biggest decision.

Your teammates may think:

Use MSE.

Wrong.

We don't care about image similarity.

We care about detection.

So Version 1 should use:

Detection loss coming from YOLO.

The enhancement network learns indirectly.

YOLO says:

"These features help me."

That signal trains EnhancementNet.

## Step 7: Training Strategy

### Phase 1

- EnhancementNet → Train
- YOLO → Frozen

Once stable,

### Phase 2

- EnhancementNet → Train
- YOLO → Fine-tune (optional)

## Step 8: Parameters

Our goal:

Less than

100,000 parameters

Ideally

40k–80k.

Reason:

- fast
- lightweight
- publishable as "efficient"

## Step 9: Evaluation Plan

Exactly the same framework from Semester 7.

We compare:

- Foggy
- ↓
- FFA
- ↓
- DehazeFormer
- ↓
- EnhancementNet

Metrics:

- Precision
- Recall
- mAP50
- mAP50-95

No new metrics.

This keeps the comparison fair.

## Important Discussion: Why Image-Level Enhancement

This is the key design question in the project.

Right now, EnhancementNet enhances an **RGB image** before YOLO sees it. The alternative would be to enhance internal YOLO feature maps instead.

### Version A: Current Plan

```text
Image
↓

EnhancementNet

↓

Image

↓

YOLO
```

#### Advantages

- Easy to visualize
- Easy to compare
- Simple integration
- Great for an undergraduate project

### Version B: Feature-Level Enhancement

```text
Image

↓

YOLO Backbone

↓

Feature Maps

↓

Enhancement Block

↓

YOLO Head
```

#### Advantages

- More research-oriented
- More elegant
- Stronger technically

#### Disadvantages

- Much harder
- Requires modifying YOLO internals
- Harder to debug
- Higher risk

### Recommendation

We stay with **Version A**.

### Why

- It is realistic for a semester project.
- It builds directly on your previous work.
- It is easier to explain and demonstrate.
- If it succeeds, you still have a meaningful contribution.
- If it does not improve enough, you can analyze why and propose Version B as future work.

That is exactly how good engineering projects evolve.