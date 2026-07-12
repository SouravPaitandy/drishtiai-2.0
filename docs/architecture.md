## EnhancementNet AS DrishtiEnhance is a task-oriented feature enhancement network designed to maximize object detection performance under foggy conditions rather than visual image quality.


## Question 1

What is the input?

Answer:

Foggy RGB image.

---

## Question 2

Output?

Detection boxes.

---

## Question 3

What is EnhancementNet trying to optimize?

NOT image beauty.

Detection performance. (Our Main Moto)

---

## Question 4

Loss?

Initially

```
Detection Loss only
```

No PSNR.

No SSIM.

No perceptual loss.

Nothing.

---

## Question 5

Where does the gradient come from?

YOLO.

This is the entire idea of the project.

---
