# Lab 10 — Learning to See in the Dark (MATLAB)

This experiment demonstrates how to use a pretrained low-light enhancement network
("Learning to See in the Dark") in MATLAB. The goal is to load a custom RGB image,
simulate a dark and noisy low-light version of it, process it with the pretrained
SID model, and compare the results visually.

## Objective
- Load the pretrained SID network.
- Use a custom image as input.
- Simulate a dark + noisy low-light image.
- Enhance it using the pretrained model.
- Make one small improvement to the pipeline.
- Display original, dark, and enhanced images side by side.

## Input Image
I used a PNG file (`Example_03.png`) as the input image.
It was resized to 512×512 and converted to `single` format before processing.

## Improvements Made
### 1. Adjusted darkFactor
`darkFactor = 0.2;`

### 2. Reduced noise level
`I_dark_noisy = imnoise(I_dark, "gaussian", 0, 0.0005);`

### 3. Added post-processing
```
out = imgaussfilt(out, 0.5);
out = imsharpen(out, 'Radius', 1.2, 'Amount', 1.2);
out = localcontrast(out, 0.4, 0.4);
```

## Repository Contents
- `lab10.m`
- `Example_03.png`
- `enhanced_output.png`
- `README.md`

## Conclusion
The pretrained SID model enhances extremely dark images, and with additional
post-processing the visual quality improves further.
