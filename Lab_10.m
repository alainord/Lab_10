clear; clc; close all;

%% 1) Download pretrained network (only once)
dataDir = fullfile(tempdir, "Sony2025");  % FIXED
if ~exist(dataDir, "dir")
    mkdir(dataDir);
end

modelFile = fullfile(dataDir, "trainedLowLightCameraPipelineNet.mat");
if ~isfile(modelFile)
    fprintf("Downloading pretrained low-light model...\n");
    modelURL = "https://ssd.mathworks.com/supportfiles/" + ...
        "vision/data/trainedLowLightCameraPipelineDlnetwork.zip";
    zipFile = fullfile(dataDir, "trainedLowLightCameraPipelineDlnetwork.zip");
    websave(zipFile, modelURL);
    unzip(zipFile, dataDir);
    fprintf("Download complete. Model saved in:\n%s\n", dataDir);
end

%% 2) Load pretrained network
load(modelFile, "netTrained");

%% 3) Load custom image (ensure RGB)
I = imread("Example_03.png");  % o "my.jpg"

if size(I,3) == 1
    I = repmat(I, 1,1,3);
end

I = im2single(imresize(I, [512 512]));
%% 4) Simulate a very dark, noisy low-light image
darkFactor = 0.2;   % en vez de 0.03
I_dark = I * darkFactor; % Reduce brightness
I_dark_noisy = imnoise(I_dark, "gaussian", 0, 0.0005);

%% 5) Build a simple 4-channel "fake RAW" input
I_gray = rgb2gray(I_dark_noisy); % H x W
rawFake = repmat(I_gray, 1, 1, 4); % H x W x 4

%% 6) Wrap into dlarray with format "SSCB"
input = dlarray(rawFake, "SSCB");

if canUseGPU
    input = gpuArray(input);
end

%% 7) Run the pretrained network
out = predict(netTrained, input); % Output: H x W x 3 x 1 (RGB)

%% 8) Convert back to normal MATLAB image
out = gather(extractdata(out));
out = squeeze(out);
out = im2uint8(out);

%% 8.2) Add some postprocessing to the output of the AI 
out = imgaussfilt(out, 0.5);
out = imsharpen(out, 'Radius', 1.2, 'Amount', 1.2);
out = localcontrast(out, 0.4, 0.4);

%% 9) Show original, low-light, and enhanced images side by side
figure;
subplot(1,3,1);
imshow(I);
title("Original RGB");

subplot(1,3,2);
imshow(I_dark_noisy);
title("Simulated low light + noise");

subplot(1,3,3);
imshow(out);
title("Network output (enhanced)");