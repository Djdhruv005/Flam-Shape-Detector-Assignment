# Shape Detection Challenge

## Overview

This challenge tests your ability to implement shape detection algorithms that can identify and classify the  geometric shapes in images:

## Setup Instructions

### Prerequisites

- Node.js (version 16 or higher)
- npm or yarn package manager

### Installation

```bash
# Install dependencies
npm install

# Start development server
npm run dev
```

### Project Structure

```
shape-detector/
├── src/
│   ├── main.ts          # Main application code (implement here)
│   └── style.css        # Basic styling
├── test-images/         # Test images directory
├── expected_results.json # Expected detection results
├── index.html          # Application UI
└── README.md           # This file
```

# Geometric Shape Detection

A web-based application and algorithm built from scratch in TypeScript to detect and classify geometric shapes in images. This project implements computer vision techniques completely dependency-free (without relying on heavy libraries like OpenCV).

## 🎯 Overview

This assignment focuses on building a robust shape detection pipeline that can identify basic geometric shapes (Circles, Rectangles, Triangles, Pentagons, and Stars) from uploaded images or a provided test suite. It includes a built-in evaluation framework to measure the algorithm's accuracy against ground-truth data.

## 🧠 How the Algorithm Works

The detection pipeline is broken down into 5 core steps:

1. **Image Binarization:** Converts the input image into a binary format (0 for background, 1 for shapes) using luminance thresholding.
2. **Blob Detection (Connected Components):** Uses Breadth-First Search (BFS) to find contiguous regions of pixels, calculating the bounding box, area, and extracting the boundary pixels for each shape.
3. **Radial Distance Profiling:** Calculates the center of mass for each blob and measures the distance from the center to the boundary at all 360 degrees. The profile is then smoothed using a moving average to reduce pixelation noise.
4. **Peak Detection:** Analyzes the radial profile to count the number of prominent local maxima (which correspond to the corners/vertices of the shape).
5. **Classification:** 
   - **3 Peaks:** Triangle
   - **4 Peaks:** Rectangle
   - **5 Peaks:** Pentagon or Star (differentiated by the ratio of minimum to maximum radius; stars have deeper valleys).
   - **0 Peaks (or very low variance):** Circle
   - *Fallback:* Gracefully handles images with no valid geometric shapes (e.g., straight lines).

## ✨ Features

- **Custom Algorithm:** Built entirely from scratch using raw pixel data manipulation via HTML5 Canvas.
- **Interactive UI:** Click on test images to instantly run the detection algorithm and view results (processing time, confidence score, center coordinates, and area).
- **Batch Evaluation:** Select multiple test images and run them against the ground-truth dataset to calculate the algorithm's overall accuracy.
- **Custom Uploads:** Upload your own images to test the algorithm's robustness.

## 🛠️ Tech Stack

- **Language:** TypeScript / JavaScript
- **Rendering:** HTML5 Canvas API
- **Build Tool:** Vite
- **Styling:** CSS3

## 🚀 Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/your-repo-name.git


