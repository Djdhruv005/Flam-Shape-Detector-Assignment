import "./style.css";
import { SelectionManager } from "./ui-utils.js";
import { EvaluationManager } from "./evaluation-manager.js";

export interface Point {
  x: number;
  y: number;
}

export interface DetectedShape {
  type: "circle" | "triangle" | "rectangle" | "pentagon" | "star";
  confidence: number;
  boundingBox: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  center: Point;
  area: number;
}

export interface DetectionResult {
  shapes: DetectedShape[];
  processingTime: number;
  imageWidth: number;
  imageHeight: number;
}

export class ShapeDetector {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d")!;
  }

  /**
   * MAIN ALGORITHM TO IMPLEMENT
   * Method for detecting shapes in an image
   * @param imageData - ImageData from canvas
   * @returns Promise<DetectionResult> - Detection results
   *
   * TODO: Implement shape detection algorithm here
   */
  async detectShapes(imageData: ImageData): Promise<DetectionResult> {
    const startTime = performance.now();
    const shapes: DetectedShape[] = [];
    const { width, height, data } = imageData;

    
    // STEP 1: Image Binarization
    // Convert the image to a binary format (0 for background, 1 for shapes)
    // using luminance thresholding.
    
    const binary = new Uint8Array(width * height);
    for (let i = 0; i < data.length; i += 4) {
      const alpha = data[i + 3];
      if (alpha < 128) {
        binary[i / 4] = 0; // Transparent pixels are treated as background
      } else {
        // Calculate relative luminance
        const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
        // Threshold at 150: dark shapes on light background become 1
        binary[i / 4] = lum < 150 ? 1 : 0;
      }
    }

    
    // STEP 2: Blob Detection (Connected Components Analysis)
    // Find contiguous regions of pixels (blobs) using Breadth-First Search (BFS).
    
    const visited = new Uint8Array(width * height);
    const blobs = [];

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        
        // If we find an unvisited shape pixel, start a new blob
        if (binary[idx] === 1 && visited[idx] === 0) {
          const queue = [idx];
          visited[idx] = 1;

          // Track bounding box and center of mass variables
          let minX = x, maxX = x, minY = y, maxY = y;
          let sumX = 0, sumY = 0;
          let area = 0;
          const boundaryPixels: Point[] = [];

          let qIdx = 0;
          while (qIdx < queue.length) {
            const curr = queue[qIdx++];
            const cx = curr % width;
            const cy = Math.floor(curr / width);

            sumX += cx;
            sumY += cy;
            area++;

            // Update bounding box
            if (cx < minX) minX = cx;
            if (cx > maxX) maxX = cx;
            if (cy < minY) minY = cy;
            if (cy > maxY) maxY = cy;

            let isBoundary = false;

            // Check 4-way neighbors
            const neighbors = [
              { nx: cx + 1, ny: cy },
              { nx: cx - 1, ny: cy },
              { nx: cx, ny: cy + 1 },
              { nx: cx, ny: cy - 1 }
            ];

            for (const { nx, ny } of neighbors) {
              if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                const nIdx = ny * width + nx;
                if (binary[nIdx] === 0) {
                  isBoundary = true; // Touches background
                } else if (visited[nIdx] === 0) {
                  visited[nIdx] = 1;
                  queue.push(nIdx);
                }
              } else {
                isBoundary = true; // Touches image edge
              }
            }

            if (isBoundary) {
              boundaryPixels.push({ x: cx, y: cy });
            }
          }

          const bw = maxX - minX + 1;
          const bh = maxY - minY + 1;
          const extent = area / (bw * bh);

          // Filter out small noise and thin lines
          if (area > 80 && extent > 0.1 && boundaryPixels.length > 10) {
            blobs.push({
              minX, maxX, minY, maxY,
              sumX, sumY, area,
              boundaryPixels
            });
          }
        }
      }
    }


    // STEP 3: Shape Classification via Radial Distance Profiling
    // Analyze the distance from the center of mass to the boundary at every angle.
    
    for (const blob of blobs) {
      const cx = blob.sumX / blob.area;
      const cy = blob.sumY / blob.area;

      const profile = new Float32Array(360);
      const counts = new Int32Array(360);

      // Map boundary pixels to 360 degrees
      for (const p of blob.boundaryPixels) {
        const dx = p.x - cx;
        const dy = p.y - cy;
        const dist = Math.sqrt(dx * dx + dy * dy);
        const angle = Math.atan2(dy, dx) * 180 / Math.PI;
        const deg = Math.round(angle + 360) % 360;
        
        // Keep the maximum distance for each degree
        if (dist > profile[deg]) {
          profile[deg] = dist;
        }
        counts[deg]++;
      }

      // Fill in any missing angles (gaps in the boundary) via linear interpolation
      for (let i = 0; i < 360; i++) {
        if (profile[i] === 0) {
          let left = i, right = i;
          let leftDist = 0, rightDist = 0;
          while (profile[left] === 0 && leftDist < 180) {
            left = (left - 1 + 360) % 360;
            leftDist++;
          }
          while (profile[right] === 0 && rightDist < 180) {
            right = (right + 1) % 360;
            rightDist++;
          }
          if (leftDist < 180 && rightDist < 180) {
            const w1 = rightDist / (leftDist + rightDist);
            const w2 = leftDist / (leftDist + rightDist);
            profile[i] = profile[left] * w1 + profile[right] * w2;
          } else {
            profile[i] = 1; // Fallback
          }
        }
      }

      // Smooth the profile to reduce pixelation noise using a moving average
      const smoothed = new Float32Array(360);
      const window = 7;
      for (let i = 0; i < 360; i++) {
        let sum = 0;
        for (let j = -window; j <= window; j++) {
          sum += profile[(i + j + 360) % 360];
        }
        smoothed[i] = sum / (window * 2 + 1);
      }

      // Calculate statistical properties of the radial profile
      let sumR = 0;
      let maxR = 0;
      let minR = Infinity;
      for (let i = 0; i < 360; i++) {
        sumR += smoothed[i];
        if (smoothed[i] > maxR) maxR = smoothed[i];
        if (smoothed[i] < minR) minR = smoothed[i];
      }
      const meanR = sumR / 360;

      let variance = 0;
      for (let i = 0; i < 360; i++) {
        variance += Math.pow(smoothed[i] - meanR, 2);
      }
      const stdDevR = Math.sqrt(variance / 360);
      const cv = stdDevR / meanR; // Coefficient of variation

      let type: DetectedShape["type"] | null = null;
      let confidence = 0;

      
      // STEP 4: Peak Detection
      // Count the number of prominent local maxima (corners/vertices).
      
      const peaks: number[] = [];
      const peakWindow = 15;
      
      for (let i = 0; i < 360; i++) {
        let isPeak = true;
        for (let j = -peakWindow; j <= peakWindow; j++) {
          if (j === 0) continue;
          if (smoothed[(i + j + 360) % 360] >= smoothed[i]) {
            isPeak = false;
            break;
          }
        }
        
        // A peak must be sufficiently above the mean radius
        if (isPeak && smoothed[i] > meanR * 1.04) {
          // Prevent duplicate peaks close to each other
          let duplicate = false;
          for (const p of peaks) {
            const dist = Math.min(Math.abs(i - p), 360 - Math.abs(i - p));
            if (dist < 20) {
              duplicate = true;
              break;
            }
          }
          if (!duplicate) {
            peaks.push(i);
          }
        }
      }

      const numPeaks = peaks.length;
      const bw = blob.maxX - blob.minX + 1;
      const bh = blob.maxY - blob.minY + 1;
      const extent = blob.area / (bw * bh);

      
      // STEP 5: Classification Logic

      if (numPeaks === 3) {
        type = "triangle";
        confidence = 0.92;
      } else if (numPeaks === 4) {
        type = "rectangle";
        confidence = 0.95;
      } else if (numPeaks === 5) {
        // Stars have deep valleys (low minR/maxR ratio), pentagons are more uniform
        if (minR / maxR < 0.75) {
          type = "star";
          confidence = 0.88;
        } else {
          type = "pentagon";
          confidence = 0.88;
        }
      } else if (numPeaks === 0 || cv < 0.08) {
        // Circles have no distinct peaks and very low variance in radius
        type = "circle";
        confidence = 0.95;
      } else {
        // Fallback heuristics for noisy or distorted shapes
        if (cv < 0.1) {
          type = "circle";
          confidence = 0.75;
        } else if (numPeaks > 5 && minR / maxR < 0.7) {
          type = "star";
          confidence = 0.75;
        } else if (extent > 0.85) {
          type = "rectangle";
          confidence = 0.8;
        } else if (extent < 0.6 && numPeaks > 2) {
          type = "triangle";
          confidence = 0.6;
        }
      }

      if (type) {
        shapes.push({
          type,
          confidence,
          boundingBox: {
            x: blob.minX,
            y: blob.minY,
            width: bw,
            height: bh
          },
          center: { x: cx, y: cy },
          area: blob.area
        });
      }
    }

    const processingTime = performance.now() - startTime;

    return {
      shapes,
      processingTime,
      imageWidth: imageData.width,
      imageHeight: imageData.height,
    };
  }

  loadImage(file: File): Promise<ImageData> {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        this.canvas.width = img.width;
        this.canvas.height = img.height;
        this.ctx.drawImage(img, 0, 0);
        const imageData = this.ctx.getImageData(0, 0, img.width, img.height);
        resolve(imageData);
      };
      img.onerror = reject;
      img.src = URL.createObjectURL(file);
    });
  }
}

class ShapeDetectionApp {
  private detector: ShapeDetector;
  private imageInput: HTMLInputElement;
  private resultsDiv: HTMLDivElement;
  private testImagesDiv: HTMLDivElement;
  private evaluateButton: HTMLButtonElement;
  private evaluationResultsDiv: HTMLDivElement;
  private selectionManager: SelectionManager;
  private evaluationManager: EvaluationManager;

  constructor() {
    const canvas = document.getElementById(
      "originalCanvas"
    ) as HTMLCanvasElement;
    this.detector = new ShapeDetector(canvas);

    this.imageInput = document.getElementById("imageInput") as HTMLInputElement;
    this.resultsDiv = document.getElementById("results") as HTMLDivElement;
    this.testImagesDiv = document.getElementById(
      "testImages"
    ) as HTMLDivElement;
    this.evaluateButton = document.getElementById(
      "evaluateButton"
    ) as HTMLButtonElement;
    this.evaluationResultsDiv = document.getElementById(
      "evaluationResults"
    ) as HTMLDivElement;

    this.selectionManager = new SelectionManager();
    this.evaluationManager = new EvaluationManager(
      this.detector,
      this.evaluateButton,
      this.evaluationResultsDiv
    );

    this.setupEventListeners();
    this.loadTestImages().catch(console.error);
  }

  private setupEventListeners(): void {
    this.imageInput.addEventListener("change", async (event) => {
      const file = (event.target as HTMLInputElement).files?.[0];
      if (file) {
        await this.processImage(file);
      }
    });

    this.evaluateButton.addEventListener("click", async () => {
      const selectedImages = this.selectionManager.getSelectedImages();
      await this.evaluationManager.runSelectedEvaluation(selectedImages);
    });
  }

  private async processImage(file: File): Promise<void> {
    try {
      this.resultsDiv.innerHTML = "<p>Processing...</p>";

      const imageData = await this.detector.loadImage(file);
      const results = await this.detector.detectShapes(imageData);

      this.displayResults(results);
    } catch (error) {
      this.resultsDiv.innerHTML = `<p>Error: ${error}</p>`;
    }
  }

  private displayResults(results: DetectionResult): void {
    const { shapes, processingTime } = results;

    let html = `
      <p><strong>Processing Time:</strong> ${processingTime.toFixed(2)}ms</p>
      <p><strong>Shapes Found:</strong> ${shapes.length}</p>
    `;

    if (shapes.length > 0) {
      html += "<h4>Detected Shapes:</h4><ul>";
      shapes.forEach((shape) => {
        html += `
          <li>
            <strong>${
              shape.type.charAt(0).toUpperCase() + shape.type.slice(1)
            }</strong><br>
            Confidence: ${(shape.confidence * 100).toFixed(1)}%<br>
            Center: (${shape.center.x.toFixed(1)}, ${shape.center.y.toFixed(
          1
        )})<br>
            Area: ${shape.area.toFixed(1)}px²
          </li>
        `;
      });
      html += "</ul>";
    } else {
      html +=
        "<p>No shapes detected.</p>";
    }

    this.resultsDiv.innerHTML = html;
  }

  private async loadTestImages(): Promise<void> {
    try {
      const module = await import("./test-images-data.js");
      const testImages = module.testImages;
      const imageNames = module.getAllTestImageNames();

      let html =
        '<h4>Click to upload your own image or use test images for detection. Right-click test images to select/deselect for evaluation:</h4><div class="evaluation-controls"><button id="selectAllBtn">Select All</button><button id="deselectAllBtn">Deselect All</button><span class="selection-info">0 images selected</span></div><div class="test-images-grid">';

      // Add upload functionality as first grid item
      html += `
        <div class="test-image-item upload-item" onclick="triggerFileUpload()">
          <div class="upload-icon">📁</div>
          <div class="upload-text">Upload Image</div>
          <div class="upload-subtext">Click to select file</div>
        </div>
      `;

      imageNames.forEach((imageName) => {
        const dataUrl = testImages[imageName as keyof typeof testImages];
        const displayName = imageName
          .replace(/[_-]/g, " ")
          .replace(/\.(svg|png)$/i, "");
        html += `
          <div class="test-image-item" data-image="${imageName}" 
               onclick="loadTestImage('${imageName}', '${dataUrl}')" 
               oncontextmenu="toggleImageSelection(event, '${imageName}')">
            <img src="${dataUrl}" alt="${imageName}">
            <div>${displayName}</div>
          </div>
        `;
      });

      html += "</div>";
      this.testImagesDiv.innerHTML = html;

      this.selectionManager.setupSelectionControls();

      (window as any).loadTestImage = async (name: string, dataUrl: string) => {
        try {

          // Automatically select the image for evaluation when clicked
          if (!this.selectionManager.getSelectedImages().includes(name)) {
            this.selectionManager.toggleImageSelection(name);
          }

          const response = await fetch(dataUrl);
          const blob = await response.blob();
          const file = new File([blob], name, { type: "image/svg+xml" });

          const imageData = await this.detector.loadImage(file);
          const results = await this.detector.detectShapes(imageData);
          this.displayResults(results);

          console.log(`Loaded test image: ${name}`);
        } catch (error) {
          console.error("Error loading test image:", error);
        }
      };

      (window as any).toggleImageSelection = (
        event: MouseEvent,
        imageName: string
      ) => {
        event.preventDefault();
        this.selectionManager.toggleImageSelection(imageName);
      };

      // Add upload functionality
      (window as any).triggerFileUpload = () => {
        this.imageInput.click();
      };
    } catch (error) {
      this.testImagesDiv.innerHTML = `
        <p>Test images not available. Run 'node convert-svg-to-png.js' to generate test image data.</p>
        <p>SVG files are available in the test-images/ directory.</p>
      `;
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  new ShapeDetectionApp();
});
