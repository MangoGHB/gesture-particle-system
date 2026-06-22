declare module "@mediapipe/hands" {
  export interface NormalizedLandmark {
    x: number;
    y: number;
    z: number;
    visibility?: number;
  }

  export interface Results {
    image: HTMLCanvasElement | HTMLImageElement | HTMLVideoElement;
    multiHandLandmarks?: NormalizedLandmark[][];
    multiHandedness?: Array<{
      label: "Left" | "Right";
      score: number;
    }>;
  }

  export interface HandsConfig {
    locateFile?: (file: string) => string;
  }

  export class Hands {
    constructor(config?: HandsConfig);
    setOptions(options: {
      maxNumHands?: number;
      modelComplexity?: 0 | 1;
      minDetectionConfidence?: number;
      minTrackingConfidence?: number;
      selfieMode?: boolean;
    }): void;
    onResults(callback: (results: Results) => void): void;
    send(input: { image: HTMLVideoElement }): Promise<void>;
    close(): void;
  }
}
