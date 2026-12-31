import { useEffect, useRef, useState } from "react";

interface MatrixCanvasProps {
  title: string;
  matrix: number[][];
  regionNames: string[];
  scaleMax: number;
  legendLabel: string;
  clampedEnds?: boolean;
  displaySize: number;
  selectedRegion?: number | null;
  onSelectRegion?: (index: number) => void;
}

// Exact design tokens as RGB
const GRAPHITE: [number, number, number] = [0x40, 0x3d, 0x39]; // #403D39
const PAPER: [number, number, number] = [0xff, 0xfc, 0xf2]; // #FFFCF2
const SIGNAL: [number, number, number] = [0xeb, 0x5e, 0x28]; // #EB5E28

function lerp(a: number, b: number, t: number): number {
  return Math.round(a + (b - a) * t);
}

function valueToRgb(value: number, scaleMax: number): [number, number, number] {
  const clamped = Math.max(-1, Math.min(1, value / scaleMax));
  if (clamped < 0) {
    const t = -clamped;
    return [lerp(PAPER[0], GRAPHITE[0], t), lerp(PAPER[1], GRAPHITE[1], t), lerp(PAPER[2], GRAPHITE[2], t)];
  }
  const t = clamped;
  return [lerp(PAPER[0], SIGNAL[0], t), lerp(PAPER[1], SIGNAL[1], t), lerp(PAPER[2], SIGNAL[2], t)];
}

export function MatrixCanvas({
  title,
  matrix,
  regionNames,
  scaleMax,
  legendLabel,
  clampedEnds = false,
  displaySize,
  selectedRegion = null,
  onSelectRegion,
}: MatrixCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hover, setHover] = useState<{
    row: number;
    col: number;
    x: number;
    y: number;
    value: number;
  } | null>(null);

  const n = matrix.length;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || n === 0) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const imageData = ctx.createImageData(n, n);
    const data = imageData.data;

    for (let r = 0; r < n; r++) {
      const row = matrix[r];
      for (let c = 0; c < n; c++) {
        const [red, green, blue] = valueToRgb(row[c], scaleMax);
        const offset = (r * n + c) * 4;
        data[offset] = red;
        data[offset + 1] = green;
        data[offset + 2] = blue;
        data[offset + 3] = 255;
      }
    }

    ctx.putImageData(imageData, 0, 0);

    // Subtle ink outline on selected region row/column if active
    if (selectedRegion !== null && selectedRegion >= 0 && selectedRegion < n) {
      ctx.strokeStyle = "#252422";
      ctx.lineWidth = 1;
      ctx.strokeRect(0, selectedRegion, n, 1);
      ctx.strokeRect(selectedRegion, 0, 1, n);
    }
  }, [matrix, n, scaleMax, selectedRegion]);

  function getCell(e: React.MouseEvent<HTMLCanvasElement>): { row: number; col: number; x: number; y: number } | null {
    const canvas = canvasRef.current;
    if (!canvas || n === 0) return null;
    const rect = canvas.getBoundingClientRect();
    const relX = e.clientX - rect.left;
    const relY = e.clientY - rect.top;
    const col = Math.floor((relX / rect.width) * n);
    const row = Math.floor((relY / rect.height) * n);
    if (row < 0 || row >= n || col < 0 || col >= n) return null;
    return { row, col, x: relX, y: relY };
  }

  function handleMouseMove(e: React.MouseEvent<HTMLCanvasElement>) {
    const cell = getCell(e);
    if (!cell) {
      setHover(null);
      return;
    }
    setHover({
      ...cell,
      value: matrix[cell.row][cell.col],
    });
  }

  function handleClick(e: React.MouseEvent<HTMLCanvasElement>) {
    if (!onSelectRegion) return;
    const cell = getCell(e);
    if (!cell) return;
    onSelectRegion(cell.row);
  }

  const minLabel = clampedEnds ? `≤ −${scaleMax.toFixed(2)}` : `−${scaleMax.toFixed(2)}`;
  const maxLabel = clampedEnds ? `≥ +${scaleMax.toFixed(2)}` : `+${scaleMax.toFixed(2)}`;

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="text-sm font-semibold text-ink">{title}</h3>
        <span className="text-xs text-graphite">{n} × {n}</span>
      </div>

      <div
        className="relative border border-stone bg-paper rounded-[4px] overflow-visible"
        style={{ width: `${displaySize}px`, maxWidth: "100%", aspectRatio: "1 / 1" }}
      >
        <canvas
          ref={canvasRef}
          width={n}
          height={n}
          className="block w-full h-full rounded-[3px] cursor-crosshair"
          style={{ imageRendering: "pixelated" }}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHover(null)}
          onClick={handleClick}
          aria-label={`${title} connectivity matrix (${n} by ${n} regions)`}
        />

        {hover && (
          <div
            className="pointer-events-none absolute z-20 max-w-[260px] rounded-[4px] border border-ink bg-paper px-2 py-1.5 text-xs text-ink"
            style={{
              boxShadow: "0 2px 6px rgba(37, 36, 34, 0.18)",
              left: hover.x > displaySize * 0.55 ? undefined : `${Math.min(hover.x + 12, displaySize - 10)}px`,
              right: hover.x > displaySize * 0.55 ? `${Math.max(displaySize - hover.x + 12, 8)}px` : undefined,
              top: hover.y > displaySize * 0.7 ? undefined : `${hover.y + 12}px`,
              bottom: hover.y > displaySize * 0.7 ? `${displaySize - hover.y + 12}px` : undefined,
            }}
          >
            <div className="font-semibold break-words">{regionNames[hover.row]}</div>
            <div className="text-graphite break-words">× {regionNames[hover.col]}</div>
            <div className="mt-1 tabular-nums font-semibold">
              {legendLabel}: {hover.value >= 0 ? "+" : ""}
              {hover.value.toFixed(4)}
            </div>
          </div>
        )}
      </div>

      {/* Fixed symmetric color scale legend */}
      <div className="flex flex-col gap-1" style={{ width: `${displaySize}px`, maxWidth: "100%" }}>
        <div
          className="h-2.5 w-full rounded-[2px] border border-stone"
          style={{
            background: "linear-gradient(to right, #403D39 0%, #FFFCF2 50%, #EB5E28 100%)",
          }}
        />
        <div className="flex justify-between text-xs text-graphite tabular-nums">
          <span>{minLabel}</span>
          <span>0.00</span>
          <span>{maxLabel}</span>
        </div>
        <div className="text-xs text-graphite">{legendLabel}</div>
      </div>
    </div>
  );
}
