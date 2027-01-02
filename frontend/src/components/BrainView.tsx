import { Component, useEffect, useMemo, useRef, useState } from "react";
import type { ErrorInfo, ReactNode } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import type { ThreeEvent } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";

export interface BrainRegionMeta {
  column_index: number;
  aal_index: string;
  name: string;
  plain_name: string;
  hemisphere: "Left" | "Right" | "Midline";
  surface_kind: "cortex_left" | "cortex_right" | "deep" | "cerebellum";
  visible_in: Array<"surface" | "deep" | "split">;
  vertex_count: number;
  centroid_mni: [number, number, number];
  centroid_three: [number, number, number];
}

interface CortexMeta {
  hemisphere: "Left" | "Right";
  vertex_count: number;
  triangle_count: number;
  pos_byte_offset: number;
  pos_float_count: number;
  idx_byte_offset: number;
  idx_uint32_count: number;
  sulc_byte_offset: number;
  sulc_float_count: number;
  label_byte_offset: number;
  label_int16_count: number;
}

interface VolumeMeshMeta {
  key: string;
  has_data: boolean;
  column_index: number | null;
  aal_index: string | null;
  name: string;
  plain_name: string;
  hemisphere: "Left" | "Right" | "Midline";
  group: "deep" | "cerebellum" | "brainstem";
  vertex_count: number;
  triangle_count: number;
  centroid_mni: [number, number, number];
  centroid_three: [number, number, number];
  pos_byte_offset: number;
  pos_float_count: number;
  idx_byte_offset: number;
  idx_uint32_count: number;
}

interface BrainManifest {
  binary_file: string;
  n_regions: number;
  center_three: [number, number, number];
  cortex: { left: CortexMeta; right: CortexMeta };
  volume_meshes: VolumeMeshMeta[];
  brainstem: VolumeMeshMeta;
  regions: BrainRegionMeta[];
}

interface LoadedCortex {
  meta: CortexMeta;
  geometry: THREE.BufferGeometry;
  normals: Float32Array;
  sulc: Float32Array;
  labels: Int16Array;
  positions: Float32Array;
  indices: Uint32Array;
}

interface LoadedVolumeMesh {
  meta: VolumeMeshMeta;
  geometry: THREE.BufferGeometry;
  outlineGeometry: THREE.BufferGeometry;
}

interface LoadedBrainAssets {
  manifest: BrainManifest;
  cortexLeft: LoadedCortex;
  cortexRight: LoadedCortex;
  volumeMeshes: LoadedVolumeMesh[];
  brainstem: LoadedVolumeMesh;
}

type CameraPreset = "reset" | "left" | "right" | "top" | "front" | "back";
type BrainDisplayMode = "surface" | "deep" | "split";
type SimColorMode = "change" | "original";

const COLOR_PAPER = new THREE.Color("#FFFCF2");
const COLOR_STONE = new THREE.Color("#CCC5B9");
const COLOR_GRAPHITE = new THREE.Color("#403D39");
const COLOR_INK = new THREE.Color("#252422");
const COLOR_SIGNAL = new THREE.Color("#EB5E28");

const SIM_CHANGE_SCALE_MAX = 0.2;
const SPLIT_OFFSET = 38;

let cachedAssetsPromise: Promise<LoadedBrainAssets> | null = null;

function buildInflatedOutlineGeometry(src: THREE.BufferGeometry, inflateMm = 0.7): THREE.BufferGeometry {
  const posAttr = src.getAttribute("position") as THREE.BufferAttribute;
  const normAttr = src.getAttribute("normal") as THREE.BufferAttribute;
  const out = new Float32Array(posAttr.array.length);
  for (let i = 0; i < posAttr.count; i++) {
    const ix = i * 3;
    out[ix] = posAttr.array[ix] + normAttr.array[ix] * inflateMm;
    out[ix + 1] = posAttr.array[ix + 1] + normAttr.array[ix + 1] * inflateMm;
    out[ix + 2] = posAttr.array[ix + 2] + normAttr.array[ix + 2] * inflateMm;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(out, 3));
  const idx = src.getIndex();
  if (idx) {
    geo.setIndex(idx.clone());
  }
  return geo;
}

function loadBrainAssets(): Promise<LoadedBrainAssets> {
  if (cachedAssetsPromise) return cachedAssetsPromise;
  cachedAssetsPromise = (async () => {
    const manifestRes = await fetch("/brain/brain_manifest.json");
    if (!manifestRes.ok) {
      throw new Error(`Failed to load /brain/brain_manifest.json (HTTP ${manifestRes.status}).`);
    }
    const manifest = (await manifestRes.json()) as BrainManifest;

    const binRes = await fetch(`/brain/${manifest.binary_file}`);
    if (!binRes.ok) {
      throw new Error(`Failed to load /brain/${manifest.binary_file} (HTTP ${binRes.status}).`);
    }
    const buffer = await binRes.arrayBuffer();

    const makeCortex = (meta: CortexMeta): LoadedCortex => {
      const positions = new Float32Array(buffer, meta.pos_byte_offset, meta.pos_float_count);
      const indices = new Uint32Array(buffer, meta.idx_byte_offset, meta.idx_uint32_count);
      const sulc = new Float32Array(buffer, meta.sulc_byte_offset, meta.sulc_float_count);
      const labels = new Int16Array(buffer, meta.label_byte_offset, meta.label_int16_count);
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geometry.setIndex(new THREE.BufferAttribute(indices, 1));
      geometry.computeVertexNormals();
      const colors = new Float32Array(positions.length);
      geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      const normAttr = geometry.getAttribute("normal") as THREE.BufferAttribute;
      return {
        meta,
        geometry,
        normals: normAttr.array as Float32Array,
        sulc,
        labels,
        positions,
        indices,
      };
    };

    const makeVol = (meta: VolumeMeshMeta): LoadedVolumeMesh => {
      const positions = new Float32Array(buffer, meta.pos_byte_offset, meta.pos_float_count);
      const indices = new Uint32Array(buffer, meta.idx_byte_offset, meta.idx_uint32_count);
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geometry.setIndex(new THREE.BufferAttribute(indices, 1));
      geometry.computeVertexNormals();
      const outlineGeometry = buildInflatedOutlineGeometry(geometry, 0.75);
      return { meta, geometry, outlineGeometry };
    };

    return {
      manifest,
      cortexLeft: makeCortex(manifest.cortex.left),
      cortexRight: makeCortex(manifest.cortex.right),
      volumeMeshes: manifest.volume_meshes.map(makeVol),
      brainstem: makeVol(manifest.brainstem),
    };
  })().catch((err) => {
    cachedAssetsPromise = null;
    throw err;
  });
  return cachedAssetsPromise;
}

function divergingColor(value: number, scaleMax: number, target: THREE.Color): THREE.Color {
  const clamped = Math.max(-1, Math.min(1, value / scaleMax));
  if (clamped < 0) {
    target.copy(COLOR_PAPER).lerp(COLOR_GRAPHITE, -clamped);
  } else {
    target.copy(COLOR_PAPER).lerp(COLOR_SIGNAL, clamped);
  }
  return target;
}

function sequentialColor(value: number, scaleMax: number, target: THREE.Color): THREE.Color {
  const t = Math.max(0, Math.min(1, value / scaleMax));
  target.copy(COLOR_PAPER).lerp(COLOR_SIGNAL, t);
  return target;
}

function buildBoundaryLineGeometry(cortex: LoadedCortex, selectedCol: number): THREE.BufferGeometry | null {
  const { indices, labels, positions, normals } = cortex;
  const edgeCounts = new Map<string, [number, number, number]>();

  // Count how many triangles of the selected region share each edge; count === 1 marks exact boundary.
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i];
    const b = indices[i + 1];
    const c = indices[i + 2];
    const inside = labels[a] === selectedCol || labels[b] === selectedCol || labels[c] === selectedCol;
    if (!inside) continue;
    const allIn = labels[a] === selectedCol && labels[b] === selectedCol && labels[c] === selectedCol;
    if (!allIn) {
      const pairs: Array<[number, number]> = [
        [a, b],
        [b, c],
        [c, a],
      ];
      for (const [u, w] of pairs) {
        if (labels[u] === selectedCol && labels[w] === selectedCol) {
          const lo = u < w ? u : w;
          const hi = u < w ? w : u;
          const key = `${lo}_${hi}`;
          const prev = edgeCounts.get(key);
          if (prev) {
            prev[2] += 1;
          } else {
            edgeCounts.set(key, [lo, hi, 1]);
          }
        }
      }
    }
  }

  const linePts: number[] = [];
  const lift = 0.28;
  for (const [, [u, w, count]] of edgeCounts) {
    if (count === 1) {
      linePts.push(
        positions[u * 3] + normals[u * 3] * lift,
        positions[u * 3 + 1] + normals[u * 3 + 1] * lift,
        positions[u * 3 + 2] + normals[u * 3 + 2] * lift,
        positions[w * 3] + normals[w * 3] * lift,
        positions[w * 3 + 1] + normals[w * 3 + 1] * lift,
        positions[w * 3 + 2] + normals[w * 3 + 2] * lift
      );
    }
  }
  if (linePts.length === 0) return null;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(linePts, 3));
  return geo;
}

function paintCortexVertices(
  cortex: LoadedCortex,
  regionColors: THREE.Color[],
  selectedRegion: number
): void {
  const colAttr = cortex.geometry.getAttribute("color") as THREE.BufferAttribute;
  const arr = colAttr.array as Float32Array;
  const { labels, sulc } = cortex;
  for (let i = 0; i < labels.length; i++) {
    const lbl = labels[i];
    // Sulcal shading: gyri bright (1.0), deep sulci slightly darker (0.76)
    const shade = 0.76 + 0.24 * sulc[i];
    const base = lbl < 0 ? COLOR_STONE : lbl === selectedRegion ? COLOR_SIGNAL : regionColors[lbl];
    arr[i * 3] = base.r * shade;
    arr[i * 3 + 1] = base.g * shade;
    arr[i * 3 + 2] = base.b * shade;
  }
  colAttr.needsUpdate = true;
}

function buildCurvedTubeGeometry(
  start: [number, number, number],
  end: [number, number, number],
  center: [number, number, number],
  rankIdx: number,
  radius = 0.85
): THREE.TubeGeometry {
  const s = new THREE.Vector3(...start);
  const e = new THREE.Vector3(...end);
  const c = new THREE.Vector3(...center);
  const mid = s.clone().lerp(e, 0.5);
  const dist = s.distanceTo(e);

  // Arch gently outward from brain center and slightly upward so tubes do not vanish inside folds.
  const radial = mid.clone().sub(c);
  if (radial.lengthSq() < 1e-4) {
    radial.set(0, 1, 0);
  } else {
    radial.normalize();
  }
  const arch = Math.max(14, Math.min(48, dist * 0.36)) + (rankIdx % 3) * 4;
  const ctrl = mid.addScaledVector(radial, arch).add(new THREE.Vector3(0, 10, 0));

  const curve = new THREE.CatmullRomCurve3([s, ctrl, e]);
  return new THREE.TubeGeometry(curve, 28, radius, 8, false);
}

class CanvasErrorBoundary extends Component<{ children: ReactNode }, { error: string | null }> {
  constructor(props: { children: ReactNode }) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error: Error): { error: string } {
    return { error: error.message || "WebGL rendering error." };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("3D BrainView error:", error, info);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="border border-stone rounded-[4px] p-4 bg-paper text-ink" role="alert">
          <p className="font-semibold">3D Brain view could not render</p>
          <p className="mt-1 text-graphite break-words">{this.state.error}</p>
          <p className="mt-2 text-xs text-graphite">Switch back to Matrix view to inspect this subject.</p>
        </div>
      );
    }
    return this.props.children;
  }
}

interface ProjectedAnchor {
  x: number;
  y: number;
  visible: boolean;
}

interface LabelPlacement {
  id: "selected" | "hovered";
  text: string;
  anchorX: number;
  anchorY: number;
  boxX: number;
  boxY: number;
  boxW: number;
  boxH: number;
  needsLeader: boolean;
}

const LABEL_FONT_PX = 12;
const LABEL_HEIGHT_PX = 22;
const LABEL_MARGIN_PX = 8;
const LABEL_GAP_PX = 6;
const BADGE_RESERVE_TOP_PX = 32;

function estimateLabelWidth(text: string): number {
  // IBM Plex Sans 12px average glyph width ~6.7px + 12px horizontal padding + 2px border
  return Math.max(56, Math.round(text.length * 6.8 + 16));
}

function clampBox(
  cx: number,
  cy: number,
  w: number,
  h: number,
  canvasW: number,
  canvasH: number
): { x: number; y: number } {
  const minX = LABEL_MARGIN_PX;
  const maxX = Math.max(minX, canvasW - w - LABEL_MARGIN_PX);
  // Keep clear of top-left / top-right L/R orientation badges
  const minY = LABEL_MARGIN_PX + BADGE_RESERVE_TOP_PX;
  const maxY = Math.max(minY, canvasH - h - LABEL_MARGIN_PX);
  return {
    x: Math.max(minX, Math.min(maxX, cx - w / 2)),
    y: Math.max(minY, Math.min(maxY, cy - h / 2)),
  };
}

function boxesOverlap(
  a: { x: number; y: number; w: number; h: number },
  b: { x: number; y: number; w: number; h: number },
  gap = LABEL_GAP_PX
): boolean {
  return !(
    a.x + a.w + gap <= b.x ||
    b.x + b.w + gap <= a.x ||
    a.y + a.h + gap <= b.y ||
    b.y + b.h + gap <= a.y
  );
}

function nearestPointOnBox(
  px: number,
  py: number,
  box: { x: number; y: number; w: number; h: number }
): { x: number; y: number } {
  return {
    x: Math.max(box.x, Math.min(box.x + box.w, px)),
    y: Math.max(box.y, Math.min(box.y + box.h, py)),
  };
}

function layoutTwoLabels(
  selected: { text: string; anchor: ProjectedAnchor } | null,
  hovered: { text: string; anchor: ProjectedAnchor } | null,
  canvasW: number,
  canvasH: number
): LabelPlacement[] {
  const out: LabelPlacement[] = [];
  if (canvasW <= 0 || canvasH <= 0) return out;

  const placeOne = (
    id: "selected" | "hovered",
    text: string,
    anchor: ProjectedAnchor,
    avoid: { x: number; y: number; w: number; h: number } | null
  ): LabelPlacement | null => {
    if (!anchor.visible) return null;
    const w = Math.min(estimateLabelWidth(text), Math.max(80, canvasW - LABEL_MARGIN_PX * 2));
    const h = LABEL_HEIGHT_PX;
    const ax = Math.max(2, Math.min(canvasW - 2, anchor.x));
    const ay = Math.max(2, Math.min(canvasH - 2, anchor.y));

    const candidates: Array<[number, number]> = [
      [ax, ay - 28], // slightly above region
      [ax, ay + 30], // below region
      [ax + w / 2 + 22, ay], // right
      [ax - w / 2 - 22, ay], // left
      [ax, ay - 62],
      [ax, ay + 64],
      [ax + w / 2 + 28, ay - 36],
      [ax - w / 2 - 28, ay - 36],
      [ax + w / 2 + 28, ay + 36],
      [ax - w / 2 - 28, ay + 36],
    ];

    let chosen = clampBox(candidates[0][0], candidates[0][1], w, h, canvasW, canvasH);
    if (avoid) {
      let found = false;
      for (const [cx, cy] of candidates) {
        const cand = clampBox(cx, cy, w, h, canvasW, canvasH);
        if (!boxesOverlap({ ...cand, w, h }, avoid)) {
          chosen = cand;
          found = true;
          break;
        }
      }
      if (!found) {
        // Guaranteed fallback: push vertically to opposite side of the canvas from the avoided box.
        const goBelow = avoid.y < canvasH / 2;
        const fy = goBelow ? avoid.y + avoid.h + LABEL_GAP_PX + h / 2 : avoid.y - LABEL_GAP_PX - h / 2;
        chosen = clampBox(ax, fy, w, h, canvasW, canvasH);
      }
    }

    const distToBox = Math.hypot(
      ax - nearestPointOnBox(ax, ay, { ...chosen, w, h }).x,
      ay - nearestPointOnBox(ax, ay, { ...chosen, w, h }).y
    );

    return {
      id,
      text,
      anchorX: ax,
      anchorY: ay,
      boxX: chosen.x,
      boxY: chosen.y,
      boxW: w,
      boxH: h,
      needsLeader: distToBox >= 6,
    };
  };

  let firstBox: { x: number; y: number; w: number; h: number } | null = null;
  if (selected) {
    const p1 = placeOne("selected", selected.text, selected.anchor, null);
    if (p1) {
      out.push(p1);
      firstBox = { x: p1.boxX, y: p1.boxY, w: p1.boxW, h: p1.boxH };
    }
  }
  if (hovered) {
    const p2 = placeOne("hovered", hovered.text, hovered.anchor, firstBox);
    if (p2) out.push(p2);
  }
  return out;
}

function LabelProjector({
  selectedPos,
  hoveredPos,
  onProjected,
}: {
  selectedPos: [number, number, number] | null;
  hoveredPos: [number, number, number] | null;
  onProjected: (next: {
    selected: ProjectedAnchor | null;
    hovered: ProjectedAnchor | null;
    width: number;
    height: number;
  }) => void;
}) {
  const { camera, size } = useThree();
  const tmp = useMemo(() => new THREE.Vector3(), []);
  const lastSig = useRef("");

  useFrame(() => {
    const project = (pos: [number, number, number] | null): ProjectedAnchor | null => {
      if (!pos) return null;
      tmp.set(pos[0], pos[1], pos[2]).project(camera);
      const visible = tmp.z >= -1 && tmp.z <= 1;
      return {
        x: (tmp.x * 0.5 + 0.5) * size.width,
        y: (-tmp.y * 0.5 + 0.5) * size.height,
        visible,
      };
    };

    const s = project(selectedPos);
    const h = project(hoveredPos);
    const sig = [
      size.width,
      size.height,
      s ? `${Math.round(s.x)},${Math.round(s.y)},${s.visible ? 1 : 0}` : "n",
      h ? `${Math.round(h.x)},${Math.round(h.y)},${h.visible ? 1 : 0}` : "n",
    ].join("|");
    if (sig !== lastSig.current) {
      lastSig.current = sig;
      onProjected({ selected: s, hovered: h, width: size.width, height: size.height });
    }
  });

  return null;
}

function roundsToZero(value: number): boolean {
  return Math.abs(value) < 0.005;
}

function CameraController({
  preset,
  presetVersion,
  center,
  displayMode,
  onOrientationChange,
}: {
  preset: CameraPreset;
  presetVersion: number;
  center: [number, number, number];
  displayMode: BrainDisplayMode;
  onOrientationChange: (marks: { left: string; right: string }) => void;
}) {
  const { camera } = useThree();
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const lastMarks = useRef<string>("");

  useEffect(() => {
    const [cx, cy, cz] = center;
    const dist = displayMode === "split" ? 295 : 235;
    // Right-handed Three.js Y-up: +X = Right, +Y = Superior, -Z = Anterior.
    if (preset === "left") {
      camera.up.set(0, 1, 0);
      camera.position.set(cx - dist, cy, cz);
    } else if (preset === "right") {
      camera.up.set(0, 1, 0);
      camera.position.set(cx + dist, cy, cz);
    } else if (preset === "top") {
      camera.up.set(0, 0, -1); // Anterior points up; Left is left, Right is right.
      camera.position.set(cx, cy + dist + 15, cz);
    } else if (preset === "front") {
      camera.up.set(0, 1, 0);
      camera.position.set(cx, cy, cz - dist);
    } else if (preset === "back") {
      camera.up.set(0, 1, 0);
      camera.position.set(cx, cy, cz + dist);
    } else {
      camera.up.set(0, 1, 0);
      camera.position.set(cx - 155, cy + 88, cz - 165);
    }
    camera.lookAt(cx, cy, cz);
    camera.updateProjectionMatrix();
    if (controlsRef.current) {
      controlsRef.current.target.set(cx, cy, cz);
      controlsRef.current.update();
    }
  }, [preset, presetVersion, center, displayMode, camera]);

  // Keep L/R (or A/P when viewing laterally) marks truthful during manual rotation
  const tmpFwd = useMemo(() => new THREE.Vector3(), []);
  const tmpRight = useMemo(() => new THREE.Vector3(), []);
  useFrame(() => {
    camera.getWorldDirection(tmpFwd);
    tmpRight.crossVectors(tmpFwd, camera.up).normalize();
    const xComp = tmpRight.x;
    const zComp = tmpRight.z;
    let leftMark = "L";
    let rightMark = "R";
    if (Math.abs(xComp) >= Math.abs(zComp)) {
      if (xComp >= 0) {
        leftMark = "L";
        rightMark = "R";
      } else {
        leftMark = "R";
        rightMark = "L";
      }
    } else {
      if (zComp >= 0) {
        leftMark = "Front (A)";
        rightMark = "Back (P)";
      } else {
        leftMark = "Back (P)";
        rightMark = "Front (A)";
      }
    }
    const sig = `${leftMark}|${rightMark}`;
    if (sig !== lastMarks.current) {
      lastMarks.current = sig;
      onOrientationChange({ left: leftMark, right: rightMark });
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping={false}
      enablePan={false}
      autoRotate={false}
      minDistance={85}
      maxDistance={520}
    />
  );
}

interface HoverState {
  label: string;
  sublabel: string;
  valueLine?: string;
  x: number;
  y: number;
}

interface BrainViewProps {
  mode: "network" | "simulate";
  matrix: number[][];
  simulatedMatrix?: number[][];
  differenceMatrix?: number[][];
  regionNames: string[];
  selectedRegion: number;
  onSelectRegion: (index: number) => void;
}

export function BrainView({
  mode,
  matrix,
  simulatedMatrix,
  differenceMatrix,
  regionNames,
  selectedRegion,
  onSelectRegion,
}: BrainViewProps) {
  const [assets, setAssets] = useState<LoadedBrainAssets | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [hover, setHover] = useState<HoverState | null>(null);
  const [hoveredConnIdx, setHoveredConnIdx] = useState<number | null>(null);
  const [projectedLabels, setProjectedLabels] = useState<{
    selected: ProjectedAnchor | null;
    hovered: ProjectedAnchor | null;
    width: number;
    height: number;
  }>({ selected: null, hovered: null, width: 0, height: 0 });
  const [displayMode, setDisplayMode] = useState<BrainDisplayMode>("surface");
  const [simColorMode, setSimColorMode] = useState<SimColorMode>("change");
  const [connCount, setConnCount] = useState<5 | 10>(5);
  const [preset, setPreset] = useState<CameraPreset>("reset");
  const [presetVersion, setPresetVersion] = useState(0);
  const [regionQuery, setRegionQuery] = useState("");
  const [orientationMarks, setOrientationMarks] = useState<{ left: string; right: string }>({
    left: "R",
    right: "L",
  });
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    loadBrainAssets()
      .then((loaded) => {
        if (!active) return;
        if (loaded.manifest.n_regions !== regionNames.length) {
          throw new Error(
            `Region count mismatch: manifest=${loaded.manifest.n_regions}, matrix=${regionNames.length}.`
          );
        }
        for (let i = 0; i < regionNames.length; i++) {
          if (loaded.manifest.regions[i].name !== regionNames[i]) {
            throw new Error(
              `Region mismatch at column ${i}: manifest='${loaded.manifest.regions[i].name}' vs matrix='${regionNames[i]}'.`
            );
          }
        }
        setAssets(loaded);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setLoadError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      active = false;
    };
  }, [regionNames]);

  const activeColorMode: "corr" | "change" =
    mode === "simulate" && simColorMode === "change" ? "change" : "corr";

  const meanAbsDeltaByRegion = useMemo(() => {
    if (mode !== "simulate" || !differenceMatrix || differenceMatrix.length === 0) return null;
    const n = differenceMatrix.length;
    return differenceMatrix.map((row, r) => {
      let sum = 0;
      for (let c = 0; c < n; c++) {
        if (c !== r) sum += Math.abs(row[c]);
      }
      return sum / (n - 1);
    });
  }, [mode, differenceMatrix]);

  const regionColors = useMemo(() => {
    const n = regionNames.length;
    const colors: THREE.Color[] = [];
    const origRow = matrix[selectedRegion];
    for (let i = 0; i < n; i++) {
      const col = new THREE.Color();
      if (i === selectedRegion) {
        col.copy(COLOR_SIGNAL);
      } else if (activeColorMode === "change") {
        const val = meanAbsDeltaByRegion ? meanAbsDeltaByRegion[i] : 0;
        sequentialColor(val, SIM_CHANGE_SCALE_MAX, col);
      } else {
        const rVal = origRow ? origRow[i] : 0;
        divergingColor(rVal, 1.0, col);
      }
      colors.push(col);
    }
    return colors;
  }, [regionNames.length, matrix, selectedRegion, activeColorMode, meanAbsDeltaByRegion]);

  // Repaint fsaverage6 vertex colours whenever colours or selectedRegion change
  useEffect(() => {
    if (!assets) return;
    paintCortexVertices(assets.cortexLeft, regionColors, selectedRegion);
    paintCortexVertices(assets.cortexRight, regionColors, selectedRegion);
  }, [assets, regionColors, selectedRegion]);

  // Build crisp 1px ink outline along boundary edges of the selected cortical region
  const cortexOutline = useMemo(() => {
    if (!assets) return null;
    const region = assets.manifest.regions[selectedRegion];
    if (region.surface_kind === "cortex_left") {
      return {
        side: "left" as const,
        geometry: buildBoundaryLineGeometry(assets.cortexLeft, selectedRegion),
      };
    }
    if (region.surface_kind === "cortex_right") {
      return {
        side: "right" as const,
        geometry: buildBoundaryLineGeometry(assets.cortexRight, selectedRegion),
      };
    }
    return null;
  }, [assets, selectedRegion]);

  useEffect(() => {
    return () => {
      cortexOutline?.geometry?.dispose();
    };
  }, [cortexOutline]);

  // Boundary outline for a hovered connected cortical region (table row, tube, or mesh hover)
  const hoveredConnOutline = useMemo(() => {
    if (!assets || hoveredConnIdx === null || hoveredConnIdx === selectedRegion) return null;
    const region = assets.manifest.regions[hoveredConnIdx];
    if (region.surface_kind === "cortex_left") {
      return {
        side: "left" as const,
        geometry: buildBoundaryLineGeometry(assets.cortexLeft, hoveredConnIdx),
      };
    }
    if (region.surface_kind === "cortex_right") {
      return {
        side: "right" as const,
        geometry: buildBoundaryLineGeometry(assets.cortexRight, hoveredConnIdx),
      };
    }
    return null;
  }, [assets, hoveredConnIdx, selectedRegion]);

  useEffect(() => {
    return () => {
      hoveredConnOutline?.geometry?.dispose();
    };
  }, [hoveredConnOutline]);

  // Top 10 for the details table; top `connCount` (5 default, or 10) for curved 3D tubes
  const topTen = useMemo(() => {
    if (!matrix[selectedRegion]) return [];
    const origRow = matrix[selectedRegion];
    const items = regionNames
      .map((name, idx) => ({
        idx,
        name,
        origR: origRow[idx],
        simR: simulatedMatrix ? simulatedMatrix[selectedRegion][idx] : undefined,
        deltaR: differenceMatrix ? differenceMatrix[selectedRegion][idx] : undefined,
        absOrig: Math.abs(origRow[idx]),
      }))
      .filter((item) => item.idx !== selectedRegion);
    items.sort((a, b) => b.absOrig - a.absOrig);
    return items.slice(0, 10);
  }, [matrix, simulatedMatrix, differenceMatrix, regionNames, selectedRegion]);

  const topTenSet = useMemo(() => new Set(topTen.map((c) => c.idx)), [topTen]);

  // Check if every change in Simulate Change mode rounds to 0.00
  const allChangesZero = useMemo(() => {
    if (mode !== "simulate" || !differenceMatrix || differenceMatrix.length === 0) return false;
    for (let r = 0; r < differenceMatrix.length; r++) {
      const row = differenceMatrix[r];
      for (let c = 0; c < row.length; c++) {
        if (c !== r && !roundsToZero(row[c])) return false;
      }
    }
    return true;
  }, [mode, differenceMatrix]);

  const splitShiftFor = (hemi: "Left" | "Right" | "Midline"): number => {
    if (displayMode !== "split") return 0;
    if (hemi === "Left") return -SPLIT_OFFSET;
    if (hemi === "Right") return SPLIT_OFFSET;
    return 0;
  };

  const regionPos = (idx: number): [number, number, number] => {
    if (!assets) return [0, 0, 0];
    const r = assets.manifest.regions[idx];
    return [
      r.centroid_three[0] + splitShiftFor(r.hemisphere),
      r.centroid_three[1],
      r.centroid_three[2],
    ];
  };

  const tubeConnections = useMemo(() => {
    if (!assets) return [];
    const start = regionPos(selectedRegion);
    const items = topTen.slice(0, connCount);
    const out = [];
    for (let rankIdx = 0; rankIdx < items.length; rankIdx++) {
      const conn = items[rankIdx];
      const val = mode === "simulate" && simColorMode === "change" ? (conn.deltaR ?? 0) : conn.origR;
      // Draw no tube for a change that rounds to 0.00
      if (mode === "simulate" && simColorMode === "change" && roundsToZero(val)) {
        continue;
      }
      const end = regionPos(conn.idx);
      const isHi = hoveredConnIdx === conn.idx;
      const geometry = buildCurvedTubeGeometry(start, end, assets.manifest.center_three, rankIdx, isHi ? 1.45 : 0.85);
      const outlineGeometry = buildCurvedTubeGeometry(start, end, assets.manifest.center_three, rankIdx, isHi ? 2.05 : 1.35);
      out.push({
        conn,
        end,
        geometry,
        outlineGeometry,
        color: val >= 0 ? "#EB5E28" : "#403D39",
        isHighlighted: isHi,
        displayVal: val,
      });
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [assets, selectedRegion, topTen, connCount, displayMode, mode, simColorMode, hoveredConnIdx]);

  useEffect(() => {
    return () => {
      tubeConnections.forEach((t) => {
        t.geometry.dispose();
        t.outlineGeometry.dispose();
      });
    };
  }, [tubeConnections]);

  const filteredRegions = useMemo(() => {
    if (!assets) return [];
    const q = regionQuery.trim().toLowerCase();
    if (!q) return assets.manifest.regions;
    return assets.manifest.regions.filter(
      (r) =>
        r.plain_name.toLowerCase().includes(q) ||
        r.name.toLowerCase().includes(q) ||
        r.hemisphere.toLowerCase().includes(q) ||
        r.aal_index.toLowerCase().includes(q)
    );
  }, [assets, regionQuery]);

  function selectRegionSmart(idx: number) {
    onSelectRegion(idx);
    if (!assets) return;
    const r = assets.manifest.regions[idx];
    // Ensure a deep region chosen from the list is immediately visible in solid form.
    if (r.surface_kind === "deep" && displayMode === "surface") {
      setDisplayMode("deep");
    }
  }

  function triggerPreset(next: CameraPreset) {
    setPreset(next);
    setPresetVersion((v) => v + 1);
  }

  function updateHoverCoords(e: ThreeEvent<PointerEvent>, next: Omit<HoverState, "x" | "y">) {
    e.stopPropagation();
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    setHover({
      ...next,
      x: e.nativeEvent.clientX - rect.left,
      y: e.nativeEvent.clientY - rect.top,
    });
  }

  function handleCortexHover(e: ThreeEvent<PointerEvent>, cortex: LoadedCortex) {
    if (!assets || e.faceIndex === undefined || e.faceIndex === null) return;
    const vIdx = cortex.indices[e.faceIndex * 3];
    const col = cortex.labels[vIdx];
    if (col < 0) {
      setHoveredConnIdx(null);
      updateHoverCoords(e, { label: "Not in this dataset", sublabel: "Cortical medial wall" });
      return;
    }
    setHoveredConnIdx(topTenSet.has(col) ? col : null);
    const r = assets.manifest.regions[col];
    const valueLine =
      activeColorMode === "change" && meanAbsDeltaByRegion
        ? roundsToZero(meanAbsDeltaByRegion[col])
          ? undefined
          : `Mean |Δr|: ${meanAbsDeltaByRegion[col].toFixed(5)}`
        : col === selectedRegion
          ? "Selected region"
          : `r with selected: ${matrix[selectedRegion][col] >= 0 ? "+" : ""}${matrix[selectedRegion][col].toFixed(4)}`;
    updateHoverCoords(e, {
      label: r.plain_name,
      sublabel: `AAL ${r.aal_index} · ${r.hemisphere}`,
      valueLine,
    });
  }

  function handleCortexClick(e: ThreeEvent<MouseEvent>, cortex: LoadedCortex) {
    e.stopPropagation();
    if (e.faceIndex === undefined || e.faceIndex === null) return;
    const vIdx = cortex.indices[e.faceIndex * 3];
    const col = cortex.labels[vIdx];
    if (col < 0) return; // Medial wall has no data and is not clickable.
    setHoveredConnIdx(null);
    onSelectRegion(col);
  }

  function handleVolHover(e: ThreeEvent<PointerEvent>, meta: VolumeMeshMeta) {
    if (!meta.has_data || meta.column_index === null) {
      setHoveredConnIdx(null);
      updateHoverCoords(e, { label: "Not in this dataset", sublabel: meta.plain_name });
      return;
    }
    const col = meta.column_index;
    setHoveredConnIdx(topTenSet.has(col) ? col : null);
    const valueLine =
      activeColorMode === "change" && meanAbsDeltaByRegion
        ? roundsToZero(meanAbsDeltaByRegion[col])
          ? undefined
          : `Mean |Δr|: ${meanAbsDeltaByRegion[col].toFixed(5)}`
        : col === selectedRegion
          ? "Selected region"
          : `r with selected: ${matrix[selectedRegion][col] >= 0 ? "+" : ""}${matrix[selectedRegion][col].toFixed(4)}`;
    updateHoverCoords(e, {
      label: meta.plain_name,
      sublabel: `AAL ${meta.aal_index} · ${meta.hemisphere}`,
      valueLine,
    });
  }

  if (loadError) {
    return (
      <div className="border border-stone rounded-[4px] p-4 max-w-2xl" role="alert">
        <p className="font-semibold text-ink">Failed to load 3D brain atlas</p>
        <p className="mt-1 text-graphite break-words">{loadError}</p>
      </div>
    );
  }

  if (!assets) {
    return <p className="text-graphite py-8">Loading fsaverage6 cortex, smoothed AAL regions, and brainstem...</p>;
  }

  const activeRegion = assets.manifest.regions[selectedRegion];
  const activeMeanChange = meanAbsDeltaByRegion ? meanAbsDeltaByRegion[selectedRegion] : null;
  const activePos = regionPos(selectedRegion);
  const hoveredConnPos =
    hoveredConnIdx !== null && hoveredConnIdx !== selectedRegion ? regionPos(hoveredConnIdx) : null;
  const hoveredConnRegion =
    hoveredConnIdx !== null && hoveredConnIdx !== selectedRegion
      ? assets.manifest.regions[hoveredConnIdx]
      : null;
  const leftSplit = splitShiftFor("Left");
  const rightSplit = splitShiftFor("Right");

  const renderCortex = (cortex: LoadedCortex, dx: number) => {
    if (displayMode === "deep") {
      // Single-layer faint cortex outline: depth pre-pass ensures every pixel is drawn AT MOST ONCE (zero stacked alpha).
      return (
        <group position={[dx, 0, 0]} key={cortex.meta.hemisphere}>
          <mesh geometry={cortex.geometry} renderOrder={2}>
            <meshBasicMaterial colorWrite={false} depthWrite />
          </mesh>
          <mesh geometry={cortex.geometry} renderOrder={3}>
            <meshLambertMaterial
              color="#CCC5B9"
              emissive="#000000"
              transparent
              opacity={0.22}
              depthWrite={false}
              depthFunc={THREE.LessEqualDepth}
              side={THREE.FrontSide}
            />
          </mesh>
        </group>
      );
    }

    return (
      <group position={[dx, 0, 0]} key={cortex.meta.hemisphere}>
        <mesh
          geometry={cortex.geometry}
          onPointerMove={(e) => handleCortexHover(e, cortex)}
          onPointerOut={() => {
            setHover(null);
            setHoveredConnIdx(null);
          }}
          onClick={(e) => handleCortexClick(e, cortex)}
        >
          <meshLambertMaterial vertexColors emissive="#000000" />
        </mesh>
      </group>
    );
  };

  const renderVolume = (item: LoadedVolumeMesh) => {
    const { meta, geometry, outlineGeometry } = item;
    if (meta.group === "deep" && displayMode === "surface") return null;

    const dx = splitShiftFor(meta.hemisphere);
    const isSelected = meta.has_data && meta.column_index === selectedRegion;
    const isHoveredConn = meta.has_data && meta.column_index === hoveredConnIdx && !isSelected;
    const fillColor =
      !meta.has_data || meta.column_index === null
        ? "#CCC5B9"
        : isSelected
          ? "#EB5E28"
          : `#${regionColors[meta.column_index].getHexString()}`;

    return (
      <group key={meta.key} position={[dx, 0, 0]}>
        <mesh
          geometry={geometry}
          renderOrder={0}
          onPointerMove={(e) => handleVolHover(e, meta)}
          onPointerOut={() => {
            setHover(null);
            setHoveredConnIdx(null);
          }}
          onClick={(e) => {
            if (!meta.has_data || meta.column_index === null) return;
            e.stopPropagation();
            setHoveredConnIdx(null);
            onSelectRegion(meta.column_index);
          }}
        >
          <meshLambertMaterial color={fillColor} emissive="#000000" />
        </mesh>
        {(isSelected || isHoveredConn) && (
          <mesh geometry={outlineGeometry} renderOrder={0}>
            <meshBasicMaterial color={COLOR_INK} side={THREE.BackSide} />
          </mesh>
        )}
      </group>
    );
  };

  const selectedVisible =
    displayMode !== "surface" || activeRegion.surface_kind !== "deep";
  const hoveredConnVisible =
    hoveredConnRegion !== null &&
    (displayMode !== "surface" || hoveredConnRegion.surface_kind !== "deep");

  // Compute collision-free, canvas-clamped 12px fixed-size label placements (at most 2 labels)
  const labelPlacements = layoutTwoLabels(
    selectedVisible && projectedLabels.selected
      ? { text: activeRegion.plain_name, anchor: projectedLabels.selected }
      : null,
    hoveredConnVisible && hoveredConnRegion && projectedLabels.hovered
      ? { text: hoveredConnRegion.plain_name, anchor: projectedLabels.hovered }
      : null,
    projectedLabels.width,
    projectedLabels.height
  );

  return (
    <div className="flex flex-wrap items-start gap-6">
      {/* 3D canvas column */}
      <div className="flex flex-col gap-2 w-full lg:w-[620px] shrink-0">
        {/* Top toolbar: Surface/Deep/Split + Simulate Original/Change + Connection count */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1" role="group" aria-label="Brain view layer">
            {(
              [
                { id: "surface", label: "Surface" },
                { id: "deep", label: "Deep" },
                { id: "split", label: "Split" },
              ] as const
            ).map((btn) => (
              <button
                key={btn.id}
                type="button"
                aria-pressed={displayMode === btn.id}
                onClick={() => setDisplayMode(btn.id)}
                className={`rounded-[4px] border px-2.5 py-1 text-xs font-semibold cursor-pointer ${
                  displayMode === btn.id
                    ? "border-ink bg-ink text-paper"
                    : "border-stone bg-paper text-ink"
                }`}
              >
                {btn.label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {mode === "simulate" && (
              <div className="flex items-center gap-1" role="group" aria-label="Simulate surface colouring">
                {(
                  [
                    { id: "original", label: "Original" },
                    { id: "change", label: "Change" },
                  ] as const
                ).map((btn) => (
                  <button
                    key={btn.id}
                    type="button"
                    aria-pressed={simColorMode === btn.id}
                    onClick={() => setSimColorMode(btn.id)}
                    className={`rounded-[4px] border px-2.5 py-1 text-xs font-semibold cursor-pointer ${
                      simColorMode === btn.id
                        ? "border-ink bg-signal text-ink"
                        : "border-stone bg-paper text-ink"
                    }`}
                  >
                    {btn.label}
                  </button>
                ))}
              </div>
            )}

            <div className="flex items-center gap-1" role="group" aria-label="Number of connection tubes">
              <span className="text-xs text-graphite mr-0.5">Tubes:</span>
              {([5, 10] as const).map((cnt) => (
                <button
                  key={cnt}
                  type="button"
                  aria-pressed={connCount === cnt}
                  onClick={() => setConnCount(cnt)}
                  className={`rounded-[4px] border px-2 py-1 text-xs font-semibold tabular-nums cursor-pointer ${
                    connCount === cnt
                      ? "border-ink bg-ink text-paper"
                      : "border-stone bg-paper text-ink"
                  }`}
                >
                  {cnt}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Camera preset bar */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Camera angle presets">
            {(
              [
                { id: "left", label: "Left" },
                { id: "right", label: "Right" },
                { id: "top", label: "Top" },
                { id: "front", label: "Front" },
                { id: "back", label: "Back" },
                { id: "reset", label: "Reset" },
              ] as const
            ).map((btn) => (
              <button
                key={btn.id}
                type="button"
                onClick={() => triggerPreset(btn.id)}
                className="rounded-[4px] border border-stone bg-paper px-2 py-0.5 text-xs text-ink cursor-pointer"
              >
                {btn.label}
              </button>
            ))}
          </div>
          <span className="text-xs text-graphite">Drag to rotate · Scroll to zoom</span>
        </div>

        <CanvasErrorBoundary>
          <div
            ref={containerRef}
            className="relative w-full h-[480px] border border-stone rounded-[4px] bg-paper overflow-hidden"
          >
            {/* Dynamic orientation marks (always match live camera) */}
            <div className="pointer-events-none absolute top-2 left-2 z-10 rounded-[4px] border border-stone bg-paper px-1.5 py-0.5 text-xs font-semibold text-ink">
              {orientationMarks.left}
            </div>
            <div className="pointer-events-none absolute top-2 right-2 z-10 rounded-[4px] border border-stone bg-paper px-1.5 py-0.5 text-xs font-semibold text-ink">
              {orientationMarks.right}
            </div>

            <Canvas
              dpr={[1, 2]}
              camera={{ fov: 38, near: 1, far: 1800 }}
              gl={{ antialias: true }}
              onPointerMissed={() => {
                setHover(null);
                setHoveredConnIdx(null);
              }}
            >
              <color attach="background" args={["#FFFCF2"]} />
              {/* Matte diffuse lighting — no glow, no specular shine */}
              <ambientLight intensity={0.68} color="#FFFFFF" />
              <directionalLight position={[180, 220, -140]} intensity={0.42} color="#FFFFFF" />
              <directionalLight position={[-180, -120, 180]} intensity={0.28} color="#FFFFFF" />

              <CameraController
                preset={preset}
                presetVersion={presetVersion}
                center={assets.manifest.center_three}
                displayMode={displayMode}
                onOrientationChange={setOrientationMarks}
              />

              <LabelProjector
                selectedPos={selectedVisible ? activePos : null}
                hoveredPos={hoveredConnVisible ? hoveredConnPos : null}
                onProjected={setProjectedLabels}
              />

              {renderCortex(assets.cortexLeft, leftSplit)}
              {renderCortex(assets.cortexRight, rightSplit)}

              {/* Dark ink boundary outline on selected cortical region (no wireframe) */}
              {displayMode !== "deep" && cortexOutline?.geometry && (
                <lineSegments
                  geometry={cortexOutline.geometry}
                  position={[cortexOutline.side === "left" ? leftSplit : rightSplit, 0, 0]}
                >
                  <lineBasicMaterial color={COLOR_INK} />
                </lineSegments>
              )}

              {/* Dark ink boundary outline on hovered connected cortical region */}
              {displayMode !== "deep" && hoveredConnOutline?.geometry && (
                <lineSegments
                  geometry={hoveredConnOutline.geometry}
                  position={[hoveredConnOutline.side === "left" ? leftSplit : rightSplit, 0, 0]}
                >
                  <lineBasicMaterial color={COLOR_INK} />
                </lineSegments>
              )}

              {assets.volumeMeshes.map(renderVolume)}
              {renderVolume(assets.brainstem)}

              {/* Curved tubes for top 5 (or 10) strongest connections (skipping 0.00 changes in Simulate Change mode) */}
              {tubeConnections.map(({ conn, geometry, outlineGeometry, color }) => (
                <group key={`tube-${selectedRegion}-${conn.idx}`}>
                  <mesh geometry={outlineGeometry}>
                    <meshBasicMaterial color={COLOR_INK} side={THREE.BackSide} />
                  </mesh>
                  <mesh
                    geometry={geometry}
                    onPointerOver={(e) => {
                      e.stopPropagation();
                      setHoveredConnIdx(conn.idx);
                    }}
                    onPointerMove={(e) => {
                      e.stopPropagation();
                      setHoveredConnIdx(conn.idx);
                    }}
                    onPointerOut={() => setHoveredConnIdx((prev) => (prev === conn.idx ? null : prev))}
                    onClick={(e) => {
                      e.stopPropagation();
                      setHoveredConnIdx(null);
                      selectRegionSmart(conn.idx);
                    }}
                  >
                    <meshLambertMaterial color={color} emissive="#000000" />
                  </mesh>
                </group>
              ))}
            </Canvas>

            {/* Fixed-size 12px SVG leader lines + collision-free HTML labels clamped inside canvas */}
            {labelPlacements.length > 0 && (
              <>
                <svg
                  className="pointer-events-none absolute inset-0 z-10 w-full h-full"
                  aria-hidden="true"
                >
                  {labelPlacements.map((lbl) => {
                    const edgePt = nearestPointOnBox(lbl.anchorX, lbl.anchorY, {
                      x: lbl.boxX,
                      y: lbl.boxY,
                      w: lbl.boxW,
                      h: lbl.boxH,
                    });
                    return (
                      <g key={`leader-${lbl.id}`}>
                        {lbl.needsLeader && (
                          <line
                            x1={lbl.anchorX}
                            y1={lbl.anchorY}
                            x2={edgePt.x}
                            y2={edgePt.y}
                            stroke="#252422"
                            strokeWidth="1"
                          />
                        )}
                        <circle cx={lbl.anchorX} cy={lbl.anchorY} r="2.5" fill="#252422" />
                      </g>
                    );
                  })}
                </svg>
                {labelPlacements.map((lbl) => (
                  <div
                    key={`label-${lbl.id}`}
                    className={`pointer-events-none absolute z-10 whitespace-nowrap rounded-[4px] border bg-paper text-ink ${
                      lbl.id === "selected" ? "border-ink font-semibold" : "border-graphite font-normal"
                    }`}
                    style={{
                      left: `${lbl.boxX}px`,
                      top: `${lbl.boxY}px`,
                      fontSize: `${LABEL_FONT_PX}px`,
                      lineHeight: "16px",
                      padding: "2px 6px",
                      maxWidth: `${lbl.boxW}px`,
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                    }}
                  >
                    {lbl.text}
                  </div>
                ))}
              </>
            )}

            {/* Hover tooltip only for non-selected, non-connected regions / "Not in this dataset" */}
            {hover && hoveredConnIdx === null && hover.label !== activeRegion.plain_name && (
              <div
                className="pointer-events-none absolute z-20 max-w-[240px] rounded-[4px] border border-ink bg-paper px-2 py-1.5 text-xs text-ink"
                style={{
                  boxShadow: "0 2px 6px rgba(37, 36, 34, 0.18)",
                  left: hover.x > 350 ? undefined : `${Math.min(hover.x + 12, 460)}px`,
                  right: hover.x > 350 ? `${Math.max(620 - hover.x + 12, 8)}px` : undefined,
                  top: hover.y > 380 ? undefined : `${hover.y + 12}px`,
                  bottom: hover.y > 380 ? `${480 - hover.y + 12}px` : undefined,
                }}
              >
                <div className="font-semibold break-words">{hover.label}</div>
                <div className="text-graphite">{hover.sublabel}</div>
                {hover.valueLine && <div className="mt-0.5 tabular-nums font-semibold">{hover.valueLine}</div>}
              </div>
            )}
          </div>
        </CanvasErrorBoundary>

        {/* Always-visible zero-change notice when every simulated change rounds to 0.00 */}
        {mode === "simulate" && simColorMode === "change" && allChangesZero && (
          <div className="text-xs font-semibold text-ink">No change at this setting</div>
        )}

        {/* Always-visible legend with grey "Not in this dataset" swatch */}
        <div className="flex flex-col gap-1.5">
          {activeColorMode === "corr" ? (
            <>
              <div
                className="h-2.5 w-full rounded-[2px] border border-stone"
                style={{
                  background: "linear-gradient(to right, #403D39 0%, #FFFCF2 50%, #EB5E28 100%)",
                }}
              />
              <div className="flex justify-between text-xs text-graphite tabular-nums">
                <span>−1.00</span>
                <span>0.00</span>
                <span>+1.00</span>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-graphite">
                <span>Correlation (Pearson r) with selected region</span>
                <span className="flex flex-wrap items-center gap-3">
                  <span>
                    <span className="inline-block w-3 h-3 rounded-[2px] border border-ink align-middle mr-1 bg-stone" />
                    Not in this dataset
                  </span>
                  <span>
                    <span className="inline-block w-3 h-0.5 bg-signal align-middle mr-1" />
                    +r tube
                  </span>
                  <span>
                    <span className="inline-block w-3 h-0.5 bg-graphite align-middle mr-1" />
                    −r tube
                  </span>
                </span>
              </div>
            </>
          ) : (
            <>
              <div
                className="h-2.5 w-full rounded-[2px] border border-stone"
                style={{
                  background: "linear-gradient(to right, #FFFCF2 0%, #EB5E28 100%)",
                }}
              />
              <div className="flex justify-between text-xs text-graphite tabular-nums">
                <span>0.00</span>
                <span>{(SIM_CHANGE_SCALE_MAX / 2).toFixed(3)}</span>
                <span>≥ {SIM_CHANGE_SCALE_MAX.toFixed(2)}</span>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-graphite">
                <span>Mean absolute change (|Δr|) of region’s 115 connections</span>
                <span className="flex flex-wrap items-center gap-3">
                  <span>
                    <span className="inline-block w-3 h-3 rounded-[2px] border border-ink align-middle mr-1 bg-stone" />
                    Not in this dataset
                  </span>
                  <span>
                    <span className="inline-block w-3 h-0.5 bg-signal align-middle mr-1" />
                    +Δr tube
                  </span>
                  <span>
                    <span className="inline-block w-3 h-0.5 bg-graphite align-middle mr-1" />
                    −Δr tube
                  </span>
                </span>
              </div>
            </>
          )}
        </div>
      </div>

      {/* Details panel & searchable keyboard-accessible region list */}
      <div className="flex-1 min-w-[300px] flex flex-col gap-4">
        <div className="border border-stone rounded-[4px] p-3 flex flex-col gap-0.5">
          <div className="text-xs text-graphite">Selected region</div>
          <div className="text-base font-semibold text-ink break-words">{activeRegion.plain_name}</div>
          <div className="text-xs text-graphite tabular-nums">
            AAL {activeRegion.aal_index} · {activeRegion.hemisphere} · Matrix column {activeRegion.column_index}
          </div>
          {activeRegion.surface_kind === "deep" && displayMode === "surface" && (
            <div className="text-xs text-ink mt-1">
              This is a deep region. Switch to <span className="font-semibold">Deep</span> or{" "}
              <span className="font-semibold">Split</span> view to see it directly.
            </div>
          )}
          {mode === "simulate" && activeMeanChange !== null && (
            <div className="text-xs text-ink tabular-nums font-semibold mt-1">
              Mean absolute change of connections (|Δr|): {activeMeanChange.toFixed(5)}
            </div>
          )}
        </div>

        {/* 10 strongest connections table */}
        <div className="flex flex-col gap-1.5">
          <h2 className="text-sm font-semibold text-ink">10 strongest connections (ranked by |Pearson r|)</h2>
          <div className="overflow-x-auto border border-stone rounded-[4px]">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-stone">
                  <th className="px-2.5 py-1.5 font-semibold text-ink">Region</th>
                  {mode === "network" ? (
                    <th className="px-2.5 py-1.5 font-semibold text-ink text-right">Pearson r</th>
                  ) : (
                    <>
                      <th className="px-2.5 py-1.5 font-semibold text-ink text-right">Orig r</th>
                      <th className="px-2.5 py-1.5 font-semibold text-ink text-right">Sim r</th>
                      <th className="px-2.5 py-1.5 font-semibold text-ink text-right">Change Δr</th>
                    </>
                  )}
                </tr>
              </thead>
              <tbody>
                {topTen.map((conn) => {
                  const target = assets.manifest.regions[conn.idx];
                  const isRowHighlighted = hoveredConnIdx === conn.idx;
                  return (
                    <tr
                      key={conn.idx}
                      onMouseEnter={() => setHoveredConnIdx(conn.idx)}
                      onMouseLeave={() => setHoveredConnIdx((prev) => (prev === conn.idx ? null : prev))}
                      className={`border-b border-stone last:border-b-0 ${isRowHighlighted ? "bg-paper font-semibold" : ""}`}
                    >
                      <td className="px-2.5 py-1 break-words">
                        <button
                          type="button"
                          onFocus={() => setHoveredConnIdx(conn.idx)}
                          onBlur={() => setHoveredConnIdx((prev) => (prev === conn.idx ? null : prev))}
                          onClick={() => selectRegionSmart(conn.idx)}
                          className={`text-left text-ink cursor-pointer break-words ${
                            isRowHighlighted ? "underline decoration-ink" : "underline decoration-stone hover:decoration-ink"
                          }`}
                        >
                          {target.plain_name}
                        </button>
                        <div className="text-[11px] text-graphite tabular-nums">AAL {target.aal_index}</div>
                      </td>
                      {mode === "network" ? (
                        <td className="px-2.5 py-1 text-right tabular-nums text-ink align-top">
                          {conn.origR >= 0 ? "+" : ""}
                          {conn.origR.toFixed(4)}
                        </td>
                      ) : (
                        <>
                          <td className="px-2.5 py-1 text-right tabular-nums text-ink align-top">
                            {conn.origR >= 0 ? "+" : ""}
                            {conn.origR.toFixed(4)}
                          </td>
                          <td className="px-2.5 py-1 text-right tabular-nums text-ink align-top">
                            {(conn.simR ?? 0) >= 0 ? "+" : ""}
                            {(conn.simR ?? 0).toFixed(4)}
                          </td>
                          <td className="px-2.5 py-1 text-right tabular-nums font-semibold text-ink align-top">
                            {(conn.deltaR ?? 0) >= 0 ? "+" : ""}
                            {(conn.deltaR ?? 0).toFixed(4)}
                          </td>
                        </>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Searchable keyboard-accessible region list */}
        <div className="flex flex-col gap-1.5">
          <label htmlFor={`brain-region-search-${mode}`} className="text-xs font-semibold text-ink">
            Search regions ({filteredRegions.length} of {assets.manifest.n_regions})
          </label>
          <input
            id={`brain-region-search-${mode}`}
            type="text"
            value={regionQuery}
            onChange={(e) => setRegionQuery(e.target.value)}
            placeholder="e.g. hippocampus, left, 4101"
            className="rounded-[4px] border border-stone bg-paper px-2 py-1.5 text-ink text-xs"
          />
          <ul aria-label="AAL brain regions" className="max-h-48 overflow-y-auto border border-stone rounded-[4px] bg-paper">
            {filteredRegions.length === 0 ? (
              <li className="px-3 py-2 text-xs text-graphite">No regions match that search.</li>
            ) : (
              filteredRegions.map((region) => {
                const active = region.column_index === selectedRegion;
                return (
                  <li key={region.aal_index} className="border-b border-stone last:border-b-0">
                    <button
                      type="button"
                      aria-pressed={active}
                      onClick={() => selectRegionSmart(region.column_index)}
                      className={`w-full text-left px-2.5 py-1.5 text-xs flex flex-col cursor-pointer ${
                        active ? "bg-signal text-ink font-semibold" : "bg-paper text-ink hover:underline"
                      }`}
                    >
                      <span className="break-words">{region.plain_name}</span>
                      <span className={`text-[11px] tabular-nums ${active ? "text-ink" : "text-graphite"}`}>
                        AAL {region.aal_index} · {region.hemisphere}
                      </span>
                    </button>
                  </li>
                );
              })
            )}
          </ul>
        </div>
      </div>
    </div>
  );
}
