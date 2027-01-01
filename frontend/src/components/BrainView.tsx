import { Component, useEffect, useMemo, useRef, useState } from "react";
import type { ErrorInfo, ReactNode } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import type { ThreeEvent } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";

export interface AALRegionMeshMeta {
  column_index: number;
  aal_index: string;
  name: string;
  hemisphere: "Left" | "Right" | "Midline";
  voxel_count: number;
  centroid_mni: [number, number, number];
  centroid_three: [number, number, number];
  pos_byte_offset: number;
  pos_float_count: number;
  idx_byte_offset: number;
  idx_uint32_count: number;
  vertex_count: number;
  triangle_count: number;
  signed_volume_mm3: number;
}

interface AALManifest {
  atlas: string;
  coordinate_system: string;
  binary_file: string;
  n_regions: number;
  center_three: [number, number, number];
  regions: AALRegionMeshMeta[];
}

interface LoadedBrainAssets {
  manifest: AALManifest;
  geometries: THREE.BufferGeometry[];
}

type CameraPreset = "reset" | "left" | "right" | "top";

const COLOR_PAPER = new THREE.Color("#FFFCF2");
const COLOR_INK = new THREE.Color("#252422");
const COLOR_SIGNAL = new THREE.Color("#EB5E28");

const SIM_CHANGE_SCALE_MAX = 0.15;

let cachedAssetsPromise: Promise<LoadedBrainAssets> | null = null;

function loadBrainAssets(): Promise<LoadedBrainAssets> {
  if (cachedAssetsPromise) return cachedAssetsPromise;
  cachedAssetsPromise = (async () => {
    const manifestRes = await fetch("/brain/aal_manifest.json");
    if (!manifestRes.ok) {
      throw new Error(`Failed to load /brain/aal_manifest.json (HTTP ${manifestRes.status}).`);
    }
    const manifest = (await manifestRes.json()) as AALManifest;

    const binRes = await fetch(`/brain/${manifest.binary_file}`);
    if (!binRes.ok) {
      throw new Error(`Failed to load /brain/${manifest.binary_file} (HTTP ${binRes.status}).`);
    }
    const buffer = await binRes.arrayBuffer();

    const geometries = manifest.regions.map((region) => {
      const positions = new Float32Array(buffer, region.pos_byte_offset, region.pos_float_count);
      const indices = new Uint32Array(buffer, region.idx_byte_offset, region.idx_uint32_count);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geo.setIndex(new THREE.BufferAttribute(indices, 1));
      geo.computeVertexNormals();
      return geo;
    });

    return { manifest, geometries };
  })().catch((err) => {
    cachedAssetsPromise = null;
    throw err;
  });
  return cachedAssetsPromise;
}

function sequentialColorHex(value: number, maxVal: number): string {
  const t = Math.max(0, Math.min(1, value / maxVal));
  const c = COLOR_PAPER.clone().lerp(COLOR_SIGNAL, t);
  return `#${c.getHexString()}`;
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

function CameraController({
  preset,
  presetVersion,
  center,
}: {
  preset: CameraPreset;
  presetVersion: number;
  center: [number, number, number];
}) {
  const { camera } = useThree();
  const controlsRef = useRef<OrbitControlsImpl | null>(null);

  useEffect(() => {
    const [cx, cy, cz] = center;
    // Proper right-handed coordinates: +X = Right, +Y = Superior, -Z = Anterior.
    if (preset === "left") {
      camera.up.set(0, 1, 0);
      camera.position.set(cx - 225, cy, cz);
    } else if (preset === "right") {
      camera.up.set(0, 1, 0);
      camera.position.set(cx + 225, cy, cz);
    } else if (preset === "top") {
      camera.up.set(0, 0, -1); // anterior points upward on screen; left on left, right on right
      camera.position.set(cx, cy + 235, cz);
    } else {
      camera.up.set(0, 1, 0);
      camera.position.set(cx + 150, cy + 95, cz - 170);
    }
    camera.lookAt(cx, cy, cz);
    camera.updateProjectionMatrix();
    if (controlsRef.current) {
      controlsRef.current.target.set(cx, cy, cz);
      controlsRef.current.update();
    }
  }, [preset, presetVersion, center, camera]);

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping={false}
      enablePan={false}
      autoRotate={false}
      minDistance={65}
      maxDistance={460}
    />
  );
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
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [hoverPos, setHoverPos] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [preset, setPreset] = useState<CameraPreset>("reset");
  const [presetVersion, setPresetVersion] = useState(0);
  const [regionQuery, setRegionQuery] = useState("");
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    loadBrainAssets()
      .then((loaded) => {
        if (!active) return;
        // Verify exact 1-to-1 alignment between mesh manifest and live matrix columns
        if (loaded.manifest.n_regions !== regionNames.length) {
          throw new Error(
            `Region count mismatch: meshes=${loaded.manifest.n_regions}, matrix=${regionNames.length}.`
          );
        }
        for (let i = 0; i < regionNames.length; i++) {
          if (loaded.manifest.regions[i].name !== regionNames[i]) {
            throw new Error(
              `Region name mismatch at column ${i}: mesh='${loaded.manifest.regions[i].name}' vs matrix='${regionNames[i]}'.`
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

  const connectedSet = useMemo(() => new Set(topTen.map((t) => t.idx)), [topTen]);

  const filteredRegions = useMemo(() => {
    if (!assets) return [];
    const q = regionQuery.trim().toLowerCase();
    if (!q) return assets.manifest.regions;
    return assets.manifest.regions.filter(
      (r) =>
        r.name.toLowerCase().includes(q) ||
        r.hemisphere.toLowerCase().includes(q) ||
        r.aal_index.toLowerCase().includes(q)
    );
  }, [assets, regionQuery]);

  function triggerPreset(next: CameraPreset) {
    setPreset(next);
    setPresetVersion((v) => v + 1);
  }

  function handlePointerMove(e: ThreeEvent<PointerEvent>, idx: number) {
    e.stopPropagation();
    setHoveredIdx(idx);
    if (containerRef.current) {
      const rect = containerRef.current.getBoundingClientRect();
      setHoverPos({
        x: e.nativeEvent.clientX - rect.left,
        y: e.nativeEvent.clientY - rect.top,
      });
    }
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
    return <p className="text-graphite py-8">Loading 116 SPM12 AAL 3D region meshes...</p>;
  }

  const activeRegion = assets.manifest.regions[selectedRegion];
  const activeMeanChange = meanAbsDeltaByRegion ? meanAbsDeltaByRegion[selectedRegion] : null;
  const hoveredRegion = hoveredIdx !== null ? assets.manifest.regions[hoveredIdx] : null;
  const hoveredMeanChange = hoveredIdx !== null && meanAbsDeltaByRegion ? meanAbsDeltaByRegion[hoveredIdx] : null;

  return (
    <div className="flex flex-wrap items-start gap-6">
      {/* 3D canvas column */}
      <div className="flex flex-col gap-2 w-full lg:w-[580px] shrink-0">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            {(
              [
                { id: "left", label: "Left" },
                { id: "right", label: "Right" },
                { id: "top", label: "Top" },
                { id: "reset", label: "Reset" },
              ] as const
            ).map((btn) => (
              <button
                key={btn.id}
                type="button"
                onClick={() => triggerPreset(btn.id)}
                className={`rounded-[4px] border px-2.5 py-1 text-xs font-semibold cursor-pointer ${
                  preset === btn.id
                    ? "border-ink bg-ink text-paper"
                    : "border-stone bg-paper text-ink"
                }`}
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
            className="relative w-full h-[460px] border border-stone rounded-[4px] bg-paper overflow-hidden"
          >
            <Canvas
              dpr={[1, 2]}
              camera={{ fov: 38, near: 1, far: 1500 }}
              gl={{ antialias: true }}
              onPointerMissed={() => setHoveredIdx(null)}
            >
              <color attach="background" args={["#FFFCF2"]} />
              {/* Flat matte diffuse lighting — no glow, no specular shine */}
              <ambientLight intensity={0.68} color="#FFFFFF" />
              <directionalLight position={[180, 220, -140]} intensity={0.45} color="#FFFFFF" />
              <directionalLight position={[-180, -120, 180]} intensity={0.25} color="#FFFFFF" />

              <CameraController
                preset={preset}
                presetVersion={presetVersion}
                center={assets.manifest.center_three}
              />

              {/* 116 AAL region meshes */}
              {assets.manifest.regions.map((region, idx) => {
                const isSelected = idx === selectedRegion;
                const isConnected = connectedSet.has(idx);
                const isHovered = idx === hoveredIdx;

                let colorHex = "#CCC5B9";
                let opacity = 0.14;
                let transparent = true;
                let depthWrite = false;

                if (mode === "network") {
                  if (isSelected) {
                    colorHex = "#EB5E28";
                    opacity = 1.0;
                    transparent = false;
                    depthWrite = true;
                  } else if (isConnected) {
                    colorHex = "#403D39";
                    opacity = 0.92;
                    transparent = true;
                    depthWrite = true;
                  } else if (isHovered) {
                    colorHex = "#403D39";
                    opacity = 0.4;
                    transparent = true;
                    depthWrite = false;
                  }
                } else {
                  const val = meanAbsDeltaByRegion ? meanAbsDeltaByRegion[idx] : 0;
                  colorHex = sequentialColorHex(val, SIM_CHANGE_SCALE_MAX);
                  if (isSelected) {
                    opacity = 1.0;
                    transparent = false;
                    depthWrite = true;
                  } else if (isConnected) {
                    opacity = 0.92;
                    transparent = true;
                    depthWrite = true;
                  } else if (isHovered) {
                    opacity = 0.65;
                    transparent = true;
                    depthWrite = false;
                  } else {
                    opacity = 0.28;
                    transparent = true;
                    depthWrite = false;
                  }
                }

                return (
                  <group key={region.aal_index}>
                    <mesh
                      geometry={assets.geometries[idx]}
                      renderOrder={isSelected ? 3 : isConnected ? 2 : 1}
                      onPointerOver={(e) => handlePointerMove(e, idx)}
                      onPointerMove={(e) => handlePointerMove(e, idx)}
                      onPointerOut={() => setHoveredIdx((prev) => (prev === idx ? null : prev))}
                      onClick={(e) => {
                        e.stopPropagation();
                        onSelectRegion(idx);
                      }}
                    >
                      <meshLambertMaterial
                        color={colorHex}
                        emissive="#000000"
                        transparent={transparent}
                        opacity={opacity}
                        depthWrite={depthWrite}
                      />
                    </mesh>
                    {isSelected && (
                      <mesh geometry={assets.geometries[idx]} renderOrder={4}>
                        <meshBasicMaterial
                          color={COLOR_INK}
                          wireframe
                          transparent
                          opacity={0.22}
                          depthWrite={false}
                        />
                      </mesh>
                    )}
                  </group>
                );
              })}

              {/* Lines to the 10 strongest connected regions */}
              {topTen.map((conn) => {
                const start = assets.manifest.regions[selectedRegion].centroid_three;
                const end = assets.manifest.regions[conn.idx].centroid_three;
                const val = mode === "simulate" ? (conn.deltaR ?? 0) : conn.origR;
                const lineColor = val >= 0 ? "#EB5E28" : "#403D39";
                return (
                  <Line
                    key={`line-${selectedRegion}-${conn.idx}`}
                    points={[start, end]}
                    color={lineColor}
                    lineWidth={2}
                    transparent
                    opacity={0.95}
                  />
                );
              })}
            </Canvas>

            {hoveredRegion && (
              <div
                className="pointer-events-none absolute z-20 max-w-[240px] rounded-[4px] border border-ink bg-paper px-2 py-1.5 text-xs text-ink"
                style={{
                  boxShadow: "0 2px 6px rgba(37, 36, 34, 0.18)",
                  left: hoverPos.x > 330 ? undefined : `${Math.min(hoverPos.x + 12, 420)}px`,
                  right: hoverPos.x > 330 ? `${Math.max(580 - hoverPos.x + 12, 8)}px` : undefined,
                  top: hoverPos.y > 360 ? undefined : `${hoverPos.y + 12}px`,
                  bottom: hoverPos.y > 360 ? `${460 - hoverPos.y + 12}px` : undefined,
                }}
              >
                <div className="font-semibold break-words">{hoveredRegion.name}</div>
                <div className="text-graphite">
                  {hoveredRegion.hemisphere} · AAL {hoveredRegion.aal_index}
                </div>
                {mode === "simulate" && hoveredMeanChange !== null && (
                  <div className="mt-0.5 tabular-nums font-semibold">
                    Mean |Δr|: {hoveredMeanChange.toFixed(5)}
                  </div>
                )}
              </div>
            )}
          </div>
        </CanvasErrorBoundary>

        {/* Legend */}
        {mode === "network" ? (
          <div className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-graphite">
            <span>
              <span className="inline-block w-3 h-3 rounded-[2px] border border-ink align-middle mr-1.5 bg-signal" />
              Selected region
            </span>
            <span>
              <span className="inline-block w-3 h-3 rounded-[2px] border border-ink align-middle mr-1.5 bg-graphite" />
              10 strongest connected
            </span>
            <span>
              <span className="inline-block w-3 h-3 rounded-[2px] border border-stone align-middle mr-1.5 bg-stone" />
              Other regions (translucent)
            </span>
            <span>
              <span className="inline-block w-3 h-0.5 bg-signal align-middle mr-1.5" />
              Positive r
            </span>
            <span>
              <span className="inline-block w-3 h-0.5 bg-graphite align-middle mr-1.5" />
              Negative r
            </span>
          </div>
        ) : (
          <div className="flex flex-col gap-1">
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
            <div className="flex flex-wrap justify-between gap-2 text-xs text-graphite">
              <span>Mean |Δr| of region’s 115 connections (flat colour, no glow)</span>
              <span>
                Lines: <span className="inline-block w-3 h-0.5 bg-signal align-middle mr-1" />+Δr{" "}
                <span className="inline-block w-3 h-0.5 bg-graphite align-middle ml-2 mr-1" />−Δr
              </span>
            </div>
          </div>
        )}
      </div>

      {/* Details panel and searchable keyboard-accessible region list */}
      <div className="flex-1 min-w-[300px] flex flex-col gap-4">
        <div className="border border-stone rounded-[4px] p-3 flex flex-col gap-1">
          <div className="text-xs text-graphite">Selected region</div>
          <div className="text-base font-semibold text-ink break-words">{activeRegion.name}</div>
          <div className="text-xs text-graphite tabular-nums">
            Hemisphere: {activeRegion.hemisphere} · AAL index: {activeRegion.aal_index} · Matrix column:{" "}
            {activeRegion.column_index}
          </div>
          {mode === "simulate" && activeMeanChange !== null && (
            <div className="text-xs text-ink tabular-nums font-semibold mt-0.5">
              Mean absolute change of connections (|Δr|): {activeMeanChange.toFixed(5)}
            </div>
          )}
        </div>

        {/* 10 strongest connections */}
        <div className="flex flex-col gap-1.5">
          <h2 className="text-sm font-semibold text-ink">10 strongest connections (ranked by |Pearson r|)</h2>
          <div className="overflow-x-auto border border-stone rounded-[4px]">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-stone">
                  <th className="px-2.5 py-1.5 font-semibold text-ink">Region</th>
                  <th className="px-2.5 py-1.5 font-semibold text-ink">Hemisphere</th>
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
                  return (
                    <tr key={conn.idx} className="border-b border-stone last:border-b-0">
                      <td className="px-2.5 py-1 break-words">
                        <button
                          type="button"
                          onClick={() => onSelectRegion(conn.idx)}
                          className="text-left underline decoration-stone hover:decoration-ink text-ink cursor-pointer break-words"
                        >
                          {conn.name}
                        </button>
                      </td>
                      <td className="px-2.5 py-1 text-graphite">{target.hemisphere}</td>
                      {mode === "network" ? (
                        <td className="px-2.5 py-1 text-right tabular-nums text-ink">
                          {conn.origR >= 0 ? "+" : ""}
                          {conn.origR.toFixed(4)}
                        </td>
                      ) : (
                        <>
                          <td className="px-2.5 py-1 text-right tabular-nums text-ink">
                            {conn.origR >= 0 ? "+" : ""}
                            {conn.origR.toFixed(4)}
                          </td>
                          <td className="px-2.5 py-1 text-right tabular-nums text-ink">
                            {(conn.simR ?? 0) >= 0 ? "+" : ""}
                            {(conn.simR ?? 0).toFixed(4)}
                          </td>
                          <td className="px-2.5 py-1 text-right tabular-nums font-semibold text-ink">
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

        {/* Searchable keyboard-accessible region list (reaches inner regions) */}
        <div className="flex flex-col gap-1.5">
          <label htmlFor={`brain-region-search-${mode}`} className="text-xs font-semibold text-ink">
            Search regions ({filteredRegions.length} of {assets.manifest.n_regions})
          </label>
          <input
            id={`brain-region-search-${mode}`}
            type="text"
            value={regionQuery}
            onChange={(e) => setRegionQuery(e.target.value)}
            placeholder="e.g. Hippocampus, Left, 4101"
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
                      onClick={() => onSelectRegion(region.column_index)}
                      className={`w-full text-left px-2.5 py-1 text-xs flex items-center justify-between gap-2 cursor-pointer ${
                        active ? "bg-signal text-ink font-semibold" : "bg-paper text-ink hover:underline"
                      }`}
                    >
                      <span className="break-words">
                        {region.name} ({region.hemisphere})
                      </span>
                      <span className="tabular-nums shrink-0">{region.aal_index}</span>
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
