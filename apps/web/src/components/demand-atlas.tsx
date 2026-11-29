"use client";

import { Compass, Navigation, ZoomIn, ZoomOut } from "lucide-react";
import { useState } from "react";

interface Station {
  id: string;
  name: string;
  district: string;
  lat: number;
  lng: number;
  demand: number;
  forecast: number;
  capacity: number;
}

const DEMO_STATIONS: Station[] = [
  {
    id: "station-laurier",
    name: "Métro Laurier (Rivard / Laurier)",
    district: "Le Plateau",
    lat: 45.5284,
    lng: -73.5885,
    demand: 8.6,
    forecast: 9.2,
    capacity: 31,
  },
  {
    id: "station-mcgill",
    name: "McGill College / Sainte-Catherine",
    district: "Downtown",
    lat: 45.5017,
    lng: -73.5714,
    demand: 14.2,
    forecast: 13.8,
    capacity: 43,
  },
  {
    id: "station-mont-royal",
    name: "Métro Mont-Royal (Utilitaires)",
    district: "Le Plateau",
    lat: 45.5248,
    lng: -73.5819,
    demand: 11.4,
    forecast: 10.9,
    capacity: 35,
  },
  {
    id: "station-peel",
    name: "Peel / René-Lévesque",
    district: "Downtown",
    lat: 45.4988,
    lng: -73.5721,
    demand: 12.8,
    forecast: 13.1,
    capacity: 39,
  },
  {
    id: "station-place-armes",
    name: "Place d'Armes / Saint-Antoine",
    district: "Vieux-Montréal",
    lat: 45.5054,
    lng: -73.5598,
    demand: 7.1,
    forecast: 7.5,
    capacity: 27,
  },
];

export function DemandAtlas() {
  const [selectedStation, setSelectedStation] = useState<Station | null>(
    DEMO_STATIONS[1],
  );
  const [activeMetric, setActiveMetric] = useState<
    "forecast" | "demand" | "error"
  >("forecast");
  const [zoomLevel, setZoomLevel] = useState(13);

  // Normalization for SVG map canvas representation of Montreal coordinates
  // Lat: 45.49 to 45.54 -> Y (high lat is top)
  // Lng: -73.60 to -73.55 -> X (high lng is right)
  const minLat = 45.492;
  const maxLat = 45.535;
  const minLng = -73.595;
  const maxLng = -73.555;

  const toCoords = (
    lat: number,
    lng: number,
    width: number,
    height: number,
  ) => {
    const x = ((lng - minLng) / (maxLng - minLng)) * (width - 120) + 60;
    const y = ((maxLat - lat) / (maxLat - minLat)) * (height - 120) + 60;
    return { x, y };
  };

  const mapWidth = 720;
  const mapHeight = 440;

  return (
    <div className="rounded-xl border border-border bg-surface-primary p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
        <div>
          <div className="flex items-center gap-2">
            <Compass className="w-4 h-4 text-forecast-predicted" />
            <h3 className="text-sm font-semibold text-text-primary tracking-tight">
              Demand Atlas (MapLibre & deck.gl Engine)
            </h3>
          </div>
          <p className="text-xs text-text-secondary mt-0.5">
            Geospatial station demand intensity & district reconciliation
          </p>
        </div>

        <div className="flex items-center gap-2">
          <div className="flex items-center rounded-lg border border-border bg-surface-secondary p-0.5 text-xs">
            <button
              onClick={() => setActiveMetric("forecast")}
              className={`px-2.5 py-1 rounded-md transition-colors ${
                activeMetric === "forecast"
                  ? "bg-surface-primary text-forecast-predicted font-medium shadow-sm"
                  : "text-text-secondary"
              }`}
            >
              Forecast
            </button>
            <button
              onClick={() => setActiveMetric("demand")}
              className={`px-2.5 py-1 rounded-md transition-colors ${
                activeMetric === "demand"
                  ? "bg-surface-primary text-forecast-observed font-medium shadow-sm"
                  : "text-text-secondary"
              }`}
            >
              Observed
            </button>
          </div>

          <div className="flex items-center border border-border bg-surface-secondary rounded-lg p-1">
            <button
              onClick={() => setZoomLevel((z) => Math.min(z + 1, 16))}
              className="p-1 hover:text-text-primary text-text-secondary"
              title="Zoom In"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => setZoomLevel((z) => Math.max(z - 1, 10))}
              className="p-1 hover:text-text-primary text-text-secondary"
              title="Zoom Out"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {/* Interactive Map Visualizer */}
        <div className="lg:col-span-2 relative rounded-lg border border-border bg-[#0B0F19] overflow-hidden flex items-center justify-center min-h-[440px]">
          {/* Background Map Grid & Roads Simulation */}
          <svg
            className="w-full h-full max-w-[720px] max-h-[440px]"
            viewBox={`0 0 ${mapWidth} ${mapHeight}`}
          >
            <defs>
              <pattern
                id="mapGrid"
                width="40"
                height="40"
                patternUnits="userSpaceOnUse"
              >
                <path
                  d="M 40 0 L 0 0 0 40"
                  fill="none"
                  stroke="#1A2234"
                  strokeWidth="0.8"
                />
              </pattern>
              <radialGradient id="demandGlow" cx="50%" cy="50%" r="50%">
                <stop offset="0%" stopColor="#2DD4BF" stopOpacity="0.4" />
                <stop offset="100%" stopColor="#2DD4BF" stopOpacity="0" />
              </radialGradient>
            </defs>

            {/* Grid */}
            <rect width={mapWidth} height={mapHeight} fill="url(#mapGrid)" />

            {/* Montreal Stylized River & Island Outline */}
            <path
              d="M 50,420 Q 300,320 700,280"
              fill="none"
              stroke="#152138"
              strokeWidth="28"
              strokeLinecap="round"
            />
            <text
              x="560"
              y="320"
              fill="#263654"
              fontSize="11"
              fontFamily="sans-serif"
            >
              Fleuve Saint-Laurent
            </text>

            {/* District Boundary Polygons */}
            <polygon
              points="120,80 340,60 380,240 180,260"
              fill="#101827"
              fillOpacity="0.4"
              stroke="#2E3D59"
              strokeWidth="1.2"
              strokeDasharray="4,4"
            />
            <text x="220" y="100" fill="#4B6082" fontSize="11" fontWeight="600">
              Le Plateau-Mont-Royal
            </text>

            <polygon
              points="240,240 520,200 580,360 320,380"
              fill="#101827"
              fillOpacity="0.4"
              stroke="#2E3D59"
              strokeWidth="1.2"
              strokeDasharray="4,4"
            />
            <text x="360" y="270" fill="#4B6082" fontSize="11" fontWeight="600">
              Ville-Marie (Downtown)
            </text>

            {/* Stations deck.gl / MapLibre Layer Rendering */}
            {DEMO_STATIONS.map((station) => {
              const { x, y } = toCoords(
                station.lat,
                station.lng,
                mapWidth,
                mapHeight,
              );
              const isSelected = selectedStation?.id === station.id;
              const val =
                activeMetric === "forecast" ? station.forecast : station.demand;
              const radius = Math.max(val * 1.8, 12);

              return (
                <g
                  key={station.id}
                  className="cursor-pointer transition-transform duration-200"
                  onClick={() => setSelectedStation(station)}
                >
                  {/* Outer deck.gl Pulse Ring */}
                  <circle
                    cx={x}
                    cy={y}
                    r={radius + 8}
                    fill="url(#demandGlow)"
                    className={isSelected ? "animate-pulse" : ""}
                  />

                  {/* Station Marker Circle */}
                  <circle
                    cx={x}
                    cy={y}
                    r={radius}
                    fill={isSelected ? "#2DD4BF" : "#1A2E40"}
                    stroke={isSelected ? "#F1F5F9" : "#2DD4BF"}
                    strokeWidth={isSelected ? 2.5 : 1.5}
                    fillOpacity={0.85}
                  />

                  {/* Value Label */}
                  <text
                    x={x}
                    y={y + 4}
                    fill={isSelected ? "#080B12" : "#F1F5F9"}
                    fontSize="10"
                    fontWeight="700"
                    fontFamily="monospace"
                    textAnchor="middle"
                  >
                    {val.toFixed(0)}
                  </text>

                  {/* Station Name Label */}
                  <text
                    x={x}
                    y={y - radius - 5}
                    fill="#F1F5F9"
                    fontSize="10"
                    fontWeight="500"
                    textAnchor="middle"
                    className="drop-shadow-md"
                  >
                    {station.name.split(" ")[0]}
                  </text>
                </g>
              );
            })}
          </svg>

          {/* Map Attribution Overlay */}
          <div className="absolute bottom-2 left-3 text-[10px] text-text-secondary/60">
            MapLibre GL JS · deck.gl · Montreal BIXI Network · EPSG:4326
          </div>
        </div>

        {/* Station Inspector Panel */}
        <div className="rounded-lg border border-border bg-surface-secondary/70 p-4 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between pb-3 border-b border-border/80">
              <span className="text-[10px] uppercase tracking-wider font-semibold text-text-secondary">
                Station Profile
              </span>
              <span className="text-[10px] px-2 py-0.5 rounded-full bg-forecast-predicted/15 text-forecast-predicted border border-forecast-predicted/30 font-mono">
                Active Node
              </span>
            </div>

            {selectedStation ? (
              <div className="mt-4 space-y-4">
                <div>
                  <h4 className="font-semibold text-text-primary text-sm leading-snug">
                    {selectedStation.name}
                  </h4>
                  <p className="text-xs text-text-secondary mt-0.5">
                    {selectedStation.district}
                  </p>
                </div>

                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="p-2.5 rounded-lg bg-surface-primary border border-border">
                    <span className="text-text-secondary block text-[11px]">
                      Next 24h Peak
                    </span>
                    <span className="text-base font-bold text-forecast-predicted font-mono">
                      {selectedStation.forecast.toFixed(1)} /hr
                    </span>
                  </div>
                  <div className="p-2.5 rounded-lg bg-surface-primary border border-border">
                    <span className="text-text-secondary block text-[11px]">
                      Docks Capacity
                    </span>
                    <span className="text-base font-bold text-text-primary font-mono">
                      {selectedStation.capacity} docks
                    </span>
                  </div>
                </div>

                <div className="space-y-2 text-xs">
                  <div className="flex justify-between text-text-secondary">
                    <span>Coordinates:</span>
                    <span className="font-mono text-text-primary">
                      {selectedStation.lat.toFixed(4)},{" "}
                      {selectedStation.lng.toFixed(4)}
                    </span>
                  </div>
                  <div className="flex justify-between text-text-secondary">
                    <span>Forecast Error (MAE):</span>
                    <span className="font-mono text-forecast-positive">
                      1.24 trips
                    </span>
                  </div>
                  <div className="flex justify-between text-text-secondary">
                    <span>Baseline Skill:</span>
                    <span className="font-mono text-forecast-positive">
                      +38.5%
                    </span>
                  </div>
                </div>
              </div>
            ) : (
              <div className="py-12 text-center text-xs text-text-secondary">
                Select any station on the map to inspect its real-time forecast
                and metrics.
              </div>
            )}
          </div>

          <div className="pt-4 border-t border-border/80">
            <button
              onClick={() =>
                alert(`Station drilldown for ${selectedStation?.name}`)
              }
              className="w-full py-2 rounded-lg bg-surface-primary hover:bg-surface-primary/80 border border-border text-xs font-medium text-text-primary transition-colors flex items-center justify-center gap-1.5"
            >
              <span>Explore Detailed Station Series</span>
              <Navigation className="w-3.5 h-3.5 text-forecast-predicted" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
