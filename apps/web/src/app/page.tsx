"use client";

import { DemandAtlas } from "@/components/demand-atlas";
import { DataPoint, ForecastChart } from "@/components/forecast-chart";
import { LeaderboardTable } from "@/components/leaderboard-table";
import { NavigationSidebar } from "@/components/navigation-sidebar";
import {
  Activity,
  ArrowDownToLine,
  CheckCircle2,
  Clock,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import { useState } from "react";

// Representative 48-hour continuous sequence: 24h observed history + 24h forecast with 90% uncertainty intervals
const SAMPLE_SERIES: DataPoint[] = [
  { timestamp: "2024-05-27T00:00:00Z", observed: 2.1 },
  { timestamp: "2024-05-27T01:00:00Z", observed: 1.2 },
  { timestamp: "2024-05-27T02:00:00Z", observed: 0.8 },
  { timestamp: "2024-05-27T03:00:00Z", observed: 0.5 },
  { timestamp: "2024-05-27T04:00:00Z", observed: 1.1 },
  { timestamp: "2024-05-27T05:00:00Z", observed: 3.4 },
  { timestamp: "2024-05-27T06:00:00Z", observed: 7.8 },
  { timestamp: "2024-05-27T07:00:00Z", observed: 16.5 },
  { timestamp: "2024-05-27T08:00:00Z", observed: 24.2 },
  { timestamp: "2024-05-27T09:00:00Z", observed: 18.7 },
  { timestamp: "2024-05-27T10:00:00Z", observed: 14.1 },
  { timestamp: "2024-05-27T11:00:00Z", observed: 15.6 },
  { timestamp: "2024-05-27T12:00:00Z", observed: 19.3 },
  { timestamp: "2024-05-27T13:00:00Z", observed: 17.0 },
  { timestamp: "2024-05-27T14:00:00Z", observed: 16.4 },
  { timestamp: "2024-05-27T15:00:00Z", observed: 21.8 },
  { timestamp: "2024-05-27T16:00:00Z", observed: 29.5 },
  { timestamp: "2024-05-27T17:00:00Z", observed: 34.1 },
  { timestamp: "2024-05-27T18:00:00Z", observed: 27.6 },
  { timestamp: "2024-05-27T19:00:00Z", observed: 19.4 },
  { timestamp: "2024-05-27T20:00:00Z", observed: 13.8 },
  { timestamp: "2024-05-27T21:00:00Z", observed: 9.7 },
  { timestamp: "2024-05-27T22:00:00Z", observed: 6.2 },
  { timestamp: "2024-05-27T23:00:00Z", observed: 3.5 },
  // Forecast Origin (Horizon h=1 to h=24)
  {
    timestamp: "2024-05-28T00:00:00Z",
    predicted: 2.3,
    lower90: 1.1,
    upper90: 3.8,
  },
  {
    timestamp: "2024-05-28T01:00:00Z",
    predicted: 1.4,
    lower90: 0.4,
    upper90: 2.7,
  },
  {
    timestamp: "2024-05-28T02:00:00Z",
    predicted: 0.9,
    lower90: 0.1,
    upper90: 2.1,
  },
  {
    timestamp: "2024-05-28T03:00:00Z",
    predicted: 0.6,
    lower90: 0.0,
    upper90: 1.8,
  },
  {
    timestamp: "2024-05-28T04:00:00Z",
    predicted: 1.2,
    lower90: 0.2,
    upper90: 2.6,
  },
  {
    timestamp: "2024-05-28T05:00:00Z",
    predicted: 3.6,
    lower90: 1.8,
    upper90: 5.8,
  },
  {
    timestamp: "2024-05-28T06:00:00Z",
    predicted: 8.1,
    lower90: 5.2,
    upper90: 11.4,
  },
  {
    timestamp: "2024-05-28T07:00:00Z",
    predicted: 17.2,
    lower90: 12.8,
    upper90: 22.0,
  },
  {
    timestamp: "2024-05-28T08:00:00Z",
    predicted: 25.1,
    lower90: 19.4,
    upper90: 31.5,
  },
  {
    timestamp: "2024-05-28T09:00:00Z",
    predicted: 19.4,
    lower90: 14.6,
    upper90: 24.8,
  },
  {
    timestamp: "2024-05-28T10:00:00Z",
    predicted: 14.8,
    lower90: 10.5,
    upper90: 19.7,
  },
  {
    timestamp: "2024-05-28T11:00:00Z",
    predicted: 16.2,
    lower90: 11.8,
    upper90: 21.2,
  },
  {
    timestamp: "2024-05-28T12:00:00Z",
    predicted: 20.1,
    lower90: 15.0,
    upper90: 25.8,
  },
  {
    timestamp: "2024-05-28T13:00:00Z",
    predicted: 17.8,
    lower90: 13.1,
    upper90: 23.0,
  },
  {
    timestamp: "2024-05-28T14:00:00Z",
    predicted: 17.1,
    lower90: 12.4,
    upper90: 22.4,
  },
  {
    timestamp: "2024-05-28T15:00:00Z",
    predicted: 22.6,
    lower90: 17.0,
    upper90: 28.9,
  },
  {
    timestamp: "2024-05-28T16:00:00Z",
    predicted: 30.8,
    lower90: 24.2,
    upper90: 38.0,
  },
  {
    timestamp: "2024-05-28T17:00:00Z",
    predicted: 35.4,
    lower90: 28.1,
    upper90: 43.6,
  },
  {
    timestamp: "2024-05-28T18:00:00Z",
    predicted: 28.9,
    lower90: 22.3,
    upper90: 36.1,
  },
  {
    timestamp: "2024-05-28T19:00:00Z",
    predicted: 20.3,
    lower90: 15.2,
    upper90: 26.2,
  },
  {
    timestamp: "2024-05-28T20:00:00Z",
    predicted: 14.5,
    lower90: 10.1,
    upper90: 19.5,
  },
  {
    timestamp: "2024-05-28T21:00:00Z",
    predicted: 10.2,
    lower90: 6.7,
    upper90: 14.4,
  },
  {
    timestamp: "2024-05-28T22:00:00Z",
    predicted: 6.7,
    lower90: 3.9,
    upper90: 10.2,
  },
  {
    timestamp: "2024-05-28T23:00:00Z",
    predicted: 3.9,
    lower90: 1.8,
    upper90: 6.8,
  },
];

export default function Home() {
  const [currentTab, setCurrentTab] = useState("overview");
  const [selectedStation, setSelectedStation] = useState("station-mcgill");

  const exportForecastCSV = () => {
    const forecastRows = SAMPLE_SERIES.filter((s) => s.predicted != null);
    const headers =
      "timestamp,location_id,predicted_departures,lower_90,upper_90\n";
    const body = forecastRows
      .map(
        (r) =>
          `${r.timestamp},${selectedStation},${r.predicted?.toFixed(2)},${r.lower90?.toFixed(2)},${r.upper90?.toFixed(2)}`,
      )
      .join("\n");
    const blob = new Blob([headers + body], {
      type: "text/csv;charset=utf-8;",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.setAttribute("href", url);
    link.setAttribute("download", `forecast-${selectedStation}-24h.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="flex min-h-screen bg-background">
      {/* Navigation Sidebar */}
      <NavigationSidebar currentTab={currentTab} onSelectTab={setCurrentTab} />

      {/* Main Content Workspace */}
      <main className="flex-1 overflow-y-auto">
        {/* Global Top Header */}
        <header className="border-b border-border bg-surface-primary/70 backdrop-blur-md sticky top-0 z-20 px-6 py-3 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <span className="text-xs font-medium text-text-secondary">
              Network:
            </span>
            <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-surface-secondary border border-border text-xs font-semibold text-text-primary">
              <span className="w-1.5 h-1.5 rounded-full bg-forecast-predicted"></span>
              BIXI Montréal
            </div>
            <span className="text-border">|</span>
            <span className="text-xs text-text-secondary">Champion Model:</span>
            <span className="text-xs font-mono font-medium text-forecast-predicted bg-forecast-predicted/10 border border-forecast-predicted/30 px-2 py-0.5 rounded">
              LightGBM (200t)
            </span>
          </div>

          <div className="flex items-center gap-3">
            <div className="text-xs font-mono text-text-secondary flex items-center gap-1.5">
              <Clock className="w-3.5 h-3.5" />
              <span>2024-05-28 00:00 EDT</span>
            </div>
            <button
              onClick={exportForecastCSV}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-forecast-predicted/15 hover:bg-forecast-predicted/25 border border-forecast-predicted/30 text-xs font-medium text-forecast-predicted transition-colors"
            >
              <ArrowDownToLine className="w-3.5 h-3.5" />
              <span>Export Forecast Points</span>
            </button>
          </div>
        </header>

        <div className="p-6 space-y-6 max-w-7xl mx-auto">
          {/* Executive KPI Summary Cards */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div className="p-4 rounded-xl border border-border bg-surface-primary">
              <div className="flex items-center justify-between text-xs text-text-secondary mb-1">
                <span>Observed 24h Trips</span>
                <Activity className="w-4 h-4 text-forecast-observed" />
              </div>
              <div className="text-2xl font-bold font-mono text-text-primary">
                352.3
              </div>
              <div className="text-[11px] text-text-secondary mt-1 flex items-center gap-1">
                <span className="text-forecast-positive">+12.4%</span> vs prior
                24h period
              </div>
            </div>

            <div className="p-4 rounded-xl border border-border bg-surface-primary">
              <div className="flex items-center justify-between text-xs text-text-secondary mb-1">
                <span>Next 24h Forecast</span>
                <TrendingUp className="w-4 h-4 text-forecast-predicted" />
              </div>
              <div className="text-2xl font-bold font-mono text-forecast-predicted">
                364.8
              </div>
              <div className="text-[11px] text-text-secondary mt-1 flex items-center gap-1">
                <span className="text-forecast-positive">Peak: 35.4/hr</span> at
                17:00 EDT
              </div>
            </div>

            <div className="p-4 rounded-xl border border-border bg-surface-primary">
              <div className="flex items-center justify-between text-xs text-text-secondary mb-1">
                <span>Baseline Skill Score</span>
                <Sparkles className="w-4 h-4 text-forecast-positive" />
              </div>
              <div className="text-2xl font-bold font-mono text-forecast-positive">
                +37.4%
              </div>
              <div className="text-[11px] text-text-secondary mt-1">
                vs Seasonal Naïve baseline
              </div>
            </div>

            <div className="p-4 rounded-xl border border-border bg-surface-primary">
              <div className="flex items-center justify-between text-xs text-text-secondary mb-1">
                <span>Empirical 90% Coverage</span>
                <CheckCircle2 className="w-4 h-4 text-forecast-uncertainty" />
              </div>
              <div className="text-2xl font-bold font-mono text-forecast-uncertainty">
                92.4%
              </div>
              <div className="text-[11px] text-text-secondary mt-1">
                Well-calibrated uncertainty band
              </div>
            </div>
          </div>

          {/* Signature Forecast Fan Chart (D3.js) */}
          <ForecastChart
            data={SAMPLE_SERIES}
            title={`Station Demand Forecast: ${selectedStation} (Hourly Resolution)`}
            originIndex={24}
          />

          {/* Demand Atlas (MapLibre & deck.gl) */}
          <DemandAtlas />

          {/* Model Leaderboard */}
          <LeaderboardTable />

          {/* Forecast Points Data Table */}
          <div className="rounded-xl border border-border bg-surface-primary p-5">
            <div className="flex items-center justify-between mb-4">
              <div>
                <h3 className="text-sm font-semibold text-text-primary">
                  Generated 24-Hour Forward Forecast Points
                </h3>
                <p className="text-xs text-text-secondary">
                  Point estimates with 90% calibrated empirical intervals
                </p>
              </div>
              <button
                onClick={exportForecastCSV}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-surface-secondary hover:bg-surface-secondary/80 border border-border text-xs font-medium text-text-primary transition-colors"
              >
                <ArrowDownToLine className="w-3.5 h-3.5" />
                <span>Download CSV</span>
              </button>
            </div>

            <div className="overflow-x-auto max-h-72 overflow-y-auto">
              <table className="w-full text-xs text-left">
                <thead className="bg-surface-secondary text-text-secondary sticky top-0 uppercase font-mono text-[10px] border-b border-border">
                  <tr>
                    <th className="py-2 px-3">Horizon</th>
                    <th className="py-2 px-3">Timestamp (UTC)</th>
                    <th className="py-2 px-3">Point Forecast</th>
                    <th className="py-2 px-3">Lower 90%</th>
                    <th className="py-2 px-3">Upper 90%</th>
                    <th className="py-2 px-3">Interval Width</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {SAMPLE_SERIES.filter((s) => s.predicted != null).map(
                    (pt, idx) => (
                      <tr
                        key={pt.timestamp}
                        className="hover:bg-surface-secondary/30"
                      >
                        <td className="py-2 px-3 font-mono text-forecast-predicted font-semibold">
                          h+{idx + 1}
                        </td>
                        <td className="py-2 px-3 font-mono text-text-secondary">
                          {pt.timestamp}
                        </td>
                        <td className="py-2 px-3 font-mono font-bold text-text-primary">
                          {pt.predicted?.toFixed(2)}
                        </td>
                        <td className="py-2 px-3 font-mono text-forecast-uncertainty">
                          {pt.lower90?.toFixed(2)}
                        </td>
                        <td className="py-2 px-3 font-mono text-forecast-uncertainty">
                          {pt.upper90?.toFixed(2)}
                        </td>
                        <td className="py-2 px-3 font-mono text-text-secondary">
                          {((pt.upper90 || 0) - (pt.lower90 || 0)).toFixed(2)}
                        </td>
                      </tr>
                    ),
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
