"use client";

import {
  Activity,
  BarChart3,
  Compass,
  Cpu,
  Database,
  GitBranch,
  Layers,
  LineChart,
  MapPin,
  PieChart,
  Radio,
  Sliders,
  Sun,
  TrendingUp,
} from "lucide-react";

interface NavProps {
  currentTab: string;
  onSelectTab: (tab: string) => void;
}

export function NavigationSidebar({ currentTab, onSelectTab }: NavProps) {
  const sections = [
    {
      group: "Core Platform",
      items: [
        { id: "overview", label: "Overview", icon: Activity },
        { id: "atlas", label: "Demand Atlas", icon: Compass },
        { id: "explorer", label: "Forecast Explorer", icon: LineChart },
        { id: "stations", label: "Station Intelligence", icon: MapPin },
        { id: "districts", label: "District Intelligence", icon: Layers },
        { id: "weather", label: "Weather Lab", icon: Sun },
        { id: "scenarios", label: "Scenario Studio", icon: Sliders },
      ],
    },
    {
      group: "Scientific Research",
      items: [
        { id: "leaderboard", label: "Model Leaderboard", icon: TrendingUp },
        { id: "backtests", label: "Backtesting Lab", icon: BarChart3 },
        { id: "uncertainty", label: "Forecast Uncertainty", icon: PieChart },
        { id: "features", label: "Feature Intelligence", icon: Cpu },
      ],
    },
    {
      group: "MLOps & Pipeline",
      items: [
        { id: "registry", label: "Model Registry", icon: GitBranch },
        { id: "monitoring", label: "Monitoring & Drift", icon: Radio },
        { id: "data-quality", label: "Data Quality & Lineage", icon: Database },
      ],
    },
  ];

  return (
    <aside className="w-64 border-r border-border bg-surface-primary flex flex-col h-screen sticky top-0 overflow-y-auto">
      <div className="p-4 border-b border-border flex items-center gap-3">
        <div className="w-8 h-8 rounded-lg bg-forecast-predicted/20 border border-forecast-predicted/40 flex items-center justify-center text-forecast-predicted font-bold text-sm">
          BF
        </div>
        <div>
          <h1 className="font-semibold text-sm tracking-tight text-text-primary">
            Bikesharing Demand
          </h1>
          <p className="text-xs text-text-secondary">
            Urban Mobility Intelligence
          </p>
        </div>
      </div>

      <nav className="p-3 space-y-6 flex-1">
        {sections.map((sec) => (
          <div key={sec.group}>
            <div className="px-3 mb-2 text-[10px] font-semibold uppercase tracking-wider text-text-secondary/70">
              {sec.group}
            </div>
            <div className="space-y-0.5">
              {sec.items.map((item) => {
                const Icon = item.icon;
                const active = currentTab === item.id;
                return (
                  <button
                    key={item.id}
                    onClick={() => onSelectTab(item.id)}
                    className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-md text-xs font-medium transition-colors ${
                      active
                        ? "bg-surface-secondary text-forecast-predicted border border-border"
                        : "text-text-secondary hover:text-text-primary hover:bg-surface-secondary/50"
                    }`}
                  >
                    <Icon
                      className={`w-4 h-4 ${active ? "text-forecast-predicted" : "text-text-secondary"}`}
                    />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      <div className="p-3 border-t border-border bg-surface-primary/50 text-[11px] text-text-secondary flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-forecast-positive animate-pulse"></span>
          <span>Engine Online (v1.0.0)</span>
        </div>
        <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-surface-secondary border border-border">
          Rust+Go+Py
        </span>
      </div>
    </aside>
  );
}
