"use client";

import { ArrowUpDown, Award, ShieldCheck } from "lucide-react";
import { useState } from "react";

interface ModelRank {
  rank: number;
  model: string;
  family: "Machine Learning" | "Statistical Baseline";
  mae: number;
  rmse: number;
  wape: number;
  skillPct: number;
  coverage90: number;
  status: "Champion" | "Challenger" | "Baseline" | "Candidate";
}

const DEFAULT_MODELS: ModelRank[] = [
  {
    rank: 1,
    model: "LightGBM Regressor (200 trees)",
    family: "Machine Learning",
    mae: 1.28,
    rmse: 1.84,
    wape: 0.142,
    skillPct: 37.4,
    coverage90: 92.4,
    status: "Champion",
  },
  {
    rank: 2,
    model: "CatBoost Regressor (depth 6)",
    family: "Machine Learning",
    mae: 1.34,
    rmse: 1.91,
    wape: 0.148,
    skillPct: 34.6,
    coverage90: 91.8,
    status: "Challenger",
  },
  {
    rank: 3,
    model: "XGBoost Regressor (hist)",
    family: "Machine Learning",
    mae: 1.36,
    rmse: 1.94,
    wape: 0.151,
    skillPct: 33.2,
    coverage90: 91.2,
    status: "Challenger",
  },
  {
    rank: 4,
    model: "Regularized Ridge Linear",
    family: "Machine Learning",
    mae: 1.62,
    rmse: 2.21,
    wape: 0.179,
    skillPct: 20.8,
    coverage90: 89.1,
    status: "Candidate",
  },
  {
    rank: 5,
    model: "Holt-Winters Additive",
    family: "Statistical Baseline",
    mae: 1.89,
    rmse: 2.52,
    wape: 0.209,
    skillPct: 7.6,
    coverage90: 88.5,
    status: "Baseline",
  },
  {
    rank: 6,
    model: "Seasonal Naïve (24h period)",
    family: "Statistical Baseline",
    mae: 2.05,
    rmse: 2.78,
    wape: 0.226,
    skillPct: 0.0,
    coverage90: 87.0,
    status: "Baseline",
  },
  {
    rank: 7,
    model: "Historical Mean",
    family: "Statistical Baseline",
    mae: 3.42,
    rmse: 4.12,
    wape: 0.378,
    skillPct: -66.8,
    coverage90: 74.2,
    status: "Baseline",
  },
];

export function LeaderboardTable() {
  const [models, setModels] = useState<ModelRank[]>(DEFAULT_MODELS);
  const [sortField, setSortField] = useState<keyof ModelRank>("mae");
  const [sortAsc, setSortAsc] = useState(true);

  const handleSort = (field: keyof ModelRank) => {
    if (sortField === field) {
      setSortAsc(!sortAsc);
    } else {
      setSortField(field);
      setSortAsc(true);
    }
    const sorted = [...models].sort((a, b) => {
      const vA = a[field];
      const vB = b[field];
      if (typeof vA === "number" && typeof vB === "number") {
        return sortAsc ? vB - vA : vA - vB;
      }
      return 0;
    });
    setModels(sorted);
  };

  return (
    <div className="rounded-xl border border-border bg-surface-primary p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
        <div>
          <div className="flex items-center gap-2">
            <Award className="w-4 h-4 text-forecast-warning" />
            <h3 className="text-sm font-semibold text-text-primary tracking-tight">
              Model Evaluation Leaderboard
            </h3>
          </div>
          <p className="text-xs text-text-secondary mt-0.5">
            Strict 5-fold expanding rolling-origin evaluation on identical test
            cohorts
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs text-text-secondary">
          <span className="flex items-center gap-1 font-mono text-[11px] px-2 py-0.5 rounded bg-surface-secondary border border-border">
            <ShieldCheck className="w-3.5 h-3.5 text-forecast-positive" />
            Zero Leakage Verified
          </span>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-xs text-left">
          <thead className="bg-surface-secondary/80 text-text-secondary border-y border-border uppercase font-mono text-[10px]">
            <tr>
              <th className="py-2.5 px-3">Rank</th>
              <th className="py-2.5 px-3">Model & Specification</th>
              <th
                className="py-2.5 px-3 cursor-pointer"
                onClick={() => handleSort("mae")}
              >
                <div className="flex items-center gap-1">
                  <span>MAE</span>
                  <ArrowUpDown className="w-3 h-3" />
                </div>
              </th>
              <th
                className="py-2.5 px-3 cursor-pointer"
                onClick={() => handleSort("rmse")}
              >
                <div className="flex items-center gap-1">
                  <span>RMSE</span>
                  <ArrowUpDown className="w-3 h-3" />
                </div>
              </th>
              <th
                className="py-2.5 px-3 cursor-pointer"
                onClick={() => handleSort("wape")}
              >
                <div className="flex items-center gap-1">
                  <span>WAPE</span>
                  <ArrowUpDown className="w-3 h-3" />
                </div>
              </th>
              <th
                className="py-2.5 px-3 cursor-pointer"
                onClick={() => handleSort("skillPct")}
              >
                <div className="flex items-center gap-1">
                  <span>Baseline Skill</span>
                  <ArrowUpDown className="w-3 h-3" />
                </div>
              </th>
              <th className="py-2.5 px-3">90% Coverage</th>
              <th className="py-2.5 px-3">Lifecycle</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-border/60">
            {models.map((m, idx) => (
              <tr
                key={m.model}
                className="hover:bg-surface-secondary/40 transition-colors"
              >
                <td className="py-2.5 px-3 font-mono text-text-secondary">
                  #{idx + 1}
                </td>
                <td className="py-2.5 px-3">
                  <div className="font-medium text-text-primary">{m.model}</div>
                  <div className="text-[10px] text-text-secondary">
                    {m.family}
                  </div>
                </td>
                <td className="py-2.5 px-3 font-mono font-semibold text-text-primary">
                  {m.mae.toFixed(2)}
                </td>
                <td className="py-2.5 px-3 font-mono text-text-secondary">
                  {m.rmse.toFixed(2)}
                </td>
                <td className="py-2.5 px-3 font-mono text-text-secondary">
                  {(m.wape * 100).toFixed(1)}%
                </td>
                <td className="py-2.5 px-3 font-mono font-semibold">
                  <span
                    className={
                      m.skillPct > 0
                        ? "text-forecast-positive"
                        : m.skillPct < 0
                          ? "text-forecast-negative"
                          : "text-text-secondary"
                    }
                  >
                    {m.skillPct > 0
                      ? `+${m.skillPct.toFixed(1)}%`
                      : `${m.skillPct.toFixed(1)}%`}
                  </span>
                </td>
                <td className="py-2.5 px-3 font-mono text-text-secondary">
                  {m.coverage90.toFixed(1)}%
                </td>
                <td className="py-2.5 px-3">
                  <span
                    className={`inline-block px-2 py-0.5 rounded-full text-[10px] font-medium border ${
                      m.status === "Champion"
                        ? "bg-forecast-predicted/15 text-forecast-predicted border-forecast-predicted/30"
                        : m.status === "Challenger"
                          ? "bg-forecast-positive/15 text-forecast-positive border-forecast-positive/30"
                          : "bg-surface-secondary text-text-secondary border-border"
                    }`}
                  >
                    {m.status}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
