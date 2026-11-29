"use client";

import * as d3 from "d3";
import { useEffect, useRef, useState } from "react";

export interface DataPoint {
  timestamp: string;
  observed?: number | null;
  predicted?: number | null;
  lower90?: number | null;
  upper90?: number | null;
}

interface ForecastChartProps {
  data: DataPoint[];
  title?: string;
  originIndex?: number;
}

export function ForecastChart({
  data,
  title = "Demand Forecast & Uncertainty Intervals",
  originIndex,
}: ForecastChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [tooltip, setTooltip] = useState<{
    x: number;
    y: number;
    point: DataPoint;
  } | null>(null);

  useEffect(() => {
    if (!containerRef.current || !data || data.length === 0) return;

    const container = containerRef.current;
    d3.select(container).selectAll("*").remove();

    const width = container.clientWidth || 800;
    const height = 360;
    const margin = { top: 24, right: 32, bottom: 40, left: 48 };

    const svg = d3
      .select(container)
      .append("svg")
      .attr("width", width)
      .attr("height", height)
      .attr("class", "overflow-visible font-sans");

    // Parse dates
    const parsedData = data.map((d, i) => ({
      ...d,
      date: new Date(d.timestamp),
      index: i,
    }));

    // Scales
    const xExtent = d3.extent(parsedData, (d) => d.date) as [Date, Date];
    const xScale = d3
      .scaleTime()
      .domain(xExtent)
      .range([margin.left, width - margin.right]);

    const yMax =
      d3.max(parsedData, (d) =>
        Math.max(d.upper90 || 0, d.observed || 0, d.predicted || 0),
      ) || 10;
    const yScale = d3
      .scaleLinear()
      .domain([0, yMax * 1.15])
      .nice()
      .range([height - margin.bottom, margin.top]);

    // Gridlines
    const yGrid = d3
      .axisLeft(yScale)
      .ticks(5)
      .tickSize(-(width - margin.left - margin.right))
      .tickFormat(() => "");
    svg
      .append("g")
      .attr("transform", `translate(${margin.left},0)`)
      .attr("class", "stroke-border/40 stroke-dasharray-[2,2]")
      .call(yGrid)
      .select(".domain")
      .remove();

    // Uncertainty Area (90% interval)
    const validUncertainty = parsedData.filter(
      (d) => d.lower90 != null && d.upper90 != null,
    );
    if (validUncertainty.length > 0) {
      const area = d3
        .area<(typeof parsedData)[0]>()
        .x((d) => xScale(d.date))
        .y0((d) => yScale(d.lower90 || 0))
        .y1((d) => yScale(d.upper90 || 0))
        .curve(d3.curveMonotoneX);

      svg
        .append("path")
        .datum(validUncertainty)
        .attr("fill", "#818CF8")
        .attr("fill-opacity", 0.15)
        .attr("d", area);
    }

    // Observed Line
    const validObserved = parsedData.filter((d) => d.observed != null);
    if (validObserved.length > 0) {
      const lineObserved = d3
        .line<(typeof parsedData)[0]>()
        .x((d) => xScale(d.date))
        .y((d) => yScale(d.observed!))
        .curve(d3.curveMonotoneX);

      svg
        .append("path")
        .datum(validObserved)
        .attr("fill", "none")
        .attr("stroke", "#38BDF8")
        .attr("stroke-width", 2)
        .attr("d", lineObserved);
    }

    // Predicted Line
    const validPredicted = parsedData.filter((d) => d.predicted != null);
    if (validPredicted.length > 0) {
      const linePredicted = d3
        .line<(typeof parsedData)[0]>()
        .x((d) => xScale(d.date))
        .y((d) => yScale(d.predicted!))
        .curve(d3.curveMonotoneX);

      svg
        .append("path")
        .datum(validPredicted)
        .attr("fill", "none")
        .attr("stroke", "#2DD4BF")
        .attr("stroke-width", 2)
        .attr("stroke-dasharray", "4,3")
        .attr("d", linePredicted);
    }

    // Origin Marker Line
    if (originIndex !== undefined && parsedData[originIndex]) {
      const originX = xScale(parsedData[originIndex].date);
      svg
        .append("line")
        .attr("x1", originX)
        .attr("x2", originX)
        .attr("y1", margin.top)
        .attr("y2", height - margin.bottom)
        .attr("stroke", "#FBBF24")
        .attr("stroke-width", 1.5)
        .attr("stroke-dasharray", "3,3");

      svg
        .append("text")
        .attr("x", originX + 6)
        .attr("y", margin.top + 12)
        .attr("fill", "#FBBF24")
        .attr("font-size", "10px")
        .attr("font-family", "monospace")
        .text("Forecast Origin");
    }

    // X Axis
    const xAxis = d3
      .axisBottom(xScale)
      .ticks(width > 600 ? 7 : 4)
      .tickFormat((d) => {
        const dt = d as Date;
        return `${dt.getMonth() + 1}/${dt.getDate()} ${String(dt.getHours()).padStart(2, "0")}:00`;
      });
    svg
      .append("g")
      .attr("transform", `translate(0,${height - margin.bottom})`)
      .attr("class", "text-[11px] text-text-secondary")
      .call(xAxis)
      .select(".domain")
      .attr("stroke", "#263142");

    // Y Axis
    const yAxis = d3.axisLeft(yScale).ticks(5);
    svg
      .append("g")
      .attr("transform", `translate(${margin.left},0)`)
      .attr("class", "text-[11px] text-text-secondary")
      .call(yAxis)
      .select(".domain")
      .attr("stroke", "#263142");

    // Overlay for Hover
    const bisect = d3.bisector<(typeof parsedData)[0], Date>(
      (d) => d.date,
    ).center;
    const hoverLine = svg
      .append("line")
      .attr("y1", margin.top)
      .attr("y2", height - margin.bottom)
      .attr("stroke", "#94A3B8")
      .attr("stroke-width", 1)
      .attr("stroke-dasharray", "2,2")
      .style("opacity", 0);

    svg
      .append("rect")
      .attr("width", width - margin.left - margin.right)
      .attr("height", height - margin.top - margin.bottom)
      .attr("transform", `translate(${margin.left},${margin.top})`)
      .attr("fill", "transparent")
      .on("mousemove", (event) => {
        const [mx] = d3.pointer(event);
        const date = xScale.invert(mx + margin.left);
        const idx = bisect(parsedData, date);
        const point = parsedData[idx];
        if (point) {
          const px = xScale(point.date);
          hoverLine.attr("x1", px).attr("x2", px).style("opacity", 1);
          setTooltip({
            x: px,
            y: yScale(point.observed || point.predicted || 0),
            point,
          });
        }
      })
      .on("mouseleave", () => {
        hoverLine.style("opacity", 0);
        setTooltip(null);
      });
  }, [data, originIndex]);

  return (
    <div className="rounded-xl border border-border bg-surface-primary p-5 relative">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-text-primary tracking-tight">
            {title}
          </h3>
          <p className="text-xs text-text-secondary">
            D3.js high-resolution temporal curve
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs">
          <div className="flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-[#38BDF8]"></span>
            <span className="text-text-secondary">Observed</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-3 h-0.5 border-t border-dashed border-[#2DD4BF]"></span>
            <span className="text-text-secondary">Predicted</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-sm bg-[#818CF8]/30 border border-[#818CF8]/60"></span>
            <span className="text-text-secondary">90% Interval</span>
          </div>
        </div>
      </div>

      <div ref={containerRef} className="w-full relative" />

      {tooltip && (
        <div
          className="absolute pointer-events-none z-10 bg-surface-secondary/95 border border-border p-2.5 rounded-lg shadow-xl text-xs space-y-1 backdrop-blur-sm"
          style={{
            left: Math.min(tooltip.x + 12, 600),
            top: Math.max(tooltip.y - 60, 40),
          }}
        >
          <div className="font-mono text-[11px] text-text-secondary border-b border-border/60 pb-1">
            {tooltip.point.timestamp.replace("T", " ").replace("Z", "")}
          </div>
          {tooltip.point.observed != null && (
            <div className="text-forecast-observed flex justify-between gap-3">
              <span>Observed:</span>
              <span className="font-mono font-semibold">
                {tooltip.point.observed.toFixed(1)}
              </span>
            </div>
          )}
          {tooltip.point.predicted != null && (
            <div className="text-forecast-predicted flex justify-between gap-3">
              <span>Predicted:</span>
              <span className="font-mono font-semibold">
                {tooltip.point.predicted.toFixed(1)}
              </span>
            </div>
          )}
          {tooltip.point.lower90 != null && (
            <div className="text-forecast-uncertainty flex justify-between gap-3">
              <span>90% Range:</span>
              <span className="font-mono font-semibold">
                [{tooltip.point.lower90.toFixed(1)} –{" "}
                {tooltip.point.upper90?.toFixed(1)}]
              </span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
