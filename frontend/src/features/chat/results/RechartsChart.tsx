import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ChartAdapterProps } from "./ChartAdapter";
import { buildChartData, CHART_COLORS, pieSlices, truncateLabel } from "./chartData";

/** Etiqueta del eje X truncada, con el texto completo en `<title>`. */
function LabelTick(props: { x?: number; y?: number; payload?: { value: string } }) {
  const { x = 0, y = 0, payload } = props;
  const full = String(payload?.value ?? "");
  return (
    <text x={x} y={y + 12} textAnchor="middle" fontSize={12} fill="currentColor">
      <title>{full}</title>
      {truncateLabel(full)}
    </text>
  );
}

/** Adaptador con recharts: lo usa el chat embebido, donde WarUI todavía no cabe (WarUI#3884). */
export function RechartsChart(props: ChartAdapterProps) {
  const { kind } = props;
  const chart = buildChartData(props);
  const { points: data, measures, title, format: fmt } = chart;

  if (kind === "pie") {
    const pieData = pieSlices(chart);
    return (
      <div
        role="img"
        aria-label={title}
        className="h-72 w-full"
      >
        <ResponsiveContainer width="100%" height="100%" minWidth={0}>
          <PieChart>
            <Pie
              data={pieData}
              dataKey="value"
              nameKey="name"
              cx="50%"
              cy="50%"
              innerRadius={52}
              outerRadius={92}
              paddingAngle={2}
              isAnimationActive={false}
            >
              {pieData.map((entry, idx) => (
                <Cell key={entry.name} fill={CHART_COLORS[idx % CHART_COLORS.length]} />
              ))}
            </Pie>
            <Tooltip formatter={(value) => fmt(value)} />
            <Legend />
          </PieChart>
        </ResponsiveContainer>
      </div>
    );
  }

  const Chart = kind === "line" ? LineChart : kind === "area" ? AreaChart : BarChart;
  return (
    <div
      role="img"
      aria-label={title}
      className="h-72 w-full"
    >
      <ResponsiveContainer width="100%" height="100%" minWidth={0}>
        <Chart data={data}>
          <CartesianGrid strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="label" tick={<LabelTick />} interval={0} />
          <YAxis tickFormatter={fmt} tick={{ fontSize: 12 }} width={80} />
          <Tooltip formatter={(value) => fmt(value)} />
          {measures.length > 1 && <Legend />}
          {measures.map(({ key, name, color }) => {
            if (kind === "line") {
              return (
                <Line
                  key={key}
                  type="monotone"
                  name={name}
                  dataKey={key}
                  stroke={color}
                  dot={data.length < 40}
                  isAnimationActive={false}
                />
              );
            }
            if (kind === "area") {
              return (
                <Area
                  key={key}
                  type="monotone"
                  name={name}
                  dataKey={key}
                  stroke={color}
                  fill={color}
                  fillOpacity={0.22}
                  isAnimationActive={false}
                />
              );
            }
            return (
              <Bar
                key={key}
                name={name}
                dataKey={key}
                fill={color}
                stackId={kind === "stacked" ? "total" : undefined}
                isAnimationActive={false}
              />
            );
          })}
        </Chart>
      </ResponsiveContainer>
    </div>
  );
}
