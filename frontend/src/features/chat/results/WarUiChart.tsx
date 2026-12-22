import "@warlockcode/warui/components/line-chart/locales/es";
import { WarBarChart, WarLineChart, WarPieChart } from "@warlockcode/warui-react";
import type { ChartAdapterProps } from "./ChartAdapter";
import { buildChartData, CHART_COLORS, pieSlices, truncateLabel } from "./chartData";

const HEIGHT = 288;

/**
 * Adaptador con WarUI: lo usa la aplicación completa. El chat muestra una vista «Tabla» con los
 * mismos datos, así que ningún gráfico depende solo del color.
 */
export function WarUiChart(props: ChartAdapterProps) {
  const { kind, locale } = props;
  const chart = buildChartData(props);
  const { points, measures, title, format } = chart;

  if (kind === "pie") {
    return (
      <WarPieChart
        type="donut"
        data={pieSlices(chart)}
        labelField="name"
        valueField="value"
        colors={CHART_COLORS}
        formatter={format}
        legend="bottom"
        label={title}
        locale={locale}
        height={HEIGHT}
        noAnimation
      />
    );
  }
  if (kind === "line" || kind === "area") {
    return (
      <WarLineChart
        data={points}
        categoryKey="label"
        series={measures.map(({ key, name, color }) => ({
          key,
          label: name,
          color,
          area: kind === "area" ? { opacity: 0.22 } : undefined,
          markers: { visible: points.length < 40 },
        }))}
        xAxis={{ labels: { formatter: truncateLabel } }}
        yAxis={{ includeZero: true, labels: { formatter: format } }}
        tooltip={{ mode: "shared", valueFormatter: format }}
        legend={measures.length > 1}
        label={title}
        locale={locale}
        width="100%"
        height={HEIGHT}
        animation={false}
      />
    );
  }
  return (
    <WarBarChart
      data={points}
      categoryKey="label"
      series={measures.map(({ key, name, color }) => ({ key, label: name, color }))}
      gridLines={{ value: { major: { color: "var(--border)", visible: true, dash: "dashed" } } }}
      categoryAxis={{ maxWidth: 110, overlap: ["wrap", "rotate", "hide"], minGap: 4 }}
      layout={kind === "stacked" ? "stacked" : "grouped"}
      valueFormatter={format}
      legend={measures.length > 1}
      label={title}
      locale={locale}
      height={HEIGHT}
      noAnimation
    />
  );
}
