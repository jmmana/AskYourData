import { afterEach, describe, expect, it, vi } from "vitest";
import { saveSemanticDiagramAnnotations } from "../api";

describe("saveSemanticDiagramAnnotations", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("envía los nombres del contrato y omite lo que no cambia", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response("{}", { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);

    await saveSemanticDiagramAnnotations("ds1", {
      tableName: "facturas",
      columnComments: { total: "Con IVA" },
    });

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/api/v1/datasources/ds1/semantic/annotations");
    expect(init.method).toBe("PATCH");
    expect(JSON.parse(init.body as string)).toEqual({
      table: "facturas",
      column_descriptions: { total: "Con IVA" },
    });
  });
});
